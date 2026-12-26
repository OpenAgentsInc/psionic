/* Apple Metal (.pq8 / PQ8V0001) zero-copy mmap encoder + GPU TDT decoder.
 * All kernels are compiled from psionic/lib/parakeet/device-tdt-metal.coax
 * via coax metal-compute; weights stay in clean PROT_READ|MAP_PRIVATE pages
 * wrapped with pm_wrap (0 dirty VM bytes, <0.7 GiB so zero heavy-lock contention). */
#ifdef __APPLE__
#define __STDC_WANT_LIB_EXT1__ 1
#endif
#include "parakeet-pq8.h"
#ifdef PSIONIC_PARAKEET_METAL
#include "parakeet-fast.h"
#include "metal-host.h"
extern unsigned char parakeet_metal_source[];
extern unsigned int parakeet_metal_source_len;
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    K_FEATURE = 0,
    K_NORM,
    K_CONV,
    K_RELU,
    K_GATHER,
    K_SILU,
    K_ADD,
    K_GLU,
    K_DWBN,
    K_ATTEND,
    K_SCALE,
    K_COPY,
    K_LINEAR_Q8,
    K_ROWS_Q8,
    K_EMBED_Q8,
    K_JOINT_INPUT,
    K_CELL,
    K_ZERO,
    K_PICK,
    K_COUNT
};

static const char *const k_names[K_COUNT] = {
    "pkd_feature",
    "wd_norm",
    "pkd_conv",
    "pkd_relu",
    "pkd_gather",
    "pkd_silu",
    "pkd_add",
    "pkd_glu",
    "pkd_dwbn",
    "pkm_attend_g",
    "pkd_scale",
    "pkd_copy",
    "pkm_linear_q8",
    "pkm_rows_q8",
    "pkm_embed_q8",
    "pkm_joint_input",
    "pkm_cell",
    "pkm_zero",
    "pkm_pick"
};

struct pk_pq8_metal {
    coax_t_Pq8Header hdr;
    coax_t_Pq8SubAt sub;
    coax_t_Pq8DecAt dec;
    PmModule mod;
    PmKernel kernels[K_COUNT];
    PmBuffer f32_buf;
    PmBuffer q8_buf;
    PmBuffer scale_buf;
    PmBuffer work_buf;
    float *work_ptr;
    size_t work_bytes;
};

static void set_err(char *err, size_t cap, const char *op, const char *detail) {
    if (err && cap) snprintf(err, cap, "%s: %s", op, detail ? detail : pm_log());
}

static PmArg arg_i(int64_t v) {
    return (PmArg){ .kind = PM_ARG_INT, .i = v };
}

static PmArg arg_f(float v) {
    return (PmArg){ .kind = PM_ARG_F32, .f = v };
}

static PmArg view_f32(PmBuffer buf, int64_t elem_off, int64_t count) {
    return (PmArg){ .kind = PM_ARG_VIEW, .buffer = buf, .offset = elem_off * 4, .count = count };
}

static PmArg view_q8_codes(PmBuffer buf, int64_t blk_off, int64_t n_blocks) {
    return (PmArg){ .kind = PM_ARG_VIEW, .buffer = buf, .offset = blk_off * 32, .count = n_blocks * 8 };
}

static PmArg view_q8_scales(PmBuffer buf, int64_t blk_off, int64_t n_blocks) {
    return (PmArg){ .kind = PM_ARG_VIEW, .buffer = buf, .offset = blk_off * 2, .count = n_blocks };
}

static int ensure_work(pk_pq8_metal *m, int64_t floats, char *err, size_t errcap) {
    size_t need = (size_t)floats * sizeof(float);
    if (m->work_buf && m->work_bytes >= need) return 1;
    if (m->work_buf) {
        pm_free(m->work_buf);
        m->work_buf = NULL;
        m->work_ptr = NULL;
        m->work_bytes = 0;
    }
    if (pm_alloc_unset(need, &m->work_buf) != PM_OK) {
        set_err(err, errcap, "allocate Parakeet .pq8 Metal scratch", NULL);
        return 0;
    }
    m->work_ptr = (float *)pm_contents(m->work_buf);
    m->work_bytes = need;
    return 1;
}

pk_pq8_metal *pk_pq8_metal_open(
    coax_t_Pq8Header hdr,
    uint8_t *mapped_file,
    char *err, size_t errcap
) {
    PmDeviceInfo info;
    if (pm_open(&info) != PM_OK) {
        set_err(err, errcap, "open Apple Metal", NULL);
        return NULL;
    }
    pk_pq8_metal *m = calloc(1, sizeof(*m));
    if (!m) {
        set_err(err, errcap, "open Parakeet .pq8 Metal", "out of memory");
        return NULL;
    }
    m->hdr = hdr;
    m->sub = pq8_parakeet_sub_at(hdr.arch);
    m->dec = pq8_parakeet_dec_at(hdr.arch);

    double compile_s = 0.0;
    if (pm_compile_fast((const char *)parakeet_metal_source, parakeet_metal_source_len, "parakeet_pq8", &m->mod, &compile_s) != PM_OK) {
        set_err(err, errcap, "compile Parakeet .pq8 Metal kernels", NULL);
        pk_pq8_metal_close(m);
        return NULL;
    }
    if (pm_kernels_batch(m->mod, k_names, K_COUNT, m->kernels) != PM_OK) {
        set_err(err, errcap, "bind Parakeet .pq8 Metal pipelines", NULL);
        pk_pq8_metal_close(m);
        return NULL;
    }

    size_t f32_len = (size_t)(hdr.q8_off - hdr.f32_off);
    size_t q8_len  = (size_t)(hdr.scale_off - hdr.q8_off);
    size_t sc_len  = (size_t)(hdr.total_bytes - hdr.scale_off);
    if (pm_wrap(mapped_file + hdr.f32_off, f32_len, &m->f32_buf) != PM_OK ||
        pm_wrap(mapped_file + hdr.q8_off, q8_len, &m->q8_buf) != PM_OK ||
        pm_wrap(mapped_file + hdr.scale_off, sc_len, &m->scale_buf) != PM_OK) {
        set_err(err, errcap, "zero-copy pm_wrap .pq8 sections", NULL);
        pk_pq8_metal_close(m);
        return NULL;
    }
    pm_mark_readonly(m->f32_buf);
    pm_mark_readonly(m->q8_buf);
    pm_mark_readonly(m->scale_buf);
    return m;
}

void pk_pq8_metal_clear_scratch(pk_pq8_metal *m) {
    if (!m || !m->work_ptr || !m->work_bytes) return;
    (void)memset_s(m->work_ptr, m->work_bytes, 0, m->work_bytes);
}

void pk_pq8_metal_release_scratch(pk_pq8_metal *m) {
    if (!m) return;
    if (m->work_buf) {
        if (m->work_ptr && m->work_bytes) {
            (void)memset_s(m->work_ptr, m->work_bytes, 0, m->work_bytes);
        }
        pm_free(m->work_buf);
        m->work_buf = NULL;
        m->work_ptr = NULL;
        m->work_bytes = 0;
    }
}

int64_t pk_pq8_metal_scratch_bytes(pk_pq8_metal *m) {
    return m ? (int64_t)m->work_bytes : 0;
}

void pk_pq8_metal_close(pk_pq8_metal *m) {
    if (!m) return;
    pk_pq8_metal_release_scratch(m);
    if (m->f32_buf) pm_free(m->f32_buf);
    if (m->q8_buf) pm_free(m->q8_buf);
    if (m->scale_buf) pm_free(m->scale_buf);
    for (int i = 0; i < K_COUNT; i++) {
        if (m->kernels[i]) pm_kernel_free(m->kernels[i]);
    }
    if (m->mod) pm_unload(m->mod);
    free(m);
}

static int launch_linear_q8(
    PmBatch batch, pk_pq8_metal *m,
    int64_t rows, int64_t n_in, int64_t n_out, int act, int bias,
    int64_t x_off, int64_t w_blk, int64_t b_off, int64_t y_off
) {
    int64_t items = ((rows + 63) / 64) * ((n_out + 31) / 32);
    int64_t n_blk = (n_out * n_in) / 32;
    PmArg args[10] = {
        arg_i(rows), arg_i(n_in), arg_i(n_out), arg_i(act), arg_i(bias),
        view_f32(m->work_buf, x_off, rows * n_in),
        view_q8_codes(m->q8_buf, w_blk, n_blk),
        view_q8_scales(m->scale_buf, w_blk, n_blk),
        view_f32(m->f32_buf, bias ? b_off : 0, bias ? n_out : 1),
        view_f32(m->work_buf, y_off, rows * n_out)
    };
    return pm_launch(batch, m->kernels[K_LINEAR_Q8], items, 128, 128, args, 10) == PM_OK;
}

static int launch_norm(
    PmBatch batch, pk_pq8_metal *m,
    int64_t rows, int64_t d, int64_t x_off, int64_t norm_off, int64_t y_off
) {
    PmArg args[5] = {
        arg_i(d),
        view_f32(m->work_buf, x_off, rows * d),
        view_f32(m->f32_buf, norm_off, d),
        view_f32(m->f32_buf, norm_off + d, d),
        view_f32(m->work_buf, y_off, rows * d)
    };
    return pm_launch(batch, m->kernels[K_NORM], rows, 128, 128, args, 5) == PM_OK;
}

static int launch_conv(
    PmBatch batch, pk_pq8_metal *m,
    int64_t ih, int64_t iw, int64_t ic, int64_t oc, int64_t groups,
    int64_t k, int64_t stride, int64_t pad,
    int64_t x_off, int64_t w_off, int64_t b_off, int64_t y_off
) {
    int64_t oh = (ih + 2 * pad - k) / stride + 1;
    int64_t ow = (iw + 2 * pad - k) / stride + 1;
    int64_t items = oc * oh * ow;
    int64_t w_cnt = oc * (ic / groups) * k * k;
    PmArg args[12] = {
        arg_i(ih), arg_i(iw), arg_i(ic), arg_i(oc),
        arg_i(groups), arg_i(k), arg_i(stride), arg_i(pad),
        view_f32(m->work_buf, x_off, ic * ih * iw),
        view_f32(m->f32_buf, w_off, w_cnt),
        view_f32(m->f32_buf, b_off, oc),
        view_f32(m->work_buf, y_off, items)
    };
    return pm_launch(batch, m->kernels[K_CONV], items, 1, 256, args, 12) == PM_OK;
}

static int launch_1v(PmBatch batch, PmKernel k, PmBuffer buf, int64_t off, int64_t n) {
    PmArg a = view_f32(buf, off, n);
    return pm_launch(batch, k, n, 1, 256, &a, 1) == PM_OK;
}

static int launch_add(PmBatch batch, pk_pq8_metal *m, int64_t n, float scale, int64_t x_off, int64_t y_off) {
    PmArg args[3] = { arg_f(scale), view_f32(m->work_buf, x_off, n), view_f32(m->work_buf, y_off, n) };
    return pm_launch(batch, m->kernels[K_ADD], n, 1, 256, args, 3) == PM_OK;
}

static int launch_copy(PmBatch batch, pk_pq8_metal *m, int64_t n, int64_t x_off, int64_t y_off) {
    PmArg args[2] = { view_f32(m->work_buf, x_off, n), view_f32(m->work_buf, y_off, n) };
    return pm_launch(batch, m->kernels[K_COPY], n, 1, 256, args, 2) == PM_OK;
}

static int encode_predict_step(
    PmBatch batch, pk_pq8_metal *m,
    int64_t token,
    int64_t x_off, int64_t h_off, int64_t c_off, int64_t dec_off, int64_t gates_off
) {
    coax_t_Pq8Arch a = m->hdr.arch;
    int64_t P = a.pred_dim;
    int64_t J = a.joint_dim;
    int64_t V = a.vocab_size;
    int64_t eb_cnt = ((V + 1) * P) / 32;
    PmArg emb_args[6] = {
        arg_i(token), arg_i(V), arg_i(P),
        view_q8_codes(m->q8_buf, m->dec.embed_blk, eb_cnt),
        view_q8_scales(m->scale_buf, m->dec.embed_blk, eb_cnt),
        view_f32(m->work_buf, x_off, P)
    };
    if (pm_launch(batch, m->kernels[K_EMBED_Q8], P, 1, 256, emb_args, 6) != PM_OK) return 0;

    int64_t g4 = 4 * P;
    for (int64_t l = 0; l < a.pred_layers; l++) {
        int64_t w_blk = m->dec.lstm_w_base_blk + l * (2 * m->dec.lstm_gate_blocks);
        int64_t b_off = m->dec.lstm_b_base + l * (8 * P);
        int64_t lh = h_off + l * P;
        int64_t lc = c_off + l * P;
        PmArg r_args[9] = {
            arg_i(g4), arg_i(P), arg_i(1),
            view_q8_codes(m->q8_buf, w_blk, 2 * m->dec.lstm_gate_blocks),
            view_q8_scales(m->scale_buf, w_blk, 2 * m->dec.lstm_gate_blocks),
            view_f32(m->f32_buf, b_off, 2 * g4),
            view_f32(m->work_buf, x_off, P),
            view_f32(m->work_buf, lh, P),
            view_f32(m->work_buf, gates_off, g4)
        };
        if (pm_launch(batch, m->kernels[K_ROWS_Q8], (g4 + 3) / 4, 128, 128, r_args, 9) != PM_OK) return 0;
        PmArg c_args[5] = {
            arg_i(P),
            view_f32(m->work_buf, gates_off, g4),
            view_f32(m->work_buf, lc, P),
            view_f32(m->work_buf, lh, P),
            view_f32(m->work_buf, x_off, P)
        };
        if (pm_launch(batch, m->kernels[K_CELL], P, 1, 256, c_args, 5) != PM_OK) return 0;
    }

    int64_t jpb = (J * P) / 32;
    PmArg p_args[9] = {
        arg_i(J), arg_i(P), arg_i(0),
        view_q8_codes(m->q8_buf, m->dec.pred_w_blk, jpb),
        view_q8_scales(m->scale_buf, m->dec.pred_w_blk, jpb),
        view_f32(m->f32_buf, m->dec.pred_b, J),
        view_f32(m->work_buf, x_off, P),
        view_f32(m->work_buf, x_off, P),
        view_f32(m->work_buf, dec_off, J)
    };
    return pm_launch(batch, m->kernels[K_ROWS_Q8], (J + 3) / 4, 128, 128, p_args, 9) == PM_OK;
}

static int run_gpu_tdt_loop(
    pk_pq8_metal *m,
    int64_t enc_frames,
    int64_t proj_off, int64_t dec_base,
    int64_t *out_tokens, int64_t *out_frames, int64_t max_tokens,
    int64_t *out_written,
    char *err, size_t errcap
) {
    coax_t_Pq8Arch a = m->hdr.arch;
    int64_t P = a.pred_dim;
    int64_t J = a.joint_dim;
    int64_t V = a.vocab_size;
    int64_t outputs = m->dec.outputs;
    int64_t hb = (outputs * J) / 32;

    int64_t h_off      = dec_base;
    int64_t c_off      = h_off + a.pred_layers * P;
    int64_t x_off      = c_off + a.pred_layers * P;
    int64_t dec_off    = x_off + P;
    int64_t z_off      = dec_off + J;
    int64_t logits_off = z_off + J;
    int64_t gates_off  = logits_off + outputs;
    int64_t pick_off   = gates_off + 4 * P;

    int64_t t = 0, symbols = 0, written = 0;
    double gpu_s = 0.0;
    while (t < enc_frames) {
        PmBatch batch = NULL;
        if (pm_begin(&batch) != PM_OK) {
            set_err(err, errcap, "begin TDT step batch", NULL);
            return 0;
        }
        PmArg j_args[3] = {
            view_f32(m->work_buf, proj_off + t * J, J),
            view_f32(m->work_buf, dec_off, J),
            view_f32(m->work_buf, z_off, J)
        };
        PmArg h_args[9] = {
            arg_i(outputs), arg_i(J), arg_i(0),
            view_q8_codes(m->q8_buf, m->dec.head_w_blk, hb),
            view_q8_scales(m->scale_buf, m->dec.head_w_blk, hb),
            view_f32(m->f32_buf, m->dec.head_b, outputs),
            view_f32(m->work_buf, z_off, J),
            view_f32(m->work_buf, z_off, J),
            view_f32(m->work_buf, logits_off, outputs)
        };
        PmArg pk_args[4] = {
            arg_i(V), arg_i(outputs),
            view_f32(m->work_buf, logits_off, outputs),
            view_f32(m->work_buf, pick_off, 3)
        };
        int ok = pm_launch(batch, m->kernels[K_JOINT_INPUT], J, 1, 256, j_args, 3) == PM_OK
              && pm_launch(batch, m->kernels[K_ROWS_Q8], (outputs + 3) / 4, 128, 128, h_args, 9) == PM_OK
              && pm_launch(batch, m->kernels[K_PICK], 1, 256, 256, pk_args, 4) == PM_OK;
        PmStatus st = pm_wait(batch, &gpu_s);
        if (!ok || st != PM_OK) {
            set_err(err, errcap, "execute GPU TDT joint/pick", NULL);
            return 0;
        }

        int64_t tok = (int64_t)m->work_ptr[pick_off];
        int64_t dur = (int64_t)m->work_ptr[pick_off + 1];
        int64_t bad = (int64_t)m->work_ptr[pick_off + 2];
        if (bad != 0 || tok < 0 || tok > V || dur < 0 || dur >= a.durations) {
            set_err(err, errcap, "GPU TDT decoder", "non-finite or out-of-range logits");
            return 0;
        }

        int blank = (tok == V);
        int64_t skip = dur;
        if (blank && skip == 0) skip = 1;
        if (skip == 0 && symbols + 1 == 10) skip = 1;
        int emit = !blank;

        if (emit) {
            if (written >= max_tokens) {
                set_err(err, errcap, "GPU TDT decoder", "token buffer capacity exceeded");
                return 0;
            }
            out_tokens[written] = tok;
            out_frames[written] = t;
            written++;

            if (pm_begin(&batch) != PM_OK) {
                set_err(err, errcap, "begin GPU TDT predict", NULL);
                return 0;
            }
            ok = encode_predict_step(batch, m, tok, x_off, h_off, c_off, dec_off, gates_off);
            st = pm_wait(batch, &gpu_s);
            if (!ok || st != PM_OK) {
                set_err(err, errcap, "execute GPU TDT predict", NULL);
                return 0;
            }
        }

        if (skip > 0) {
            t += skip;
            symbols = 0;
        } else {
            symbols += 1;
        }
    }
    *out_written = written;
    return 1;
}

static void fill_positions(float *dst, int64_t n, int64_t d) {
    int64_t half = d / 2;
    for (int64_t r = 0; r < 2 * n - 1; r++) {
        double p = (double)(n - 1 - r);
        float *row = dst + r * d;
        for (int64_t j = 0; j < half; j++) {
            double freq = 1.0 / pow(10000.0, (double)(2 * j) / (double)d);
            double ang = p * freq;
            row[2 * j]     = (float)sin(ang);
            row[2 * j + 1] = (float)cos(ang);
        }
    }
}

int pk_pq8_metal_encode_proj(
    pk_pq8_metal *m,
    const float *features, int64_t feat_frames,
    float *out_encoded,
    float *out_proj,
    char *err, size_t errcap
) {
    coax_t_Pq8Arch a = m->hdr.arch;
    coax_t_CfShape s = {
        .mels = a.mels, .channels = a.channels, .dim = a.enc_dim, .heads = a.heads,
        .hidden = a.ff_hidden, .kernel = a.conv_kernel, .layers = a.enc_layers,
        .vocab = 1, .xscale = a.xscale != 0
    };
    coax_t_PkfPlan p = pkf_plan(s, feat_frames);
    if (!p.ok) {
        set_err(err, errcap, "plan Parakeet .pq8 Metal encoder", "invalid feature frame count");
        return 0;
    }

    int64_t n = p.n;
    int64_t d = a.enc_dim;
    int64_t J = a.joint_dim;
    int64_t raw_in_off = 0;
    int64_t enc_base   = p.input;
    int64_t proj_off   = enc_base + p.end;
    int64_t total_f32  = proj_off + n * J + 64;

    if (!ensure_work(m, total_f32, err, errcap)) return 0;

    memcpy(m->work_ptr + raw_in_off, features, (size_t)p.input * sizeof(float));
    fill_positions(m->work_ptr + enc_base + p.p, n, d);

    int64_t t1 = (feat_frames + 1) / 2, f1 = (a.mels + 1) / 2;
    int64_t t2 = (t1 + 1) / 2,          f2 = (f1 + 1) / 2;
    int64_t t3 = (t2 + 1) / 2,          f3 = (f2 + 1) / 2;
    int64_t wide = a.channels * f3;
    int64_t nd = n * d;

    int64_t in_off   = enc_base + 0;
    int64_t ca_off   = enc_base + p.input;
    int64_t cb_off   = enc_base + p.input + p.conv;
    int64_t h_off    = enc_base + p.h;
    int64_t a_off    = enc_base + p.a;
    int64_t b_off    = enc_base + p.b;
    int64_t q_off    = enc_base + p.q;
    int64_t k_off    = enc_base + p.k;
    int64_t v_off    = enc_base + p.v;
    int64_t ctx_off  = enc_base + p.ctx;
    int64_t pos_off  = enc_base + p.p;
    int64_t rp_off   = enc_base + p.rp;
    int64_t two_off  = enc_base + p.two;
    int64_t g_off    = enc_base + p.g;
    int64_t cv_off   = enc_base + p.c;

    PmBatch batch = NULL;
    if (pm_begin(&batch) != PM_OK) {
        set_err(err, errcap, "begin Parakeet .pq8 Metal encoder", NULL);
        return 0;
    }

    PmArg feat_args[4] = {
        arg_i(feat_frames), arg_i(a.mels),
        view_f32(m->work_buf, raw_in_off, p.input),
        view_f32(m->work_buf, in_off, p.input)
    };
    int ok = pm_launch(batch, m->kernels[K_FEATURE], p.input, 1, 256, feat_args, 4) == PM_OK;
    ok = ok && launch_conv(batch, m, feat_frames, a.mels, 1, a.channels, 1, 3, 2, 1, in_off, m->sub.conv0_w, m->sub.conv0_b, ca_off);
    ok = ok && launch_1v(batch, m->kernels[K_RELU], m->work_buf, ca_off, p.conv);
    ok = ok && launch_conv(batch, m, t1, f1, a.channels, a.channels, a.channels, 3, 2, 1, ca_off, m->sub.dw1_w, m->sub.dw1_b, cb_off);
    ok = ok && launch_conv(batch, m, t2, f2, a.channels, a.channels, 1, 1, 1, 0, cb_off, m->sub.pw1_w, m->sub.pw1_b, ca_off);
    ok = ok && launch_1v(batch, m->kernels[K_RELU], m->work_buf, ca_off, a.channels * t2 * f2);
    ok = ok && launch_conv(batch, m, t2, f2, a.channels, a.channels, a.channels, 3, 2, 1, ca_off, m->sub.dw2_w, m->sub.dw2_b, cb_off);
    ok = ok && launch_conv(batch, m, t3, f3, a.channels, a.channels, 1, 1, 1, 0, cb_off, m->sub.pw2_w, m->sub.pw2_b, ca_off);
    ok = ok && launch_1v(batch, m->kernels[K_RELU], m->work_buf, ca_off, a.channels * t3 * f3);

    PmArg gat_args[5] = {
        arg_i(n), arg_i(f3), arg_i(a.channels),
        view_f32(m->work_buf, ca_off, n * wide),
        view_f32(m->work_buf, cb_off, n * wide)
    };
    ok = ok && pm_launch(batch, m->kernels[K_GATHER], n * wide, 1, 256, gat_args, 5) == PM_OK;
    ok = ok && launch_linear_q8(batch, m, n, wide, d, 0, 1, cb_off, m->sub.out_q8_blk, m->sub.out_b, h_off);
    if (a.xscale) {
        PmArg sc_args[2] = { arg_f(sqrtf((float)d)), view_f32(m->work_buf, h_off, nd) };
        ok = ok && pm_launch(batch, m->kernels[K_SCALE], nd, 1, 256, sc_args, 2) == PM_OK;
    }

    for (int64_t layer = 0; layer < a.enc_layers && ok; layer++) {
        coax_t_Pq8LayerAt l = pq8_parakeet_layer_at(a, layer);
        ok = ok && launch_norm(batch, m, n, d, h_off, l.ff1_norm, a_off);
        ok = ok && launch_linear_q8(batch, m, n, d, a.ff_hidden, 1, 1, a_off, l.ff1_w1_blk, l.ff1_b1, b_off);
        ok = ok && launch_linear_q8(batch, m, n, a.ff_hidden, d, 0, 1, b_off, l.ff1_w2_blk, l.ff1_b2, ctx_off);
        ok = ok && launch_add(batch, m, nd, 0.5f, ctx_off, h_off);

        ok = ok && launch_norm(batch, m, n, d, h_off, l.att_norm, a_off);
        ok = ok && launch_linear_q8(batch, m, n, d, d, 0, 1, a_off, l.att_q_blk, l.att_bq, q_off);
        ok = ok && launch_linear_q8(batch, m, n, d, d, 0, 1, a_off, l.att_k_blk, l.att_bk, k_off);
        ok = ok && launch_linear_q8(batch, m, n, d, d, 0, 1, a_off, l.att_v_blk, l.att_bv, v_off);
        ok = ok && launch_linear_q8(batch, m, 2 * n - 1, d, d, 0, 0, pos_off, l.att_pos_blk, 0, rp_off);

        PmArg att_args[11] = {
            arg_i(n), arg_i(d), arg_i(a.heads), arg_i(0), arg_i(d),
            view_f32(m->work_buf, q_off, nd),
            view_f32(m->work_buf, k_off, nd),
            view_f32(m->work_buf, v_off, nd),
            view_f32(m->work_buf, rp_off, (2 * n - 1) * d),
            view_f32(m->f32_buf, l.att_u, 2 * d),
            view_f32(m->work_buf, ctx_off, nd)
        };
        ok = ok && pm_launch(batch, m->kernels[K_ATTEND], n * a.heads, 128, 128, att_args, 11) == PM_OK;
        ok = ok && launch_linear_q8(batch, m, n, d, d, 0, 1, ctx_off, l.att_o_blk, l.att_bo, a_off);
        ok = ok && launch_add(batch, m, nd, 1.0f, a_off, h_off);

        ok = ok && launch_norm(batch, m, n, d, h_off, l.conv_norm, a_off);
        ok = ok && launch_linear_q8(batch, m, n, d, 2 * d, 0, 1, a_off, l.conv_pw1_blk, l.conv_bpw1, two_off);
        PmArg glu_args[3] = {
            arg_i(d),
            view_f32(m->work_buf, two_off, 2 * nd),
            view_f32(m->work_buf, g_off, nd)
        };
        ok = ok && pm_launch(batch, m->kernels[K_GLU], nd, 1, 256, glu_args, 3) == PM_OK;
        PmArg dw_args[8] = {
            arg_i(n), arg_i(d), arg_i(a.conv_kernel),
            view_f32(m->work_buf, g_off, nd),
            view_f32(m->f32_buf, l.conv_dw_w, d * a.conv_kernel),
            view_f32(m->f32_buf, l.conv_dw_b, d),
            view_f32(m->f32_buf, l.conv_bn, 4 * d),
            view_f32(m->work_buf, cv_off, nd)
        };
        ok = ok && pm_launch(batch, m->kernels[K_DWBN], nd, 1, 256, dw_args, 8) == PM_OK;
        ok = ok && launch_linear_q8(batch, m, n, d, d, 0, 1, cv_off, l.conv_pw2_blk, l.conv_bpw2, a_off);
        ok = ok && launch_add(batch, m, nd, 1.0f, a_off, h_off);

        ok = ok && launch_norm(batch, m, n, d, h_off, l.ff2_norm, a_off);
        ok = ok && launch_linear_q8(batch, m, n, d, a.ff_hidden, 1, 1, a_off, l.ff2_w1_blk, l.ff2_b1, b_off);
        ok = ok && launch_linear_q8(batch, m, n, a.ff_hidden, d, 0, 1, b_off, l.ff2_w2_blk, l.ff2_b2, ctx_off);
        ok = ok && launch_add(batch, m, nd, 0.5f, ctx_off, h_off);
        ok = ok && launch_norm(batch, m, n, d, h_off, l.out_norm, a_off);
        ok = ok && launch_copy(batch, m, nd, a_off, h_off);
    }

    if (out_proj) {
        ok = ok && launch_linear_q8(batch, m, n, d, J, 0, 1, h_off, m->dec.enc_w_blk, m->dec.enc_b, proj_off);
    }

    double gpu_s = 0.0;
    PmStatus st = pm_wait(batch, &gpu_s);
    if (!ok || st != PM_OK) {
        set_err(err, errcap, "execute Parakeet .pq8 Metal encoder", NULL);
        return 0;
    }

    if (!pkf_output_valid(s, feat_frames, (coax_v_f32){ m->work_ptr + h_off, nd })) {
        set_err(err, errcap, "validate Parakeet .pq8 Metal encoded frames", "non-finite or out-of-range");
        return 0;
    }
    if (out_encoded) memcpy(out_encoded, m->work_ptr + h_off, (size_t)nd * sizeof(float));
    if (out_proj)    memcpy(out_proj,    m->work_ptr + proj_off, (size_t)(n * J) * sizeof(float));
    return 1;
}

int pk_pq8_metal_encode_and_decode(
    pk_pq8_metal *m,
    const float *features, int64_t feat_frames,
    float *out_encoded,
    int64_t *out_tokens, int64_t *out_frames, int64_t max_tokens,
    int64_t *out_written,
    char *err, size_t errcap
) {
    coax_t_Pq8Arch a = m->hdr.arch;
    coax_t_CfShape s = {
        .mels = a.mels, .channels = a.channels, .dim = a.enc_dim, .heads = a.heads,
        .hidden = a.ff_hidden, .kernel = a.conv_kernel, .layers = a.enc_layers,
        .vocab = 1, .xscale = a.xscale != 0
    };
    coax_t_PkfPlan p = pkf_plan(s, feat_frames);
    if (!p.ok) {
        set_err(err, errcap, "plan Parakeet .pq8 Metal encoder", "invalid feature frame count");
        return 0;
    }

    int64_t n = p.n;
    int64_t d = a.enc_dim;
    int64_t J = a.joint_dim;
    int64_t P = a.pred_dim;
    int64_t outputs = m->dec.outputs;

    int64_t raw_in_off = 0;
    int64_t enc_base   = p.input;
    int64_t proj_off   = enc_base + p.end;
    int64_t dec_base   = proj_off + n * J;
    int64_t total_f32  = dec_base + 2 * a.pred_layers * P + P + 2 * J + outputs + 4 * P + 8;

    if (!ensure_work(m, total_f32, err, errcap)) return 0;

    memcpy(m->work_ptr + raw_in_off, features, (size_t)p.input * sizeof(float));
    fill_positions(m->work_ptr + enc_base + p.p, n, d);

    int64_t t1 = (feat_frames + 1) / 2, f1 = (a.mels + 1) / 2;
    int64_t t2 = (t1 + 1) / 2,          f2 = (f1 + 1) / 2;
    int64_t t3 = (t2 + 1) / 2,          f3 = (f2 + 1) / 2;
    int64_t wide = a.channels * f3;
    int64_t nd = n * d;

    int64_t in_off   = enc_base + 0;
    int64_t ca_off   = enc_base + p.input;
    int64_t cb_off   = enc_base + p.input + p.conv;
    int64_t h_off    = enc_base + p.h;
    int64_t a_off    = enc_base + p.a;
    int64_t b_off    = enc_base + p.b;
    int64_t q_off    = enc_base + p.q;
    int64_t k_off    = enc_base + p.k;
    int64_t v_off    = enc_base + p.v;
    int64_t ctx_off  = enc_base + p.ctx;
    int64_t pos_off  = enc_base + p.p;
    int64_t rp_off   = enc_base + p.rp;
    int64_t two_off  = enc_base + p.two;
    int64_t g_off    = enc_base + p.g;
    int64_t cv_off   = enc_base + p.c;

    PmBatch batch = NULL;
    if (pm_begin(&batch) != PM_OK) {
        set_err(err, errcap, "begin Parakeet .pq8 Metal encoder", NULL);
        return 0;
    }

    PmArg feat_args[4] = {
        arg_i(feat_frames), arg_i(a.mels),
        view_f32(m->work_buf, raw_in_off, p.input),
        view_f32(m->work_buf, in_off, p.input)
    };
    int ok = pm_launch(batch, m->kernels[K_FEATURE], p.input, 1, 256, feat_args, 4) == PM_OK;
    ok = ok && launch_conv(batch, m, feat_frames, a.mels, 1, a.channels, 1, 3, 2, 1, in_off, m->sub.conv0_w, m->sub.conv0_b, ca_off);
    ok = ok && launch_1v(batch, m->kernels[K_RELU], m->work_buf, ca_off, p.conv);
    ok = ok && launch_conv(batch, m, t1, f1, a.channels, a.channels, a.channels, 3, 2, 1, ca_off, m->sub.dw1_w, m->sub.dw1_b, cb_off);
    ok = ok && launch_conv(batch, m, t2, f2, a.channels, a.channels, 1, 1, 1, 0, cb_off, m->sub.pw1_w, m->sub.pw1_b, ca_off);
    ok = ok && launch_1v(batch, m->kernels[K_RELU], m->work_buf, ca_off, a.channels * t2 * f2);
    ok = ok && launch_conv(batch, m, t2, f2, a.channels, a.channels, a.channels, 3, 2, 1, ca_off, m->sub.dw2_w, m->sub.dw2_b, cb_off);
    ok = ok && launch_conv(batch, m, t3, f3, a.channels, a.channels, 1, 1, 1, 0, cb_off, m->sub.pw2_w, m->sub.pw2_b, ca_off);
    ok = ok && launch_1v(batch, m->kernels[K_RELU], m->work_buf, ca_off, a.channels * t3 * f3);

    PmArg gat_args[5] = {
        arg_i(n), arg_i(f3), arg_i(a.channels),
        view_f32(m->work_buf, ca_off, n * wide),
        view_f32(m->work_buf, cb_off, n * wide)
    };
    ok = ok && pm_launch(batch, m->kernels[K_GATHER], n * wide, 1, 256, gat_args, 5) == PM_OK;
    ok = ok && launch_linear_q8(batch, m, n, wide, d, 0, 1, cb_off, m->sub.out_q8_blk, m->sub.out_b, h_off);
    if (a.xscale) {
        PmArg sc_args[2] = { arg_f(sqrtf((float)d)), view_f32(m->work_buf, h_off, nd) };
        ok = ok && pm_launch(batch, m->kernels[K_SCALE], nd, 1, 256, sc_args, 2) == PM_OK;
    }

    for (int64_t layer = 0; layer < a.enc_layers && ok; layer++) {
        coax_t_Pq8LayerAt l = pq8_parakeet_layer_at(a, layer);
        /* FF1 */
        ok = ok && launch_norm(batch, m, n, d, h_off, l.ff1_norm, a_off);
        ok = ok && launch_linear_q8(batch, m, n, d, a.ff_hidden, 1, 1, a_off, l.ff1_w1_blk, l.ff1_b1, b_off);
        ok = ok && launch_linear_q8(batch, m, n, a.ff_hidden, d, 0, 1, b_off, l.ff1_w2_blk, l.ff1_b2, ctx_off);
        ok = ok && launch_add(batch, m, nd, 0.5f, ctx_off, h_off);

        /* Rel-pos MHA */
        ok = ok && launch_norm(batch, m, n, d, h_off, l.att_norm, a_off);
        ok = ok && launch_linear_q8(batch, m, n, d, d, 0, 1, a_off, l.att_q_blk, l.att_bq, q_off);
        ok = ok && launch_linear_q8(batch, m, n, d, d, 0, 1, a_off, l.att_k_blk, l.att_bk, k_off);
        ok = ok && launch_linear_q8(batch, m, n, d, d, 0, 1, a_off, l.att_v_blk, l.att_bv, v_off);
        ok = ok && launch_linear_q8(batch, m, 2 * n - 1, d, d, 0, 0, pos_off, l.att_pos_blk, 0, rp_off);

        PmArg att_args[11] = {
            arg_i(n), arg_i(d), arg_i(a.heads), arg_i(0), arg_i(d),
            view_f32(m->work_buf, q_off, nd),
            view_f32(m->work_buf, k_off, nd),
            view_f32(m->work_buf, v_off, nd),
            view_f32(m->work_buf, rp_off, (2 * n - 1) * d),
            view_f32(m->f32_buf, l.att_u, 2 * d),
            view_f32(m->work_buf, ctx_off, nd)
        };
        ok = ok && pm_launch(batch, m->kernels[K_ATTEND], n * a.heads, 128, 128, att_args, 11) == PM_OK;
        ok = ok && launch_linear_q8(batch, m, n, d, d, 0, 1, ctx_off, l.att_o_blk, l.att_bo, a_off);
        ok = ok && launch_add(batch, m, nd, 1.0f, a_off, h_off);

        /* Conv module */
        ok = ok && launch_norm(batch, m, n, d, h_off, l.conv_norm, a_off);
        ok = ok && launch_linear_q8(batch, m, n, d, 2 * d, 0, 1, a_off, l.conv_pw1_blk, l.conv_bpw1, two_off);
        PmArg glu_args[3] = {
            arg_i(d),
            view_f32(m->work_buf, two_off, 2 * nd),
            view_f32(m->work_buf, g_off, nd)
        };
        ok = ok && pm_launch(batch, m->kernels[K_GLU], nd, 1, 256, glu_args, 3) == PM_OK;
        PmArg dw_args[8] = {
            arg_i(n), arg_i(d), arg_i(a.conv_kernel),
            view_f32(m->work_buf, g_off, nd),
            view_f32(m->f32_buf, l.conv_dw_w, d * a.conv_kernel),
            view_f32(m->f32_buf, l.conv_dw_b, d),
            view_f32(m->f32_buf, l.conv_bn, 4 * d),
            view_f32(m->work_buf, cv_off, nd)
        };
        ok = ok && pm_launch(batch, m->kernels[K_DWBN], nd, 1, 256, dw_args, 8) == PM_OK;
        ok = ok && launch_linear_q8(batch, m, n, d, d, 0, 1, cv_off, l.conv_pw2_blk, l.conv_bpw2, a_off);
        ok = ok && launch_add(batch, m, nd, 1.0f, a_off, h_off);

        /* FF2 + final layer norm */
        ok = ok && launch_norm(batch, m, n, d, h_off, l.ff2_norm, a_off);
        ok = ok && launch_linear_q8(batch, m, n, d, a.ff_hidden, 1, 1, a_off, l.ff2_w1_blk, l.ff2_b1, b_off);
        ok = ok && launch_linear_q8(batch, m, n, a.ff_hidden, d, 0, 1, b_off, l.ff2_w2_blk, l.ff2_b2, ctx_off);
        ok = ok && launch_add(batch, m, nd, 0.5f, ctx_off, h_off);
        ok = ok && launch_norm(batch, m, n, d, h_off, l.out_norm, a_off);
        ok = ok && launch_copy(batch, m, nd, a_off, h_off);
    }

    /* Fuse encoder joint projection + initial blank LSTM step into the same command buffer! */
    ok = ok && launch_linear_q8(batch, m, n, d, J, 0, 1, h_off, m->dec.enc_w_blk, m->dec.enc_b, proj_off);
    int64_t hc_cnt = 2 * a.pred_layers * P;
    ok = ok && launch_1v(batch, m->kernels[K_ZERO], m->work_buf, dec_base, hc_cnt);
    ok = ok && encode_predict_step(
        batch, m, a.vocab_size,
        dec_base + hc_cnt, dec_base, dec_base + a.pred_layers * P,
        dec_base + hc_cnt + P, dec_base + hc_cnt + P + 2 * J + outputs
    );

    double gpu_s = 0.0;
    PmStatus st = pm_wait(batch, &gpu_s);
    if (!ok || st != PM_OK) {
        set_err(err, errcap, "execute Parakeet .pq8 Metal encoder", NULL);
        return 0;
    }

    if (!pkf_output_valid(s, feat_frames, (coax_v_f32){ m->work_ptr + h_off, nd })) {
        set_err(err, errcap, "validate Parakeet .pq8 Metal encoded frames", "non-finite or out-of-range");
        return 0;
    }
    if (out_encoded) {
        memcpy(out_encoded, m->work_ptr + h_off, (size_t)nd * sizeof(float));
    }

    return run_gpu_tdt_loop(m, n, proj_off, dec_base, out_tokens, out_frames, max_tokens, out_written, err, errcap);
}

int pk_pq8_metal_decode_only(
    pk_pq8_metal *m,
    const float *encoded, int64_t enc_frames,
    int64_t *out_tokens, int64_t *out_frames, int64_t max_tokens,
    int64_t *out_written,
    char *err, size_t errcap
) {
    coax_t_Pq8Arch a = m->hdr.arch;
    int64_t d = a.enc_dim, J = a.joint_dim, P = a.pred_dim, outputs = m->dec.outputs;
    int64_t enc_off  = 0;
    int64_t proj_off = enc_frames * d;
    int64_t dec_base = proj_off + enc_frames * J;
    int64_t hc_cnt   = 2 * a.pred_layers * P;
    int64_t total    = dec_base + hc_cnt + P + 2 * J + outputs + 4 * P + 8;

    if (!ensure_work(m, total, err, errcap)) return 0;
    memcpy(m->work_ptr + enc_off, encoded, (size_t)(enc_frames * d) * sizeof(float));

    PmBatch batch = NULL;
    if (pm_begin(&batch) != PM_OK) {
        set_err(err, errcap, "begin GPU TDT decode", NULL);
        return 0;
    }
    int ok = launch_linear_q8(batch, m, enc_frames, d, J, 0, 1, enc_off, m->dec.enc_w_blk, m->dec.enc_b, proj_off)
          && launch_1v(batch, m->kernels[K_ZERO], m->work_buf, dec_base, hc_cnt)
          && encode_predict_step(
                batch, m, a.vocab_size,
                dec_base + hc_cnt, dec_base, dec_base + a.pred_layers * P,
                dec_base + hc_cnt + P, dec_base + hc_cnt + P + 2 * J + outputs
             );
    double gpu_s = 0.0;
    PmStatus st = pm_wait(batch, &gpu_s);
    if (!ok || st != PM_OK) {
        set_err(err, errcap, "prepare GPU TDT decode", NULL);
        return 0;
    }
    return run_gpu_tdt_loop(m, enc_frames, proj_off, dec_base, out_tokens, out_frames, max_tokens, out_written, err, errcap);
}

int pk_pq8_metal_project_enc(
    pk_pq8_metal *m,
    const float *encoded, int64_t enc_frames,
    float *out_proj
) {
    coax_t_Pq8Arch a = m->hdr.arch;
    int64_t d = a.enc_dim, J = a.joint_dim;
    int64_t enc_off = 0, proj_off = enc_frames * d;
    char err[128];
    if (!ensure_work(m, proj_off + enc_frames * J, err, sizeof(err))) return 0;
    memcpy(m->work_ptr + enc_off, encoded, (size_t)(enc_frames * d) * sizeof(float));
    PmBatch batch = NULL;
    if (pm_begin(&batch) != PM_OK) return 0;
    int ok = launch_linear_q8(batch, m, enc_frames, d, J, 0, 1, enc_off, m->dec.enc_w_blk, m->dec.enc_b, proj_off);
    double gpu_s = 0.0;
    if (!ok || pm_wait(batch, &gpu_s) != PM_OK) return 0;
    memcpy(out_proj, m->work_ptr + proj_off, (size_t)(enc_frames * J) * sizeof(float));
    return 1;
}

#endif
