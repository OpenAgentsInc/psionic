/* File/memory/mutex/Metal/CUDA/NEON effects for causal 160 ms streaming ASR.
 * Arithmetic, extents, cache movement, decoder decisions and transcript
 * admission are generated from Coax (psionic/lib/incremental/). */
#define _POSIX_C_SOURCE 200809L
#ifdef __APPLE__
#define _DARWIN_C_SOURCE 1
#define __STDC_WANT_LIB_EXT1__ 1
#endif
#include "incremental-runtime.h"
#include "psionic-incremental.h"
#if defined(PSIONIC_INCREMENTAL_METAL)
#include "incremental-metal-source.h"
#include "metal-host.h"
#elif defined(PSIONIC_INCREMENTAL_CUDA)
#include "incremental-cuda-source.h"
#include "cuda-host.h"
#endif
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#ifndef O_CLOEXEC
#define O_CLOEXEC 0
#endif

#define IAS_HEADER_BYTES_EXT (ias_extents().header)
#define IAS_WEIGHT_COUNT_EXT (ias_extents().weights)
#define IAS_WORK_EXT         (ias_extents().work)
#define IAS_STATE_EXT        (ias_extents().state)
#define IAS_H_EXT            (ias_extents().encoded)
#define IAS_PROJ_EXT         (ias_extents().projected)
#define IAS_MAX_WORKERS      8

typedef struct {
    int64_t rows;
    int64_t ni;
    int64_t no;
    int bias;
    const int8_t *x_codes;
    const float *x_scales;
    const int8_t *w_codes;
    const uint16_t *w_scales;
    const float *b;
    float *y;
} ias_neon_job;

struct psionic_incremental {
    pthread_mutex_t lock;
    void *file, *json;
    size_t file_n, json_n;
    int is_pq8;
    coax_t_Pq8Header pq8_hdr;
    const float *pq8_wf;
    const int8_t *pq8_wc;
    const uint16_t *pq8_ws;

    coax_t_IasStream stream_state;
    float *work, *state;
    float *cpu_work, *cpu_state;
    int8_t *act_codes;
    float *act_scales;
    size_t act_cap;
    double *bank, *window;
    coax_t_JvNode *nodes;
    uint8_t *vocab_bytes;
    coax_string pieces[1024];

    int backend_mode; /* 0 = CPU/NEON, 1 = Metal, 2 = CUDA */
    int has_gpu;
    int gpu_gate_open;
    int64_t bg_drain_count;

#if defined(PSIONIC_INCREMENTAL_METAL)
    PmModule m_mod;
    PmKernel m_kernels[18];
    PmBuffer m_f32_buf;
    PmBuffer m_q8_buf;
    PmBuffer m_scale_buf;
    PmBuffer m_work_buf;
    PmBuffer m_state_buf;
    PmBatch m_batch;
    const float *m_base[3];
    int64_t m_count[3];
    PmBuffer m_bufs[3];
#elif defined(PSIONIC_INCREMENTAL_CUDA)
    PcModule module;
    PcStream gpu_stream;
    PcKernel kernels[18];
    PcBuffer buffers[3];
    PcBuffer q8_buf;
    PcBuffer scale_buf;
    const float *base[3];
    int64_t count[3];
    PcBuffer staged[2];
    int staging, staged_view;
    uint64_t resident_words;
#endif

    /* Persistent ARM64 +dotprod NEON worker pool */
    int n_threads;
    pthread_t workers[IAS_MAX_WORKERS - 1];
    pthread_mutex_t pool_mu;
    pthread_cond_t pool_wake;
    pthread_cond_t pool_done;
    unsigned long pool_gen;
    int pool_pending;
    int pool_stop;
    ias_neon_job pool_job;

    char error[512];
};

static _Thread_local psionic_incremental *active;
static const char *const kernel_names[18] = {
    "ias_k_dense", "wd_norm", "ias_k_sub", "ias_k_save_sub", "ias_k_point",
    "ias_k_gather", "ias_k_glu", "ias_k_dw", "ias_k_silu", "ias_k_relu",
    "ias_k_add", "ias_k_copy", "ias_k_zero", "ias_k_attend", "ias_k_cell",
    "ias_k_dense_q8", "ias_k_embed_q8", "ias_k_attend_g"
};

static coax_v_t_IasStream sv(psionic_incremental *p) { return (coax_v_t_IasStream){ &p->stream_state, 1 }; }
static coax_v_f32 fv(float *p, int64_t n) { return (coax_v_f32){ p, n }; }
static coax_v_f32 f32_weights(psionic_incremental *p) {
    if (p->is_pq8) return fv((float *)p->pq8_wf, p->pq8_hdr.f32_count);
    return fv((float *)((uint8_t *)p->file + IAS_HEADER_BYTES_EXT), IAS_WEIGHT_COUNT_EXT);
}

static void wipe(void *p, size_t n) {
    if (!p || !n) return;
#ifdef __APPLE__
    (void)memset_s(p, n, 0, n);
#else
    memset(p, 0, n);
    __asm__ __volatile__("" : : "r"(p) : "memory");
#endif
}

static int map_path_ro(const char *path, void **data, size_t *n) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    struct stat st;
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0) {
        close(fd);
        return 0;
    }
    *n = (size_t)st.st_size;
    void *p = mmap(NULL, *n, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return 0;
    *data = p;
    return 1;
}

static int map_input(const char *dir, const char *name, void **data, size_t *n) {
    char path[4096];
    if (snprintf(path, sizeof path, "%s/%s", dir, name) >= (int)sizeof path) return 0;
    return map_path_ro(path, data, n);
}

/* ---- ARM64 +dotprod NEON & portable CPU execution ---- */
static inline float ias_f16_host(uint16_t h) {
#if defined(__aarch64__)
    uint16x4_t hv = vdup_n_u16(h);
    return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(hv)), 0);
#else
    return pq8_f16_to_f32(h);
#endif
}

static void ias_quantize_act(const float *x, int64_t rows, int64_t cols, int8_t *out_q, float *out_s) {
    int64_t n_blk = (rows * cols) / 32;
#if defined(__aarch64__)
    const float32x4_t vp = vdupq_n_f32(127.0f), vn = vdupq_n_f32(-127.0f);
    for (int64_t b = 0; b < n_blk; b++) {
        const float *sp = x + b * 32;
        int8_t *dp = out_q + b * 32;
        float32x4_t m0 = vabsq_f32(vld1q_f32(sp + 0)),  m1 = vabsq_f32(vld1q_f32(sp + 4));
        float32x4_t m2 = vabsq_f32(vld1q_f32(sp + 8)),  m3 = vabsq_f32(vld1q_f32(sp + 12));
        float32x4_t m4 = vabsq_f32(vld1q_f32(sp + 16)), m5 = vabsq_f32(vld1q_f32(sp + 20));
        float32x4_t m6 = vabsq_f32(vld1q_f32(sp + 24)), m7 = vabsq_f32(vld1q_f32(sp + 28));
        m0 = vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3));
        m4 = vmaxq_f32(vmaxq_f32(m4, m5), vmaxq_f32(m6, m7));
        float sc = vmaxvq_f32(vmaxq_f32(m0, m4)) / 127.0f;
        out_s[b] = sc;
        if (sc == 0.0f) {
            vst1q_s8(dp, vdupq_n_s8(0));
            vst1q_s8(dp + 16, vdupq_n_s8(0));
        } else {
            float32x4_t vinv = vdupq_n_f32(1.0f / sc);
            for (int h = 0; h < 2; h++) {
                const float *p = sp + h * 16;
                float32x4_t f0 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(p + 0), vinv), vn), vp);
                float32x4_t f1 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(p + 4), vinv), vn), vp);
                float32x4_t f2 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(p + 8), vinv), vn), vp);
                float32x4_t f3 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(p + 12), vinv), vn), vp);
                int16x8_t s01 = vcombine_s16(vqmovn_s32(vcvtaq_s32_f32(f0)), vqmovn_s32(vcvtaq_s32_f32(f1)));
                int16x8_t s23 = vcombine_s16(vqmovn_s32(vcvtaq_s32_f32(f2)), vqmovn_s32(vcvtaq_s32_f32(f3)));
                vst1q_s8(dp + h * 16, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
            }
        }
    }
#else
    (void)n_blk;
    pq8_quantize_act_blocks(
        (coax_rv_f32){ x, rows * cols },
        (coax_v_s8){ out_q, rows * cols },
        (coax_v_f32){ out_s, (rows * cols) / 32 }
    );
#endif
}

static void ias_exec_neon_slice(const ias_neon_job *j, int64_t c_lo, int64_t c_hi) {
    int64_t rows = j->rows, ni = j->ni, no = j->no, row_blk = ni / 32;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    int64_t c = c_lo;
    for (; c + 4 <= c_hi; c += 4) {
        const int8_t *w0 = j->w_codes + (c + 0) * ni;
        const int8_t *w1 = j->w_codes + (c + 1) * ni;
        const int8_t *w2 = j->w_codes + (c + 2) * ni;
        const int8_t *w3 = j->w_codes + (c + 3) * ni;
        const uint16_t *s0 = j->w_scales + (c + 0) * row_blk;
        const uint16_t *s1 = j->w_scales + (c + 1) * row_blk;
        const uint16_t *s2 = j->w_scales + (c + 2) * row_blk;
        const uint16_t *s3 = j->w_scales + (c + 3) * row_blk;
        float32x4_t vb = j->bias ? vld1q_f32(j->b + c) : vdupq_n_f32(0.0f);

        int64_t r = 0;
        for (; r + 2 <= rows; r += 2) {
            float32x4_t acc0 = vb, acc1 = vb;
            const int8_t *x0 = j->x_codes + (r + 0) * ni;
            const int8_t *x1 = j->x_codes + (r + 1) * ni;
            const float *xs0 = j->x_scales + (r + 0) * row_blk;
            const float *xs1 = j->x_scales + (r + 1) * row_blk;
            for (int64_t sb = 0; sb < row_blk; sb++) {
                int64_t off = sb * 32;
                uint16_t h4[4] = { s0[sb], s1[sb], s2[sb], s3[sb] };
                float32x4_t vws = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(h4)));
                int8x16_t w0a = vld1q_s8(w0 + off), w0b = vld1q_s8(w0 + off + 16);
                int8x16_t w1a = vld1q_s8(w1 + off), w1b = vld1q_s8(w1 + off + 16);
                int8x16_t w2a = vld1q_s8(w2 + off), w2b = vld1q_s8(w2 + off + 16);
                int8x16_t w3a = vld1q_s8(w3 + off), w3b = vld1q_s8(w3 + off + 16);

                int8x16_t x0a = vld1q_s8(x0 + off), x0b = vld1q_s8(x0 + off + 16);
                int32x4_t d00 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0a, x0a), w0b, x0b);
                int32x4_t d01 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1a, x0a), w1b, x0b);
                int32x4_t d02 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w2a, x0a), w2b, x0b);
                int32x4_t d03 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w3a, x0a), w3b, x0b);
                int32x4_t sum0 = vpaddq_s32(vpaddq_s32(d00, d01), vpaddq_s32(d02, d03));
                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(sum0), vmulq_n_f32(vws, xs0[sb]));

                int8x16_t x1a = vld1q_s8(x1 + off), x1b = vld1q_s8(x1 + off + 16);
                int32x4_t d10 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0a, x1a), w0b, x1b);
                int32x4_t d11 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1a, x1a), w1b, x1b);
                int32x4_t d12 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w2a, x1a), w2b, x1b);
                int32x4_t d13 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w3a, x1a), w3b, x1b);
                int32x4_t sum1 = vpaddq_s32(vpaddq_s32(d10, d11), vpaddq_s32(d12, d13));
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(sum1), vmulq_n_f32(vws, xs1[sb]));
            }
            vst1q_f32(j->y + (r + 0) * no + c, acc0);
            vst1q_f32(j->y + (r + 1) * no + c, acc1);
        }
        for (; r < rows; r++) {
            float32x4_t acc = vb;
            const int8_t *xr = j->x_codes + r * ni;
            const float *xsr = j->x_scales + r * row_blk;
            for (int64_t sb = 0; sb < row_blk; sb++) {
                int64_t off = sb * 32;
                uint16_t h4[4] = { s0[sb], s1[sb], s2[sb], s3[sb] };
                float32x4_t vws = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(h4)));
                int8x16_t xa = vld1q_s8(xr + off), xb = vld1q_s8(xr + off + 16);
                int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w0 + off), xa), vld1q_s8(w0 + off + 16), xb);
                int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w1 + off), xa), vld1q_s8(w1 + off + 16), xb);
                int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w2 + off), xa), vld1q_s8(w2 + off + 16), xb);
                int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w3 + off), xa), vld1q_s8(w3 + off + 16), xb);
                int32x4_t s4 = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
                acc = vfmaq_f32(acc, vcvtq_f32_s32(s4), vmulq_n_f32(vws, xsr[sb]));
            }
            vst1q_f32(j->y + r * no + c, acc);
        }
    }
    for (; c < c_hi; c++) {
        float bv = j->bias ? j->b[c] : 0.0f;
        for (int64_t r = 0; r < rows; r++) {
            j->y[r * no + c] = pq8_dot_row_w8a8(
                (coax_rv_s8){ j->w_codes + c * ni, ni },
                (coax_rv_u16){ j->w_scales + c * row_blk, row_blk },
                (coax_rv_s8){ j->x_codes + r * ni, ni },
                (coax_rv_f32){ j->x_scales + r * row_blk, row_blk },
                bv
            );
        }
    }
#else
    for (int64_t c = c_lo; c < c_hi; c++) {
        float bv = j->bias ? j->b[c] : 0.0f;
        for (int64_t r = 0; r < rows; r++) {
            j->y[r * no + c] = pq8_dot_row_w8a8(
                (coax_rv_s8){ j->w_codes + c * ni, ni },
                (coax_rv_u16){ j->w_scales + c * row_blk, row_blk },
                (coax_rv_s8){ j->x_codes + r * ni, ni },
                (coax_rv_f32){ j->x_scales + r * row_blk, row_blk },
                bv
            );
        }
    }
#endif
}

static void *ias_pool_worker(void *arg) {
    intptr_t *pair = (intptr_t *)arg;
    psionic_incremental *p = (psionic_incremental *)pair[0];
    int idx = (int)pair[1];
    free(pair);

    unsigned long seen = 0;
    pthread_mutex_lock(&p->pool_mu);
    for (;;) {
        while (!p->pool_stop && p->pool_gen == seen) {
            pthread_cond_wait(&p->pool_wake, &p->pool_mu);
        }
        if (p->pool_stop) break;
        seen = p->pool_gen;
        ias_neon_job job = p->pool_job;
        int total = p->n_threads;
        pthread_mutex_unlock(&p->pool_mu);

        int64_t groups = (job.no + 3) / 4;
        int64_t g_lo = (groups * idx) / total;
        int64_t g_hi = (groups * (idx + 1)) / total;
        int64_t c_lo = g_lo * 4;
        int64_t c_hi = g_hi * 4 < job.no ? g_hi * 4 : job.no;
        if (c_lo < c_hi) ias_exec_neon_slice(&job, c_lo, c_hi);

        pthread_mutex_lock(&p->pool_mu);
        p->pool_pending--;
        if (p->pool_pending == 0) pthread_cond_signal(&p->pool_done);
    }
    pthread_mutex_unlock(&p->pool_mu);
    return NULL;
}

static int cpu_launch_common(
    int64_t kind, int64_t items,
    int64_t n0, int64_t n1, int64_t n2, int64_t n3, int64_t n4, int64_t n5,
    float scale,
    coax_v_f32 a, coax_v_f32 b, coax_v_f32 c, coax_v_f32 d, coax_v_f32 e, coax_v_f32 f
) {
    switch (kind) {
        case 0: { /* ias_k_dense F32 */
            int64_t rows = n0, ni = n1, no = n2, bias = n3;
            for (int64_t r = 0; r < rows; r++) {
                for (int64_t o = 0; o < no; o++) {
                    float sum = bias ? c.data[o] : 0.0f;
                    const float *wr = b.data + o * ni;
                    const float *xr = a.data + r * ni;
                    for (int64_t k = 0; k < ni; k++) sum += wr[k] * xr[k];
                    d.data[r * no + o] = sum;
                }
            }
            return 1;
        }
        case 1: { /* wd_norm */
            int64_t dim = n0;
            for (int64_t r = 0; r < items; r++) {
                const float *xr = a.data + r * dim;
                float *yr = d.data + r * dim;
                double sum = 0.0;
                for (int64_t k = 0; k < dim; k++) sum += (double)xr[k];
                double mean = sum / (double)dim, vs = 0.0;
                for (int64_t k = 0; k < dim; k++) { double dv = (double)xr[k] - mean; vs += dv * dv; }
                float inv = (float)(1.0 / sqrt(vs / (double)dim + 1e-5));
                for (int64_t k = 0; k < dim; k++) yr[k] = ((xr[k] - (float)mean) * inv) * b.data[k] + c.data[k];
            }
            return 1;
        }
        case 2: { /* ias_k_sub */
            int64_t frames = n0, iw = n1, ic = n2, oc = n3, groups = n4, first = n5;
            int64_t oh = (frames + first) / 2, ow = iw / 2 + 1;
            int64_t per = ic / groups, oc_g = oc / groups;
            for (int64_t it = 0; it < items; it++) {
                int64_t o = it / (oh * ow), t = (it / ow) % oh, fq = it % ow;
                int64_t grp = o / oc_g;
                float v = d.data[o];
                for (int64_t ch = 0; ch < per; ch++) {
                    for (int kt = 0; kt < 3; kt++) {
                        for (int kf = 0; kf < 3; kf++) {
                            int64_t ti = t * 2 + kt - 1 - first;
                            int64_t fi = fq * 2 + kf - 2;
                            int64_t cidx = grp * per + ch;
                            float val = 0.0f;
                            if (fi >= 0 && fi < iw) {
                                if (ti >= 0 && ti < frames) val = a.data[(cidx * frames + ti) * iw + fi];
                                else if (ti == -1 && first == 0) val = b.data[cidx * iw + fi];
                            }
                            v += val * c.data[((o * per + ch) * 3 + kt) * 3 + kf];
                        }
                    }
                }
                e.data[it] = v;
            }
            return 1;
        }
        case 3: { /* ias_k_save_sub */
            int64_t frames = n0, iw = n1;
            for (int64_t it = 0; it < items; it++) {
                int64_t ch = it / iw, fq = it % iw;
                b.data[it] = a.data[(ch * frames + frames - 1) * iw + fq];
            }
            return 1;
        }
        case 4: { /* ias_k_point */
            int64_t frames = n0, iw = n1, ic = n2, oc = n3, hw = frames * iw;
            (void)oc;
            for (int64_t it = 0; it < items; it++) {
                int64_t o = it / hw, at = it % hw;
                float v = c.data[o];
                const float *wo = b.data + o * ic;
                for (int64_t ch = 0; ch < ic; ch++) v += wo[ch] * a.data[ch * hw + at];
                d.data[it] = v;
            }
            return 1;
        }
        case 5: { /* ias_k_gather */
            int64_t frames = n0, iw = n1, channels = n2;
            for (int64_t it = 0; it < items; it++) {
                int64_t t = it / (channels * iw), ch = (it / iw) % channels, fq = it % iw;
                b.data[it] = a.data[(ch * frames + t) * iw + fq];
            }
            return 1;
        }
        case 6: { /* ias_k_glu */
            int64_t dim = n0;
            for (int64_t it = 0; it < items; it++) {
                int64_t t = it / dim, ch = it % dim;
                b.data[it] = a.data[t * 2 * dim + ch] / (1.0f + expf(-a.data[t * 2 * dim + dim + ch]));
            }
            return 1;
        }
        case 7: { /* ias_k_dw */
            int64_t dim = n0;
            for (int64_t it = 0; it < items; it++) {
                int64_t t = it / dim, ch = it % dim;
                float v = 0.0f;
                for (int j = 0; j < 9; j++) v += a.data[(t + j) * dim + ch] * b.data[ch * 9 + j];
                c.data[it] = v;
            }
            return 1;
        }
        case 8: /* ias_k_silu */
            for (int64_t it = 0; it < items; it++) { float v = a.data[it]; a.data[it] = v / (1.0f + expf(-v)); }
            return 1;
        case 9: /* ias_k_relu */
            for (int64_t it = 0; it < items; it++) { float v = a.data[it]; a.data[it] = v > 0.0f ? v : 0.0f; }
            return 1;
        case 10: /* ias_k_add */
            for (int64_t it = 0; it < items; it++) b.data[it] += scale * a.data[it];
            return 1;
        case 11: /* ias_k_copy */
            if (a.data != b.data) memmove(b.data, a.data, (size_t)items * sizeof(float));
            return 1;
        case 12: /* ias_k_zero */
            memset(a.data, 0, (size_t)items * sizeof(float));
            return 1;
        case 13: { /* ias_k_attend */
            int64_t cached = n0, dim = n1, heads = n2;
            int64_t hd = dim / heads, n = cached + 2;
            float inv_sqrt = 1.0f / sqrtf((float)hd);
            for (int64_t it = 0; it < items; it++) {
                int64_t head = it / 2, t = it % 2, at = head * hd;
                float acc[128] = {0}, best = -3.0e38f, total = 0.0f;
                for (int64_t j = 0; j < n; j++) {
                    int64_t rel = 71 - cached - t + j;
                    float score = 0.0f;
                    for (int64_t m = 0; m < hd; m++) {
                        int64_t col = at + m;
                        float qc = a.data[t * dim + col];
                        score += (qc + e.data[col]) * b.data[j * dim + col]
                               + (qc + e.data[dim + col]) * d.data[rel * dim + col];
                    }
                    score *= inv_sqrt;
                    if (score > best) {
                        float fac = expf(best - score);
                        total *= fac;
                        for (int64_t m = 0; m < hd; m++) acc[m] *= fac;
                        best = score;
                    }
                    float prob = expf(score - best);
                    total += prob;
                    for (int64_t m = 0; m < hd; m++) acc[m] += prob * c.data[j * dim + at + m];
                }
                for (int64_t m = 0; m < hd; m++) f.data[t * dim + at + m] = acc[m] / total;
            }
            return 1;
        }
        case 14: { /* ias_k_cell */
            int64_t dim = n0;
            for (int64_t j = 0; j < items; j++) {
                float ig = 1.0f / (1.0f + expf(-a.data[j]));
                float fg = 1.0f / (1.0f + expf(-a.data[dim + j]));
                float gg = tanhf(a.data[2 * dim + j]);
                float og = 1.0f / (1.0f + expf(-a.data[3 * dim + j]));
                float cn = fg * b.data[j] + ig * gg;
                b.data[j] = cn;
                c.data[j] = og * tanhf(cn);
            }
            return 1;
        }
        default:
            return 0;
    }
}

#if defined(PSIONIC_INCREMENTAL_METAL)
static int metal_fail(psionic_incremental *p, const char *op) {
    snprintf(p->error, sizeof p->error, "%s: %s", op, pm_log());
    return 0;
}

static int metal_flush_batch(psionic_incremental *p) {
    if (!p->m_batch) return 1;
    double sec = 0.0;
    PmBatch b = p->m_batch;
    p->m_batch = NULL;
    return pm_wait(b, &sec) == PM_OK ? 1 : metal_fail(p, "wait incremental Metal batch");
}

static int metal_ensure_batch(psionic_incremental *p) {
    if (p->m_batch) return 1;
    return pm_begin(&p->m_batch) == PM_OK ? 1 : metal_fail(p, "begin incremental Metal batch");
}

static int metal_bind_f32(psionic_incremental *p, coax_v_f32 x, PmArg *out) {
    if (x.count < 0) return 0;
    if (x.count == 0) {
        *out = (PmArg){ .kind = PM_ARG_VIEW, .buffer = p->m_bufs[0], .offset = 0, .count = 1 };
        return 1;
    }
    uintptr_t at = (uintptr_t)x.data;
    for (int i = 0; i < 3; i++) {
        uintptr_t base = (uintptr_t)p->m_base[i];
        if (p->m_bufs[i] && at >= base && (at - base) % 4 == 0) {
            uint64_t off = (at - base) / 4;
            if (off <= (uint64_t)p->m_count[i] && (uint64_t)x.count <= (uint64_t)p->m_count[i] - off) {
                *out = (PmArg){ .kind = PM_ARG_VIEW, .buffer = p->m_bufs[i], .offset = (int64_t)(off * 4), .count = x.count };
                return 1;
            }
        }
    }
    snprintf(p->error, sizeof p->error, "Metal view outside incremental arenas");
    return 0;
}
#elif defined(PSIONIC_INCREMENTAL_CUDA)
static int cuda_fail(psionic_incremental *p, const char *op) {
    snprintf(p->error, sizeof p->error, "%s: %s", op, pc_log());
    return 0;
}

static int cuda_bind_f32(psionic_incremental *p, coax_v_f32 x, PcArg *a) {
    if (x.count < 0) return 0;
    if (x.count == 0) {
        *a = (PcArg){ .kind = PC_ARG_VIEW, .data = p->buffers[0], .count = 1 };
        return 1;
    }
    uintptr_t at = (uintptr_t)x.data;
    for (int i = 0; i < 3; i++) {
        uintptr_t b = (uintptr_t)p->base[i];
        if (at >= b && (at - b) % 4 == 0) {
            uint64_t off = (at - b) / 4;
            if (off <= (uint64_t)p->count[i] && (uint64_t)x.count <= (uint64_t)p->count[i] - off) {
                if (i == 0 && p->staging && off + (uint64_t)x.count > p->resident_words) {
                    if (p->staged_view >= 2 || (uint64_t)x.count > 5000000) return 0;
                    PcBuffer target = p->staged[p->staged_view++];
                    if (x.count && pc_upload(target, x.data, (size_t)x.count * 4, p->gpu_stream) != PC_OK) {
                        return cuda_fail(p, "stage original weights");
                    }
                    *a = (PcArg){ .kind = PC_ARG_VIEW, .data = target, .count = x.count };
                    return 1;
                }
                *a = (PcArg){ .kind = PC_ARG_VIEW, .data = p->buffers[i] + off * 4, .count = x.count };
                return 1;
            }
        }
    }
    snprintf(p->error, sizeof p->error, "Coax GPU view outside the owned arenas");
    return 0;
}
#endif

_Bool ias_launch(
    int64_t kind, int64_t items,
    int64_t n0, int64_t n1, int64_t n2, int64_t n3, int64_t n4, int64_t n5,
    float scale,
    coax_v_f32 a, coax_v_f32 b, coax_v_f32 c, coax_v_f32 d, coax_v_f32 e, coax_v_f32 f
) {
    psionic_incremental *p = active;
    if (!p || kind < 0 || kind >= 15 || items < 1) return 0;

    if (!p->gpu_gate_open || p->backend_mode == 0) {
        return cpu_launch_common(kind, items, n0, n1, n2, n3, n4, n5, scale, a, b, c, d, e, f);
    }

#if defined(PSIONIC_INCREMENTAL_METAL)
    if (p->backend_mode == 1) {
        /* Once the 24-layer .pq8 encoder command buffer has flushed, run tiny M=1 RNNT
         * elementwise/cell steps directly in Apple Unified Memory (StorageModeShared)
         * instead of paying 3-5 extra synchronous MTLCommandBuffer roundtrips per chunk. */
        if (p->is_pq8 && p->m_batch == NULL && ((kind >= 8 && kind <= 11) || kind == 14) && items <= 4096) {
            return cpu_launch_common(kind, items, n0, n1, n2, n3, n4, n5, scale, a, b, c, d, e, f);
        }
        if (!metal_ensure_batch(p)) return 0;
        static const int ints[15]  = { 4, 1, 6, 2, 4, 3, 1, 1, 0, 0, 0, 0, 0, 3, 1 };
        static const int views[15] = { 4, 4, 5, 2, 4, 2, 2, 3, 1, 1, 2, 2, 1, 6, 3 };
        int64_t ns[6] = { n0, n1, n2, n3, n4, n5 };
        coax_v_f32 vs[6] = { a, b, c, d, e, f };
        PmArg args[13];
        int n = 0;
        for (int i = 0; i < ints[kind]; i++) args[n++] = (PmArg){ .kind = PM_ARG_INT, .i = ns[i] };
        if (kind == 10) args[n++] = (PmArg){ .kind = PM_ARG_F32, .f = scale };
        for (int i = 0; i < views[kind]; i++) {
            if (!metal_bind_f32(p, vs[i], &args[n++])) return 0;
        }
        int k_idx = (kind == 13 && p->is_pq8) ? 17 : kind;
        int lanes = (kind == 0 || kind == 1 || k_idx == 17) ? 128 : 1;
        int block = (kind == 0 || kind == 1 || k_idx == 17) ? 128 : 256;
        return pm_launch(p->m_batch, p->m_kernels[k_idx], items, lanes, block, args, n) == PM_OK
               ? 1 : metal_fail(p, "launch incremental Metal kernel");
    }
#elif defined(PSIONIC_INCREMENTAL_CUDA)
    if (p->backend_mode == 2) {
        p->staged_view = 0;
        static const int ints[15]  = { 4, 1, 6, 2, 4, 3, 1, 1, 0, 0, 0, 0, 0, 3, 1 };
        static const int views[15] = { 4, 4, 5, 2, 4, 2, 2, 3, 1, 1, 2, 2, 1, 6, 3 };
        int64_t ns[6] = { n0, n1, n2, n3, n4, n5 };
        coax_v_f32 vs[6] = { a, b, c, d, e, f };
        PcArg args[13];
        int n = 0;
        for (int i = 0; i < ints[kind]; i++) args[n++] = (PcArg){ .kind = PC_ARG_INT, .i = ns[i] };
        if (kind == 10) args[n++] = (PcArg){ .kind = PC_ARG_F32, .f = scale };
        for (int i = 0; i < views[kind]; i++) {
            if (!cuda_bind_f32(p, vs[i], &args[n++])) return 0;
        }
        int k_idx = (kind == 13 && p->is_pq8) ? 17 : kind;
        PcStatus s = (kind == 0 || kind == 1 || k_idx == 17)
            ? pc_launch_warps(p->kernels[k_idx], items * 4, 128, args, n, p->gpu_stream)
            : pc_launch(p->kernels[k_idx], items, 256, args, n, p->gpu_stream);
        return s == PC_OK ? 1 : cuda_fail(p, "launch generated incremental kernel");
    }
#endif
    return 0;
}

_Bool ias_launch_q8(
    int64_t rows, int64_t ni, int64_t no, int64_t bias,
    coax_v_f32 x, int64_t blk_base, coax_v_f32 wf, int64_t bt, coax_v_f32 y
) {
    psionic_incremental *p = active;
    if (!p || !p->is_pq8 || rows < 1 || ni < 32 || no < 1) return 0;
    int64_t n_blk = (no * ni) / 32;

    int use_neon_uma = (!p->gpu_gate_open || p->backend_mode == 0);
#if defined(PSIONIC_INCREMENTAL_METAL)
    if (!use_neon_uma && p->backend_mode == 1 && rows == 1) {
        if (p->m_batch && !metal_flush_batch(p)) return 0;
        use_neon_uma = 1;
    }
#endif
    if (use_neon_uma) {
        size_t need_act = (size_t)(rows * ni);
        if (p->act_cap < need_act) return 0;
        ias_quantize_act(x.data, rows, ni, p->act_codes, p->act_scales);
        ias_neon_job job = {
            .rows = rows, .ni = ni, .no = no, .bias = (int)bias,
            .x_codes = p->act_codes, .x_scales = p->act_scales,
            .w_codes = p->pq8_wc + blk_base * 32,
            .w_scales = p->pq8_ws + blk_base,
            .b = bias ? (wf.data + bt) : NULL,
            .y = y.data
        };
        if (p->n_threads <= 1 || rows * no < 4096) {
            ias_exec_neon_slice(&job, 0, no);
            return 1;
        }
        pthread_mutex_lock(&p->pool_mu);
        p->pool_job = job;
        p->pool_pending = p->n_threads - 1;
        p->pool_gen++;
        pthread_cond_broadcast(&p->pool_wake);
        pthread_mutex_unlock(&p->pool_mu);

        int64_t groups = (no + 3) / 4;
        int64_t g_hi = groups / p->n_threads;
        int64_t c_hi = g_hi * 4 < no ? g_hi * 4 : no;
        if (c_hi > 0) ias_exec_neon_slice(&job, 0, c_hi);

        pthread_mutex_lock(&p->pool_mu);
        while (p->pool_pending > 0) pthread_cond_wait(&p->pool_done, &p->pool_mu);
        pthread_mutex_unlock(&p->pool_mu);
        return 1;
    }

    int64_t items = ((rows + 1) / 2) * ((no + 7) / 8);
#if defined(PSIONIC_INCREMENTAL_METAL)
    if (p->backend_mode == 1) {
        if (!metal_ensure_batch(p)) return 0;
        PmArg ax, ab, ay;
        if (!metal_bind_f32(p, x, &ax) || !metal_bind_f32(p, y, &ay)) return 0;
        coax_v_f32 b_slice = bias ? (coax_v_f32){ wf.data + bt, no } : (coax_v_f32){ wf.data, 1 };
        if (!metal_bind_f32(p, b_slice, &ab)) return 0;
        PmArg args[9] = {
            { .kind = PM_ARG_INT, .i = rows },
            { .kind = PM_ARG_INT, .i = ni },
            { .kind = PM_ARG_INT, .i = no },
            { .kind = PM_ARG_INT, .i = bias },
            ax,
            { .kind = PM_ARG_VIEW, .buffer = p->m_q8_buf, .offset = blk_base * 32, .count = n_blk * 8 },
            { .kind = PM_ARG_VIEW, .buffer = p->m_scale_buf, .offset = blk_base * 2, .count = n_blk },
            ab,
            ay
        };
        return pm_launch(p->m_batch, p->m_kernels[15], items, 128, 128, args, 9) == PM_OK
               ? 1 : metal_fail(p, "launch ias_k_dense_q8 Metal");
    }
#elif defined(PSIONIC_INCREMENTAL_CUDA)
    if (p->backend_mode == 2) {
        PcArg ax, ab, ay;
        if (!cuda_bind_f32(p, x, &ax) || !cuda_bind_f32(p, y, &ay)) return 0;
        coax_v_f32 b_slice = bias ? (coax_v_f32){ wf.data + bt, no } : (coax_v_f32){ wf.data, 1 };
        if (!cuda_bind_f32(p, b_slice, &ab)) return 0;
        PcArg args[9] = {
            { .kind = PC_ARG_INT, .i = rows },
            { .kind = PC_ARG_INT, .i = ni },
            { .kind = PC_ARG_INT, .i = no },
            { .kind = PC_ARG_INT, .i = bias },
            ax,
            { .kind = PC_ARG_VIEW, .data = p->q8_buf + (uint64_t)blk_base * 32, .count = n_blk * 8 },
            { .kind = PC_ARG_VIEW, .data = p->scale_buf + (uint64_t)blk_base * 2, .count = n_blk },
            ab,
            ay
        };
        return pc_launch_warps(p->kernels[15], items * 4, 128, args, 9, p->gpu_stream) == PC_OK
               ? 1 : cuda_fail(p, "launch ias_k_dense_q8 CUDA");
    }
#endif
    return 0;
}

_Bool ias_embed_q8(int64_t token, int64_t pred_dim, int64_t blk_base, coax_v_f32 x) {
    psionic_incremental *p = active;
    if (!p || !p->is_pq8 || token < 0 || token > 1024 || pred_dim != 640 || x.count < pred_dim) return 0;

    int use_host_embed = (!p->gpu_gate_open || p->backend_mode == 0);
#if defined(PSIONIC_INCREMENTAL_METAL)
    if (!use_host_embed && p->backend_mode == 1) {
        if (p->m_batch && !metal_flush_batch(p)) return 0;
        use_host_embed = 1;
    }
#endif
    if (use_host_embed) {
        int64_t rb = pred_dim / 32;
        int64_t eb = blk_base + token * rb;
        for (int64_t b = 0; b < rb; b++) {
            float sc = ias_f16_host(p->pq8_ws[eb + b]);
            const int8_t *src = p->pq8_wc + (eb + b) * 32;
            for (int k = 0; k < 32; k++) x.data[b * 32 + k] = (float)src[k] * sc;
        }
        return 1;
    }

    int64_t eb_cnt = (1025 * pred_dim) / 32;
#if defined(PSIONIC_INCREMENTAL_METAL)
    if (p->backend_mode == 1) {
        if (!metal_ensure_batch(p)) return 0;
        PmArg ax;
        if (!metal_bind_f32(p, x, &ax)) return 0;
        PmArg args[5] = {
            { .kind = PM_ARG_INT, .i = token },
            { .kind = PM_ARG_INT, .i = pred_dim },
            { .kind = PM_ARG_VIEW, .buffer = p->m_q8_buf, .offset = blk_base * 32, .count = eb_cnt * 8 },
            { .kind = PM_ARG_VIEW, .buffer = p->m_scale_buf, .offset = blk_base * 2, .count = eb_cnt },
            ax
        };
        return pm_launch(p->m_batch, p->m_kernels[16], pred_dim, 1, 256, args, 5) == PM_OK
               ? 1 : metal_fail(p, "launch ias_k_embed_q8 Metal");
    }
#elif defined(PSIONIC_INCREMENTAL_CUDA)
    if (p->backend_mode == 2) {
        PcArg ax;
        if (!cuda_bind_f32(p, x, &ax)) return 0;
        PcArg args[5] = {
            { .kind = PC_ARG_INT, .i = token },
            { .kind = PC_ARG_INT, .i = pred_dim },
            { .kind = PC_ARG_VIEW, .data = p->q8_buf + (uint64_t)blk_base * 32, .count = eb_cnt * 8 },
            { .kind = PC_ARG_VIEW, .data = p->scale_buf + (uint64_t)blk_base * 2, .count = eb_cnt },
            ax
        };
        return pc_launch(p->kernels[16], pred_dim, 256, args, 5, p->gpu_stream) == PC_OK
               ? 1 : cuda_fail(p, "launch ias_k_embed_q8 CUDA");
    }
#endif
    return 0;
}

_Bool ias_upload(coax_v_f32 x) {
    psionic_incremental *p = active;
    if (!p) return 0;
    if (!p->gpu_gate_open || p->backend_mode == 0) return 1;
#if defined(PSIONIC_INCREMENTAL_METAL)
    if (p->backend_mode == 1) {
        /* Unified Memory: x.data already resides in m_work_buf; ensure no open batch races */
        return metal_flush_batch(p);
    }
#elif defined(PSIONIC_INCREMENTAL_CUDA)
    if (p->backend_mode == 2) {
        PcArg a;
        if (!cuda_bind_f32(p, x, &a)) return 0;
        return pc_upload(a.data, x.data, (size_t)x.count * 4, p->gpu_stream) == PC_OK
               ? 1 : cuda_fail(p, "upload incremental arena");
    }
#endif
    return 0;
}

_Bool ias_read(coax_v_f32 x, coax_v_f32 out) {
    psionic_incremental *p = active;
    if (!p || out.count < x.count) return 0;
    if (!p->gpu_gate_open || p->backend_mode == 0) {
        if (out.data != x.data) memcpy(out.data, x.data, (size_t)x.count * sizeof(float));
        return 1;
    }
#if defined(PSIONIC_INCREMENTAL_METAL)
    if (p->backend_mode == 1) {
        if (!metal_flush_batch(p)) return 0;
        memcpy(out.data, x.data, (size_t)x.count * sizeof(float));
        return 1;
    }
#elif defined(PSIONIC_INCREMENTAL_CUDA)
    if (p->backend_mode == 2) {
        PcArg a;
        if (!cuda_bind_f32(p, x, &a)) return 0;
        return pc_download(out.data, a.data, (size_t)x.count * 4, p->gpu_stream) == PC_OK
            && pc_sync_stream(p->gpu_stream) == PC_OK
               ? 1 : cuda_fail(p, "read incremental arena");
    }
#endif
    return 0;
}

static void start_neon_pool(psionic_incremental *p) {
    pthread_mutex_init(&p->pool_mu, NULL);
    pthread_cond_init(&p->pool_wake, NULL);
    pthread_cond_init(&p->pool_done, NULL);
    long cores = 8;
#ifdef _SC_NPROCESSORS_ONLN
    cores = sysconf(_SC_NPROCESSORS_ONLN);
#endif
    int target = cores < 1 ? 1 : (cores > IAS_MAX_WORKERS ? IAS_MAX_WORKERS : (int)cores);
    p->n_threads = 1;
    for (int i = 1; i < target; i++) {
        intptr_t *pair = malloc(2 * sizeof(intptr_t));
        if (!pair) break;
        pair[0] = (intptr_t)p;
        pair[1] = (intptr_t)p->n_threads;
        if (pthread_create(&p->workers[p->n_threads - 1], NULL, ias_pool_worker, pair) != 0) {
            free(pair);
            break;
        }
        p->n_threads++;
    }
}

/* ---- Original F32 open ---- */
psionic_incremental *psionic_incremental_open(const char *directory, char *error, int64_t capacity) {
    psionic_incremental *p = calloc(1, sizeof *p);
    if (!p) return NULL;
    pthread_mutex_init(&p->lock, NULL);
    start_neon_pool(p);
    active = p;

    if (!directory || !map_input(directory, "model.safetensors", &p->file, &p->file_n)
        || !map_input(directory, "tokenizer.json", &p->json, &p->json_n)) {
        snprintf(p->error, sizeof p->error, "missing original model/tokenizer files");
        goto bad;
    }
    if (!ias_model_identity((coax_v_u8){ p->file, (int64_t)p->file_n }, (coax_v_u8){ p->json, (int64_t)p->json_n })) {
        snprintf(p->error, sizeof p->error, "incremental model identity refused");
        goto bad;
    }
    p->nodes = calloc(65536, sizeof *p->nodes);
    p->vocab_bytes = calloc(400216, 1);
    p->cpu_work = calloc((size_t)IAS_WORK_EXT, 4);
    p->cpu_state = calloc((size_t)IAS_STATE_EXT, 4);
    p->bank = calloc(32896, sizeof(double));
    p->window = calloc(512, sizeof(double));
    if (!p->nodes || !p->vocab_bytes || !p->cpu_work || !p->cpu_state || !p->bank || !p->window) {
        snprintf(p->error, sizeof p->error, "incremental host allocation failed");
        goto bad;
    }
    p->work = p->cpu_work;
    p->state = p->cpu_state;
    if (!ias_model_tokens((coax_v_u8){ p->json, (int64_t)p->json_n }, (coax_v_t_JvNode){ p->nodes, 65536 },
                          (coax_v_u8){ p->vocab_bytes, 400216 }, (coax_v_string){ p->pieces, 1024 })) {
        snprintf(p->error, sizeof p->error, "incremental vocabulary refused");
        goto bad;
    }
    ias_front_tables((coax_v_f64){ p->bank, 32896 }, (coax_v_f64){ p->window, 512 });

#if defined(PSIONIC_INCREMENTAL_METAL)
    PmDeviceInfo minfo;
    double seconds = 0.0;
    if (pm_open(&minfo) != PM_OK ||
        pm_compile((const char *)incremental_metal_source, incremental_metal_source_len, "incremental_f32", &p->m_mod, &seconds) != PM_OK ||
        pm_kernels_batch(p->m_mod, kernel_names, 15, p->m_kernels) != PM_OK) {
        metal_fail(p, "open/compile incremental Metal");
        goto bad;
    }
    if (pm_alloc((size_t)IAS_WEIGHT_COUNT_EXT * 4, &p->m_f32_buf) != PM_OK ||
        pm_alloc((size_t)IAS_WORK_EXT * 4, &p->m_work_buf) != PM_OK ||
        pm_alloc((size_t)IAS_STATE_EXT * 4, &p->m_state_buf) != PM_OK) {
        metal_fail(p, "allocate incremental Metal buffers");
        goto bad;
    }
    memcpy(pm_contents(p->m_f32_buf), (const uint8_t *)p->file + IAS_HEADER_BYTES_EXT, (size_t)IAS_WEIGHT_COUNT_EXT * 4);
    pm_mark_readonly(p->m_f32_buf);
    p->work = (float *)pm_contents(p->m_work_buf);
    p->state = (float *)pm_contents(p->m_state_buf);
    p->m_bufs[0] = p->m_f32_buf; p->m_base[0] = (const float *)pm_contents(p->m_f32_buf); p->m_count[0] = IAS_WEIGHT_COUNT_EXT;
    p->m_bufs[1] = p->m_work_buf; p->m_base[1] = p->work; p->m_count[1] = IAS_WORK_EXT;
    p->m_bufs[2] = p->m_state_buf; p->m_base[2] = p->state; p->m_count[2] = IAS_STATE_EXT;
    p->backend_mode = 1;
    p->has_gpu = 1;
    p->gpu_gate_open = 1;
    if (!ias_device_prepare(fv((float *)p->m_base[0], IAS_WEIGHT_COUNT_EXT), fv(p->work, IAS_WORK_EXT), fv(p->state, IAS_STATE_EXT)) ||
        !metal_flush_batch(p)) {
        goto bad;
    }
#elif defined(PSIONIC_INCREMENTAL_CUDA)
    PcDeviceInfo info;
    if (pc_open(&info) != PC_OK) { cuda_fail(p, "open CUDA"); goto bad; }
    double seconds = 0.0;
    if (pc_stream(&p->gpu_stream) != PC_OK ||
        pc_compile((const char *)incremental_cuda_source, incremental_cuda_source_len, "incremental.cu", &p->module, &seconds) != PC_OK) {
        cuda_fail(p, "compile generated incremental CUDA");
        goto bad;
    }
    for (int i = 0; i < 15; i++) {
        if (pc_kernel(p->module, kernel_names[i], &p->kernels[i]) != PC_OK) {
            cuda_fail(p, "bind incremental kernel");
            goto bad;
        }
    }
    p->base[0] = f32_weights(p).data; p->count[0] = IAS_WEIGHT_COUNT_EXT;
    p->base[1] = p->work;             p->count[1] = IAS_WORK_EXT;
    p->base[2] = p->state;            p->count[2] = IAS_STATE_EXT;
    if (pc_alloc((size_t)p->count[0] * 4, &p->buffers[0]) == PC_OK) {
        p->resident_words = (uint64_t)p->count[0];
    } else {
        p->staging = 1;
        size_t available = 0, total = 0;
        if (pc_memory(&available, &total) == PC_OK && available > 268435456) {
            size_t bytes = (available - 268435456) & ~(size_t)1048575;
            if (bytes > 1073741824) bytes = 1073741824;
            if (pc_alloc(bytes, &p->buffers[0]) == PC_OK) p->resident_words = bytes / 4;
        }
        for (int i = 0; i < 2; i++) {
            if (pc_alloc(20000000, &p->staged[i]) != PC_OK) {
                cuda_fail(p, "allocate original-weight transfer buffers");
                goto bad;
            }
        }
    }
    for (int i = 1; i < 3; i++) {
        if (pc_alloc((size_t)p->count[i] * 4, &p->buffers[i]) != PC_OK) {
            cuda_fail(p, "allocate incremental GPU arena");
            goto bad;
        }
    }
    p->backend_mode = 2;
    p->has_gpu = 1;
    p->gpu_gate_open = 1;
    if ((p->resident_words && pc_upload(p->buffers[0], p->base[0], (size_t)p->resident_words * 4, p->gpu_stream) != PC_OK) ||
        !ias_device_prepare(f32_weights(p), fv(p->work, IAS_WORK_EXT), fv(p->state, IAS_STATE_EXT)) ||
        pc_sync_stream(p->gpu_stream) != PC_OK) {
        cuda_fail(p, "prepare incremental model");
        goto bad;
    }
#endif
    active = NULL;
    return p;
bad:
    if (error && capacity > 0) snprintf(error, (size_t)capacity, "%s", p->error);
    psionic_incremental_close(p);
    return NULL;
}

/* ---- Causal 160 ms .pq8 open (psionic-nemotron-streaming-en-q8) ---- */
psionic_incremental *psionic_incremental_open_pq8(const char *pq8_path, int preferred_backend, char *error, int64_t capacity) {
    if (!pq8_path || preferred_backend < 0 || preferred_backend > 2) {
        if (error && capacity > 0) snprintf(error, (size_t)capacity, "invalid .pq8 path or backend preference");
        return NULL;
    }
    psionic_incremental *p = calloc(1, sizeof *p);
    if (!p) return NULL;
    pthread_mutex_init(&p->lock, NULL);
    start_neon_pool(p);
    p->is_pq8 = 1;
    active = p;

    if (!map_path_ro(pq8_path, &p->file, &p->file_n)) {
        snprintf(p->error, sizeof p->error, "cannot mmap .pq8 model file");
        goto bad;
    }
    coax_t_Pq8Status hs = ias_pq8_admit(
        (coax_rv_u8){ (const uint8_t *)p->file, (int64_t)(p->file_n < 128 ? p->file_n : 128) },
        (int64_t)p->file_n,
        (coax_v_t_Pq8Header){ &p->pq8_hdr, 1 }
    );
    if (hs != COAX_Pq8Status_ok) {
        snprintf(p->error, sizeof p->error, "Nemotron .pq8 header refused by #authority (status %d)", (int)hs);
        goto bad;
    }

    const uint8_t *base = (const uint8_t *)p->file;
    p->pq8_wf = (const float *)(base + p->pq8_hdr.f32_off);
    p->pq8_wc = (const int8_t *)(base + p->pq8_hdr.q8_off);
    p->pq8_ws = (const uint16_t *)(base + p->pq8_hdr.scale_off);

    if (pq8_admit_vocab_table(
            (coax_rv_u8){ base + p->pq8_hdr.vocab_off, p->pq8_hdr.vocab_bytes },
            1024,
            (coax_v_string){ p->pieces, 1024 }) != COAX_Pq8Status_ok) {
        snprintf(p->error, sizeof p->error, "Nemotron .pq8 vocabulary table refused");
        goto bad;
    }
    if (pq8_validate_blocks(
            (coax_rv_s8){ p->pq8_wc, p->pq8_hdr.q8_blocks * 32 },
            (coax_rv_u16){ p->pq8_ws, p->pq8_hdr.q8_blocks }) != COAX_Pq8Status_ok) {
        snprintf(p->error, sizeof p->error, "Nemotron .pq8 blocks refused (-128 or invalid scale)");
        goto bad;
    }

    p->cpu_work   = calloc((size_t)IAS_WORK_EXT, 4);
    p->cpu_state  = calloc((size_t)IAS_STATE_EXT, 4);
    p->act_cap    = 143 * 4352;
    p->act_codes  = calloc(p->act_cap, 1);
    p->act_scales = calloc(p->act_cap / 32 + 1, sizeof(float));
    p->bank       = calloc(32896, sizeof(double));
    p->window     = calloc(512, sizeof(double));
    if (!p->cpu_work || !p->cpu_state || !p->act_codes || !p->act_scales || !p->bank || !p->window) {
        snprintf(p->error, sizeof p->error, "Nemotron .pq8 host scratch allocation failed");
        goto bad;
    }
    p->work = p->cpu_work;
    p->state = p->cpu_state;
    ias_front_tables((coax_v_f64){ p->bank, 32896 }, (coax_v_f64){ p->window, 512 });

    if (preferred_backend == 1 || preferred_backend == 2) {
#if defined(PSIONIC_INCREMENTAL_METAL)
        PmDeviceInfo minfo;
        double seconds = 0.0;
        if (pm_open(&minfo) == PM_OK &&
            pm_compile_fast((const char *)incremental_metal_source, incremental_metal_source_len, "incremental_pq8", &p->m_mod, &seconds) == PM_OK &&
            pm_kernels_batch(p->m_mod, kernel_names, 18, p->m_kernels) == PM_OK) {
            size_t f_len = (size_t)(p->pq8_hdr.q8_off - p->pq8_hdr.f32_off);
            size_t q_len = (size_t)(p->pq8_hdr.scale_off - p->pq8_hdr.q8_off);
            size_t s_len = (size_t)(p->pq8_hdr.total_bytes - p->pq8_hdr.scale_off);
            if (pm_wrap((uint8_t *)p->file + p->pq8_hdr.f32_off, f_len, &p->m_f32_buf) == PM_OK &&
                pm_wrap((uint8_t *)p->file + p->pq8_hdr.q8_off, q_len, &p->m_q8_buf) == PM_OK &&
                pm_wrap((uint8_t *)p->file + p->pq8_hdr.scale_off, s_len, &p->m_scale_buf) == PM_OK &&
                pm_alloc((size_t)IAS_WORK_EXT * 4, &p->m_work_buf) == PM_OK &&
                pm_alloc((size_t)IAS_STATE_EXT * 4, &p->m_state_buf) == PM_OK) {
                pm_mark_readonly(p->m_f32_buf);
                pm_mark_readonly(p->m_q8_buf);
                pm_mark_readonly(p->m_scale_buf);
                p->work = (float *)pm_contents(p->m_work_buf);
                p->state = (float *)pm_contents(p->m_state_buf);
                p->m_bufs[0] = p->m_f32_buf;   p->m_base[0] = p->pq8_wf; p->m_count[0] = p->pq8_hdr.f32_count;
                p->m_bufs[1] = p->m_work_buf;  p->m_base[1] = p->work;   p->m_count[1] = IAS_WORK_EXT;
                p->m_bufs[2] = p->m_state_buf; p->m_base[2] = p->state;  p->m_count[2] = IAS_STATE_EXT;
                p->backend_mode = 1;
                p->has_gpu = 1;
                p->gpu_gate_open = 1;
            }
        }
        if (!p->has_gpu && preferred_backend == 1) {
            metal_fail(p, "Apple Metal required for Nemotron .pq8");
            goto bad;
        }
#elif defined(PSIONIC_INCREMENTAL_CUDA)
        PcDeviceInfo cinfo;
        double seconds = 0.0;
        if (pc_open(&cinfo) == PC_OK &&
            pc_stream(&p->gpu_stream) == PC_OK &&
            pc_compile((const char *)incremental_cuda_source, incremental_cuda_source_len, "incremental_pq8.cu", &p->module, &seconds) == PC_OK) {
            int ok_k = 1;
            for (int i = 0; i < 18; i++) {
                if (pc_kernel(p->module, kernel_names[i], &p->kernels[i]) != PC_OK) { ok_k = 0; break; }
            }
            size_t f_bytes = (size_t)p->pq8_hdr.f32_count * 4;
            size_t q_bytes = (size_t)p->pq8_hdr.q8_blocks * 32;
            size_t s_bytes = (size_t)p->pq8_hdr.q8_blocks * 2;
            if (ok_k &&
                pc_alloc(f_bytes, &p->buffers[0]) == PC_OK &&
                pc_alloc((size_t)IAS_WORK_EXT * 4, &p->buffers[1]) == PC_OK &&
                pc_alloc((size_t)IAS_STATE_EXT * 4, &p->buffers[2]) == PC_OK &&
                pc_alloc(q_bytes, &p->q8_buf) == PC_OK &&
                pc_alloc(s_bytes, &p->scale_buf) == PC_OK &&
                pc_upload(p->buffers[0], p->pq8_wf, f_bytes, p->gpu_stream) == PC_OK &&
                pc_upload(p->q8_buf, p->pq8_wc, q_bytes, p->gpu_stream) == PC_OK &&
                pc_upload(p->scale_buf, p->pq8_ws, s_bytes, p->gpu_stream) == PC_OK) {
                p->resident_words = (uint64_t)p->pq8_hdr.f32_count;
                p->base[0] = p->pq8_wf; p->count[0] = p->pq8_hdr.f32_count;
                p->base[1] = p->work;   p->count[1] = IAS_WORK_EXT;
                p->base[2] = p->state;  p->count[2] = IAS_STATE_EXT;
                p->backend_mode = 2;
                p->has_gpu = 1;
                p->gpu_gate_open = 1;
            }
        }
        if (!p->has_gpu && preferred_backend == 1) {
            cuda_fail(p, "CUDA required for Nemotron .pq8");
            goto bad;
        }
#else
        if (preferred_backend == 1) {
            snprintf(p->error, sizeof p->error, "this build has no GPU backend");
            goto bad;
        }
#endif
    }

    if (!ias_pq8_device_prepare(f32_weights(p), fv(p->work, IAS_WORK_EXT), fv(p->state, IAS_STATE_EXT))) {
        snprintf(p->error, sizeof p->error, "prepare Nemotron .pq8 model failed");
        goto bad;
    }
#if defined(PSIONIC_INCREMENTAL_METAL)
    if (p->backend_mode == 1 && !metal_flush_batch(p)) goto bad;
#elif defined(PSIONIC_INCREMENTAL_CUDA)
    if (p->backend_mode == 2 && pc_sync_stream(p->gpu_stream) != PC_OK) { cuda_fail(p, "sync prepare"); goto bad; }
#endif

    active = NULL;
    return p;
bad:
    if (error && capacity > 0) snprintf(error, (size_t)capacity, "%s", p->error);
    psionic_incremental_close(p);
    return NULL;
}

int psionic_incremental_notify_background_drain(psionic_incremental *p, double max_wait_ms) {
    (void)max_wait_ms;
    if (!p) return 0;
    pthread_mutex_lock(&p->lock);
#if defined(PSIONIC_INCREMENTAL_METAL)
    if (p->backend_mode == 1 && p->gpu_gate_open) {
        metal_flush_batch(p);
        if (p->m_work_buf) {
            memcpy(p->cpu_work, pm_contents(p->m_work_buf), (size_t)IAS_WORK_EXT * 4);
            wipe(pm_contents(p->m_work_buf), (size_t)IAS_WORK_EXT * 4);
            pm_free(p->m_work_buf);
            p->m_work_buf = NULL;
            p->m_bufs[1] = NULL;
        }
        if (p->m_state_buf) {
            memcpy(p->cpu_state, pm_contents(p->m_state_buf), (size_t)IAS_STATE_EXT * 4);
            wipe(pm_contents(p->m_state_buf), (size_t)IAS_STATE_EXT * 4);
            pm_free(p->m_state_buf);
            p->m_state_buf = NULL;
            p->m_bufs[2] = NULL;
        }
        p->work = p->cpu_work;
        p->state = p->cpu_state;
    }
#elif defined(PSIONIC_INCREMENTAL_CUDA)
    if (p->backend_mode == 2 && p->gpu_gate_open) {
        pc_sync_stream(p->gpu_stream);
        if (p->buffers[1]) pc_download(p->cpu_work, p->buffers[1], (size_t)IAS_WORK_EXT * 4, p->gpu_stream);
        if (p->buffers[2]) pc_download(p->cpu_state, p->buffers[2], (size_t)IAS_STATE_EXT * 4, p->gpu_stream);
        pc_sync_stream(p->gpu_stream);
    }
#endif
    p->gpu_gate_open = 0;
    p->bg_drain_count++;
    pthread_mutex_unlock(&p->lock);
    return 1;
}

int psionic_incremental_notify_foreground_resume(psionic_incremental *p) {
    if (!p) return 0;
    int ok = 1;
    pthread_mutex_lock(&p->lock);
#if defined(PSIONIC_INCREMENTAL_METAL)
    if (p->has_gpu && p->backend_mode == 1 && !p->gpu_gate_open) {
        if (pm_alloc((size_t)IAS_WORK_EXT * 4, &p->m_work_buf) == PM_OK &&
            pm_alloc((size_t)IAS_STATE_EXT * 4, &p->m_state_buf) == PM_OK) {
            memcpy(pm_contents(p->m_work_buf), p->cpu_work, (size_t)IAS_WORK_EXT * 4);
            memcpy(pm_contents(p->m_state_buf), p->cpu_state, (size_t)IAS_STATE_EXT * 4);
            p->work = (float *)pm_contents(p->m_work_buf);
            p->state = (float *)pm_contents(p->m_state_buf);
            p->m_bufs[1] = p->m_work_buf;  p->m_base[1] = p->work;
            p->m_bufs[2] = p->m_state_buf; p->m_base[2] = p->state;
            p->gpu_gate_open = 1;
        } else {
            ok = 0;
        }
    }
#elif defined(PSIONIC_INCREMENTAL_CUDA)
    if (p->has_gpu && p->backend_mode == 2 && !p->gpu_gate_open) {
        if (pc_upload(p->buffers[1], p->cpu_work, (size_t)IAS_WORK_EXT * 4, p->gpu_stream) == PC_OK &&
            pc_upload(p->buffers[2], p->cpu_state, (size_t)IAS_STATE_EXT * 4, p->gpu_stream) == PC_OK &&
            pc_sync_stream(p->gpu_stream) == PC_OK) {
            p->gpu_gate_open = 1;
        } else {
            ok = 0;
        }
    }
#else
    if (p->has_gpu) p->gpu_gate_open = 1;
#endif
    pthread_mutex_unlock(&p->lock);
    return ok;
}

int64_t psionic_incremental_bg_drain_count(psionic_incremental *p) {
    if (!p) return -1;
    pthread_mutex_lock(&p->lock);
    int64_t c = p->bg_drain_count;
    pthread_mutex_unlock(&p->lock);
    return c;
}

int64_t psionic_incremental_clean_mmap_bytes(psionic_incremental *p) {
    if (!p) return 0;
    pthread_mutex_lock(&p->lock);
    int64_t b = (int64_t)(p->file_n + p->json_n);
    pthread_mutex_unlock(&p->lock);
    return b;
}

static int ensure_backend_ready(psionic_incremental *p) {
    if (!p->gpu_gate_open || p->backend_mode == 0) return 1;
#if defined(PSIONIC_INCREMENTAL_METAL)
    if (p->backend_mode == 1) {
        PmDeviceInfo minfo;
        return pm_open(&minfo) == PM_OK ? 1 : metal_fail(p, "activate Metal");
    }
#elif defined(PSIONIC_INCREMENTAL_CUDA)
    if (p->backend_mode == 2) return pc_open(NULL) == PC_OK ? 1 : cuda_fail(p, "activate CUDA");
#endif
    return 0;
}

int psionic_incremental_reset(psionic_incremental *p, uint64_t epoch) {
    if (!p) return 0;
    pthread_mutex_lock(&p->lock);
    active = p;
    int result = 0;
    if (ensure_backend_ready(p)) {
        result = ias_stream_reset(sv(p), epoch, fv(p->work, IAS_WORK_EXT), fv(p->state, IAS_STATE_EXT));
#if defined(PSIONIC_INCREMENTAL_METAL)
        if (result && p->backend_mode == 1 && p->gpu_gate_open && !metal_flush_batch(p)) result = 0;
#endif
    } else {
        ias_stream_backend_failure(sv(p));
    }
    active = NULL;
    pthread_mutex_unlock(&p->lock);
    return result;
}

int psionic_incremental_push(psionic_incremental *p, uint64_t epoch, uint64_t sequence, const float *samples, int64_t count, int final) {
    if (!p || (!samples && count)) return 1;
    pthread_mutex_lock(&p->lock);
    active = p;
    int ready = ensure_backend_ready(p);
    if (!ready) ias_stream_backend_failure(sv(p));
    int result = 3;
    if (ready) {
        if (p->is_pq8) {
            result = (int)ias_pq8_stream_push(
                sv(p), epoch, sequence, fv((float *)samples, count), final != 0,
                f32_weights(p), fv(p->work, IAS_WORK_EXT), fv(p->state, IAS_STATE_EXT),
                (coax_v_f64){ p->bank, 32896 }, (coax_v_f64){ p->window, 512 },
                (coax_v_string){ p->pieces, 1024 }
            );
        } else {
            result = (int)ias_stream_push(
                sv(p), epoch, sequence, fv((float *)samples, count), final != 0,
                f32_weights(p), fv(p->work, IAS_WORK_EXT), fv(p->state, IAS_STATE_EXT),
                (coax_v_f64){ p->bank, 32896 }, (coax_v_f64){ p->window, 512 },
                (coax_v_string){ p->pieces, 1024 }
            );
        }
#if defined(PSIONIC_INCREMENTAL_METAL)
        if (result == 0 && p->backend_mode == 1 && p->gpu_gate_open && p->m_batch && !metal_flush_batch(p)) {
            ias_stream_backend_failure(sv(p));
            result = 3;
        }
#endif
    }
    active = NULL;
    pthread_mutex_unlock(&p->lock);
    return result;
}

int psionic_incremental_push_features(
    psionic_incremental *p,
    uint64_t epoch, uint64_t sequence,
    const float *features, int64_t feat_frames, int final
) {
    if (!p || !p->is_pq8) return 3;
    if (feat_frames < 0 || feat_frames > 102 || (!features && feat_frames)) return 1;
    pthread_mutex_lock(&p->lock);
    active = p;
    int result = 3;
    if (ensure_backend_ready(p)) {
        result = (int)ias_pq8_stream_push_features(
            sv(p), epoch, sequence, fv((float *)features, feat_frames * 128), feat_frames, final != 0,
            f32_weights(p), fv(p->work, IAS_WORK_EXT), fv(p->state, IAS_STATE_EXT),
            (coax_v_string){ p->pieces, 1024 }
        );
#if defined(PSIONIC_INCREMENTAL_METAL)
        if (result == 0 && p->backend_mode == 1 && p->gpu_gate_open && p->m_batch && !metal_flush_batch(p)) {
            ias_stream_backend_failure(sv(p));
            result = 3;
        }
#endif
    }
    active = NULL;
    pthread_mutex_unlock(&p->lock);
    return result;
}

int psionic_incremental_cancel(psionic_incremental *p, uint64_t epoch) {
    if (!p) return 0;
    pthread_mutex_lock(&p->lock);
    active = p;
    int ready = ensure_backend_ready(p);
    int result = ias_stream_cancel(sv(p), epoch, fv(p->work, IAS_WORK_EXT), fv(p->state, IAS_STATE_EXT));
#if defined(PSIONIC_INCREMENTAL_METAL)
    if (p->backend_mode == 1 && p->gpu_gate_open && !metal_flush_batch(p)) result = 0;
#endif
    if (!ready) result = 0;
    active = NULL;
    pthread_mutex_unlock(&p->lock);
    return result;
}

int64_t psionic_incremental_text(psionic_incremental *p, uint64_t epoch, uint8_t *out, int64_t capacity) {
    if (!p || (!out && capacity)) return -1;
    pthread_mutex_lock(&p->lock);
    int64_t result = ias_stream_text(sv(p), epoch, (coax_v_u8){ out, capacity });
    pthread_mutex_unlock(&p->lock);
    return result;
}

int psionic_incremental_info(psionic_incremental *p, int64_t out[6]) {
    if (!p || !out) return 0;
    pthread_mutex_lock(&p->lock);
    out[0] = p->stream_state.gate.phase;
    out[1] = p->stream_state.gate.samples;
    out[2] = p->stream_state.front.e[0].frame;
    out[3] = p->stream_state.chunks;
    out[4] = p->stream_state.count;
    out[5] = p->stream_state.gate.sequence;
    pthread_mutex_unlock(&p->lock);
    return 1;
}

const char *psionic_incremental_error(psionic_incremental *p) {
    return p ? p->error : "no incremental engine";
}

int psionic_incremental_inspect(psionic_incremental *p, float *encoded, float *projected) {
    if (!p || !encoded || !projected) return 0;
    pthread_mutex_lock(&p->lock);
    active = p;
    int ok = p->stream_state.chunks > 0 && ensure_backend_ready(p)
          && ias_read(fv(p->work + IAS_H_EXT, 2048), fv(encoded, 2048))
          && ias_read(fv(p->work + IAS_PROJ_EXT, 1280), fv(projected, 1280));
    active = NULL;
    pthread_mutex_unlock(&p->lock);
    return ok;
}

int64_t psionic_incremental_tokens(psionic_incremental *p, int64_t *tokens, int64_t *positions, int64_t capacity) {
    if (!p || !tokens || !positions) return -1;
    pthread_mutex_lock(&p->lock);
    int64_t n = p->stream_state.count;
    if (capacity < n || p->stream_state.gate.phase < 1 || p->stream_state.gate.phase > 2) {
        n = -1;
    } else {
        memcpy(tokens, p->stream_state.tokens.e, (size_t)n * 8);
        memcpy(positions, p->stream_state.positions.e, (size_t)n * 8);
    }
    pthread_mutex_unlock(&p->lock);
    return n;
}

int psionic_incremental_cache(psionic_incremental *p, int layer, float *keys, float *conv) {
    if (!p || !keys || !conv) return -1;
    pthread_mutex_lock(&p->lock);
    active = p;
    int n = ensure_backend_ready(p)
        ? (int)ias_cache_snapshot(fv(p->state, IAS_STATE_EXT), p->stream_state.chunks, layer, fv(keys, 71680), fv(conv, 8192))
        : -1;
    active = NULL;
    pthread_mutex_unlock(&p->lock);
    return n;
}

int psionic_incremental_features(psionic_incremental *p, float *features) {
    if (!p || !features) return -1;
    pthread_mutex_lock(&p->lock);
    int n = (int)ias_feature_snapshot(sv(p), fv(p->work, IAS_WORK_EXT), fv(features, 2048));
    pthread_mutex_unlock(&p->lock);
    return n;
}

int psionic_incremental_memory(psionic_incremental *p, int64_t out[4]) {
    if (!p || !out) return 0;
    pthread_mutex_lock(&p->lock);
#if defined(PSIONIC_INCREMENTAL_METAL)
    out[0] = p->is_pq8 ? 0 : (int64_t)IAS_WEIGHT_COUNT_EXT * 4;
    out[1] = 0;
    out[2] = p->m_work_buf ? (int64_t)IAS_WORK_EXT * 4 : 0;
    out[3] = p->m_state_buf ? (int64_t)IAS_STATE_EXT * 4 : 0;
#elif defined(PSIONIC_INCREMENTAL_CUDA)
    out[0] = (int64_t)p->resident_words * 4 + (p->is_pq8 ? p->pq8_hdr.q8_blocks * 34 : 0);
    out[1] = p->staging ? 40000000 : 0;
    out[2] = IAS_WORK_EXT * 4;
    out[3] = IAS_STATE_EXT * 4;
#else
    out[0] = 0; out[1] = 0; out[2] = 0; out[3] = 0;
#endif
    pthread_mutex_unlock(&p->lock);
    return 1;
}

void psionic_incremental_close(psionic_incremental *p) {
    if (!p) return;
    if (p->n_threads > 1) {
        pthread_mutex_lock(&p->pool_mu);
        p->pool_stop = 1;
        pthread_cond_broadcast(&p->pool_wake);
        pthread_mutex_unlock(&p->pool_mu);
        for (int i = 0; i < p->n_threads - 1; i++) pthread_join(p->workers[i], NULL);
    }
    pthread_mutex_destroy(&p->pool_mu);
    pthread_cond_destroy(&p->pool_wake);
    pthread_cond_destroy(&p->pool_done);

#if defined(PSIONIC_INCREMENTAL_METAL)
    if (p->m_batch) { double s = 0.0; pm_wait(p->m_batch, &s); p->m_batch = NULL; }
    if (p->m_work_buf)  { wipe(pm_contents(p->m_work_buf), (size_t)IAS_WORK_EXT * 4); pm_free(p->m_work_buf); }
    if (p->m_state_buf) { wipe(pm_contents(p->m_state_buf), (size_t)IAS_STATE_EXT * 4); pm_free(p->m_state_buf); }
    if (p->m_f32_buf)   pm_free(p->m_f32_buf);
    if (p->m_q8_buf)    pm_free(p->m_q8_buf);
    if (p->m_scale_buf) pm_free(p->m_scale_buf);
    for (int i = 0; i < 18; i++) if (p->m_kernels[i]) pm_kernel_free(p->m_kernels[i]);
    if (p->m_mod) pm_unload(p->m_mod);
#elif defined(PSIONIC_INCREMENTAL_CUDA)
    pc_open(NULL);
    if (p->gpu_stream) pc_sync_stream(p->gpu_stream);
    for (int i = 0; i < 3; i++) if (p->buffers[i]) pc_free(p->buffers[i]);
    if (p->q8_buf) pc_free(p->q8_buf);
    if (p->scale_buf) pc_free(p->scale_buf);
    for (int i = 0; i < 2; i++) if (p->staged[i]) pc_free(p->staged[i]);
    if (p->module) pc_unload(p->module);
    if (p->gpu_stream) pc_destroy_stream(p->gpu_stream);
#endif

    if (p->file) munmap(p->file, p->file_n);
    if (p->json) munmap(p->json, p->json_n);
    if (p->cpu_work)  { wipe(p->cpu_work, (size_t)IAS_WORK_EXT * 4); free(p->cpu_work); }
    if (p->cpu_state) { wipe(p->cpu_state, (size_t)IAS_STATE_EXT * 4); free(p->cpu_state); }
    free(p->act_codes);
    free(p->act_scales);
    free(p->bank);
    free(p->window);
    free(p->nodes);
    free(p->vocab_bytes);
    pthread_mutex_destroy(&p->lock);
    wipe(p, sizeof *p);
    free(p);
    active = NULL;
}
