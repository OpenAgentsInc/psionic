/* Mobile .pq8 (PQ8V0001) FastConformer + TDT runtime:
 * - Clean PROT_READ|MAP_PRIVATE mmap (0 dirty VM bytes for weights/vocab)
 * - Apple Metal zero-copy pm_wrap + lifecycle background drain (<=150 ms)
 * - Multi-threaded ARM64 +dotprod (vdotq_s32) 4x4 tiled W8A8 NEON + scalar fallback
 * - Precomputed 512-FFT Slaney log-mel frontend with append-only frame cache
 * - 4-nat TDT forward-sum vocabulary rescoring hooks (cxpk_pq8_*) */
#define _POSIX_C_SOURCE 200809L
#ifdef __APPLE__
#define _DARWIN_C_SOURCE 1
#define __STDC_WANT_LIB_EXT1__ 1
#endif
#include "parakeet-pq8.h"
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

#define PQ8_MAX_SAMPLES 327520
#define PQ8_MAX_FRAMES  2048
#define PQ8_MAX_ENC     256
#define PQ8_MAX_WORKERS 8

typedef struct {
    int mode; /* 0 = linear_w8a8, 1 = mel_stft, 2 = conv1x1_sub */
    int64_t rows;
    int64_t n_in;
    int64_t n_out;
    int act;  /* 0 = none, 1 = SiLU / ReLU */
    int bias;
    const int8_t *x_codes;
    const float *x_scales;
    const int8_t *w_codes;
    const uint16_t *w_scales;
    const float *b;
    float *y;
    const float *fx;
    const float *fw;
} pq8_job;

struct pk_pq8_engine {
    uint8_t *map_base;
    size_t map_bytes;
    coax_t_Pq8Header hdr;
    coax_t_Pq8SubAt sub;
    coax_t_Pq8DecAt dec;
    const float *wf;
    const int8_t *wc;
    const uint16_t *ws;
    coax_string *pieces;

    int preferred_backend;
    int has_metal;
    int metal_gate_open;
    int64_t bg_drain_count;
#ifdef PSIONIC_PARAKEET_METAL
    pk_pq8_metal *metal;
#endif

    /* Precomputed 512-FFT + Slaney mel tables */
    double *mel_bank;     /* mels * 257 */
    double window[512];
    double tw_re[256];
    double tw_im[256];
    uint16_t bitrev[512];

    /* Append-only mel cache for 650 ms partial updates */
    float *pcm_cache;     /* PQ8_MAX_SAMPLES */
    int64_t pcm_cached_n;
    double *raw_mel_cache;/* PQ8_MAX_FRAMES * mels */

    /* Reusable CPU/NEON scratch arena */
    float *work_arena;
    size_t work_arena_floats;
    int8_t *act_codes;
    float *act_scales;
    size_t act_cap_elems;
    float *rescore_work;
    size_t rescore_work_floats;

    /* Persistent worker pool for ARM64 +dotprod NEON */
    int n_threads;
    pthread_t workers[PQ8_MAX_WORKERS - 1];
    pthread_mutex_t pool_mu;
    pthread_cond_t pool_wake;
    pthread_cond_t pool_done;
    unsigned long pool_gen;
    int pool_pending;
    int pool_stop;
    pq8_job pool_job;
};

static _Thread_local pk_pq8_engine *tls_rescore_engine = NULL;

static void wipe_mem(void *p, size_t n) {
    if (!p || !n) return;
#ifdef __APPLE__
    (void)memset_s(p, n, 0, n);
#else
    memset(p, 0, n);
    __asm__ __volatile__("" : : "r"(p) : "memory");
#endif
}

static inline float f16_to_f32_fast(uint16_t h) {
#if defined(__aarch64__)
    uint16x4_t hv = vdup_n_u16(h);
    float32x4_t fv = vcvt_f32_f16(vreinterpret_f16_u16(hv));
    return vgetq_lane_f32(fv, 0);
#else
    return pq8_f16_to_f32(h);
#endif
}

static inline float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

static void quantize_act_rows(
    const float *x,
    int64_t rows,
    int64_t cols,
    int8_t *out_codes,
    float *out_scales
) {
    int64_t total_blk = (rows * cols) / 32;
#if defined(__aarch64__)
    const float32x4_t v_pos127 = vdupq_n_f32(127.0f);
    const float32x4_t v_neg127 = vdupq_n_f32(-127.0f);
    for (int64_t b = 0; b < total_blk; b++) {
        const float *src = x + b * 32;
        int8_t *dst = out_codes + b * 32;
        float32x4_t m0 = vabsq_f32(vld1q_f32(src + 0));
        float32x4_t m1 = vabsq_f32(vld1q_f32(src + 4));
        float32x4_t m2 = vabsq_f32(vld1q_f32(src + 8));
        float32x4_t m3 = vabsq_f32(vld1q_f32(src + 12));
        float32x4_t m4 = vabsq_f32(vld1q_f32(src + 16));
        float32x4_t m5 = vabsq_f32(vld1q_f32(src + 20));
        float32x4_t m6 = vabsq_f32(vld1q_f32(src + 24));
        float32x4_t m7 = vabsq_f32(vld1q_f32(src + 28));
        m0 = vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3));
        m4 = vmaxq_f32(vmaxq_f32(m4, m5), vmaxq_f32(m6, m7));
        float amax = vmaxvq_f32(vmaxq_f32(m0, m4));
        float sc = amax / 127.0f;
        out_scales[b] = sc;
        if (sc == 0.0f) {
            vst1q_s8(dst, vdupq_n_s8(0));
            vst1q_s8(dst + 16, vdupq_n_s8(0));
        } else {
            float32x4_t vinv = vdupq_n_f32(1.0f / sc);
            for (int half = 0; half < 2; half++) {
                const float *sp = src + half * 16;
                float32x4_t f0 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(sp + 0), vinv), v_neg127), v_pos127);
                float32x4_t f1 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(sp + 4), vinv), v_neg127), v_pos127);
                float32x4_t f2 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(sp + 8), vinv), v_neg127), v_pos127);
                float32x4_t f3 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(sp + 12), vinv), v_neg127), v_pos127);
                int16x8_t s01 = vcombine_s16(vqmovn_s32(vcvtaq_s32_f32(f0)), vqmovn_s32(vcvtaq_s32_f32(f1)));
                int16x8_t s23 = vcombine_s16(vqmovn_s32(vcvtaq_s32_f32(f2)), vqmovn_s32(vcvtaq_s32_f32(f3)));
                vst1q_s8(dst + half * 16, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
            }
        }
    }
#else
    (void)total_blk;
    pq8_quantize_act_blocks(
        (coax_rv_f32){ x, rows * cols },
        (coax_v_s8){ out_codes, rows * cols },
        (coax_v_f32){ out_scales, (rows * cols) / 32 }
    );
#endif
}

/* Executes output columns [col_lo, col_hi) across all `rows` time frames.
 * Outer loop holds 4 output rows of W in L1 cache and sweeps `rows` in 4-row
 * tiles so each weight byte is read from DRAM once! */
static void exec_linear_slice(const pq8_job *j, int64_t col_lo, int64_t col_hi) {
    const int64_t rows = j->rows;
    const int64_t n_in = j->n_in;
    const int64_t n_out = j->n_out;
    const int64_t row_blk = n_in / 32;

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    int64_t c = col_lo;
    for (; c + 4 <= col_hi; c += 4) {
        const int8_t *w0 = j->w_codes + (c + 0) * n_in;
        const int8_t *w1 = j->w_codes + (c + 1) * n_in;
        const int8_t *w2 = j->w_codes + (c + 2) * n_in;
        const int8_t *w3 = j->w_codes + (c + 3) * n_in;
        const uint16_t *ws0 = j->w_scales + (c + 0) * row_blk;
        const uint16_t *ws1 = j->w_scales + (c + 1) * row_blk;
        const uint16_t *ws2 = j->w_scales + (c + 2) * row_blk;
        const uint16_t *ws3 = j->w_scales + (c + 3) * row_blk;
        float32x4_t vbias = j->bias ? vld1q_f32(j->b + c) : vdupq_n_f32(0.0f);

        int64_t r = 0;
        for (; r + 4 <= rows; r += 4) {
            float32x4_t acc0 = vbias;
            float32x4_t acc1 = vbias;
            float32x4_t acc2 = vbias;
            float32x4_t acc3 = vbias;

            const int8_t *x0 = j->x_codes + (r + 0) * n_in;
            const int8_t *x1 = j->x_codes + (r + 1) * n_in;
            const int8_t *x2 = j->x_codes + (r + 2) * n_in;
            const int8_t *x3 = j->x_codes + (r + 3) * n_in;
            const float *xs0 = j->x_scales + (r + 0) * row_blk;
            const float *xs1 = j->x_scales + (r + 1) * row_blk;
            const float *xs2 = j->x_scales + (r + 2) * row_blk;
            const float *xs3 = j->x_scales + (r + 3) * row_blk;

            for (int64_t sb = 0; sb < row_blk; sb++) {
                int64_t off = sb * 32;
                uint16_t h4[4] = { ws0[sb], ws1[sb], ws2[sb], ws3[sb] };
                float32x4_t vws = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(h4)));

                int8x16_t vw0a = vld1q_s8(w0 + off), vw0b = vld1q_s8(w0 + off + 16);
                int8x16_t vw1a = vld1q_s8(w1 + off), vw1b = vld1q_s8(w1 + off + 16);
                int8x16_t vw2a = vld1q_s8(w2 + off), vw2b = vld1q_s8(w2 + off + 16);
                int8x16_t vw3a = vld1q_s8(w3 + off), vw3b = vld1q_s8(w3 + off + 16);

                #define STEP_ROW(rx_a, rx_b, r_xs, r_acc) do { \
                    int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vw0a, rx_a), vw0b, rx_b); \
                    int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vw1a, rx_a), vw1b, rx_b); \
                    int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vw2a, rx_a), vw2b, rx_b); \
                    int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vw3a, rx_a), vw3b, rx_b); \
                    int32x4_t s4 = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3)); \
                    r_acc = vfmaq_f32(r_acc, vcvtq_f32_s32(s4), vmulq_n_f32(vws, r_xs)); \
                } while (0)

                int8x16_t vx0a = vld1q_s8(x0 + off), vx0b = vld1q_s8(x0 + off + 16);
                STEP_ROW(vx0a, vx0b, xs0[sb], acc0);
                int8x16_t vx1a = vld1q_s8(x1 + off), vx1b = vld1q_s8(x1 + off + 16);
                STEP_ROW(vx1a, vx1b, xs1[sb], acc1);
                int8x16_t vx2a = vld1q_s8(x2 + off), vx2b = vld1q_s8(x2 + off + 16);
                STEP_ROW(vx2a, vx2b, xs2[sb], acc2);
                int8x16_t vx3a = vld1q_s8(x3 + off), vx3b = vld1q_s8(x3 + off + 16);
                STEP_ROW(vx3a, vx3b, xs3[sb], acc3);
                #undef STEP_ROW
            }

            float32x4_t outs[4] = { acc0, acc1, acc2, acc3 };
            for (int dr = 0; dr < 4; dr++) {
                float tmp[4];
                vst1q_f32(tmp, outs[dr]);
                if (j->act == 1) {
                    for (int k = 0; k < 4; k++) tmp[k] = silu_f32(tmp[k]);
                }
                memcpy(j->y + (r + dr) * n_out + c, tmp, 4 * sizeof(float));
            }
        }

        for (; r < rows; r++) {
            float32x4_t acc = vbias;
            const int8_t *xr = j->x_codes + r * n_in;
            const float *xsr = j->x_scales + r * row_blk;
            for (int64_t sb = 0; sb < row_blk; sb++) {
                int64_t off = sb * 32;
                uint16_t h4[4] = { ws0[sb], ws1[sb], ws2[sb], ws3[sb] };
                float32x4_t vws = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(h4)));
                int8x16_t vxa = vld1q_s8(xr + off), vxb = vld1q_s8(xr + off + 16);
                int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w0 + off), vxa), vld1q_s8(w0 + off + 16), vxb);
                int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w1 + off), vxa), vld1q_s8(w1 + off + 16), vxb);
                int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w2 + off), vxa), vld1q_s8(w2 + off + 16), vxb);
                int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w3 + off), vxa), vld1q_s8(w3 + off + 16), vxb);
                int32x4_t s4 = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
                acc = vfmaq_f32(acc, vcvtq_f32_s32(s4), vmulq_n_f32(vws, xsr[sb]));
            }
            float tmp[4];
            vst1q_f32(tmp, acc);
            if (j->act == 1) {
                for (int k = 0; k < 4; k++) tmp[k] = silu_f32(tmp[k]);
            }
            memcpy(j->y + r * n_out + c, tmp, 4 * sizeof(float));
        }
    }
    for (; c < col_hi; c++) {
        float bv = j->bias ? j->b[c] : 0.0f;
        const int8_t *wc = j->w_codes + c * n_in;
        const uint16_t *wsc = j->w_scales + c * row_blk;
        for (int64_t r = 0; r < rows; r++) {
            float v = pq8_dot_row_w8a8(
                (coax_rv_s8){ wc, n_in },
                (coax_rv_u16){ wsc, row_blk },
                (coax_rv_s8){ j->x_codes + r * n_in, n_in },
                (coax_rv_f32){ j->x_scales + r * row_blk, row_blk },
                bv
            );
            if (j->act == 1) v = silu_f32(v);
            j->y[r * n_out + c] = v;
        }
    }
#else
    for (int64_t c = col_lo; c < col_hi; c++) {
        float bv = j->bias ? j->b[c] : 0.0f;
        const int8_t *wc = j->w_codes + c * n_in;
        const uint16_t *wsc = j->w_scales + c * row_blk;
        for (int64_t r = 0; r < rows; r++) {
            float v = pq8_dot_row_w8a8(
                (coax_rv_s8){ wc, n_in },
                (coax_rv_u16){ wsc, row_blk },
                (coax_rv_s8){ j->x_codes + r * n_in, n_in },
                (coax_rv_f32){ j->x_scales + r * row_blk, row_blk },
                bv
            );
            if (j->act == 1) v = silu_f32(v);
            j->y[r * n_out + c] = v;
        }
    }
#endif
}

static void fft512_power(const pk_pq8_engine *e, const double frame[512], double power[257]);

static void exec_mel_slice(pk_pq8_engine *e, const float *samples, int64_t n_samples, int64_t t_lo, int64_t t_hi) {
    int64_t mels = e->hdr.arch.mels;
    const double log_guard = 0.000000059604644775390625;
    for (int64_t t = t_lo; t < t_hi; t++) {
        double frame[512];
        int64_t base = t * 160 - 256;
        for (int k = 0; k < 512; k++) {
            double w = e->window[k];
            if (w == 0.0) { frame[k] = 0.0; continue; }
            int64_t idx = base + k;
            double v = 0.0;
            if (idx >= 0 && idx < n_samples) {
                v = idx == 0 ? (double)samples[0]
                             : (double)samples[idx] - 0.97 * (double)samples[idx - 1];
            }
            frame[k] = v * w;
        }
        double power[257];
        fft512_power(e, frame, power);
        double *col = e->raw_mel_cache + t * mels;
        for (int64_t m = 0; m < mels; m++) {
            const double *bm = e->mel_bank + m * 257;
            double energy = 0.0;
            for (int b = 0; b < 257; b++) energy += bm[b] * power[b];
            col[m] = log(energy + log_guard);
        }
    }
}

static void exec_conv1x1_slice(const pq8_job *j, int64_t o_lo, int64_t o_hi) {
    int64_t spatial = j->rows;
    int64_t ic = j->n_in;
    for (int64_t o = o_lo; o < o_hi; o++) {
        float *yo = j->y + o * spatial;
        float bv = j->b[o];
        for (int64_t p = 0; p < spatial; p++) yo[p] = bv;
        const float *wo = j->fw + o * ic;
        for (int64_t ch = 0; ch < ic; ch++) {
            float wv = wo[ch];
            const float *xch = j->fx + ch * spatial;
            for (int64_t p = 0; p < spatial; p++) yo[p] += xch[p] * wv;
        }
        if (j->act) {
            for (int64_t p = 0; p < spatial; p++) {
                if (yo[p] < 0.0f) yo[p] = 0.0f;
            }
        }
    }
}

static void *pool_worker(void *arg) {
    /* Pass both engine pointer and worker index via heap-allocated pair */
    intptr_t *pair = (intptr_t *)arg;
    pk_pq8_engine *e = (pk_pq8_engine *)pair[0];
    int idx = (int)pair[1];
    free(pair);

    unsigned long seen = 0;
    pthread_mutex_lock(&e->pool_mu);
    for (;;) {
        while (!e->pool_stop && e->pool_gen == seen) {
            pthread_cond_wait(&e->pool_wake, &e->pool_mu);
        }
        if (e->pool_stop) break;
        seen = e->pool_gen;
        pq8_job job = e->pool_job;
        int total = e->n_threads;
        pthread_mutex_unlock(&e->pool_mu);

        if (job.mode == 0) {
            int64_t groups = (job.n_out + 3) / 4;
            int64_t g_lo = (groups * idx) / total;
            int64_t g_hi = (groups * (idx + 1)) / total;
            int64_t c_lo = g_lo * 4;
            int64_t c_hi = g_hi * 4 < job.n_out ? g_hi * 4 : job.n_out;
            if (c_lo < c_hi) exec_linear_slice(&job, c_lo, c_hi);
        } else if (job.mode == 1) {
            int64_t span = job.n_out - job.rows;
            int64_t t_lo = job.rows + (span * idx) / total;
            int64_t t_hi = job.rows + (span * (idx + 1)) / total;
            if (t_lo < t_hi) exec_mel_slice(e, job.fx, job.n_in, t_lo, t_hi);
        } else if (job.mode == 2) {
            int64_t o_lo = (job.n_out * idx) / total;
            int64_t o_hi = (job.n_out * (idx + 1)) / total;
            if (o_lo < o_hi) exec_conv1x1_slice(&job, o_lo, o_hi);
        }

        pthread_mutex_lock(&e->pool_mu);
        e->pool_pending--;
        if (e->pool_pending == 0) pthread_cond_signal(&e->pool_done);
    }
    pthread_mutex_unlock(&e->pool_mu);
    return NULL;
}

static void run_linear_pq8(
    pk_pq8_engine *e,
    int64_t rows, int64_t n_in, int64_t n_out,
    int act, int bias,
    const float *x,
    int64_t w_blk, int64_t b_off,
    float *y
) {
    quantize_act_rows(x, rows, n_in, e->act_codes, e->act_scales);
    pq8_job job = {
        .mode = 0,
        .rows = rows,
        .n_in = n_in,
        .n_out = n_out,
        .act = act,
        .bias = bias,
        .x_codes = e->act_codes,
        .x_scales = e->act_scales,
        .w_codes = e->wc + w_blk * 32,
        .w_scales = e->ws + w_blk,
        .b = bias ? (e->wf + b_off) : NULL,
        .y = y
    };

    if (e->n_threads <= 1 || rows * n_out < 4096) {
        exec_linear_slice(&job, 0, n_out);
        return;
    }

    pthread_mutex_lock(&e->pool_mu);
    e->pool_job = job;
    e->pool_pending = e->n_threads - 1;
    e->pool_gen++;
    pthread_cond_broadcast(&e->pool_wake);
    pthread_mutex_unlock(&e->pool_mu);

    int64_t groups = (n_out + 3) / 4;
    int64_t g_hi = groups / e->n_threads;
    int64_t c_hi = g_hi * 4 < n_out ? g_hi * 4 : n_out;
    if (c_hi > 0) exec_linear_slice(&job, 0, c_hi);

    pthread_mutex_lock(&e->pool_mu);
    while (e->pool_pending > 0) {
        pthread_cond_wait(&e->pool_done, &e->pool_mu);
    }
    pthread_mutex_unlock(&e->pool_mu);
}

/* Single-row (M=1) matvec for TDT LSTM & joint head on ARM64 +dotprod NEON */
static void run_matvec_pq8(
    pk_pq8_engine *e,
    int64_t rows, int64_t cols,
    const float *x,
    int64_t w_blk, int64_t b_off,
    int accumulate,
    float *y
) {
    int8_t xq[1024];
    float xs[32];
    quantize_act_rows(x, 1, cols, xq, xs);
    int64_t row_blk = cols / 32;
    const int8_t *w_base = e->wc + w_blk * 32;
    const uint16_t *ws_base = e->ws + w_blk;
    const float *b_base = e->wf + b_off;

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    int64_t r = 0;
    for (; r + 4 <= rows; r += 4) {
        float32x4_t acc = vld1q_f32(b_base + r);
        if (accumulate) acc = vaddq_f32(acc, vld1q_f32(y + r));
        const int8_t *w0 = w_base + (r + 0) * cols;
        const int8_t *w1 = w_base + (r + 1) * cols;
        const int8_t *w2 = w_base + (r + 2) * cols;
        const int8_t *w3 = w_base + (r + 3) * cols;
        const uint16_t *s0 = ws_base + (r + 0) * row_blk;
        const uint16_t *s1 = ws_base + (r + 1) * row_blk;
        const uint16_t *s2 = ws_base + (r + 2) * row_blk;
        const uint16_t *s3 = ws_base + (r + 3) * row_blk;
        for (int64_t sb = 0; sb < row_blk; sb++) {
            int64_t off = sb * 32;
            uint16_t h4[4] = { s0[sb], s1[sb], s2[sb], s3[sb] };
            float32x4_t vws = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(h4)));
            int8x16_t vxa = vld1q_s8(xq + off), vxb = vld1q_s8(xq + off + 16);
            int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w0 + off), vxa), vld1q_s8(w0 + off + 16), vxb);
            int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w1 + off), vxa), vld1q_s8(w1 + off + 16), vxb);
            int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w2 + off), vxa), vld1q_s8(w2 + off + 16), vxb);
            int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w3 + off), vxa), vld1q_s8(w3 + off + 16), vxb);
            int32x4_t s4 = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(s4), vmulq_n_f32(vws, xs[sb]));
        }
        vst1q_f32(y + r, acc);
    }
    for (; r < rows; r++) {
        float v = pq8_dot_row_w8a8(
            (coax_rv_s8){ w_base + r * cols, cols },
            (coax_rv_u16){ ws_base + r * row_blk, row_blk },
            (coax_rv_s8){ xq, cols },
            (coax_rv_f32){ xs, row_blk },
            b_base[r] + (accumulate ? y[r] : 0.0f)
        );
        y[r] = v;
    }
#else
    for (int64_t r = 0; r < rows; r++) {
        y[r] = pq8_dot_row_w8a8(
            (coax_rv_s8){ w_base + r * cols, cols },
            (coax_rv_u16){ ws_base + r * row_blk, row_blk },
            (coax_rv_s8){ xq, cols },
            (coax_rv_f32){ xs, row_blk },
            b_base[r] + (accumulate ? y[r] : 0.0f)
        );
    }
#endif
}

/* ---- Precomputed 512-FFT + Slaney log-mel frontend ---- */
static void init_fft512(pk_pq8_engine *e) {
    const double pi = 3.14159265358979323846264338327950288;
    for (int i = 0; i < 512; i++) {
        uint16_t rev = 0, x = (uint16_t)i;
        for (int b = 0; b < 9; b++) {
            rev = (uint16_t)((rev << 1) | (x & 1));
            x >>= 1;
        }
        e->bitrev[i] = rev;
    }
    for (int k = 0; k < 256; k++) {
        double ang = -2.0 * pi * (double)k / 512.0;
        e->tw_re[k] = cos(ang);
        e->tw_im[k] = sin(ang);
    }
    e->tw_re[0] = 1.0;  e->tw_im[0] = 0.0;
    e->tw_re[128] = 0.0; e->tw_im[128] = -1.0;
}

static void fft512_power(const pk_pq8_engine *e, const double frame[512], double power[257]) {
    double re[512], im[512];
    for (int i = 0; i < 512; i++) {
        re[i] = frame[e->bitrev[i]];
        im[i] = 0.0;
    }
    for (int len = 2; len <= 512; len <<= 1) {
        int half = len >> 1;
        int step = 512 / len;
        for (int base = 0; base < 512; base += len) {
            for (int j = 0; j < half; j++) {
                double wr = e->tw_re[j * step];
                double wi = e->tw_im[j * step];
                double ur = re[base + j], ui = im[base + j];
                double vr = re[base + j + half] * wr - im[base + j + half] * wi;
                double vi = re[base + j + half] * wi + im[base + j + half] * wr;
                re[base + j]        = ur + vr;
                im[base + j]        = ui + vi;
                re[base + j + half] = ur - vr;
                im[base + j + half] = ui - vi;
            }
        }
    }
    for (int b = 0; b < 257; b++) {
        power[b] = re[b] * re[b] + im[b] * im[b];
    }
}

static int extract_mel_features(
    pk_pq8_engine *e,
    const float *samples, int64_t n_samples,
    float *out_features, int64_t *out_valid_frames,
    char *err, size_t errcap
) {
    if (n_samples < 320 || n_samples > PQ8_MAX_SAMPLES) {
        if (err && errcap) snprintf(err, errcap, "audio must contain 320..327520 mono 16kHz samples");
        return 0;
    }
    for (int64_t i = 0; i < n_samples; i++) {
        float v = samples[i];
        if (!(v >= -1.0f && v <= 1.0f)) {
            if (err && errcap) snprintf(err, errcap, "audio sample out of [-1, 1] or non-finite");
            return 0;
        }
    }

    int64_t mels = e->hdr.arch.mels;
    int64_t valid = n_samples / 160;
    int64_t start_frame = 0;

    /* Reuse unchanged interior STFT/mel frames when appending 650 ms chunks! */
    if (e->pcm_cached_n > 0 && n_samples >= e->pcm_cached_n &&
        memcmp(e->pcm_cache, samples, (size_t)e->pcm_cached_n * sizeof(float)) == 0) {
        while (start_frame < valid && start_frame * 160 + 200 <= e->pcm_cached_n) {
            start_frame++;
        }
    } else {
        e->pcm_cached_n = 0;
    }

    if (valid > start_frame) {
        if (e->n_threads <= 1 || (valid - start_frame) < 32) {
            exec_mel_slice(e, samples, n_samples, start_frame, valid);
        } else {
            pq8_job job = { .mode = 1, .rows = start_frame, .n_in = n_samples, .n_out = valid, .fx = samples };
            pthread_mutex_lock(&e->pool_mu);
            e->pool_job = job;
            e->pool_pending = e->n_threads - 1;
            e->pool_gen++;
            pthread_cond_broadcast(&e->pool_wake);
            pthread_mutex_unlock(&e->pool_mu);
            int64_t t_hi = start_frame + (valid - start_frame) / e->n_threads;
            if (t_hi > start_frame) exec_mel_slice(e, samples, n_samples, start_frame, t_hi);
            pthread_mutex_lock(&e->pool_mu);
            while (e->pool_pending > 0) pthread_cond_wait(&e->pool_done, &e->pool_mu);
            pthread_mutex_unlock(&e->pool_mu);
        }
    }

    memcpy(e->pcm_cache, samples, (size_t)n_samples * sizeof(float));
    e->pcm_cached_n = n_samples;

    /* Per-feature valid-length sample normalization into mel-major [mels, valid] */
    const double dev_guard = 0.00001;
    for (int64_t m = 0; m < mels; m++) {
        double sum = 0.0;
        for (int64_t t = 0; t < valid; t++) sum += e->raw_mel_cache[t * mels + m];
        double mean = sum / (double)valid;
        double var_sum = 0.0;
        for (int64_t t = 0; t < valid; t++) {
            double dv = e->raw_mel_cache[t * mels + m] - mean;
            var_sum += dv * dv;
        }
        double dev = sqrt(var_sum / (double)(valid - 1)) + dev_guard;
        float *dst = out_features + m * valid;
        for (int64_t t = 0; t < valid; t++) {
            dst[t] = (float)((e->raw_mel_cache[t * mels + m] - mean) / dev);
        }
    }
    *out_valid_frames = valid;
    return 1;
}

/* ---- CPU / ARM64 +dotprod NEON FastConformer Encoder & Greedy TDT Decoder ---- */
static void layer_norm_f32(int64_t rows, int64_t d, const float *x, const float *gain, const float *bias, float *y) {
    for (int64_t r = 0; r < rows; r++) {
        const float *xr = x + r * d;
        float *yr = y + r * d;
        double sum = 0.0;
        for (int64_t c = 0; c < d; c++) sum += (double)xr[c];
        double mean = sum / (double)d;
        double vs = 0.0;
        for (int64_t c = 0; c < d; c++) {
            double dv = (double)xr[c] - mean;
            vs += dv * dv;
        }
        float inv = (float)(1.0 / sqrt(vs / (double)d + 1e-5));
        for (int64_t c = 0; c < d; c++) {
            yr[c] = ((xr[c] - (float)mean) * inv) * gain[c] + bias[c];
        }
    }
}

static void conv2d_sub_cpu(
    pk_pq8_engine *e,
    int64_t ih, int64_t iw, int64_t ic, int64_t oc, int64_t groups,
    int64_t k, int64_t stride, int64_t pad, int relu,
    const float *x, const float *w, const float *b, float *y
) {
    int64_t oh = (ih + 2 * pad - k) / stride + 1;
    int64_t ow = (iw + 2 * pad - k) / stride + 1;
    if (groups == 1 && k == 1 && stride == 1 && pad == 0) {
        pq8_job job = { .mode = 2, .rows = oh * ow, .n_in = ic, .n_out = oc, .act = relu, .fx = x, .fw = w, .b = b, .y = y };
        if (e->n_threads <= 1 || oc < 16) {
            exec_conv1x1_slice(&job, 0, oc);
            return;
        }
        pthread_mutex_lock(&e->pool_mu);
        e->pool_job = job;
        e->pool_pending = e->n_threads - 1;
        e->pool_gen++;
        pthread_cond_broadcast(&e->pool_wake);
        pthread_mutex_unlock(&e->pool_mu);
        int64_t o_hi = oc / e->n_threads;
        if (o_hi > 0) exec_conv1x1_slice(&job, 0, o_hi);
        pthread_mutex_lock(&e->pool_mu);
        while (e->pool_pending > 0) pthread_cond_wait(&e->pool_done, &e->pool_mu);
        pthread_mutex_unlock(&e->pool_mu);
        return;
    }
    int64_t per = ic / groups;
    int64_t oc_per_g = oc / groups;
    for (int64_t o = 0; o < oc; o++) {
        int64_t g = o / oc_per_g;
        float bv = b[o];
        for (int64_t r = 0; r < oh; r++) {
            for (int64_t c = 0; c < ow; c++) {
                float sum = bv;
                for (int64_t ch = 0; ch < per; ch++) {
                    const float *xch = x + ((g * per + ch) * ih) * iw;
                    const float *wch = w + ((o * per + ch) * k) * k;
                    for (int64_t kr = 0; kr < k; kr++) {
                        int64_t yr = r * stride + kr - pad;
                        if (yr < 0 || yr >= ih) continue;
                        for (int64_t kc = 0; kc < k; kc++) {
                            int64_t yc = c * stride + kc - pad;
                            if (yc >= 0 && yc < iw) {
                                sum += xch[yr * iw + yc] * wch[kr * k + kc];
                            }
                        }
                    }
                }
                if (relu && sum < 0.0f) sum = 0.0f;
                y[(o * oh + r) * ow + c] = sum;
            }
        }
    }
}

static int ensure_cpu_work(pk_pq8_engine *e, size_t floats, size_t act_elems) {
    if (e->work_arena_floats < floats) {
        free(e->work_arena);
        e->work_arena = calloc(floats, sizeof(float));
        if (!e->work_arena) { e->work_arena_floats = 0; return 0; }
        e->work_arena_floats = floats;
    }
    if (e->act_cap_elems < act_elems) {
        free(e->act_codes);
        free(e->act_scales);
        e->act_codes = calloc(act_elems, 1);
        e->act_scales = calloc(act_elems / 32 + 1, sizeof(float));
        if (!e->act_codes || !e->act_scales) { e->act_cap_elems = 0; return 0; }
        e->act_cap_elems = act_elems;
    }
    return 1;
}

static int cpu_encode_pq8(
    pk_pq8_engine *e,
    const float *features, int64_t feat_frames,
    float *out_encoded, int64_t *out_enc_frames,
    char *err, size_t errcap
) {
    coax_t_Pq8Arch a = e->hdr.arch;
    int64_t t1 = (feat_frames + 1) / 2, f1 = (a.mels + 1) / 2;
    int64_t t2 = (t1 + 1) / 2,          f2 = (f1 + 1) / 2;
    int64_t t3 = (t2 + 1) / 2,          f3 = (f2 + 1) / 2;
    int64_t n = t3;
    int64_t d = a.enc_dim;
    int64_t H = a.ff_hidden;
    int64_t conv_sz = a.channels * t1 * f1;
    int64_t nd = n * d;
    int64_t np = (2 * n - 1) * d;
    int64_t wide = a.channels * f3;

    size_t need = (size_t)(feat_frames * a.mels + 2 * conv_sz + 8 * nd + n * H + 2 * np + 2 * nd + 1024);
    size_t max_act = (size_t)((2 * n > 64 ? 2 * n : 64) * (H > wide ? H : wide));
    if (!ensure_cpu_work(e, need, max_act)) {
        if (err && errcap) snprintf(err, errcap, "out of memory for CPU .pq8 arena");
        return 0;
    }

    float *ptr = e->work_arena;
    float *in_tm = ptr; ptr += feat_frames * a.mels;
    float *ca    = ptr; ptr += conv_sz;
    float *cb    = ptr; ptr += conv_sz;
    float *h     = ptr; ptr += nd;
    float *an    = ptr; ptr += nd;
    float *ffw   = ptr; ptr += n * H;
    float *q     = ptr; ptr += nd;
    float *k     = ptr; ptr += nd;
    float *v     = ptr; ptr += nd;
    float *ctx   = ptr; ptr += nd;
    float *pos   = ptr; ptr += np;
    float *rp    = ptr; ptr += np;
    float *two   = ptr; ptr += 2 * nd;
    float *glu   = ptr; ptr += nd;
    float *cv    = ptr; ptr += nd;

    /* Transpose mel-major [mels, feat_frames] -> [feat_frames, mels] */
    for (int64_t t = 0; t < feat_frames; t++) {
        for (int64_t m = 0; m < a.mels; m++) {
            in_tm[t * a.mels + m] = features[m * feat_frames + t];
        }
    }

    /* Relative sinusoidal position table */
    int64_t half_d = d / 2;
    for (int64_t r = 0; r < 2 * n - 1; r++) {
        double p = (double)(n - 1 - r);
        float *row = pos + r * d;
        for (int64_t j = 0; j < half_d; j++) {
            double freq = 1.0 / pow(10000.0, (double)(2 * j) / (double)d);
            row[2 * j]     = (float)sin(p * freq);
            row[2 * j + 1] = (float)cos(p * freq);
        }
    }

    /* 3-stage stride-2 subsampling */
    conv2d_sub_cpu(e, feat_frames, a.mels, 1, a.channels, 1, 3, 2, 1, 1, in_tm, e->wf + e->sub.conv0_w, e->wf + e->sub.conv0_b, ca);
    conv2d_sub_cpu(e, t1, f1, a.channels, a.channels, a.channels, 3, 2, 1, 0, ca, e->wf + e->sub.dw1_w, e->wf + e->sub.dw1_b, cb);
    conv2d_sub_cpu(e, t2, f2, a.channels, a.channels, 1, 1, 1, 0, 1, cb, e->wf + e->sub.pw1_w, e->wf + e->sub.pw1_b, ca);
    conv2d_sub_cpu(e, t2, f2, a.channels, a.channels, a.channels, 3, 2, 1, 0, ca, e->wf + e->sub.dw2_w, e->wf + e->sub.dw2_b, cb);
    conv2d_sub_cpu(e, t3, f3, a.channels, a.channels, 1, 1, 1, 0, 1, cb, e->wf + e->sub.pw2_w, e->wf + e->sub.pw2_b, ca);

    /* Gather channel-major [channels, n, f3] -> [n, channels * f3] */
    for (int64_t t = 0; t < n; t++) {
        for (int64_t ch = 0; ch < a.channels; ch++) {
            for (int64_t f = 0; f < f3; f++) {
                cb[t * wide + ch * f3 + f] = ca[(ch * n + t) * f3 + f];
            }
        }
    }

    run_linear_pq8(e, n, wide, d, 0, 1, cb, e->sub.out_q8_blk, e->sub.out_b, h);
    if (a.xscale) {
        float sc = sqrtf((float)d);
        for (int64_t i = 0; i < nd; i++) h[i] *= sc;
    }

    int64_t hd = d / a.heads;
    float att_scale = 1.0f / sqrtf((float)hd);

    for (int64_t layer = 0; layer < a.enc_layers; layer++) {
        coax_t_Pq8LayerAt l = pq8_parakeet_layer_at(a, layer);

        /* FF1 */
        layer_norm_f32(n, d, h, e->wf + l.ff1_norm, e->wf + l.ff1_norm + d, an);
        run_linear_pq8(e, n, d, H, 1, 1, an, l.ff1_w1_blk, l.ff1_b1, ffw);
        run_linear_pq8(e, n, H, d, 0, 1, ffw, l.ff1_w2_blk, l.ff1_b2, ctx);
        for (int64_t i = 0; i < nd; i++) h[i] += 0.5f * ctx[i];

        /* Rel-pos MHA */
        layer_norm_f32(n, d, h, e->wf + l.att_norm, e->wf + l.att_norm + d, an);
        run_linear_pq8(e, n, d, d, 0, 1, an, l.att_q_blk, l.att_bq, q);
        run_linear_pq8(e, n, d, d, 0, 1, an, l.att_k_blk, l.att_bk, k);
        run_linear_pq8(e, n, d, d, 0, 1, an, l.att_v_blk, l.att_bv, v);
        run_linear_pq8(e, 2 * n - 1, d, d, 0, 0, pos, l.att_pos_blk, 0, rp);

        const float *bu = e->wf + l.att_u;
        const float *bv = e->wf + l.att_v;
        for (int64_t head = 0; head < a.heads; head++) {
            int64_t h_at = head * hd;
            for (int64_t qi = 0; qi < n; qi++) {
                float qu[128], qv[128], acc[128] = {0};
                for (int64_t m = 0; m < hd; m++) {
                    float qc = q[qi * d + h_at + m];
                    qu[m] = qc + bu[h_at + m];
                    qv[m] = qc + bv[h_at + m];
                }
                float best = -3.0e38f, sum = 0.0f;
                for (int64_t kj = 0; kj < n; kj++) {
                    int64_t rel = n - 1 - qi + kj;
                    const float *kr = k + kj * d + h_at;
                    const float *pr = rp + rel * d + h_at;
                    float score = 0.0f;
                    for (int64_t m = 0; m < hd; m++) score += qu[m] * kr[m] + qv[m] * pr[m];
                    score *= att_scale;
                    if (score > best) {
                        float fac = expf(best - score);
                        sum *= fac;
                        for (int64_t m = 0; m < hd; m++) acc[m] *= fac;
                        best = score;
                    }
                    float prob = expf(score - best);
                    sum += prob;
                    const float *vr = v + kj * d + h_at;
                    for (int64_t m = 0; m < hd; m++) acc[m] += prob * vr[m];
                }
                float inv_sum = 1.0f / sum;
                for (int64_t m = 0; m < hd; m++) ctx[qi * d + h_at + m] = acc[m] * inv_sum;
            }
        }
        run_linear_pq8(e, n, d, d, 0, 1, ctx, l.att_o_blk, l.att_bo, an);
        for (int64_t i = 0; i < nd; i++) h[i] += an[i];

        /* Conv module */
        layer_norm_f32(n, d, h, e->wf + l.conv_norm, e->wf + l.conv_norm + d, an);
        run_linear_pq8(e, n, d, 2 * d, 0, 1, an, l.conv_pw1_blk, l.conv_bpw1, two);
        for (int64_t r = 0; r < n; r++) {
            const float *tr = two + r * 2 * d;
            float *gr = glu + r * d;
            for (int64_t c = 0; c < d; c++) gr[c] = tr[c] / (1.0f + expf(-tr[d + c]));
        }
        const float *dw_w = e->wf + l.conv_dw_w;
        const float *dw_b = e->wf + l.conv_dw_b;
        const float *bn   = e->wf + l.conv_bn;
        int64_t pad = (a.conv_kernel - 1) / 2;
        for (int64_t r = 0; r < n; r++) {
            for (int64_t c = 0; c < d; c++) {
                float s = dw_b[c];
                const float *wc = dw_w + c * a.conv_kernel;
                for (int64_t tap = 0; tap < a.conv_kernel; tap++) {
                    int64_t at = r + tap - pad;
                    if (at >= 0 && at < n) s += glu[at * d + c] * wc[tap];
                }
                s = (s - bn[c]) / sqrtf(bn[d + c] + 1e-5f) * bn[2 * d + c] + bn[3 * d + c];
                cv[r * d + c] = silu_f32(s);
            }
        }
        run_linear_pq8(e, n, d, d, 0, 1, cv, l.conv_pw2_blk, l.conv_bpw2, an);
        for (int64_t i = 0; i < nd; i++) h[i] += an[i];

        /* FF2 + final norm */
        layer_norm_f32(n, d, h, e->wf + l.ff2_norm, e->wf + l.ff2_norm + d, an);
        run_linear_pq8(e, n, d, H, 1, 1, an, l.ff2_w1_blk, l.ff2_b1, ffw);
        run_linear_pq8(e, n, H, d, 0, 1, ffw, l.ff2_w2_blk, l.ff2_b2, ctx);
        for (int64_t i = 0; i < nd; i++) h[i] += 0.5f * ctx[i];
        layer_norm_f32(n, d, h, e->wf + l.out_norm, e->wf + l.out_norm + d, h);
    }

    memcpy(out_encoded, h, (size_t)nd * sizeof(float));
    *out_enc_frames = n;
    return 1;
}

static void step_pred_cpu(pk_pq8_engine *e, int64_t token, float *h_state, float *c_state, float *x_buf, float *dec_out, float *gates) {
    coax_t_Pq8Arch a = e->hdr.arch;
    int64_t P = a.pred_dim;
    int64_t J = a.joint_dim;
    if (token == a.vocab_size) {
        memset(x_buf, 0, (size_t)P * sizeof(float));
    } else {
        int64_t rb = P / 32;
        int64_t eb = e->dec.embed_blk + token * rb;
        for (int64_t b = 0; b < rb; b++) {
            float sc = f16_to_f32_fast(e->ws[eb + b]);
            const int8_t *src = e->wc + (eb + b) * 32;
            for (int k = 0; k < 32; k++) x_buf[b * 32 + k] = (float)src[k] * sc;
        }
    }

    int64_t g4 = 4 * P;
    for (int64_t l = 0; l < a.pred_layers; l++) {
        int64_t w_ih = e->dec.lstm_w_base_blk + l * (2 * e->dec.lstm_gate_blocks);
        int64_t w_hh = w_ih + e->dec.lstm_gate_blocks;
        int64_t b_ih = e->dec.lstm_b_base + l * (8 * P);
        int64_t b_hh = b_ih + g4;
        float *lh = h_state + l * P;
        float *lc = c_state + l * P;

        run_matvec_pq8(e, g4, P, x_buf, w_ih, b_ih, 0, gates);
        run_matvec_pq8(e, g4, P, lh, w_hh, b_hh, 1, gates);

        for (int64_t j = 0; j < P; j++) {
            double ig = 1.0 / (1.0 + exp(-(double)gates[j]));
            double fg = 1.0 / (1.0 + exp(-(double)gates[P + j]));
            double gg = tanh((double)gates[2 * P + j]);
            double og = 1.0 / (1.0 + exp(-(double)gates[3 * P + j]));
            float cn = (float)(fg * (double)lc[j] + ig * gg);
            lc[j] = cn;
            float hn = (float)(og * tanh((double)cn));
            lh[j] = hn;
            x_buf[j] = hn;
        }
    }
    run_matvec_pq8(e, J, P, x_buf, e->dec.pred_w_blk, e->dec.pred_b, 0, dec_out);
}

static int cpu_decode_pq8_ex(
    pk_pq8_engine *e,
    const float *encoded, int64_t enc_frames,
    int proj_ready,
    int64_t *out_tokens, int64_t *out_frames, int64_t max_tokens,
    int64_t *out_written,
    char *err, size_t errcap
) {
    coax_t_Pq8Arch a = e->hdr.arch;
    int64_t d = a.enc_dim, J = a.joint_dim, P = a.pred_dim;
    int64_t V = a.vocab_size, outputs = e->dec.outputs;

    size_t need = (size_t)(enc_frames * J + 2 * a.pred_layers * P + P + 2 * J + outputs + 4 * P + 64);
    if (!ensure_cpu_work(e, need, (size_t)(enc_frames * d + outputs + 64))) {
        if (err && errcap) snprintf(err, errcap, "out of memory for CPU TDT decoder");
        return 0;
    }

    float *proj   = e->work_arena;
    float *h_st   = proj + enc_frames * J;
    float *c_st   = h_st + a.pred_layers * P;
    float *x_buf  = c_st + a.pred_layers * P;
    float *dec_o  = x_buf + P;
    float *z_buf  = dec_o + J;
    float *logits = z_buf + J;
    float *gates  = logits + outputs;

    if (!proj_ready) {
        run_linear_pq8(e, enc_frames, d, J, 0, 1, encoded, e->dec.enc_w_blk, e->dec.enc_b, proj);
    }
    memset(h_st, 0, (size_t)(2 * a.pred_layers * P) * sizeof(float));
    step_pred_cpu(e, V, h_st, c_st, x_buf, dec_o, gates);

    int64_t t = 0, symbols = 0, written = 0;
    while (t < enc_frames) {
        const float *et = proj + t * J;
        for (int64_t j = 0; j < J; j++) {
            float v = et[j] + dec_o[j];
            z_buf[j] = v > 0.0f ? v : 0.0f;
        }
        if (outputs >= 4096 && e->n_threads > 1) {
            run_linear_pq8(e, 1, J, outputs, 0, 1, z_buf, e->dec.head_w_blk, e->dec.head_b, logits);
        } else {
            run_matvec_pq8(e, outputs, J, z_buf, e->dec.head_w_blk, e->dec.head_b, 0, logits);
        }

        int64_t tok = 0;
        for (int64_t k = 0; k <= V; k++) {
            if (!isfinite(logits[k])) {
                if (err && errcap) snprintf(err, errcap, "non-finite TDT logit");
                return 0;
            }
            if (logits[k] > logits[tok]) tok = k;
        }
        int64_t dur = 0;
        for (int64_t k = 1; k < a.durations; k++) {
            if (!isfinite(logits[V + 1 + k])) {
                if (err && errcap) snprintf(err, errcap, "non-finite TDT duration logit");
                return 0;
            }
            if (logits[V + 1 + k] > logits[V + 1 + dur]) dur = k;
        }

        int blank = (tok == V);
        int64_t skip = dur;
        if (blank && skip == 0) skip = 1;
        if (skip == 0 && symbols + 1 == 10) skip = 1;
        if (!blank) {
            if (written >= max_tokens) {
                if (err && errcap) snprintf(err, errcap, "token buffer capacity exceeded");
                return 0;
            }
            out_tokens[written] = tok;
            out_frames[written] = t;
            written++;
            step_pred_cpu(e, tok, h_st, c_st, x_buf, dec_o, gates);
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

static int cpu_decode_pq8(
    pk_pq8_engine *e,
    const float *encoded, int64_t enc_frames,
    int64_t *out_tokens, int64_t *out_frames, int64_t max_tokens,
    int64_t *out_written,
    char *err, size_t errcap
) {
    return cpu_decode_pq8_ex(e, encoded, enc_frames, 0, out_tokens, out_frames, max_tokens, out_written, err, errcap);
}

/* ---- Foreign hooks for Coax rescore.coax (.pq8 4-nat forward-sum) ---- */
int64_t cxpk_pq8_enc_proj(int64_t frames, coax_v_f32 enc, coax_v_f32 proj) {
    pk_pq8_engine *e = tls_rescore_engine;
    if (!e || frames < 1 || enc.count < frames * e->hdr.arch.enc_dim || proj.count < frames * e->hdr.arch.joint_dim) return 0;
#ifdef PSIONIC_PARAKEET_METAL
    if (e->has_metal && e->metal_gate_open && e->metal) {
        if (pk_pq8_metal_project_enc(e->metal, enc.data, frames, proj.data)) return 1;
    }
#endif
    if (!ensure_cpu_work(e, 1024, (size_t)(frames * e->hdr.arch.enc_dim + 64))) return 0;
    run_linear_pq8(e, frames, e->hdr.arch.enc_dim, e->hdr.arch.joint_dim, 0, 1, enc.data, e->dec.enc_w_blk, e->dec.enc_b, proj.data);
    return 1;
}

int64_t cxpk_pq8_step_pred(int64_t label, coax_v_f32 work) {
    pk_pq8_engine *e = tls_rescore_engine;
    if (!e) return 0;
    coax_t_Pq8Arch a = e->hdr.arch;
    int64_t frames = e->work_arena_floats > 0 ? 0 : 0;
    (void)frames;
    /* Offsets in work follow tdt_plan(s, c.frames):
     * at_h = frames * J; derive frames from work layout via pkr_pq8_work! */
    int64_t P = a.pred_dim, J = a.joint_dim, outputs = e->dec.outputs;
    int64_t fixed = 2 * (2 * a.pred_layers * P) + P + 3 * J + outputs + 4 * P;
    int64_t f = (work.count - fixed) / J;
    if (f < 1) return 0;
    int64_t at_h = f * J;
    int64_t at_c = at_h + a.pred_layers * P;
    int64_t at_x = at_c + a.pred_layers * P;
    int64_t at_dec = at_x + P;
    int64_t at_gates = at_dec + 2 * J + outputs;
    step_pred_cpu(e, label, work.data + at_h, work.data + at_c, work.data + at_x, work.data + at_dec, work.data + at_gates);
    return 1;
}

int64_t cxpk_pq8_step_joint(int64_t frame, coax_v_f32 work) {
    pk_pq8_engine *e = tls_rescore_engine;
    if (!e) return 0;
    coax_t_Pq8Arch a = e->hdr.arch;
    int64_t P = a.pred_dim, J = a.joint_dim, outputs = e->dec.outputs;
    int64_t fixed = 2 * (2 * a.pred_layers * P) + P + 3 * J + outputs + 4 * P;
    int64_t f = (work.count - fixed) / J;
    if (f < 1 || frame < 0 || frame >= f) return 0;
    int64_t at_dec = f * J + 2 * a.pred_layers * P + P;
    int64_t at_z = at_dec + J;
    int64_t at_logits = at_z + J;
    const float *et = work.data + frame * J;
    const float *dt = work.data + at_dec;
    float *z = work.data + at_z;
    for (int64_t j = 0; j < J; j++) {
        float v = et[j] + dt[j];
        z[j] = v > 0.0f ? v : 0.0f;
    }
    run_matvec_pq8(e, outputs, J, z, e->dec.head_w_blk, e->dec.head_b, 0, work.data + at_logits);
    return 1;
}

/* ---- Public internal lifecycle & dispatch ---- */
pk_pq8_engine *pk_pq8_open(const char *path, int preferred_backend, char *err, size_t errcap) {
    if (!path || preferred_backend < 0 || preferred_backend > 2) {
        if (err && errcap) snprintf(err, errcap, "invalid .pq8 path or backend preference");
        return NULL;
    }
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        if (err && errcap) snprintf(err, errcap, "cannot open .pq8 model file");
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 16384) {
        close(fd);
        if (err && errcap) snprintf(err, errcap, "invalid .pq8 file size");
        return NULL;
    }
    size_t map_bytes = (size_t)st.st_size;
    void *map = mmap(NULL, map_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) {
        if (err && errcap) snprintf(err, errcap, "cannot mmap .pq8 model file");
        return NULL;
    }

    coax_t_Pq8Header hdr = {0};
    coax_t_Pq8Status hs = pq8_admit_header(
        (coax_rv_u8){ (const uint8_t *)map, (int64_t)(map_bytes < 128 ? map_bytes : 128) },
        (int64_t)map_bytes,
        (coax_v_t_Pq8Header){ &hdr, 1 }
    );
    if (hs != COAX_Pq8Status_ok || hdr.arch.arch_id == 3) {
        munmap(map, map_bytes);
        if (err && errcap) snprintf(err, errcap, ".pq8 header refused by #authority (status %d)", (int)hs);
        return NULL;
    }

    pk_pq8_engine *e = calloc(1, sizeof(*e));
    if (!e) {
        munmap(map, map_bytes);
        if (err && errcap) snprintf(err, errcap, "out of memory");
        return NULL;
    }
    e->map_base = (uint8_t *)map;
    e->map_bytes = map_bytes;
    e->hdr = hdr;
    e->sub = pq8_parakeet_sub_at(hdr.arch);
    e->dec = pq8_parakeet_dec_at(hdr.arch);
    e->wf  = (const float *)(e->map_base + hdr.f32_off);
    e->wc  = (const int8_t *)(e->map_base + hdr.q8_off);
    e->ws  = (const uint16_t *)(e->map_base + hdr.scale_off);
    e->preferred_backend = preferred_backend;

    pthread_mutex_init(&e->pool_mu, NULL);
    pthread_cond_init(&e->pool_wake, NULL);
    pthread_cond_init(&e->pool_done, NULL);

    e->pieces = calloc((size_t)hdr.arch.vocab_size, sizeof(coax_string));
    e->mel_bank = calloc((size_t)(hdr.arch.mels * 257), sizeof(double));
    e->pcm_cache = calloc(PQ8_MAX_SAMPLES, sizeof(float));
    e->raw_mel_cache = calloc((size_t)(PQ8_MAX_FRAMES * hdr.arch.mels), sizeof(double));
    if (!e->pieces || !e->mel_bank || !e->pcm_cache || !e->raw_mel_cache) {
        if (err && errcap) snprintf(err, errcap, "out of memory");
        pk_pq8_close(e);
        return NULL;
    }

    coax_t_Pq8Status vs = pq8_admit_vocab_table(
        (coax_rv_u8){ e->map_base + hdr.vocab_off, hdr.vocab_bytes },
        hdr.arch.vocab_size,
        (coax_v_string){ e->pieces, hdr.arch.vocab_size }
    );
    if (vs != COAX_Pq8Status_ok) {
        if (err && errcap) snprintf(err, errcap, ".pq8 vocab table refused (status %d)", (int)vs);
        pk_pq8_close(e);
        return NULL;
    }

    coax_t_Pq8Status bs = pq8_validate_blocks(
        (coax_rv_s8){ e->wc, hdr.q8_blocks * 32 },
        (coax_rv_u16){ e->ws, hdr.q8_blocks }
    );
    if (bs != COAX_Pq8Status_ok) {
        if (err && errcap) snprintf(err, errcap, ".pq8 blocks refused (-128 or bad scale, status %d)", (int)bs);
        pk_pq8_close(e);
        return NULL;
    }

    if (!pkr_pq8_mel_tables(hdr.arch.mels, (coax_v_f64){ e->mel_bank, hdr.arch.mels * 257 }, (coax_v_f64){ e->window, 512 })) {
        if (err && errcap) snprintf(err, errcap, "cannot build Slaney mel tables");
        pk_pq8_close(e);
        return NULL;
    }
    init_fft512(e);

    /* Start persistent NEON worker threads (up to 8) */
    long cores = 8;
#ifdef _SC_NPROCESSORS_ONLN
    cores = sysconf(_SC_NPROCESSORS_ONLN);
#endif
    int target = cores < 1 ? 1 : (cores > PQ8_MAX_WORKERS ? PQ8_MAX_WORKERS : (int)cores);
    e->n_threads = 1;
    for (int i = 1; i < target; i++) {
        intptr_t *pair = malloc(2 * sizeof(intptr_t));
        if (!pair) break;
        pair[0] = (intptr_t)e;
        pair[1] = (intptr_t)e->n_threads;
        if (pthread_create(&e->workers[e->n_threads - 1], NULL, pool_worker, pair) != 0) {
            free(pair);
            break;
        }
        e->n_threads++;
    }

    if (preferred_backend == 1 || preferred_backend == 2) {
#ifdef PSIONIC_PARAKEET_METAL
        char m_err[256] = {0};
        e->metal = pk_pq8_metal_open(hdr, e->map_base, m_err, sizeof(m_err));
        if (e->metal) {
            e->has_metal = 1;
            e->metal_gate_open = 1;
        } else if (preferred_backend == 1) {
            if (err && errcap) snprintf(err, errcap, "%s", m_err[0] ? m_err : "Apple Metal unavailable");
            pk_pq8_close(e);
            return NULL;
        }
#else
        if (preferred_backend == 1) {
            if (err && errcap) snprintf(err, errcap, "this build has no GPU backend");
            pk_pq8_close(e);
            return NULL;
        }
#endif
    }
    return e;
}

void pk_pq8_clear(pk_pq8_engine *e) {
    if (!e) return;
    e->pcm_cached_n = 0;
    if (e->pcm_cache) wipe_mem(e->pcm_cache, PQ8_MAX_SAMPLES * sizeof(float));
    if (e->raw_mel_cache) wipe_mem(e->raw_mel_cache, (size_t)(PQ8_MAX_FRAMES * e->hdr.arch.mels) * sizeof(double));
    if (e->work_arena) wipe_mem(e->work_arena, e->work_arena_floats * sizeof(float));
    if (e->rescore_work) wipe_mem(e->rescore_work, e->rescore_work_floats * sizeof(float));
#ifdef PSIONIC_PARAKEET_METAL
    if (e->metal) pk_pq8_metal_clear_scratch(e->metal);
#endif
}

void pk_pq8_close(pk_pq8_engine *e) {
    if (!e) return;
    if (e->n_threads > 1) {
        pthread_mutex_lock(&e->pool_mu);
        e->pool_stop = 1;
        pthread_cond_broadcast(&e->pool_wake);
        pthread_mutex_unlock(&e->pool_mu);
        for (int i = 0; i < e->n_threads - 1; i++) {
            pthread_join(e->workers[i], NULL);
        }
    }
    pthread_mutex_destroy(&e->pool_mu);
    pthread_cond_destroy(&e->pool_wake);
    pthread_cond_destroy(&e->pool_done);
    pk_pq8_clear(e);
#ifdef PSIONIC_PARAKEET_METAL
    if (e->metal) pk_pq8_metal_close(e->metal);
#endif
    free(e->pieces);
    free(e->mel_bank);
    free(e->pcm_cache);
    free(e->raw_mel_cache);
    free(e->work_arena);
    free(e->act_codes);
    free(e->act_scales);
    free(e->rescore_work);
    if (e->map_base) munmap(e->map_base, e->map_bytes);
    free(e);
}

int pk_pq8_device(pk_pq8_engine *e) {
    if (!e) return -1;
    return (e->has_metal && e->metal_gate_open) ? 1 : 0;
}

int pk_pq8_threads(pk_pq8_engine *e) {
    return e ? e->n_threads : 0;
}

coax_t_Pq8Arch pk_pq8_arch(pk_pq8_engine *e) {
    return e ? e->hdr.arch : (coax_t_Pq8Arch){0};
}

coax_v_string pk_pq8_pieces(pk_pq8_engine *e) {
    if (!e) return (coax_v_string){ NULL, 0 };
    return (coax_v_string){ e->pieces, e->hdr.arch.vocab_size };
}

int64_t pk_pq8_clean_mmap_bytes(pk_pq8_engine *e) {
    return e ? (int64_t)e->map_bytes : 0;
}

int64_t pk_pq8_dirty_arena_bytes(pk_pq8_engine *e) {
    if (!e) return 0;
    int64_t b = (int64_t)(e->work_arena_floats * sizeof(float)
                        + e->act_cap_elems
                        + (e->act_cap_elems / 32) * sizeof(float)
                        + e->rescore_work_floats * sizeof(float));
#ifdef PSIONIC_PARAKEET_METAL
    if (e->metal) b += pk_pq8_metal_scratch_bytes(e->metal);
#endif
    return b;
}

int pk_pq8_drain_background(pk_pq8_engine *e, double max_wait_ms) {
    (void)max_wait_ms; /* Serialized under psionic_parakeet lock so any active batch has already waited */
    if (!e) return 0;
    e->metal_gate_open = 0;
#ifdef PSIONIC_PARAKEET_METAL
    if (e->metal) pk_pq8_metal_clear_scratch(e->metal);
#endif
    e->bg_drain_count++;
    return 1;
}

int pk_pq8_resume_foreground(pk_pq8_engine *e) {
    if (!e) return 0;
    if (e->has_metal) e->metal_gate_open = 1;
    return 1;
}

int64_t pk_pq8_bg_drain_count(pk_pq8_engine *e) {
    return e ? e->bg_drain_count : 0;
}

int pk_pq8_transcribe_features(
    pk_pq8_engine *e,
    const float *features, int64_t feat_frames,
    float *out_encoded, int64_t *out_enc_frames,
    int64_t *out_tokens, int64_t *out_token_frames, int64_t max_tokens,
    char *out_text, size_t text_cap,
    int64_t *out_text_bytes, int64_t *out_token_count,
    int *out_gpu_used,
    char *err, size_t errcap
) {
    if (!e || !features || feat_frames < 1 || feat_frames > PQ8_MAX_FRAMES) {
        if (err && errcap) snprintf(err, errcap, "feature frames must be 1..%d", PQ8_MAX_FRAMES);
        return 0;
    }
    int64_t enc_frames = (feat_frames + 7) / 8;
    int64_t written = 0;
    int gpu_used = 0;

#ifdef PSIONIC_PARAKEET_METAL
    if (e->has_metal && e->metal_gate_open && e->metal) {
        coax_t_Pq8Arch a = e->hdr.arch;
        size_t need = (size_t)(enc_frames * a.joint_dim + 2 * a.pred_layers * a.pred_dim + a.pred_dim + 2 * a.joint_dim + e->dec.outputs + 4 * a.pred_dim + 64);
        if (!ensure_cpu_work(e, need, (size_t)(enc_frames * a.enc_dim + e->dec.outputs + 64))) {
            if (err && errcap) snprintf(err, errcap, "out of memory for Metal+NEON TDT arena");
            return 0;
        }
        if (!pk_pq8_metal_encode_proj(e->metal, features, feat_frames, out_encoded, e->work_arena, err, errcap)) {
            return 0;
        }
        if (!cpu_decode_pq8_ex(e, out_encoded, enc_frames, 1, out_tokens, out_token_frames, max_tokens, &written, err, errcap)) {
            return 0;
        }
        gpu_used = 1;
    } else
#endif
    {
        if (!cpu_encode_pq8(e, features, feat_frames, out_encoded, &enc_frames, err, errcap)) return 0;
        if (!cpu_decode_pq8(e, out_encoded, enc_frames, out_tokens, out_token_frames, max_tokens, &written, err, errcap)) return 0;
    }

    if (text_cap < 1) {
        if (err && errcap) snprintf(err, errcap, "output text buffer too small");
        return 0;
    }
    int64_t tn = pkr_render_text(
        (coax_v_string){ e->pieces, e->hdr.arch.vocab_size },
        (coax_v_s64){ out_tokens, written },
        (coax_v_u8){ (uint8_t *)out_text, (int64_t)(text_cap - 1) }
    );
    if (tn < 0) {
        if (err && errcap) snprintf(err, errcap, "rendered text exceeds output capacity");
        return 0;
    }
    out_text[tn] = '\0';
    *out_enc_frames  = enc_frames;
    *out_text_bytes  = tn;
    *out_token_count = written;
    *out_gpu_used    = gpu_used;
    return 1;
}

int pk_pq8_transcribe(
    pk_pq8_engine *e,
    const float *samples, int64_t n_samples,
    float *out_features, int64_t *out_feat_frames,
    float *out_encoded, int64_t *out_enc_frames,
    int64_t *out_tokens, int64_t *out_token_frames, int64_t max_tokens,
    char *out_text, size_t text_cap,
    int64_t *out_text_bytes, int64_t *out_token_count,
    int *out_gpu_used,
    char *err, size_t errcap
) {
    int64_t feat_frames = 0;
    if (!extract_mel_features(e, samples, n_samples, out_features, &feat_frames, err, errcap)) return 0;
    if (!pk_pq8_transcribe_features(
            e, out_features, feat_frames, out_encoded, out_enc_frames,
            out_tokens, out_token_frames, max_tokens, out_text, text_cap,
            out_text_bytes, out_token_count, out_gpu_used, err, errcap)) {
        return 0;
    }
    *out_feat_frames = feat_frames;
    return 1;
}

int pk_pq8_decode_frames(
    pk_pq8_engine *e,
    const float *encoded, int64_t frames,
    int64_t *out_tokens, int64_t *out_token_frames, int64_t max_tokens,
    char *out_text, size_t text_cap,
    int64_t *out_text_bytes, int64_t *out_token_count,
    int *out_gpu_used,
    char *err, size_t errcap
) {
    int64_t written = 0;
    int gpu_used = 0;
#ifdef PSIONIC_PARAKEET_METAL
    if (e->has_metal && e->metal_gate_open && e->metal) {
        if (!pk_pq8_metal_decode_only(e->metal, encoded, frames, out_tokens, out_token_frames, max_tokens, &written, err, errcap)) {
            return 0;
        }
        gpu_used = 1;
    } else
#endif
    {
        if (!cpu_decode_pq8(e, encoded, frames, out_tokens, out_token_frames, max_tokens, &written, err, errcap)) return 0;
    }
    if (text_cap < 1) return 0;
    int64_t tn = pkr_render_text(
        (coax_v_string){ e->pieces, e->hdr.arch.vocab_size },
        (coax_v_s64){ out_tokens, written },
        (coax_v_u8){ (uint8_t *)out_text, (int64_t)(text_cap - 1) }
    );
    if (tn < 0) {
        if (err && errcap) snprintf(err, errcap, "rendered text exceeds output capacity");
        return 0;
    }
    out_text[tn] = '\0';
    *out_text_bytes  = tn;
    *out_token_count = written;
    *out_gpu_used    = gpu_used;
    return 1;
}

int pk_pq8_rescore(
    pk_pq8_engine *e,
    const float *encoded, int64_t frames,
    coax_t_PkvList *vocab,
    const int64_t *in_tokens, const int64_t *in_frames, int64_t in_count,
    int64_t *out_tokens, int64_t *out_frames, int64_t max_tokens,
    char *out_text, size_t text_cap,
    int64_t *out_text_bytes, int64_t *out_token_count,
    int64_t out_info[6]
) {
    memset(out_info, 0, 6 * sizeof(int64_t));
    if (!e || !vocab || vocab->count < 1 || in_count < 1) return 0;
    int64_t need = pkr_pq8_work(e->hdr.arch, frames);
    if (need < 1) { out_info[5] = 1; return 0; }
    if (e->rescore_work_floats < (size_t)need) {
        free(e->rescore_work);
        e->rescore_work = calloc((size_t)need, sizeof(float));
        if (!e->rescore_work) { e->rescore_work_floats = 0; out_info[5] = 1; return 0; }
        e->rescore_work_floats = (size_t)need;
    }

    tls_rescore_engine = e;
    int64_t k = pkr_rescore_pq8(
        e->hdr.arch,
        (coax_rv_f32){ e->wf, e->hdr.f32_count },
        (coax_rv_s8){ e->wc, e->hdr.q8_blocks * 32 },
        (coax_rv_u16){ e->ws, e->hdr.q8_blocks },
        (coax_v_f32){ (float *)encoded, frames * e->hdr.arch.enc_dim },
        frames,
        (coax_v_f32){ e->rescore_work, (int64_t)need },
        1,
        (coax_v_string){ e->pieces, e->hdr.arch.vocab_size },
        (coax_v_t_PkvList){ vocab, 1 },
        (coax_v_s64){ (int64_t *)in_tokens, in_count },
        (coax_v_s64){ (int64_t *)in_frames, in_count },
        (coax_v_s64){ out_tokens, max_tokens },
        (coax_v_s64){ out_frames, max_tokens },
        (coax_v_s64){ out_info, 5 }
    );
    tls_rescore_engine = NULL;
    if (k < 0) { out_info[5] = 3; return 0; }
    if (text_cap < 1) { out_info[5] = 3; return 0; }
    int64_t tn = pkr_render_text(
        (coax_v_string){ e->pieces, e->hdr.arch.vocab_size },
        (coax_v_s64){ out_tokens, k },
        (coax_v_u8){ (uint8_t *)out_text, (int64_t)(text_cap - 1) }
    );
    if (tn < 0) { out_info[5] = 3; return 0; }
    out_text[tn] = '\0';
    *out_text_bytes  = tn;
    *out_token_count = k;
    return 1;
}
