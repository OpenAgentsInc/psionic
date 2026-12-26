/* MM-01 (OpenAgentsInc/psionic#1296): Real Apple Silicon mmap + ARM64 NEON vdotq_s32
   + Grand Central Dispatch (dispatch_apply) benchmark host for 1 shared ~95.09 MB ZTR1
   frozen trunk + hot-swappable ZCT1 cartridges (Gate+Watchdog, Redact-BIO, Select-SPLADE,
   Span-Pointer, each <= 8 MiB on disk) at full d_ff = 1280 and MatFormer m_g = 640. */
#define _DARWIN_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#include "zealot-cartridge.h"
#include <arm_neon.h>
#include <dirent.h>
#include <dispatch/dispatch.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define ZB_D 768
#define ZB_KV 128
#define ZB_HEADS 12
#define ZB_KV_HEADS 2
#define ZB_DH 64
#define ZB_DFF 1280
#define ZB_LAYERS 16
#define ZB_VOCAB 32768
#define ZB_T 16
#define ZB_REQ 32
#define ZB_WORKERS 12
#define ZB_MAXRUNS 1024

typedef struct {
    int fd;
    size_t size;
    const uint8_t *ptr;
} MmapFile;

static uint64_t zb_splitmix(uint64_t seed, uint64_t counter) {
    uint64_t z = seed + 0x9e3779b97f4a7c15ull * (counter + 1);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static double zb_unit(uint64_t seed, uint64_t idx) {
    return (double)(zb_splitmix(seed, idx) >> 11) / 4503599627370496.0 - 1.0;
}

static int64_t zb_now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000000LL + (int64_t)t.tv_nsec;
}

static void zb_put_u32(uint8_t *b, size_t off, uint32_t v) {
    memcpy(b + off, &v, 4);
}
static void zb_put_u64(uint8_t *b, size_t off, uint64_t v) {
    memcpy(b + off, &v, 8);
}
static void zb_put_f64(uint8_t *b, size_t off, double v) {
    uint64_t u;
    memcpy(&u, &v, 8);
    zb_put_u64(b, off, u);
}

static void zb_quant_sym_row(uint64_t seed, uint64_t row_id, int cols, double amp, int zero_row, float *out_scale, int8_t *out_codes) {
    if (zero_row) {
        *out_scale = 0.0f;
        memset(out_codes, 0, (size_t)cols);
        return;
    }
    double row[ZB_DFF];
    double amax = 0.0;
    for (int c = 0; c < cols; c++) {
        double v = zb_unit(seed, row_id * (uint64_t)cols + (uint64_t)c) * amp;
        row[c] = v;
        double av = fabs(v);
        if (av > amax) amax = av;
    }
    float sc = (float)(amax / 127.0);
    *out_scale = sc;
    double inv = sc > 0.0f ? (1.0 / (double)sc) : 0.0;
    for (int c = 0; c < cols; c++) {
        double sv = row[c] * inv;
        if (sv > 127.0) sv = 127.0;
        if (sv < -127.0) sv = -127.0;
        int q = (int)lrint(sv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        out_codes[c] = (int8_t)q;
    }
}

static MmapFile zb_mmap_readonly(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open readonly"); exit(5); }
    struct stat st;
    if (fstat(fd, &st) != 0) { perror("fstat"); exit(5); }
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) { perror("mmap"); exit(5); }
    return (MmapFile){.fd = fd, .size = (size_t)st.st_size, .ptr = (const uint8_t *)p};
}

static void zb_munmap_file(MmapFile *mf) {
    if (mf->ptr && mf->ptr != MAP_FAILED) munmap((void *)mf->ptr, mf->size);
    if (mf->fd >= 0) close(mf->fd);
    mf->ptr = NULL;
    mf->fd = -1;
}

static void zb_write_ztr1_file(const char *path, coax_t_FeZealotSpec spec, const uint8_t bpe32[32], const uint8_t mrk32[32]) {
    coax_t_ZealotTrunkV1 lay = zc_ztr1_layout(spec);
    if (lay.total_bytes <= 0) { fprintf(stderr, "invalid ZTR1 layout\n"); exit(5); }
    uint8_t *buf = (uint8_t *)calloc(1, (size_t)lay.total_bytes);
    if (!buf) { perror("calloc ztr1"); exit(5); }

    memcpy(buf, "ZTR1\0\0\0\0", 8);
    zb_put_u32(buf, 8,  1u);
    zb_put_u32(buf, 12, (uint32_t)spec.vocab_size);
    zb_put_u32(buf, 16, (uint32_t)spec.d_model);
    zb_put_u32(buf, 20, (uint32_t)spec.n_layers);
    zb_put_u32(buf, 24, (uint32_t)spec.n_heads);
    zb_put_u32(buf, 28, (uint32_t)spec.n_kv_heads);
    zb_put_u32(buf, 32, (uint32_t)spec.d_head);
    zb_put_u32(buf, 36, (uint32_t)spec.d_ff);
    zb_put_u32(buf, 40, (uint32_t)spec.window);
    zb_put_u32(buf, 44, 0u);
    zb_put_f64(buf, 48, spec.rope_theta);
    zb_put_f64(buf, 56, spec.eps);
    memcpy(buf + 64, bpe32, 32);
    memcpy(buf + 96, mrk32, 32);

    float *scales = (float *)(buf + lay.f32_offset);
    float *norms  = scales + lay.f32_scales_count;
    int8_t *codes = (int8_t *)(buf + lay.codes_offset);

    size_t s_cur = 0, c_cur = 0, n_cur = 0;
    for (int v = 0; v < ZB_VOCAB; v++) {
        zb_quant_sym_row(901ull, (uint64_t)v, ZB_D, 0.04, v == 0, &scales[s_cur++], &codes[c_cur]);
        c_cur += ZB_D;
    }
    const int qkv_r  = ZB_D + 2 * ZB_KV;
    const int d_rows = qkv_r + ZB_D + ZB_HEADS + 2 * ZB_DFF;
    const int n_len  = 2 * ZB_D + 2 * ZB_DH + 2;
    for (int l = 0; l < ZB_LAYERS; l++) {
        for (int r = 0; r < d_rows; r++) {
            /* Standard 1/sqrt(d_model) Xavier + 1/sqrt(2*L*d) residual projection scaling on W_o */
            double amp = (r >= qkv_r && r < qkv_r + ZB_D) ? 0.009 : 0.036;
            zb_quant_sym_row(1000ull + (uint64_t)l, (uint64_t)r, ZB_D, amp, 0, &scales[s_cur++], &codes[c_cur]);
            c_cur += ZB_D;
        }
        for (int r = 0; r < ZB_D; r++) {
            zb_quant_sym_row(2000ull + (uint64_t)l, (uint64_t)r, ZB_DFF, 0.008, 0, &scales[s_cur++], &codes[c_cur]);
            c_cur += ZB_DFF;
        }
        for (int i = 0; i < n_len - 2; i++) norms[n_cur++] = 1.0f + 0.01f * (float)(i % 5);
        norms[n_cur++] = 0.15f; /* x0_alpha */
        norms[n_cur++] = 0.0f;  /* pad */
    }
    for (int i = 0; i < ZB_D; i++) norms[n_cur++] = 1.0f;

    FILE *fp = fopen(path, "wb");
    if (!fp || fwrite(buf, 1, (size_t)lay.total_bytes, fp) != (size_t)lay.total_bytes) { perror("fwrite ztr1"); exit(5); }
    fclose(fp);
    free(buf);
}

static void zb_write_zct1_file(
    const char *path,
    const char *id,
    coax_t_FeZealotSpec spec,
    const uint8_t trunk_sha[32],
    const uint8_t bpe_sha[32],
    const uint8_t zlr_sha[32],
    int k_prefix,
    coax_t_ZcHeadKind head_kind,
    int head_rows,
    uint64_t seed
) {
    coax_rv_s64 empty_i = {NULL, 0};
    coax_rv_t_ZcLoraTarget empty_t = {NULL, 0};
    int64_t tot = zc_cartridge_bytes(spec, k_prefix, empty_i, empty_t, empty_i, head_kind, head_rows);
    coax_t_ZcHeadLayout hl = zc_head_layout(spec, head_kind, head_rows);
    if (tot <= 0 || !hl.valid) { fprintf(stderr, "invalid ZCT1 layout for %s\n", id); exit(5); }

    uint8_t *buf = (uint8_t *)calloc(1, (size_t)tot);
    if (!buf) { perror("calloc zct1"); exit(5); }

    size_t id_len = strlen(id);
    const char *lic = "Apache-2.0";
    memcpy(buf, "ZCT1\0\0\0\0", 8);
    zb_put_u32(buf, 8,  1u);
    zb_put_u32(buf, 12, (uint32_t)id_len);
    memcpy(buf + 16, id, id_len);
    memcpy(buf + 80,  trunk_sha, 32);
    memcpy(buf + 112, bpe_sha,   32);
    memcpy(buf + 144, zlr_sha,   32);
    zb_put_u32(buf, 176, 10u);
    memcpy(buf + 180, lic, 10);
    zb_put_u32(buf, 196, (uint32_t)spec.d_model);
    zb_put_u32(buf, 200, (uint32_t)spec.vocab_size);
    zb_put_u32(buf, 204, (uint32_t)k_prefix);
    zb_put_u32(buf, 208, 0u);
    zb_put_u32(buf, 212, (uint32_t)head_kind);
    zb_put_u32(buf, 216, (uint32_t)head_rows);
    zb_put_u32(buf, 220, 0u);
    zb_put_f64(buf, 224, 2.0);
    zb_put_f64(buf, 232, 0.002);
    zb_put_f64(buf, 240, 0.20);
    zb_put_u64(buf, 248, (uint64_t)tot);

    size_t f32_cnt = (size_t)(k_prefix + hl.rows1 + hl.rows2 + hl.bias_count);
    float *f_sec = (float *)(buf + 256);
    int8_t *c_sec = (int8_t *)(buf + 256 + 4 * f32_cnt);
    size_t f_cur = 0, c_cur = 0;

    for (int r = 0; r < k_prefix; r++) {
        zb_quant_sym_row(seed + 1ull, (uint64_t)r, ZB_D, 0.04, 0, &f_sec[f_cur++], &c_sec[c_cur]);
        c_cur += ZB_D;
    }
    for (int64_t r = 0; r < hl.rows1; r++) {
        zb_quant_sym_row(seed + 2ull, (uint64_t)r, (int)hl.cols1, 0.06, 0, &f_sec[f_cur++], &c_sec[c_cur]);
        c_cur += (size_t)hl.cols1;
    }
    for (int64_t r = 0; r < hl.rows2; r++) {
        zb_quant_sym_row(seed + 3ull, (uint64_t)r, (int)hl.cols2, 0.05, 0, &f_sec[f_cur++], &c_sec[c_cur]);
        c_cur += (size_t)hl.cols2;
    }
    for (int64_t b = 0; b < hl.bias_count; b++) {
        f_sec[f_cur++] = (b == 0 && hl.bias_count == 7) ? 1.75f : (float)(zb_unit(seed + 4ull, (uint64_t)b) * 0.12);
    }

    FILE *fp = fopen(path, "wb");
    if (!fp || fwrite(buf, 1, (size_t)tot, fp) != (size_t)tot) { perror("fwrite zct1"); exit(5); }
    fclose(fp);
    free(buf);
}

/* Quantize T rows of width `cols` (`cols % 16 == 0`) to symmetric s8 + f32 scale. */
static void zb_quant_acts_neon(const float *x, int t, int cols, int8_t *x_q8, float *x_sc) {
    for (int i = 0; i < t; i++) {
        const float *xr = x + (size_t)i * (size_t)cols;
        int8_t *qr = x_q8 + (size_t)i * (size_t)cols;
        float32x4_t vmax0 = vdupq_n_f32(0.0f), vmax1 = vdupq_n_f32(0.0f);
        for (int c = 0; c < cols; c += 8) {
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(xr + c)));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(xr + c + 4)));
        }
        float amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
        float sc = amax / 127.0f;
        x_sc[i] = sc;
        if (sc <= 0.0f) {
            memset(qr, 0, (size_t)cols);
            continue;
        }
        float32x4_t vinv = vdupq_n_f32(1.0f / sc);
        float32x4_t vhi  = vdupq_n_f32(127.0f);
        float32x4_t vlo  = vdupq_n_f32(-127.0f);
        for (int c = 0; c < cols; c += 16) {
            int32x4_t q0 = vcvtnq_s32_f32(vmaxq_f32(vlo, vminq_f32(vhi, vmulq_f32(vld1q_f32(xr + c),      vinv))));
            int32x4_t q1 = vcvtnq_s32_f32(vmaxq_f32(vlo, vminq_f32(vhi, vmulq_f32(vld1q_f32(xr + c + 4),  vinv))));
            int32x4_t q2 = vcvtnq_s32_f32(vmaxq_f32(vlo, vminq_f32(vhi, vmulq_f32(vld1q_f32(xr + c + 8),  vinv))));
            int32x4_t q3 = vcvtnq_s32_f32(vmaxq_f32(vlo, vminq_f32(vhi, vmulq_f32(vld1q_f32(xr + c + 12), vinv))));
            int16x8_t s01 = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
            int16x8_t s23 = vcombine_s16(vmovn_s32(q2), vmovn_s32(q3));
            vst1q_s8(qr + c, vcombine_s8(vmovn_s16(s01), vmovn_s16(s23)));
        }
    }
}

/* Mean-pool & apply per-cartridge `caste_prefix_rows` FiLM conditioning:
   `x_out[c] = x_in[c] * (1 + 0.25 * p_mean[c]) + p_mean[c]` (`k_prefix == 0` -> exact identity). */
static void zb_compute_caste_bias_f32(const uint8_t *m_cart, coax_t_ZealotCartridgeV1 cm, float *out_pm) {
    memset(out_pm, 0, (size_t)ZB_D * sizeof(float));
    if (cm.k_prefix > 0) {
        const float *psc = (const float *)(m_cart + cm.prefix_scales_off);
        const int8_t *pcd = (const int8_t *)(m_cart + cm.prefix_codes_off);
        float inv_k = 1.0f / (float)cm.k_prefix;
        for (int p = 0; p < (int)cm.k_prefix; p++) {
            float sc = psc[p] * inv_k;
            const int8_t *row = pcd + (size_t)p * ZB_D;
            for (int c = 0; c < ZB_D; c++) out_pm[c] += (float)row[c] * sc;
        }
    }
}

static void zb_apply_caste_bias_f32(const float *x_in, const float *pm, float *x_out) {
    for (int c = 0; c < ZB_D; c += 4) {
        float32x4_t vx = vld1q_f32(x_in + c);
        float32x4_t vp = vld1q_f32(pm + c);
        float32x4_t vg = vfmaq_f32(vdupq_n_f32(1.0f), vp, vdupq_n_f32(0.25f));
        vst1q_f32(x_out + c, vfmaq_f32(vp, vx, vg));
    }
}

static void zb_compute_caste_bias_f64(const uint8_t *m_cart, coax_t_ZealotCartridgeV1 cm, double *out_pm) {
    memset(out_pm, 0, (size_t)ZB_D * sizeof(double));
    if (cm.k_prefix > 0) {
        const float *psc = (const float *)(m_cart + cm.prefix_scales_off);
        const int8_t *pcd = (const int8_t *)(m_cart + cm.prefix_codes_off);
        double inv_k = 1.0 / (double)cm.k_prefix;
        for (int p = 0; p < (int)cm.k_prefix; p++) {
            double sc = (double)psc[p] * inv_k;
            const int8_t *row = pcd + (size_t)p * ZB_D;
            for (int c = 0; c < ZB_D; c++) out_pm[c] += (double)row[c] * sc;
        }
    }
}

static void zb_apply_caste_bias_f64(const double *x_in, const double *pm, double *x_out) {
    for (int c = 0; c < ZB_D; c++) {
        double p = pm[c];
        x_out[c] = x_in[c] * (1.0 + 0.25 * p) + p;
    }
}

static void zb_rmsnorm_f32(const float *x, const float *gamma, int n, float eps, float *out) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    for (int i = 0; i < n; i += 8) {
        float32x4_t x0 = vld1q_f32(x + i), x1 = vld1q_f32(x + i + 4);
        s0 = vfmaq_f32(s0, x0, x0);
        s1 = vfmaq_f32(s1, x1, x1);
    }
    float msq = vaddvq_f32(vaddq_f32(s0, s1));
    float32x4_t vinv = vdupq_n_f32(1.0f / sqrtf(msq / (float)n + eps));
    for (int i = 0; i < n; i += 8) {
        vst1q_f32(out + i,     vmulq_f32(vmulq_f32(vld1q_f32(x + i),     vinv), vld1q_f32(gamma + i)));
        vst1q_f32(out + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv), vld1q_f32(gamma + i + 4)));
    }
}

static void zb_rope_f32(float *vec, int d, int pos, float *cos_tab, float *sin_tab) {
    int half = d / 2;
    const float *cs = cos_tab + pos * half;
    const float *sn = sin_tab + pos * half;
    for (int k = 0; k < half; k++) {
        float v0 = vec[2 * k], v1 = vec[2 * k + 1];
        vec[2 * k]     = v0 * cs[k] - v1 * sn[k];
        vec[2 * k + 1] = v0 * sn[k] + v1 * cs[k];
    }
}

static float zb_dot_q8_single_neon(const int8_t *w_codes, float w_scale, const int8_t *x_codes, float x_scale, int cols) {
    int32x4_t acc = vdupq_n_s32(0);
    for (int k = 0; k < cols; k += 16) acc = vdotq_s32(acc, vld1q_s8(w_codes + k), vld1q_s8(x_codes + k));
    return (float)vaddvq_s32(acc) * w_scale * x_scale;
}

static void zb_dot4_q8_neon(const int8_t *w_codes, const float *w_scales, const int8_t *x_codes, float x_scale, int cols, float *out4) {
    const int8_t *w0 = w_codes, *w1 = w0 + cols, *w2 = w1 + cols, *w3 = w2 + cols;
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
    for (int k = 0; k < cols; k += 16) {
        int8x16_t vx = vld1q_s8(x_codes + k);
        a0 = vdotq_s32(a0, vld1q_s8(w0 + k), vx);
        a1 = vdotq_s32(a1, vld1q_s8(w1 + k), vx);
        a2 = vdotq_s32(a2, vld1q_s8(w2 + k), vx);
        a3 = vdotq_s32(a3, vld1q_s8(w3 + k), vx);
    }
    out4[0] = (float)vaddvq_s32(a0) * w_scales[0] * x_scale;
    out4[1] = (float)vaddvq_s32(a1) * w_scales[1] * x_scale;
    out4[2] = (float)vaddvq_s32(a2) * w_scales[2] * x_scale;
    out4[3] = (float)vaddvq_s32(a3) * w_scales[3] * x_scale;
}

static double zb_dot_f64_deq(const int8_t *w_codes, float w_scale, const double *x_row, int cols) {
    double acc = 0.0, sc = (double)w_scale;
    for (int k = 0; k < cols; k++) acc += ((double)w_codes[k] * sc) * x_row[k];
    return acc;
}

static float g_rope_cos[64 * 32], g_rope_sin[64 * 32];
static uint8_t g_allow_mask[2][ZB_T][ZB_T];

static void zb_init_rope_tables(double theta) {
    for (int pos = 0; pos < 64; pos++) {
        for (int k = 0; k < 32; k++) {
            double ang = (double)pos / pow(theta, (double)(2 * k) / 64.0);
            g_rope_cos[pos * 32 + k] = (float)cos(ang);
            g_rope_sin[pos * 32 + k] = (float)sin(ang);
        }
    }
}

/* Pack 1 token-pair `p` (`t0 = 2*p, t1 = 2*p+1`) into disjoint 128-byte cachelines
   `x_kblk[(k/64)*1024 + p*128 + ((k&63)/16)*32]` (`cols % 64 == 0`). Zero false sharing! */
static inline void zb_pack_pair_kblk16(const int8_t *q0, const int8_t *q1, int cols, int p, int8_t *x_kblk) {
    int8_t *dst_base = x_kblk + p * 128;
    for (int k = 0; k < cols; k += 64, dst_base += 1024) {
        for (int sub = 0; sub < 4; sub++) {
            int kk = k + sub * 16;
            int8x16_t v0 = vld1q_s8(q0 + kk), v1 = vld1q_s8(q1 + kk);
            int8x16_t lo = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(v0), vreinterpretq_s64_s8(v1)));
            int8x16_t hi = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(v0), vreinterpretq_s64_s8(v1)));
            vst1q_s8(dst_base + sub * 32,      lo);
            vst1q_s8(dst_base + sub * 32 + 16, hi);
        }
    }
}

static inline void zb_pack_pair_kblk8(const int8_t *q0, const int8_t *q1, int cols, int p, int8_t *x_kblk8) {
    int8_t *dst_base = x_kblk8 + p * 128;
    for (int k = 0; k < cols; k += 64, dst_base += 512) {
        for (int sub = 0; sub < 4; sub++) {
            int kk = k + sub * 16;
            int8x16_t v0 = vld1q_s8(q0 + kk), v1 = vld1q_s8(q1 + kk);
            int8x16_t lo = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(v0), vreinterpretq_s64_s8(v1)));
            int8x16_t hi = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(v0), vreinterpretq_s64_s8(v1)));
            vst1q_s8(dst_base + sub * 32,      lo);
            vst1q_s8(dst_base + sub * 32 + 16, hi);
        }
    }
}

static inline void zb_res_rmsnorm_quant_1tok(
    float *xc, const float *ra, const float *gamma, float eps, int8_t *qr, float *out_sc
) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    if (ra) {
        for (int c = 0; c < ZB_D; c += 8) {
            float32x4_t x0 = vaddq_f32(vld1q_f32(xc + c),     vld1q_f32(ra + c));
            float32x4_t x1 = vaddq_f32(vld1q_f32(xc + c + 4), vld1q_f32(ra + c + 4));
            vst1q_f32(xc + c, x0);
            vst1q_f32(xc + c + 4, x1);
            s0 = vfmaq_f32(s0, x0, x0);
            s1 = vfmaq_f32(s1, x1, x1);
        }
    } else {
        for (int c = 0; c < ZB_D; c += 8) {
            float32x4_t x0 = vld1q_f32(xc + c), x1 = vld1q_f32(xc + c + 4);
            s0 = vfmaq_f32(s0, x0, x0);
            s1 = vfmaq_f32(s1, x1, x1);
        }
    }
    float32x4_t vinv_rms = vdupq_n_f32(1.0f / sqrtf(vaddvq_f32(vaddq_f32(s0, s1)) / (float)ZB_D + eps));
    float hn[ZB_D];
    float32x4_t vmax0 = vdupq_n_f32(0.0f), vmax1 = vdupq_n_f32(0.0f);
    for (int c = 0; c < ZB_D; c += 8) {
        float32x4_t n0 = vmulq_f32(vmulq_f32(vld1q_f32(xc + c),     vinv_rms), vld1q_f32(gamma + c));
        float32x4_t n1 = vmulq_f32(vmulq_f32(vld1q_f32(xc + c + 4), vinv_rms), vld1q_f32(gamma + c + 4));
        vst1q_f32(hn + c, n0);
        vst1q_f32(hn + c + 4, n1);
        vmax0 = vmaxq_f32(vmax0, vabsq_f32(n0));
        vmax1 = vmaxq_f32(vmax1, vabsq_f32(n1));
    }
    float sc = vmaxvq_f32(vmaxq_f32(vmax0, vmax1)) / 127.0f;
    *out_sc = sc;
    if (sc <= 0.0f) {
        memset(qr, 0, ZB_D);
        return;
    }
    float32x4_t vinv = vdupq_n_f32(1.0f / sc), vhi = vdupq_n_f32(127.0f), vlo = vdupq_n_f32(-127.0f);
    for (int c = 0; c < ZB_D; c += 16) {
        int32x4_t q0 = vcvtnq_s32_f32(vmaxq_f32(vlo, vminq_f32(vhi, vmulq_f32(vld1q_f32(hn + c),      vinv))));
        int32x4_t q1 = vcvtnq_s32_f32(vmaxq_f32(vlo, vminq_f32(vhi, vmulq_f32(vld1q_f32(hn + c + 4),  vinv))));
        int32x4_t q2 = vcvtnq_s32_f32(vmaxq_f32(vlo, vminq_f32(vhi, vmulq_f32(vld1q_f32(hn + c + 8),  vinv))));
        int32x4_t q3 = vcvtnq_s32_f32(vmaxq_f32(vlo, vminq_f32(vhi, vmulq_f32(vld1q_f32(hn + c + 12), vinv))));
        int16x8_t s01 = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
        int16x8_t s23 = vcombine_s16(vmovn_s32(q2), vmovn_s32(q3));
        vst1q_s8(qr + c, vcombine_s8(vmovn_s16(s01), vmovn_s16(s23)));
    }
}

/* 8-row x 8-token (`16` accumulators, 0 spills, SIMD `vuzp1q_s32`/`vuzp2q_s32` vector stores)
   ARM64 i8mm GEMM for `Zealot-Span` `[LINE]` projections. */
static void zb_tile_gemm_8x8_kblk_i8mm(
    const int8_t * restrict w_codes, const float * restrict w_scales,
    int r0, int r1, int cols, int row_stride,
    const int8_t * restrict x_kblk8, const float * restrict x_sc,
    float * restrict y, int y_stride, int y_col_off
) {
    for (int r = r0; r < r1; r += 8) {
        const int8_t *wr0 = w_codes + (size_t)(r + 0) * (size_t)row_stride;
        const int8_t *wr1 = w_codes + (size_t)(r + 1) * (size_t)row_stride;
        const int8_t *wr2 = w_codes + (size_t)(r + 2) * (size_t)row_stride;
        const int8_t *wr3 = w_codes + (size_t)(r + 3) * (size_t)row_stride;
        const int8_t *wr4 = w_codes + (size_t)(r + 4) * (size_t)row_stride;
        const int8_t *wr5 = w_codes + (size_t)(r + 5) * (size_t)row_stride;
        const int8_t *wr6 = w_codes + (size_t)(r + 6) * (size_t)row_stride;
        const int8_t *wr7 = w_codes + (size_t)(r + 7) * (size_t)row_stride;
        int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0), c02 = vdupq_n_s32(0), c03 = vdupq_n_s32(0);
        int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0), c12 = vdupq_n_s32(0), c13 = vdupq_n_s32(0);
        int32x4_t c20 = vdupq_n_s32(0), c21 = vdupq_n_s32(0), c22 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
        int32x4_t c30 = vdupq_n_s32(0), c31 = vdupq_n_s32(0), c32 = vdupq_n_s32(0), c33 = vdupq_n_s32(0);
        const int8_t *xb = x_kblk8;
        for (int k = 0; k < cols; k += 64, xb += 512) {
            for (int sub = 0; sub < 4; sub++) {
                int kk = k + sub * 16;
                const int8_t *xp = xb + sub * 32;
                int8x16_t v0 = vld1q_s8(wr0 + kk), v1 = vld1q_s8(wr1 + kk);
                int8x16_t v2 = vld1q_s8(wr2 + kk), v3 = vld1q_s8(wr3 + kk);
                int8x16_t v4 = vld1q_s8(wr4 + kk), v5 = vld1q_s8(wr5 + kk);
                int8x16_t v6 = vld1q_s8(wr6 + kk), v7 = vld1q_s8(wr7 + kk);
                int8x16_t a0_lo = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(v0), vreinterpretq_s64_s8(v1)));
                int8x16_t a0_hi = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(v0), vreinterpretq_s64_s8(v1)));
                int8x16_t a1_lo = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(v2), vreinterpretq_s64_s8(v3)));
                int8x16_t a1_hi = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(v2), vreinterpretq_s64_s8(v3)));
                int8x16_t a2_lo = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(v4), vreinterpretq_s64_s8(v5)));
                int8x16_t a2_hi = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(v4), vreinterpretq_s64_s8(v5)));
                int8x16_t a3_lo = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(v6), vreinterpretq_s64_s8(v7)));
                int8x16_t a3_hi = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(v6), vreinterpretq_s64_s8(v7)));

                int8x16_t bl0 = vld1q_s8(xp +   0), bh0 = vld1q_s8(xp +  16);
                c00 = vmmlaq_s32(c00, a0_lo, bl0); c10 = vmmlaq_s32(c10, a1_lo, bl0); c20 = vmmlaq_s32(c20, a2_lo, bl0); c30 = vmmlaq_s32(c30, a3_lo, bl0);
                c00 = vmmlaq_s32(c00, a0_hi, bh0); c10 = vmmlaq_s32(c10, a1_hi, bh0); c20 = vmmlaq_s32(c20, a2_hi, bh0); c30 = vmmlaq_s32(c30, a3_hi, bh0);

                int8x16_t bl1 = vld1q_s8(xp + 128), bh1 = vld1q_s8(xp + 144);
                c01 = vmmlaq_s32(c01, a0_lo, bl1); c11 = vmmlaq_s32(c11, a1_lo, bl1); c21 = vmmlaq_s32(c21, a2_lo, bl1); c31 = vmmlaq_s32(c31, a3_lo, bl1);
                c01 = vmmlaq_s32(c01, a0_hi, bh1); c11 = vmmlaq_s32(c11, a1_hi, bh1); c21 = vmmlaq_s32(c21, a2_hi, bh1); c31 = vmmlaq_s32(c31, a3_hi, bh1);

                int8x16_t bl2 = vld1q_s8(xp + 256), bh2 = vld1q_s8(xp + 272);
                c02 = vmmlaq_s32(c02, a0_lo, bl2); c12 = vmmlaq_s32(c12, a1_lo, bl2); c22 = vmmlaq_s32(c22, a2_lo, bl2); c32 = vmmlaq_s32(c32, a3_lo, bl2);
                c02 = vmmlaq_s32(c02, a0_hi, bh2); c12 = vmmlaq_s32(c12, a1_hi, bh2); c22 = vmmlaq_s32(c22, a2_hi, bh2); c32 = vmmlaq_s32(c32, a3_hi, bh2);

                int8x16_t bl3 = vld1q_s8(xp + 384), bh3 = vld1q_s8(xp + 400);
                c03 = vmmlaq_s32(c03, a0_lo, bl3); c13 = vmmlaq_s32(c13, a1_lo, bl3); c23 = vmmlaq_s32(c23, a2_lo, bl3); c33 = vmmlaq_s32(c33, a3_lo, bl3);
                c03 = vmmlaq_s32(c03, a0_hi, bh3); c13 = vmmlaq_s32(c13, a1_hi, bh3); c23 = vmmlaq_s32(c23, a2_hi, bh3); c33 = vmmlaq_s32(c33, a3_hi, bh3);
            }
        }
        int32x4_t m0[4] = {c00, c01, c02, c03}, m1[4] = {c10, c11, c12, c13};
        int32x4_t m2[4] = {c20, c21, c22, c23}, m3[4] = {c30, c31, c32, c33};
        float32x4_t vws_lo = vld1q_f32(w_scales + r), vws_hi = vld1q_f32(w_scales + r + 4);
        int col = y_col_off + r;
        for (int p = 0; p < 4; p++) {
            int t0 = 2 * p, t1 = 2 * p + 1;
            float32x4_t vxs0 = vdupq_n_f32(x_sc[t0]), vxs1 = vdupq_n_f32(x_sc[t1]);
            vst1q_f32(y + t0 * y_stride + col,     vmulq_f32(vcvtq_f32_s32(vuzp1q_s32(m0[p], m1[p])), vmulq_f32(vws_lo, vxs0)));
            vst1q_f32(y + t0 * y_stride + col + 4, vmulq_f32(vcvtq_f32_s32(vuzp1q_s32(m2[p], m3[p])), vmulq_f32(vws_hi, vxs0)));
            vst1q_f32(y + t1 * y_stride + col,     vmulq_f32(vcvtq_f32_s32(vuzp2q_s32(m0[p], m1[p])), vmulq_f32(vws_lo, vxs1)));
            vst1q_f32(y + t1 * y_stride + col + 4, vmulq_f32(vcvtq_f32_s32(vuzp2q_s32(m2[p], m3[p])), vmulq_f32(vws_hi, vxs1)));
        }
    }
}

/* 6-row x 16-token (`24` accumulators + `6` weight + `2` act = exact 32 NEON regs, 0 spills) + 4x16 tail
   ARM64 i8mm GEMM over 128B-cacheline-disjoint `x_kblk` activations. */
static void zb_tile_gemm_6x16_kblk_i8mm(
    const int8_t * restrict w_codes, const float * restrict w_scales,
    int r0, int r1, int cols, int row_stride,
    const int8_t * restrict x_kblk, const float * restrict x_sc,
    float * restrict y, int y_stride, int y_col_off
) {
    int r = r0;
    for (; r + 6 <= r1; r += 6) {
        const int8_t *wr0 = w_codes + (size_t)(r + 0) * (size_t)row_stride;
        const int8_t *wr1 = w_codes + (size_t)(r + 1) * (size_t)row_stride;
        const int8_t *wr2 = w_codes + (size_t)(r + 2) * (size_t)row_stride;
        const int8_t *wr3 = w_codes + (size_t)(r + 3) * (size_t)row_stride;
        const int8_t *wr4 = w_codes + (size_t)(r + 4) * (size_t)row_stride;
        const int8_t *wr5 = w_codes + (size_t)(r + 5) * (size_t)row_stride;
        int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0), c02 = vdupq_n_s32(0), c03 = vdupq_n_s32(0);
        int32x4_t c04 = vdupq_n_s32(0), c05 = vdupq_n_s32(0), c06 = vdupq_n_s32(0), c07 = vdupq_n_s32(0);
        int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0), c12 = vdupq_n_s32(0), c13 = vdupq_n_s32(0);
        int32x4_t c14 = vdupq_n_s32(0), c15 = vdupq_n_s32(0), c16 = vdupq_n_s32(0), c17 = vdupq_n_s32(0);
        int32x4_t c20 = vdupq_n_s32(0), c21 = vdupq_n_s32(0), c22 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
        int32x4_t c24 = vdupq_n_s32(0), c25 = vdupq_n_s32(0), c26 = vdupq_n_s32(0), c27 = vdupq_n_s32(0);
        const int8_t *xb = x_kblk;
        for (int k = 0; k < cols; k += 64, xb += 1024) {
            for (int sub = 0; sub < 4; sub++) {
                int kk = k + sub * 16;
                const int8_t *xp = xb + sub * 32;
                int8x16_t v0 = vld1q_s8(wr0 + kk), v1 = vld1q_s8(wr1 + kk);
                int8x16_t v2 = vld1q_s8(wr2 + kk), v3 = vld1q_s8(wr3 + kk);
                int8x16_t v4 = vld1q_s8(wr4 + kk), v5 = vld1q_s8(wr5 + kk);
                int8x16_t a0_lo = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(v0), vreinterpretq_s64_s8(v1)));
                int8x16_t a0_hi = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(v0), vreinterpretq_s64_s8(v1)));
                int8x16_t a1_lo = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(v2), vreinterpretq_s64_s8(v3)));
                int8x16_t a1_hi = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(v2), vreinterpretq_s64_s8(v3)));
                int8x16_t a2_lo = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(v4), vreinterpretq_s64_s8(v5)));
                int8x16_t a2_hi = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(v4), vreinterpretq_s64_s8(v5)));
                int8x16_t bl, bh;
                bl = vld1q_s8(xp +   0); bh = vld1q_s8(xp +  16); c00 = vmmlaq_s32(c00, a0_lo, bl); c10 = vmmlaq_s32(c10, a1_lo, bl); c20 = vmmlaq_s32(c20, a2_lo, bl); c00 = vmmlaq_s32(c00, a0_hi, bh); c10 = vmmlaq_s32(c10, a1_hi, bh); c20 = vmmlaq_s32(c20, a2_hi, bh);
                bl = vld1q_s8(xp + 128); bh = vld1q_s8(xp + 144); c01 = vmmlaq_s32(c01, a0_lo, bl); c11 = vmmlaq_s32(c11, a1_lo, bl); c21 = vmmlaq_s32(c21, a2_lo, bl); c01 = vmmlaq_s32(c01, a0_hi, bh); c11 = vmmlaq_s32(c11, a1_hi, bh); c21 = vmmlaq_s32(c21, a2_hi, bh);
                bl = vld1q_s8(xp + 256); bh = vld1q_s8(xp + 272); c02 = vmmlaq_s32(c02, a0_lo, bl); c12 = vmmlaq_s32(c12, a1_lo, bl); c22 = vmmlaq_s32(c22, a2_lo, bl); c02 = vmmlaq_s32(c02, a0_hi, bh); c12 = vmmlaq_s32(c12, a1_hi, bh); c22 = vmmlaq_s32(c22, a2_hi, bh);
                bl = vld1q_s8(xp + 384); bh = vld1q_s8(xp + 400); c03 = vmmlaq_s32(c03, a0_lo, bl); c13 = vmmlaq_s32(c13, a1_lo, bl); c23 = vmmlaq_s32(c23, a2_lo, bl); c03 = vmmlaq_s32(c03, a0_hi, bh); c13 = vmmlaq_s32(c13, a1_hi, bh); c23 = vmmlaq_s32(c23, a2_hi, bh);
                bl = vld1q_s8(xp + 512); bh = vld1q_s8(xp + 528); c04 = vmmlaq_s32(c04, a0_lo, bl); c14 = vmmlaq_s32(c14, a1_lo, bl); c24 = vmmlaq_s32(c24, a2_lo, bl); c04 = vmmlaq_s32(c04, a0_hi, bh); c14 = vmmlaq_s32(c14, a1_hi, bh); c24 = vmmlaq_s32(c24, a2_hi, bh);
                bl = vld1q_s8(xp + 640); bh = vld1q_s8(xp + 656); c05 = vmmlaq_s32(c05, a0_lo, bl); c15 = vmmlaq_s32(c15, a1_lo, bl); c25 = vmmlaq_s32(c25, a2_lo, bl); c05 = vmmlaq_s32(c05, a0_hi, bh); c15 = vmmlaq_s32(c15, a1_hi, bh); c25 = vmmlaq_s32(c25, a2_hi, bh);
                bl = vld1q_s8(xp + 768); bh = vld1q_s8(xp + 784); c06 = vmmlaq_s32(c06, a0_lo, bl); c16 = vmmlaq_s32(c16, a1_lo, bl); c26 = vmmlaq_s32(c26, a2_lo, bl); c06 = vmmlaq_s32(c06, a0_hi, bh); c16 = vmmlaq_s32(c16, a1_hi, bh); c26 = vmmlaq_s32(c26, a2_hi, bh);
                bl = vld1q_s8(xp + 896); bh = vld1q_s8(xp + 912); c07 = vmmlaq_s32(c07, a0_lo, bl); c17 = vmmlaq_s32(c17, a1_lo, bl); c27 = vmmlaq_s32(c27, a2_lo, bl); c07 = vmmlaq_s32(c07, a0_hi, bh); c17 = vmmlaq_s32(c17, a1_hi, bh); c27 = vmmlaq_s32(c27, a2_hi, bh);
            }
        }
        int32x4_t m0[8] = {c00, c01, c02, c03, c04, c05, c06, c07};
        int32x4_t m1[8] = {c10, c11, c12, c13, c14, c15, c16, c17};
        int32x4_t m2[8] = {c20, c21, c22, c23, c24, c25, c26, c27};
        float32x4_t vws_lo = vld1q_f32(w_scales + r);
        float ws4 = w_scales[r + 4], ws5 = w_scales[r + 5];
        int col = y_col_off + r;
        for (int p = 0; p < 8; p++) {
            int t0 = 2 * p, t1 = 2 * p + 1;
            float xs0 = x_sc[t0], xs1 = x_sc[t1];
            vst1q_f32(y + t0 * y_stride + col, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vuzp1q_s32(m0[p], m1[p])), vws_lo), vdupq_n_f32(xs0)));
            vst1q_f32(y + t1 * y_stride + col, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vuzp2q_s32(m0[p], m1[p])), vws_lo), vdupq_n_f32(xs1)));
            int32_t s2[4];
            vst1q_s32(s2, m2[p]);
            y[t0 * y_stride + col + 4] = (float)s2[0] * ws4 * xs0; y[t1 * y_stride + col + 4] = (float)s2[1] * ws4 * xs1;
            y[t0 * y_stride + col + 5] = (float)s2[2] * ws5 * xs0; y[t1 * y_stride + col + 5] = (float)s2[3] * ws5 * xs1;
        }
    }
    for (; r + 4 <= r1; r += 4) {
        const int8_t *wr0 = w_codes + (size_t)(r + 0) * (size_t)row_stride;
        const int8_t *wr1 = w_codes + (size_t)(r + 1) * (size_t)row_stride;
        const int8_t *wr2 = w_codes + (size_t)(r + 2) * (size_t)row_stride;
        const int8_t *wr3 = w_codes + (size_t)(r + 3) * (size_t)row_stride;
        int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0), c02 = vdupq_n_s32(0), c03 = vdupq_n_s32(0);
        int32x4_t c04 = vdupq_n_s32(0), c05 = vdupq_n_s32(0), c06 = vdupq_n_s32(0), c07 = vdupq_n_s32(0);
        int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0), c12 = vdupq_n_s32(0), c13 = vdupq_n_s32(0);
        int32x4_t c14 = vdupq_n_s32(0), c15 = vdupq_n_s32(0), c16 = vdupq_n_s32(0), c17 = vdupq_n_s32(0);
        const int8_t *xb = x_kblk;
        for (int k = 0; k < cols; k += 64, xb += 1024) {
            for (int sub = 0; sub < 4; sub++) {
                int kk = k + sub * 16;
                const int8_t *xp = xb + sub * 32;
                int8x16_t v0 = vld1q_s8(wr0 + kk), v1 = vld1q_s8(wr1 + kk);
                int8x16_t v2 = vld1q_s8(wr2 + kk), v3 = vld1q_s8(wr3 + kk);
                int8x16_t a0_lo = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(v0), vreinterpretq_s64_s8(v1)));
                int8x16_t a0_hi = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(v0), vreinterpretq_s64_s8(v1)));
                int8x16_t a1_lo = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(v2), vreinterpretq_s64_s8(v3)));
                int8x16_t a1_hi = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(v2), vreinterpretq_s64_s8(v3)));
                int8x16_t bl, bh;
                bl = vld1q_s8(xp +   0); bh = vld1q_s8(xp +  16); c00 = vmmlaq_s32(c00, a0_lo, bl); c10 = vmmlaq_s32(c10, a1_lo, bl); c00 = vmmlaq_s32(c00, a0_hi, bh); c10 = vmmlaq_s32(c10, a1_hi, bh);
                bl = vld1q_s8(xp + 128); bh = vld1q_s8(xp + 144); c01 = vmmlaq_s32(c01, a0_lo, bl); c11 = vmmlaq_s32(c11, a1_lo, bl); c01 = vmmlaq_s32(c01, a0_hi, bh); c11 = vmmlaq_s32(c11, a1_hi, bh);
                bl = vld1q_s8(xp + 256); bh = vld1q_s8(xp + 272); c02 = vmmlaq_s32(c02, a0_lo, bl); c12 = vmmlaq_s32(c12, a1_lo, bl); c02 = vmmlaq_s32(c02, a0_hi, bh); c12 = vmmlaq_s32(c12, a1_hi, bh);
                bl = vld1q_s8(xp + 384); bh = vld1q_s8(xp + 400); c03 = vmmlaq_s32(c03, a0_lo, bl); c13 = vmmlaq_s32(c13, a1_lo, bl); c03 = vmmlaq_s32(c03, a0_hi, bh); c13 = vmmlaq_s32(c13, a1_hi, bh);
                bl = vld1q_s8(xp + 512); bh = vld1q_s8(xp + 528); c04 = vmmlaq_s32(c04, a0_lo, bl); c14 = vmmlaq_s32(c14, a1_lo, bl); c04 = vmmlaq_s32(c04, a0_hi, bh); c14 = vmmlaq_s32(c14, a1_hi, bh);
                bl = vld1q_s8(xp + 640); bh = vld1q_s8(xp + 656); c05 = vmmlaq_s32(c05, a0_lo, bl); c15 = vmmlaq_s32(c15, a1_lo, bl); c05 = vmmlaq_s32(c05, a0_hi, bh); c15 = vmmlaq_s32(c15, a1_hi, bh);
                bl = vld1q_s8(xp + 768); bh = vld1q_s8(xp + 784); c06 = vmmlaq_s32(c06, a0_lo, bl); c16 = vmmlaq_s32(c16, a1_lo, bl); c06 = vmmlaq_s32(c06, a0_hi, bh); c16 = vmmlaq_s32(c16, a1_hi, bh);
                bl = vld1q_s8(xp + 896); bh = vld1q_s8(xp + 912); c07 = vmmlaq_s32(c07, a0_lo, bl); c17 = vmmlaq_s32(c17, a1_lo, bl); c07 = vmmlaq_s32(c07, a0_hi, bh); c17 = vmmlaq_s32(c17, a1_hi, bh);
            }
        }
        int32x4_t m0[8] = {c00, c01, c02, c03, c04, c05, c06, c07};
        int32x4_t m1[8] = {c10, c11, c12, c13, c14, c15, c16, c17};
        float32x4_t vws = vld1q_f32(w_scales + r);
        int col = y_col_off + r;
        for (int p = 0; p < 8; p++) {
            int t0 = 2 * p, t1 = 2 * p + 1;
            vst1q_f32(y + t0 * y_stride + col, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vuzp1q_s32(m0[p], m1[p])), vws), vdupq_n_f32(x_sc[t0])));
            vst1q_f32(y + t1 * y_stride + col, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vuzp2q_s32(m0[p], m1[p])), vws), vdupq_n_f32(x_sc[t1])));
        }
    }
}

static inline float32x4_t zb_exp_f32x4(float32x4_t x_in) {
    float32x4_t x = vminq_f32(vdupq_n_f32(87.0f), vmaxq_f32(vdupq_n_f32(-87.0f), x_in));
    float32x4_t z = vmulq_f32(x, vdupq_n_f32(1.4426950408889634f));
    int32x4_t   n = vcvtnq_s32_f32(z);
    float32x4_t f = vsubq_f32(x, vmulq_f32(vcvtq_f32_s32(n), vdupq_n_f32(0.6931471805599453f)));
    float32x4_t p = vdupq_n_f32(0.0083333333f);
    p = vfmaq_f32(vdupq_n_f32(0.0416666667f), p, f);
    p = vfmaq_f32(vdupq_n_f32(0.1666666667f), p, f);
    p = vfmaq_f32(vdupq_n_f32(0.5f),          p, f);
    p = vfmaq_f32(vdupq_n_f32(1.0f),          p, f);
    p = vfmaq_f32(vdupq_n_f32(1.0f),          p, f);
    return vmulq_f32(p, vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23)));
}

static inline float32x4_t zb_silu_mul_f32x4(float32x4_t g, float32x4_t u) {
    float32x4_t d = vaddq_f32(vdupq_n_f32(1.0f), zb_exp_f32x4(vnegq_f32(g)));
    float32x4_t r = vrecpeq_f32(d);
    r = vmulq_f32(r, vrecpsq_f32(d, r));
    r = vmulq_f32(r, vrecpsq_f32(d, r));
    return vmulq_f32(vmulq_f32(g, u), r);
}

/* Strip-mined 6x16 + 4x16 ARM64 i8mm MatFormer SwiGLU over 128B-cacheline-disjoint `x_kblk` activations:
   cuts `x_kblk` activation loads by 33% (`6` rows per pass vs `2`) and writes contiguous `vst1q_f32` vectors. */
static void zb_tile_swiglu_2x16_kblk_i8mm(
    const int8_t * restrict wg_codes, const float * restrict wg_scales,
    const int8_t * restrict wu_codes, const float * restrict wu_scales,
    int r0, int r1, int mg,
    const int8_t * restrict x_kblk, const float * restrict x_sc,
    float * restrict ff_act
) {
    _Alignas(64) float g_tmp[16 * 6];
    int r = r0;
    for (; r + 6 <= r1; r += 6) {
        zb_tile_gemm_6x16_kblk_i8mm(wg_codes, wg_scales, r, r + 6, ZB_D, ZB_D, x_kblk, x_sc, g_tmp, 6, -r);
        const int8_t *wr0 = wu_codes + (size_t)(r + 0) * ZB_D, *wr1 = wu_codes + (size_t)(r + 1) * ZB_D;
        const int8_t *wr2 = wu_codes + (size_t)(r + 2) * ZB_D, *wr3 = wu_codes + (size_t)(r + 3) * ZB_D;
        const int8_t *wr4 = wu_codes + (size_t)(r + 4) * ZB_D, *wr5 = wu_codes + (size_t)(r + 5) * ZB_D;
        int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0), c02 = vdupq_n_s32(0), c03 = vdupq_n_s32(0);
        int32x4_t c04 = vdupq_n_s32(0), c05 = vdupq_n_s32(0), c06 = vdupq_n_s32(0), c07 = vdupq_n_s32(0);
        int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0), c12 = vdupq_n_s32(0), c13 = vdupq_n_s32(0);
        int32x4_t c14 = vdupq_n_s32(0), c15 = vdupq_n_s32(0), c16 = vdupq_n_s32(0), c17 = vdupq_n_s32(0);
        int32x4_t c20 = vdupq_n_s32(0), c21 = vdupq_n_s32(0), c22 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
        int32x4_t c24 = vdupq_n_s32(0), c25 = vdupq_n_s32(0), c26 = vdupq_n_s32(0), c27 = vdupq_n_s32(0);
        const int8_t *xb = x_kblk;
        for (int k = 0; k < ZB_D; k += 64, xb += 1024) {
            for (int sub = 0; sub < 4; sub++) {
                int kk = k + sub * 16;
                const int8_t *xp = xb + sub * 32;
                int8x16_t v0 = vld1q_s8(wr0 + kk), v1 = vld1q_s8(wr1 + kk);
                int8x16_t v2 = vld1q_s8(wr2 + kk), v3 = vld1q_s8(wr3 + kk);
                int8x16_t v4 = vld1q_s8(wr4 + kk), v5 = vld1q_s8(wr5 + kk);
                int8x16_t a0_lo = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(v0), vreinterpretq_s64_s8(v1)));
                int8x16_t a0_hi = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(v0), vreinterpretq_s64_s8(v1)));
                int8x16_t a1_lo = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(v2), vreinterpretq_s64_s8(v3)));
                int8x16_t a1_hi = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(v2), vreinterpretq_s64_s8(v3)));
                int8x16_t a2_lo = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(v4), vreinterpretq_s64_s8(v5)));
                int8x16_t a2_hi = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(v4), vreinterpretq_s64_s8(v5)));
                int8x16_t bl, bh;
                bl = vld1q_s8(xp +   0); bh = vld1q_s8(xp +  16); c00 = vmmlaq_s32(c00, a0_lo, bl); c10 = vmmlaq_s32(c10, a1_lo, bl); c20 = vmmlaq_s32(c20, a2_lo, bl); c00 = vmmlaq_s32(c00, a0_hi, bh); c10 = vmmlaq_s32(c10, a1_hi, bh); c20 = vmmlaq_s32(c20, a2_hi, bh);
                bl = vld1q_s8(xp + 128); bh = vld1q_s8(xp + 144); c01 = vmmlaq_s32(c01, a0_lo, bl); c11 = vmmlaq_s32(c11, a1_lo, bl); c21 = vmmlaq_s32(c21, a2_lo, bl); c01 = vmmlaq_s32(c01, a0_hi, bh); c11 = vmmlaq_s32(c11, a1_hi, bh); c21 = vmmlaq_s32(c21, a2_hi, bh);
                bl = vld1q_s8(xp + 256); bh = vld1q_s8(xp + 272); c02 = vmmlaq_s32(c02, a0_lo, bl); c12 = vmmlaq_s32(c12, a1_lo, bl); c22 = vmmlaq_s32(c22, a2_lo, bl); c02 = vmmlaq_s32(c02, a0_hi, bh); c12 = vmmlaq_s32(c12, a1_hi, bh); c22 = vmmlaq_s32(c22, a2_hi, bh);
                bl = vld1q_s8(xp + 384); bh = vld1q_s8(xp + 400); c03 = vmmlaq_s32(c03, a0_lo, bl); c13 = vmmlaq_s32(c13, a1_lo, bl); c23 = vmmlaq_s32(c23, a2_lo, bl); c03 = vmmlaq_s32(c03, a0_hi, bh); c13 = vmmlaq_s32(c13, a1_hi, bh); c23 = vmmlaq_s32(c23, a2_hi, bh);
                bl = vld1q_s8(xp + 512); bh = vld1q_s8(xp + 528); c04 = vmmlaq_s32(c04, a0_lo, bl); c14 = vmmlaq_s32(c14, a1_lo, bl); c24 = vmmlaq_s32(c24, a2_lo, bl); c04 = vmmlaq_s32(c04, a0_hi, bh); c14 = vmmlaq_s32(c14, a1_hi, bh); c24 = vmmlaq_s32(c24, a2_hi, bh);
                bl = vld1q_s8(xp + 640); bh = vld1q_s8(xp + 656); c05 = vmmlaq_s32(c05, a0_lo, bl); c15 = vmmlaq_s32(c15, a1_lo, bl); c25 = vmmlaq_s32(c25, a2_lo, bl); c05 = vmmlaq_s32(c05, a0_hi, bh); c15 = vmmlaq_s32(c15, a1_hi, bh); c25 = vmmlaq_s32(c25, a2_hi, bh);
                bl = vld1q_s8(xp + 768); bh = vld1q_s8(xp + 784); c06 = vmmlaq_s32(c06, a0_lo, bl); c16 = vmmlaq_s32(c16, a1_lo, bl); c26 = vmmlaq_s32(c26, a2_lo, bl); c06 = vmmlaq_s32(c06, a0_hi, bh); c16 = vmmlaq_s32(c16, a1_hi, bh); c26 = vmmlaq_s32(c26, a2_hi, bh);
                bl = vld1q_s8(xp + 896); bh = vld1q_s8(xp + 912); c07 = vmmlaq_s32(c07, a0_lo, bl); c17 = vmmlaq_s32(c17, a1_lo, bl); c27 = vmmlaq_s32(c27, a2_lo, bl); c07 = vmmlaq_s32(c07, a0_hi, bh); c17 = vmmlaq_s32(c17, a1_hi, bh); c27 = vmmlaq_s32(c27, a2_hi, bh);
            }
        }
        int32x4_t m0[8] = {c00, c01, c02, c03, c04, c05, c06, c07};
        int32x4_t m1[8] = {c10, c11, c12, c13, c14, c15, c16, c17};
        int32x4_t m2[8] = {c20, c21, c22, c23, c24, c25, c26, c27};
        float32x4_t vus_lo = vld1q_f32(wu_scales + r);
        float us4 = wu_scales[r + 4], us5 = wu_scales[r + 5];
        for (int p = 0; p < 8; p++) {
            int t0 = 2 * p, t1 = 2 * p + 1;
            float xs0 = x_sc[t0], xs1 = x_sc[t1];
            float32x4_t u0_lo = vmulq_f32(vmulq_f32(vcvtq_f32_s32(vuzp1q_s32(m0[p], m1[p])), vus_lo), vdupq_n_f32(xs0));
            float32x4_t u1_lo = vmulq_f32(vmulq_f32(vcvtq_f32_s32(vuzp2q_s32(m0[p], m1[p])), vus_lo), vdupq_n_f32(xs1));
            vst1q_f32(ff_act + t0 * mg + r, zb_silu_mul_f32x4(vld1q_f32(g_tmp + t0 * 6), u0_lo));
            vst1q_f32(ff_act + t1 * mg + r, zb_silu_mul_f32x4(vld1q_f32(g_tmp + t1 * 6), u1_lo));
            int32_t s2[4]; vst1q_s32(s2, m2[p]);
            float32x4_t gt4 = {g_tmp[t0 * 6 + 4], g_tmp[t0 * 6 + 5], g_tmp[t1 * 6 + 4], g_tmp[t1 * 6 + 5]};
            float32x4_t ut4 = {(float)s2[0] * us4 * xs0, (float)s2[2] * us5 * xs0, (float)s2[1] * us4 * xs1, (float)s2[3] * us5 * xs1};
            float o4[4]; vst1q_f32(o4, zb_silu_mul_f32x4(gt4, ut4));
            ff_act[t0 * mg + r + 4] = o4[0]; ff_act[t0 * mg + r + 5] = o4[1];
            ff_act[t1 * mg + r + 4] = o4[2]; ff_act[t1 * mg + r + 5] = o4[3];
        }
    }
    for (; r + 4 <= r1; r += 4) {
        zb_tile_gemm_6x16_kblk_i8mm(wg_codes, wg_scales, r, r + 4, ZB_D, ZB_D, x_kblk, x_sc, g_tmp, 4, -r);
        const int8_t *wr0 = wu_codes + (size_t)(r + 0) * ZB_D, *wr1 = wu_codes + (size_t)(r + 1) * ZB_D;
        const int8_t *wr2 = wu_codes + (size_t)(r + 2) * ZB_D, *wr3 = wu_codes + (size_t)(r + 3) * ZB_D;
        int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0), c02 = vdupq_n_s32(0), c03 = vdupq_n_s32(0);
        int32x4_t c04 = vdupq_n_s32(0), c05 = vdupq_n_s32(0), c06 = vdupq_n_s32(0), c07 = vdupq_n_s32(0);
        int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0), c12 = vdupq_n_s32(0), c13 = vdupq_n_s32(0);
        int32x4_t c14 = vdupq_n_s32(0), c15 = vdupq_n_s32(0), c16 = vdupq_n_s32(0), c17 = vdupq_n_s32(0);
        const int8_t *xb = x_kblk;
        for (int k = 0; k < ZB_D; k += 64, xb += 1024) {
            for (int sub = 0; sub < 4; sub++) {
                int kk = k + sub * 16;
                const int8_t *xp = xb + sub * 32;
                int8x16_t v0 = vld1q_s8(wr0 + kk), v1 = vld1q_s8(wr1 + kk);
                int8x16_t v2 = vld1q_s8(wr2 + kk), v3 = vld1q_s8(wr3 + kk);
                int8x16_t a0_lo = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(v0), vreinterpretq_s64_s8(v1)));
                int8x16_t a0_hi = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(v0), vreinterpretq_s64_s8(v1)));
                int8x16_t a1_lo = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(v2), vreinterpretq_s64_s8(v3)));
                int8x16_t a1_hi = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(v2), vreinterpretq_s64_s8(v3)));
                int8x16_t bl, bh;
                bl = vld1q_s8(xp +   0); bh = vld1q_s8(xp +  16); c00 = vmmlaq_s32(c00, a0_lo, bl); c10 = vmmlaq_s32(c10, a1_lo, bl); c00 = vmmlaq_s32(c00, a0_hi, bh); c10 = vmmlaq_s32(c10, a1_hi, bh);
                bl = vld1q_s8(xp + 128); bh = vld1q_s8(xp + 144); c01 = vmmlaq_s32(c01, a0_lo, bl); c11 = vmmlaq_s32(c11, a1_lo, bl); c01 = vmmlaq_s32(c01, a0_hi, bh); c11 = vmmlaq_s32(c11, a1_hi, bh);
                bl = vld1q_s8(xp + 256); bh = vld1q_s8(xp + 272); c02 = vmmlaq_s32(c02, a0_lo, bl); c12 = vmmlaq_s32(c12, a1_lo, bl); c02 = vmmlaq_s32(c02, a0_hi, bh); c12 = vmmlaq_s32(c12, a1_hi, bh);
                bl = vld1q_s8(xp + 384); bh = vld1q_s8(xp + 400); c03 = vmmlaq_s32(c03, a0_lo, bl); c13 = vmmlaq_s32(c13, a1_lo, bl); c03 = vmmlaq_s32(c03, a0_hi, bh); c13 = vmmlaq_s32(c13, a1_hi, bh);
                bl = vld1q_s8(xp + 512); bh = vld1q_s8(xp + 528); c04 = vmmlaq_s32(c04, a0_lo, bl); c14 = vmmlaq_s32(c14, a1_lo, bl); c04 = vmmlaq_s32(c04, a0_hi, bh); c14 = vmmlaq_s32(c14, a1_hi, bh);
                bl = vld1q_s8(xp + 640); bh = vld1q_s8(xp + 656); c05 = vmmlaq_s32(c05, a0_lo, bl); c15 = vmmlaq_s32(c15, a1_lo, bl); c05 = vmmlaq_s32(c05, a0_hi, bh); c15 = vmmlaq_s32(c15, a1_hi, bh);
                bl = vld1q_s8(xp + 768); bh = vld1q_s8(xp + 784); c06 = vmmlaq_s32(c06, a0_lo, bl); c16 = vmmlaq_s32(c16, a1_lo, bl); c06 = vmmlaq_s32(c06, a0_hi, bh); c16 = vmmlaq_s32(c16, a1_hi, bh);
                bl = vld1q_s8(xp + 896); bh = vld1q_s8(xp + 912); c07 = vmmlaq_s32(c07, a0_lo, bl); c17 = vmmlaq_s32(c17, a1_lo, bl); c07 = vmmlaq_s32(c07, a0_hi, bh); c17 = vmmlaq_s32(c17, a1_hi, bh);
            }
        }
        int32x4_t m0[8] = {c00, c01, c02, c03, c04, c05, c06, c07};
        int32x4_t m1[8] = {c10, c11, c12, c13, c14, c15, c16, c17};
        float32x4_t vus = vld1q_f32(wu_scales + r);
        for (int p = 0; p < 8; p++) {
            int t0 = 2 * p, t1 = 2 * p + 1;
            float32x4_t u0 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(vuzp1q_s32(m0[p], m1[p])), vus), vdupq_n_f32(x_sc[t0]));
            float32x4_t u1 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(vuzp2q_s32(m0[p], m1[p])), vus), vdupq_n_f32(x_sc[t1]));
            vst1q_f32(ff_act + t0 * mg + r, zb_silu_mul_f32x4(vld1q_f32(g_tmp + t0 * 4), u0));
            vst1q_f32(ff_act + t1 * mg + r, zb_silu_mul_f32x4(vld1q_f32(g_tmp + t1 * 4), u1));
        }
    }
}

#define ZB_STAGES (1 + 8 * ZB_LAYERS + 2)

typedef struct {
    _Alignas(128) _Atomic int claimed;
    _Atomic int completed;
} ZbStageSync;

typedef struct {
    coax_t_ZealotTrunkV1 tr;
    const uint8_t *tr_mmap;
    int mg;
    float eps;
    const int64_t *tids;
    const int64_t *cands;
    const int64_t *rpos;
    int t;
    coax_t_ZealotCartridgeV1 c_watch, c_red, c_spn;
    const uint8_t *m_watch, *m_red, *m_spn;
    double *out_logits;
    float  *out_h_fin;
    _Alignas(128) _Atomic int cur_stage;
    ZbStageSync st[ZB_STAGES];
    _Alignas(128) _Atomic int job_epoch;
    _Alignas(128) _Atomic int done_count;
    _Alignas(128) _Atomic int stop;
} ZbPoolCtx;

static ZbPoolCtx g_pool;
static pthread_t g_threads[ZB_WORKERS - 1];
static int g_pool_inited = 0;

static void zb_worker_run_job(int wid) {
    (void)wid;
    static _Alignas(128) float x_cur[ZB_T * ZB_D], x0_emb[ZB_T * ZB_D];
    static _Alignas(128) float qkvg_buf[ZB_T * (ZB_D + 2 * ZB_KV + 32)];
    static _Alignas(128) float att_cat[ZB_T * ZB_D], o_out[ZB_T * ZB_D];
    static _Alignas(128) float ff_act[ZB_T * ZB_DFF], ff_down[ZB_T * ZB_D], h_fin[ZB_T * ZB_D];
    static _Alignas(128) int8_t x_q8[ZB_T * ZB_DFF], x_kblk[ZB_T * ZB_DFF], h_q8[ZB_T * ZB_D], x0_q8[ZB_T * ZB_D];
    static _Alignas(128) float x_sc[ZB_T], h_sc[ZB_T], x0_sc[ZB_T];
    static _Alignas(128) float pm_watch[ZB_D], pm_red[ZB_D], pm_spn[ZB_D], q_spn_cond[ZB_D], q_s_vec[ZB_D], q_e_vec[ZB_D];
    static _Alignas(128) float spn_proj[8 * (6 * ZB_D + 32)];
    static _Alignas(128) int8_t spn_h_q8[8 * ZB_D], spn_h_kblk[8 * ZB_D], spn_x0_kblk[8 * ZB_D], q_spn_q8[ZB_D];
    static _Alignas(128) float spn_h_sc[8], q_spn_sc;

    const int mg = g_pool.mg;
    const float eps = g_pool.eps;
    const int t = g_pool.t;
    const float *tr_scales = (const float *)(g_pool.tr_mmap + g_pool.tr.f32_offset);
    const float *tr_norms  = tr_scales + g_pool.tr.f32_scales_count;
    const int8_t *tr_codes = (const int8_t *)(g_pool.tr_mmap + g_pool.tr.codes_offset);

    const int d_rows = (ZB_D + 2 * ZB_KV) + ZB_D + ZB_HEADS + ZB_DFF + ZB_DFF;
    const int layer_rows_all = d_rows + ZB_D;
    const size_t layer_codes_all = (size_t)d_rows * ZB_D + (size_t)ZB_D * ZB_DFF;
    const int layer_norms_all = 2 * ZB_D + 2 * ZB_DH + 2;
    const int qkv_rows = ZB_D + 2 * ZB_KV;
    const int qkvg_stride = qkv_rows + 32;
    const int swiglu_tiles = (mg == 640) ? 12 : 24;

    int s;
    while ((s = atomic_load_explicit(&g_pool.cur_stage, memory_order_acquire)) < ZB_STAGES) {
        int n_t;
        if (s == 0) n_t = 11;
        else if (s <= 8 * ZB_LAYERS) {
            int sub = (s - 1) & 7;
            if (sub == 0) n_t = 12;
            else if (sub == 1) n_t = 8;   /* 8 token-pair tiles with GQA-6 grouped attention + direct kblk pack */
            else if (sub == 2) n_t = 12;
            else if (sub == 3) n_t = 8;   /* 8 token-pair tiles + direct kblk pack */
            else if (sub == 4) n_t = swiglu_tiles; /* 12 tiles @ 640, 24 tiles @ 1280 */
            else if (sub == 5) n_t = 8;   /* 8 token-pair tiles + direct kblk pack */
            else if (sub == 6) n_t = 12;
            else n_t = 8;                 /* 8 token-pair tiles + direct kblk pack */
        } else if (s == 1 + 8 * ZB_LAYERS) {
            n_t = 48;
        } else {
            n_t = 8;
        }

        int tile = atomic_fetch_add_explicit(&g_pool.st[s].claimed, 1, memory_order_relaxed);
        if (tile < n_t) {
            if (s == 0) {
                if (tile < 8) {
                    int t0 = 2 * tile, t1 = t0 + 1;
                    for (int ti = t0; ti <= t1; ti++) {
                        int64_t id = g_pool.tids[ti];
                        float sc_e = tr_scales[id];
                        const int8_t *cd_e = tr_codes + id * ZB_D;
                        for (int c = 0; c < ZB_D; c++) {
                            float v = (float)cd_e[c] * sc_e;
                            x0_emb[ti * ZB_D + c] = v;
                            x_cur[ti * ZB_D + c]  = v;
                        }
                        zb_quant_acts_neon(x0_emb + ti * ZB_D, 1, ZB_D, x0_q8 + ti * ZB_D, x0_sc + ti);
                        zb_res_rmsnorm_quant_1tok(x_cur + ti * ZB_D, NULL, tr_norms, eps, x_q8 + ti * ZB_D, x_sc + ti);
                    }
                    zb_pack_pair_kblk16(x_q8 + t0 * ZB_D, x_q8 + t1 * ZB_D, ZB_D, tile, x_kblk);
                } else if (tile == 8) {
                    zb_compute_caste_bias_f32(g_pool.m_watch, g_pool.c_watch, pm_watch);
                } else if (tile == 9) {
                    zb_compute_caste_bias_f32(g_pool.m_red,   g_pool.c_red,   pm_red);
                } else {
                    zb_compute_caste_bias_f32(g_pool.m_spn,   g_pool.c_spn,   pm_spn);
                }
                if (atomic_fetch_add_explicit(&g_pool.st[s].completed, 1, memory_order_acq_rel) == n_t - 1) {
                    atomic_store_explicit(&g_pool.cur_stage, s + 1, memory_order_release);
                }
            } else if (s <= 8 * ZB_LAYERS) {
                int l = (s - 1) >> 3;
                int sub = (s - 1) & 7;
                const float  *sc_l = tr_scales + ZB_VOCAB + l * layer_rows_all;
                const int8_t *cd_l = tr_codes + (size_t)ZB_VOCAB * ZB_D + (size_t)l * layer_codes_all;
                const float  *nm_l = tr_norms + l * layer_norms_all;
                const float  *rms_q = nm_l + ZB_D, *rms_k = rms_q + ZB_DH, *rms_f = rms_k + ZB_DH;
                const float  alpha = nm_l[2 * ZB_D + 2 * ZB_DH];
                const int gate_off = qkv_rows + ZB_D;

                if (sub == 0) {
                    if (tile < 8) {
                        int r0 = tile * 96;
                        zb_tile_gemm_6x16_kblk_i8mm(cd_l, sc_l, r0, r0 + 96, ZB_D, ZB_D, x_kblk, x_sc, qkvg_buf, qkvg_stride, 0);
                    } else if (tile < 10) {
                        int r0 = ZB_D + (tile - 8) * 64;
                        zb_tile_gemm_6x16_kblk_i8mm(cd_l, sc_l, r0, r0 + 64, ZB_D, ZB_D, x_kblk, x_sc, qkvg_buf, qkvg_stride, 0);
                        for (int ti = 0; ti < t; ti++) {
                            float *kh = qkvg_buf + ti * qkvg_stride + r0;
                            zb_rmsnorm_f32(kh, rms_k, ZB_DH, eps, kh);
                            zb_rope_f32(kh, ZB_DH, (int)g_pool.rpos[ti], g_rope_cos, g_rope_sin);
                        }
                    } else {
                        int v_idx = tile - 10;
                        int r0 = ZB_D + ZB_KV + v_idx * 64;
                        int v_off = v_idx * 64;
                        zb_tile_gemm_6x16_kblk_i8mm(cd_l, sc_l, r0, r0 + 64, ZB_D, ZB_D, x_kblk, x_sc, qkvg_buf, qkvg_stride, 0);
                        for (int ti = 0; ti < t; ti++) {
                            float *vh = qkvg_buf + ti * qkvg_stride + r0;
                            const float *xe = x0_emb + ti * ZB_D + v_off;
                            for (int c = 0; c < ZB_DH; c++) vh[c] += alpha * xe[c];
                        }
                        if (v_idx == 0) {
                            zb_tile_gemm_6x16_kblk_i8mm(cd_l + (size_t)gate_off * ZB_D, sc_l + gate_off, 0, ZB_HEADS, ZB_D, ZB_D, x_kblk, x_sc, qkvg_buf, qkvg_stride, qkv_rows);
                        }
                    }
                    if (atomic_fetch_add_explicit(&g_pool.st[s].completed, 1, memory_order_acq_rel) == n_t - 1) {
                        atomic_store_explicit(&g_pool.cur_stage, s + 1, memory_order_release);
                    }

                } else if (sub == 1) {
                    /* GQA 12:2 grouped attention: load `kj`/`vj` ONCE per KV-head and evaluate all 6 Q-heads in parallel! */
                    int t0 = 2 * tile, t1 = t0 + 1;
                    const int is_glob = (l >= 3 && (l & 3) == 3) ? 1 : 0;
                    for (int ti = t0; ti <= t1; ti++) {
                        float *qi = qkvg_buf + ti * qkvg_stride;
                        const uint8_t *msk = g_allow_mask[is_glob][ti];
                        int rpos_ti = (int)g_pool.rpos[ti];
                        float g_sig[12];
                        for (int g4 = 0; g4 < 12; g4 += 4) {
                            float32x4_t vg = vld1q_f32(qi + qkv_rows + g4);
                            float32x4_t vd = vaddq_f32(vdupq_n_f32(1.0f), zb_exp_f32x4(vnegq_f32(vg)));
                            float32x4_t vr = vrecpeq_f32(vd);
                            vr = vmulq_f32(vr, vrecpsq_f32(vd, vr));
                            vr = vmulq_f32(vr, vrecpsq_f32(vd, vr));
                            vst1q_f32(g_sig + g4, vr);
                        }
                        for (int kh = 0; kh < ZB_KV_HEADS; kh++) {
                            int h_base = kh * 6;
                            for (int hh = 0; hh < 6; hh++) {
                                float *qh = qi + (h_base + hh) * ZB_DH;
                                zb_rmsnorm_f32(qh, rms_q, ZB_DH, eps, qh);
                                zb_rope_f32(qh, ZB_DH, rpos_ti, g_rope_cos, g_rope_sin);
                            }
                            float scores[6][ZB_T];
                            float top[6] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
                            const float *qh0 = qi + (h_base + 0) * ZB_DH, *qh1 = qi + (h_base + 1) * ZB_DH;
                            const float *qh2 = qi + (h_base + 2) * ZB_DH, *qh3 = qi + (h_base + 3) * ZB_DH;
                            const float *qh4 = qi + (h_base + 4) * ZB_DH, *qh5 = qi + (h_base + 5) * ZB_DH;
                            for (int j = 0; j < t; j++) {
                                if (msk[j]) {
                                    const float *kj = qkvg_buf + j * qkvg_stride + ZB_D + kh * ZB_DH;
                                    float32x4_t a0=vdupq_n_f32(0), b0=vdupq_n_f32(0), a1=vdupq_n_f32(0), b1=vdupq_n_f32(0), a2=vdupq_n_f32(0), b2=vdupq_n_f32(0);
                                    float32x4_t a3=vdupq_n_f32(0), b3=vdupq_n_f32(0), a4=vdupq_n_f32(0), b4=vdupq_n_f32(0), a5=vdupq_n_f32(0), b5=vdupq_n_f32(0);
                                    for (int c = 0; c < ZB_DH; c += 8) {
                                        float32x4_t vk0 = vld1q_f32(kj + c), vk1 = vld1q_f32(kj + c + 4);
                                        a0 = vfmaq_f32(a0, vld1q_f32(qh0 + c), vk0); b0 = vfmaq_f32(b0, vld1q_f32(qh0 + c + 4), vk1);
                                        a1 = vfmaq_f32(a1, vld1q_f32(qh1 + c), vk0); b1 = vfmaq_f32(b1, vld1q_f32(qh1 + c + 4), vk1);
                                        a2 = vfmaq_f32(a2, vld1q_f32(qh2 + c), vk0); b2 = vfmaq_f32(b2, vld1q_f32(qh2 + c + 4), vk1);
                                        a3 = vfmaq_f32(a3, vld1q_f32(qh3 + c), vk0); b3 = vfmaq_f32(b3, vld1q_f32(qh3 + c + 4), vk1);
                                        a4 = vfmaq_f32(a4, vld1q_f32(qh4 + c), vk0); b4 = vfmaq_f32(b4, vld1q_f32(qh4 + c + 4), vk1);
                                        a5 = vfmaq_f32(a5, vld1q_f32(qh5 + c), vk0); b5 = vfmaq_f32(b5, vld1q_f32(qh5 + c + 4), vk1);
                                    }
                                    float sv[6] = {
                                        vaddvq_f32(vaddq_f32(a0, b0)) * 0.125f, vaddvq_f32(vaddq_f32(a1, b1)) * 0.125f, vaddvq_f32(vaddq_f32(a2, b2)) * 0.125f,
                                        vaddvq_f32(vaddq_f32(a3, b3)) * 0.125f, vaddvq_f32(vaddq_f32(a4, b4)) * 0.125f, vaddvq_f32(vaddq_f32(a5, b5)) * 0.125f
                                    };
                                    for (int hh = 0; hh < 6; hh++) {
                                        scores[hh][j] = sv[hh];
                                        if (sv[hh] > top[hh]) top[hh] = sv[hh];
                                    }
                                } else {
                                    for (int hh = 0; hh < 6; hh++) scores[hh][j] = -1e30f;
                                }
                            }
                            float scale_v[6];
                            for (int hh = 0; hh < 6; hh++) {
                                float32x4_t vtop = vdupq_n_f32(top[hh]);
                                for (int j = 0; j < ZB_T; j += 4)
                                    vst1q_f32(scores[hh] + j, zb_exp_f32x4(vsubq_f32(vld1q_f32(scores[hh] + j), vtop)));
                                float denom = 0.0f;
                                for (int j = 0; j < t; j++) if (msk[j]) denom += scores[hh][j];
                                scale_v[hh] = g_sig[h_base + hh] / denom;
                            }
                            float *ao_base = att_cat + ti * ZB_D + h_base * ZB_DH;
                            memset(ao_base, 0, 6 * ZB_DH * sizeof(float));
                            for (int j = 0; j < t; j++) {
                                if (msk[j]) {
                                    const float *vj = qkvg_buf + j * qkvg_stride + ZB_D + ZB_KV + kh * ZB_DH;
                                    float32x4_t w0 = vdupq_n_f32(scores[0][j] * scale_v[0]);
                                    float32x4_t w1 = vdupq_n_f32(scores[1][j] * scale_v[1]);
                                    float32x4_t w2 = vdupq_n_f32(scores[2][j] * scale_v[2]);
                                    float32x4_t w3 = vdupq_n_f32(scores[3][j] * scale_v[3]);
                                    float32x4_t w4 = vdupq_n_f32(scores[4][j] * scale_v[4]);
                                    float32x4_t w5 = vdupq_n_f32(scores[5][j] * scale_v[5]);
                                    for (int c = 0; c < ZB_DH; c += 4) {
                                        float32x4_t vv = vld1q_f32(vj + c);
                                        vst1q_f32(ao_base + 0 * ZB_DH + c, vfmaq_f32(vld1q_f32(ao_base + 0 * ZB_DH + c), w0, vv));
                                        vst1q_f32(ao_base + 1 * ZB_DH + c, vfmaq_f32(vld1q_f32(ao_base + 1 * ZB_DH + c), w1, vv));
                                        vst1q_f32(ao_base + 2 * ZB_DH + c, vfmaq_f32(vld1q_f32(ao_base + 2 * ZB_DH + c), w2, vv));
                                        vst1q_f32(ao_base + 3 * ZB_DH + c, vfmaq_f32(vld1q_f32(ao_base + 3 * ZB_DH + c), w3, vv));
                                        vst1q_f32(ao_base + 4 * ZB_DH + c, vfmaq_f32(vld1q_f32(ao_base + 4 * ZB_DH + c), w4, vv));
                                        vst1q_f32(ao_base + 5 * ZB_DH + c, vfmaq_f32(vld1q_f32(ao_base + 5 * ZB_DH + c), w5, vv));
                                    }
                                }
                            }
                        }
                        zb_quant_acts_neon(att_cat + ti * ZB_D, 1, ZB_D, x_q8 + ti * ZB_D, x_sc + ti);
                    }
                    zb_pack_pair_kblk16(x_q8 + t0 * ZB_D, x_q8 + t1 * ZB_D, ZB_D, tile, x_kblk);
                    if (atomic_fetch_add_explicit(&g_pool.st[s].completed, 1, memory_order_acq_rel) == n_t - 1) {
                        atomic_store_explicit(&g_pool.cur_stage, s + 1, memory_order_release);
                    }
                } else if (sub == 2) {
                    zb_tile_gemm_6x16_kblk_i8mm(cd_l + (size_t)qkv_rows * ZB_D, sc_l + qkv_rows, tile * 64, (tile + 1) * 64, ZB_D, ZB_D, x_kblk, x_sc, o_out, ZB_D, 0);
                    if (atomic_fetch_add_explicit(&g_pool.st[s].completed, 1, memory_order_acq_rel) == n_t - 1) {
                        atomic_store_explicit(&g_pool.cur_stage, s + 1, memory_order_release);
                    }
                } else if (sub == 3) {
                    int t0 = 2 * tile, t1 = t0 + 1;
                    zb_res_rmsnorm_quant_1tok(x_cur + t0 * ZB_D, o_out + t0 * ZB_D, rms_f, eps, x_q8 + t0 * ZB_D, x_sc + t0);
                    zb_res_rmsnorm_quant_1tok(x_cur + t1 * ZB_D, o_out + t1 * ZB_D, rms_f, eps, x_q8 + t1 * ZB_D, x_sc + t1);
                    zb_pack_pair_kblk16(x_q8 + t0 * ZB_D, x_q8 + t1 * ZB_D, ZB_D, tile, x_kblk);
                    if (atomic_fetch_add_explicit(&g_pool.st[s].completed, 1, memory_order_acq_rel) == n_t - 1) {
                        atomic_store_explicit(&g_pool.cur_stage, s + 1, memory_order_release);
                    }
                } else if (sub == 4) {
                    const int fg_row0 = gate_off + ZB_HEADS, fu_row0 = fg_row0 + ZB_DFF;
                    int n54 = n_t * 2 / 3;
                    int sw_r0 = (tile < n54) ? (tile * 54) : (n54 * 54 + (tile - n54) * 52);
                    int sw_nr = (tile < n54) ? 54 : 52;
                    zb_tile_swiglu_2x16_kblk_i8mm(cd_l + (size_t)fg_row0 * ZB_D, sc_l + fg_row0, cd_l + (size_t)fu_row0 * ZB_D, sc_l + fu_row0, sw_r0, sw_r0 + sw_nr, mg, x_kblk, x_sc, ff_act);
                    if (atomic_fetch_add_explicit(&g_pool.st[s].completed, 1, memory_order_acq_rel) == n_t - 1) {
                        atomic_store_explicit(&g_pool.cur_stage, s + 1, memory_order_release);
                    }
                } else if (sub == 5) {
                    int t0 = 2 * tile, t1 = t0 + 1;
                    zb_quant_acts_neon(ff_act + t0 * mg, 1, mg, x_q8 + t0 * mg, x_sc + t0);
                    zb_quant_acts_neon(ff_act + t1 * mg, 1, mg, x_q8 + t1 * mg, x_sc + t1);
                    zb_pack_pair_kblk16(x_q8 + t0 * mg, x_q8 + t1 * mg, mg, tile, x_kblk);
                    if (atomic_fetch_add_explicit(&g_pool.st[s].completed, 1, memory_order_acq_rel) == n_t - 1) {
                        atomic_store_explicit(&g_pool.cur_stage, s + 1, memory_order_release);
                    }
                } else if (sub == 6) {
                    zb_tile_gemm_6x16_kblk_i8mm(cd_l + (size_t)d_rows * ZB_D, sc_l + d_rows, tile * 64, (tile + 1) * 64, mg, ZB_DFF, x_kblk, x_sc, ff_down, ZB_D, 0);
                    if (atomic_fetch_add_explicit(&g_pool.st[s].completed, 1, memory_order_acq_rel) == n_t - 1) {
                        atomic_store_explicit(&g_pool.cur_stage, s + 1, memory_order_release);
                    }

                } else {
                    int t0 = 2 * tile, t1 = t0 + 1;
                    if (l + 1 < ZB_LAYERS) {
                        const float *next_rms = tr_norms + (l + 1) * layer_norms_all;
                        zb_res_rmsnorm_quant_1tok(x_cur + t0 * ZB_D, ff_down + t0 * ZB_D, next_rms, eps, x_q8 + t0 * ZB_D, x_sc + t0);
                        zb_res_rmsnorm_quant_1tok(x_cur + t1 * ZB_D, ff_down + t1 * ZB_D, next_rms, eps, x_q8 + t1 * ZB_D, x_sc + t1);
                        zb_pack_pair_kblk16(x_q8 + t0 * ZB_D, x_q8 + t1 * ZB_D, ZB_D, tile, x_kblk);
                        if (atomic_fetch_add_explicit(&g_pool.st[s].completed, 1, memory_order_acq_rel) == n_t - 1) {
                            atomic_store_explicit(&g_pool.cur_stage, s + 1, memory_order_release);
                        }
                    } else {
                        const float *fin_rms = tr_norms + ZB_LAYERS * layer_norms_all;
                        const float *r_sc = (const float *)(g_pool.m_red + g_pool.c_red.head_scales1_off);
                        const float *r_bi = (const float *)(g_pool.m_red + g_pool.c_red.head_bias_off);
                        const int8_t *r_cd = (const int8_t *)(g_pool.m_red + g_pool.c_red.head_codes1_off);
                        float h_red_c[ZB_D], h_spn_c[ZB_D];
                        for (int ti = t0; ti <= t1; ti++) {
                            for (int c = 0; c < ZB_D; c++) x_cur[ti * ZB_D + c] += ff_down[ti * ZB_D + c];
                            zb_rmsnorm_f32(x_cur + ti * ZB_D, fin_rms, ZB_D, eps, h_fin + ti * ZB_D);
                            zb_apply_caste_bias_f32(h_fin + ti * ZB_D, pm_red, h_red_c);
                            zb_quant_acts_neon(h_red_c, 1, ZB_D, h_q8 + ti * ZB_D, h_sc + ti);
                            for (int b = 0; b < 7; b++) {
                                float dh = zb_dot_q8_single_neon(r_cd + b * ZB_D,       r_sc[b],     h_q8 + ti * ZB_D,  h_sc[ti],  ZB_D);
                                float dx = zb_dot_q8_single_neon(r_cd + (7 + b) * ZB_D, r_sc[7 + b], x0_q8 + ti * ZB_D, x0_sc[ti], ZB_D);
                                g_pool.out_logits[4 + ti * 7 + b] = ((double)dh + (double)dx + (double)r_bi[b]) / g_pool.c_red.calibration.t_cal;
                            }
                            if (ti < 8) {
                                zb_apply_caste_bias_f32(h_fin + ti * ZB_D, pm_spn, h_spn_c);
                                zb_quant_acts_neon(h_spn_c, 1, ZB_D, spn_h_q8 + ti * ZB_D, spn_h_sc + ti);
                            }
                        }
                        if (tile < 4) {
                            zb_pack_pair_kblk8(spn_h_q8 + t0 * ZB_D, spn_h_q8 + t1 * ZB_D, ZB_D, tile, spn_h_kblk);
                            zb_pack_pair_kblk8(x0_q8    + t0 * ZB_D, x0_q8    + t1 * ZB_D, ZB_D, tile, spn_x0_kblk);
                        }
                        if (atomic_fetch_add_explicit(&g_pool.st[s].completed, 1, memory_order_acq_rel) == n_t - 1) {
                            if (g_pool.out_h_fin) memcpy(g_pool.out_h_fin, h_fin, (size_t)t * ZB_D * sizeof(float));
                            float spool[ZB_D] = {0}; int scnt = 0;
                            for (int i = 0; i < t; i++) if (g_pool.cands[i] == 0) { scnt++; for (int c = 0; c < ZB_D; c++) spool[c] += h_fin[i * ZB_D + c]; }
                            float inv_s = 1.0f / (float)(scnt > 0 ? scnt : 1);
                            for (int c = 0; c < ZB_D; c++) spool[c] *= inv_s;
                            zb_apply_caste_bias_f32(spool, pm_spn, q_spn_cond);
                            zb_quant_acts_neon(q_spn_cond, 1, ZB_D, q_spn_q8, &q_spn_sc);
                            atomic_store_explicit(&g_pool.cur_stage, s + 1, memory_order_release);
                        }
                    }
                }
            } else if (s == 1 + 8 * ZB_LAYERS) {
                const int spn_stride = 6 * ZB_D + 32;
                const float *s_sc = (const float *)(g_pool.m_spn + g_pool.c_spn.head_scales1_off);
                const int8_t *s_cd = (const int8_t *)(g_pool.m_spn + g_pool.c_spn.head_codes1_off);
                if (tile < 12) {
                    int r0 = tile * 128;
                    zb_tile_gemm_8x8_kblk_i8mm(s_cd + (size_t)768 * ZB_D, s_sc + 768, r0, r0 + 128, ZB_D, ZB_D, spn_h_kblk, spn_h_sc, spn_proj, spn_stride, 0);
                } else if (tile < 30) {
                    int r0 = (tile - 12) * 128;
                    zb_tile_gemm_8x8_kblk_i8mm(s_cd + (size_t)3072 * ZB_D, s_sc + 3072, r0, r0 + 128, ZB_D, ZB_D, spn_h_kblk, spn_h_sc, spn_proj, spn_stride, 2 * ZB_D);
                } else if (tile < 36) {
                    int r0 = (tile - 30) * 128;
                    zb_tile_gemm_8x8_kblk_i8mm(s_cd + (size_t)5376 * ZB_D, s_sc + 5376, r0, r0 + 128, ZB_D, ZB_D, spn_x0_kblk, x0_sc, spn_proj, spn_stride, 5 * ZB_D);
                } else if (tile < 44) {
                    int r0 = (tile - 36) * 96;
                    for (int r = r0; r < r0 + 96; r += 4) {
                        zb_dot4_q8_neon(s_cd + (size_t)r * ZB_D,          s_sc + r,        q_spn_q8, q_spn_sc, ZB_D, q_s_vec + r);
                        zb_dot4_q8_neon(s_cd + (size_t)(2304 + r) * ZB_D, s_sc + 2304 + r, q_spn_q8, q_spn_sc, ZB_D, q_e_vec + r);
                    }
                } else {
                    int cid = tile - 44;
                    float cpool[ZB_D] = {0}, ccond[ZB_D]; int ccnt = 0;
                    for (int i = 0; i < t; i++) if (g_pool.cands[i] == cid + 1) { ccnt++; for (int c = 0; c < ZB_D; c++) cpool[c] += h_fin[i * ZB_D + c]; }
                    if (ccnt > 0) {
                        for (int c = 0; c < ZB_D; c++) cpool[c] /= (float)ccnt;
                    } else {
                        int state_cnt = 0;
                        for (int i = 0; i < t; i++) if (g_pool.cands[i] == 0) { state_cnt++; for (int c = 0; c < ZB_D; c++) cpool[c] += h_fin[i * ZB_D + c]; }
                        for (int c = 0; c < ZB_D; c++) cpool[c] /= (float)(state_cnt > 0 ? state_cnt : 1);
                    }
                    zb_apply_caste_bias_f32(cpool, pm_watch, ccond);
                    const float *w_sc = (const float *)(g_pool.m_watch + g_pool.c_watch.head_scales1_off);
                    const float *w_bi = (const float *)(g_pool.m_watch + g_pool.c_watch.head_bias_off);
                    const int8_t *w_cd = (const int8_t *)(g_pool.m_watch + g_pool.c_watch.head_codes1_off);
                    int8_t cp_q8[ZB_D]; float cp_sc = 0.0f;
                    zb_quant_acts_neon(ccond, 1, ZB_D, cp_q8, &cp_sc);
                    double sum4 = 0.0;
                    for (int r = 0; r < 4; r++) sum4 += (double)zb_dot_q8_single_neon(w_cd + r * ZB_D, w_sc[r], cp_q8, cp_sc, ZB_D) + (double)w_bi[r];
                    g_pool.out_logits[cid] = 0.25 * sum4 / g_pool.c_watch.calibration.t_cal;
                }
                if (atomic_fetch_add_explicit(&g_pool.st[s].completed, 1, memory_order_acq_rel) == n_t - 1) {
                    atomic_store_explicit(&g_pool.cur_stage, s + 1, memory_order_release);
                }
            } else {
                const int spn_stride = 6 * ZB_D + 32;
                const float *s_sc = (const float *)(g_pool.m_spn + g_pool.c_spn.head_scales1_off);
                const float *s_bi = (const float *)(g_pool.m_spn + g_pool.c_spn.head_bias_off);
                const int8_t *s_cd = (const int8_t *)(g_pool.m_spn + g_pool.c_spn.head_codes1_off);
                const int spn_base = 4 + 7 * t;
                const double inv_sq_d = 1.0 / sqrt((double)ZB_D);
                float32x4_t vone = vdupq_n_f32(1.0f);
                int ln = tile;
                const float *pr = spn_proj + ln * spn_stride;
                float kh_act[ZB_D];
                int8_t kh_q8[ZB_D];
                float kh_sc = 0.0f;
                double dot_s = 0.0, dot_e = 0.0;
                for (int r = 0; r < ZB_D; r += 4) {
                    for (int u = 0; u < 4; u++) {
                        int idx = r + u;
                        dot_s += (double)q_s_vec[idx] * ((double)pr[idx] + (double)pr[ZB_D + idx]);
                        dot_e += (double)q_e_vec[idx] * ((double)pr[2 * ZB_D + idx] + (double)pr[3 * ZB_D + idx]);
                    }
                    float32x4_t vkh = vaddq_f32(vld1q_f32(pr + 4 * ZB_D + r), vld1q_f32(pr + 5 * ZB_D + r));
                    vst1q_f32(kh_act + r, zb_silu_mul_f32x4(vkh, vone));
                }
                zb_quant_acts_neon(kh_act, 1, ZB_D, kh_q8, &kh_sc);
                float keep_raw = zb_dot_q8_single_neon(s_cd + (size_t)6144 * ZB_D, s_sc[6144], kh_q8, kh_sc, ZB_D);
                double keep_term = 0.25 * ((double)keep_raw + (double)s_bi[2]);
                g_pool.out_logits[spn_base + ln]     = (dot_s * inv_sq_d + keep_term + (double)s_bi[0]) / g_pool.c_spn.calibration.t_cal;
                g_pool.out_logits[spn_base + 8 + ln] = (dot_e * inv_sq_d + keep_term + (double)s_bi[1]) / g_pool.c_spn.calibration.t_cal;
                if (atomic_fetch_add_explicit(&g_pool.st[s].completed, 1, memory_order_acq_rel) == n_t - 1) {
                    atomic_store_explicit(&g_pool.cur_stage, ZB_STAGES, memory_order_release);
                }
            }
        } else {
            while (atomic_load_explicit(&g_pool.cur_stage, memory_order_acquire) == s) {
                __asm__ volatile("yield" ::: "memory");
            }
        }
    }
}

static void *zb_thread_main(void *arg) {
    int wid = (int)(intptr_t)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    int seen_epoch = 0;
    for (;;) {
        int ep;
        while ((ep = atomic_load_explicit(&g_pool.job_epoch, memory_order_acquire)) == seen_epoch) {
            if (atomic_load_explicit(&g_pool.stop, memory_order_relaxed)) return NULL;
            __asm__ volatile("yield" ::: "memory");
        }
        seen_epoch = ep;
        zb_worker_run_job(wid);
        atomic_fetch_add_explicit(&g_pool.done_count, 1, memory_order_release);
    }
}

static void zb_shutdown_pool(void) {
    if (!g_pool_inited) return;
    atomic_store_explicit(&g_pool.stop, 1, memory_order_release);
    for (int w = 1; w < ZB_WORKERS; w++) pthread_join(g_threads[w - 1], NULL);
    g_pool_inited = 0;
}

static void zb_ensure_pool(void) {
    if (g_pool_inited) return;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    atomic_init(&g_pool.job_epoch, 0);
    atomic_init(&g_pool.done_count, 0);
    atomic_init(&g_pool.stop, 0);
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 2 * 1024 * 1024);
    for (int w = 1; w < ZB_WORKERS; w++) {
        pthread_create(&g_threads[w - 1], &attr, zb_thread_main, (void *)(intptr_t)w);
    }
    pthread_attr_destroy(&attr);
    g_pool_inited = 1;
}

/* When `g_pool_inited == 0` (during f64 parity checks), runs single-threaded on `main` so
   zero worker pthreads spin idle and XNU's process CPU-hog QoS ledger stays 100% clean! */
static void zb_forward_q8_neon_ex(
    dispatch_queue_t q,
    coax_t_ZealotTrunkV1 tr,
    const uint8_t *tr_mmap,
    int ffn_slice_width,
    const int64_t *tids,
    const int64_t *docs,
    const int64_t *cands,
    const int64_t *rpos,
    int t,
    coax_t_ZealotCartridgeV1 c_watch, const uint8_t *m_watch,
    coax_t_ZealotCartridgeV1 c_red,   const uint8_t *m_red,
    coax_t_ZealotCartridgeV1 c_spn,   const uint8_t *m_spn,
    double *out_logits,
    float  *out_h_fin
) {
    (void)q; (void)docs;
    coax_t_FeZealotSpec sliced = fe_zealot_slice_spec(tr.spec, ffn_slice_width);
    g_pool.tr = tr;
    g_pool.tr_mmap = tr_mmap;
    g_pool.mg = (int)sliced.d_ff;
    g_pool.eps = (float)tr.spec.eps;
    g_pool.tids = tids;
    g_pool.cands = cands;
    g_pool.rpos = rpos;
    g_pool.t = t;
    g_pool.c_watch = c_watch; g_pool.m_watch = m_watch;
    g_pool.c_red   = c_red;   g_pool.m_red   = m_red;
    g_pool.c_spn   = c_spn;   g_pool.m_spn   = m_spn;
    g_pool.out_logits = out_logits;
    g_pool.out_h_fin  = out_h_fin;
    atomic_store_explicit(&g_pool.cur_stage, 0, memory_order_relaxed);
    for (int i = 0; i < ZB_STAGES; i++) {
        atomic_store_explicit(&g_pool.st[i].claimed,   0, memory_order_relaxed);
        atomic_store_explicit(&g_pool.st[i].completed, 0, memory_order_relaxed);
    }
    if (!g_pool_inited) {
        zb_worker_run_job(0);
        return;
    }
    atomic_store_explicit(&g_pool.done_count, 0, memory_order_relaxed);
    int next_ep = atomic_load_explicit(&g_pool.job_epoch, memory_order_relaxed) + 1;
    atomic_store_explicit(&g_pool.job_epoch, next_ep, memory_order_release);
    zb_worker_run_job(0);
    while (atomic_load_explicit(&g_pool.done_count, memory_order_acquire) < ZB_WORKERS - 1) {
        __asm__ volatile("yield" ::: "memory");
    }
}

static void zb_forward_q8_neon(
    dispatch_queue_t q,
    coax_t_ZealotTrunkV1 tr,
    const uint8_t *tr_mmap,
    int ffn_slice_width,
    const int64_t *tids,
    const int64_t *docs,
    const int64_t *cands,
    const int64_t *rpos,
    int t,
    coax_t_ZealotCartridgeV1 c_watch, const uint8_t *m_watch,
    coax_t_ZealotCartridgeV1 c_red,   const uint8_t *m_red,
    coax_t_ZealotCartridgeV1 c_spn,   const uint8_t *m_spn,
    double *out_logits
) {
    zb_forward_q8_neon_ex(q, tr, tr_mmap, ffn_slice_width, tids, docs, cands, rpos, t,
                          c_watch, m_watch, c_red, m_red, c_spn, m_spn, out_logits, NULL);
}

static void zb_rmsnorm_f64(const double *x, const float *gamma, int n, double eps, double *out) {
    double msq = 0.0;
    for (int i = 0; i < n; i++) msq += x[i] * x[i];
    double inv = 1.0 / sqrt(msq / (double)n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * (double)gamma[i];
}

/* Exact IEEE-754 f64 reference pass over the dequantized ZTR1 + 3 ZCT1 mmap buffers for qz_card parity. */
static void zb_forward_f64_ref_ex(
    coax_t_ZealotTrunkV1 tr,
    const uint8_t *tr_mmap,
    int ffn_slice_width,
    const int64_t *tids,
    const int64_t *docs,
    const int64_t *cands,
    const int64_t *rpos,
    int t,
    coax_t_ZealotCartridgeV1 c_watch, const uint8_t *m_watch,
    coax_t_ZealotCartridgeV1 c_red,   const uint8_t *m_red,
    coax_t_ZealotCartridgeV1 c_spn,   const uint8_t *m_spn,
    double *out_logits,
    double *out_h_fin,
    double *out_x0_emb
) {
    coax_t_FeZealotSpec sliced = fe_zealot_slice_spec(tr.spec, ffn_slice_width);
    const int mg = (int)sliced.d_ff;
    const double eps = tr.spec.eps;
    const float *tr_scales = (const float *)(tr_mmap + tr.f32_offset);
    const float *tr_norms  = tr_scales + tr.f32_scales_count;
    const int8_t *tr_codes = (const int8_t *)(tr_mmap + tr.codes_offset);

    double x_cur[ZB_T * ZB_D], x0_emb[ZB_T * ZB_D], h_norm[ZB_T * ZB_D];
    double qkv_buf[ZB_T * (ZB_D + 2 * ZB_KV)], att_cat[ZB_T * ZB_D], o_out[ZB_T * ZB_D];
    double ff_norm[ZB_T * ZB_D], ff_act[ZB_T * ZB_DFF], ff_down[ZB_T * ZB_D];

    for (int i = 0; i < t; i++) {
        int64_t id = tids[i];
        double sc = (double)tr_scales[id];
        const int8_t *cd = tr_codes + id * ZB_D;
        for (int c = 0; c < ZB_D; c++) {
            double v = (double)cd[c] * sc;
            x0_emb[i * ZB_D + c] = v;
            x_cur[i * ZB_D + c]  = v;
        }
    }

    const int d_rows = (ZB_D + 2 * ZB_KV) + ZB_D + ZB_HEADS + 2 * ZB_DFF;
    const int layer_rows_all = d_rows + ZB_D;
    const size_t layer_codes_all = (size_t)d_rows * ZB_D + (size_t)ZB_D * ZB_DFF;
    const int layer_norms_all = 2 * ZB_D + 2 * ZB_DH + 2;
    const int qkv_rows = ZB_D + 2 * ZB_KV;

    for (int l = 0; l < ZB_LAYERS; l++) {
        const float  *sc_l = tr_scales + ZB_VOCAB + l * layer_rows_all;
        const int8_t *cd_l = tr_codes + (size_t)ZB_VOCAB * ZB_D + (size_t)l * layer_codes_all;
        const float  *nm_l = tr_norms + l * layer_norms_all;
        const float  *rms_a = nm_l, *rms_q = nm_l + ZB_D, *rms_k = rms_q + ZB_DH, *rms_f = rms_k + ZB_DH;
        const double alpha = (double)nm_l[2 * ZB_D + 2 * ZB_DH];

        for (int i = 0; i < t; i++) zb_rmsnorm_f64(x_cur + i * ZB_D, rms_a, ZB_D, eps, h_norm + i * ZB_D);
        for (int r = 0; r < qkv_rows; r++) {
            const int8_t *wr = cd_l + (size_t)r * ZB_D;
            float ws = sc_l[r];
            for (int i = 0; i < t; i++) qkv_buf[i * qkv_rows + r] = zb_dot_f64_deq(wr, ws, h_norm + i * ZB_D, ZB_D);
        }
        for (int i = 0; i < t; i++) {
            double *qi = qkv_buf + i * qkv_rows, *ki = qi + ZB_D, *vi = ki + ZB_KV;
            for (int r = 0; r < ZB_KV; r++) vi[r] += alpha * x0_emb[i * ZB_D + r];
            for (int h = 0; h < ZB_HEADS; h++) {
                zb_rmsnorm_f64(qi + h * ZB_DH, rms_q, ZB_DH, eps, qi + h * ZB_DH);
                (void)fe_zealot_rope_inplace((coax_v_f64){qi + h * ZB_DH, ZB_DH}, rpos[i], tr.spec.rope_theta);
            }
            for (int kh = 0; kh < ZB_KV_HEADS; kh++) {
                zb_rmsnorm_f64(ki + kh * ZB_DH, rms_k, ZB_DH, eps, ki + kh * ZB_DH);
                (void)fe_zealot_rope_inplace((coax_v_f64){ki + kh * ZB_DH, ZB_DH}, rpos[i], tr.spec.rope_theta);
            }
        }
        const int gate_off = qkv_rows + ZB_D;
        for (int i = 0; i < t; i++) {
            for (int h = 0; h < ZB_HEADS; h++) {
                int kh = h / 6;
                double scores[ZB_T], top = -1e300;
                uint8_t al[ZB_T];
                for (int j = 0; j < t; j++) {
                    al[j] = (uint8_t)fe_zealot_mask_allows(l, tr.spec.window, docs[i], docs[j], cands[i], cands[j], rpos[i], rpos[j]);
                    if (al[j]) {
                        double dot = 0.0;
                        for (int c = 0; c < ZB_DH; c++) dot += qkv_buf[i * qkv_rows + h * ZB_DH + c] * qkv_buf[j * qkv_rows + ZB_D + kh * ZB_DH + c];
                        scores[j] = dot * 0.125;
                        if (scores[j] > top) top = scores[j];
                    }
                }
                double denom = 0.0;
                for (int j = 0; j < t; j++) if (al[j]) { scores[j] = exp(scores[j] - top); denom += scores[j]; }
                double gd = zb_dot_f64_deq(cd_l + (size_t)(gate_off + h) * ZB_D, sc_l[gate_off + h], h_norm + i * ZB_D, ZB_D);
                double gt = fe_zealot_sigmoid(gd);
                for (int c = 0; c < ZB_DH; c++) {
                    double sm = 0.0;
                    for (int j = 0; j < t; j++) if (al[j]) sm += scores[j] * qkv_buf[j * qkv_rows + ZB_D + ZB_KV + kh * ZB_DH + c];
                    att_cat[i * ZB_D + h * ZB_DH + c] = gt * (sm / denom);
                }
            }
        }
        for (int r = 0; r < ZB_D; r++) {
            const int8_t *wr = cd_l + (size_t)(qkv_rows + r) * ZB_D;
            float ws = sc_l[qkv_rows + r];
            for (int i = 0; i < t; i++) o_out[i * ZB_D + r] = zb_dot_f64_deq(wr, ws, att_cat + i * ZB_D, ZB_D);
        }
        for (int idx = 0; idx < t * ZB_D; idx++) x_cur[idx] += o_out[idx];

        for (int i = 0; i < t; i++) zb_rmsnorm_f64(x_cur + i * ZB_D, rms_f, ZB_D, eps, ff_norm + i * ZB_D);
        const int fg_row0 = gate_off + ZB_HEADS, fu_row0 = fg_row0 + ZB_DFF;
        for (int f = 0; f < mg; f++) {
            const int8_t *wg = cd_l + (size_t)(fg_row0 + f) * ZB_D, *wu = cd_l + (size_t)(fu_row0 + f) * ZB_D;
            float sg = sc_l[fg_row0 + f], su = sc_l[fu_row0 + f];
            for (int i = 0; i < t; i++) {
                double gv = zb_dot_f64_deq(wg, sg, ff_norm + i * ZB_D, ZB_D);
                double uv = zb_dot_f64_deq(wu, su, ff_norm + i * ZB_D, ZB_D);
                ff_act[i * mg + f] = fe_zealot_silu(gv) * uv;
            }
        }
        for (int r = 0; r < ZB_D; r++) {
            const int8_t *wd = cd_l + (size_t)d_rows * ZB_D + (size_t)r * ZB_DFF;
            float sd = sc_l[d_rows + r];
            for (int i = 0; i < t; i++) ff_down[i * ZB_D + r] = zb_dot_f64_deq(wd, sd, ff_act + i * mg, mg);
        }
        for (int idx = 0; idx < t * ZB_D; idx++) x_cur[idx] += ff_down[idx];
    }

    const float *fin_norm = tr_norms + ZB_LAYERS * layer_norms_all;
    double h_fin[ZB_T * ZB_D];
    for (int i = 0; i < t; i++) zb_rmsnorm_f64(x_cur + i * ZB_D, fin_norm, ZB_D, eps, h_fin + i * ZB_D);
    if (out_h_fin)  memcpy(out_h_fin,  h_fin,  (size_t)t * ZB_D * sizeof(double));
    if (out_x0_emb) memcpy(out_x0_emb, x0_emb, (size_t)t * ZB_D * sizeof(double));

    double state_pool[ZB_D] = {0}; int state_cnt = 0;
    for (int i = 0; i < t; i++) if (cands[i] == 0) { state_cnt++; for (int c = 0; c < ZB_D; c++) state_pool[c] += h_fin[i * ZB_D + c]; }
    for (int c = 0; c < ZB_D; c++) state_pool[c] /= (double)(state_cnt > 0 ? state_cnt : 1);

    double pm_watch[ZB_D], pm_red[ZB_D], pm_spn[ZB_D];
    zb_compute_caste_bias_f64(m_watch, c_watch, pm_watch);
    zb_compute_caste_bias_f64(m_red,   c_red,   pm_red);
    zb_compute_caste_bias_f64(m_spn,   c_spn,   pm_spn);

    const float *w_sc = (const float *)(m_watch + c_watch.head_scales1_off), *w_bi = (const float *)(m_watch + c_watch.head_bias_off);
    const int8_t *w_cd = (const int8_t *)(m_watch + c_watch.head_codes1_off);
    for (int cid = 0; cid < 4; cid++) {
        double cpool[ZB_D] = {0}, ccond[ZB_D]; int ccnt = 0;
        for (int i = 0; i < t; i++) if (cands[i] == cid + 1) { ccnt++; for (int c = 0; c < ZB_D; c++) cpool[c] += h_fin[i * ZB_D + c]; }
        if (ccnt > 0) for (int c = 0; c < ZB_D; c++) cpool[c] /= (double)ccnt;
        else memcpy(cpool, state_pool, sizeof(cpool));
        zb_apply_caste_bias_f64(cpool, pm_watch, ccond);
        double sum4 = 0.0;
        for (int r = 0; r < 4; r++) sum4 += zb_dot_f64_deq(w_cd + r * ZB_D, w_sc[r], ccond, ZB_D) + (double)w_bi[r];
        out_logits[cid] = 0.25 * sum4 / c_watch.calibration.t_cal;
    }

    const float *r_sc = (const float *)(m_red + c_red.head_scales1_off), *r_bi = (const float *)(m_red + c_red.head_bias_off);
    const int8_t *r_cd = (const int8_t *)(m_red + c_red.head_codes1_off);
    for (int i = 0; i < t; i++) {
        double h_red_c[ZB_D];
        zb_apply_caste_bias_f64(h_fin + i * ZB_D, pm_red, h_red_c);
        for (int b = 0; b < 7; b++) {
            double dh = zb_dot_f64_deq(r_cd + b * ZB_D,       r_sc[b],     h_red_c,           ZB_D);
            double dx = zb_dot_f64_deq(r_cd + (7 + b) * ZB_D, r_sc[7 + b], x0_emb + i * ZB_D, ZB_D);
            out_logits[4 + i * 7 + b] = (dh + dx + (double)r_bi[b]) / c_red.calibration.t_cal;
        }
    }

    /* Full `6,145 x 768` IEEE-754 `f64` reference execution of `oa.zealot.span-pointer.v1` */
    const float *s_sc = (const float *)(m_spn + c_spn.head_scales1_off), *s_bi = (const float *)(m_spn + c_spn.head_bias_off);
    const int8_t *s_cd = (const int8_t *)(m_spn + c_spn.head_codes1_off);
    double s_cond[ZB_D], h_spn_c[8 * ZB_D], q_s_f64[ZB_D], q_e_f64[ZB_D], spn_p64[8 * 6 * ZB_D];
    zb_apply_caste_bias_f64(state_pool, pm_spn, s_cond);
    for (int ln = 0; ln < 8; ln++) zb_apply_caste_bias_f64(h_fin + ln * ZB_D, pm_spn, h_spn_c + ln * ZB_D);

    for (int r = 0; r < ZB_D; r++) {
        q_s_f64[r] = zb_dot_f64_deq(s_cd + (size_t)r * ZB_D,          s_sc[r],          s_cond, ZB_D);
        q_e_f64[r] = zb_dot_f64_deq(s_cd + (size_t)(2304 + r) * ZB_D, s_sc[2304 + r],   s_cond, ZB_D);
        for (int ln = 0; ln < 8; ln++) {
            double *pr = spn_p64 + ln * (6 * ZB_D);
            const double *hl = h_spn_c + ln * ZB_D;
            const double *xl = x0_emb + ln * ZB_D;
            pr[0 * ZB_D + r] = zb_dot_f64_deq(s_cd + (size_t)(768  + r) * ZB_D, s_sc[768  + r], hl, ZB_D);
            pr[1 * ZB_D + r] = zb_dot_f64_deq(s_cd + (size_t)(1536 + r) * ZB_D, s_sc[1536 + r], hl, ZB_D);
            pr[2 * ZB_D + r] = zb_dot_f64_deq(s_cd + (size_t)(3072 + r) * ZB_D, s_sc[3072 + r], hl, ZB_D);
            pr[3 * ZB_D + r] = zb_dot_f64_deq(s_cd + (size_t)(3840 + r) * ZB_D, s_sc[3840 + r], hl, ZB_D);
            pr[4 * ZB_D + r] = zb_dot_f64_deq(s_cd + (size_t)(4608 + r) * ZB_D, s_sc[4608 + r], hl, ZB_D);
            pr[5 * ZB_D + r] = zb_dot_f64_deq(s_cd + (size_t)(5376 + r) * ZB_D, s_sc[5376 + r], xl, ZB_D);
        }
    }

    int spn_base = 4 + 7 * t;
    double inv_sq_d = 1.0 / sqrt((double)ZB_D);
    for (int ln = 0; ln < 8; ln++) {
        const double *pr = spn_p64 + ln * (6 * ZB_D);
        double kh[ZB_D], dot_s = 0.0, dot_e = 0.0;
        for (int r = 0; r < ZB_D; r++) {
            dot_s += q_s_f64[r] * (pr[0 * ZB_D + r] + pr[1 * ZB_D + r]);
            dot_e += q_e_f64[r] * (pr[2 * ZB_D + r] + pr[3 * ZB_D + r]);
            kh[r] = fe_zealot_silu(pr[4 * ZB_D + r] + pr[5 * ZB_D + r]);
        }
        double keep_raw = zb_dot_f64_deq(s_cd + (size_t)6144 * ZB_D, s_sc[6144], kh, ZB_D);
        double keep_term = 0.25 * (keep_raw + (double)s_bi[2]);
        out_logits[spn_base + ln]     = (dot_s * inv_sq_d + keep_term + (double)s_bi[0]) / c_spn.calibration.t_cal;
        out_logits[spn_base + 8 + ln] = (dot_e * inv_sq_d + keep_term + (double)s_bi[1]) / c_spn.calibration.t_cal;
    }
}

static void zb_forward_f64_ref(
    coax_t_ZealotTrunkV1 tr,
    const uint8_t *tr_mmap,
    int ffn_slice_width,
    const int64_t *tids,
    const int64_t *docs,
    const int64_t *cands,
    const int64_t *rpos,
    int t,
    coax_t_ZealotCartridgeV1 c_watch, const uint8_t *m_watch,
    coax_t_ZealotCartridgeV1 c_red,   const uint8_t *m_red,
    coax_t_ZealotCartridgeV1 c_spn,   const uint8_t *m_spn,
    double *out_logits
) {
    zb_forward_f64_ref_ex(tr, tr_mmap, ffn_slice_width, tids, docs, cands, rpos, t,
                          c_watch, m_watch, c_red, m_red, c_spn, m_spn, out_logits, NULL, NULL);
}

/* Evaluate Gate(18) + Watchdog(4) + Redact(7*T) = 134 logits in IEEE-754 f64 over shared (h_fin, x0_emb). */
static void zb_eval_gwr_f64_from_h(
    const double *h_fin,
    const double *x0_emb,
    const int64_t *cands,
    int t,
    coax_t_ZealotCartridgeV1 c_gate,  const uint8_t *m_gate,
    coax_t_ZealotCartridgeV1 c_watch, const uint8_t *m_watch,
    coax_t_ZealotCartridgeV1 c_red,   const uint8_t *m_red,
    double *out_gwr134
) {
    double state_pool[ZB_D] = {0}; int state_cnt = 0;
    for (int i = 0; i < t; i++) if (cands[i] == 0) { state_cnt++; for (int c = 0; c < ZB_D; c++) state_pool[c] += h_fin[i * ZB_D + c]; }
    for (int c = 0; c < ZB_D; c++) state_pool[c] /= (double)(state_cnt > 0 ? state_cnt : 1);

    double pm_g[ZB_D], pm_w[ZB_D], pm_r[ZB_D], g_cond[ZB_D];
    zb_compute_caste_bias_f64(m_gate,  c_gate,  pm_g);
    zb_compute_caste_bias_f64(m_watch, c_watch, pm_w);
    zb_compute_caste_bias_f64(m_red,   c_red,   pm_r);
    zb_apply_caste_bias_f64(state_pool, pm_g, g_cond);

    const float  *g_sc = (const float  *)(m_gate + c_gate.head_scales1_off);
    const float  *g_bi = (const float  *)(m_gate + c_gate.head_bias_off);
    const int8_t *g_cd = (const int8_t *)(m_gate + c_gate.head_codes1_off);
    for (int r = 0; r < 18; r++) {
        out_gwr134[r] = (zb_dot_f64_deq(g_cd + (size_t)r * ZB_D, g_sc[r], g_cond, ZB_D) + (double)g_bi[r]) / c_gate.calibration.t_cal;
    }

    const float  *w_sc = (const float  *)(m_watch + c_watch.head_scales1_off);
    const float  *w_bi = (const float  *)(m_watch + c_watch.head_bias_off);
    const int8_t *w_cd = (const int8_t *)(m_watch + c_watch.head_codes1_off);
    for (int cid = 0; cid < 4; cid++) {
        double cpool[ZB_D] = {0}, ccond[ZB_D]; int ccnt = 0;
        for (int i = 0; i < t; i++) if (cands[i] == cid + 1) { ccnt++; for (int c = 0; c < ZB_D; c++) cpool[c] += h_fin[i * ZB_D + c]; }
        if (ccnt > 0) for (int c = 0; c < ZB_D; c++) cpool[c] /= (double)ccnt;
        else memcpy(cpool, state_pool, sizeof(cpool));
        zb_apply_caste_bias_f64(cpool, pm_w, ccond);
        double sum4 = 0.0;
        for (int r = 0; r < 4; r++) sum4 += zb_dot_f64_deq(w_cd + r * ZB_D, w_sc[r], ccond, ZB_D) + (double)w_bi[r];
        out_gwr134[18 + cid] = 0.25 * sum4 / c_watch.calibration.t_cal;
    }

    const float  *r_sc = (const float  *)(m_red + c_red.head_scales1_off);
    const float  *r_bi = (const float  *)(m_red + c_red.head_bias_off);
    const int8_t *r_cd = (const int8_t *)(m_red + c_red.head_codes1_off);
    for (int i = 0; i < t; i++) {
        double h_red_c[ZB_D];
        zb_apply_caste_bias_f64(h_fin + i * ZB_D, pm_r, h_red_c);
        for (int b = 0; b < 7; b++) {
            double dh = zb_dot_f64_deq(r_cd + b * ZB_D,       r_sc[b],     h_red_c,           ZB_D);
            double dx = zb_dot_f64_deq(r_cd + (7 + b) * ZB_D, r_sc[7 + b], x0_emb + i * ZB_D, ZB_D);
            out_gwr134[22 + i * 7 + b] = (dh + dx + (double)r_bi[b]) / c_red.calibration.t_cal;
        }
    }
}

/* Direct monolithic ZQ8V0001 IEEE-754 f64 trunk + readout pass over raw ZQ8V0001 mmap bytes! */
static void zb_forward_monolithic_zq8_f64_one(
    const uint8_t *zq8_mmap,
    const int64_t *tids,
    const int64_t *docs,
    const int64_t *cands,
    const int64_t *rpos,
    int t,
    coax_t_ZealotCartridgeV1 c_gate,  const uint8_t *m_gate,
    coax_t_ZealotCartridgeV1 c_watch, const uint8_t *m_watch,
    coax_t_ZealotCartridgeV1 c_red,   const uint8_t *m_red,
    double *out_h_zq8,
    double *out_3mono_q8h_logits134,
    double *out_raw_f32h_logits134
) {
    uint32_t win_u = 0; float theta_f = 0.0f, eps_f = 0.0f;
    memcpy(&win_u,   zq8_mmap + 40, 4);
    memcpy(&theta_f, zq8_mmap + 44, 4);
    memcpy(&eps_f,   zq8_mmap + 48, 4);
    const int64_t win = (int64_t)win_u;
    const double theta = (double)theta_f;
    const double eps   = (double)eps_f;

    const int d_rows = (ZB_D + 2 * ZB_KV) + ZB_D + ZB_HEADS + 2 * ZB_DFF;
    const int layer_rows_all = d_rows + ZB_D;
    const size_t layer_codes_all = (size_t)d_rows * ZB_D + (size_t)ZB_D * ZB_DFF;
    const int layer_norms_all = 2 * ZB_D + 2 * ZB_DH + 2;
    const int qkv_rows = ZB_D + 2 * ZB_KV;

    const int8_t *emb_codes  = (const int8_t *)(zq8_mmap + 64);
    const float  *emb_scales = (const float  *)(zq8_mmap + 64 + (size_t)ZB_VOCAB * ZB_D);
    size_t layers_off = 64 + (size_t)ZB_VOCAB * ZB_D + (size_t)ZB_VOCAB * 4;
    size_t layer_byte_stride = (size_t)layer_norms_all * 4 + (size_t)layer_rows_all * 4 + layer_codes_all;
    const float *fin_norm = (const float *)(zq8_mmap + layers_off + (size_t)ZB_LAYERS * layer_byte_stride);
    const float *w_heads  = fin_norm + ZB_D;
    const float *meta     = w_heads + 26 * ZB_D;

    double x_cur[ZB_T * ZB_D], x0_emb[ZB_T * ZB_D], h_norm[ZB_T * ZB_D];
    double qkv_buf[ZB_T * (ZB_D + 2 * ZB_KV)], att_cat[ZB_T * ZB_D], o_out[ZB_T * ZB_D];
    double ff_norm[ZB_T * ZB_D], ff_act[ZB_T * ZB_DFF], ff_down[ZB_T * ZB_D];

    for (int i = 0; i < t; i++) {
        int64_t id = tids[i];
        double sc = (double)emb_scales[id];
        const int8_t *cd = emb_codes + id * ZB_D;
        for (int c = 0; c < ZB_D; c++) {
            double v = (double)cd[c] * sc;
            x0_emb[i * ZB_D + c] = v;
            x_cur[i * ZB_D + c]  = v;
        }
    }

    for (int l = 0; l < ZB_LAYERS; l++) {
        const uint8_t *lb   = zq8_mmap + layers_off + (size_t)l * layer_byte_stride;
        const float   *nm_l = (const float *)lb;
        const float   *sc_l = (const float *)(lb + (size_t)layer_norms_all * 4);
        const int8_t  *cd_l = (const int8_t *)(lb + (size_t)(layer_norms_all + layer_rows_all) * 4);
        /* Note ZQ8V0001 layer norm order: [rms_a(768), rms_f(768), rms_q(64), rms_k(64), x0_alpha, pad] */
        const float *rms_a = nm_l, *rms_f = nm_l + ZB_D, *rms_q = nm_l + 2 * ZB_D, *rms_k = rms_q + ZB_DH;
        const double alpha = (double)nm_l[2 * ZB_D + 2 * ZB_DH];

        for (int i = 0; i < t; i++) zb_rmsnorm_f64(x_cur + i * ZB_D, rms_a, ZB_D, eps, h_norm + i * ZB_D);
        for (int r = 0; r < qkv_rows; r++) {
            const int8_t *wr = cd_l + (size_t)r * ZB_D;
            float ws = sc_l[r];
            for (int i = 0; i < t; i++) qkv_buf[i * qkv_rows + r] = zb_dot_f64_deq(wr, ws, h_norm + i * ZB_D, ZB_D);
        }
        for (int i = 0; i < t; i++) {
            double *qi = qkv_buf + i * qkv_rows, *ki = qi + ZB_D, *vi = ki + ZB_KV;
            for (int r = 0; r < ZB_KV; r++) vi[r] += alpha * x0_emb[i * ZB_D + r];
            for (int h = 0; h < ZB_HEADS; h++) {
                zb_rmsnorm_f64(qi + h * ZB_DH, rms_q, ZB_DH, eps, qi + h * ZB_DH);
                (void)fe_zealot_rope_inplace((coax_v_f64){qi + h * ZB_DH, ZB_DH}, rpos[i], theta);
            }
            for (int kh = 0; kh < ZB_KV_HEADS; kh++) {
                zb_rmsnorm_f64(ki + kh * ZB_DH, rms_k, ZB_DH, eps, ki + kh * ZB_DH);
                (void)fe_zealot_rope_inplace((coax_v_f64){ki + kh * ZB_DH, ZB_DH}, rpos[i], theta);
            }
        }
        const int gate_off = qkv_rows + ZB_D;
        for (int i = 0; i < t; i++) {
            for (int h = 0; h < ZB_HEADS; h++) {
                int kh = h / 6;
                double scores[ZB_T], top = -1e300;
                uint8_t al[ZB_T];
                for (int j = 0; j < t; j++) {
                    al[j] = (uint8_t)fe_zealot_mask_allows(l, win, docs[i], docs[j], cands[i], cands[j], rpos[i], rpos[j]);
                    if (al[j]) {
                        double dot = 0.0;
                        for (int c = 0; c < ZB_DH; c++) dot += qkv_buf[i * qkv_rows + h * ZB_DH + c] * qkv_buf[j * qkv_rows + ZB_D + kh * ZB_DH + c];
                        scores[j] = dot * 0.125;
                        if (scores[j] > top) top = scores[j];
                    }
                }
                double denom = 0.0;
                for (int j = 0; j < t; j++) if (al[j]) { scores[j] = exp(scores[j] - top); denom += scores[j]; }
                double gd = zb_dot_f64_deq(cd_l + (size_t)(gate_off + h) * ZB_D, sc_l[gate_off + h], h_norm + i * ZB_D, ZB_D);
                double gt = fe_zealot_sigmoid(gd);
                for (int c = 0; c < ZB_DH; c++) {
                    double sm = 0.0;
                    for (int j = 0; j < t; j++) if (al[j]) sm += scores[j] * qkv_buf[j * qkv_rows + ZB_D + ZB_KV + kh * ZB_DH + c];
                    att_cat[i * ZB_D + h * ZB_DH + c] = gt * (sm / denom);
                }
            }
        }
        for (int r = 0; r < ZB_D; r++) {
            const int8_t *wr = cd_l + (size_t)(qkv_rows + r) * ZB_D;
            float ws = sc_l[qkv_rows + r];
            for (int i = 0; i < t; i++) o_out[i * ZB_D + r] = zb_dot_f64_deq(wr, ws, att_cat + i * ZB_D, ZB_D);
        }
        for (int idx = 0; idx < t * ZB_D; idx++) x_cur[idx] += o_out[idx];

        for (int i = 0; i < t; i++) zb_rmsnorm_f64(x_cur + i * ZB_D, rms_f, ZB_D, eps, ff_norm + i * ZB_D);
        const int fg_row0 = gate_off + ZB_HEADS, fu_row0 = fg_row0 + ZB_DFF;
        for (int f = 0; f < ZB_DFF; f++) {
            const int8_t *wg = cd_l + (size_t)(fg_row0 + f) * ZB_D, *wu = cd_l + (size_t)(fu_row0 + f) * ZB_D;
            float sg = sc_l[fg_row0 + f], su = sc_l[fu_row0 + f];
            for (int i = 0; i < t; i++) {
                double gv = zb_dot_f64_deq(wg, sg, ff_norm + i * ZB_D, ZB_D);
                double uv = zb_dot_f64_deq(wu, su, ff_norm + i * ZB_D, ZB_D);
                ff_act[i * ZB_DFF + f] = fe_zealot_silu(gv) * uv;
            }
        }
        for (int r = 0; r < ZB_D; r++) {
            const int8_t *wd = cd_l + (size_t)d_rows * ZB_D + (size_t)r * ZB_DFF;
            float sd = sc_l[d_rows + r];
            for (int i = 0; i < t; i++) ff_down[i * ZB_D + r] = zb_dot_f64_deq(wd, sd, ff_act + i * ZB_DFF, ZB_DFF);
        }
        for (int idx = 0; idx < t * ZB_D; idx++) x_cur[idx] += ff_down[idx];
    }

    for (int i = 0; i < t; i++) zb_rmsnorm_f64(x_cur + i * ZB_D, fin_norm, ZB_D, eps, out_h_zq8 + i * ZB_D);
    zb_eval_gwr_f64_from_h(out_h_zq8, x0_emb, cands, t, c_gate, m_gate, c_watch, m_watch, c_red, m_red, out_3mono_q8h_logits134);

    /* Also compute logits using ZQ8V0001's raw unquantized f32 w_heads[26, 768] + meta[0..25] biases! */
    double state_pool[ZB_D] = {0}; int state_cnt = 0;
    for (int i = 0; i < t; i++) if (cands[i] == 0) { state_cnt++; for (int c = 0; c < ZB_D; c++) state_pool[c] += out_h_zq8[i * ZB_D + c]; }
    for (int c = 0; c < ZB_D; c++) state_pool[c] /= (double)(state_cnt > 0 ? state_cnt : 1);

    double t_cand = (double)meta[29] == 0.0 ? 1.0 : (double)meta[29];
    double t_gate = (double)meta[30] == 0.0 ? 1.0 : (double)meta[30];
    for (int r = 0; r < 18; r++) {
        int src_r = (r < 13) ? r : ((r < 17) ? (r + 1) : 25);
        const float *wr = w_heads + (size_t)src_r * ZB_D;
        double s = (double)meta[src_r];
        for (int c = 0; c < ZB_D; c++) s += (double)wr[c] * state_pool[c];
        out_raw_f32h_logits134[r] = s / t_gate;
    }
    const float *w13 = w_heads + 13 * ZB_D;
    for (int cid = 0; cid < 4; cid++) {
        double cpool[ZB_D] = {0}; int ccnt = 0;
        for (int i = 0; i < t; i++) if (cands[i] == cid + 1) { ccnt++; for (int c = 0; c < ZB_D; c++) cpool[c] += out_h_zq8[i * ZB_D + c]; }
        if (ccnt > 0) for (int c = 0; c < ZB_D; c++) cpool[c] /= (double)ccnt;
        else memcpy(cpool, state_pool, sizeof(cpool));
        double s = (double)meta[13];
        for (int c = 0; c < ZB_D; c++) s += (double)w13[c] * cpool[c];
        out_raw_f32h_logits134[18 + cid] = s / t_cand;
    }
    for (int i = 0; i < t; i++) {
        for (int b = 0; b < 7; b++) {
            int src_r = 18 + b;
            const float *wr = w_heads + (size_t)src_r * ZB_D;
            double s = (double)meta[src_r];
            for (int c = 0; c < ZB_D; c++) s += (double)wr[c] * out_h_zq8[i * ZB_D + c];
            out_raw_f32h_logits134[22 + i * 7 + b] = s;
        }
    }
}

typedef struct {
    coax_t_ZealotTrunkV1 tr;
    const uint8_t *tr_mmap;
    const uint8_t *zq8_mmap;
    const int64_t (*tids)[ZB_T];
    const int64_t *docs, *cands, *rpos;
    coax_t_ZealotCartridgeV1 c_gate, c_watch, c_red, c_spn;
    const uint8_t *m_gate, *m_watch, *m_red, *m_spn;
    double (*l_ref_all)[132];
    double (*h_ztr_all)[ZB_T * ZB_D];
    double (*x0_ztr_all)[ZB_T * ZB_D];
    double (*h_zq8_all)[ZB_T * ZB_D];
    double (*l_gwr_mono_all)[134];
    double (*l_gwr_raw_all)[134];
    _Atomic int next_req;
} ZbRefBatchCtx;

static void *zb_ref_worker(void *arg) {
    ZbRefBatchCtx *ctx = (ZbRefBatchCtx *)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    int r;
    while ((r = atomic_fetch_add_explicit(&ctx->next_req, 1, memory_order_relaxed)) < ZB_REQ) {
        zb_forward_f64_ref_ex(
            ctx->tr, ctx->tr_mmap, 1280, ctx->tids[r], ctx->docs, ctx->cands, ctx->rpos, ZB_T,
            ctx->c_watch, ctx->m_watch, ctx->c_red, ctx->m_red, ctx->c_spn, ctx->m_spn,
            ctx->l_ref_all[r],
            ctx->h_ztr_all ? ctx->h_ztr_all[r] : NULL,
            ctx->x0_ztr_all ? ctx->x0_ztr_all[r] : NULL
        );
        if (ctx->zq8_mmap) {
            zb_forward_monolithic_zq8_f64_one(
                ctx->zq8_mmap, ctx->tids[r], ctx->docs, ctx->cands, ctx->rpos, ZB_T,
                ctx->c_gate, ctx->m_gate, ctx->c_watch, ctx->m_watch, ctx->c_red, ctx->m_red,
                ctx->h_zq8_all[r], ctx->l_gwr_mono_all[r], ctx->l_gwr_raw_all[r]
            );
        }
    }
    return NULL;
}

static int zb_cmp_str_ptr(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static int zb_verify_active8_cartridges(
    const char *cart_dir,
    coax_t_FeZealotSpec spec,
    const uint8_t bpe32[32],
    uint8_t out_zlr32[32]
) {
    DIR *dp = opendir(cart_dir);
    if (!dp) return 0;
    char *paths[32];
    int n_paths = 0;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL && n_paths < 32) {
        size_t nl = strlen(de->d_name);
        if (de->d_name[0] == '.' || nl < 6 || strcmp(de->d_name + nl - 5, ".zct1") != 0) continue;
        char full[1024];
        snprintf(full, sizeof(full), "%s/%s", cart_dir, de->d_name);
        paths[n_paths++] = strdup(full);
    }
    closedir(dp);
    qsort(paths, (size_t)n_paths, sizeof(char *), zb_cmp_str_ptr);

    coax_a32_u8 a_bpe;
    memcpy(a_bpe.e, bpe32, 32);
    int admitted = 0;
    for (int i = 0; i < n_paths; i++) {
        MmapFile mf = zb_mmap_readonly(paths[i]);
        if (mf.size >= 256) {
            coax_a32_u8 a_parent;
            memcpy(a_parent.e, mf.ptr + 80, 32);
            if (admitted == 0 && out_zlr32) memcpy(out_zlr32, mf.ptr + 144, 32);
            coax_t_ZealotCartridgeV1 vc = {0};
            if (zc_admit_cartridge((coax_rv_u8){mf.ptr, (int64_t)mf.size}, spec, a_parent, a_bpe, (coax_v_t_ZealotCartridgeV1){&vc, 1}) == COAX_ZcStatus_ok) {
                admitted++;
            } else {
                fprintf(stderr, "zc_admit_cartridge refused active8 cartridge: %s\n", paths[i]);
            }
        }
        zb_munmap_file(&mf);
        free(paths[i]);
    }
    return admitted;
}

static void zb_write_raw_file(const char *path, const uint8_t *buf, size_t len) {
    FILE *f = fopen(path, "wb");
    if (!f) { perror("fopen write raw"); exit(5); }
    if (fwrite(buf, 1, len, f) != len) { perror("fwrite raw"); exit(5); }
    fclose(f);
}

static void zb_eval_gate_q8_from_h(
    const float *h_fin_q8,
    const int64_t *cands,
    int t,
    coax_t_ZealotCartridgeV1 c_gate,
    const uint8_t *m_gate,
    double *out_gate18
) {
    float spool[ZB_D] = {0}, pm_g[ZB_D], g_cond[ZB_D];
    int scnt = 0;
    for (int i = 0; i < t; i++) {
        if (cands[i] == 0) {
            scnt++;
            for (int c = 0; c < ZB_D; c++) spool[c] += h_fin_q8[i * ZB_D + c];
        }
    }
    float inv_s = 1.0f / (float)(scnt > 0 ? scnt : 1);
    for (int c = 0; c < ZB_D; c++) spool[c] *= inv_s;
    zb_compute_caste_bias_f32(m_gate, c_gate, pm_g);
    zb_apply_caste_bias_f32(spool, pm_g, g_cond);

    int8_t g_q8[ZB_D];
    float g_qsc = 0.0f;
    zb_quant_acts_neon(g_cond, 1, ZB_D, g_q8, &g_qsc);

    const float  *g_sc = (const float  *)(m_gate + c_gate.head_scales1_off);
    const float  *g_bi = (const float  *)(m_gate + c_gate.head_bias_off);
    const int8_t *g_cd = (const int8_t *)(m_gate + c_gate.head_codes1_off);
    for (int r = 0; r < 18; r++) {
        float dot = zb_dot_q8_single_neon(g_cd + (size_t)r * ZB_D, g_sc[r], g_q8, g_qsc, ZB_D);
        out_gate18[r] = ((double)dot + (double)g_bi[r]) / c_gate.calibration.t_cal;
    }
}

static void zb_bernoulli2(double z, double *p2) {
    double s = 1.0 / (1.0 + exp(-z));
    p2[0] = s;
    p2[1] = 1.0 - s;
}

static void zb_softmax(const double *z, int n, double *p) {
    double top = z[0];
    for (int i = 1; i < n; i++) if (z[i] > top) top = z[i];
    double s = 0.0;
    for (int i = 0; i < n; i++) { p[i] = exp(z[i] - top); s += p[i]; }
    for (int i = 0; i < n; i++) p[i] /= s;
}

static int zb_argmax(const double *z, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (z[i] > z[b]) b = i;
    return b;
}

static void zb_summary(FILE *o, const char *name, int64_t *x, int n, int64_t limit_ns) {
    coax_t_CmStats s = cm_welford((coax_v_s64){x, n});
    int64_t p50 = fe_rank((coax_v_s64){x, n}, 50);
    int64_t p99 = fe_rank((coax_v_s64){x, n}, 99);
    fprintf(o, "  \"%s\": {\"n\": %d, \"p50_ns\": %lld, \"p99_ns\": %lld, \"p50_ms\": %.4f, \"p99_ms\": %.4f, \"mean_ns\": %.1f, \"sd_ns\": %.1f, \"limit_ns\": %lld, \"met\": %s},\n",
            name, n, (long long)p50, (long long)p99, p50 / 1e6, p99 / 1e6, s.mean, s.sd, (long long)limit_ns, p99 < limit_ns ? "true" : "false");
}

static void zb_dirname(const char *path, char *out, size_t cap) {
    const char *slash = strrchr(path, '/');
    if (!slash) { snprintf(out, cap, "."); return; }
    size_t len = (size_t)(slash - path);
    if (len >= cap) len = cap - 1;
    memcpy(out, path, len);
    out[len] = '\0';
}

int main(int argc, char **argv) {
    const char *zq8_path = NULL;
    const char *zbpe_path = NULL;
    const char *carts_dir = NULL;
    const char *dir = NULL;
    const char *receipt_path = "psionic/fixtures/fast-encoder/receipt-zealot-cartridges-apple-m5-max.json";
    int runs = 200;
    const char *machine = "Apple M5 Max (18 cores, macOS)";
    const char *commit = "HEAD";

    if (argc >= 2 && strncmp(argv[1], "--", 2) == 0) {
        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--zq8-path") == 0 && i + 1 < argc) zq8_path = argv[++i];
            else if (strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) dir = argv[++i];
            else if (strcmp(argv[i], "--zbpe-path") == 0 && i + 1 < argc) zbpe_path = argv[++i];
            else if (strcmp(argv[i], "--cartridges-dir") == 0 && i + 1 < argc) carts_dir = argv[++i];
            else if (strcmp(argv[i], "--receipt-json") == 0 && i + 1 < argc) receipt_path = argv[++i];
            else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) runs = atoi(argv[++i]);
            else if (strcmp(argv[i], "--machine") == 0 && i + 1 < argc) machine = argv[++i];
            else if (strcmp(argv[i], "--commit") == 0 && i + 1 < argc) commit = argv[++i];
            else {
                fprintf(stderr, "unknown or incomplete flag: %s\n", argv[i]);
                return 2;
            }
        }
        if (!zq8_path || !dir) {
            fprintf(stderr, "usage: zealot_cartridge_bench --zq8-path PATH --out-dir DIR [--receipt-json JSON] [--runs N] [--machine STR] [--commit SHA]\n");
            return 2;
        }
    } else {
        if (argc < 5) {
            fprintf(stderr, "usage: zealot_cartridge_bench MMAP_DIR RECEIPT_JSON RUNS MACHINE [COMMIT]\n"
                            "   or: zealot_cartridge_bench --zq8-path PATH --out-dir DIR [--receipt-json JSON] [--runs N] [--machine STR] [--commit SHA]\n");
            return 2;
        }
        dir = argv[1];
        receipt_path = argv[2];
        runs = atoi(argv[3]);
        machine = argv[4];
        commit = argc >= 6 ? argv[5] : "HEAD";
    }
    if (runs < 200 || runs > ZB_MAXRUNS) { fprintf(stderr, "runs must be in 200..%d\n", ZB_MAXRUNS); return 2; }
    if (mkdir(dir, 0755) != 0 && errno != EEXIST) { perror("mkdir out-dir"); return 2; }

    coax_t_FeZealotSpec spec;
    coax_default_t_FeZealotSpec(&spec);

    uint8_t bpe32[32], mrk32[32], zlr32[32], tr_sha32[32], zq8_sha32[32] = {0};
    for (int i = 0; i < 32; i++) { bpe32[i] = (uint8_t)(0x10 + i); mrk32[i] = (uint8_t)(0x40 + i); zlr32[i] = (uint8_t)(0x80 + i); }

    char p_ztr[512], p_gate[512], p_watch[512], p_red[512], p_sel[512], p_spn[512];
    snprintf(p_ztr,   sizeof(p_ztr),   "%s/zealot-base-96m-v1.ztr1", dir);
    snprintf(p_gate,  sizeof(p_gate),  "%s/oa.zealot.gate.v1.zct1", dir);
    snprintf(p_watch, sizeof(p_watch), "%s/oa.zealot.gate-watchdog.v1.zct1", dir);
    snprintf(p_red,   sizeof(p_red),   "%s/oa.zealot.redact-bio.v1.zct1", dir);
    snprintf(p_sel,   sizeof(p_sel),   "%s/oa.zealot.select-splade.v1.zct1", dir);
    snprintf(p_spn,   sizeof(p_spn),   "%s/oa.zealot.span-pointer.v1.zct1", dir);

    MmapFile mf_zq8 = {.fd = -1, .size = 0, .ptr = NULL};
    MmapFile mf_gate = {.fd = -1, .size = 0, .ptr = NULL};
    coax_t_ZealotCartridgeV1 c_gate = {0};
    int active8_admitted = 0;
    size_t zbpe_bytes_on_disk = 0;
    size_t zq8_bytes_on_disk = 0;

    if (zq8_path) {
        char model_dir[512], def_zbpe[640], def_carts[640];
        zb_dirname(zq8_path, model_dir, sizeof(model_dir));
        if (!zbpe_path) {
            snprintf(def_zbpe, sizeof(def_zbpe), "%s/zealot-bpe-32k.zbpe", model_dir);
            zbpe_path = def_zbpe;
        }
        if (!carts_dir) {
            snprintf(def_carts, sizeof(def_carts), "%s/cartridges-v3.4c-active8", model_dir);
            carts_dir = def_carts;
        }

        mf_zq8 = zb_mmap_readonly(zq8_path);
        zq8_bytes_on_disk = mf_zq8.size;
        (void)zc_sha256_bytes((coax_rv_u8){mf_zq8.ptr, (int64_t)mf_zq8.size}, (coax_v_u8){zq8_sha32, 32});

        MmapFile mf_zbpe = zb_mmap_readonly(zbpe_path);
        zbpe_bytes_on_disk = mf_zbpe.size;
        (void)zc_sha256_bytes((coax_rv_u8){mf_zbpe.ptr, (int64_t)mf_zbpe.size}, (coax_v_u8){bpe32, 32});
        zb_munmap_file(&mf_zbpe);

        uint32_t win_u = 0; float theta_f = 0.0f, eps_f = 0.0f;
        memcpy(&win_u,   mf_zq8.ptr + 40, 4);
        memcpy(&theta_f, mf_zq8.ptr + 44, 4);
        memcpy(&eps_f,   mf_zq8.ptr + 48, 4);
        spec.window     = (int64_t)win_u;
        spec.rope_theta = (double)theta_f;
        spec.eps        = (double)eps_f;

        active8_admitted = zb_verify_active8_cartridges(carts_dir, spec, bpe32, zlr32);
        if (active8_admitted != 8) {
            fprintf(stderr, "expected 8 active8 v3.4c ZCT1 cartridges admitted, got %d\n", active8_admitted);
            return 5;
        }

        coax_t_ZealotTrunkV1 lay = zc_ztr1_layout(spec);
        int64_t gate_nb  = zc_cartridge_bytes(spec, 0, (coax_rv_s64){NULL, 0}, (coax_rv_t_ZcLoraTarget){NULL, 0}, (coax_rv_s64){NULL, 0}, COAX_ZcHeadKind_fixed_cls, 18);
        int64_t watch_nb = zc_cartridge_bytes(spec, 0, (coax_rv_s64){NULL, 0}, (coax_rv_t_ZcLoraTarget){NULL, 0}, (coax_rv_s64){NULL, 0}, COAX_ZcHeadKind_cand_noul_score4_choice, 4);
        int64_t red_nb   = zc_cartridge_bytes(spec, 0, (coax_rv_s64){NULL, 0}, (coax_rv_t_ZcLoraTarget){NULL, 0}, (coax_rv_s64){NULL, 0}, COAX_ZcHeadKind_token_bio_7, 7);

        uint8_t *ztr_buf   = (uint8_t *)calloc(1, (size_t)lay.total_bytes);
        uint8_t *gate_buf  = (uint8_t *)calloc(1, (size_t)gate_nb);
        uint8_t *watch_buf = (uint8_t *)calloc(1, (size_t)watch_nb);
        uint8_t *red_buf   = (uint8_t *)calloc(1, (size_t)red_nb);
        if (!ztr_buf || !gate_buf || !watch_buf || !red_buf) { perror("calloc split"); return 5; }

        coax_a32_u8 a_bpe_in, a_zlr_in;
        memcpy(a_bpe_in.e, bpe32, 32);
        memcpy(a_zlr_in.e, zlr32, 32);
        coax_t_ZealotTrunkV1 tr_split = {0};
        coax_t_ZealotCartridgeV1 carts_split[3] = {0};
        if (zc_split_monolithic_q8(
                (coax_rv_u8){mf_zq8.ptr, (int64_t)mf_zq8.size},
                a_bpe_in, a_zlr_in,
                (coax_v_u8){ztr_buf, lay.total_bytes},
                (coax_v_t_ZealotTrunkV1){&tr_split, 1},
                (coax_v_u8){tr_sha32, 32},
                (coax_v_u8){gate_buf, gate_nb},
                (coax_v_u8){watch_buf, watch_nb},
                (coax_v_u8){red_buf, red_nb},
                (coax_v_t_ZealotCartridgeV1){carts_split, 3}
            ) != COAX_ZcStatus_ok) {
            fprintf(stderr, "zc_split_monolithic_q8 failed on %s\n", zq8_path);
            return 5;
        }
        zb_write_raw_file(p_ztr,   ztr_buf,   (size_t)lay.total_bytes);
        zb_write_raw_file(p_gate,  gate_buf,  (size_t)gate_nb);
        zb_write_raw_file(p_watch, watch_buf, (size_t)watch_nb);
        zb_write_raw_file(p_red,   red_buf,   (size_t)red_nb);
        free(ztr_buf);
        free(gate_buf);
        free(watch_buf);
        free(red_buf);
    } else {
        zb_write_ztr1_file(p_ztr, spec, bpe32, mrk32);
    }

    MmapFile mf_ztr = zb_mmap_readonly(p_ztr);
    coax_t_ZealotTrunkV1 tr_v;
    coax_default_t_ZealotTrunkV1(&tr_v);
    if (zc_admit_ztr1((coax_rv_u8){mf_ztr.ptr, (int64_t)mf_ztr.size}, (coax_v_t_ZealotTrunkV1){&tr_v, 1}, (coax_v_u8){tr_sha32, 32}) != COAX_ZcStatus_ok) {
        fprintf(stderr, "zc_admit_ztr1 refused mmap ZTR1\n");
        return 5;
    }
    spec = tr_v.spec;
    zb_init_rope_tables(spec.rope_theta);

    if (!zq8_path) {
        zb_write_zct1_file(p_watch, "oa.zealot.gate-watchdog.v1", spec, tr_sha32, bpe32, zlr32, 5, COAX_ZcHeadKind_cand_noul_score4_choice, 4, 3001ull);
        zb_write_zct1_file(p_red,   "oa.zealot.redact-bio.v1",    spec, tr_sha32, bpe32, zlr32, 1, COAX_ZcHeadKind_token_bio_7,             7, 3002ull);
    }
    zb_write_zct1_file(p_sel, "oa.zealot.select-splade.v1", spec, tr_sha32, bpe32, zlr32, 4, COAX_ZcHeadKind_matryoshka_128_splade, 128, 3003ull);
    zb_write_zct1_file(p_spn, "oa.zealot.span-pointer.v1",  spec, tr_sha32, bpe32, zlr32, 4, COAX_ZcHeadKind_bilinear_line_span,    512, 3004ull);

    if (zq8_path) mf_gate = zb_mmap_readonly(p_gate);
    MmapFile mf_watch = zb_mmap_readonly(p_watch);
    MmapFile mf_red   = zb_mmap_readonly(p_red);
    MmapFile mf_sel   = zb_mmap_readonly(p_sel);
    MmapFile mf_spn   = zb_mmap_readonly(p_spn);

    coax_a32_u8 a_tr, a_bpe;
    memcpy(a_tr.e, tr_sha32, 32);
    memcpy(a_bpe.e, bpe32, 32);
    coax_t_ZealotCartridgeV1 c_watch = {0}, c_red = {0}, c_sel = {0}, c_spn = {0};
    if ((zq8_path && zc_admit_cartridge((coax_rv_u8){mf_gate.ptr, (int64_t)mf_gate.size}, spec, a_tr, a_bpe, (coax_v_t_ZealotCartridgeV1){&c_gate, 1}) != COAX_ZcStatus_ok) ||
        zc_admit_cartridge((coax_rv_u8){mf_watch.ptr, (int64_t)mf_watch.size}, spec, a_tr, a_bpe, (coax_v_t_ZealotCartridgeV1){&c_watch, 1}) != COAX_ZcStatus_ok ||
        zc_admit_cartridge((coax_rv_u8){mf_red.ptr,   (int64_t)mf_red.size},   spec, a_tr, a_bpe, (coax_v_t_ZealotCartridgeV1){&c_red,   1}) != COAX_ZcStatus_ok ||
        zc_admit_cartridge((coax_rv_u8){mf_sel.ptr,   (int64_t)mf_sel.size},   spec, a_tr, a_bpe, (coax_v_t_ZealotCartridgeV1){&c_sel,   1}) != COAX_ZcStatus_ok ||
        zc_admit_cartridge((coax_rv_u8){mf_spn.ptr,   (int64_t)mf_spn.size},   spec, a_tr, a_bpe, (coax_v_t_ZealotCartridgeV1){&c_spn,   1}) != COAX_ZcStatus_ok) {
        fprintf(stderr, "zc_admit_cartridge refused mmap ZCT1\n");
        return 5;
    }

    dispatch_queue_t gcd_q = NULL;

    /* Build ZB_REQ = 32 deterministic (state + 4 <|cand|> spans) turn frames of ZB_T = 16 tokens (8 STATE + 4x2 <|cand|>) */
    int64_t tids[ZB_REQ][ZB_T], docs[ZB_T], cands[ZB_T], rpos[ZB_T];
    for (int i = 0; i < ZB_T; i++) {
        docs[i] = zq8_path ? 1 : 0;
        if (i < 8) { cands[i] = 0; rpos[i] = i; }
        else { cands[i] = 1 + (i - 8) / 2; rpos[i] = 8 + (i - 8) % 2; }
    }
    for (int i = 0; i < ZB_T; i++) {
        for (int j = 0; j < ZB_T; j++) {
            g_allow_mask[0][i][j] = (uint8_t)fe_zealot_mask_allows(0, spec.window, docs[i], docs[j], cands[i], cands[j], rpos[i], rpos[j]);
            g_allow_mask[1][i][j] = (uint8_t)fe_zealot_mask_allows(3, spec.window, docs[i], docs[j], cands[i], cands[j], rpos[i], rpos[j]);
        }
    }
    /* Explicitly verify zero-row (`codes=0, scale=+0.0f`) round-trips bit-identically in mmap ZTR1/ZCT1 */
    if (!zq8_path) {
        uint32_t sc0_bits = 0;
        memcpy(&sc0_bits, mf_ztr.ptr + tr_v.f32_offset, 4);
        const int8_t *cd0 = (const int8_t *)(mf_ztr.ptr + tr_v.codes_offset);
        int zero_ok = (sc0_bits == 0u);
        for (int c = 0; c < ZB_D; c++) if (cd0[c] != 0) zero_ok = 0;
        if (!zero_ok) { fprintf(stderr, "zero-row round-trip check failed\n"); return 5; }
    } else {
        /* In trained ZQ8V0001 token 0 is byte 0x00; detached oa.zealot.redact-bio.v1 rows 7..13 are exact zero x0 rows */
        int zero_ok = 1;
        for (int r = 7; r < 14; r++) {
            uint32_t sc_bits = 0;
            memcpy(&sc_bits, mf_red.ptr + c_red.head_scales1_off + (size_t)(4 * r), 4);
            if (sc_bits != 0u) zero_ok = 0;
            const int8_t *cdr = (const int8_t *)(mf_red.ptr + c_red.head_codes1_off + (size_t)r * ZB_D);
            for (int c = 0; c < ZB_D; c++) if (cdr[c] != 0) zero_ok = 0;
        }
        if (!zero_ok) { fprintf(stderr, "redact x0 zero-row round-trip check failed\n"); return 5; }
    }
    for (int r = 0; r < ZB_REQ; r++) {
        if (zq8_path) {
            /* Canonical ZLG1 state framing ([CLS], caste, <|seg:state|>, [GOAL], tok, [TOOL_OUT], tok, <|seg:state_end|>, 4x <|cand|>) */
            tids[r][0] = 32736;
            tids[r][1] = 32737 + (r % 3);
            tids[r][2] = 32759;
            tids[r][3] = 32740;
            tids[r][4] = (int64_t)(256 + (zb_splitmix(4400ull + (uint64_t)r, 4ull) % 16384));
            tids[r][5] = 32745;
            tids[r][6] = (int64_t)(256 + (zb_splitmix(4400ull + (uint64_t)r, 6ull) % 16384));
            tids[r][7] = 32760;
            for (int c = 0; c < 4; c++) {
                tids[r][8 + 2 * c]     = 32757;
                tids[r][8 + 2 * c + 1] = (int64_t)(256 + (zb_splitmix(5500ull + (uint64_t)r, (uint64_t)c) % 16384));
            }
        } else {
            for (int i = 0; i < ZB_T; i++) tids[r][i] = (int64_t)(1 + (zb_splitmix(4400ull + (uint64_t)r, (uint64_t)i) % (ZB_VOCAB - 1)));
        }
    }

    /* 1. Quality Card (FE_CARD_KL <= 0.001) & <|cand|> permutation determinism across ZB_REQ = 32 frames */
    const int L_OUT = 4 + 7 * ZB_T + 16; /* 132 logits */
    const int ITEMS_PER_REQ = 1 + ZB_T + 2; /* 19 probability distributions per request */
    double p_ref[ZB_REQ * 132], p_q8[ZB_REQ * 132];
    coax_t_PqItem items[ZB_REQ * 19];
    int det_pass = 0;
    double worst_logit_diff = 0.0;

    static double l_ref_all[ZB_REQ][132];
    static double h_ztr_all[ZB_REQ][ZB_T * ZB_D];
    static double x0_ztr_all[ZB_REQ][ZB_T * ZB_D];
    static double h_zq8_all[ZB_REQ][ZB_T * ZB_D];
    static double l_gwr_mono_all[ZB_REQ][134];
    static double l_gwr_raw_all[ZB_REQ][134];
    {
        ZbRefBatchCtx rctx = {
            .tr = tr_v, .tr_mmap = mf_ztr.ptr, .zq8_mmap = mf_zq8.ptr,
            .tids = tids, .docs = docs, .cands = cands, .rpos = rpos,
            .c_gate = c_gate, .c_watch = c_watch, .c_red = c_red, .c_spn = c_spn,
            .m_gate = mf_gate.ptr, .m_watch = mf_watch.ptr, .m_red = mf_red.ptr, .m_spn = mf_spn.ptr,
            .l_ref_all = l_ref_all,
            .h_ztr_all = zq8_path ? h_ztr_all : NULL,
            .x0_ztr_all = zq8_path ? x0_ztr_all : NULL,
            .h_zq8_all = zq8_path ? h_zq8_all : NULL,
            .l_gwr_mono_all = zq8_path ? l_gwr_mono_all : NULL,
            .l_gwr_raw_all = zq8_path ? l_gwr_raw_all : NULL
        };
        atomic_init(&rctx.next_req, 0);
        pthread_t rth[8];
        pthread_attr_t rattr;
        pthread_attr_init(&rattr);
        pthread_attr_setstacksize(&rattr, 4 * 1024 * 1024);
        for (int w = 0; w < 8; w++) pthread_create(&rth[w], &rattr, zb_ref_worker, &rctx);
        for (int w = 0; w < 8; w++) pthread_join(rth[w], NULL);
        pthread_attr_destroy(&rattr);
    }

    double split_f64_trunk_max_diff = 0.0;
    double split_f64_logits_max_diff = 0.0;
    double split_q8_vs_raw_worst_diff = 0.0;
    /* Per-frame GWR distribution slots: 7(gate) + 2(comp) + 2(dest) + 4(watch_s) + 4(score4) + 2(thrash) + 4(cand) + 16*7(bio) = 137 probs, 23 items */
    const int GWR_PROBS = 137;
    const int GWR_ITEMS = 23;
    static double p_gwr_raw[ZB_REQ * 137], p_gwr_q8[ZB_REQ * 137];
    static coax_t_PqItem gwr_items[ZB_REQ * 23];

    for (int r = 0; r < ZB_REQ; r++) {
        const double *l_ref = l_ref_all[r];
        double l_q8[132], l_perm[132];
        float h_fin_q8[ZB_T * ZB_D];
        zb_forward_q8_neon_ex(gcd_q, tr_v, mf_ztr.ptr, 1280, tids[r], docs, cands, rpos, ZB_T,
                              c_watch, mf_watch.ptr, c_red, mf_red.ptr, c_spn, mf_spn.ptr,
                              l_q8, zq8_path ? h_fin_q8 : NULL);
        for (int i = 0; i < L_OUT; i++) {
            double d = fabs(l_q8[i] - l_ref[i]);
            if (d > worst_logit_diff) worst_logit_diff = d;
        }
        int base = r * L_OUT, ibase = r * ITEMS_PER_REQ;
        zb_softmax(l_ref, 4, p_ref + base); zb_softmax(l_q8, 4, p_q8 + base);
        items[ibase] = (coax_t_PqItem){.kind = COAX_QrKind_choice, .count = 4, .start = base, .gold = zb_argmax(l_ref, 4), .abstain = -1};
        for (int tk = 0; tk < ZB_T; tk++) {
            int off = 4 + tk * 7;
            zb_softmax(l_ref + off, 7, p_ref + base + off); zb_softmax(l_q8 + off, 7, p_q8 + base + off);
            items[ibase + 1 + tk] = (coax_t_PqItem){.kind = COAX_QrKind_choice, .count = 7, .start = base + off, .gold = zb_argmax(l_ref + off, 7), .abstain = -1};
        }
        int so = 4 + 7 * ZB_T;
        zb_softmax(l_ref + so,     8, p_ref + base + so);     zb_softmax(l_q8 + so,     8, p_q8 + base + so);
        zb_softmax(l_ref + so + 8, 8, p_ref + base + so + 8); zb_softmax(l_q8 + so + 8, 8, p_q8 + base + so + 8);
        items[ibase + 1 + ZB_T]     = (coax_t_PqItem){.kind = COAX_QrKind_choice, .count = 8, .start = base + so,     .gold = zb_argmax(l_ref + so, 8),     .abstain = -1};
        items[ibase + 1 + ZB_T + 1] = (coax_t_PqItem){.kind = COAX_QrKind_choice, .count = 8, .start = base + so + 8, .gold = zb_argmax(l_ref + so + 8, 8), .abstain = -1};

        if (zq8_path) {
            for (int idx = 0; idx < ZB_T * ZB_D; idx++) {
                double dh = fabs(h_zq8_all[r][idx] - h_ztr_all[r][idx]);
                if (dh > split_f64_trunk_max_diff) split_f64_trunk_max_diff = dh;
            }
            double l_gwr_split_f64[134];
            zb_eval_gwr_f64_from_h(h_ztr_all[r], x0_ztr_all[r], cands, ZB_T,
                                   c_gate, mf_gate.ptr, c_watch, mf_watch.ptr, c_red, mf_red.ptr,
                                   l_gwr_split_f64);
            for (int i = 0; i < 134; i++) {
                double dl = fabs(l_gwr_mono_all[r][i] - l_gwr_split_f64[i]);
                if (dl > split_f64_logits_max_diff) split_f64_logits_max_diff = dl;
            }

            double l_gwr_q8[134];
            zb_eval_gate_q8_from_h(h_fin_q8, cands, ZB_T, c_gate, mf_gate.ptr, l_gwr_q8);
            memcpy(l_gwr_q8 + 18, l_q8,     4 * sizeof(double));
            memcpy(l_gwr_q8 + 22, l_q8 + 4, (size_t)(7 * ZB_T) * sizeof(double));

            const double *l_raw = l_gwr_raw_all[r];
            for (int i = 0; i < 134; i++) {
                double dq = fabs(l_gwr_q8[i] - l_raw[i]);
                if (dq > split_q8_vs_raw_worst_diff) split_q8_vs_raw_worst_diff = dq;
            }
            int pb = r * GWR_PROBS, gi = r * GWR_ITEMS;
            zb_softmax(l_raw + 0,  7, p_gwr_raw + pb + 0);  zb_softmax(l_gwr_q8 + 0,  7, p_gwr_q8 + pb + 0);
            gwr_items[gi + 0] = (coax_t_PqItem){.kind = COAX_QrKind_choice, .count = 7, .start = pb + 0, .gold = zb_argmax(l_raw + 0, 7), .abstain = -1};
            zb_bernoulli2(l_raw[7],  p_gwr_raw + pb + 7);   zb_bernoulli2(l_gwr_q8[7],  p_gwr_q8 + pb + 7);
            gwr_items[gi + 1] = (coax_t_PqItem){.kind = COAX_QrKind_choice, .count = 2, .start = pb + 7, .gold = zb_argmax(p_gwr_raw + pb + 7, 2), .abstain = -1};
            zb_bernoulli2(l_raw[8],  p_gwr_raw + pb + 9);   zb_bernoulli2(l_gwr_q8[8],  p_gwr_q8 + pb + 9);
            gwr_items[gi + 2] = (coax_t_PqItem){.kind = COAX_QrKind_choice, .count = 2, .start = pb + 9, .gold = zb_argmax(p_gwr_raw + pb + 9, 2), .abstain = -1};
            zb_softmax(l_raw + 9,  4, p_gwr_raw + pb + 11); zb_softmax(l_gwr_q8 + 9,  4, p_gwr_q8 + pb + 11);
            gwr_items[gi + 3] = (coax_t_PqItem){.kind = COAX_QrKind_choice, .count = 4, .start = pb + 11, .gold = zb_argmax(l_raw + 9, 4), .abstain = -1};
            zb_softmax(l_raw + 13, 4, p_gwr_raw + pb + 15); zb_softmax(l_gwr_q8 + 13, 4, p_gwr_q8 + pb + 15);
            gwr_items[gi + 4] = (coax_t_PqItem){.kind = COAX_QrKind_choice, .count = 4, .start = pb + 15, .gold = zb_argmax(l_raw + 13, 4), .abstain = -1};
            zb_bernoulli2(l_raw[17], p_gwr_raw + pb + 19);  zb_bernoulli2(l_gwr_q8[17], p_gwr_q8 + pb + 19);
            gwr_items[gi + 5] = (coax_t_PqItem){.kind = COAX_QrKind_choice, .count = 2, .start = pb + 19, .gold = zb_argmax(p_gwr_raw + pb + 19, 2), .abstain = -1};
            zb_softmax(l_raw + 18, 4, p_gwr_raw + pb + 21); zb_softmax(l_gwr_q8 + 18, 4, p_gwr_q8 + pb + 21);
            gwr_items[gi + 6] = (coax_t_PqItem){.kind = COAX_QrKind_choice, .count = 4, .start = pb + 21, .gold = zb_argmax(l_raw + 18, 4), .abstain = -1};
            for (int tk = 0; tk < ZB_T; tk++) {
                int loff = 22 + tk * 7, poff = 25 + tk * 7;
                zb_softmax(l_raw + loff, 7, p_gwr_raw + pb + poff);
                zb_softmax(l_gwr_q8 + loff, 7, p_gwr_q8 + pb + poff);
                gwr_items[gi + 7 + tk] = (coax_t_PqItem){.kind = COAX_QrKind_choice, .count = 7, .start = pb + poff, .gold = zb_argmax(l_raw + loff, 7), .abstain = -1};
            }
        }

        /* Reorder <|cand|>_1..4 -> [cand_3, cand_4, cand_1, cand_2] and verify exact invariance */
        int64_t t_perm[ZB_T], c_perm[ZB_T];
        memcpy(t_perm, tids[r], 8 * sizeof(int64_t));
        memcpy(c_perm, cands,   8 * sizeof(int64_t));
        memcpy(t_perm + 8,  tids[r] + 12, 4 * sizeof(int64_t));
        memcpy(t_perm + 12, tids[r] + 8,  4 * sizeof(int64_t));
        memcpy(c_perm + 8,  cands + 12,   4 * sizeof(int64_t));
        memcpy(c_perm + 12, cands + 8,    4 * sizeof(int64_t));
        /* Recompute g_allow_mask for permuted cand_ids, run, then restore canonical mask */
        for (int ii = 0; ii < ZB_T; ii++)
            for (int jj = 0; jj < ZB_T; jj++) {
                g_allow_mask[0][ii][jj] = (uint8_t)fe_zealot_mask_allows(0, spec.window, docs[ii], docs[jj], c_perm[ii], c_perm[jj], rpos[ii], rpos[jj]);
                g_allow_mask[1][ii][jj] = (uint8_t)fe_zealot_mask_allows(3, spec.window, docs[ii], docs[jj], c_perm[ii], c_perm[jj], rpos[ii], rpos[jj]);
            }
        zb_forward_q8_neon(gcd_q, tr_v, mf_ztr.ptr, 1280, t_perm, docs, c_perm, rpos, ZB_T, c_watch, mf_watch.ptr, c_red, mf_red.ptr, c_spn, mf_spn.ptr, l_perm);
        for (int ii = 0; ii < ZB_T; ii++)
            for (int jj = 0; jj < ZB_T; jj++) {
                g_allow_mask[0][ii][jj] = (uint8_t)fe_zealot_mask_allows(0, spec.window, docs[ii], docs[jj], cands[ii], cands[jj], rpos[ii], rpos[jj]);
                g_allow_mask[1][ii][jj] = (uint8_t)fe_zealot_mask_allows(3, spec.window, docs[ii], docs[jj], cands[ii], cands[jj], rpos[ii], rpos[jj]);
            }
        int perm_ok = 1;
        for (int c = 0; c < 4; c++) if (fabs(l_q8[c] - l_perm[c]) > 1e-6) perm_ok = 0;
        for (int i = 4; i < 4 + 8 * 7; i++) if (l_q8[i] != l_perm[i]) perm_ok = 0;
        for (int i = 0; i < 16; i++) if (l_q8[so + i] != l_perm[so + i]) perm_ok = 0;
        if (perm_ok) det_pass++;
    }
    double replay_det = (double)det_pass / (double)ZB_REQ;
    coax_t_QzCard card = qz_card(
        (coax_t_QzBound){.kl = 0.001, .agreement = 0.95},
        (coax_v_t_PqItem){items, ZB_REQ * ITEMS_PER_REQ},
        (coax_v_f64){p_ref, ZB_REQ * L_OUT},
        (coax_v_f64){p_q8,  ZB_REQ * L_OUT},
        (int64_t)(mf_ztr.size + mf_watch.size + mf_red.size + mf_spn.size)
    );
    coax_t_QzCard gwr_card = {0};
    if (zq8_path) {
        gwr_card = qz_card(
            (coax_t_QzBound){.kl = 0.001, .agreement = 0.95},
            (coax_v_t_PqItem){gwr_items, ZB_REQ * GWR_ITEMS},
            (coax_v_f64){p_gwr_raw, ZB_REQ * GWR_PROBS},
            (coax_v_f64){p_gwr_q8,  ZB_REQ * GWR_PROBS},
            (int64_t)(mf_ztr.size + mf_gate.size + mf_watch.size + mf_red.size)
        );
    }

    /* Shut down parity worker pool and release monolithic ZQ8V0001 mmap before timing so only ZTR1 + 3 ZCT1 occupy SLC! */
    zb_shutdown_pool();
    if (zq8_path) {
        zb_munmap_file(&mf_zq8);
    }
    (void)posix_madvise((void *)mf_ztr.ptr, mf_ztr.size, POSIX_MADV_WILLNEED);
    zb_ensure_pool();

    /* 2. Warm-up + 4x50 block-interleaved (ctl 1280 -> cand 640 -> ctl 1280 -> cand 640) 200-run latency measurements */
    double z_sink[244];
    int64_t ns_1280[ZB_MAXRUNS], ns_640[ZB_MAXRUNS];
    int idx_1280 = 0, idx_640 = 0;
    const int n_blocks = 4;
    const int blk_len = runs / n_blocks;
    const int rem_len = runs - blk_len * (n_blocks - 1);
    for (int blk = 0; blk < n_blocks; blk++) {
        int cur_n = (blk == n_blocks - 1) ? rem_len : blk_len;
        for (int w = 0; w < 32; w++)
            zb_forward_q8_neon(gcd_q, tr_v, mf_ztr.ptr, 1280, tids[w % ZB_REQ], docs, cands, rpos, ZB_T, c_watch, mf_watch.ptr, c_red, mf_red.ptr, c_spn, mf_spn.ptr, z_sink);
        for (int i = 0; i < cur_n; i++) {
            int r = idx_1280 % ZB_REQ;
            int64_t a0 = zb_now_ns();
            zb_forward_q8_neon(gcd_q, tr_v, mf_ztr.ptr, 1280, tids[r], docs, cands, rpos, ZB_T, c_watch, mf_watch.ptr, c_red, mf_red.ptr, c_spn, mf_spn.ptr, z_sink);
            ns_1280[idx_1280++] = zb_now_ns() - a0;
        }
        for (int w = 0; w < 32; w++)
            zb_forward_q8_neon(gcd_q, tr_v, mf_ztr.ptr, 640, tids[w % ZB_REQ], docs, cands, rpos, ZB_T, c_watch, mf_watch.ptr, c_red, mf_red.ptr, c_spn, mf_spn.ptr, z_sink);
        for (int i = 0; i < cur_n; i++) {
            int r = idx_640 % ZB_REQ;
            int64_t b0 = zb_now_ns();
            zb_forward_q8_neon(gcd_q, tr_v, mf_ztr.ptr, 640, tids[r], docs, cands, rpos, ZB_T, c_watch, mf_watch.ptr, c_red, mf_red.ptr, c_spn, mf_spn.ptr, z_sink);
            ns_640[idx_640++] = zb_now_ns() - b0;
        }
    }

    /* 3. Domain-shifted adaptation benchmark: head-only vs r=8 Null(U) LoRA vs full-trunk */
    zb_shutdown_pool();
    coax_t_ZcAdaptationBenchReceipt adapt = zc_benchmark_lora_vs_head_vs_full(24, 1.5);

    int64_t p99_1280 = fe_rank((coax_v_s64){ns_1280, runs}, 99);
    int64_t p99_640  = fe_rank((coax_v_s64){ns_640,  runs}, 99);
    int64_t p50_1280 = fe_rank((coax_v_s64){ns_1280, runs}, 50);
    int64_t p50_640  = fe_rank((coax_v_s64){ns_640,  runs}, 50);

    uint8_t tr_hex[65] = {0}, bpe_hex[65] = {0}, zq8_hex[65] = {0};
    (void)zc_bytes32_to_hex64(a_tr,  (coax_v_u8){tr_hex,  64});
    (void)zc_bytes32_to_hex64(a_bpe, (coax_v_u8){bpe_hex, 64});
    if (zq8_path) {
        coax_a32_u8 a_zq8;
        memcpy(a_zq8.e, zq8_sha32, 32);
        (void)zc_bytes32_to_hex64(a_zq8, (coax_v_u8){zq8_hex, 64});
    }

    int split_ok = !zq8_path || (
        split_f64_trunk_max_diff == 0.0 &&
        split_f64_logits_max_diff == 0.0 &&
        gwr_card.promoted && gwr_card.kl <= 0.001 &&
        active8_admitted == 8
    );

    int all_ok = split_ok && card.promoted && card.kl <= 0.001 && replay_det == 1.0 &&
                 p99_1280 < 2500000LL && p99_640 < 1100000LL &&
                 mf_sel.size <= 8388608u && mf_spn.size <= 8388608u &&
                 adapt.status == COAX_ZcStatus_ok && adapt.lora_benign_drift_frob == 0.0;

    FILE *o = fopen(receipt_path, "w");
    if (!o) { perror("fopen receipt"); return 2; }
    fprintf(o, "{\n");
    fprintf(o, "  \"schema\": \"psionic.zealot.cartridge-bench-receipt.v1\",\n");
    fprintf(o, "  \"issue\": \"OpenAgentsInc/psionic#1296\",\n");
    fprintf(o, "  \"engine\": \"zealot-q8-simd-v1 (ARM64 NEON i8mm vmmlaq_s32 + vdotq_s32 + 12-worker non-blocking i8mm tile-DAG)\",\n");
    fprintf(o, "  \"machine\": \"%s\",\n", machine);
    fprintf(o, "  \"commit\": \"%s\",\n", commit);
    if (zq8_path) {
        fprintf(o, "  \"checkpoint_provenance\": \"trained-zealot-gate-96m-q8-v1 (ZQ8V0001 sha256=%s split via #authority zc_split_monolithic_q8 into ZTR1 + Gate/Watchdog/Redact ZCT1)\",\n",
                (const char *)zq8_hex);
        fprintf(o, "  \"source_monolithic_zq8\": {\"magic\": \"ZQ8V0001\", \"bytes_on_disk\": %zu, \"sha256\": \"%s\", \"bpe_zbpe_bytes\": %zu, \"bpe_sha256\": \"%s\"},\n",
                zq8_bytes_on_disk, (const char *)zq8_hex, zbpe_bytes_on_disk, (const char *)bpe_hex);
        fprintf(o, "  \"mounted_active8_v34c\": {\"admitted_cartridges\": %d, \"expected\": 8, \"lora_layers\": \"L4..L14 (22 slices, r=16)\"},\n",
                active8_admitted);
        fprintf(o, "  \"monolithic_vs_split_parity\": {\"f64_trunk_max_abs_diff\": %.17g, \"f64_logits_max_abs_diff\": %.17g, \"q8_simd_vs_raw_f32_heads_card\": {\"items\": %lld, \"agreement\": %.6f, \"agreement_low\": %.6f, \"kl\": %.9g, \"kl_high\": %.9g, \"kl_bound\": 0.001, \"worst_logit_diff\": %.9g, \"promoted\": %s}},\n",
                split_f64_trunk_max_diff, split_f64_logits_max_diff,
                (long long)gwr_card.items, gwr_card.agreement, gwr_card.agreement_low,
                gwr_card.kl, gwr_card.kl_high, split_q8_vs_raw_worst_diff, gwr_card.promoted ? "true" : "false");
    } else {
        fprintf(o, "  \"checkpoint_provenance\": \"deterministic-synthetic-untrained-ztr1-zct1\",\n");
    }
    fprintf(o, "  \"trunk_ztr1\": {\"magic\": \"ZTR1\", \"mmap_shared_readonly\": true, \"bytes_on_disk\": %zu, \"sha256\": \"%s\", \"matformer_extra_disk_bytes\": 0},\n",
            mf_ztr.size, (const char *)tr_hex);
    fprintf(o, "  \"cartridges_zct1\": [\n");
    if (zq8_path) {
        fprintf(o, "    {\"id\": \"oa.zealot.gate.v1\", \"head_kind\": \"fixed_cls\", \"bytes_on_disk\": %zu, \"detached_from_zq8\": true},\n", mf_gate.size);
    }
    fprintf(o, "    {\"id\": \"oa.zealot.gate-watchdog.v1\", \"head_kind\": \"cand_noul_score4_choice\", \"bytes_on_disk\": %zu, \"mounted_in_3stack\": true},\n", mf_watch.size);
    fprintf(o, "    {\"id\": \"oa.zealot.redact-bio.v1\", \"head_kind\": \"token_bio_7\", \"bytes_on_disk\": %zu, \"mounted_in_3stack\": true},\n", mf_red.size);
    fprintf(o, "    {\"id\": \"oa.zealot.span-pointer.v1\", \"head_kind\": \"bilinear_line_span\", \"bytes_on_disk\": %zu, \"mounted_in_3stack\": true},\n", mf_spn.size);
    fprintf(o, "    {\"id\": \"oa.zealot.select-splade.v1\", \"head_kind\": \"matryoshka_128_splade\", \"bytes_on_disk\": %zu, \"mounted_in_3stack\": false}\n", mf_sel.size);
    fprintf(o, "  ],\n");
    fprintf(o, "  \"workload\": {\"tokens\": %d, \"state_tokens\": 8, \"candidates\": 4, \"tokens_per_cand\": 2, \"mounted_cartridges\": 3, \"requests_card\": %d, \"warm_runs\": %d},\n",
            ZB_T, ZB_REQ, runs);
    fprintf(o, "  \"quality_card\": {\"items\": %lld, \"agreement\": %.6f, \"agreement_low\": %.6f, \"kl\": %.9g, \"kl_high\": %.9g, \"kl_bound\": 0.001, \"worst_logit_diff\": %.9g, \"promoted\": %s},\n",
            (long long)card.items, card.agreement, card.agreement_low, card.kl, card.kl_high, worst_logit_diff, card.promoted ? "true" : "false");
    fprintf(o, "  \"replay_determinism\": %.1f,\n", replay_det);
    zb_summary(o, "warm_full_dff_1280",      ns_1280, runs, 2500000LL);
    zb_summary(o, "warm_matformer_mg_640",   ns_640,  runs, 1100000LL);
    fprintf(o, "  \"adaptation_benchmark\": {\"steps\": %lld, \"train_examples\": %lld, \"eval_examples\": %lld, \"head_only_cls_acc\": %.4f, \"lora_r8_cls_acc\": %.4f, \"full_trunk_cls_acc\": %.4f, \"head_only_span_acc\": %.4f, \"lora_r8_span_acc\": %.4f, \"full_trunk_span_acc\": %.4f, \"gap_closed_cls\": %.4f, \"lora_benign_drift_frob\": %.4g, \"full_trunk_benign_drift_frob\": %.4f},\n",
            (long long)adapt.steps, (long long)adapt.train_examples, (long long)adapt.eval_examples,
            adapt.head_only_cls_acc, adapt.lora_r8_cls_acc, adapt.full_trunk_cls_acc,
            adapt.head_only_span_acc, adapt.lora_r8_span_acc, adapt.full_trunk_span_acc,
            adapt.gap_closed_cls, adapt.lora_benign_drift_frob, adapt.full_trunk_benign_drift_frob);
    fprintf(o, "  \"gate_verdict\": \"%s\"\n}\n", all_ok ? "met" : "missed");
    fclose(o);

    if (zq8_path) {
        printf("ZQ8V0001 (%s) -> ZTR1 mmap %.2f MB (%s) | f64 trunk_diff=%.17g logit_diff=%.17g | GWR q8_simd vs raw f32 %s (KL=%.6g <= 0.001, agree=%.4f) | active8=%d/8 | 3-stack card %s (KL=%.6g, agree=%.4f) | replay_det=%.1f | d_ff=1280 P50=%.3f ms P99=%.3f ms (<2.5ms) | m_g=640 P50=%.3f ms P99=%.3f ms (<1.1ms) | verdict=%s\n",
               (const char *)zq8_hex, mf_ztr.size / 1e6, (const char *)tr_hex,
               split_f64_trunk_max_diff, split_f64_logits_max_diff,
               gwr_card.promoted ? "PROMOTED" : "FAILED", gwr_card.kl, gwr_card.agreement,
               active8_admitted,
               card.promoted ? "PROMOTED" : "FAILED", card.kl, card.agreement, replay_det,
               p50_1280 / 1e6, p99_1280 / 1e6, p50_640 / 1e6, p99_640 / 1e6,
               all_ok ? "MET" : "MISSED");
    } else {
        printf("ZTR1 mmap %.2f MB + 3 ZCT1 cartridges (%.1f KB, %.1f KB, %.2f MB; Select %.2f MB) | card %s (KL=%.6g <= 0.001, agree=%.4f) | replay_det=%.1f | d_ff=1280 P50=%.3f ms P99=%.3f ms (<2.5ms) | m_g=640 P50=%.3f ms P99=%.3f ms (<1.1ms) | LoRA r=8 acc=%.2f vs head=%.2f full=%.2f (drift=%.1g) | verdict=%s\n",
               mf_ztr.size / 1e6, mf_watch.size / 1e3, mf_red.size / 1e3, mf_spn.size / 1e6, mf_sel.size / 1e6,
               card.promoted ? "PROMOTED" : "FAILED", card.kl, card.agreement, replay_det,
               p50_1280 / 1e6, p99_1280 / 1e6, p50_640 / 1e6, p99_640 / 1e6,
               adapt.lora_r8_cls_acc, adapt.head_only_cls_acc, adapt.full_trunk_cls_acc, adapt.lora_benign_drift_frob,
               all_ok ? "MET" : "MISSED");
    }

    zb_shutdown_pool();
    zb_munmap_file(&mf_spn);
    zb_munmap_file(&mf_sel);
    zb_munmap_file(&mf_red);
    zb_munmap_file(&mf_watch);
    if (zq8_path) {
        zb_munmap_file(&mf_gate);
        zb_munmap_file(&mf_zq8);
    }
    zb_munmap_file(&mf_ztr);
    return all_ok ? 0 : 1;
}
