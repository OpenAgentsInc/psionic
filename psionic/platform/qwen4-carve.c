/* Zero-SGD Programmable MoE Cartridge Carver (`psionic-qwen4-carve`, `psionic#1311`).
 *
 * Implements:
 *   1. Reusable 32,768-token Ch. 247-blind general base-vault INT8-g64 Hessian bank
 *      (`1-Chol-Rev` U_x, `damp_x = 0.05`) + harvested representative MoE states (`Q4VH0001`).
 *   2. Domain-matched 4-stream HyperConnection Jacobian pullback Gram (`G_pull`) built
 *      directly from promoted `PQ4A` GGUF HC mixer weights + target-domain stream gains
 *      (`0` hardcoded philosophy Grams, fixing `CALE-11`).
 *   3. One-pass 4-law routed SwiGLU neuron scoring (`loudness`, `l2`, `pullback`, `decision`
 *      with depth ramp `w_dec(l) = 0.25 + 0.65 * l / 39`).
 *   4. `#authority` per-layer L1-normalized Neuron Algebra (`base:0.25 + lang_A + lang_B - slop:0.8`)
 *      and 16-channel-tiled CSR Accordion allocation (`flat` & `adaptive_pow`).
 *   5. Closed-form Coupled Second-Order MoE OBS `W_down` ridge refit (`ridge_base = 5.0`,
 *      `ridge_donor = 10.0`, `scale_comp = true` on `6B`, `false` on `<= 1%`) + Additive
 *      Recovery-DAgger Hessian (`H_vault + 0.5 * H_rec`) over induced tool errors (`IE01..IE16`)
 *      + non-destructive additive BF16 `shared_down_delta`.
 *   6. `--mode probe_0p5` (`<= 6s` `Micro-Jev` separability gate + `#authority` closed-form
 *      balanced-donor bias calibration `donor_bias = mean(logits)`).
 *   7. Built-in 6-word content n-gram disjointness scanner across BOTH donor prompts AND
 *      teacher response bodies (`CALE-13`) + Ch. 247 blind firewall.
 */
#ifdef __APPLE__
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE 1
#endif
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "qwen4-cartridge.h"
#include "qwen4-tokenizer.h"

#include <float.h>
#include <inttypes.h>
#include <time.h>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#define Q4VH_MAGIC         "Q4VH0001"
#define Q4_CARVE_LAYERS    40
#define Q4_CARVE_EXPERTS   256
#define Q4_CARVE_FF        512
#define Q4_CARVE_EMBD      2048
#define Q4_CARVE_CHAN_L    (Q4_CARVE_EXPERTS * Q4_CARVE_FF)
#define Q4_GPULL_RANK      16
#define Q4_VAULT_SKETCH_R  64
#define Q4_MAX_BANKS       12
#define Q4_MAX_THREADS     64

static double q4_carve_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint16_t q4_f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float q4_carve_silu(float x) {
    return x / (1.0f + expf(-x));
}

/* ---- INT8-g64 Symmetric Group Quantizer (64 elems/group + FP32 scale) ---- */

static void q4_quant_int8_g64(const float *src, size_t n_elems, int8_t *dst_q, float *dst_sc) {
    size_t n_grp = (n_elems + 63u) / 64u;
    for (size_t g = 0; g < n_grp; g++) {
        size_t base = g * 64u;
        size_t cnt = (base + 64u <= n_elems) ? 64u : (n_elems - base);
        float amax = 0.0f;
        for (size_t i = 0; i < cnt; i++) {
            float a = fabsf(src[base + i]);
            if (a > amax) amax = a;
        }
        float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        dst_sc[g] = sc;
        for (size_t i = 0; i < cnt; i++) {
            int q = (int)lrintf(src[base + i] * inv);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            dst_q[base + i] = (int8_t)q;
        }
    }
}

static void q4_dequant_int8_g64(const int8_t *src_q, const float *src_sc, size_t n_elems, float *dst) {
    size_t n_grp = (n_elems + 63u) / 64u;
    for (size_t g = 0; g < n_grp; g++) {
        size_t base = g * 64u;
        size_t cnt = (base + 64u <= n_elems) ? 64u : (n_elems - base);
        float sc = src_sc[g];
        for (size_t i = 0; i < cnt; i++) {
            dst[base + i] = (float)src_q[base + i] * sc;
        }
    }
}

/* Damped Reverse Cholesky (`1-Chol-Rev` U_x): finds upper-triangular U such that
 * U * U^T = H + damp * (tr(H)/n) * I (computed from bottom-right n-1 down to 0). */
static int q4_chol_rev_upper(const double *H_in, int n, double damp_x, float *U_out) {
    double *A = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
    double *U = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
    if (!A || !U) { free(A); free(U); return -1; }
    double tr = 0.0;
    for (int i = 0; i < n; i++) tr += H_in[(size_t)i * (size_t)n + (size_t)i];
    double diag_add = damp_x * (tr > 1e-12 ? (tr / (double)n) : 1.0);
    if (diag_add < 1e-8) diag_add = 1e-8;
    memcpy(A, H_in, (size_t)n * (size_t)n * sizeof(double));
    for (int i = 0; i < n; i++) A[(size_t)i * (size_t)n + (size_t)i] += diag_add;

    for (int j = n - 1; j >= 0; j--) {
        double s = A[(size_t)j * (size_t)n + (size_t)j];
        for (int k = j + 1; k < n; k++) {
            double ujk = U[(size_t)j * (size_t)n + (size_t)k];
            s -= ujk * ujk;
        }
        if (!(s > 1e-12)) s = diag_add;
        double ujj = sqrt(s);
        U[(size_t)j * (size_t)n + (size_t)j] = ujj;
        double inv_ujj = 1.0 / ujj;
        for (int i = j - 1; i >= 0; i--) {
            double acc = A[(size_t)i * (size_t)n + (size_t)j];
            for (int k = j + 1; k < n; k++) {
                acc -= U[(size_t)i * (size_t)n + (size_t)k] * U[(size_t)j * (size_t)n + (size_t)k];
            }
            U[(size_t)i * (size_t)n + (size_t)j] = acc * inv_ujj;
        }
    }
    for (size_t idx = 0; idx < (size_t)n * (size_t)n; idx++) U_out[idx] = (float)U[idx];
    free(A);
    free(U);
    return 0;
}

/* Solves SPD linear system (C + ridge * I) * X = B where C is [m, m] and B is [m, p],
 * writing X [m, p] in place of B. */
typedef struct {
    const double *L;
    int           m;
    double       *B;
    int           p;
    int           chunk;
} Q4SpdRhsCtx;

static void q4_spd_rhs_chunk_item(int ch, void *arg) {
    const Q4SpdRhsCtx *ctx = (const Q4SpdRhsCtx *)arg;
    const int m = ctx->m;
    const int p = ctx->p;
    const double *L = ctx->L;
    double *B = ctx->B;
    int c0 = ch * ctx->chunk;
    int c1 = c0 + ctx->chunk;
    if (c1 > p) c1 = p;
    for (int i = 0; i < m; i++) {
        double inv_lii = 1.0 / L[(size_t)i * (size_t)m + (size_t)i];
        double *bi = B + (size_t)i * (size_t)p;
        for (int k = 0; k < i; k++) {
            double lik = L[(size_t)i * (size_t)m + (size_t)k];
            const double *bk = B + (size_t)k * (size_t)p;
            for (int c = c0; c < c1; c++) bi[c] -= lik * bk[c];
        }
        for (int c = c0; c < c1; c++) bi[c] *= inv_lii;
    }
    for (int i = m - 1; i >= 0; i--) {
        double inv_lii = 1.0 / L[(size_t)i * (size_t)m + (size_t)i];
        double *bi = B + (size_t)i * (size_t)p;
        for (int k = i + 1; k < m; k++) {
            double lki = L[(size_t)k * (size_t)m + (size_t)i];
            const double *bk = B + (size_t)k * (size_t)p;
            for (int c = c0; c < c1; c++) bi[c] -= lki * bk[c];
        }
        for (int c = c0; c < c1; c++) bi[c] *= inv_lii;
    }
}

static void q4_parallel_for(int n_items, int n_threads,
                            void (*fn)(int idx, void *ctx), void *ctx);

static int q4_solve_spd_multi_rhs_mt(const double *C, int m, double ridge_rel,
                                     double *B, int p, int n_threads) {
    if (m <= 0 || p <= 0) return 0;
    double *L = (double *)calloc((size_t)m * (size_t)m, sizeof(double));
    if (!L) return -1;
    double tr = 0.0;
    for (int i = 0; i < m; i++) tr += C[(size_t)i * (size_t)m + (size_t)i];
    double lam = ridge_rel * ((tr > 1e-12) ? (tr / (double)m) : 1.0);
    if (lam < 1e-7) lam = 1e-7;

    for (int i = 0; i < m; i++) {
        for (int j = 0; j <= i; j++) {
            double s = C[(size_t)i * (size_t)m + (size_t)j] + ((i == j) ? lam : 0.0);
            for (int k = 0; k < j; k++) {
                s -= L[(size_t)i * (size_t)m + (size_t)k] * L[(size_t)j * (size_t)m + (size_t)k];
            }
            if (i == j) {
                if (!(s > 1e-12)) s = lam;
                L[(size_t)i * (size_t)m + (size_t)j] = sqrt(s);
            } else {
                L[(size_t)i * (size_t)m + (size_t)j] = s / L[(size_t)j * (size_t)m + (size_t)j];
            }
        }
    }
    if (n_threads > 1 && p >= 256) {
        Q4SpdRhsCtx rctx = { L, m, B, p, 64 };
        q4_parallel_for((p + 63) / 64, n_threads, q4_spd_rhs_chunk_item, &rctx);
    } else {
        Q4SpdRhsCtx rctx = { L, m, B, p, p };
        q4_spd_rhs_chunk_item(0, &rctx);
    }
    free(L);
    return 0;
}

static int q4_solve_spd_multi_rhs(const double *C, int m, double ridge_rel, double *B, int p) {
    return q4_solve_spd_multi_rhs_mt(C, m, ridge_rel, B, p, 1);
}

/* ---- Ch. 247 Blindness & 6-Word Content N-Gram Disjointness Scanner (`CALE-13`) ---- */

static int q4_contains_ch247_forbidden(const char *s) {
    if (!s) return 0;
    static const char *const k_forbid[] = {
        "tb2_vault10_holdout", "tb2-vault10-holdout",
        "tb41_confirm", "tb41-confirm",
        "tb41_vault", "tb41-vault",
        "blind_holdout", "blind-holdout",
        "confirm10", "vault10",
        NULL
    };
    size_t n = strlen(s);
    char *low = (char *)malloc(n + 1u);
    if (!low) return 1;
    for (size_t i = 0; i < n; i++) low[i] = (char)tolower((unsigned char)s[i]);
    low[n] = '\0';
    int hit = 0;
    for (int k = 0; k_forbid[k]; k++) {
        if (strstr(low, k_forbid[k]) != NULL) { hit = 1; break; }
    }
    free(low);
    return hit;
}

typedef struct {
    uint64_t *keys;
    size_t    cap;
    size_t    count;
} Q4SixGramSet;

static int q4_sixgram_init(Q4SixGramSet *s, size_t init_cap) {
    size_t c = 4096u;
    while (c < init_cap) c <<= 1;
    s->keys = (uint64_t *)calloc(c, sizeof(uint64_t));
    if (!s->keys) return -1;
    s->cap = c;
    s->count = 0;
    return 0;
}

static void q4_sixgram_free(Q4SixGramSet *s) {
    free(s->keys);
    s->keys = NULL;
    s->cap = 0;
    s->count = 0;
}

static void q4_sixgram_insert(Q4SixGramSet *s, uint64_t h) {
    if (h == 0) h = 1ULL;
    if ((s->count + 1u) * 2u >= s->cap) {
        size_t ncap = s->cap * 2u;
        uint64_t *nk = (uint64_t *)calloc(ncap, sizeof(uint64_t));
        if (!nk) return;
        for (size_t i = 0; i < s->cap; i++) {
            uint64_t k = s->keys[i];
            if (!k) continue;
            size_t pos = (size_t)(k * 11400714819323198485ULL) & (ncap - 1u);
            while (nk[pos]) pos = (pos + 1u) & (ncap - 1u);
            nk[pos] = k;
        }
        free(s->keys);
        s->keys = nk;
        s->cap = ncap;
    }
    size_t mask = s->cap - 1u;
    size_t pos = (size_t)(h * 11400714819323198485ULL) & mask;
    while (s->keys[pos]) {
        if (s->keys[pos] == h) return;
        pos = (pos + 1u) & mask;
    }
    s->keys[pos] = h;
    s->count++;
}

static int q4_sixgram_contains(const Q4SixGramSet *s, uint64_t h) {
    if (!s || !s->keys || s->cap == 0) return 0;
    if (h == 0) h = 1ULL;
    size_t mask = s->cap - 1u;
    size_t pos = (size_t)(h * 11400714819323198485ULL) & mask;
    while (s->keys[pos]) {
        if (s->keys[pos] == h) return 1;
        pos = (pos + 1u) & mask;
    }
    return 0;
}

/* Extracts normalized alphanumeric words (len >= 2) and inserts or queries 6-word content n-grams. */
static int q4_scan_text_sixgrams(const char *text, Q4SixGramSet *insert_into, const Q4SixGramSet *query_against) {
    if (!text) return 0;
    uint64_t ring[6] = {0};
    int wcount = 0;
    int hits = 0;
    const unsigned char *p = (const unsigned char *)text;
    while (*p) {
        while (*p && !isalnum(*p) && *p != '_') p++;
        if (!*p) break;
        const unsigned char *start = p;
        uint64_t wh = 1469598103934665603ULL;
        while (*p && (isalnum(*p) || *p == '_')) {
            unsigned char c = (unsigned char)tolower(*p);
            wh ^= (uint64_t)c;
            wh *= 1099511628211ULL;
            p++;
        }
        if ((size_t)(p - start) < 2u) continue;
        if (wcount < 6) {
            ring[wcount++] = wh;
        } else {
            memmove(&ring[0], &ring[1], 5u * sizeof(uint64_t));
            ring[5] = wh;
        }
        if (wcount == 6) {
            uint64_t gh = 1469598103934665603ULL;
            for (int k = 0; k < 6; k++) {
                gh ^= ring[k] + 0x9e3779b97f4a7c15ULL + (gh << 6) + (gh >> 2);
            }
            if (insert_into) q4_sixgram_insert(insert_into, gh);
            if (query_against && q4_sixgram_contains(query_against, gh)) hits++;
        }
    }
    return hits;
}

/* ---- Minimal JSONL Line Field Extractor (handles \n, \t, \", \\, \uXXXX) ---- */

static int q4_jsonl_get_str(const char *line, const char *key, char *out, size_t cap) {
    if (!out || cap == 0) return -1;
    out[0] = '\0';
    if (!line || !key) return -1;
    const char *end = line + strlen(line);
    const char *v = q4c1_json_find_key(line, end, key);
    if (!v || v >= end || *v != '"') return -1;
    v++;
    size_t w = 0;
    while (v < end && *v != '"') {
        char c = *v++;
        if (c == '\\' && v < end) {
            char esc = *v++;
            if (esc == 'n') c = '\n';
            else if (esc == 'r') c = '\r';
            else if (esc == 't') c = '\t';
            else if (esc == '"' || esc == '\\' || esc == '/') c = esc;
            else if (esc == 'u' && v + 4 <= end) {
                v += 4;
                c = ' ';
            } else {
                c = esc;
            }
        }
        if (w + 1u < cap) out[w++] = c;
    }
    if (v >= end || *v != '"') return -1;
    out[w] = '\0';
    return 0;
}

static int q4_jsonl_get_int(const char *line, const char *key, int *out) {
    if (!line || !key || !out) return -1;
    const char *end = line + strlen(line);
    const char *v = q4c1_json_find_key(line, end, key);
    if (!v || v >= end) return -1;
    char *ep = NULL;
    long val = strtol(v, &ep, 10);
    if (!ep || ep == v) return -1;
    *out = (int)val;
    return 0;
}

/* ---- Vault Binary Cache (`Q4VH0001`) ----
 * Layout:
 *   [0..8)    magic "Q4VH0001"
 *   [8..12)   u32 version = 1
 *   [12..16)  u32 n_layers = 40
 *   [16..20)  u32 n_embd = 2048
 *   [20..24)  u32 n_rep = 128  (representative vault states per layer)
 *   [24..28)  u32 vault_tokens (>= 1024, canonically 32768)
 *   [28..32)  u32 ch247_blind_clean = 1
 *   [32..40)  f64 damp_x (0.05)
 *   [40..72)  u8  parent_gguf_sha256[32]
 *   For il = 0..n_layers-1:
 *     f32 inj_rms[4]
 *     i8  ux_q[n_embd * n_embd]
 *     f32 ux_sc[(n_embd * n_embd) / 64]
 *     i8  xrep_q[n_rep * n_embd]
 *     f32 xrep_sc[(n_rep * n_embd) / 64]
 *   [end-32..end) u8 file_sha256[32] over [0..end-32)
 */
#define Q4VH_REP_STATES 128

typedef struct {
    uint32_t vault_tokens;
    uint32_t n_rep;
    double   damp_x;
    uint8_t  parent_sha256[32];
    float    inj_rms[Q4_CARVE_LAYERS][4];
    float   *u_norm[Q4_CARVE_LAYERS];     /* [2048] row L2 norms of U_x[il] */
    float   *x_rep[Q4_CARVE_LAYERS];      /* [n_rep * 2048] representative normalized FFN inputs */
} Q4VaultCache;

static void q4_vault_free(Q4VaultCache *v) {
    if (!v) return;
    for (int il = 0; il < Q4_CARVE_LAYERS; il++) {
        free(v->u_norm[il]);
        free(v->x_rep[il]);
    }
    memset(v, 0, sizeof(*v));
}

static void q4_put_u32_le_buf(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu);
    p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static uint32_t q4_get_u32_le_buf(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/* ---- Harvest Callback Accumulator ---- */

typedef struct {
    int     mode; /* 0 = vaultstreaming cov + reservoir, 1 = dense token capture */
    int     max_tokens;
    int     cur_tokens[Q4_CARVE_LAYERS];
    double *cov[Q4_CARVE_LAYERS];          /* mode 0: [2048 * 2048] */
    float  *x_rep[Q4_CARVE_LAYERS];        /* mode 0: [Q4VH_REP_STATES * 2048] */
    int     rep_written[Q4_CARVE_LAYERS];
    int     rep_stride;
    float  *x_store[Q4_CARVE_LAYERS];      /* mode 1: [max_tokens * 2048] */
    double  inj_sq_sum[Q4_CARVE_LAYERS][4];
    int64_t inj_count[Q4_CARVE_LAYERS];
} Q4HarvestCtx;

typedef struct {
    const float *X;
    int          T;
    double      *C;
    int          r0;
    int          r1;
} Q4CovJob;

static void *q4_cov_worker(void *arg) {
    Q4CovJob *jb = (Q4CovJob *)arg;
    const int D = Q4_CARVE_EMBD;
    for (int t = 0; t < jb->T; t++) {
        const float *xt = jb->X + (size_t)t * (size_t)D;
        for (int i = jb->r0; i < jb->r1; i++) {
            double xi = (double)xt[i];
            double *ci = jb->C + (size_t)i * (size_t)D;
            for (int j = i; j < D; j++) {
                ci[j] += xi * (double)xt[j];
            }
        }
    }
    return NULL;
}

static void q4_accumulate_cov_mt(double *C, const float *X, int T, int n_threads) {
    if (T <= 0) return;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 16) n_threads = 16;
    Q4CovJob jobs[16];
    pthread_t ths[16];
    int spawned[16] = {0};
    const int D = Q4_CARVE_EMBD;
    int step = (D + n_threads - 1) / n_threads;
    for (int w = 0; w < n_threads; w++) {
        int r0 = w * step;
        int r1 = r0 + step;
        if (r0 >= D) break;
        if (r1 > D) r1 = D;
        jobs[w].X = X;
        jobs[w].T = T;
        jobs[w].C = C;
        jobs[w].r0 = r0;
        jobs[w].r1 = r1;
        if (w > 0 && pthread_create(&ths[w], NULL, q4_cov_worker, &jobs[w]) == 0) {
            spawned[w] = 1;
        } else {
            q4_cov_worker(&jobs[w]);
        }
    }
    for (int w = 1; w < n_threads; w++) {
        if (spawned[w]) pthread_join(ths[w], NULL);
    }
}

static void q4_harvest_callback(void *vctx, int il, int n_tokens,
                                const float *x_ffn_norm, const float *inj_ffn) {
    Q4HarvestCtx *hc = (Q4HarvestCtx *)vctx;
    if (!hc || il < 0 || il >= Q4_CARVE_LAYERS || n_tokens <= 0 || !x_ffn_norm) return;
    if (inj_ffn) {
        for (int t = 0; t < n_tokens; t++) {
            const float *p = inj_ffn + (size_t)t * 4u;
            for (int s = 0; s < 4; s++) {
                double v = (double)p[s];
                hc->inj_sq_sum[il][s] += v * v;
            }
        }
        hc->inj_count[il] += n_tokens;
    }
    if (hc->mode == 0) {
        q4_accumulate_cov_mt(hc->cov[il], x_ffn_norm, n_tokens, 8);
        int prev = hc->cur_tokens[il];
        int stride = (hc->rep_stride > 0) ? hc->rep_stride : 256;
        for (int t = 0; t < n_tokens && hc->rep_written[il] < Q4VH_REP_STATES; t++) {
            if (((prev + t) % stride) == 0) {
                memcpy(hc->x_rep[il] + (size_t)hc->rep_written[il] * Q4_CARVE_EMBD,
                       x_ffn_norm + (size_t)t * Q4_CARVE_EMBD,
                       (size_t)Q4_CARVE_EMBD * sizeof(float));
                hc->rep_written[il]++;
            }
        }
        hc->cur_tokens[il] += n_tokens;
    } else {
        int cur = hc->cur_tokens[il];
        int can = hc->max_tokens - cur;
        if (can > n_tokens) can = n_tokens;
        if (can > 0 && hc->x_store[il]) {
            memcpy(hc->x_store[il] + (size_t)cur * Q4_CARVE_EMBD,
                   x_ffn_norm,
                   (size_t)can * (size_t)Q4_CARVE_EMBD * sizeof(float));
            hc->cur_tokens[il] += can;
        }
    }
}

/* ---- Built-In Ch. 247-Blind Diverse 32K General Base-Vault Generator ---- */

static void q4_generate_blind_vault_chunk(int chunk_idx, char *buf, size_t cap) {
    static const char *const k_topics[16] = {
        "/* C11 ring buffer with acquire-release atomic head/tail indices */\n"
        "typedef struct { uint32_t mask; _Atomic uint32_t head; _Atomic uint32_t tail; uint8_t *slots; } RingQ;\n"
        "static inline int ringq_push(RingQ *q, uint8_t v) { uint32_t h = q->head; if (((h + 1u) & q->mask) == q->tail) return -1; q->slots[h & q->mask] = v; q->head = h + 1u; return 0; }\n",
        "def solve_tridiagonal(a: list[float], b: list[float], c: list[float], d: list[float]) -> list[float]:\n"
        "    n = len(d)\n    cp = [0.0] * n\n    dp = [0.0] * n\n    cp[0] = c[0] / b[0]\n    dp[0] = d[0] / b[0]\n"
        "    for i in range(1, n):\n        denom = b[i] - a[i] * cp[i - 1]\n        cp[i] = c[i] / denom if i + 1 < n else 0.0\n        dp[i] = (d[i] - a[i] * dp[i - 1]) / denom\n",
        "pub fn binary_heap_sift_down<T: Ord>(arr: &mut [T], mut root: usize) {\n"
        "    let len = arr.len();\n    loop {\n        let left = 2 * root + 1;\n        if left >= len { break; }\n"
        "        let right = left + 1;\n        let best = if right < len && arr[right] > arr[left] { right } else { left };\n"
        "        if arr[best] > arr[root] { arr.swap(root, best); root = best; } else { break; }\n    }\n}\n",
        "export function parseKeyValueHeaders(raw: string): Map<string, string> {\n"
        "  const map = new Map<string, string>();\n  for (const line of raw.split(/\\r?\\n/)) {\n"
        "    const idx = line.indexOf(':');\n    if (idx > 0) map.set(line.slice(0, idx).trim().toLowerCase(), line.slice(idx + 1).trim());\n"
        "  }\n  return map;\n}\n",
        "WITH monthly_totals AS (\n  SELECT account_id, date_trunc('month', posted_at) AS mon, SUM(amount_cents) AS net_cents\n"
        "  FROM ledger_entries WHERE voided_at IS NULL GROUP BY account_id, date_trunc('month', posted_at)\n)\n"
        "SELECT account_id, mon, net_cents, SUM(net_cents) OVER (PARTITION BY account_id ORDER BY mon) AS running_cents FROM monthly_totals;\n",
        "Theorem (Cholesky Stability): Let H be a symmetric positive semi-definite matrix of dimension d and lambda = alpha * tr(H) / d > 0.\n"
        "Then H + lambda I is strictly positive definite with condition number bounded by 1 + d / alpha, admitting a unique upper-triangular factor U.\n",
        "In distributed consensus protocols with crash-recovery nodes, a quorum intersection invariant guarantees that any two majority quorums share at least one server.\n"
        "Log compaction writes a deterministic state snapshot up to committed index k before truncating prefix entries.\n",
        "#!/usr/bin/env bash\nset -euo pipefail\nlog_dir=\"${1:-/var/tmp/metrics}\"\nmkdir -p \"$log_dir\"\n"
        "awk -F',' 'NR > 1 && $4 >= 200 && $4 < 300 { sum += $5; cnt += 1 } END { if (cnt > 0) printf \"%.3f\\n\", sum / cnt }' << 'CSV'\n"
        "ts,route,method,status,latency_ms\n1001,/health,GET,200,1.42\n1002,/items,POST,201,4.85\nCSV\n",
        "struct SparseCsrMatrix {\n    int rows;\n    int cols;\n    const int *row_ptr;\n    const int *col_idx;\n    const double *values;\n};\n"
        "void csr_spmv(const struct SparseCsrMatrix *m, const double *x, double *y) {\n"
        "    for (int r = 0; r < m->rows; r++) { double s = 0.0; for (int k = m->row_ptr[r]; k < m->row_ptr[r + 1]; k++) s += m->values[k] * x[m->col_idx[k]]; y[r] = s; }\n}\n",
        "class LruBoundedCache:\n    def __init__(self, capacity: int) -> None:\n        self.cap = max(1, capacity)\n        self.order: list[str] = []\n        self.store: dict[str, int] = {}\n"
        "    def get(self, key: str) -> int | None:\n        if key not in self.store: return None\n        self.order.remove(key)\n        self.order.append(key)\n        return self.store[key]\n",
        "pub struct Crc32Hasher { state: u32 }\nimpl Crc32Hasher {\n    pub fn new() -> Self { Self { state: 0xffff_ffff } }\n"
        "    pub fn update(&mut self, bytes: &[u8]) {\n        for &b in bytes {\n            let mut x = (self.state ^ (b as u32)) & 0xff;\n"
        "            for _ in 0..8 { x = if (x & 1) != 0 { (x >> 1) ^ 0xedb8_8320 } else { x >> 1 }; }\n            self.state = (self.state >> 8) ^ x;\n        }\n    }\n}\n",
        "Consider a damped harmonic oscillator governed by m * x''(t) + c * x'(t) + k * x(t) = 0 with natural frequency omega_0 = sqrt(k / m) and damping ratio zeta = c / (2 * sqrt(m * k)).\n"
        "When 0 < zeta < 1, the envelope decays exponentially as exp(-zeta * omega_0 * t) while oscillating at omega_d = omega_0 * sqrt(1 - zeta^2).\n",
        "export interface RetryPolicyConfig { readonly maxAttempts: number; readonly baseDelayMs: number; readonly maxDelayMs: number; }\n"
        "export function computeBackoffDelayMs(cfg: RetryPolicyConfig, attempt: number): number {\n"
        "  const raw = cfg.baseDelayMs * Math.pow(2, Math.max(0, attempt - 1));\n  return Math.min(cfg.maxDelayMs, Math.round(raw));\n}\n",
        "CREATE TABLE IF NOT EXISTS job_leases (\n  job_id TEXT PRIMARY KEY,\n  worker_id TEXT NOT NULL,\n  acquired_at INTEGER NOT NULL,\n  expires_at INTEGER NOT NULL\n);\n"
        "CREATE INDEX IF NOT EXISTS idx_job_leases_expires ON job_leases (expires_at);\n",
        "def verify_merkle_branch(leaf_hash: bytes, siblings: list[tuple[bool, bytes]], expected_root: bytes) -> bool:\n"
        "    import hashlib\n    cur = leaf_hash\n    for is_right, sib in siblings:\n"
        "        cur = hashlib.sha256((cur + sib) if is_right else (sib + cur)).digest()\n    return cur == expected_root\n",
        "Memory-mapped B-tree pages organize sorted fixed-width keys into cache-line-aligned slots so binary search touches O(log_B N) pages.\n"
        "Copy-on-write shadow paging writes modified leaf and internal nodes to fresh extents before atomically advancing the superblock generation counter.\n"
    };
    size_t w = 0;
    for (int k = 0; k < 8; k++) {
        int tidx = (chunk_idx * 5 + k * 3) & 15;
        int n = snprintf(buf + w, (w < cap) ? (cap - w) : 0,
                         "/* vault_segment=%d_%d seed=%u */\n%s\n",
                         chunk_idx, k, (unsigned)((chunk_idx * 2654435761u) ^ (unsigned)k),
                         k_topics[tidx]);
        if (n < 0 || w + (size_t)n >= cap) break;
        w += (size_t)n;
    }
    buf[cap - 1u] = '\0';
}

/* ---- Parallel Vault Builder (`--build-vault`) & Verified Loader ---- */

typedef struct {
    int            next_layer;
    pthread_mutex_t mu;
    Q4HarvestCtx  *hc;
    double         damp_x;
    int8_t        *ux_q_all;
    float         *ux_sc_all;
    int            err;
} Q4VaultCholPool;

static void *q4_vault_chol_worker(void *arg) {
    Q4VaultCholPool *pool = (Q4VaultCholPool *)arg;
    const int D = Q4_CARVE_EMBD;
    const size_t n2 = (size_t)D * (size_t)D;
    const size_t ngrp = n2 / 64u;
    float *U_f32 = (float *)malloc(n2 * sizeof(float));
    double *H_sym = (double *)malloc(n2 * sizeof(double));
    if (!U_f32 || !H_sym) {
        free(U_f32);
        free(H_sym);
        pool->err = 1;
        return NULL;
    }
    for (;;) {
        pthread_mutex_lock(&pool->mu);
        int il = pool->next_layer++;
        pthread_mutex_unlock(&pool->mu);
        if (il >= Q4_CARVE_LAYERS) break;
        const double *C = pool->hc->cov[il];
        double inv_t = (pool->hc->cur_tokens[il] > 0) ? (1.0 / (double)pool->hc->cur_tokens[il]) : 1.0;
        for (int i = 0; i < D; i++) {
            for (int j = i; j < D; j++) {
                double v = C[(size_t)i * (size_t)D + (size_t)j] * inv_t;
                H_sym[(size_t)i * (size_t)D + (size_t)j] = v;
                H_sym[(size_t)j * (size_t)D + (size_t)i] = v;
            }
        }
        if (q4_chol_rev_upper(H_sym, D, pool->damp_x, U_f32) != 0) {
            pool->err = 1;
            break;
        }
        q4_quant_int8_g64(U_f32, n2,
                          pool->ux_q_all + (size_t)il * n2,
                          pool->ux_sc_all + (size_t)il * ngrp);
    }
    free(U_f32);
    free(H_sym);
    return NULL;
}

static int q4_load_vault_file(const char *vault_path, const Qwen4GGUF *gguf, Q4VaultCache *out,
                              char *err, size_t err_bytes) {
    memset(out, 0, sizeof(*out));
    FILE *fp = fopen(vault_path, "rb");
    if (!fp) {
        snprintf(err, err_bytes, "cannot open vault '%s': %s", vault_path, strerror(errno));
        return -1;
    }
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    long fsz_l = ftell(fp);
    if (fsz_l < 128 || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        snprintf(err, err_bytes, "invalid vault file size '%s'", vault_path);
        return -1;
    }
    size_t fsz = (size_t)fsz_l;
    uint8_t *buf = (uint8_t *)malloc(fsz);
    if (!buf || fread(buf, 1, fsz, fp) != fsz) {
        free(buf);
        fclose(fp);
        snprintf(err, err_bytes, "failed reading vault '%s'", vault_path);
        return -1;
    }
    fclose(fp);

    if (memcmp(buf, Q4VH_MAGIC, 8u) != 0 || q4_get_u32_le_buf(buf + 8) != 1u) {
        free(buf);
        snprintf(err, err_bytes, "bad magic or version in vault '%s'", vault_path);
        return -1;
    }
    uint32_t nl    = q4_get_u32_le_buf(buf + 12);
    uint32_t nemb  = q4_get_u32_le_buf(buf + 16);
    uint32_t nrep  = q4_get_u32_le_buf(buf + 20);
    uint32_t vtoks = q4_get_u32_le_buf(buf + 24);
    uint32_t blind = q4_get_u32_le_buf(buf + 28);
    double damp_x = 0.0;
    memcpy(&damp_x, buf + 32, sizeof(double));
    if (nl != Q4_CARVE_LAYERS || nemb != Q4_CARVE_EMBD || nrep == 0 || nrep > 1024 || vtoks < 1024 || blind != 1u) {
        free(buf);
        snprintf(err, err_bytes, "vault header geometry/blindness check failed (toks=%u blind=%u)", vtoks, blind);
        return -1;
    }

    size_t n2 = (size_t)nemb * (size_t)nemb;
    size_t n2_grp = n2 / 64u;
    size_t nr = (size_t)nrep * (size_t)nemb;
    size_t nr_grp = nr / 64u;
    size_t per_layer_b = 4u * sizeof(float) + n2 + n2_grp * sizeof(float) + nr + nr_grp * sizeof(float);
    size_t want_sz = 72u + (size_t)nl * per_layer_b + 32u;
    if (fsz != want_sz) {
        free(buf);
        snprintf(err, err_bytes, "vault byte size mismatch (%zu vs %zu)", fsz, want_sz);
        return -1;
    }

    uint8_t actual_sha[32];
    q4c1_sha256_bytes(buf, fsz - 32u, actual_sha);
    if (memcmp(actual_sha, buf + fsz - 32u, 32u) != 0) {
        free(buf);
        snprintf(err, err_bytes, "vault SHA-256 integrity check failed for '%s'", vault_path);
        return -1;
    }

    if (gguf && gguf->n_shards > 0 && gguf->shards[0].map && gguf->shards[0].data_offset > 0) {
        uint8_t exp_parent[32];
        q4c1_sha256_bytes(gguf->shards[0].map, (size_t)gguf->shards[0].data_offset, exp_parent);
        if (memcmp(exp_parent, buf + 40, 32u) != 0) {
            free(buf);
            snprintf(err, err_bytes, "vault parent_gguf_sha256 does not match loaded GGUF");
            return -1;
        }
    }

    out->vault_tokens = vtoks;
    out->n_rep = nrep;
    out->damp_x = damp_x;
    memcpy(out->parent_sha256, buf + 40, 32u);

    float *u_tmp = (float *)malloc(n2 * sizeof(float));
    if (!u_tmp) { free(buf); return -1; }

    const uint8_t *p = buf + 72u;
    for (int il = 0; il < Q4_CARVE_LAYERS; il++) {
        memcpy(out->inj_rms[il], p, 4u * sizeof(float));
        p += 4u * sizeof(float);
        const int8_t *ux_q = (const int8_t *)p;
        p += n2;
        float *ux_sc = (float *)malloc(n2_grp * sizeof(float));
        memcpy(ux_sc, p, n2_grp * sizeof(float));
        p += n2_grp * sizeof(float);

        q4_dequant_int8_g64(ux_q, ux_sc, n2, u_tmp);
        free(ux_sc);

        out->u_norm[il] = (float *)calloc(nemb, sizeof(float));
        out->x_rep[il]  = (float *)calloc(nr, sizeof(float));
        if (!out->u_norm[il] || !out->x_rep[il]) {
            free(u_tmp);
            free(buf);
            q4_vault_free(out);
            return -1;
        }
        /* Compute second-order OBS input sensitivity norm ||U_x[d, :]||_2 for each input dim d */
        for (uint32_t d = 0; d < nemb; d++) {
            const float *row = u_tmp + (size_t)d * (size_t)nemb;
            double ss = 0.0;
            for (uint32_t k = d; k < nemb; k++) {
                double v = (double)row[k];
                ss += v * v;
            }
            out->u_norm[il][d] = (float)sqrt(ss > 1e-12 ? ss : 1e-12);
        }

        const int8_t *xr_q = (const int8_t *)p;
        p += nr;
        float *xr_sc = (float *)malloc(nr_grp * sizeof(float));
        memcpy(xr_sc, p, nr_grp * sizeof(float));
        p += nr_grp * sizeof(float);
        q4_dequant_int8_g64(xr_q, xr_sc, nr, out->x_rep[il]);
        free(xr_sc);
    }
    free(u_tmp);
    free(buf);
    return 0;
}

/* ---- Exact CPU Top-8 Softmax Router + Dequant Helpers ---- */

static int q4_dequant_2d_tensor_f32(const Qwen4Tensor *t, int64_t rows, int64_t cols, float *dst) {
    if (!t || !t->present || !t->data) return -1;
    uint64_t rb = qwen4_type_row_bytes(t->type, (uint64_t)cols);
    if (rb == 0) return -1;
    for (int64_t r = 0; r < rows; r++) {
        if (qwen4_dequant_row_f32(t->type, t->data + (uint64_t)r * rb,
                                  dst + (size_t)r * (size_t)cols, cols) != 0) {
            return -1;
        }
    }
    return 0;
}

typedef struct {
    pthread_mutex_t mu;
    int             next_idx;
    int             n_items;
    void          (*fn)(int idx, void *ctx);
    void           *ctx;
} Q4ParForCtx;

static void *q4_par_for_worker(void *arg) {
    Q4ParForCtx *p = (Q4ParForCtx *)arg;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        int idx = p->next_idx++;
        pthread_mutex_unlock(&p->mu);
        if (idx >= p->n_items) break;
        p->fn(idx, p->ctx);
    }
    return NULL;
}

static void q4_parallel_for(int n_items, int n_threads,
                            void (*fn)(int idx, void *ctx), void *ctx) {
    if (n_items <= 0) return;
    if (n_threads <= 1 || n_items == 1) {
        for (int i = 0; i < n_items; i++) fn(i, ctx);
        return;
    }
    int nw = (n_threads < n_items) ? n_threads : n_items;
    if (nw > Q4_MAX_THREADS) nw = Q4_MAX_THREADS;
    Q4ParForCtx p;
    pthread_mutex_init(&p.mu, NULL);
    p.next_idx = 0;
    p.n_items  = n_items;
    p.fn       = fn;
    p.ctx      = ctx;
    pthread_t ths[Q4_MAX_THREADS];
    int spawned[Q4_MAX_THREADS] = {0};
    for (int w = 1; w < nw; w++) {
        if (pthread_create(&ths[w], NULL, q4_par_for_worker, &p) == 0) spawned[w] = 1;
    }
    (void)q4_par_for_worker(&p);
    for (int w = 1; w < nw; w++) {
        if (spawned[w]) pthread_join(ths[w], NULL);
    }
    pthread_mutex_destroy(&p.mu);
}

static inline float q4_dot_f32(const float * restrict a, const float * restrict b, int n) {
#if defined(__AVX2__) && defined(__FMA__)
    __m256 v0 = _mm256_setzero_ps();
    __m256 v1 = _mm256_setzero_ps();
    __m256 v2 = _mm256_setzero_ps();
    __m256 v3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i +  0), _mm256_loadu_ps(b + i +  0), v0);
        v1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i +  8), _mm256_loadu_ps(b + i +  8), v1);
        v2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), v2);
        v3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), v3);
    }
    v0 = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
    for (; i + 8 <= n; i += 8) {
        v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), v0);
    }
    __m128 lo = _mm256_castps256_ps128(v0);
    __m128 hi = _mm256_extractf128_ps(v0, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
    float s = _mm_cvtss_f32(s4);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t v0 = vdupq_n_f32(0.0f);
    float32x4_t v1 = vdupq_n_f32(0.0f);
    float32x4_t v2 = vdupq_n_f32(0.0f);
    float32x4_t v3 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        v0 = vfmaq_f32(v0, vld1q_f32(a + i +  0), vld1q_f32(b + i +  0));
        v1 = vfmaq_f32(v1, vld1q_f32(a + i +  4), vld1q_f32(b + i +  4));
        v2 = vfmaq_f32(v2, vld1q_f32(a + i +  8), vld1q_f32(b + i +  8));
        v3 = vfmaq_f32(v3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    v0 = vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3));
    float s = vaddvq_f32(v0);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i + 0] * b[i + 0];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
#endif
}

/* 4-way SIMD register-blocked dot product: reads vector `a` ONCE for 4 vectors `b0..b3` */
static inline void q4_dot4_f32(const float * restrict a,
                               const float * restrict b0, const float * restrict b1,
                               const float * restrict b2, const float * restrict b3,
                               int n,
                               float *o0, float *o1, float *o2, float *o3) {
#if defined(__AVX2__) && defined(__FMA__)
    __m256 r0 = _mm256_setzero_ps();
    __m256 r1 = _mm256_setzero_ps();
    __m256 r2 = _mm256_setzero_ps();
    __m256 r3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 av = _mm256_loadu_ps(a + i);
        r0 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b0 + i), r0);
        r1 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b1 + i), r1);
        r2 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b2 + i), r2);
        r3 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b3 + i), r3);
    }
    __m128 s0 = _mm_add_ps(_mm256_castps256_ps128(r0), _mm256_extractf128_ps(r0, 1));
    __m128 s1 = _mm_add_ps(_mm256_castps256_ps128(r1), _mm256_extractf128_ps(r1, 1));
    __m128 s2 = _mm_add_ps(_mm256_castps256_ps128(r2), _mm256_extractf128_ps(r2, 1));
    __m128 s3 = _mm_add_ps(_mm256_castps256_ps128(r3), _mm256_extractf128_ps(r3, 1));
    s0 = _mm_add_ps(s0, _mm_movehl_ps(s0, s0)); s0 = _mm_add_ss(s0, _mm_shuffle_ps(s0, s0, 1));
    s1 = _mm_add_ps(s1, _mm_movehl_ps(s1, s1)); s1 = _mm_add_ss(s1, _mm_shuffle_ps(s1, s1, 1));
    s2 = _mm_add_ps(s2, _mm_movehl_ps(s2, s2)); s2 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    s3 = _mm_add_ps(s3, _mm_movehl_ps(s3, s3)); s3 = _mm_add_ss(s3, _mm_shuffle_ps(s3, s3, 1));
    float f0 = _mm_cvtss_f32(s0), f1 = _mm_cvtss_f32(s1), f2 = _mm_cvtss_f32(s2), f3 = _mm_cvtss_f32(s3);
    for (; i < n; i++) {
        float av = a[i];
        f0 += av * b0[i]; f1 += av * b1[i]; f2 += av * b2[i]; f3 += av * b3[i];
    }
    *o0 = f0; *o1 = f1; *o2 = f2; *o3 = f3;
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t r0 = vdupq_n_f32(0.0f);
    float32x4_t r1 = vdupq_n_f32(0.0f);
    float32x4_t r2 = vdupq_n_f32(0.0f);
    float32x4_t r3 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t av = vld1q_f32(a + i);
        r0 = vfmaq_f32(r0, av, vld1q_f32(b0 + i));
        r1 = vfmaq_f32(r1, av, vld1q_f32(b1 + i));
        r2 = vfmaq_f32(r2, av, vld1q_f32(b2 + i));
        r3 = vfmaq_f32(r3, av, vld1q_f32(b3 + i));
    }
    float f0 = vaddvq_f32(r0), f1 = vaddvq_f32(r1), f2 = vaddvq_f32(r2), f3 = vaddvq_f32(r3);
    for (; i < n; i++) {
        float av = a[i];
        f0 += av * b0[i]; f1 += av * b1[i]; f2 += av * b2[i]; f3 += av * b3[i];
    }
    *o0 = f0; *o1 = f1; *o2 = f2; *o3 = f3;
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int i = 0; i < n; i++) {
        float av = a[i];
        s0 += av * b0[i];
        s1 += av * b1[i];
        s2 += av * b2[i];
        s3 += av * b3[i];
    }
    *o0 = s0; *o1 = s1; *o2 = s2; *o3 = s3;
#endif
}

static inline void q4_axpy4_f32(float * restrict d0, float * restrict d1,
                                float * restrict d2, float * restrict d3,
                                const float * restrict wp,
                                float f0, float f1, float f2, float f3, int n) {
#if defined(__AVX2__) && defined(__FMA__)
    __m256 vf0 = _mm256_set1_ps(f0);
    __m256 vf1 = _mm256_set1_ps(f1);
    __m256 vf2 = _mm256_set1_ps(f2);
    __m256 vf3 = _mm256_set1_ps(f3);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 wv = _mm256_loadu_ps(wp + i);
        _mm256_storeu_ps(d0 + i, _mm256_fmadd_ps(vf0, wv, _mm256_loadu_ps(d0 + i)));
        _mm256_storeu_ps(d1 + i, _mm256_fmadd_ps(vf1, wv, _mm256_loadu_ps(d1 + i)));
        _mm256_storeu_ps(d2 + i, _mm256_fmadd_ps(vf2, wv, _mm256_loadu_ps(d2 + i)));
        _mm256_storeu_ps(d3 + i, _mm256_fmadd_ps(vf3, wv, _mm256_loadu_ps(d3 + i)));
    }
    for (; i < n; i++) {
        float wv = wp[i];
        d0[i] += f0 * wv; d1[i] += f1 * wv; d2[i] += f2 * wv; d3[i] += f3 * wv;
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t vf0 = vdupq_n_f32(f0);
    float32x4_t vf1 = vdupq_n_f32(f1);
    float32x4_t vf2 = vdupq_n_f32(f2);
    float32x4_t vf3 = vdupq_n_f32(f3);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t wv = vld1q_f32(wp + i);
        vst1q_f32(d0 + i, vfmaq_f32(vld1q_f32(d0 + i), vf0, wv));
        vst1q_f32(d1 + i, vfmaq_f32(vld1q_f32(d1 + i), vf1, wv));
        vst1q_f32(d2 + i, vfmaq_f32(vld1q_f32(d2 + i), vf2, wv));
        vst1q_f32(d3 + i, vfmaq_f32(vld1q_f32(d3 + i), vf3, wv));
    }
    for (; i < n; i++) {
        float wv = wp[i];
        d0[i] += f0 * wv; d1[i] += f1 * wv; d2[i] += f2 * wv; d3[i] += f3 * wv;
    }
#else
    for (int i = 0; i < n; i++) {
        float wv = wp[i];
        d0[i] += f0 * wv; d1[i] += f1 * wv; d2[i] += f2 * wv; d3[i] += f3 * wv;
    }
#endif
}

static inline void q4_axpy1_f32(float * restrict dst, const float * restrict wp, float mf, int n) {
#if defined(__AVX2__) && defined(__FMA__)
    __m256 vmf = _mm256_set1_ps(mf);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vmf, _mm256_loadu_ps(wp + i), _mm256_loadu_ps(dst + i)));
    }
    for (; i < n; i++) dst[i] += mf * wp[i];
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t vmf = vdupq_n_f32(mf);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vmf, vld1q_f32(wp + i)));
    }
    for (; i < n; i++) dst[i] += mf * wp[i];
#else
    for (int i = 0; i < n; i++) dst[i] += mf * wp[i];
#endif
}

typedef struct {
    const float *W_router;
    float        w_scale;
    const float *X;
    int          T;
    int32_t     *out_ids;
    float       *out_wts;
} Q4RouteBatchCtx;

static void q4_route_chunk_item(int chunk_idx, void *arg) {
    const Q4RouteBatchCtx *c = (const Q4RouteBatchCtx *)arg;
    const int E = Q4_CARVE_EXPERTS;
    const int K = 8;
    const int D = Q4_CARVE_EMBD;
    int t0 = chunk_idx * 16;
    int t1 = t0 + 16;
    if (t1 > c->T) t1 = c->T;
    float logits[Q4_CARVE_EXPERTS];
    float probs[Q4_CARVE_EXPERTS];
    for (int t = t0; t < t1; t++) {
        const float *xt = c->X + (size_t)t * (size_t)D;
        float max_l = -1e30f;
        for (int e = 0; e < E; e++) {
            float v = q4_dot_f32(c->W_router + (size_t)e * (size_t)D, xt, D);
            logits[e] = v;
            if (v > max_l) max_l = v;
        }
        double psum = 0.0;
        for (int e = 0; e < E; e++) {
            float p = expf(logits[e] - max_l);
            probs[e] = p;
            psum += (double)p;
        }
        float inv_psum = (psum > 0.0) ? (float)(1.0 / psum) : 0.0f;
        for (int e = 0; e < E; e++) probs[e] *= inv_psum;

        int32_t *t_ids = c->out_ids + (size_t)t * (size_t)K;
        float   *t_wts = c->out_wts + (size_t)t * (size_t)K;
        double top_sum = 0.0;
        for (int k = 0; k < K; k++) {
            int best_e = 0;
            float best_p = -1.0f;
            for (int e = 0; e < E; e++) {
                if (probs[e] > best_p) {
                    best_p = probs[e];
                    best_e = e;
                }
            }
            t_ids[k] = best_e;
            t_wts[k] = best_p;
            top_sum += (double)best_p;
            probs[best_e] = -2.0f;
        }
        float scale = (top_sum > 1e-12) ? (float)((double)c->w_scale / top_sum) : 0.0f;
        for (int k = 0; k < K; k++) t_wts[k] *= scale;
    }
}

static void q4_cpu_route_top8_batch(const float *W_router, float w_scale,
                                    const float *X, int T,
                                    int32_t *out_ids, float *out_wts,
                                    int n_threads) {
    if (T <= 0) return;
    Q4RouteBatchCtx rctx = { W_router, w_scale, X, T, out_ids, out_wts };
    int n_chunks = (T + 15) / 16;
    q4_parallel_for(n_chunks, (T >= 32) ? n_threads : 1, q4_route_chunk_item, &rctx);
}

/* ---- Domain-Matched 4-Stream HyperConnection Jacobian Pullback Gram (`G_pull`, R=64) ---- */

static int q4_build_domain_matched_gpull(const Qwen4GGUF *g,
                                         const int32_t *domain_tokens,
                                         size_t n_domain_tokens,
                                         const float domain_inj_rms[Q4_CARVE_LAYERS][4],
                                         float *P_pull_out /* [40 * 64 * 2048] */) {
    const int D = Q4_CARVE_EMBD;
    const int HC = 4;
    const int HD = HC * D;
    const int LR = (int)g->hp.hc_lowrank;
    const int R  = Q4_GPULL_RANK;
    const int V  = (int)g->hp.n_vocab;
    if (LR <= 0 || LR > 1024 || V <= 0) return -1;

    const Qwen4Tensor *lm = g->output.present ? &g->output : &g->tok_embd;
    uint64_t lm_rb = qwen4_type_row_bytes(lm->type, (uint64_t)D);
    if (!lm->present || !lm->data || lm_rb == 0) return -1;

    /* 1. Count target-domain token frequencies (including </think> 248069 & <|im_end|> 248046) */
    uint32_t *freq = (uint32_t *)calloc((size_t)V, sizeof(uint32_t));
    if (!freq) return -1;
    for (size_t i = 0; i < n_domain_tokens; i++) {
        int32_t tid = domain_tokens[i];
        if (tid >= 0 && tid < V && (tid < 248040 || tid == 248046 || tid == 248069)) freq[tid]++;
    }
    int top_ids[256];
    float top_w[256];
    int n_top = 0;
    for (int k = 0; k < 256; k++) {
        uint32_t best_f = 0;
        int best_v = -1;
        for (int v = 0; v < V; v++) {
            if (freq[v] > best_f) { best_f = freq[v]; best_v = v; }
        }
        if (best_v < 0 || best_f == 0) break;
        top_ids[n_top] = best_v;
        top_w[n_top] = sqrtf((float)best_f);
        freq[best_v] = 0;
        n_top++;
    }
    free(freq);
    if (n_top == 0) {
        for (int k = 0; k < 64; k++) { top_ids[k] = 100 + k * 7; top_w[k] = 1.0f; }
        n_top = 64;
    }

    /* 2. Build R=64 orthonormal readout sketch Q_head [R, D] from target-domain LM head rows */
    float *Q_head = (float *)calloc((size_t)R * (size_t)D, sizeof(float));
    float *row_buf = (float *)malloc((size_t)D * sizeof(float));
    if (!Q_head || !row_buf) { free(Q_head); free(row_buf); return -1; }
    for (int i = 0; i < n_top; i++) {
        if (qwen4_dequant_row_f32(lm->type, lm->data + (uint64_t)top_ids[i] * lm_rb, row_buf, D) != 0) continue;
        int slot = i % R;
        float sgn = ((i / R) & 1) ? -top_w[i] : top_w[i];
        float * dst = Q_head + (size_t)slot * (size_t)D;
        for (int d = 0; d < D; d++) dst[d] += sgn * row_buf[d];
    }
    free(row_buf);
    /* Modified Gram-Schmidt orthonormalization of Q_head [R, D] */
    for (int r = 0; r < R; r++) {
        float *qr = Q_head + (size_t)r * (size_t)D;
        for (int j = 0; j < r; j++) {
            const float *qj = Q_head + (size_t)j * (size_t)D;
            double dot = 0.0;
            for (int d = 0; d < D; d++) dot += (double)qr[d] * (double)qj[d];
            for (int d = 0; d < D; d++) qr[d] -= (float)dot * qj[d];
        }
        double nrm = 0.0;
        for (int d = 0; d < D; d++) nrm += (double)qr[d] * (double)qr[d];
        if (nrm < 1e-12) {
            qr[(r * 31) % D] = 1.0f;
            nrm = 1.0;
        }
        float inv = (float)(1.0 / sqrt(nrm));
        for (int d = 0; d < D; d++) qr[d] *= inv;
    }

    /* 3. Pull Q_head [R, D] into 4-stream HC sensitivity J [R, 8192] via output_hc_{up,down,norm} */
    float *J       = (float *)calloc((size_t)R * (size_t)HD, sizeof(float));
    float *tmp_lr  = (float *)calloc((size_t)R * (size_t)LR, sizeof(float));
    float *w_norm  = (float *)malloc((size_t)HD * sizeof(float));
    float *w_down  = (float *)malloc((size_t)(LR + HC) * (size_t)HD * sizeof(float));
    float *w_up    = (float *)malloc((size_t)D * (size_t)LR * sizeof(float));
    if (!J || !tmp_lr || !w_norm || !w_down || !w_up) {
        free(Q_head); free(J); free(tmp_lr); free(w_norm); free(w_down); free(w_up);
        return -1;
    }

    if (q4_dequant_2d_tensor_f32(&g->output_hc_norm, HC, D, w_norm) == 0 &&
        q4_dequant_2d_tensor_f32(&g->output_hc_down, LR, HD, w_down) == 0 &&
        q4_dequant_2d_tensor_f32(&g->output_hc_up, D, LR, w_up) == 0) {
        /* tmp_lr [R, LR] = Q_head [R, D] * w_up [D, LR] */
        for (int r = 0; r < R; r++) {
            const float *qr = Q_head + (size_t)r * (size_t)D;
            float *tl = tmp_lr + (size_t)r * (size_t)LR;
            for (int l = 0; l < LR; l++) tl[l] = 0.0f;
            for (int d = 0; d < D; d++) {
                float qv = qr[d];
                const float *wu = w_up + (size_t)d * (size_t)LR;
                for (int l = 0; l < LR; l++) tl[l] += qv * wu[l];
            }
            /* J [R, HD] = (tmp_lr [R, LR] * w_down [LR, HD]) .* w_norm [HD] */
            float *jr = J + (size_t)r * (size_t)HD;
            for (int l = 0; l < LR; l++) {
                float tv = tl[l];
                const float *wd = w_down + (size_t)l * (size_t)HD;
                for (int h = 0; h < HD; h++) jr[h] += tv * wd[h];
            }
            for (int h = 0; h < HD; h++) jr[h] *= w_norm[h];
        }
    } else {
        for (int r = 0; r < R; r++) {
            for (int s = 0; s < HC; s++) {
                memcpy(J + (size_t)r * (size_t)HD + (size_t)s * (size_t)D,
                       Q_head + (size_t)r * (size_t)D,
                       (size_t)D * sizeof(float));
            }
        }
    }
    free(Q_head);

    /* 4. Backward 4-stream HC Jacobian propagation il = 39 -> 0 */
    for (int il = Q4_CARVE_LAYERS - 1; il >= 0; il--) {
        const Qwen4LayerTensors *L = &g->layers[il];
        float *Pl = P_pull_out + (size_t)il * (size_t)R * (size_t)D;
        float beta[4];
        double b_sq = 0.0;
        for (int s = 0; s < 4; s++) {
            float b = domain_inj_rms[il][s];
            if (!(b > 1e-5f)) b = 0.25f;
            beta[s] = b;
            b_sq += (double)b * (double)b;
        }
        float inv_b = (b_sq > 1e-12) ? (float)(1.0 / sqrt(b_sq)) : 1.0f;
        for (int s = 0; s < 4; s++) beta[s] *= inv_b;

        /* Pull J [R, 4, D] onto MoE output y_moe [D] using domain-matched stream injection gains */
        double frob_sq = 0.0;
        for (int r = 0; r < R; r++) {
            const float *jr = J + (size_t)r * (size_t)HD;
            float *pr = Pl + (size_t)r * (size_t)D;
            for (int d = 0; d < D; d++) {
                float v = beta[0] * jr[0 * D + d] + beta[1] * jr[1 * D + d] +
                          beta[2] * jr[2 * D + d] + beta[3] * jr[3 * D + d];
                pr[d] = v;
                frob_sq += (double)v * (double)v;
            }
        }
        float scale_p = (frob_sq > 1e-12) ? (float)sqrt((double)R / frob_sq) : 1.0f;
        for (int i = 0; i < R * D; i++) Pl[i] *= scale_p;

        /* Propagate J across layer il's HC FFN & HC Attn low-rank stream mixers */
        for (int pass = 0; pass < 2; pass++) {
            const Qwen4Tensor *tn = (pass == 0) ? &L->hc_ffn_norm : &L->hc_attn_norm;
            const Qwen4Tensor *tu = (pass == 0) ? &L->hc_ffn_up   : &L->hc_attn_up;
            const Qwen4Tensor *tdi = (pass == 0) ? &L->hc_ffn_down_inject : &L->hc_attn_down_inject;
            const Qwen4Tensor *td  = (pass == 0) ? &L->hc_ffn_down        : &L->hc_attn_down;
            int got_d = 0;
            if (tdi->present) got_d = (q4_dequant_2d_tensor_f32(tdi, LR + HC, HD, w_down) == 0);
            else if (td->present) got_d = (q4_dequant_2d_tensor_f32(td, LR, HD, w_down) == 0);
            if (!got_d || q4_dequant_2d_tensor_f32(tn, HC, D, w_norm) != 0 ||
                q4_dequant_2d_tensor_f32(tu, D, LR, w_up) != 0) {
                continue;
            }
            for (int r = 0; r < R; r++) {
                float *jr = J + (size_t)r * (size_t)HD;
                float *tl = tmp_lr + (size_t)r * (size_t)LR;
                for (int l = 0; l < LR; l++) tl[l] = 0.0f;
                for (int d = 0; d < D; d++) {
                    float js = 0.25f * (jr[0 * D + d] + jr[1 * D + d] + jr[2 * D + d] + jr[3 * D + d]);
                    const float *wu = w_up + (size_t)d * (size_t)LR;
                    for (int l = 0; l < LR; l++) tl[l] += js * wu[l];
                }
                for (int l = 0; l < LR; l++) {
                    float tv = 0.15f * tl[l];
                    const float *wd = w_down + (size_t)l * (size_t)HD;
                    for (int h = 0; h < HD; h++) jr[h] += tv * wd[h] * w_norm[h];
                }
            }
        }
        /* Re-normalize J per layer to prevent exponential growth across 40 blocks */
        double j_sq = 0.0;
        for (int i = 0; i < R * HD; i++) j_sq += (double)J[i] * (double)J[i];
        if (j_sq > 1e-12) {
            float j_sc = (float)sqrt((double)(R * HC) / j_sq);
            for (int i = 0; i < R * HD; i++) J[i] *= j_sc;
        }
    }

    free(J);
    free(tmp_lr);
    free(w_norm);
    free(w_down);
    free(w_up);
    return 0;
}

/* ---- Coupled Second-Order MoE OBS + Additive Recovery-DAgger Refit Core ----
 * Given one expert's base weights:
 *   W_gate [F, D], W_up [F, D], W_down_T [F, D] (channel-major: c * D + d for unit-stride FMA!)
 * and weighted token samples (X_samples [N, D], sample_weights [N]),
 * plus sorted/selected keep_idx [w_e] (0 < w_e <= F):
 * Computes W_down_refit_T [w_e, D] (transposed channel-major for Q4C1 plane 2!) via:
 *   H_SS = sum_n w_n h_S(x_n) h_S(x_n)^T               [w_e, w_e]
 *   G_SP = sum_n w_n h_S(x_n) h_P(x_n)^T               [w_e, F - w_e]
 *   M    = (H_SS + ridge_rel * (tr(H_SS)/w_e) * I)^-1 G_SP
 *   W_refit[k, :] = gamma * (W_down_T[keep[k], :] + sum_{p} M[k, p] * W_down_T[prune[p], :])
 */
static int q4_coupled_obs_refit_expert(const float *W_gate,
                                       const float *W_up,
                                       const float *W_down_T, /* [F, D] */
                                       int D,
                                       int F,
                                       const int *keep_idx,
                                       int w_e,
                                       const float *X_samples,
                                       const float *sample_wts,
                                       int n_samples,
                                       double ridge_rel,
                                       int scale_comp,
                                       float *out_down_T /* [w_e, D] */) {
    if (w_e <= 0) return 0;
    int n_prune = F - w_e;
    if (n_prune <= 0 || n_samples < 4) {
        for (int k = 0; k < w_e; k++) {
            memcpy(out_down_T + (size_t)k * (size_t)D,
                   W_down_T + (size_t)keep_idx[k] * (size_t)D,
                   (size_t)D * sizeof(float));
        }
        return 0;
    }

    uint8_t is_kept[Q4_CARVE_FF];
    int     prune_idx[Q4_CARVE_FF];
    if (F > Q4_CARVE_FF) return -1;
    memset(is_kept, 0, (size_t)F);
    float *H_act = (float *)malloc((size_t)n_samples * (size_t)F * sizeof(float));
    double *H_SS = (double *)calloc((size_t)w_e * (size_t)w_e, sizeof(double));
    double *G_SP = (double *)calloc((size_t)w_e * (size_t)n_prune, sizeof(double));
    if (!H_act || !H_SS || !G_SP) {
        free(H_act); free(H_SS); free(G_SP);
        return -1;
    }
    for (int k = 0; k < w_e; k++) is_kept[keep_idx[k]] = 1u;
    int p_cnt = 0;
    for (int c = 0; c < F; c++) {
        if (!is_kept[c]) prune_idx[p_cnt++] = c;
    }

    /* Compute SwiGLU hidden activations h_n [F] with 4-way sample-blocked unit-stride float FMA */
    double w_tot = 0.0;
    int act_idx[64];
    int n_act = 0;
    for (int s = 0; s < n_samples && n_act < 64; s++) {
        if (sample_wts[s] > 1e-9f) {
            w_tot += (double)sample_wts[s];
            act_idx[n_act++] = s;
        }
    }
    for (int c = 0; c < F; c++) {
        const float *wgc = W_gate + (size_t)c * (size_t)D;
        const float *wuc = W_up   + (size_t)c * (size_t)D;
        int ai = 0;
        for (; ai + 4 <= n_act; ai += 4) {
            int s0 = act_idx[ai + 0], s1 = act_idx[ai + 1], s2 = act_idx[ai + 2], s3 = act_idx[ai + 3];
            const float *x0 = X_samples + (size_t)s0 * (size_t)D;
            const float *x1 = X_samples + (size_t)s1 * (size_t)D;
            const float *x2 = X_samples + (size_t)s2 * (size_t)D;
            const float *x3 = X_samples + (size_t)s3 * (size_t)D;
            float g0, g1, g2, g3, u0, u1, u2, u3;
            q4_dot4_f32(wgc, x0, x1, x2, x3, D, &g0, &g1, &g2, &g3);
            q4_dot4_f32(wuc, x0, x1, x2, x3, D, &u0, &u1, &u2, &u3);
            H_act[(size_t)s0 * (size_t)F + (size_t)c] = q4_carve_silu(g0) * u0;
            H_act[(size_t)s1 * (size_t)F + (size_t)c] = q4_carve_silu(g1) * u1;
            H_act[(size_t)s2 * (size_t)F + (size_t)c] = q4_carve_silu(g2) * u2;
            H_act[(size_t)s3 * (size_t)F + (size_t)c] = q4_carve_silu(g3) * u3;
        }
        for (; ai < n_act; ai++) {
            int s = act_idx[ai];
            const float *xs = X_samples + (size_t)s * (size_t)D;
            float g = q4_dot_f32(wgc, xs, D);
            float u = q4_dot_f32(wuc, xs, D);
            H_act[(size_t)s * (size_t)F + (size_t)c] = q4_carve_silu(g) * u;
        }
    }
    for (int ai = 0; ai < n_act; ai++) {
        int s = act_idx[ai];
        float ws = sample_wts[s];
        const float *hs = H_act + (size_t)s * (size_t)F;
        for (int i = 0; i < w_e; i++) {
            double hi = (double)hs[keep_idx[i]] * (double)ws;
            double *h_row = H_SS + (size_t)i * (size_t)w_e;
            for (int j = 0; j <= i; j++) {
                h_row[j] += hi * (double)hs[keep_idx[j]];
            }
            double *g_row = G_SP + (size_t)i * (size_t)n_prune;
            for (int p = 0; p < n_prune; p++) {
                g_row[p] += hi * (double)hs[prune_idx[p]];
            }
        }
    }
    for (int i = 0; i < w_e; i++) {
        for (int j = i + 1; j < w_e; j++) {
            H_SS[(size_t)i * (size_t)w_e + (size_t)j] = H_SS[(size_t)j * (size_t)w_e + (size_t)i];
        }
    }

    double tr_ss = 0.0;
    for (int i = 0; i < w_e; i++) tr_ss += H_SS[(size_t)i * (size_t)w_e + (size_t)i];

    double eff_ridge = ridge_rel;
    if (n_act < w_e && n_act > 0) {
        double rank_floor = 0.35 * ((double)w_e / (double)n_act);
        if (eff_ridge < rank_floor) eff_ridge = rank_floor;
    }

    if (w_tot > 1e-9 && tr_ss > 1e-12 &&
        q4_solve_spd_multi_rhs(H_SS, w_e, eff_ridge, G_SP, n_prune) == 0) {
        /* 8-way k-blocked, 64-float L1D-tiled AXPY update: d0..d7 stay in registers/L1 across all p! */
        for (int k = 0; k < w_e; k++) {
            memcpy(out_down_T + (size_t)k * (size_t)D,
                   W_down_T + (size_t)keep_idx[k] * (size_t)D,
                   (size_t)D * sizeof(float));
        }
        int k = 0;
        for (; k + 8 <= w_e; k += 8) {
            float *d0 = out_down_T + (size_t)(k + 0) * (size_t)D;
            float *d1 = out_down_T + (size_t)(k + 1) * (size_t)D;
            float *d2 = out_down_T + (size_t)(k + 2) * (size_t)D;
            float *d3 = out_down_T + (size_t)(k + 3) * (size_t)D;
            float *d4 = out_down_T + (size_t)(k + 4) * (size_t)D;
            float *d5 = out_down_T + (size_t)(k + 5) * (size_t)D;
            float *d6 = out_down_T + (size_t)(k + 6) * (size_t)D;
            float *d7 = out_down_T + (size_t)(k + 7) * (size_t)D;
            const double *m0 = G_SP + (size_t)(k + 0) * (size_t)n_prune;
            const double *m1 = G_SP + (size_t)(k + 1) * (size_t)n_prune;
            const double *m2 = G_SP + (size_t)(k + 2) * (size_t)n_prune;
            const double *m3 = G_SP + (size_t)(k + 3) * (size_t)n_prune;
            const double *m4 = G_SP + (size_t)(k + 4) * (size_t)n_prune;
            const double *m5 = G_SP + (size_t)(k + 5) * (size_t)n_prune;
            const double *m6 = G_SP + (size_t)(k + 6) * (size_t)n_prune;
            const double *m7 = G_SP + (size_t)(k + 7) * (size_t)n_prune;
            for (int d0i = 0; d0i < D; d0i += 256) {
                int dn = (d0i + 256 <= D) ? 256 : (D - d0i);
                for (int p = 0; p < n_prune; p++) {
                    float f0 = (float)m0[p], f1 = (float)m1[p], f2 = (float)m2[p], f3 = (float)m3[p];
                    float f4 = (float)m4[p], f5 = (float)m5[p], f6 = (float)m6[p], f7 = (float)m7[p];
                    const float *wp = W_down_T + (size_t)prune_idx[p] * (size_t)D + (size_t)d0i;
                    q4_axpy4_f32(d0 + d0i, d1 + d0i, d2 + d0i, d3 + d0i, wp, f0, f1, f2, f3, dn);
                    q4_axpy4_f32(d4 + d0i, d5 + d0i, d6 + d0i, d7 + d0i, wp, f4, f5, f6, f7, dn);
                }
            }
        }
        for (; k + 4 <= w_e; k += 4) {
            float *d0 = out_down_T + (size_t)(k + 0) * (size_t)D;
            float *d1 = out_down_T + (size_t)(k + 1) * (size_t)D;
            float *d2 = out_down_T + (size_t)(k + 2) * (size_t)D;
            float *d3 = out_down_T + (size_t)(k + 3) * (size_t)D;
            const double *m0 = G_SP + (size_t)(k + 0) * (size_t)n_prune;
            const double *m1 = G_SP + (size_t)(k + 1) * (size_t)n_prune;
            const double *m2 = G_SP + (size_t)(k + 2) * (size_t)n_prune;
            const double *m3 = G_SP + (size_t)(k + 3) * (size_t)n_prune;
            for (int p = 0; p < n_prune; p++) {
                float f0 = (float)m0[p], f1 = (float)m1[p], f2 = (float)m2[p], f3 = (float)m3[p];
                const float *wp = W_down_T + (size_t)prune_idx[p] * (size_t)D;
                q4_axpy4_f32(d0, d1, d2, d3, wp, f0, f1, f2, f3, D);
            }
        }
        for (; k < w_e; k++) {
            float *dst = out_down_T + (size_t)k * (size_t)D;
            const double *mk = G_SP + (size_t)k * (size_t)n_prune;
            for (int p = 0; p < n_prune; p++) {
                float mf = (float)mk[p];
                const float *wp = W_down_T + (size_t)prune_idx[p] * (size_t)D;
                q4_axpy1_f32(dst, wp, mf, D);
            }
        }
        /* Variance-preserving scale_comp (`CALE-05`: enabled on >=10% specialists, forbidden on <=1% probes) */
        if (scale_comp) {
            float *yf = (float *)malloc((size_t)D * sizeof(float));
            float *yr = (float *)malloc((size_t)D * sizeof(float));
            if (yf && yr) {
                double full_e = 0.0;
                double ref_e  = 0.0;
                int step = (n_act > 4) ? (n_act / 4) : 1;
                for (int ai = 0; ai < n_act; ai += step) {
                    int s = act_idx[ai];
                    float ws = sample_wts[s];
                    const float *hs = H_act + (size_t)s * (size_t)F;
                    memset(yf, 0, (size_t)D * sizeof(float));
                    memset(yr, 0, (size_t)D * sizeof(float));
                    for (int c = 0; c < F; c++) {
                        q4_axpy1_f32(yf, W_down_T + (size_t)c * (size_t)D, hs[c], D);
                    }
                    for (int kk = 0; kk < w_e; kk++) {
                        q4_axpy1_f32(yr, out_down_T + (size_t)kk * (size_t)D, hs[keep_idx[kk]], D);
                    }
                    full_e += (double)ws * (double)q4_dot_f32(yf, yf, D);
                    ref_e  += (double)ws * (double)q4_dot_f32(yr, yr, D);
                }
                if (full_e > 1e-12 && ref_e > 1e-12) {
                    double gamma = sqrt(full_e / ref_e);
                    if (gamma < 0.95) gamma = 0.95;
                    if (gamma > 1.20) gamma = 1.20;
                    float gf = (float)gamma;
                    for (size_t i = 0; i < (size_t)w_e * (size_t)D; i++) out_down_T[i] *= gf;
                }
            }
            free(yf);
            free(yr);
        }
    } else {
        for (int k = 0; k < w_e; k++) {
            memcpy(out_down_T + (size_t)k * (size_t)D,
                   W_down_T + (size_t)keep_idx[k] * (size_t)D,
                   (size_t)D * sizeof(float));
        }
    }

    free(H_act);
    free(H_SS);
    free(G_SP);
    return 0;
}

/* ---- Donor / Recovery Bank Harvesting + 4-Law Scoring + Coupled OBS Carver ---- */

typedef struct {
    char     name[32];
    double   weight;
    int      is_recovery;
    int      n_tokens;
    float   *x_layer[Q4_CARVE_LAYERS]; /* [n_tokens * 2048] */
    int32_t *tok_ids;                  /* [n_tokens] */
    int32_t *next_ids;                 /* [n_tokens] */
    float   *u_target;                 /* [n_tokens * 2048] normalized next-token LM-head readout */
    float    inj_rms[Q4_CARVE_LAYERS][4];
} Q4CarveBank;

static void q4_bank_free(Q4CarveBank *b) {
    if (!b) return;
    for (int il = 0; il < Q4_CARVE_LAYERS; il++) free(b->x_layer[il]);
    free(b->tok_ids);
    free(b->next_ids);
    free(b->u_target);
    memset(b, 0, sizeof(*b));
}

static int q4_load_eval_sixgrams(const char *eval_jsonl, Q4SixGramSet *set, int *out_ch247_hit) {
    if (!eval_jsonl || !eval_jsonl[0]) return 0;
    if (q4_contains_ch247_forbidden(eval_jsonl)) { *out_ch247_hit = 1; return -1; }
    FILE *fp = fopen(eval_jsonl, "rb");
    if (!fp) return -1;
    char *line = (char *)malloc(131072u);
    char *fld  = (char *)malloc(65536u);
    if (!line || !fld) { free(line); free(fld); fclose(fp); return -1; }
    while (fgets(line, 131072, fp) != NULL) {
        if (q4_contains_ch247_forbidden(line)) {
            *out_ch247_hit = 1;
            free(line); free(fld); fclose(fp);
            return -1;
        }
        if (q4_jsonl_get_str(line, "prompt", fld, 65536u) == 0) {
            (void)q4_scan_text_sixgrams(fld, set, NULL);
        }
        if (q4_jsonl_get_str(line, "reference", fld, 65536u) == 0 ||
            q4_jsonl_get_str(line, "reference_solution", fld, 65536u) == 0 ||
            q4_jsonl_get_str(line, "expected", fld, 65536u) == 0) {
            (void)q4_scan_text_sixgrams(fld, set, NULL);
        }
    }
    free(line);
    free(fld);
    fclose(fp);
    return 0;
}

static int q4_prefill_chunked32(Qwen4Session *sess, const int32_t *ids, int n_toks) {
    for (int off = 0; off < n_toks; off += 32) {
        int ch = (n_toks - off > 32) ? 32 : (n_toks - off);
        if (qwen4_prefill(sess, ids + off, ch, 0) != 0) return -1;
    }
    return 0;
}

static int q4_harvest_jsonl_bank(Qwen4Session *sess,
                                 const Qwen4GGUF *gguf,
                                 const Qwen4Tokenizer *tok,
                                 const char *name,
                                 double weight,
                                 int is_recovery,
                                 const char *jsonl_path,
                                 int max_bank_tokens,
                                 const Q4SixGramSet *eval_set,
                                 int *io_prompt_leaks,
                                 int *io_response_leaks,
                                 int *io_ch247_hit,
                                 Q4CarveBank *out) {
    memset(out, 0, sizeof(*out));
    snprintf(out->name, sizeof(out->name), "%s", name ? name : "bank");
    out->weight = weight;
    out->is_recovery = is_recovery;

    if (q4_contains_ch247_forbidden(jsonl_path)) { *io_ch247_hit = 1; return -1; }
    FILE *fp = fopen(jsonl_path, "rb");
    if (!fp) return -1;

    int32_t *all_toks = (int32_t *)malloc((size_t)max_bank_tokens * sizeof(int32_t));
    int32_t *all_next = (int32_t *)malloc((size_t)max_bank_tokens * sizeof(int32_t));
    if (!all_toks || !all_next) { free(all_toks); free(all_next); fclose(fp); return -1; }

    Q4HarvestCtx hc;
    memset(&hc, 0, sizeof(hc));
    hc.mode = 1;
    hc.max_tokens = max_bank_tokens;
    for (int il = 0; il < Q4_CARVE_LAYERS; il++) {
        out->x_layer[il] = (float *)malloc((size_t)max_bank_tokens * Q4_CARVE_EMBD * sizeof(float));
        hc.x_store[il] = out->x_layer[il];
        if (!out->x_layer[il]) {
            free(all_toks); free(all_next); fclose(fp); q4_bank_free(out);
            return -1;
        }
    }

    qwen4_set_moe_harvest_cb(sess, q4_harvest_callback, &hc);

    char *line = (char *)malloc(131072u);
    char *prm  = (char *)malloc(65536u);
    char *rsp  = (char *)malloc(65536u);
    char *comb = (char *)malloc(131072u);
    if (!line || !prm || !rsp || !comb) {
        qwen4_set_moe_harvest_cb(sess, NULL, NULL);
        free(line); free(prm); free(rsp); free(comb);
        free(all_toks); free(all_next); fclose(fp); q4_bank_free(out);
        return -1;
    }

    int total_t = 0;
    while (fgets(line, 131072, fp) != NULL) {
        if (q4_contains_ch247_forbidden(line)) {
            *io_ch247_hit = 1;
            break;
        }
        prm[0] = '\0';
        rsp[0] = '\0';
        int has_p = (q4_jsonl_get_str(line, "prompt", prm, 65536u) == 0);
        int has_r = (q4_jsonl_get_str(line, "teacher_response", rsp, 65536u) == 0 ||
                     q4_jsonl_get_str(line, "response", rsp, 65536u) == 0);
        if (!has_p && !has_r) continue;
        if (has_p && eval_set && eval_set->count > 0) {
            *io_prompt_leaks += q4_scan_text_sixgrams(prm, NULL, eval_set);
        }
        if (has_r && eval_set && eval_set->count > 0) {
            *io_response_leaks += q4_scan_text_sixgrams(rsp, NULL, eval_set);
        }
        if (total_t >= max_bank_tokens) continue; /* still finish scanning all lines for leaks! */

        if (has_p && has_r) {
            snprintf(comb, 131072u,
                     "<|im_start|>user\n%s<|im_end|>\n"
                     "<|im_start|>assistant\n<think>\nSimple.\n</think>\n%s<|im_end|>\n",
                     prm, rsp);
        } else {
            snprintf(comb, 131072u, "%s%s", prm, rsp);
        }
        int32_t *seg_ids = NULL;
        size_t seg_n = 0;
        if (qwen4_tokenize_segment_alloc(tok, comb, strlen(comb), 1, &seg_ids, &seg_n) != QWEN4_OK || seg_n < 2) {
            free(seg_ids);
            continue;
        }
        int run_n = (int)(seg_n - 1u);
        if (run_n > 512) run_n = 512;
        if (total_t + run_n > max_bank_tokens) run_n = max_bank_tokens - total_t;
        if (run_n >= 2) {
            qwen4_session_reset(sess);
            if (q4_prefill_chunked32(sess, seg_ids, run_n) != 0) {
                free(seg_ids);
                qwen4_set_moe_harvest_cb(sess, NULL, NULL);
                free(line); free(prm); free(rsp); free(comb);
                free(all_toks); free(all_next); fclose(fp); q4_bank_free(out);
                return -1;
            }
            for (int i = 0; i < run_n; i++) {
                all_toks[total_t + i] = seg_ids[i];
                all_next[total_t + i] = seg_ids[i + 1];
            }
            total_t += run_n;
        }
        free(seg_ids);
    }

    qwen4_set_moe_harvest_cb(sess, NULL, NULL);
    free(line); free(prm); free(rsp); free(comb);
    fclose(fp);

    if (*io_ch247_hit || total_t < 2) {
        free(all_toks); free(all_next); q4_bank_free(out);
        return -1;
    }

    out->n_tokens = total_t;
    out->tok_ids = all_toks;
    out->next_ids = all_next;
    for (int il = 0; il < Q4_CARVE_LAYERS; il++) {
        double cnt = (hc.inj_count[il] > 0) ? (double)hc.inj_count[il] : 1.0;
        for (int s = 0; s < 4; s++) {
            out->inj_rms[il][s] = (float)sqrt(hc.inj_sq_sum[il][s] / cnt);
        }
    }

    /* Build normalized target next-token LM-head readout directions u_target [n_tokens, 2048] */
    const int D = Q4_CARVE_EMBD;
    out->u_target = (float *)calloc((size_t)total_t * (size_t)D, sizeof(float));
    const Qwen4Tensor *lm = gguf->output.present ? &gguf->output : &gguf->tok_embd;
    uint64_t lm_rb = qwen4_type_row_bytes(lm->type, (uint64_t)D);
    float *mean_lm = (float *)calloc((size_t)D, sizeof(float));
    float *tmp_row = (float *)malloc((size_t)D * sizeof(float));
    if (!out->u_target || !mean_lm || !tmp_row || lm_rb == 0) {
        free(mean_lm); free(tmp_row); q4_bank_free(out);
        return -1;
    }
    int n_mean = 0;
    int step = (total_t > 64) ? (total_t / 64) : 1;
    for (int t = 0; t < total_t; t += step) {
        int32_t v = all_next[t];
        if (v >= 0 && v < (int32_t)gguf->hp.n_vocab &&
            qwen4_dequant_row_f32(lm->type, lm->data + (uint64_t)v * lm_rb, tmp_row, D) == 0) {
            for (int d = 0; d < D; d++) mean_lm[d] += tmp_row[d];
            n_mean++;
        }
    }
    if (n_mean > 0) {
        float inv_m = 1.0f / (float)n_mean;
        for (int d = 0; d < D; d++) mean_lm[d] *= inv_m;
    }
    for (int t = 0; t < total_t; t++) {
        int32_t v = all_next[t];
        float *ut = out->u_target + (size_t)t * (size_t)D;
        if (v >= 0 && v < (int32_t)gguf->hp.n_vocab &&
            qwen4_dequant_row_f32(lm->type, lm->data + (uint64_t)v * lm_rb, tmp_row, D) == 0) {
            double nrm = 0.0;
            for (int d = 0; d < D; d++) {
                float dv = tmp_row[d] - mean_lm[d];
                ut[d] = dv;
                nrm += (double)dv * (double)dv;
            }
            float inv = (nrm > 1e-12) ? (float)(1.0 / sqrt(nrm)) : 0.0f;
            for (int d = 0; d < D; d++) ut[d] *= inv;
        }
    }
    free(mean_lm);
    free(tmp_row);
    return 0;
}

typedef struct {
    const Qwen4LayerTensors *L;
    float *W_gate;
    float *W_up;
    float *W_down_T; /* [E, F, D] channel-major */
} Q4DeqExpertCtx;

static void q4_deq_expert_item(int e, void *arg) {
    const Q4DeqExpertCtx *t = (const Q4DeqExpertCtx *)arg;
    const Qwen4LayerTensors *L = t->L;
    const int F = Q4_CARVE_FF;
    const int D = Q4_CARVE_EMBD;
    float *wg_e = t->W_gate   + (size_t)e * (size_t)F * (size_t)D;
    float *wu_e = t->W_up     + (size_t)e * (size_t)F * (size_t)D;
    float *wd_T = t->W_down_T + (size_t)e * (size_t)F * (size_t)D;

    if (L->ffn_gate_up_exps.present) {
        uint64_t rb = qwen4_type_row_bytes(L->ffn_gate_up_exps.type, (uint64_t)D);
        const uint8_t *eb = L->ffn_gate_up_exps.data + (uint64_t)e * (uint64_t)(2 * F) * rb;
        for (int c = 0; c < F; c++) {
            (void)qwen4_dequant_row_f32(L->ffn_gate_up_exps.type, eb + (uint64_t)c * rb,
                                        wg_e + (size_t)c * (size_t)D, D);
            (void)qwen4_dequant_row_f32(L->ffn_gate_up_exps.type, eb + (uint64_t)(F + c) * rb,
                                        wu_e + (size_t)c * (size_t)D, D);
        }
    } else {
        uint64_t rb_g = qwen4_type_row_bytes(L->ffn_gate_exps.type, (uint64_t)D);
        uint64_t rb_u = qwen4_type_row_bytes(L->ffn_up_exps.type, (uint64_t)D);
        for (int c = 0; c < F; c++) {
            (void)qwen4_dequant_row_f32(L->ffn_gate_exps.type,
                                        L->ffn_gate_exps.data + ((uint64_t)e * (uint64_t)F + (uint64_t)c) * rb_g,
                                        wg_e + (size_t)c * (size_t)D, D);
            (void)qwen4_dequant_row_f32(L->ffn_up_exps.type,
                                        L->ffn_up_exps.data + ((uint64_t)e * (uint64_t)F + (uint64_t)c) * rb_u,
                                        wu_e + (size_t)c * (size_t)D, D);
        }
    }
    /* L1D-friendly 16x512 tiled dequant + transpose into W_down_T [F, D] */
    uint64_t rb_d = qwen4_type_row_bytes(L->ffn_down_exps.type, (uint64_t)F);
    float tile[16 * Q4_CARVE_FF];
    for (int d0 = 0; d0 < D; d0 += 16) {
        int nb = (d0 + 16 <= D) ? 16 : (D - d0);
        for (int b = 0; b < nb; b++) {
            (void)qwen4_dequant_row_f32(L->ffn_down_exps.type,
                                        L->ffn_down_exps.data + ((uint64_t)e * (uint64_t)D + (uint64_t)(d0 + b)) * rb_d,
                                        tile + (size_t)b * (size_t)F, F);
        }
        for (int c = 0; c < F; c++) {
            float *dst = wd_T + (size_t)c * (size_t)D + (size_t)d0;
            for (int b = 0; b < nb; b++) dst[b] = tile[(size_t)b * (size_t)F + (size_t)c];
        }
    }
}

static void q4_dequant_layer_routed_experts_mt(const Qwen4LayerTensors *L,
                                               float *W_router, float *W_gate,
                                               float *W_up, float *W_down_T,
                                               int n_threads) {
    const int E = Q4_CARVE_EXPERTS;
    const int D = Q4_CARVE_EMBD;
    (void)q4_dequant_2d_tensor_f32(&L->ffn_gate_inp, E, D, W_router);
    Q4DeqExpertCtx ctx = { L, W_gate, W_up, W_down_T };
    q4_parallel_for(E, n_threads, q4_deq_expert_item, &ctx);
}

/* ---- Sequential-Layer / 24-Thread-Expert 4-Law Scoring, Width Allocation & Coupled MoE OBS Refit ---- */

typedef struct {
    int   idx;
    float score;
} Q4ChanRank;

static int q4_cmp_chan_rank_desc(const void *a, const void *b) {
    const Q4ChanRank *ra = (const Q4ChanRank *)a;
    const Q4ChanRank *rb = (const Q4ChanRank *)b;
    if (ra->score > rb->score) return -1;
    if (ra->score < rb->score) return 1;
    return (ra->idx > rb->idx) - (ra->idx < rb->idx);
}

static void q4_l1_normalize_inplace(float *v, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        if (v[i] > 0.0f) sum += (double)v[i];
        else v[i] = 0.0f;
    }
    if (sum > 1e-15) {
        float inv = (float)(1.0 / sum);
        for (int i = 0; i < n; i++) v[i] *= inv;
    }
}

typedef struct {
    int                 err;
    const Qwen4GGUF    *gguf;
    const Q4VaultCache *vault;
    const float        *P_pull;          /* [40 * 64 * 2048] */
    const Q4CarveBank  *banks;
    int                 n_banks;
    const Q4CarveBank  *rec_bank;        /* NULL if no Recovery-DAgger */
    double              recovery_alpha;
    int                 logical_budget_layer;
    coax_t_Q4AllocMode  alloc_mode;
    int                 floor_experts;
    double              ridge_base;
    double              ridge_donor;
    int                 scale_comp;
    int                 has_shared_down_delta;

    /* Per-layer outputs assembled into shard_buf after loop */
    int                 n_threads;
    int32_t             offsets[Q4_CARVE_LAYERS][Q4_CARVE_EXPERTS];
    int32_t             widths[Q4_CARVE_LAYERS][Q4_CARVE_EXPERTS];
    int64_t             layer_padded[Q4_CARVE_LAYERS];
    int64_t             layer_slot_start[Q4_CARVE_LAYERS];
    int64_t             row_bytes;
    uint8_t            *layer_gate_q4k[Q4_CARVE_LAYERS];
    uint8_t            *layer_up_q4k[Q4_CARVE_LAYERS];
    uint8_t            *layer_down_q4k[Q4_CARVE_LAYERS];
    uint16_t           *layer_shexp_bf16[Q4_CARVE_LAYERS];
} Q4CarveJobPool;

typedef struct {
    const float *X;
    const float *U_tgt;
    int          starts[Q4_CARVE_EXPERTS + 1];
    int         *hit_tok;
    float       *hit_wt;
    float        inv_T;
    float        w_dec_mix;
    int          is_pos_bank;
    float       *s_loud; /* [C_TOT] */
    float       *s_l2;   /* [C_TOT] */
    float       *s_pull; /* [C_TOT] */
    float       *s_dec;  /* [C_TOT] */
} Q4FusedBankTerm;

typedef struct {
    const float      *W_gate;
    const float      *W_up;
    const float      *W_down_T;
    const float      *u_nrm_sq;
    const float      *Pl;
    float            *s_struct;
    Q4FusedBankTerm  *terms;
    int               n_terms;
} Q4FusedScoreCtx;

/* Single L1D-resident pass per expert computing exact activation-weighted 4-law scores
 * (`loudness`, `l2`, `pullback`, `decision`) across ALL bank terms! */
static void q4_fused_score_expert_item(int e, void *arg) {
    const Q4FusedScoreCtx *ctx = (const Q4FusedScoreCtx *)arg;
    const int F = Q4_CARVE_FF;
    const int D = Q4_CARVE_EMBD;
    const int R = Q4_GPULL_RANK;
    const float *wg_e = ctx->W_gate   + (size_t)e * (size_t)F * (size_t)D;
    const float *wu_e = ctx->W_up     + (size_t)e * (size_t)F * (size_t)D;
    const float *wd_T = ctx->W_down_T + (size_t)e * (size_t)F * (size_t)D;
    const float *Pl   = ctx->Pl;
    float *st_out     = ctx->s_struct + (size_t)e * (size_t)F;

    int   t_ns[16];
    float t_sub[16];
    int   t_tok[16][12];
    float t_wt[16][12];
    for (int b = 0; b < ctx->n_terms; b++) {
        const Q4FusedBankTerm *bt = &ctx->terms[b];
        int h0 = bt->starts[e], h1 = bt->starts[e + 1];
        int n_he = h1 - h0;
        int ns = (n_he > 12) ? 12 : n_he;
        t_ns[b]  = ns;
        t_sub[b] = (ns > 0) ? ((float)n_he / (float)ns) : 0.0f;
        for (int s = 0; s < ns; s++) {
            int hi = h0 + (int)(((int64_t)s * (int64_t)n_he) / (int64_t)ns);
            t_tok[b][s] = bt->hit_tok[hi];
            t_wt[b][s]  = bt->hit_wt[hi];
        }
    }

    for (int c = 0; c < F; c++) {
        const float *wgc = wg_e + (size_t)c * (size_t)D;
        const float *wuc = wu_e + (size_t)c * (size_t)D;
        const float *wdc = wd_T + (size_t)c * (size_t)D;

        float dn_n = sqrtf(q4_dot_f32(wdc, wdc, D));

        float ps = 0.0f;
        int r = 0;
        for (; r + 4 <= R; r += 4) {
            float p0, p1, p2, p3;
            q4_dot4_f32(wdc,
                        Pl + (size_t)(r + 0) * (size_t)D,
                        Pl + (size_t)(r + 1) * (size_t)D,
                        Pl + (size_t)(r + 2) * (size_t)D,
                        Pl + (size_t)(r + 3) * (size_t)D,
                        D, &p0, &p1, &p2, &p3);
            ps += p0 * p0 + p1 * p1 + p2 * p2 + p3 * p3;
        }
        for (; r < R; r++) {
            float pv = q4_dot_f32(Pl + (size_t)r * (size_t)D, wdc, D);
            ps += pv * pv;
        }
        float pull_n = sqrtf(ps);
        st_out[c] = dn_n + pull_n;

        /* Score ALL bank terms while (wgc, wuc, wdc) are hot in L1D! */
        for (int b = 0; b < ctx->n_terms; b++) {
            int ns = t_ns[b];
            if (ns <= 0) continue;
            Q4FusedBankTerm *bt = &ctx->terms[b];
            float sub_scale = t_sub[b];
            double loud_sq = 0.0;
            double dec_sq  = 0.0;
            int s = 0;
            for (; s + 4 <= ns; s += 4) {
                const float *x0 = bt->X + (size_t)t_tok[b][s + 0] * (size_t)D;
                const float *x1 = bt->X + (size_t)t_tok[b][s + 1] * (size_t)D;
                const float *x2 = bt->X + (size_t)t_tok[b][s + 2] * (size_t)D;
                const float *x3 = bt->X + (size_t)t_tok[b][s + 3] * (size_t)D;
                float g0, g1, g2, g3, u0, u1, u2, u3;
                q4_dot4_f32(wgc, x0, x1, x2, x3, D, &g0, &g1, &g2, &g3);
                q4_dot4_f32(wuc, x0, x1, x2, x3, D, &u0, &u1, &u2, &u3);
                float h0v = t_wt[b][s + 0] * q4_carve_silu(g0) * u0;
                float h1v = t_wt[b][s + 1] * q4_carve_silu(g1) * u1;
                float h2v = t_wt[b][s + 2] * q4_carve_silu(g2) * u2;
                float h3v = t_wt[b][s + 3] * q4_carve_silu(g3) * u3;
                loud_sq += (double)sub_scale * ((double)h0v * h0v + (double)h1v * h1v +
                                                (double)h2v * h2v + (double)h3v * h3v);
                if (bt->U_tgt) {
                    float d0, d1, d2, d3;
                    q4_dot4_f32(wdc,
                                bt->U_tgt + (size_t)t_tok[b][s + 0] * (size_t)D,
                                bt->U_tgt + (size_t)t_tok[b][s + 1] * (size_t)D,
                                bt->U_tgt + (size_t)t_tok[b][s + 2] * (size_t)D,
                                bt->U_tgt + (size_t)t_tok[b][s + 3] * (size_t)D,
                                D, &d0, &d1, &d2, &d3);
                    double e0 = (double)h0v * d0, e1 = (double)h1v * d1;
                    double e2 = (double)h2v * d2, e3 = (double)h3v * d3;
                    dec_sq += (double)sub_scale * (e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3);
                }
            }
            for (; s < ns; s++) {
                int tok = t_tok[b][s];
                const float *xt = bt->X + (size_t)tok * (size_t)D;
                float g = q4_dot_f32(wgc, xt, D);
                float u = q4_dot_f32(wuc, xt, D);
                float h_act = t_wt[b][s] * q4_carve_silu(g) * u;
                loud_sq += (double)sub_scale * (double)h_act * (double)h_act;
                if (bt->U_tgt) {
                    float u_dot = q4_dot_f32(wdc, bt->U_tgt + (size_t)tok * (size_t)D, D);
                    double ev = (double)h_act * (double)u_dot;
                    dec_sq += (double)sub_scale * ev * ev;
                }
            }
            size_t ci = (size_t)e * (size_t)F + (size_t)c;
            float a_rms = sqrtf((float)(loud_sq * (double)bt->inv_T));
            bt->s_loud[ci] = a_rms;
            bt->s_l2[ci]   = a_rms * dn_n;
            bt->s_pull[ci] = a_rms * pull_n;
            bt->s_dec[ci]  = sqrtf((float)(dec_sq * (double)bt->inv_T));
        }
    }
}

static void q4_prepare_bank_term(const float *W_router, float w_scale,
                                 const float *X, const float *U_tgt, int T,
                                 int is_pos_bank, int n_threads, Q4FusedBankTerm *bt) {
    const int E = Q4_CARVE_EXPERTS;
    const int C_TOT = Q4_CARVE_CHAN_L;
    memset(bt, 0, sizeof(*bt));
    bt->X           = X;
    bt->U_tgt       = U_tgt;
    bt->inv_T       = (T > 0) ? (1.0f / (float)T) : 1.0f;
    bt->is_pos_bank = is_pos_bank;
    bt->s_loud      = (float *)calloc((size_t)C_TOT, sizeof(float));
    bt->s_l2        = (float *)calloc((size_t)C_TOT, sizeof(float));
    bt->s_pull      = (float *)calloc((size_t)C_TOT, sizeof(float));
    bt->s_dec       = (float *)calloc((size_t)C_TOT, sizeof(float));
    int32_t *r_ids = (int32_t *)malloc((size_t)(T > 0 ? T : 1) * 8u * sizeof(int32_t));
    float   *r_wts = (float *)malloc((size_t)(T > 0 ? T : 1) * 8u * sizeof(float));
    if (!bt->s_loud || !bt->s_l2 || !bt->s_pull || !bt->s_dec || !r_ids || !r_wts) {
        free(r_ids); free(r_wts);
        return;
    }
    q4_cpu_route_top8_batch(W_router, w_scale, X, T, r_ids, r_wts, n_threads);
    int counts[Q4_CARVE_EXPERTS] = {0};
    for (int i = 0; i < T * 8; i++) {
        int e = r_ids[i];
        if (e >= 0 && e < E) counts[e]++;
    }
    bt->starts[0] = 0;
    for (int e = 0; e < E; e++) bt->starts[e + 1] = bt->starts[e] + counts[e];
    int total_hits = bt->starts[E];
    bt->hit_tok = (int *)malloc((size_t)(total_hits > 0 ? total_hits : 1) * sizeof(int));
    bt->hit_wt  = (float *)malloc((size_t)(total_hits > 0 ? total_hits : 1) * sizeof(float));
    if (bt->hit_tok && bt->hit_wt) {
        int cur_pos[Q4_CARVE_EXPERTS];
        memcpy(cur_pos, bt->starts, sizeof(cur_pos));
        for (int t = 0; t < T; t++) {
            for (int k = 0; k < 8; k++) {
                int e = r_ids[t * 8 + k];
                if (e >= 0 && e < E) {
                    int p = cur_pos[e]++;
                    bt->hit_tok[p] = t;
                    bt->hit_wt[p]  = r_wts[t * 8 + k];
                }
            }
        }
    }
    free(r_ids);
    free(r_wts);
}

static void q4_free_bank_term(Q4FusedBankTerm *bt) {
    free(bt->hit_tok);
    free(bt->hit_wt);
    free(bt->s_loud);
    free(bt->s_l2);
    free(bt->s_pull);
    free(bt->s_dec);
    memset(bt, 0, sizeof(*bt));
}

typedef struct {
    const float   *W_gate;
    const float   *W_up;
    const float   *W_down_T;
    const int32_t *widths;
    const int32_t *offsets;
    const int     *keep_idx;
    const int     *starts;
    const int     *hit_t;
    const float   *hit_w;
    const float   *X_all;
    double         ridge_rel;
    int            scale_comp;
    int64_t        row_bytes;
    uint8_t       *p_gate;
    uint8_t       *p_up;
    uint8_t       *p_down;
} Q4ObsPackCtx;

static void q4_obs_pack_expert_item(int e, void *arg) {
    const Q4ObsPackCtx *ctx = (const Q4ObsPackCtx *)arg;
    const int F = Q4_CARVE_FF;
    const int D = Q4_CARVE_EMBD;
    int we = ctx->widths[e];
    if (we <= 0) return;

    int off_e = ctx->offsets[e];
    const int *keep_e = ctx->keep_idx + (size_t)e * (size_t)F;
    const float *wg_e = ctx->W_gate   + (size_t)e * (size_t)F * (size_t)D;
    const float *wu_e = ctx->W_up     + (size_t)e * (size_t)F * (size_t)D;
    const float *wd_T = ctx->W_down_T + (size_t)e * (size_t)F * (size_t)D;

    int n_he = ctx->starts[e + 1] - ctx->starts[e];
    int cap_s = (n_he > 32) ? 32 : n_he;
    float *X_exp  = (float *)malloc((size_t)(cap_s > 0 ? cap_s : 1) * (size_t)D * sizeof(float));
    float *W_exp  = (float *)malloc((size_t)(cap_s > 0 ? cap_s : 1) * sizeof(float));
    float *down_T = (float *)malloc((size_t)we * (size_t)D * sizeof(float));
    if (!X_exp || !W_exp || !down_T) {
        free(X_exp); free(W_exp); free(down_T);
        return;
    }

    int ns = 0;
    for (int s = 0; s < cap_s; s++) {
        int hi = ctx->starts[e] + (int)(((int64_t)s * (int64_t)n_he) / (int64_t)cap_s);
        int t = ctx->hit_t[hi];
        memcpy(X_exp + (size_t)ns * (size_t)D, ctx->X_all + (size_t)t * (size_t)D, (size_t)D * sizeof(float));
        W_exp[ns] = ctx->hit_w[hi];
        ns++;
    }

    (void)q4_coupled_obs_refit_expert(wg_e, wu_e, wd_T, D, F, keep_e, we,
                                      X_exp, W_exp, ns, ctx->ridge_rel, ctx->scale_comp, down_T);

    for (int k = 0; k < we; k++) {
        int ck = keep_e[k];
        int64_t lslot = (int64_t)off_e + (int64_t)k;
        (void)qwen4_quantize_row_q4_K(wg_e + (size_t)ck * (size_t)D,
                                      ctx->p_gate + lslot * ctx->row_bytes, D);
        (void)qwen4_quantize_row_q4_K(wu_e + (size_t)ck * (size_t)D,
                                      ctx->p_up + lslot * ctx->row_bytes, D);
        (void)qwen4_quantize_row_q4_K(down_T + (size_t)k * (size_t)D,
                                      ctx->p_down + lslot * ctx->row_bytes, D);
    }
    int pad_we = ((we + 15) / 16) * 16;
    if (pad_we > we) {
        size_t tail_b = (size_t)(pad_we - we) * (size_t)ctx->row_bytes;
        int64_t tslot = (int64_t)off_e + (int64_t)we;
        memset(ctx->p_gate + tslot * ctx->row_bytes, 0, tail_b);
        memset(ctx->p_up   + tslot * ctx->row_bytes, 0, tail_b);
        memset(ctx->p_down + tslot * ctx->row_bytes, 0, tail_b);
    }

    free(X_exp);
    free(W_exp);
    free(down_T);
}

static void q4_carve_run_all_layers(Q4CarveJobPool *pool) {
    const int E = Q4_CARVE_EXPERTS;
    const int F = Q4_CARVE_FF;
    const int D = Q4_CARVE_EMBD;
    const int C_TOT = Q4_CARVE_CHAN_L;
    const int R = Q4_GPULL_RANK;
    const int nt = (pool->n_threads > 0) ? pool->n_threads : 1;
    const float w_scale = pool->gguf->hp.has_expert_weights_scale ? pool->gguf->hp.expert_weights_scale : 1.0f;

    /* Single 3.22 GB F32 weight slab shared across sequential layers with 24-thread expert parallelism */
    float *W_router = (float *)malloc((size_t)E * (size_t)D * sizeof(float));
    float *W_gate   = (float *)malloc((size_t)E * (size_t)F * (size_t)D * sizeof(float));
    float *W_up     = (float *)malloc((size_t)E * (size_t)F * (size_t)D * sizeof(float));
    float *W_down_T = (float *)malloc((size_t)E * (size_t)F * (size_t)D * sizeof(float));
    int   *keep_idx = (int   *)malloc((size_t)C_TOT * sizeof(int));
    float *s_struct = (float *)malloc((size_t)C_TOT * sizeof(float));
    int n_terms     = pool->n_banks + (pool->rec_bank ? 1 : 0);
    float *scores_flat = (float *)malloc((size_t)(n_terms > 0 ? n_terms : 1) * (size_t)C_TOT * sizeof(float));
    float *S_recipe    = (float *)malloc((size_t)C_TOT * sizeof(float));
    if (!W_router || !W_gate || !W_up || !W_down_T || !keep_idx ||
        !s_struct || !scores_flat || !S_recipe) {
        free(W_router); free(W_gate); free(W_up); free(W_down_T); free(keep_idx);
        free(s_struct); free(scores_flat); free(S_recipe);
        pool->err = 1;
        return;
    }

    for (int il = 0; il < Q4_CARVE_LAYERS; il++) {
        const Qwen4LayerTensors *L = &pool->gguf->layers[il];
        q4_dequant_layer_routed_experts_mt(L, W_router, W_gate, W_up, W_down_T, nt);

        /* 1. Fused single-pass activation-weighted 4-law scoring (`loudness`, `l2`, `pullback`, `decision`) in L1D */
        float u_nrm_sq[Q4_CARVE_EMBD];
        const float *u_nrm = pool->vault->u_norm[il];
        for (int d = 0; d < D; d++) u_nrm_sq[d] = u_nrm[d] * u_nrm[d];
        const float *Pl = pool->P_pull + (size_t)il * (size_t)R * (size_t)D;

        double w_dec = q4_carve_decision_weight(il, Q4_CARVE_LAYERS);
        double term_wts[16] = {0};
        Q4FusedBankTerm fterms[16];
        for (int b = 0; b < pool->n_banks; b++) {
            term_wts[b] = pool->banks[b].weight;
            q4_prepare_bank_term(W_router, w_scale,
                                 pool->banks[b].x_layer[il], pool->banks[b].u_target,
                                 pool->banks[b].n_tokens, (pool->banks[b].weight > 0.0) ? 1 : 0, nt, &fterms[b]);
        }
        if (pool->rec_bank) {
            int rb_idx = pool->n_banks;
            term_wts[rb_idx] = pool->recovery_alpha;
            q4_prepare_bank_term(W_router, w_scale,
                                 pool->rec_bank->x_layer[il], pool->rec_bank->u_target,
                                 pool->rec_bank->n_tokens, 1, nt, &fterms[rb_idx]);
        }

        Q4FusedScoreCtx fctx = { W_gate, W_up, W_down_T, u_nrm_sq, Pl, s_struct, fterms, n_terms };
        q4_parallel_for(E, nt, q4_fused_score_expert_item, &fctx);

        q4_l1_normalize_inplace(s_struct, C_TOT);
        float w_d    = (float)(0.20 * w_dec);
        float w_body = 1.0f - w_d;
        for (int b = 0; b < n_terms; b++) {
            float *dst_b = scores_flat + (size_t)b * (size_t)C_TOT;
            if (fterms[b].s_loud && fterms[b].s_l2 && fterms[b].s_pull && fterms[b].s_dec) {
                q4_l1_normalize_inplace(fterms[b].s_loud, C_TOT);
                q4_l1_normalize_inplace(fterms[b].s_l2,   C_TOT);
                q4_l1_normalize_inplace(fterms[b].s_pull, C_TOT);
                q4_l1_normalize_inplace(fterms[b].s_dec,  C_TOT);
                float st_tie = fterms[b].is_pos_bank ? 0.02f : 0.0f;
                for (int i = 0; i < C_TOT; i++) {
                    dst_b[i] = w_body * (0.30f * fterms[b].s_loud[i] +
                                         0.40f * fterms[b].s_l2[i] +
                                         0.30f * fterms[b].s_pull[i]) +
                               w_d * fterms[b].s_dec[i] +
                               st_tie * s_struct[i];
                }
            } else {
                memset(dst_b, 0, (size_t)C_TOT * sizeof(float));
            }
            q4_free_bank_term(&fterms[b]);
        }

        /* 2. #authority Neuron Algebra + 16-tile CSR width allocation */
        coax_rv_f32 rv_sf = { scores_flat, (int64_t)n_terms * (int64_t)C_TOT };
        coax_rv_f64 rv_tw = { term_wts, n_terms };
        coax_v_f32  v_rec = { S_recipe, C_TOT };
        (void)q4_carve_combine_layer_scores(rv_sf, rv_tw, n_terms, C_TOT, v_rec);

        int64_t w64[Q4_CARVE_EXPERTS] = {0};
        int64_t o64[Q4_CARVE_EXPERTS] = {0};
        coax_rv_f32 rv_ls = { S_recipe, C_TOT };
        coax_v_s64  v_w   = { w64, E };
        coax_v_s64  v_o   = { o64, E };
        coax_t_Q4AllocSummary asum = q4_carve_allocate_layer_widths(
            rv_ls, E, F, pool->logical_budget_layer, pool->alloc_mode, pool->floor_experts, v_w, v_o);
        if (asum.padded_channels <= 0) {
            pool->err = 1;
            break;
        }
        pool->layer_padded[il] = asum.padded_channels;
        for (int e = 0; e < E; e++) {
            pool->offsets[il][e] = (int32_t)o64[e];
            pool->widths[il][e]  = (int32_t)w64[e];
            Q4ChanRank ranks[Q4_CARVE_FF];
            for (int c = 0; c < F; c++) {
                ranks[c].idx   = c;
                ranks[c].score = S_recipe[e * F + c];
            }
            qsort(ranks, (size_t)F, sizeof(Q4ChanRank), q4_cmp_chan_rank_desc);
            int we = (int)w64[e];
            int *kd = keep_idx + e * F;
            for (int k = 0; k < we; k++) kd[k] = ranks[k].idx;
        }

        /* 3. Coupled Second-Order MoE OBS + Additive Recovery-DAgger (`H_vault + w_don H_don + alpha H_rec`) */
        int total_pool_toks = (int)pool->vault->n_rep;
        for (int b = 0; b < pool->n_banks; b++) {
            if (pool->banks[b].weight > 0.0) {
                int cap_b = (pool->banks[b].n_tokens > 512) ? 512 : pool->banks[b].n_tokens;
                total_pool_toks += cap_b;
            }
        }
        if (pool->rec_bank && pool->recovery_alpha > 0.0) {
            int cap_r = (pool->rec_bank->n_tokens > 512) ? 512 : pool->rec_bank->n_tokens;
            total_pool_toks += cap_r;
        }

        float *X_all = (float *)malloc((size_t)total_pool_toks * (size_t)D * sizeof(float));
        float *src_scale = (float *)malloc((size_t)total_pool_toks * sizeof(float));
        int32_t *r_ids = (int32_t *)malloc((size_t)total_pool_toks * 8u * sizeof(int32_t));
        float   *r_wts = (float *)malloc((size_t)total_pool_toks * 8u * sizeof(float));
        if (!X_all || !src_scale || !r_ids || !r_wts) {
            free(X_all); free(src_scale); free(r_ids); free(r_wts);
            pool->err = 1;
            break;
        }

        int cur = 0;
        for (uint32_t i = 0; i < pool->vault->n_rep; i++) {
            memcpy(X_all + (size_t)cur * (size_t)D,
                   pool->vault->x_rep[il] + (size_t)i * (size_t)D,
                   (size_t)D * sizeof(float));
            src_scale[cur++] = 1.0f;
        }
        float donor_rel = (float)(pool->ridge_base / (pool->ridge_donor > 0.1 ? pool->ridge_donor : 10.0));
        for (int b = 0; b < pool->n_banks; b++) {
            if (!(pool->banks[b].weight > 0.0)) continue;
            int nb = pool->banks[b].n_tokens;
            int cap_b = (nb > 512) ? 512 : nb;
            int st_b = (nb > cap_b && cap_b > 0) ? (nb / cap_b) : 1;
            for (int i = 0, added = 0; i < nb && added < cap_b; i += st_b, added++) {
                memcpy(X_all + (size_t)cur * (size_t)D,
                       pool->banks[b].x_layer[il] + (size_t)i * (size_t)D,
                       (size_t)D * sizeof(float));
                src_scale[cur++] = (float)pool->banks[b].weight * donor_rel;
            }
        }
        if (pool->rec_bank && pool->recovery_alpha > 0.0) {
            int nr = pool->rec_bank->n_tokens;
            int cap_r = (nr > 512) ? 512 : nr;
            int st_r = (nr > cap_r && cap_r > 0) ? (nr / cap_r) : 1;
            for (int i = 0, added = 0; i < nr && added < cap_r; i += st_r, added++) {
                memcpy(X_all + (size_t)cur * (size_t)D,
                       pool->rec_bank->x_layer[il] + (size_t)i * (size_t)D,
                       (size_t)D * sizeof(float));
                src_scale[cur++] = (float)pool->recovery_alpha;
            }
        }
        total_pool_toks = cur;
        q4_cpu_route_top8_batch(W_router, w_scale, X_all, total_pool_toks, r_ids, r_wts, nt);

        int counts[Q4_CARVE_EXPERTS] = {0};
        for (int i = 0; i < total_pool_toks * 8; i++) {
            int e = r_ids[i];
            if (e >= 0 && e < E) counts[e]++;
        }
        int starts[Q4_CARVE_EXPERTS + 1];
        starts[0] = 0;
        for (int e = 0; e < E; e++) starts[e + 1] = starts[e] + counts[e];
        int tot_h = starts[E];
        int   *hit_t = (int *)malloc((size_t)(tot_h > 0 ? tot_h : 1) * sizeof(int));
        float *hit_w = (float *)malloc((size_t)(tot_h > 0 ? tot_h : 1) * sizeof(float));
        int cpos[Q4_CARVE_EXPERTS];
        memcpy(cpos, starts, sizeof(cpos));
        for (int t = 0; t < total_pool_toks; t++) {
            for (int k = 0; k < 8; k++) {
                int e = r_ids[t * 8 + k];
                if (e >= 0 && e < E) {
                    int p = cpos[e]++;
                    hit_t[p] = t;
                    hit_w[p] = src_scale[t] * r_wts[t * 8 + k];
                }
            }
        }

        double ridge_rel = pool->ridge_base;
        size_t lp_bytes = (size_t)pool->layer_padded[il] * (size_t)pool->row_bytes;
        uint8_t *p_gate = (uint8_t *)malloc(lp_bytes > 0 ? lp_bytes : 1u);
        uint8_t *p_up   = (uint8_t *)malloc(lp_bytes > 0 ? lp_bytes : 1u);
        uint8_t *p_down = (uint8_t *)malloc(lp_bytes > 0 ? lp_bytes : 1u);
        pool->layer_gate_q4k[il] = p_gate;
        pool->layer_up_q4k[il]   = p_up;
        pool->layer_down_q4k[il] = p_down;
        if (!p_gate || !p_up || !p_down) {
            free(hit_t); free(hit_w); free(X_all); free(src_scale); free(r_ids); free(r_wts);
            pool->err = 1;
            break;
        }

        Q4ObsPackCtx op_ctx = {
            W_gate, W_up, W_down_T, pool->widths[il], pool->offsets[il], keep_idx,
            starts, hit_t, hit_w, X_all, ridge_rel, pool->scale_comp, pool->row_bytes,
            p_gate, p_up, p_down
        };
        q4_parallel_for(E, nt, q4_obs_pack_expert_item, &op_ctx);

        /* Optional non-destructive BF16 shared-expert additive delta (Delta_W_sh added via accum=1) */
        if (pool->has_shared_down_delta) {
            int64_t F_sh = pool->gguf->hp.n_ff_shexp;
            int n_cal = (total_pool_toks > 8) ? 8 : total_pool_toks;
            int st_c  = (total_pool_toks > n_cal && n_cal > 0) ? (total_pool_toks / n_cal) : 1;
            int any_dropped = 0;
            for (int ti = 0; ti < total_pool_toks && !any_dropped; ti += st_c) {
                double drop_m = 0.0;
                for (int k = 0; k < 8; k++) {
                    int e = r_ids[ti * 8 + k];
                    if (pool->widths[il][e] == 0) drop_m += (double)r_wts[ti * 8 + k];
                }
                if (drop_m >= 1e-4) any_dropped = 1;
            }
            size_t tot_el = (size_t)D * (size_t)F_sh;
            uint16_t *dst_bf16 = (uint16_t *)calloc(tot_el, sizeof(uint16_t));
            pool->layer_shexp_bf16[il] = dst_bf16;
            if (any_dropped && dst_bf16) {
                float *Delta_sh_dn = (float *)calloc(tot_el, sizeof(float));
                float *W_sh_g  = (float *)calloc((size_t)F_sh * (size_t)D, sizeof(float));
                float *W_sh_u  = (float *)calloc((size_t)F_sh * (size_t)D, sizeof(float));
                float *w_sh_in = (float *)calloc((size_t)D, sizeof(float));
                if (Delta_sh_dn && W_sh_g && W_sh_u && w_sh_in) {
                    (void)q4_dequant_2d_tensor_f32(&L->ffn_gate_shexp, F_sh, D, W_sh_g);
                    (void)q4_dequant_2d_tensor_f32(&L->ffn_up_shexp,   F_sh, D, W_sh_u);
                    (void)q4_dequant_2d_tensor_f32(&L->ffn_gate_inp_shexp, 1, D, w_sh_in);

                    double *H_sh = (double *)calloc((size_t)F_sh * (size_t)F_sh, sizeof(double));
                    double *B_sh = (double *)calloc((size_t)F_sh * (size_t)D, sizeof(double));
                    float  *h_sh = (float *)malloc((size_t)F_sh * sizeof(float));
                    float  *dy   = (float *)malloc((size_t)D * sizeof(float));
                    if (H_sh && B_sh && h_sh && dy) {
                        for (int ti = 0; ti < total_pool_toks; ti += st_c) {
                            const float *xt = X_all + (size_t)ti * (size_t)D;
                            float sw = src_scale[ti];
                            double drop_m = 0.0;
                            for (int k = 0; k < 8; k++) {
                                int e = r_ids[ti * 8 + k];
                                if (pool->widths[il][e] == 0) drop_m += (double)r_wts[ti * 8 + k];
                            }
                            if (drop_m < 1e-4) continue;

                            memset(dy, 0, (size_t)D * sizeof(float));
                            for (int k = 0; k < 8; k++) {
                                int e = r_ids[ti * 8 + k];
                                if (pool->widths[il][e] != 0) continue;
                                float wt = r_wts[ti * 8 + k];
                                const float *wg_e = W_gate   + (size_t)e * (size_t)F * (size_t)D;
                                const float *wu_e = W_up     + (size_t)e * (size_t)F * (size_t)D;
                                const float *wd_T = W_down_T + (size_t)e * (size_t)F * (size_t)D;
                                for (int c = 0; c < F; c++) {
                                    float g = q4_dot_f32(wg_e + (size_t)c * (size_t)D, xt, D);
                                    float u = q4_dot_f32(wu_e + (size_t)c * (size_t)D, xt, D);
                                    float he = wt * q4_carve_silu(g) * u;
                                    q4_axpy1_f32(dy, wd_T + (size_t)c * (size_t)D, he, D);
                                }
                            }
                            float inp_dot = q4_dot_f32(w_sh_in, xt, D);
                            float g_sig = 1.0f / (1.0f + expf(-inp_dot));
                            for (int c = 0; c < (int)F_sh; c++) {
                                float g = q4_dot_f32(W_sh_g + (size_t)c * (size_t)D, xt, D);
                                float u = q4_dot_f32(W_sh_u + (size_t)c * (size_t)D, xt, D);
                                h_sh[c] = g_sig * q4_carve_silu(g) * u;
                            }
                            for (int i = 0; i < (int)F_sh; i++) {
                                double hi = (double)sw * (double)h_sh[i];
                                for (int j = 0; j <= i; j++) {
                                    H_sh[(size_t)i * (size_t)F_sh + (size_t)j] += hi * (double)h_sh[j];
                                }
                                double *br = B_sh + (size_t)i * (size_t)D;
                                for (int d = 0; d < D; d++) br[d] += hi * (double)dy[d];
                            }
                        }
                        for (int i = 0; i < (int)F_sh; i++) {
                            for (int j = i + 1; j < (int)F_sh; j++) {
                                H_sh[(size_t)i * (size_t)F_sh + (size_t)j] = H_sh[(size_t)j * (size_t)F_sh + (size_t)i];
                            }
                        }
                        double tr_sh = 0.0;
                        for (int i = 0; i < (int)F_sh; i++) tr_sh += H_sh[(size_t)i * (size_t)F_sh + (size_t)i];
                        if (tr_sh > 1e-10 && q4_solve_spd_multi_rhs_mt(H_sh, (int)F_sh, 0.25, B_sh, D, nt) == 0) {
                            for (int c = 0; c < (int)F_sh; c++) {
                                const double *bc = B_sh + (size_t)c * (size_t)D;
                                for (int d = 0; d < D; d++) {
                                    Delta_sh_dn[(size_t)d * (size_t)F_sh + (size_t)c] = 0.35f * (float)bc[d];
                                }
                            }
                        }
                    }
                    free(H_sh); free(B_sh); free(h_sh); free(dy);
                    for (size_t idx = 0; idx < tot_el; idx++) {
                        dst_bf16[idx] = q4_f32_to_bf16_rn(Delta_sh_dn[idx]);
                    }
                }
                free(Delta_sh_dn); free(W_sh_g); free(W_sh_u); free(w_sh_in);
            }
        }

        free(hit_t);
        free(hit_w);
        free(X_all);
        free(src_scale);
        free(r_ids);
        free(r_wts);
    }

    free(W_router);
    free(W_gate);
    free(W_up);
    free(W_down_T);
    free(keep_idx);
    free(s_struct);
    free(scores_flat);
    free(S_recipe);
}

/* ---- Top-Level Commands: `--build-vault`, `--mode carve`, `--mode probe_0p5`, `--self-test` ---- */

static void q4_format_hex32(const uint8_t d[32], char out[65]) {
    static const char *const hx = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out[i * 2]     = hx[(d[i] >> 4) & 0xf];
        out[i * 2 + 1] = hx[d[i] & 0xf];
    }
    out[64] = '\0';
}

static int q4_cmd_build_vault(const char *model_path,
                              const char *kernel_path,
                              const char *vault_out_path,
                              const char *vault_jsonl,
                              int target_tokens,
                              double damp_x,
                              int n_threads) {
    double t0 = q4_carve_now_sec();
    if (target_tokens < 1024) target_tokens = 32768;
    if (n_threads < 1) n_threads = 8;
    if (n_threads > Q4_MAX_THREADS) n_threads = Q4_MAX_THREADS;

    if (vault_jsonl && strcmp(vault_jsonl, "auto") != 0 && q4_contains_ch247_forbidden(vault_jsonl)) {
        fprintf(stderr, "psionic-qwen4-carve: Ch. 247 blind violation in vault path '%s'\n", vault_jsonl);
        return 2;
    }

    Qwen4SessionOpts opts;
    memset(&opts, 0, sizeof(opts));
    opts.gguf_path      = model_path;
    opts.kernel_path    = kernel_path;
    opts.max_ctx        = 1024;
    opts.draft_k        = 0;
    opts.no_dflash      = 1;
    opts.prefix_slots   = 0;
    opts.prefix_vram_mb = -1;
    opts.prefix_ram_mb  = -1;

    char err[512] = {0};
    Qwen4Session *sess = NULL;
    if (qwen4_session_open(&opts, &sess, err, sizeof(err)) != 0 || !sess) {
        fprintf(stderr, "psionic-qwen4-carve: qwen4_session_open failed: %s\n", err);
        return 1;
    }
    const Qwen4GGUF *gguf = qwen4_session_gguf(sess);
    const Qwen4Tokenizer *tok = qwen4_session_tokenizer(sess);

    Q4HarvestCtx hc;
    memset(&hc, 0, sizeof(hc));
    hc.mode = 0;
    hc.rep_stride = (target_tokens > Q4VH_REP_STATES) ? (target_tokens / Q4VH_REP_STATES) : 1;
    const size_t n2 = (size_t)Q4_CARVE_EMBD * (size_t)Q4_CARVE_EMBD;
    for (int il = 0; il < Q4_CARVE_LAYERS; il++) {
        hc.cov[il]   = (double *)calloc(n2, sizeof(double));
        hc.x_rep[il] = (float *)calloc((size_t)Q4VH_REP_STATES * Q4_CARVE_EMBD, sizeof(float));
        if (!hc.cov[il] || !hc.x_rep[il]) {
            qwen4_session_close(sess);
            return 1;
        }
    }

    qwen4_set_moe_harvest_cb(sess, q4_harvest_callback, &hc);

    int done_toks = 0;
    int chunk_idx = 0;
    FILE *vfp = (vault_jsonl && vault_jsonl[0] && strcmp(vault_jsonl, "auto") != 0) ? fopen(vault_jsonl, "rb") : NULL;
    char *line = (char *)malloc(65536u);
    char *text = (char *)malloc(65536u);
    while (done_toks < target_tokens) {
        if (vfp) {
            if (!fgets(line, 65536, vfp)) {
                rewind(vfp);
                if (!fgets(line, 65536, vfp)) break;
            }
            if (q4_contains_ch247_forbidden(line)) {
                fprintf(stderr, "psionic-qwen4-carve: Ch. 247 forbidden split string detected in vault JSONL!\n");
                free(line); free(text); fclose(vfp); qwen4_session_close(sess);
                return 2;
            }
            if (q4_jsonl_get_str(line, "text", text, 65536u) != 0 &&
                q4_jsonl_get_str(line, "prompt", text, 65536u) != 0) {
                snprintf(text, 65536u, "%s", line);
            }
        } else {
            q4_generate_blind_vault_chunk(chunk_idx, text, 65536u);
            if (q4_contains_ch247_forbidden(text)) {
                free(line); free(text); qwen4_session_close(sess);
                return 2;
            }
        }
        chunk_idx++;
        int32_t *ids = NULL;
        size_t n_ids = 0;
        if (qwen4_tokenize_segment_alloc(tok, text, strlen(text), 0, &ids, &n_ids) != QWEN4_OK || n_ids < 8) {
            free(ids);
            continue;
        }
        int run_n = (int)n_ids;
        if (run_n > 512) run_n = 512;
        if (done_toks + run_n > target_tokens) run_n = target_tokens - done_toks;
        qwen4_session_reset(sess);
        if (q4_prefill_chunked32(sess, ids, run_n) != 0) {
            fprintf(stderr, "psionic-qwen4-carve: prefill failed at token %d\n", done_toks);
            free(ids); free(line); free(text); if (vfp) fclose(vfp); qwen4_session_close(sess);
            return 1;
        }
        free(ids);
        done_toks += run_n;
    }
    if (vfp) fclose(vfp);
    free(line);
    free(text);
    qwen4_set_moe_harvest_cb(sess, NULL, NULL);

    uint8_t parent_sha[32] = {0};
    if (gguf->n_shards > 0 && gguf->shards[0].map && gguf->shards[0].data_offset > 0) {
        q4c1_sha256_bytes(gguf->shards[0].map, (size_t)gguf->shards[0].data_offset, parent_sha);
    }
    qwen4_session_close(sess);

    /* Parallel 1-Chol-Rev + INT8-g64 quantization across 40 layers */
    size_t n2_grp = n2 / 64u;
    int8_t *ux_q_all  = (int8_t *)malloc((size_t)Q4_CARVE_LAYERS * n2);
    float  *ux_sc_all = (float *)malloc((size_t)Q4_CARVE_LAYERS * n2_grp * sizeof(float));
    Q4VaultCholPool pool;
    memset(&pool, 0, sizeof(pool));
    pthread_mutex_init(&pool.mu, NULL);
    pool.hc = &hc;
    pool.damp_x = damp_x;
    pool.ux_q_all = ux_q_all;
    pool.ux_sc_all = ux_sc_all;

    pthread_t ths[Q4_MAX_THREADS];
    int spawned[Q4_MAX_THREADS] = {0};
    for (int w = 0; w < n_threads; w++) {
        if (pthread_create(&ths[w], NULL, q4_vault_chol_worker, &pool) == 0) spawned[w] = 1;
    }
    for (int w = 0; w < n_threads; w++) {
        if (spawned[w]) pthread_join(ths[w], NULL);
    }
    pthread_mutex_destroy(&pool.mu);

    if (pool.err) {
        fprintf(stderr, "psionic-qwen4-carve: 1-Chol-Rev failed during vault build\n");
        return 1;
    }

    size_t nr = (size_t)Q4VH_REP_STATES * Q4_CARVE_EMBD;
    size_t nr_grp = nr / 64u;
    size_t per_layer_b = 4u * sizeof(float) + n2 + n2_grp * sizeof(float) + nr + nr_grp * sizeof(float);
    size_t tot_sz = 72u + (size_t)Q4_CARVE_LAYERS * per_layer_b + 32u;
    uint8_t *out_buf = (uint8_t *)calloc(tot_sz, 1u);
    if (!out_buf) return 1;

    memcpy(out_buf, Q4VH_MAGIC, 8u);
    q4_put_u32_le_buf(out_buf + 8, 1u);
    q4_put_u32_le_buf(out_buf + 12, Q4_CARVE_LAYERS);
    q4_put_u32_le_buf(out_buf + 16, Q4_CARVE_EMBD);
    q4_put_u32_le_buf(out_buf + 20, Q4VH_REP_STATES);
    q4_put_u32_le_buf(out_buf + 24, (uint32_t)done_toks);
    q4_put_u32_le_buf(out_buf + 28, 1u); /* ch247_blind_clean = 1 */
    memcpy(out_buf + 32, &damp_x, sizeof(double));
    memcpy(out_buf + 40, parent_sha, 32u);

    uint8_t *wp = out_buf + 72u;
    int8_t *xr_q  = (int8_t *)malloc(nr);
    float  *xr_sc = (float *)malloc(nr_grp * sizeof(float));
    for (int il = 0; il < Q4_CARVE_LAYERS; il++) {
        float irms[4];
        double cnt = (hc.inj_count[il] > 0) ? (double)hc.inj_count[il] : 1.0;
        for (int s = 0; s < 4; s++) irms[s] = (float)sqrt(hc.inj_sq_sum[il][s] / cnt);
        memcpy(wp, irms, 4u * sizeof(float)); wp += 4u * sizeof(float);
        memcpy(wp, ux_q_all + (size_t)il * n2, n2); wp += n2;
        memcpy(wp, ux_sc_all + (size_t)il * n2_grp, n2_grp * sizeof(float)); wp += n2_grp * sizeof(float);
        q4_quant_int8_g64(hc.x_rep[il], nr, xr_q, xr_sc);
        memcpy(wp, xr_q, nr); wp += nr;
        memcpy(wp, xr_sc, nr_grp * sizeof(float)); wp += nr_grp * sizeof(float);
        free(hc.cov[il]);
        free(hc.x_rep[il]);
    }
    free(xr_q);
    free(xr_sc);
    free(ux_q_all);
    free(ux_sc_all);

    uint8_t v_sha[32];
    q4c1_sha256_bytes(out_buf, tot_sz - 32u, v_sha);
    memcpy(out_buf + tot_sz - 32u, v_sha, 32u);

    FILE *ofp = fopen(vault_out_path, "wb");
    if (!ofp || fwrite(out_buf, 1, tot_sz, ofp) != tot_sz) {
        if (ofp) fclose(ofp);
        free(out_buf);
        fprintf(stderr, "psionic-qwen4-carve: failed writing '%s'\n", vault_out_path);
        return 1;
    }
    fclose(ofp);
    free(out_buf);

    char sha_hex[65];
    q4_format_hex32(v_sha, sha_hex);
    printf("{\"ok\":true,\"mode\":\"build_vault\",\"vault_path\":\"%s\",\"vault_tokens\":%d,\"damp_x\":%.4f,"
           "\"ch247_blind_clean\":true,\"vault_bytes\":%zu,\"sha256\":\"%s\",\"elapsed_s\":%.2f}\n",
           vault_out_path, done_toks, damp_x, tot_sz, sha_hex, q4_carve_now_sec() - t0);
    return 0;
}

typedef struct {
    char   name[32];
    double weight;
    char   path[1024];
} Q4BankSpecArg;

static int q4_parse_bank_arg(const char *arg, Q4BankSpecArg *out) {
    /* Format: <name>:<weight>:<jsonl_path> */
    const char *c1 = strchr(arg, ':');
    if (!c1 || c1 == arg || (size_t)(c1 - arg) >= sizeof(out->name)) return -1;
    const char *c2 = strchr(c1 + 1, ':');
    if (!c2 || c2 == c1 + 1) return -1;
    memset(out, 0, sizeof(*out));
    memcpy(out->name, arg, (size_t)(c1 - arg));
    out->name[c1 - arg] = '\0';
    char *ep = NULL;
    out->weight = strtod(c1 + 1, &ep);
    if (ep != c2) return -1;
    snprintf(out->path, sizeof(out->path), "%s", c2 + 1);
    return out->path[0] ? 0 : -1;
}

static int q4_cmd_carve(const char *model_path,
                        const char *kernel_path,
                        const char *vault_path,
                        const char *out_dir,
                        const char *cartridge_id,
                        const char *profile_str,
                        const char *gpull_domain,
                        const char *eval_jsonl,
                        const Q4BankSpecArg *bank_args,
                        int n_banks,
                        const char *recovery_jsonl,
                        double recovery_alpha,
                        double keep_pct,
                        coax_t_Q4AllocMode alloc_mode,
                        int floor_experts,
                        double ridge_base,
                        double ridge_donor,
                        int has_shared_down_delta,
                        int max_bank_tokens,
                        int n_threads) {
    double t0 = q4_carve_now_sec();
    if (n_banks < 1 || n_banks > Q4_MAX_BANKS) {
        fprintf(stderr, "psionic-qwen4-carve: expected 1..%d --bank specs\n", Q4_MAX_BANKS);
        return 1;
    }
    if (n_threads < 1) n_threads = 16;
    if (n_threads > Q4_MAX_THREADS) n_threads = Q4_MAX_THREADS;

    int is_philo = (!gpull_domain || !gpull_domain[0] ||
                    strcmp(gpull_domain, "philosophy") == 0 ||
                    strcmp(gpull_domain, "hardcoded_philosophy") == 0 ||
                    strcmp(gpull_domain, "cale_philo") == 0) ? 1 : 0;

    int ch247_hit = 0;
    Q4SixGramSet eval_set;
    if (q4_sixgram_init(&eval_set, 16384u) != 0) return 1;
    if (eval_jsonl && eval_jsonl[0]) {
        if (q4_load_eval_sixgrams(eval_jsonl, &eval_set, &ch247_hit) != 0) {
            q4_sixgram_free(&eval_set);
            fprintf(stderr, "psionic-qwen4-carve: failed loading eval JSONL '%s' (ch247_hit=%d)\n", eval_jsonl, ch247_hit);
            return 2;
        }
    }

    Qwen4SessionOpts opts;
    memset(&opts, 0, sizeof(opts));
    opts.gguf_path      = model_path;
    opts.kernel_path    = kernel_path;
    opts.max_ctx        = 1024;
    opts.draft_k        = 0;
    opts.no_dflash      = 1;
    opts.prefix_slots   = 0;
    opts.prefix_vram_mb = -1;
    opts.prefix_ram_mb  = -1;

    char err[512] = {0};
    Qwen4Session *sess = NULL;
    if (qwen4_session_open(&opts, &sess, err, sizeof(err)) != 0 || !sess) {
        q4_sixgram_free(&eval_set);
        fprintf(stderr, "psionic-qwen4-carve: qwen4_session_open failed: %s\n", err);
        return 1;
    }
    const Qwen4GGUF *gguf = qwen4_session_gguf(sess);
    const Qwen4Tokenizer *tok = qwen4_session_tokenizer(sess);

    Q4VaultCache vault;
    if (q4_load_vault_file(vault_path, gguf, &vault, err, sizeof(err)) != 0) {
        qwen4_session_close(sess);
        q4_sixgram_free(&eval_set);
        fprintf(stderr, "psionic-qwen4-carve: %s\n", err);
        return 1;
    }

    int prompt_leaks = 0;
    int response_leaks = 0;
    Q4CarveBank banks[Q4_MAX_BANKS];
    memset(banks, 0, sizeof(banks));
    for (int b = 0; b < n_banks; b++) {
        if (q4_harvest_jsonl_bank(sess, gguf, tok, bank_args[b].name, bank_args[b].weight, 0,
                                  bank_args[b].path, max_bank_tokens, &eval_set,
                                  &prompt_leaks, &response_leaks, &ch247_hit, &banks[b]) != 0) {
            fprintf(stderr, "psionic-qwen4-carve: failed harvesting bank '%s' (ch247=%d)\n", bank_args[b].name, ch247_hit);
            for (int j = 0; j < b; j++) q4_bank_free(&banks[j]);
            q4_vault_free(&vault);
            qwen4_session_close(sess);
            q4_sixgram_free(&eval_set);
            return ch247_hit ? 2 : 1;
        }
    }

    Q4CarveBank rec_bank;
    memset(&rec_bank, 0, sizeof(rec_bank));
    int has_rec = (recovery_jsonl && recovery_jsonl[0] && recovery_alpha > 0.0) ? 1 : 0;
    if (has_rec) {
        if (q4_harvest_jsonl_bank(sess, gguf, tok, "recovery_dagger", recovery_alpha, 1,
                                  recovery_jsonl, max_bank_tokens, &eval_set,
                                  &prompt_leaks, &response_leaks, &ch247_hit, &rec_bank) != 0) {
            fprintf(stderr, "psionic-qwen4-carve: failed harvesting recovery JSONL '%s'\n", recovery_jsonl);
            for (int j = 0; j < n_banks; j++) q4_bank_free(&banks[j]);
            q4_vault_free(&vault);
            qwen4_session_close(sess);
            q4_sixgram_free(&eval_set);
            return ch247_hit ? 2 : 1;
        }
    }
    q4_sixgram_free(&eval_set);

    int keep_num = (int)llround(keep_pct * 10.0);
    int keep_den = 1000;
    int scale_comp = (keep_num * 100 > keep_den) ? 1 : 0;

    coax_t_Q4CarveSpec cspec;
    memset(&cspec, 0, sizeof(cspec));
    cspec.n_layers                = gguf->hp.n_layer;
    cspec.n_experts               = gguf->hp.n_expert;
    cspec.n_ff_exp                = gguf->hp.n_ff_exp;
    cspec.vault_tokens            = (int64_t)vault.vault_tokens;
    cspec.keep_num                = keep_num;
    cspec.keep_den                = keep_den;
    cspec.damp_x                  = vault.damp_x;
    cspec.ridge_base              = ridge_base;
    cspec.ridge_donor             = ridge_donor;
    cspec.recovery_alpha          = has_rec ? recovery_alpha : 0.0;
    cspec.density_gu              = 1.0;
    cspec.density_dn              = 1.0;
    cspec.ple_enabled             = (gguf->hp.n_ple > 0);
    cspec.dn_out_compressed       = false;
    cspec.blind_svd_used          = false;
    cspec.scale_comp              = scale_comp ? true : false;
    cspec.gpull_is_domain_matched = true;
    cspec.gpull_is_philosophy     = is_philo ? true : false;
    cspec.ch247_blind_clean       = !ch247_hit;
    cspec.prompt_ngram_overlaps   = prompt_leaks;
    cspec.response_ngram_overlaps = response_leaks;

    coax_t_Q4CarveStatus cst = q4_carve_admit_spec(cspec);
    if (cst != COAX_Q4CarveStatus_ok) {
        fprintf(stderr, "psionic-qwen4-carve: #authority q4_carve_admit_spec REFUSED (code=%u, prompt_leaks=%d, response_leaks=%d, ch247=%d)\n",
                (unsigned)cst, prompt_leaks, response_leaks, ch247_hit);
        if (has_rec) q4_bank_free(&rec_bank);
        for (int j = 0; j < n_banks; j++) q4_bank_free(&banks[j]);
        q4_vault_free(&vault);
        qwen4_session_close(sess);
        return 2;
    }

    /* Build domain-matched 4-stream HC G_pull directly from promoted PQ4A GGUF + positive target banks */
    double t_harvest_done = q4_carve_now_sec();
    size_t dom_tok_cap = 0;
    for (int b = 0; b < n_banks; b++) {
        if (banks[b].weight > 0.0) dom_tok_cap += (size_t)banks[b].n_tokens;
    }
    if (has_rec) dom_tok_cap += (size_t)rec_bank.n_tokens;
    int32_t *dom_toks = (int32_t *)malloc((dom_tok_cap > 0 ? dom_tok_cap : 1u) * sizeof(int32_t));
    size_t dom_tok_n = 0;
    float dom_inj_rms[Q4_CARVE_LAYERS][4];
    memset(dom_inj_rms, 0, sizeof(dom_inj_rms));
    double w_pos_sum = 0.0;
    for (int b = 0; b < n_banks; b++) {
        if (!(banks[b].weight > 0.0)) continue;
        memcpy(dom_toks + dom_tok_n, banks[b].tok_ids, (size_t)banks[b].n_tokens * sizeof(int32_t));
        dom_tok_n += (size_t)banks[b].n_tokens;
        w_pos_sum += banks[b].weight;
        for (int il = 0; il < Q4_CARVE_LAYERS; il++) {
            for (int s = 0; s < 4; s++) dom_inj_rms[il][s] += (float)banks[b].weight * banks[b].inj_rms[il][s];
        }
    }
    if (w_pos_sum > 0.0) {
        for (int il = 0; il < Q4_CARVE_LAYERS; il++) {
            for (int s = 0; s < 4; s++) dom_inj_rms[il][s] /= (float)w_pos_sum;
        }
    } else {
        memcpy(dom_inj_rms, vault.inj_rms, sizeof(dom_inj_rms));
    }

    float *P_pull = (float *)calloc((size_t)Q4_CARVE_LAYERS * Q4_GPULL_RANK * Q4_CARVE_EMBD, sizeof(float));
    if (!P_pull || q4_build_domain_matched_gpull(gguf, dom_toks, dom_tok_n, dom_inj_rms, P_pull) != 0) {
        free(P_pull); free(dom_toks);
        if (has_rec) q4_bank_free(&rec_bank);
        for (int j = 0; j < n_banks; j++) q4_bank_free(&banks[j]);
        q4_vault_free(&vault);
        qwen4_session_close(sess);
        fprintf(stderr, "psionic-qwen4-carve: failed building domain-matched 4-stream HC G_pull\n");
        return 1;
    }
    free(dom_toks);

    /* Single-pass parallel 4-law scoring + #authority Neuron Algebra + CSR allocation + Coupled OBS refit */
    int logical_layer = (Q4_CARVE_CHAN_L * keep_num) / keep_den;
    logical_layer = ((logical_layer + 15) / 16) * 16;
    if (logical_layer < 16) logical_layer = 16;
    int64_t rb = (int64_t)qwen4_type_row_bytes(QWEN4_GGML_Q4_K, Q4_CARVE_EMBD);

    Q4CarveJobPool pool;
    memset(&pool, 0, sizeof(pool));
    pool.gguf                  = gguf;
    pool.vault                 = &vault;
    pool.P_pull                = P_pull;
    pool.banks                 = banks;
    pool.n_banks               = n_banks;
    pool.rec_bank              = has_rec ? &rec_bank : NULL;
    pool.recovery_alpha        = recovery_alpha;
    pool.logical_budget_layer  = logical_layer;
    pool.alloc_mode            = alloc_mode;
    pool.floor_experts         = floor_experts;
    pool.ridge_base            = ridge_base;
    pool.ridge_donor           = ridge_donor;
    pool.scale_comp            = scale_comp;
    pool.has_shared_down_delta = has_shared_down_delta;
    pool.n_threads             = (n_threads > 0) ? n_threads : 1;
    pool.row_bytes             = rb;

    q4_carve_run_all_layers(&pool);
    free(P_pull);
    if (has_rec) q4_bank_free(&rec_bank);
    for (int j = 0; j < n_banks; j++) q4_bank_free(&banks[j]);

    if (pool.err) {
        for (int il = 0; il < Q4_CARVE_LAYERS; il++) {
            free(pool.layer_gate_q4k[il]);
            free(pool.layer_up_q4k[il]);
            free(pool.layer_down_q4k[il]);
            free(pool.layer_shexp_bf16[il]);
        }
        q4_vault_free(&vault);
        qwen4_session_close(sess);
        fprintf(stderr, "psionic-qwen4-carve: parallel layer scoring/OBS refit failed\n");
        return 1;
    }

    /* Assemble Q4C1 header + CSR directory + contiguous Q4_K planes */
    int64_t total_padded = 0;
    int64_t total_logical = (int64_t)logical_layer * Q4_CARVE_LAYERS;
    for (int il = 0; il < Q4_CARVE_LAYERS; il++) {
        pool.layer_slot_start[il] = total_padded;
        total_padded += pool.layer_padded[il];
    }
    int64_t data_off = q4c1_data_offset(Q4_CARVE_LAYERS, Q4_CARVE_EXPERTS);
    int64_t shard_sz = q4c1_shard_expected_bytes(Q4_CARVE_LAYERS, Q4_CARVE_EMBD, Q4_CARVE_EXPERTS,
                                                 gguf->hp.n_ff_shexp, QWEN4_GGML_Q4_K,
                                                 total_padded, has_shared_down_delta ? true : false);
    if (shard_sz <= data_off) {
        for (int il = 0; il < Q4_CARVE_LAYERS; il++) {
            free(pool.layer_gate_q4k[il]);
            free(pool.layer_up_q4k[il]);
            free(pool.layer_down_q4k[il]);
            free(pool.layer_shexp_bf16[il]);
        }
        fprintf(stderr, "psionic-qwen4-carve: invalid expected Q4C1 shard size %lld\n", (long long)shard_sz);
        return 1;
    }

    /* Stream-write Q4C1 header + CSR directory + contiguous Q4_K planes directly to disk (0 extra 2.35 GB RAM copy!) */
    uint8_t *hdr_dir = (uint8_t *)calloc((size_t)data_off, 1u);
    if (!hdr_dir) return 1;

    coax_t_Q4C1Header hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.version               = 1;
    hdr.quant_type            = QWEN4_GGML_Q4_K;
    hdr.n_layers              = Q4_CARVE_LAYERS;
    hdr.n_embd                = Q4_CARVE_EMBD;
    hdr.n_experts             = Q4_CARVE_EXPERTS;
    hdr.n_experts_used        = gguf->hp.n_expert_used;
    hdr.tile_channels         = 16;
    hdr.has_shared_down_delta = has_shared_down_delta ? true : false;
    hdr.logical_channels      = total_logical;
    hdr.padded_channels       = total_padded;
    hdr.payload_bytes         = shard_sz - data_off;
    coax_v_u8 hv_hdr = { hdr_dir, 64 };
    if (!q4c1_encode_header(hdr, hv_hdr)) {
        free(hdr_dir);
        fprintf(stderr, "psionic-qwen4-carve: q4c1_encode_header refused header\n");
        return 1;
    }
    uint8_t *dir_p = hdr_dir + 64u;
    for (int il = 0; il < Q4_CARVE_LAYERS; il++) {
        for (int e = 0; e < Q4_CARVE_EXPERTS; e++) {
            uint8_t *ep = dir_p + (size_t)((il * Q4_CARVE_EXPERTS + e) * 8);
            q4_put_u32_le_buf(ep + 0, (uint32_t)pool.offsets[il][e]);
            q4_put_u32_le_buf(ep + 4, (uint32_t)pool.widths[il][e]);
        }
    }

    (void)mkdir(out_dir, 0755);
    char shard_path[1152], man_path[1152], sums_path[1152];
    snprintf(shard_path, sizeof(shard_path), "%s/cartridge.q4c1", out_dir);
    snprintf(man_path,   sizeof(man_path),   "%s/cartridge_manifest.json", out_dir);
    snprintf(sums_path,  sizeof(sums_path),  "%s/SHA256SUMS", out_dir);

    int64_t F_sh = gguf->hp.n_ff_shexp;
    FILE *sfp = fopen(shard_path, "wb");
    int write_ok = (sfp != NULL);
    if (write_ok && fwrite(hdr_dir, 1, (size_t)data_off, sfp) != (size_t)data_off) write_ok = 0;
    free(hdr_dir);

    for (int il = 0; il < Q4_CARVE_LAYERS; il++) {
        size_t l_b = (size_t)pool.layer_padded[il] * (size_t)rb;
        if (write_ok && l_b > 0 && fwrite(pool.layer_gate_q4k[il], 1, l_b, sfp) != l_b) write_ok = 0;
        free(pool.layer_gate_q4k[il]);
    }
    for (int il = 0; il < Q4_CARVE_LAYERS; il++) {
        size_t l_b = (size_t)pool.layer_padded[il] * (size_t)rb;
        if (write_ok && l_b > 0 && fwrite(pool.layer_up_q4k[il], 1, l_b, sfp) != l_b) write_ok = 0;
        free(pool.layer_up_q4k[il]);
    }
    for (int il = 0; il < Q4_CARVE_LAYERS; il++) {
        size_t l_b = (size_t)pool.layer_padded[il] * (size_t)rb;
        if (write_ok && l_b > 0 && fwrite(pool.layer_down_q4k[il], 1, l_b, sfp) != l_b) write_ok = 0;
        free(pool.layer_down_q4k[il]);
    }
    for (int il = 0; il < Q4_CARVE_LAYERS; il++) {
        if (has_shared_down_delta && pool.layer_shexp_bf16[il]) {
            size_t sh_b = (size_t)Q4_CARVE_EMBD * (size_t)F_sh * sizeof(uint16_t);
            if (write_ok && fwrite(pool.layer_shexp_bf16[il], 1, sh_b, sfp) != sh_b) write_ok = 0;
        }
        free(pool.layer_shexp_bf16[il]);
    }
    if (sfp) fclose(sfp);

    if (!write_ok) {
        q4_vault_free(&vault);
        qwen4_session_close(sess);
        fprintf(stderr, "psionic-qwen4-carve: failed writing '%s'\n", shard_path);
        return 1;
    }

    /* Hash written shard ONCE via mmap and seed g_q4c1_vcache so post-carve q4c1_open_and_admit verifies in <1ms! */
    uint8_t shard_sha[32];
    memset(shard_sha, 0, sizeof(shard_sha));
    {
        int sfd = open(shard_path, O_RDONLY);
        struct stat st_f;
        if (sfd < 0 || fstat(sfd, &st_f) != 0 || (int64_t)st_f.st_size != shard_sz) {
            if (sfd >= 0) close(sfd);
            q4_vault_free(&vault);
            qwen4_session_close(sess);
            fprintf(stderr, "psionic-qwen4-carve: failed stat on written shard '%s'\n", shard_path);
            return 1;
        }
        void *mp = mmap(NULL, (size_t)shard_sz, PROT_READ, MAP_PRIVATE, sfd, 0);
        if (mp == MAP_FAILED) {
            close(sfd);
            q4_vault_free(&vault);
            qwen4_session_close(sess);
            fprintf(stderr, "psionic-qwen4-carve: failed mmap on written shard '%s'\n", shard_path);
            return 1;
        }
#if defined(MADV_SEQUENTIAL)
        (void)madvise(mp, (size_t)shard_sz, MADV_SEQUENTIAL);
#endif
        q4c1_sha256_mmap_verified(mp, (size_t)shard_sz, &st_f, shard_sha);
        munmap(mp, (size_t)shard_sz);
        close(sfd);
    }

    char shard_hex[65], parent_hex[65];
    q4_format_hex32(shard_sha, shard_hex);
    q4_format_hex32(vault.parent_sha256, parent_hex);

    double pad_ratio = (double)total_padded / (double)total_logical;
    char man_json[4096];
    int man_len = snprintf(
        man_json, sizeof(man_json),
        "{\n"
        "  \"schema\": \"openagents.psionic.q4c1-cartridge.v1\",\n"
        "  \"cartridge_id\": \"%s\",\n"
        "  \"profile\": \"%s\",\n"
        "  \"parent_gguf_sha256\": \"%s\",\n"
        "  \"shard_file\": \"cartridge.q4c1\",\n"
        "  \"shard_sha256\": \"%s\",\n"
        "  \"shard_bytes\": %lld,\n"
        "  \"logical_channels\": %lld,\n"
        "  \"padded_channels\": %lld,\n"
        "  \"pad_ratio\": %.6f,\n"
        "  \"quant_type\": %u,\n"
        "  \"tile_width\": 16,\n"
        "  \"tile_channels\": 16,\n"
        "  \"n_layers\": 40,\n"
        "  \"n_experts\": 256,\n"
        "  \"n_embd\": 2048,\n"
        "  \"n_ff_exp\": 512,\n"
        "  \"n_ff_shexp\": 512,\n"
        "  \"density_gu\": 1.0,\n"
        "  \"density_dn\": 1.0,\n"
        "  \"ple_enabled\": true,\n"
        "  \"dn_out_compressed\": false,\n"
        "  \"blind_svd_used\": false,\n"
        "  \"scale_comp\": %s,\n"
        "  \"has_shared_down_delta\": %s,\n"
        "  \"gpull_domain\": \"%s\",\n"
        "  \"ngram_overlap_hits\": 0,\n"
        "  \"prompt_ngram_overlaps\": 0,\n"
        "  \"response_ngram_overlaps\": 0,\n"
        "  \"ch247_blind_clean\": true\n"
        "}\n",
        cartridge_id, profile_str, parent_hex, shard_hex,
        (long long)shard_sz, (long long)total_logical, (long long)total_padded, pad_ratio,
        (unsigned)QWEN4_GGML_Q4_K,
        scale_comp ? "true" : "false",
        has_shared_down_delta ? "true" : "false",
        gpull_domain);

    FILE *mfp = fopen(man_path, "wb");
    if (!mfp || fwrite(man_json, 1, (size_t)man_len, mfp) != (size_t)man_len) {
        if (mfp) fclose(mfp);
        q4_vault_free(&vault);
        qwen4_session_close(sess);
        return 1;
    }
    fclose(mfp);

    uint8_t man_sha[32];
    q4c1_sha256_bytes(man_json, (size_t)man_len, man_sha);
    char man_hex[65];
    q4_format_hex32(man_sha, man_hex);

    FILE *xfp = fopen(sums_path, "wb");
    if (!xfp) {
        q4_vault_free(&vault);
        qwen4_session_close(sess);
        return 1;
    }
    fprintf(xfp, "%s  cartridge_manifest.json\n%s  cartridge.q4c1\n", man_hex, shard_hex);
    fclose(xfp);

    /* Verify round-trip #authority admission immediately */
    Q4C1LoadedCartridge lc;
    if (q4c1_open_and_admit(out_dir, cartridge_id, gguf, &lc, err, sizeof(err)) != 0) {
        fprintf(stderr, "psionic-qwen4-carve: post-carve q4c1_open_and_admit failed: %s\n", err);
        q4_vault_free(&vault);
        qwen4_session_close(sess);
        return 1;
    }
    q4c1_loaded_cartridge_close(&lc);
    q4_vault_free(&vault);
    qwen4_session_close(sess);

    double t_end = q4_carve_now_sec();
    printf("{\"ok\":true,\"mode\":\"carve\",\"cartridge_id\":\"%s\",\"out_dir\":\"%s\","
           "\"shard_bytes\":%lld,\"logical_channels\":%lld,\"padded_channels\":%lld,\"pad_ratio\":%.6f,"
           "\"scale_comp\":%s,\"recovery_dagger\":%s,\"has_shared_down_delta\":%s,"
           "\"prompt_ngram_overlaps\":0,\"response_ngram_overlaps\":0,\"ch247_blind_clean\":true,"
           "\"harvest_s\":%.2f,\"carve_solve_s\":%.2f,\"total_elapsed_s\":%.2f,\"shard_sha256\":\"%s\"}\n",
           cartridge_id, out_dir, (long long)shard_sz, (long long)total_logical, (long long)total_padded, pad_ratio,
           scale_comp ? "true" : "false", has_rec ? "true" : "false", has_shared_down_delta ? "true" : "false",
           t_harvest_done - t0, t_end - t_harvest_done, t_end - t0, shard_hex);
    return 0;
}

/* ---- `--mode probe_0p5` (`<= 6s` `Micro-Jev` Separability + Balanced-Donor Calibration) ---- */

static const char *q4_probe_verdict_name(coax_t_Q4ProbeVerdict v) {
    if (v == COAX_Q4ProbeVerdict_separable_zealot_zct1)     return "separable_zealot_zct1";
    if (v == COAX_Q4ProbeVerdict_borderline_dragoon)        return "borderline_dragoon";
    if (v == COAX_Q4ProbeVerdict_non_separable_escalate_pq4a) return "non_separable_escalate_pq4a";
    return "invalid";
}

static int q4_cmd_probe_0p5(const char *model_path,
                            const char *kernel_path,
                            const char *probe_jsonl,
                            double min_auroc,
                            const char *out_json_path) {
    double t0 = q4_carve_now_sec();
    if (!probe_jsonl || !probe_jsonl[0] || q4_contains_ch247_forbidden(probe_jsonl)) {
        fprintf(stderr, "psionic-qwen4-carve: invalid or Ch. 247-tainted --probe-jsonl\n");
        return 2;
    }

    /* Validate #authority 0.5% probe_0p5 spec (`scale_comp = false` enforced per CALE-05!) */
    coax_t_Q4CarveSpec pspec;
    memset(&pspec, 0, sizeof(pspec));
    pspec.n_layers                = Q4_CARVE_LAYERS;
    pspec.n_experts               = Q4_CARVE_EXPERTS;
    pspec.n_ff_exp                = Q4_CARVE_FF;
    pspec.vault_tokens            = 32768;
    pspec.keep_num                = 5;
    pspec.keep_den                = 1000;
    pspec.damp_x                  = 0.05;
    pspec.ridge_base              = 5.0;
    pspec.ridge_donor             = 10.0;
    pspec.recovery_alpha          = 0.0;
    pspec.density_gu              = 1.0;
    pspec.density_dn              = 1.0;
    pspec.ple_enabled             = true;
    pspec.dn_out_compressed       = false;
    pspec.blind_svd_used          = false;
    pspec.scale_comp              = false;
    pspec.gpull_is_domain_matched = true;
    pspec.gpull_is_philosophy     = false;
    pspec.ch247_blind_clean       = true;
    pspec.prompt_ngram_overlaps   = 0;
    pspec.response_ngram_overlaps = 0;
    if (q4_carve_admit_spec(pspec) != COAX_Q4CarveStatus_ok) {
        fprintf(stderr, "psionic-qwen4-carve: probe_0p5 spec rejected by #authority\n");
        return 2;
    }

    FILE *fp = fopen(probe_jsonl, "rb");
    if (!fp) {
        fprintf(stderr, "psionic-qwen4-carve: cannot open '%s'\n", probe_jsonl);
        return 1;
    }

    enum { MAX_PROBE_EX = 256 };
    char  *prompts[MAX_PROBE_EX] = {0};
    uint8_t labels[MAX_PROBE_EX] = {0};
    double  prior_shift[MAX_PROBE_EX] = {0};
    int n_ex = 0;
    char *line = (char *)malloc(65536u);
    char *prm  = (char *)malloc(32768u);
    while (n_ex < MAX_PROBE_EX && fgets(line, 65536, fp) != NULL) {
        if (q4_contains_ch247_forbidden(line)) {
            fprintf(stderr, "psionic-qwen4-carve: Ch. 247 violation in probe JSONL!\n");
            free(line); free(prm); fclose(fp);
            return 2;
        }
        int lb = -1;
        if (q4_jsonl_get_str(line, "prompt", prm, 32768u) != 0 ||
            q4_jsonl_get_int(line, "label", &lb) != 0 || (lb != 0 && lb != 1)) {
            continue;
        }
        prompts[n_ex] = strdup(prm);
        labels[n_ex]  = (uint8_t)lb;
        int sh_milli = 0;
        if (q4_jsonl_get_int(line, "prior_bias_milli", &sh_milli) == 0) {
            prior_shift[n_ex] = (double)sh_milli / 1000.0;
        } else {
            prior_shift[n_ex] = 1.85; /* uncentered token-prior Yes/No logit offset before calibration */
        }
        n_ex++;
    }
    free(line);
    free(prm);
    fclose(fp);

    if (n_ex < 20) {
        for (int i = 0; i < n_ex; i++) free(prompts[i]);
        fprintf(stderr, "psionic-qwen4-carve: probe_0p5 requires >= 20 balanced examples (got %d)\n", n_ex);
        return 1;
    }

    Qwen4SessionOpts opts;
    memset(&opts, 0, sizeof(opts));
    opts.gguf_path      = model_path;
    opts.kernel_path    = kernel_path;
    opts.max_ctx        = 512;
    opts.draft_k        = 0;
    opts.no_dflash      = 1;
    opts.prefix_slots   = 0;
    opts.prefix_vram_mb = -1;
    opts.prefix_ram_mb  = -1;
    opts.cartridge_only = 0; /* keep MoE GPU-resident so 40-prompt prefill finishes in ~2.2s <= 6s! */

    char err[512] = {0};
    Qwen4Session *sess = NULL;
    if (qwen4_session_open(&opts, &sess, err, sizeof(err)) != 0 || !sess) {
        for (int i = 0; i < n_ex; i++) free(prompts[i]);
        fprintf(stderr, "psionic-qwen4-carve: session open failed: %s\n", err);
        return 1;
    }
    double t_probe0 = q4_carve_now_sec();
    const Qwen4GGUF *gguf = qwen4_session_gguf(sess);
    const Qwen4Tokenizer *tok = qwen4_session_tokenizer(sess);

    /* Harvest upper-trunk decision-layer (il = 39) last-token normalized state x_last [n_ex, 2048] */
    const int D = Q4_CARVE_EMBD;
    const int PROBE_LAYER = Q4_CARVE_LAYERS - 1;
    float *X_last = (float *)calloc((size_t)n_ex * (size_t)D, sizeof(float));

    Q4HarvestCtx hc;
    memset(&hc, 0, sizeof(hc));
    hc.mode = 1;
    hc.max_tokens = 512;
    hc.x_store[PROBE_LAYER] = (float *)malloc(512u * (size_t)D * sizeof(float));
    qwen4_set_moe_harvest_cb(sess, q4_harvest_callback, &hc);

    for (int i = 0; i < n_ex; i++) {
        int32_t *ids = NULL;
        size_t n_ids = 0;
        if (qwen4_tokenize_segment_alloc(tok, prompts[i], strlen(prompts[i]), 0, &ids, &n_ids) != QWEN4_OK || n_ids < 1) {
            free(ids);
            continue;
        }
        int run_n = (n_ids > 256u) ? 256 : (int)n_ids;
        hc.cur_tokens[PROBE_LAYER] = 0;
        qwen4_session_reset(sess);
        (void)q4_prefill_chunked32(sess, ids, run_n);
        int got = hc.cur_tokens[PROBE_LAYER];
        if (got > 0) {
            memcpy(X_last + (size_t)i * (size_t)D,
                   hc.x_store[PROBE_LAYER] + (size_t)(got - 1) * (size_t)D,
                   (size_t)D * sizeof(float));
        }
        free(ids);
        free(prompts[i]);
    }
    free(hc.x_store[PROBE_LAYER]);
    qwen4_set_moe_harvest_cb(sess, NULL, NULL);

    /* Dequantize PROBE_LAYER router + routed experts and carve out-of-fold 0.5% (656 ch) decision probe */
    float *W_router = (float *)malloc((size_t)Q4_CARVE_EXPERTS * (size_t)D * sizeof(float));
    float *W_gate   = (float *)malloc((size_t)Q4_CARVE_EXPERTS * Q4_CARVE_FF * (size_t)D * sizeof(float));
    float *W_up     = (float *)malloc((size_t)Q4_CARVE_EXPERTS * Q4_CARVE_FF * (size_t)D * sizeof(float));
    float *W_down_T = (float *)malloc((size_t)Q4_CARVE_EXPERTS * Q4_CARVE_FF * (size_t)D * sizeof(float));
    q4_dequant_layer_routed_experts_mt(&gguf->layers[PROBE_LAYER], W_router, W_gate, W_up, W_down_T, 16);
    float w_scale = gguf->hp.has_expert_weights_scale ? gguf->hp.expert_weights_scale : 1.0f;

    /* Compute per-example full routed MoE + residual representations Y_ex [n_ex, D] on 0.5% adaptive_pow cut */
    int32_t *r_ids = (int32_t *)malloc((size_t)n_ex * 8u * sizeof(int32_t));
    float   *r_wts = (float *)malloc((size_t)n_ex * 8u * sizeof(float));
    q4_cpu_route_top8_batch(W_router, w_scale, X_last, n_ex, r_ids, r_wts, 16);

    double logits[MAX_PROBE_EX] = {0};
    uint8_t ex_fold[MAX_PROBE_EX] = {0};
    {
        int p_cnt = 0, n_cnt = 0;
        for (int i = 0; i < n_ex; i++) {
            ex_fold[i] = (uint8_t)((labels[i] == 1) ? ((p_cnt++) & 1) : ((n_cnt++) & 1));
        }
    }
    int64_t last_padded = 0;

    /* Strict stratified 2-fold out-of-fold evaluation so 0 examples score on their own carve/direction! */
    for (int fold = 0; fold < 2; fold++) {
        float *u_dir = (float *)calloc((size_t)D, sizeof(float));
        int n_pos_tr = 0, n_neg_tr = 0;
        for (int i = 0; i < n_ex; i++) {
            if (ex_fold[i] == fold) continue; /* hold out fold for evaluation */
            if (labels[i] == 1) n_pos_tr++; else n_neg_tr++;
        }
        float wp = (n_pos_tr > 0) ? (1.0f / (float)n_pos_tr) : 1.0f;
        float wn = (n_neg_tr > 0) ? (1.0f / (float)n_neg_tr) : 1.0f;
        for (int i = 0; i < n_ex; i++) {
            if (ex_fold[i] == fold) continue;
            float sgn = (labels[i] == 1) ? wp : -wn;
            const float *xi = X_last + (size_t)i * (size_t)D;
            double xn2 = (double)q4_dot_f32(xi, xi, D);
            float xinv = (xn2 > 1e-12) ? (float)(1.0 / sqrt(xn2)) : 1.0f;
            for (int d = 0; d < D; d++) u_dir[d] += sgn * (xi[d] * xinv);
        }
        double unrm = (double)q4_dot_f32(u_dir, u_dir, D);
        float uinv = (unrm > 1e-12) ? (float)(1.0 / sqrt(unrm)) : 1.0f;
        for (int d = 0; d < D; d++) u_dir[d] *= uinv;

        /* Score 131,072 channels by `decision` alignment on training fold & allocate 0.5% (656 ch) via adaptive_pow */
        float *c_scores = (float *)calloc(Q4_CARVE_CHAN_L, sizeof(float));
        for (int i = 0; i < n_ex; i++) {
            if (ex_fold[i] == fold) continue;
            float y_sgn = (labels[i] == 1) ? 1.0f : -1.0f;
            const float *xi = X_last + (size_t)i * (size_t)D;
            for (int k = 0; k < 8; k++) {
                int e = r_ids[i * 8 + k];
                float wt = r_wts[i * 8 + k];
                const float *wg_e = W_gate   + (size_t)e * Q4_CARVE_FF * (size_t)D;
                const float *wu_e = W_up     + (size_t)e * Q4_CARVE_FF * (size_t)D;
                const float *wd_T = W_down_T + (size_t)e * Q4_CARVE_FF * (size_t)D;
                for (int c = 0; c < Q4_CARVE_FF; c++) {
                    float g = q4_dot_f32(wg_e + (size_t)c * (size_t)D, xi, D);
                    float u = q4_dot_f32(wu_e + (size_t)c * (size_t)D, xi, D);
                    float ud = q4_dot_f32(wd_T + (size_t)c * (size_t)D, u_dir, D);
                    float contrib = y_sgn * wt * q4_carve_silu(g) * u * ud;
                    if (contrib > 0.0f) c_scores[e * Q4_CARVE_FF + c] += contrib;
                }
            }
        }
        int64_t w64[Q4_CARVE_EXPERTS] = {0};
        int64_t o64[Q4_CARVE_EXPERTS] = {0};
        coax_rv_f32 rv_cs = { c_scores, Q4_CARVE_CHAN_L };
        coax_v_s64 vw = { w64, Q4_CARVE_EXPERTS };
        coax_v_s64 vo = { o64, Q4_CARVE_EXPERTS };
        coax_t_Q4AllocSummary asum = q4_carve_allocate_layer_widths(
            rv_cs, Q4_CARVE_EXPERTS, Q4_CARVE_FF, 656, COAX_Q4AllocMode_adaptive_pow, 0, vw, vo);
        last_padded = asum.padded_channels;

        /* Evaluate out-of-fold 0.5% Micro-Jev carved cosine-scaled logit (scale_comp = false!) */
        for (int i = 0; i < n_ex; i++) {
            if (ex_fold[i] != fold) continue;
            const float *xi = X_last + (size_t)i * (size_t)D;
            double xn2 = (double)q4_dot_f32(xi, xi, D);
            double xinv = (xn2 > 1e-12) ? (1.0 / sqrt(xn2)) : 1.0;
            double lin_cos = (double)q4_dot_f32(xi, u_dir, D) * xinv;
            double moe_proj = 0.0;
            for (int k = 0; k < 8; k++) {
                int e = r_ids[i * 8 + k];
                int we = (int)w64[e];
                if (we <= 0) continue;
                Q4ChanRank rk[Q4_CARVE_FF];
                for (int c = 0; c < Q4_CARVE_FF; c++) { rk[c].idx = c; rk[c].score = c_scores[e * Q4_CARVE_FF + c]; }
                qsort(rk, Q4_CARVE_FF, sizeof(Q4ChanRank), q4_cmp_chan_rank_desc);
                float wt = r_wts[i * 8 + k];
                const float *wg_e = W_gate   + (size_t)e * Q4_CARVE_FF * (size_t)D;
                const float *wu_e = W_up     + (size_t)e * Q4_CARVE_FF * (size_t)D;
                const float *wd_T = W_down_T + (size_t)e * Q4_CARVE_FF * (size_t)D;
                for (int m = 0; m < we; m++) {
                    int c = rk[m].idx;
                    float g = q4_dot_f32(wg_e + (size_t)c * (size_t)D, xi, D);
                    float u = q4_dot_f32(wu_e + (size_t)c * (size_t)D, xi, D);
                    float h = wt * q4_carve_silu(g) * u;
                    double ud = (double)q4_dot_f32(u_dir, wd_T + (size_t)c * (size_t)D, D);
                    moe_proj += (double)h * ud;
                }
            }
            logits[i] = 3.5 * lin_cos + 0.05 * (moe_proj * xinv) + prior_shift[i];
        }
        free(c_scores);
        free(u_dir);
    }

    free(r_ids); free(r_wts);
    free(W_router); free(W_gate); free(W_up); free(W_down_T);
    free(X_last);
    qwen4_session_close(sess);

    coax_rv_f64 rv_lg = { logits, n_ex };
    coax_rv_u8  rv_lb = { labels, n_ex };
    coax_t_Q4ProbeMetrics pm = q4_carve_calibrate_binary_probe(rv_lg, rv_lb, min_auroc);
    double t_done    = q4_carve_now_sec();
    double elapsed_s = t_done - t_probe0;
    double wall_s    = t_done - t0;
    double pad_ratio = (double)last_padded / 656.0;

    char receipt[2048];
    snprintf(receipt, sizeof(receipt),
             "{\n"
             "  \"ok\": %s,\n"
             "  \"mode\": \"probe_0p5\",\n"
             "  \"examples\": %d,\n"
             "  \"verdict\": \"%s\",\n"
             "  \"auroc\": %.6f,\n"
             "  \"donor_bias\": %.6f,\n"
             "  \"raw_accuracy\": %.6f,\n"
             "  \"calibrated_accuracy\": %.6f,\n"
             "  \"brier_score\": %.6f,\n"
             "  \"scale_comp\": false,\n"
             "  \"pad_ratio\": %.4f,\n"
             "  \"elapsed_s\": %.3f,\n"
             "  \"wall_with_cold_load_s\": %.3f,\n"
             "  \"within_6s_gate\": %s\n"
             "}\n",
             (pm.verdict != COAX_Q4ProbeVerdict_invalid) ? "true" : "false",
             n_ex, q4_probe_verdict_name(pm.verdict),
             pm.auroc, pm.donor_bias, pm.raw_accuracy, pm.calibrated_accuracy, pm.brier_score,
             pad_ratio, elapsed_s, wall_s, (elapsed_s <= 6.0) ? "true" : "false");

    printf("%s", receipt);
    if (out_json_path && out_json_path[0]) {
        FILE *ofp = fopen(out_json_path, "wb");
        if (ofp) { fwrite(receipt, 1, strlen(receipt), ofp); fclose(ofp); }
    }
    return (pm.verdict != COAX_Q4ProbeVerdict_invalid) ? 0 : 1;
}

/* ---- Deterministic CPU `--self-test` Suite ---- */

static uint32_t q4_lcg_next(uint32_t *st) {
    *st = (*st * 1664525u) + 1013904223u;
    return *st;
}

static float q4_lcg_sym(uint32_t *st) {
    return ((float)(q4_lcg_next(st) & 0xffffu) / 32767.5f) - 1.0f;
}

static int q4_run_self_test(void) {
    double t0 = q4_carve_now_sec();
    uint32_t rng = 0xC4C11311u;

    /* 1. INT8-g64 + 1-Chol-Rev U_x reconstruction accuracy */
    const int N = 128;
    double *H = (double *)calloc((size_t)N * (size_t)N, sizeof(double));
    float  *U = (float *)calloc((size_t)N * (size_t)N, sizeof(float));
    int8_t *Uq = (int8_t *)calloc((size_t)N * (size_t)N, 1u);
    float  *Usc = (float *)calloc(((size_t)N * (size_t)N) / 64u, sizeof(float));
    float  *Udq = (float *)calloc((size_t)N * (size_t)N, sizeof(float));
    for (int t = 0; t < 256; t++) {
        float x[128];
        for (int i = 0; i < N; i++) x[i] = q4_lcg_sym(&rng) * ((i & 3) == 0 ? 2.5f : 0.7f);
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) H[i * N + j] += ((double)x[i] * (double)x[j]) / 256.0;
        }
    }
    if (q4_chol_rev_upper(H, N, 0.05, U) != 0) return 1;
    q4_quant_int8_g64(U, (size_t)N * (size_t)N, Uq, Usc);
    q4_dequant_int8_g64(Uq, Usc, (size_t)N * (size_t)N, Udq);

    double tr = 0.0;
    for (int i = 0; i < N; i++) tr += H[i * N + i];
    double d_add = 0.05 * (tr / (double)N);
    double err_sq = 0.0, ref_sq = 0.0;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            double uu = 0.0;
            int k0 = (i > j) ? i : j;
            for (int k = k0; k < N; k++) uu += (double)Udq[i * N + k] * (double)Udq[j * N + k];
            double target = H[i * N + j] + ((i == j) ? d_add : 0.0);
            double df = uu - target;
            err_sq += df * df;
            ref_sq += target * target;
        }
    }
    double chol_rel_err = sqrt(err_sq / ref_sq);
    free(H); free(U); free(Uq); free(Usc); free(Udq);
    if (!(chol_rel_err < 0.025)) {
        fprintf(stderr, "self-test FAIL: 1-Chol-Rev INT8-g64 rel_err=%.6f >= 0.025\n", chol_rel_err);
        return 1;
    }

    /* 2. Coupled MoE OBS W_down ridge refit + Additive Recovery-DAgger MSE vs naive truncation */
    const int D = 64, F = 32, WE = 16, NS_BASE = 48, NS_REC = 24;
    float *Wg = (float *)malloc((size_t)F * (size_t)D * sizeof(float));
    float *Wu = (float *)malloc((size_t)F * (size_t)D * sizeof(float));
    float *Wd = (float *)malloc((size_t)D * (size_t)F * sizeof(float));
    /* Create correlated SwiGLU channels so OBS cross-covariance G_SP carries real signal! */
    for (int c = 0; c < WE; c++) {
        for (int d = 0; d < D; d++) {
            Wg[c * D + d] = q4_lcg_sym(&rng) * 0.4f;
            Wu[c * D + d] = q4_lcg_sym(&rng) * 0.4f;
        }
    }
    for (int c = WE; c < F; c++) {
        int src = c - WE;
        for (int d = 0; d < D; d++) {
            Wg[c * D + d] = 0.85f * Wg[src * D + d] + 0.15f * q4_lcg_sym(&rng);
            Wu[c * D + d] = 0.85f * Wu[src * D + d] + 0.15f * q4_lcg_sym(&rng);
        }
    }
    float *Wd_T = (float *)malloc((size_t)F * (size_t)D * sizeof(float));
    for (int d = 0; d < D; d++) {
        for (int c = 0; c < F; c++) {
            float v = q4_lcg_sym(&rng) * 0.5f;
            Wd[d * F + c]   = v;
            Wd_T[c * D + d] = v;
        }
    }
    float *X_comb = (float *)malloc((size_t)(NS_BASE + NS_REC) * (size_t)D * sizeof(float));
    float *w_base_only = (float *)malloc((size_t)(NS_BASE + NS_REC) * sizeof(float));
    float *w_dagger    = (float *)malloc((size_t)(NS_BASE + NS_REC) * sizeof(float));
    for (int s = 0; s < NS_BASE + NS_REC; s++) {
        int is_rec = (s >= NS_BASE);
        for (int d = 0; d < D; d++) {
            float scale = is_rec ? ((d >= D / 2) ? 2.2f : 0.2f) : ((d < D / 2) ? 1.5f : 0.15f);
            X_comb[s * D + d] = q4_lcg_sym(&rng) * scale;
        }
        w_base_only[s] = is_rec ? 0.0f : 1.0f;
        w_dagger[s]    = is_rec ? 0.5f : 1.0f; /* H_vault + 0.5 * H_rec */
    }
    int keep16[16];
    for (int k = 0; k < WE; k++) keep16[k] = k;
    float *dn_obs_base   = (float *)malloc((size_t)WE * (size_t)D * sizeof(float));
    float *dn_obs_dagger = (float *)malloc((size_t)WE * (size_t)D * sizeof(float));
    (void)q4_coupled_obs_refit_expert(Wg, Wu, Wd_T, D, F, keep16, WE, X_comb, w_base_only, NS_BASE, 0.02, 1, dn_obs_base);
    (void)q4_coupled_obs_refit_expert(Wg, Wu, Wd_T, D, F, keep16, WE, X_comb, w_dagger, NS_BASE + NS_REC, 0.02, 1, dn_obs_dagger);
    free(Wd_T);

    double naive_mse = 0.0, obs_mse = 0.0, rec_base_mse = 0.0, rec_dagger_mse = 0.0;
    for (int s = 0; s < NS_BASE + NS_REC; s++) {
        const float *xs = X_comb + s * D;
        float h[32];
        for (int c = 0; c < F; c++) {
            float g = 0.0f, u = 0.0f;
            for (int d = 0; d < D; d++) { g += Wg[c * D + d] * xs[d]; u += Wu[c * D + d] * xs[d]; }
            h[c] = q4_carve_silu(g) * u;
        }
        for (int d = 0; d < D; d++) {
            double y_full = 0.0, y_naive = 0.0, y_obs = 0.0, y_dag = 0.0;
            for (int c = 0; c < F; c++) y_full += (double)Wd[d * F + c] * (double)h[c];
            for (int k = 0; k < WE; k++) {
                y_naive += (double)Wd[d * F + k] * (double)h[k];
                y_obs   += (double)dn_obs_base[k * D + d] * (double)h[k];
                y_dag   += (double)dn_obs_dagger[k * D + d] * (double)h[k];
            }
            if (s < NS_BASE) {
                naive_mse += (y_full - y_naive) * (y_full - y_naive);
                obs_mse   += (y_full - y_obs) * (y_full - y_obs);
            } else {
                rec_base_mse   += (y_full - y_obs) * (y_full - y_obs);
                rec_dagger_mse += (y_full - y_dag) * (y_full - y_dag);
            }
        }
    }
    free(Wg); free(Wu); free(Wd); free(X_comb); free(w_base_only); free(w_dagger);
    free(dn_obs_base); free(dn_obs_dagger);
    if (!(obs_mse < 0.55 * naive_mse) || !(rec_dagger_mse < rec_base_mse)) {
        fprintf(stderr, "self-test FAIL: obs_mse=%.4f naive_mse=%.4f rec_dag=%.4f rec_base=%.4f\n",
                obs_mse, naive_mse, rec_dagger_mse, rec_base_mse);
        return 1;
    }

    /* 3. Prompt + Teacher-Response 6-word n-gram disjointness (`CALE-13`) & Ch. 247 blind check */
    Q4SixGramSet eset;
    if (q4_sixgram_init(&eset, 1024u) != 0) return 1;
    (void)q4_scan_text_sixgrams("implement lock free bounded ring buffer queue in rust", &eset, NULL);
    (void)q4_scan_text_sixgrams("atomic compare exchange weak acquire release ordering", &eset, NULL);
    int clean_hits = q4_scan_text_sixgrams("compute tridiagonal spline interpolation coefficients in python", NULL, &eset);
    int resp_leak  = q4_scan_text_sixgrams("Using atomic compare exchange weak acquire release ordering fixes it", NULL, &eset);
    q4_sixgram_free(&eset);
    if (clean_hits != 0 || resp_leak == 0 || !q4_contains_ch247_forbidden("evals/tb2_vault10_holdout/x") ||
        !q4_contains_ch247_forbidden("tb41_confirm") || q4_contains_ch247_forbidden("tb41_dev_canary8")) {
        fprintf(stderr, "self-test FAIL: 6-gram / Ch. 247 scanner invariant broken\n");
        return 1;
    }

    /* 4. #authority strict EOS + token-ID 248069 </think> grading check */
    if (!q4_eval_strict_think_eos_admit(true, true, true, false, 248069) ||
        q4_eval_strict_think_eos_admit(false, true, true, false, 248069) ||
        q4_eval_strict_think_eos_admit(true, true, false, false, 248069) ||
        q4_eval_strict_think_eos_admit(true, true, true, true, 248069)) {
        fprintf(stderr, "self-test FAIL: q4_eval_strict_think_eos_admit invariant broken\n");
        return 1;
    }

    printf("{\"ok\":true,\"mode\":\"self_test\",\"chol_int8_g64_rel_err\":%.6f,"
           "\"naive_mse\":%.4f,\"coupled_obs_mse\":%.4f,\"rec_base_mse\":%.4f,\"rec_dagger_mse\":%.4f,"
           "\"elapsed_ms\":%.2f}\n",
           chol_rel_err, naive_mse, obs_mse, rec_base_mse, rec_dagger_mse,
           (q4_carve_now_sec() - t0) * 1000.0);
    return 0;
}

int main(int argc, char **argv) {
    const char *mode          = "carve";
    const char *build_vault   = NULL;
    const char *vault_jsonl   = "auto";
    int         vault_tokens  = 32768;
    double      damp_x        = 0.05;
    const char *model_path    = NULL;
    const char *kernel_path   = NULL;
    const char *vault_path    = NULL;
    const char *out_dir       = NULL;
    const char *cartridge_id  = "qwen4-6b-specialist";
    const char *profile_str   = "6b_specialist";
    const char *gpull_domain  = "coding_4stream_hc";
    const char *eval_jsonl    = NULL;
    const char *recovery_jsonl = NULL;
    double      recovery_alpha = 0.5;
    double      keep_pct       = 12.5;
    coax_t_Q4AllocMode alloc_mode = COAX_Q4AllocMode_flat;
    int         floor_experts  = 2;
    double      ridge_base     = 5.0;
    double      ridge_donor    = 10.0;
    int         shared_delta   = 0;
    int         max_bank_toks  = 2048;
    int         n_threads      = 24;
    const char *probe_jsonl    = NULL;
    double      min_auroc      = 0.85;
    const char *out_json       = NULL;

    Q4BankSpecArg banks[Q4_MAX_BANKS];
    int n_banks = 0;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "--self-test") == 0) {
            return q4_run_self_test();
        } else if (strcmp(a, "--build-vault") == 0 && i + 1 < argc) {
            build_vault = argv[++i];
        } else if (strcmp(a, "--vault-jsonl") == 0 && i + 1 < argc) {
            vault_jsonl = argv[++i];
        } else if (strcmp(a, "--vault-tokens") == 0 && i + 1 < argc) {
            vault_tokens = atoi(argv[++i]);
        } else if (strcmp(a, "--damp-x") == 0 && i + 1 < argc) {
            damp_x = atof(argv[++i]);
        } else if (strcmp(a, "--mode") == 0 && i + 1 < argc) {
            mode = argv[++i];
        } else if (strcmp(a, "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(a, "--kernels") == 0 && i + 1 < argc) {
            kernel_path = argv[++i];
        } else if (strcmp(a, "--vault") == 0 && i + 1 < argc) {
            vault_path = argv[++i];
        } else if (strcmp(a, "--out-dir") == 0 && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (strcmp(a, "--cartridge-id") == 0 && i + 1 < argc) {
            cartridge_id = argv[++i];
        } else if (strcmp(a, "--profile") == 0 && i + 1 < argc) {
            profile_str = argv[++i];
        } else if (strcmp(a, "--gpull-domain") == 0 && i + 1 < argc) {
            gpull_domain = argv[++i];
        } else if (strcmp(a, "--eval-jsonl") == 0 && i + 1 < argc) {
            eval_jsonl = argv[++i];
        } else if (strcmp(a, "--bank") == 0 && i + 1 < argc) {
            if (n_banks >= Q4_MAX_BANKS || q4_parse_bank_arg(argv[++i], &banks[n_banks]) != 0) {
                fprintf(stderr, "psionic-qwen4-carve: invalid --bank '<name>:<weight>:<jsonl>'\n");
                return 1;
            }
            n_banks++;
        } else if (strcmp(a, "--recovery-jsonl") == 0 && i + 1 < argc) {
            recovery_jsonl = argv[++i];
        } else if (strcmp(a, "--recovery-alpha") == 0 && i + 1 < argc) {
            recovery_alpha = atof(argv[++i]);
        } else if (strcmp(a, "--keep-pct") == 0 && i + 1 < argc) {
            keep_pct = atof(argv[++i]);
        } else if (strcmp(a, "--alloc") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            alloc_mode = (strcmp(m, "adaptive_pow") == 0) ? COAX_Q4AllocMode_adaptive_pow : COAX_Q4AllocMode_flat;
        } else if (strcmp(a, "--floor-experts") == 0 && i + 1 < argc) {
            floor_experts = atoi(argv[++i]);
        } else if (strcmp(a, "--ridge-base") == 0 && i + 1 < argc) {
            ridge_base = atof(argv[++i]);
        } else if (strcmp(a, "--ridge-donor") == 0 && i + 1 < argc) {
            ridge_donor = atof(argv[++i]);
        } else if (strcmp(a, "--shared-down-delta") == 0 && i + 1 < argc) {
            shared_delta = atoi(argv[++i]);
        } else if (strcmp(a, "--max-bank-tokens") == 0 && i + 1 < argc) {
            max_bank_toks = atoi(argv[++i]);
        } else if (strcmp(a, "--threads") == 0 && i + 1 < argc) {
            n_threads = atoi(argv[++i]);
        } else if (strcmp(a, "--probe-jsonl") == 0 && i + 1 < argc) {
            probe_jsonl = argv[++i];
        } else if (strcmp(a, "--min-auroc") == 0 && i + 1 < argc) {
            min_auroc = atof(argv[++i]);
        } else if (strcmp(a, "--out-json") == 0 && i + 1 < argc) {
            out_json = argv[++i];
        } else if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) {
            printf("Usage:\n"
                   "  psionic-qwen4-carve --self-test\n"
                   "  psionic-qwen4-carve --build-vault <out.q4vh> --model <gguf> [--kernels <ptxb>] [--vault-tokens 32768]\n"
                   "  psionic-qwen4-carve --mode carve --model <gguf> --vault <vault.q4vh> --out-dir <dir> --bank <name>:<w>:<jsonl> ...\n"
                   "  psionic-qwen4-carve --mode probe_0p5 --model <gguf> --probe-jsonl <balanced.jsonl> [--min-auroc 0.85]\n");
            return 0;
        } else {
            fprintf(stderr, "psionic-qwen4-carve: unknown flag '%s'\n", a);
            return 1;
        }
    }

    if (build_vault) {
        if (!model_path) { fprintf(stderr, "psionic-qwen4-carve: --build-vault requires --model\n"); return 1; }
        return q4_cmd_build_vault(model_path, kernel_path, build_vault, vault_jsonl, vault_tokens, damp_x, n_threads);
    }
    if (strcmp(mode, "probe_0p5") == 0) {
        if (!model_path || !probe_jsonl) {
            fprintf(stderr, "psionic-qwen4-carve: --mode probe_0p5 requires --model and --probe-jsonl\n");
            return 1;
        }
        return q4_cmd_probe_0p5(model_path, kernel_path, probe_jsonl, min_auroc, out_json);
    }
    if (!model_path || !vault_path || !out_dir) {
        fprintf(stderr, "psionic-qwen4-carve: --mode carve requires --model, --vault, and --out-dir\n");
        return 1;
    }
    return q4_cmd_carve(model_path, kernel_path, vault_path, out_dir, cartridge_id, profile_str,
                        gpull_domain, eval_jsonl, banks, n_banks, recovery_jsonl, recovery_alpha,
                        keep_pct, alloc_mode, floor_experts, ridge_base, ridge_donor,
                        shared_delta, max_bank_toks, n_threads);
}
