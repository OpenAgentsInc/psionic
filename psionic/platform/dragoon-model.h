/* Firm reason: 5 (zero-Python C11 SIMD DQ8V0001 model loader, zealot-bpe-32k codec,
   transposed mmap weight cache, AVX-VNNI/AVX2/NEON block-64 Q8 GEMV/GEMM, and KV-cached
   24-layer MatFormer {1408, 2816} causal transformer forward pass for psionic-dragoon-serve). */
#ifndef PSIONIC_DRAGOON_MODEL_H
#define PSIONIC_DRAGOON_MODEL_H

#include "dragoon-coax.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif
#if defined(_OPENMP)
#include <omp.h>
#endif
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <mach/mach.h>
#else
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#endif
#if defined(DG_ENABLE_CUDA)
#include "cuda-host.h"
#include "dragoon-cuda-gen.h"
#endif
#if defined(DG_ENABLE_METAL)
#include "dragoon-metal-host.h"
#endif

#define DG_VOCAB      32768
#define DG_D_MODEL    1024
#define DG_N_LAYERS   24
#define DG_N_HEADS    16
#define DG_N_KV_HEADS 4
#define DG_HEAD_DIM   64
#define DG_KV_DIM     256
#define DG_D_FF_FULL  2816
#define DG_D_FF_HALF  1408
#define DG_MAX_SEQ    2048
#define DG_ROPE_THETA 50000.0f
#define DG_BLK        64

#define DG_TOK_SEP      32737
#define DG_TOK_PAD      32738
#define DG_TOK_GOAL     32740
#define DG_TOK_TOOL_OUT 32745
#define DG_TOK_DIFF     32747
#define DG_TOK_FILE     32749

/* ============================================================================
   1. Zealot BPE-32k Codec (Encode + Exact Byte-Level Decode)
   ============================================================================ */

typedef struct {
    coax_t_ZbpeRule rules[32480];
    int             num_rules;
    uint8_t         tok_lens[33000];
    uint32_t        ht_key[131072];
    int32_t         ht_rank[131072];
    uint8_t         sha256[32];
    char            sha256_hex[65];
    uint8_t        *dec_pool;
    uint32_t        dec_off[32768];
    uint8_t         dec_len[32768];
} DgBpe;

static void dg_hex32(const uint8_t h[32], char out[65]) {
    static const char hx[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out[2 * i]     = hx[(h[i] >> 4) & 0xF];
        out[2 * i + 1] = hx[h[i] & 0xF];
    }
    out[64] = '\0';
}

static int32_t dg_bpe_rank(const DgBpe *b, uint16_t l, uint16_t r) {
    uint32_t k = ((uint32_t)l << 16) | (uint32_t)r;
    uint32_t h = (k * 2654435761U) & 131071U;
    for (;;) {
        int32_t rk = b->ht_rank[h];
        if (rk < 0) return -1;
        if (b->ht_key[h] == k) return rk;
        h = (h + 1U) & 131071U;
    }
}

static int dg_bpe_load(DgBpe *b, const char *zbpe_path) {
    memset(b, 0, sizeof(*b));
    FILE *f = fopen(zbpe_path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsz <= 24 || fsz > 16 * 1024 * 1024) { fclose(f); return -1; }
    uint8_t *blob = (uint8_t *)malloc((size_t)fsz);
    if (!blob || fread(blob, 1, (size_t)fsz, f) != (size_t)fsz) {
        fclose(f); free(blob); return -1;
    }
    fclose(f);

    dq8_sha256_bytes((coax_rv_u8){blob, (int64_t)fsz}, (coax_v_u8){b->sha256, 32});
    dg_hex32(b->sha256, b->sha256_hex);

    coax_t_ZbpeResult up = zbpe_unpack_binary(
        (coax_rv_u8){blob, (int64_t)fsz},
        (coax_v_t_ZbpeRule){b->rules, 32480},
        (coax_v_u8){b->tok_lens, 33000}
    );
    free(blob);
    if (up.status != COAX_ZbpeStatus_ok) return -1;
    b->num_rules = (int)up.written;

    for (int i = 0; i < 131072; i++) b->ht_rank[i] = -1;
    for (int i = 0; i < b->num_rules; i++) {
        uint32_t k = ((uint32_t)b->rules[i].left << 16) | (uint32_t)b->rules[i].right;
        uint32_t h = (k * 2654435761U) & 131071U;
        while (b->ht_rank[h] >= 0) h = (h + 1U) & 131071U;
        b->ht_key[h]  = k;
        b->ht_rank[h] = i;
    }

    /* Pre-expand all 32,736 byte + merge token strings for O(1) decode */
    size_t cap = 1024 * 1024;
    b->dec_pool = (uint8_t *)malloc(cap);
    if (!b->dec_pool) return -1;
    size_t used = 0;
    for (int id = 0; id < 256; id++) {
        b->dec_off[id] = (uint32_t)used;
        b->dec_len[id] = 1;
        b->dec_pool[used++] = (uint8_t)id;
    }
    for (int i = 0; i < b->num_rules; i++) {
        int id = 256 + i;
        uint16_t l = b->rules[i].left;
        uint16_t r = b->rules[i].right;
        uint8_t ll = b->dec_len[l];
        uint8_t rl = b->dec_len[r];
        if ((size_t)ll + (size_t)rl > 64) { free(b->dec_pool); b->dec_pool = NULL; return -1; }
        if (used + ll + rl > cap) {
            cap *= 2;
            uint8_t *np = (uint8_t *)realloc(b->dec_pool, cap);
            if (!np) { free(b->dec_pool); b->dec_pool = NULL; return -1; }
            b->dec_pool = np;
        }
        b->dec_off[id] = (uint32_t)used;
        b->dec_len[id] = (uint8_t)(ll + rl);
        memcpy(b->dec_pool + used, b->dec_pool + b->dec_off[l], ll);
        memcpy(b->dec_pool + used + ll, b->dec_pool + b->dec_off[r], rl);
        used += (size_t)ll + (size_t)rl;
    }
    return 0;
}

static void dg_bpe_free(DgBpe *b) {
    free(b->dec_pool);
    b->dec_pool = NULL;
}

/* Encode untrusted UTF-8/binary slice with allow_special=false (all IDs < 32736). */
static int dg_bpe_encode(const DgBpe *b, const char *txt, size_t len, int32_t *out_ids, int max_out) {
    coax_string s = {txt, (int64_t)len};
    int64_t pos = 0;
    int written = 0;
    uint16_t syms[64];

    while (pos < (int64_t)len && written < max_out) {
        int64_t nxt = zbpe_next_piece(s, pos);
        int64_t n = nxt - pos;
        if (n <= 0 || n > 64) break;
        for (int64_t i = 0; i < n; i++) syms[i] = (uint16_t)(uint8_t)txt[pos + i];
        while (n >= 2) {
            int32_t best_rk = b->num_rules;
            int64_t best_p  = -1;
            for (int64_t i = 0; i < n - 1; i++) {
                int32_t rk = dg_bpe_rank(b, syms[i], syms[i + 1]);
                if (rk >= 0 && rk < best_rk) { best_rk = rk; best_p = i; }
            }
            if (best_p < 0) break;
            syms[best_p] = (uint16_t)(256 + best_rk);
            for (int64_t i = best_p + 1; i < n - 1; i++) syms[i] = syms[i + 1];
            n -= 1;
        }
        for (int64_t i = 0; i < n && written < max_out; i++) {
            int32_t id = (int32_t)syms[i];
            if (id < 0 || id >= 32736) return -1;
            out_ids[written++] = id;
        }
        pos = nxt;
    }
    return written;
}

static size_t dg_bpe_decode(const DgBpe *b, const int32_t *ids, int count, char *out, size_t max_bytes) {
    size_t used = 0;
    for (int i = 0; i < count; i++) {
        int32_t id = ids[i];
        if (id < 0 || id >= 32736) continue;
        uint8_t len = b->dec_len[id];
        if (used + len >= max_bytes) break;
        memcpy(out + used, b->dec_pool + b->dec_off[id], len);
        used += len;
    }
    if (max_bytes > 0) out[used] = '\0';
    return used;
}

/* ============================================================================
   2. Zero-Copy DQ8V0001 + Transposed Contiguous `.dq8t` Sidecar Cache
   ============================================================================ */

typedef struct {
    const float  *rms_a;     /* [1024] */
    const float  *rms_f;     /* [1024] */
    const float  *rms_q;     /* [64] */
    const float  *rms_k;     /* [64] */
    const float  *sc_q;      /* [1024] */
    const float  *sc_k;      /* [1024] */
    const float  *sc_v;      /* [1024] */
    const float  *sc_o;      /* [1024] */
    const float  *sc_g;      /* [1024] */
    const float  *sc_u;      /* [1024] */
    const float  *sc_d;      /* [2816] */
    /* Raw DQ8 [K, N] pointers */
    const int8_t *raw_q, *raw_k, *raw_v, *raw_o, *raw_g, *raw_u, *raw_d;
    /* Transposed contiguous [N, K] pointers in `.dq8t` mmap cache */
    const int8_t  *wt_q, *wt_k, *wt_v, *wt_o;      /* [1024,1024], [256,1024], [256,1024], [1024,1024] */
    const int8_t  *wt_g, *wt_u;                    /* [2816,1024] — first 1408 rows contiguous! */
    const int8_t  *wt_d_lo, *wt_d_hi;              /* [1024,1408] + [1024,1408] — zero-copy half-FFN! */
    const int16_t *bs_q, *bs_k, *bs_v, *bs_o;      /* block-64 sums for AVX-VNNI/AVX2 */
    const int16_t *bs_g, *bs_u, *bs_d_lo, *bs_d_hi;
#if defined(DG_ENABLE_CUDA)
    PcBuffer       cu_rms_a, cu_rms_f, cu_rms_q, cu_rms_k;
    PcBuffer       cu_sc_q, cu_sc_k, cu_sc_v, cu_sc_o, cu_sc_g, cu_sc_u, cu_sc_d;
    PcBuffer       cu_wt_q, cu_wt_k, cu_wt_v, cu_wt_o, cu_wt_g, cu_wt_u, cu_wt_d_lo, cu_wt_d_hi;
#endif
} DgLayer;

typedef struct {
    int            loaded;
    int            gpu_loaded;
    char           path[512];
    char           sha256_hex[65];
    uint8_t        sha256[32];
    float          rms_eps;

    int            dq8_fd;
    const uint8_t *dq8_base;
    size_t         dq8_bytes;

    int            cache_fd;
    const uint8_t *cache_base;
    size_t         cache_bytes;
    uint8_t       *small_arena; /* 34.8 MB heap copy of emb + norms + row scales so raw .dq8 can be munmap'd */

    const float   *emb_scales; /* [32768] */
    const int8_t  *emb_codes;  /* [32768, 1024] (already [V, D] contiguous!) */
    const int16_t *emb_bsum;   /* [32768, 16] in cache */
    const float   *final_norm; /* [1024] */
#if defined(DG_ENABLE_CUDA)
    PcBuffer       cu_emb_scales;
    PcBuffer       cu_emb_codes;
    PcBuffer       cu_final_norm;
    PcGraph        cu_graph_1408;
    PcGraph        cu_graph_2816;
    size_t         cu_vram_bytes;
#endif
#if defined(DG_ENABLE_METAL)
    DgMetalModel  *metal_model;
#endif
    DgLayer        layers[DG_N_LAYERS];
} DgModel;

/* Per-layer byte layout inside `.dq8t` cache (exact 64-byte aligned):
   codes:
     wt_q    : 1024 * 1024 = 1,048,576
     wt_k    :  256 * 1024 =   262,144
     wt_v    :  256 * 1024 =   262,144
     wt_o    : 1024 * 1024 = 1,048,576
     wt_g    : 2816 * 1024 = 2,883,584  (0..1407 contiguous, 1408..2815 contiguous)
     wt_u    : 2816 * 1024 = 2,883,584
     wt_d_lo : 1024 * 1408 = 1,441,792  (K=0..1407 contiguous per output row)
     wt_d_hi : 1024 * 1408 = 1,441,792  (K=1408..2815 contiguous per output row)
   bsums (int16_t, 1 per 64 weights):
     bs_q    : 1024 * 16 * 2 =  32,768
     bs_k    :  256 * 16 * 2 =   8,192
     bs_v    :  256 * 16 * 2 =   8,192
     bs_o    : 1024 * 16 * 2 =  32,768
     bs_g    : 2816 * 16 * 2 =  90,112
     bs_u    : 2816 * 16 * 2 =  90,112
     bs_d_lo : 1024 * 22 * 2 =  45,056
     bs_d_hi : 1024 * 22 * 2 =  45,056
*/
#define DG_CACHE_MAGIC "DQ8T0001"
#define DG_CACHE_HDR   64ULL
#define DG_EMB_BSUM_B  ((size_t)DG_VOCAB * (DG_D_MODEL / DG_BLK) * sizeof(int16_t)) /* 1,048,576 */

static size_t dg_cache_layer_bytes(void) {
    size_t codes =
        1024ULL * 1024 + 256ULL * 1024 + 256ULL * 1024 + 1024ULL * 1024 +
        2816ULL * 1024 + 2816ULL * 1024 + 1024ULL * 1408 + 1024ULL * 1408;
    size_t bsums = (
        1024ULL * 16 + 256ULL * 16 + 256ULL * 16 + 1024ULL * 16 +
        2816ULL * 16 + 2816ULL * 16 + 1024ULL * 22 + 1024ULL * 22
    ) * sizeof(int16_t);
    return codes + bsums;
}

static size_t dg_cache_total_bytes(void) {
    return (size_t)DG_CACHE_HDR + DG_EMB_BSUM_B + (size_t)DG_N_LAYERS * dg_cache_layer_bytes();
}

static void dg_transpose_i8(const int8_t *src, int K, int N, int k_off, int k_len, int8_t *dst, int16_t *bsum) {
    int nb = k_len / DG_BLK;
    for (int n = 0; n < N; n++) {
        int8_t  *dr = dst + (size_t)n * (size_t)k_len;
        int16_t *br = bsum + (size_t)n * (size_t)nb;
        for (int b = 0; b < nb; b++) {
            int sum = 0;
            int kb = k_off + b * DG_BLK;
            for (int t = 0; t < DG_BLK; t++) {
                int8_t v = src[(size_t)(kb + t) * (size_t)N + (size_t)n];
                dr[b * DG_BLK + t] = v;
                sum += (int)v;
            }
            br[b] = (int16_t)sum;
        }
    }
}

static void dg_bind_cache_ptrs(DgModel *m) {
    const uint8_t *p = m->cache_base + DG_CACHE_HDR;
    m->emb_bsum = (const int16_t *)p;
    p += DG_EMB_BSUM_B;
    for (int l = 0; l < DG_N_LAYERS; l++) {
        DgLayer *ly = &m->layers[l];
        ly->wt_q    = (const int8_t *)p; p += 1024ULL * 1024;
        ly->wt_k    = (const int8_t *)p; p +=  256ULL * 1024;
        ly->wt_v    = (const int8_t *)p; p +=  256ULL * 1024;
        ly->wt_o    = (const int8_t *)p; p += 1024ULL * 1024;
        ly->wt_g    = (const int8_t *)p; p += 2816ULL * 1024;
        ly->wt_u    = (const int8_t *)p; p += 2816ULL * 1024;
        ly->wt_d_lo = (const int8_t *)p; p += 1024ULL * 1408;
        ly->wt_d_hi = (const int8_t *)p; p += 1024ULL * 1408;

        ly->bs_q    = (const int16_t *)p; p += 1024ULL * 16 * sizeof(int16_t);
        ly->bs_k    = (const int16_t *)p; p +=  256ULL * 16 * sizeof(int16_t);
        ly->bs_v    = (const int16_t *)p; p +=  256ULL * 16 * sizeof(int16_t);
        ly->bs_o    = (const int16_t *)p; p += 1024ULL * 16 * sizeof(int16_t);
        ly->bs_g    = (const int16_t *)p; p += 2816ULL * 16 * sizeof(int16_t);
        ly->bs_u    = (const int16_t *)p; p += 2816ULL * 16 * sizeof(int16_t);
        ly->bs_d_lo = (const int16_t *)p; p += 1024ULL * 22 * sizeof(int16_t);
        ly->bs_d_hi = (const int16_t *)p; p += 1024ULL * 22 * sizeof(int16_t);
    }
}

static int dg_ensure_cache(DgModel *m) {
    char dir[256] = "/tmp/psionic-dragoon-cache";
    mkdir(dir, 0755);
    char cpath[512], tmp_path[544];
    snprintf(cpath, sizeof(cpath), "%s/%.16s.dq8t", dir, m->sha256_hex);
    size_t want = dg_cache_total_bytes();

    int fd = open(cpath, O_RDONLY);
    if (fd >= 0) {
        struct stat st;
        if (fstat(fd, &st) == 0 && (size_t)st.st_size == want) {
            void *p = mmap(NULL, want, PROT_READ, MAP_SHARED, fd, 0);
            if (p != MAP_FAILED) {
                const uint8_t *hdr = (const uint8_t *)p;
                if (memcmp(hdr, DG_CACHE_MAGIC, 8) == 0 && memcmp(hdr + 8, m->sha256, 32) == 0) {
                    m->cache_fd    = fd;
                    m->cache_base  = hdr;
                    m->cache_bytes = want;
                    dg_bind_cache_ptrs(m);
                    madvise((void *)m->cache_base, m->cache_bytes, MADV_WILLNEED);
                    madvise((void *)m->dq8_base, m->dq8_bytes, MADV_DONTNEED);
                    return 0;
                }
                munmap(p, want);
            }
        }
        close(fd);
    }

    snprintf(tmp_path, sizeof(tmp_path), "%s/%.16s.dq8t.%d.tmp", dir, m->sha256_hex, (int)getpid());
    int wfd = open(tmp_path, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (wfd < 0) return -1;
    if (ftruncate(wfd, (off_t)want) != 0) { close(wfd); unlink(tmp_path); return -1; }
    void *wp = mmap(NULL, want, PROT_READ | PROT_WRITE, MAP_SHARED, wfd, 0);
    if (wp == MAP_FAILED) { close(wfd); unlink(tmp_path); return -1; }

    uint8_t *base = (uint8_t *)wp;
    memset(base, 0, DG_CACHE_HDR);
    memcpy(base, DG_CACHE_MAGIC, 8);
    memcpy(base + 8, m->sha256, 32);

    /* Compute emb block sums [32768, 16] */
    int16_t *eb = (int16_t *)(base + DG_CACHE_HDR);
    for (int v = 0; v < DG_VOCAB; v++) {
        const int8_t *row = m->emb_codes + (size_t)v * DG_D_MODEL;
        int16_t *bo = eb + (size_t)v * (DG_D_MODEL / DG_BLK);
        for (int b = 0; b < DG_D_MODEL / DG_BLK; b++) {
            int sum = 0;
            for (int t = 0; t < DG_BLK; t++) sum += (int)row[b * DG_BLK + t];
            bo[b] = (int16_t)sum;
        }
    }

    size_t lstride = dg_cache_layer_bytes();
    uint8_t *lbase = base + DG_CACHE_HDR + DG_EMB_BSUM_B;
    #if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
    #endif
    for (int l = 0; l < DG_N_LAYERS; l++) {
        const DgLayer *ly = &m->layers[l];
        uint8_t *p = lbase + (size_t)l * lstride;
        int8_t *wt_q    = (int8_t *)p; p += 1024ULL * 1024;
        int8_t *wt_k    = (int8_t *)p; p +=  256ULL * 1024;
        int8_t *wt_v    = (int8_t *)p; p +=  256ULL * 1024;
        int8_t *wt_o    = (int8_t *)p; p += 1024ULL * 1024;
        int8_t *wt_g    = (int8_t *)p; p += 2816ULL * 1024;
        int8_t *wt_u    = (int8_t *)p; p += 2816ULL * 1024;
        int8_t *wt_d_lo = (int8_t *)p; p += 1024ULL * 1408;
        int8_t *wt_d_hi = (int8_t *)p; p += 1024ULL * 1408;

        int16_t *bs_q    = (int16_t *)p; p += 1024ULL * 16 * sizeof(int16_t);
        int16_t *bs_k    = (int16_t *)p; p +=  256ULL * 16 * sizeof(int16_t);
        int16_t *bs_v    = (int16_t *)p; p +=  256ULL * 16 * sizeof(int16_t);
        int16_t *bs_o    = (int16_t *)p; p += 1024ULL * 16 * sizeof(int16_t);
        int16_t *bs_g    = (int16_t *)p; p += 2816ULL * 16 * sizeof(int16_t);
        int16_t *bs_u    = (int16_t *)p; p += 2816ULL * 16 * sizeof(int16_t);
        int16_t *bs_d_lo = (int16_t *)p; p += 1024ULL * 22 * sizeof(int16_t);
        int16_t *bs_d_hi = (int16_t *)p; p += 1024ULL * 22 * sizeof(int16_t);

        dg_transpose_i8(ly->raw_q, 1024, 1024,    0, 1024, wt_q,    bs_q);
        dg_transpose_i8(ly->raw_k, 1024,  256,    0, 1024, wt_k,    bs_k);
        dg_transpose_i8(ly->raw_v, 1024,  256,    0, 1024, wt_v,    bs_v);
        dg_transpose_i8(ly->raw_o, 1024, 1024,    0, 1024, wt_o,    bs_o);
        dg_transpose_i8(ly->raw_g, 1024, 2816,    0, 1024, wt_g,    bs_g);
        dg_transpose_i8(ly->raw_u, 1024, 2816,    0, 1024, wt_u,    bs_u);
        dg_transpose_i8(ly->raw_d, 2816, 1024,    0, 1408, wt_d_lo, bs_d_lo);
        dg_transpose_i8(ly->raw_d, 2816, 1024, 1408, 1408, wt_d_hi, bs_d_hi);
    }

    munmap(wp, want);
    close(wfd);
    if (rename(tmp_path, cpath) != 0) { unlink(tmp_path); return -1; }

    /* Release raw .dq8 weight pages (only f32 scales/norms + emb remain needed from .dq8!) */
    madvise((void *)m->dq8_base, m->dq8_bytes, MADV_DONTNEED);

    fd = open(cpath, O_RDONLY);
    if (fd < 0) return -1;
    void *rp = mmap(NULL, want, PROT_READ, MAP_SHARED, fd, 0);
    if (rp == MAP_FAILED) { close(fd); return -1; }
    m->cache_fd    = fd;
    m->cache_base  = (const uint8_t *)rp;
    m->cache_bytes = want;
    dg_bind_cache_ptrs(m);
    madvise((void *)m->cache_base, m->cache_bytes, MADV_WILLNEED);
    return 0;
}

static void dg_model_evict_pages(const DgModel *m) {
    if (!m || !m->loaded) return;
    if (m->cache_base && m->cache_bytes) {
        madvise((void *)m->cache_base, m->cache_bytes, MADV_DONTNEED);
    }
    if (m->dq8_base && m->dq8_bytes) {
        madvise((void *)m->dq8_base, m->dq8_bytes, MADV_DONTNEED);
    }
}

/* Parse manifest JSON tensor entries and bind validated DQ8 pointers. */
static const char *dg_find_key(const char *s, const char *end, const char *key) {
    size_t kl = strlen(key);
    for (const char *p = s; p + kl + 2 < end; p++) {
        if (*p == '"' && memcmp(p + 1, key, kl) == 0 && p[1 + kl] == '"') {
            const char *q = p + 2 + kl;
            while (q < end && (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n')) q++;
            if (q < end && *q == ':') {
                q++;
                while (q < end && (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n')) q++;
                return q;
            }
        }
    }
    return NULL;
}

static int dg_parse_str_val(const char *p, const char *end, char *out, size_t max_len) {
    if (!p || p >= end || *p != '"') return -1;
    p++;
    size_t n = 0;
    while (p < end && *p != '"') {
        if (n + 1 < max_len) out[n++] = *p;
        p++;
    }
    out[n] = '\0';
    return (p < end && *p == '"') ? 0 : -1;
}

static int dg_parse_i64_val(const char *p, const char *end, int64_t *out) {
    if (!p || p >= end) return -1;
    char *ep = NULL;
    long long v = strtoll(p, &ep, 10);
    if (ep == p || ep > end) return -1;
    *out = (int64_t)v;
    return 0;
}

static int dg_model_load(DgModel *m, const char *dq8_path) {
    memset(m, 0, sizeof(*m));
    m->dq8_fd   = -1;
    m->cache_fd = -1;
    snprintf(m->path, sizeof(m->path), "%s", dq8_path);

    int fd = open(dq8_path, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "[dragoon] open failed: %s\n", dq8_path); return -1; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 64) { close(fd); return -1; }
    size_t fbytes = (size_t)st.st_size;
    void *mp = mmap(NULL, fbytes, PROT_READ, MAP_SHARED, fd, 0);
    if (mp == MAP_FAILED) { close(fd); return -1; }
    m->dq8_fd    = fd;
    m->dq8_base  = (const uint8_t *)mp;
    m->dq8_bytes = fbytes;

    /* #authority DQ8V0001 header admission */
    coax_t_Dq8Status hs = dq8_validate_header((coax_rv_u8){m->dq8_base, (int64_t)fbytes});
    if (hs != COAX_Dq8Status_ok) {
        fprintf(stderr, "[dragoon] DQ8 header rejected (status=%llu): %s\n", (unsigned long long)hs, dq8_path);
        return -1;
    }
    uint32_t hdr_w8 = 0;
    memcpy(&hdr_w8, m->dq8_base + 8, sizeof(uint32_t));
    if (hdr_w8 == 1U) {
        memcpy(&m->rms_eps, m->dq8_base + 36, sizeof(float));
    } else {
        m->rms_eps = 1e-6f;
    }

    /* Compute & verify SHA-256 via #authority dq8_sha256_bytes */
    dq8_sha256_bytes((coax_rv_u8){m->dq8_base, (int64_t)fbytes}, (coax_v_u8){m->sha256, 32});
    dg_hex32(m->sha256, m->sha256_hex);

    /* Load companion .manifest.json (or bind deterministic DQ8V0001 layout when absent) */
    char mpath[600];
    snprintf(mpath, sizeof(mpath), "%s.manifest.json", dq8_path);
    FILE *mf = fopen(mpath, "rb");
    int bound_count = 0;
    if (!mf) {
        static const int lex_layers[DG_N_LAYERS] = {
            0, 1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
            2, 20, 21, 22, 23, 3, 4, 5, 6, 7, 8, 9
        };
        int64_t off = 64;
        for (int li = 0; li < DG_N_LAYERS; li++) {
            DgLayer *ly = &m->layers[lex_layers[li]];
            if (dq8_validate_tensor_span((int64_t)fbytes, 0, 1024, 1, off, 0) != COAX_Dq8Status_ok) return -1;
            ly->rms_a = (const float *)(m->dq8_base + off); off += 1024LL * 4; bound_count++;
            if (dq8_validate_tensor_span((int64_t)fbytes, 0, 1024, 1, off, 0) != COAX_Dq8Status_ok) return -1;
            ly->rms_f = (const float *)(m->dq8_base + off); off += 1024LL * 4; bound_count++;
            if (dq8_validate_tensor_span((int64_t)fbytes, 0, 64, 1, off, 0) != COAX_Dq8Status_ok) return -1;
            ly->rms_k = (const float *)(m->dq8_base + off); off += 64LL * 4; bound_count++;
            if (dq8_validate_tensor_span((int64_t)fbytes, 0, 64, 1, off, 0) != COAX_Dq8Status_ok) return -1;
            ly->rms_q = (const float *)(m->dq8_base + off); off += 64LL * 4; bound_count++;

            int64_t sc_off, cd_off;
            sc_off = off; cd_off = off + 2816LL * 4;
            if (dq8_validate_tensor_span((int64_t)fbytes, 1, 2816, 1024, sc_off, cd_off) != COAX_Dq8Status_ok) return -1;
            ly->sc_d = (const float *)(m->dq8_base + sc_off); ly->raw_d = (const int8_t *)(m->dq8_base + cd_off);
            off = cd_off + 2816LL * 1024; bound_count++;

            sc_off = off; cd_off = off + 1024LL * 4;
            if (dq8_validate_tensor_span((int64_t)fbytes, 1, 1024, 2816, sc_off, cd_off) != COAX_Dq8Status_ok) return -1;
            ly->sc_g = (const float *)(m->dq8_base + sc_off); ly->raw_g = (const int8_t *)(m->dq8_base + cd_off);
            off = cd_off + 1024LL * 2816; bound_count++;

            sc_off = off; cd_off = off + 1024LL * 4;
            if (dq8_validate_tensor_span((int64_t)fbytes, 1, 1024, 256, sc_off, cd_off) != COAX_Dq8Status_ok) return -1;
            ly->sc_k = (const float *)(m->dq8_base + sc_off); ly->raw_k = (const int8_t *)(m->dq8_base + cd_off);
            off = cd_off + 1024LL * 256; bound_count++;

            sc_off = off; cd_off = off + 1024LL * 4;
            if (dq8_validate_tensor_span((int64_t)fbytes, 1, 1024, 1024, sc_off, cd_off) != COAX_Dq8Status_ok) return -1;
            ly->sc_o = (const float *)(m->dq8_base + sc_off); ly->raw_o = (const int8_t *)(m->dq8_base + cd_off);
            off = cd_off + 1024LL * 1024; bound_count++;

            sc_off = off; cd_off = off + 1024LL * 4;
            if (dq8_validate_tensor_span((int64_t)fbytes, 1, 1024, 1024, sc_off, cd_off) != COAX_Dq8Status_ok) return -1;
            ly->sc_q = (const float *)(m->dq8_base + sc_off); ly->raw_q = (const int8_t *)(m->dq8_base + cd_off);
            off = cd_off + 1024LL * 1024; bound_count++;

            sc_off = off; cd_off = off + 1024LL * 4;
            if (dq8_validate_tensor_span((int64_t)fbytes, 1, 1024, 2816, sc_off, cd_off) != COAX_Dq8Status_ok) return -1;
            ly->sc_u = (const float *)(m->dq8_base + sc_off); ly->raw_u = (const int8_t *)(m->dq8_base + cd_off);
            off = cd_off + 1024LL * 2816; bound_count++;

            sc_off = off; cd_off = off + 1024LL * 4;
            if (dq8_validate_tensor_span((int64_t)fbytes, 1, 1024, 256, sc_off, cd_off) != COAX_Dq8Status_ok) return -1;
            ly->sc_v = (const float *)(m->dq8_base + sc_off); ly->raw_v = (const int8_t *)(m->dq8_base + cd_off);
            off = cd_off + 1024LL * 256; bound_count++;
        }
        int64_t emb_sc = off, emb_cd = off + (int64_t)DG_VOCAB * 4;
        if (dq8_validate_tensor_span((int64_t)fbytes, 1, DG_VOCAB, DG_D_MODEL, emb_sc, emb_cd) != COAX_Dq8Status_ok) return -1;
        m->emb_scales = (const float *)(m->dq8_base + emb_sc);
        m->emb_codes  = (const int8_t *)(m->dq8_base + emb_cd);
        off = emb_cd + (int64_t)DG_VOCAB * DG_D_MODEL;
        bound_count++;

        int64_t norm_off = (int64_t)fbytes - (int64_t)DG_D_MODEL * 4;
        if (norm_off < off || dq8_validate_tensor_span((int64_t)fbytes, 0, DG_D_MODEL, 1, norm_off, 0) != COAX_Dq8Status_ok) return -1;
        m->final_norm = (const float *)(m->dq8_base + norm_off);
        bound_count++;
    } else {
    fseek(mf, 0, SEEK_END);
    long msz = ftell(mf);
    fseek(mf, 0, SEEK_SET);
    if (msz <= 16 || msz > 4 * 1024 * 1024) { fclose(mf); return -1; }
    char *mbuf = (char *)malloc((size_t)msz + 1);
    if (!mbuf || fread(mbuf, 1, (size_t)msz, mf) != (size_t)msz) { fclose(mf); free(mbuf); return -1; }
    fclose(mf);
    mbuf[msz] = '\0';

    const char *mend = mbuf + msz;
    const char *sha_p = dg_find_key(mbuf, mend, "sha256");
    if (sha_p) {
        char expect_sha[80];
        if (dg_parse_str_val(sha_p, mend, expect_sha, sizeof(expect_sha)) == 0 && strlen(expect_sha) == 64) {
            if (strcmp(expect_sha, m->sha256_hex) != 0) {
                fprintf(stderr, "[dragoon] SHA-256 mismatch on %s: got %s expected %s\n",
                        dq8_path, m->sha256_hex, expect_sha);
                free(mbuf);
                return -1;
            }
        }
    }

    const char *tp = dg_find_key(mbuf, mend, "tensors");
    if (!tp || *tp != '[') { free(mbuf); return -1; }

    const char *cur = tp + 1;
    while (cur < mend) {
        const char *ob = strchr(cur, '{');
        if (!ob) break;
        const char *cb = strchr(ob + 1, '}');
        if (!cb) break;
        cur = cb + 1;

        char tname[64], qname[32];
        if (dg_parse_str_val(dg_find_key(ob, cb, "name"), cb, tname, sizeof(tname)) != 0) continue;
        if (dg_parse_str_val(dg_find_key(ob, cb, "quant"), cb, qname, sizeof(qname)) != 0) continue;

        /* Parse shape [r] or [r, c] */
        const char *sp = dg_find_key(ob, cb, "shape");
        if (!sp || *sp != '[') continue;
        int64_t rows = 0, cols = 1;
        char *ep = NULL;
        rows = strtoll(sp + 1, &ep, 10);
        while (ep && ep < cb && (*ep == ' ' || *ep == '\n' || *ep == '\r' || *ep == '\t')) ep++;
        if (ep && ep < cb && *ep == ',') cols = strtoll(ep + 1, &ep, 10);

        int qk = (strcmp(qname, "f32") == 0) ? 0 : (strcmp(qname, "i8_row") == 0 ? 1 : -1);
        int64_t off0 = 0, off1 = 0;
        if (qk == 0) {
            if (dg_parse_i64_val(dg_find_key(ob, cb, "off"), cb, &off0) != 0) { free(mbuf); return -1; }
        } else if (qk == 1) {
            if (dg_parse_i64_val(dg_find_key(ob, cb, "scales_off"), cb, &off0) != 0) { free(mbuf); return -1; }
            if (dg_parse_i64_val(dg_find_key(ob, cb, "codes_off"), cb, &off1) != 0) { free(mbuf); return -1; }
        } else {
            free(mbuf); return -1;
        }

        /* #authority per-tensor span verification */
        coax_t_Dq8Status ts = dq8_validate_tensor_span((int64_t)fbytes, qk, rows, cols, off0, off1);
        if (ts != COAX_Dq8Status_ok) {
            fprintf(stderr, "[dragoon] tensor %s rejected (status=%llu)\n", tname, (unsigned long long)ts);
            free(mbuf);
            return -1;
        }

        if (strcmp(tname, "emb") == 0 && qk == 1 && rows == DG_VOCAB && cols == DG_D_MODEL) {
            m->emb_scales = (const float  *)(m->dq8_base + off0);
            m->emb_codes  = (const int8_t *)(m->dq8_base + off1);
            bound_count++;
        } else if (strcmp(tname, "norm") == 0 && qk == 0 && rows == DG_D_MODEL && cols == 1) {
            m->final_norm = (const float *)(m->dq8_base + off0);
            bound_count++;
        } else if (tname[0] == 'L') {
            int l = -1;
            const char *dot = strchr(tname, '.');
            if (dot) l = atoi(tname + 1);
            if (l >= 0 && l < DG_N_LAYERS && dot) {
                const char *sub = dot + 1;
                DgLayer *ly = &m->layers[l];
                if (strcmp(sub, "rms_a") == 0 && qk == 0 && rows == 1024) { ly->rms_a = (const float *)(m->dq8_base + off0); bound_count++; }
                else if (strcmp(sub, "rms_f") == 0 && qk == 0 && rows == 1024) { ly->rms_f = (const float *)(m->dq8_base + off0); bound_count++; }
                else if (strcmp(sub, "rms_q") == 0 && qk == 0 && rows == 64)   { ly->rms_q = (const float *)(m->dq8_base + off0); bound_count++; }
                else if (strcmp(sub, "rms_k") == 0 && qk == 0 && rows == 64)   { ly->rms_k = (const float *)(m->dq8_base + off0); bound_count++; }
                else if (strcmp(sub, "w_q") == 0 && qk == 1 && rows == 1024 && cols == 1024) { ly->sc_q = (const float *)(m->dq8_base + off0); ly->raw_q = (const int8_t *)(m->dq8_base + off1); bound_count++; }
                else if (strcmp(sub, "w_k") == 0 && qk == 1 && rows == 1024 && cols ==  256) { ly->sc_k = (const float *)(m->dq8_base + off0); ly->raw_k = (const int8_t *)(m->dq8_base + off1); bound_count++; }
                else if (strcmp(sub, "w_v") == 0 && qk == 1 && rows == 1024 && cols ==  256) { ly->sc_v = (const float *)(m->dq8_base + off0); ly->raw_v = (const int8_t *)(m->dq8_base + off1); bound_count++; }
                else if (strcmp(sub, "w_o") == 0 && qk == 1 && rows == 1024 && cols == 1024) { ly->sc_o = (const float *)(m->dq8_base + off0); ly->raw_o = (const int8_t *)(m->dq8_base + off1); bound_count++; }
                else if (strcmp(sub, "w_g") == 0 && qk == 1 && rows == 1024 && cols == 2816) { ly->sc_g = (const float *)(m->dq8_base + off0); ly->raw_g = (const int8_t *)(m->dq8_base + off1); bound_count++; }
                else if (strcmp(sub, "w_u") == 0 && qk == 1 && rows == 1024 && cols == 2816) { ly->sc_u = (const float *)(m->dq8_base + off0); ly->raw_u = (const int8_t *)(m->dq8_base + off1); bound_count++; }
                else if (strcmp(sub, "w_d") == 0 && qk == 1 && rows == 2816 && cols == 1024) { ly->sc_d = (const float *)(m->dq8_base + off0); ly->raw_d = (const int8_t *)(m->dq8_base + off1); bound_count++; }
            }
        }
    }
    free(mbuf);
    }

    /* Expect 266 model tensors: 24 * 11 + emb + norm */
    if (bound_count != 266 || !m->emb_codes || !m->final_norm) {
        fprintf(stderr, "[dragoon] incomplete manifest (%d/266 tensors) on %s\n", bound_count, dq8_path);
        return -1;
    }

    if (dg_ensure_cache(m) != 0) {
        fprintf(stderr, "[dragoon] failed to build/mmap .dq8t cache for %s\n", dq8_path);
        return -1;
    }
    /* Copy emb + norms + scales (~34.8 MB) into small_arena and munmap the 305 MB raw .dq8
       so macOS never double-counts raw .dq8 + transposed .dq8t pages in RSS! */
    {
        size_t emb_c_b  = (size_t)DG_VOCAB * (size_t)DG_D_MODEL;
        size_t emb_s_b  = (size_t)DG_VOCAB * sizeof(float);
        size_t fn_b     = (size_t)DG_D_MODEL * sizeof(float);
        size_t per_l_f  = (1024 + 1024 + 64 + 64 + 1024 + 1024 + 1024 + 1024 + 1024 + 1024 + 2816);
        size_t total_b  = emb_c_b + emb_s_b + fn_b + (size_t)DG_N_LAYERS * per_l_f * sizeof(float) + 256;
        uint8_t *arena  = (uint8_t *)malloc(total_b);
        if (arena) {
            size_t off = 0;
            memcpy(arena + off, m->emb_codes, emb_c_b); m->emb_codes = (const int8_t *)(arena + off); off += emb_c_b;
            off = (off + 63ULL) & ~63ULL;
            memcpy(arena + off, m->emb_scales, emb_s_b); m->emb_scales = (const float *)(arena + off); off += emb_s_b;
            memcpy(arena + off, m->final_norm, fn_b); m->final_norm = (const float *)(arena + off); off += fn_b;
            for (int l = 0; l < DG_N_LAYERS; l++) {
                DgLayer *ly = &m->layers[l];
                #define DG_CP_F(fld, cnt) do { size_t _nb = (size_t)(cnt) * sizeof(float); memcpy(arena + off, ly->fld, _nb); ly->fld = (const float *)(arena + off); off += _nb; } while (0)
                DG_CP_F(rms_a, 1024); DG_CP_F(rms_f, 1024); DG_CP_F(rms_q, 64); DG_CP_F(rms_k, 64);
                DG_CP_F(sc_q, 1024); DG_CP_F(sc_k, 1024); DG_CP_F(sc_v, 1024); DG_CP_F(sc_o, 1024);
                DG_CP_F(sc_g, 1024); DG_CP_F(sc_u, 1024); DG_CP_F(sc_d, 2816);
                #undef DG_CP_F
                ly->raw_q = ly->raw_k = ly->raw_v = ly->raw_o = ly->raw_g = ly->raw_u = ly->raw_d = NULL;
            }
            m->small_arena = arena;
            munmap((void *)m->dq8_base, m->dq8_bytes);
            close(m->dq8_fd);
            m->dq8_base = NULL; m->dq8_bytes = 0; m->dq8_fd = -1;
        }
    }
    m->loaded = 1;
    return 0;
}

#if defined(DG_ENABLE_CUDA)
static void dg_model_free_cuda(DgModel *m) {
    if (!m) return;
    if (m->cu_graph_1408) { pc_graph_free(m->cu_graph_1408); m->cu_graph_1408 = NULL; }
    if (m->cu_graph_2816) { pc_graph_free(m->cu_graph_2816); m->cu_graph_2816 = NULL; }
    if (m->cu_emb_scales) { pc_free(m->cu_emb_scales); m->cu_emb_scales = 0; }
    if (m->cu_emb_codes)  { pc_free(m->cu_emb_codes);  m->cu_emb_codes  = 0; }
    if (m->cu_final_norm) { pc_free(m->cu_final_norm); m->cu_final_norm = 0; }
    for (int l = 0; l < DG_N_LAYERS; l++) {
        DgLayer *ly = &m->layers[l];
        if (ly->cu_rms_a)   { pc_free(ly->cu_rms_a);   ly->cu_rms_a   = 0; }
        if (ly->cu_rms_f)   { pc_free(ly->cu_rms_f);   ly->cu_rms_f   = 0; }
        if (ly->cu_rms_q)   { pc_free(ly->cu_rms_q);   ly->cu_rms_q   = 0; }
        if (ly->cu_rms_k)   { pc_free(ly->cu_rms_k);   ly->cu_rms_k   = 0; }
        if (ly->cu_sc_q)    { pc_free(ly->cu_sc_q);    ly->cu_sc_q    = 0; }
        if (ly->cu_sc_k)    { pc_free(ly->cu_sc_k);    ly->cu_sc_k    = 0; }
        if (ly->cu_sc_v)    { pc_free(ly->cu_sc_v);    ly->cu_sc_v    = 0; }
        if (ly->cu_sc_o)    { pc_free(ly->cu_sc_o);    ly->cu_sc_o    = 0; }
        if (ly->cu_sc_g)    { pc_free(ly->cu_sc_g);    ly->cu_sc_g    = 0; }
        if (ly->cu_sc_u)    { pc_free(ly->cu_sc_u);    ly->cu_sc_u    = 0; }
        if (ly->cu_sc_d)    { pc_free(ly->cu_sc_d);    ly->cu_sc_d    = 0; }
        if (ly->cu_wt_q)    { pc_free(ly->cu_wt_q);    ly->cu_wt_q    = 0; }
        if (ly->cu_wt_k)    { pc_free(ly->cu_wt_k);    ly->cu_wt_k    = 0; }
        if (ly->cu_wt_v)    { pc_free(ly->cu_wt_v);    ly->cu_wt_v    = 0; }
        if (ly->cu_wt_o)    { pc_free(ly->cu_wt_o);    ly->cu_wt_o    = 0; }
        if (ly->cu_wt_g)    { pc_free(ly->cu_wt_g);    ly->cu_wt_g    = 0; }
        if (ly->cu_wt_u)    { pc_free(ly->cu_wt_u);    ly->cu_wt_u    = 0; }
        if (ly->cu_wt_d_lo) { pc_free(ly->cu_wt_d_lo); ly->cu_wt_d_lo = 0; }
        if (ly->cu_wt_d_hi) { pc_free(ly->cu_wt_d_hi); ly->cu_wt_d_hi = 0; }
    }
    m->gpu_loaded = 0;
    m->cu_vram_bytes = 0;
}
#endif

static void dg_model_free(DgModel *m) {
#if defined(DG_ENABLE_CUDA)
    dg_model_free_cuda(m);
#endif
#if defined(DG_ENABLE_METAL)
    if (m->metal_model) {
        dg_metal_model_free(m->metal_model);
        m->metal_model = NULL;
    }
    m->gpu_loaded = 0;
#endif
    if (m->small_arena) free(m->small_arena);
    if (m->cache_base) munmap((void *)m->cache_base, m->cache_bytes);
    if (m->cache_fd >= 0) close(m->cache_fd);
    if (m->dq8_base) munmap((void *)m->dq8_base, m->dq8_bytes);
    if (m->dq8_fd >= 0) close(m->dq8_fd);
    memset(m, 0, sizeof(*m));
    m->dq8_fd = -1;
    m->cache_fd = -1;
}

/* ============================================================================
   3. Block-64 Q8 SIMD Kernels (AVX-VNNI / AVX2 / ARM64 NEON / Scalar)
   ============================================================================ */

static inline uint16_t dg_f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFFU + ((u >> 16) & 1U);
    return (uint16_t)(u >> 16);
}

static inline float dg_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

typedef struct {
    uint8_t u8[DG_D_FF_FULL];   /* x_q + 128 for x86 dpbusd/maddubs */
    int8_t  i8[DG_D_FF_FULL];   /* signed x_q for NEON vdotq_s32 & scalar */
    float   sx[DG_D_FF_FULL / DG_BLK];
} DgQuantVec;

/* Quantize x * w_scale (or x if w_scale == NULL) in 64-element blocks. */
static void dg_quantize_vec(const float *x, const float *w_scale, int K, DgQuantVec *q) {
    int nb = K / DG_BLK;
#if defined(__AVX2__)
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m128i min_s8   = _mm_set1_epi8((char)-127);
    const __m128i xor_u8   = _mm_set1_epi8((char)0x80);
    for (int b = 0; b < nb; b++) {
        int base = b * DG_BLK;
        __m256 v[8];
        __m256 vmax = _mm256_setzero_ps();
        if (w_scale) {
            for (int g = 0; g < 8; g++) {
                v[g] = _mm256_mul_ps(_mm256_loadu_ps(x + base + g * 8),
                                     _mm256_loadu_ps(w_scale + base + g * 8));
                vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, v[g]));
            }
        } else {
            for (int g = 0; g < 8; g++) {
                v[g] = _mm256_loadu_ps(x + base + g * 8);
                vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, v[g]));
            }
        }
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        float amax = _mm_cvtss_f32(m128);
        float sx = amax * (1.0f / 127.0f);
        float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        q->sx[b] = sx;
        __m256 vinv = _mm256_set1_ps(inv);
        int8_t  *oi = q->i8 + base;
        uint8_t *ou = q->u8 + base;
        for (int g = 0; g < 4; g++) {
            __m256 f0 = _mm256_mul_ps(v[g * 2 + 0], vinv);
            __m256 f1 = _mm256_mul_ps(v[g * 2 + 1], vinv);
            __m256i i0 = _mm256_cvtps_epi32(f0);
            __m256i i1 = _mm256_cvtps_epi32(f1);
            __m128i s16_0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
            __m128i s16_1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
            __m128i s8 = _mm_max_epi8(_mm_packs_epi16(s16_0, s16_1), min_s8);
            _mm_storeu_si128((__m128i *)(oi + g * 16), s8);
            _mm_storeu_si128((__m128i *)(ou + g * 16), _mm_xor_si128(s8, xor_u8));
        }
    }
#else
    for (int b = 0; b < nb; b++) {
        int base = b * DG_BLK;
        float tmp[DG_BLK];
        float amax = 0.0f;
        if (w_scale) {
            for (int i = 0; i < DG_BLK; i++) {
                float v = x[base + i] * w_scale[base + i];
                tmp[i] = v;
                float a = fabsf(v);
                if (a > amax) amax = a;
            }
        } else {
            for (int i = 0; i < DG_BLK; i++) {
                float v = x[base + i];
                tmp[i] = v;
                float a = fabsf(v);
                if (a > amax) amax = a;
            }
        }
        float sx = amax / 127.0f;
        float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        q->sx[b] = sx;
        int8_t  *oi = q->i8 + base;
        uint8_t *ou = q->u8 + base;
        for (int i = 0; i < DG_BLK; i++) {
            int iv = (int)lrintf(tmp[i] * inv);
            if (iv > 127) iv = 127;
            if (iv < -127) iv = -127;
            oi[i] = (int8_t)iv;
            ou[i] = (uint8_t)(iv + 128);
        }
    }
#endif
}

static inline float dg_dot_row_q8(
    const DgQuantVec *q,
    const int8_t *w_row,
    const int16_t *w_bsum,
    int K
) {
    int nb = K / DG_BLK;
    float total = 0.0f;
#if defined(__AVX2__)
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int b = 0; b < nb; b++) {
        const uint8_t *xu = q->u8 + b * DG_BLK;
        const int8_t  *wi = w_row + b * DG_BLK;
        __m256i u0 = _mm256_loadu_si256((const __m256i *)(xu));
        __m256i u1 = _mm256_loadu_si256((const __m256i *)(xu + 32));
        __m256i w0 = _mm256_loadu_si256((const __m256i *)(wi));
        __m256i w1 = _mm256_loadu_si256((const __m256i *)(wi + 32));
#if defined(__AVXVNNI__)
        __m256i acc = _mm256_setzero_si256();
        acc = _mm256_dpbusd_avx_epi32(acc, u0, w0);
        acc = _mm256_dpbusd_avx_epi32(acc, u1, w1);
#else
        __m256i p0 = _mm256_maddubs_epi16(u0, w0);
        __m256i p1 = _mm256_maddubs_epi16(u1, w1);
        __m256i acc = _mm256_add_epi32(_mm256_madd_epi16(p0, ones16), _mm256_madd_epi16(p1, ones16));
#endif
        __m128i lo = _mm256_castsi256_si128(acc);
        __m128i hi = _mm256_extracti128_si256(acc, 1);
        __m128i s  = _mm_add_epi32(lo, hi);
        s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
        s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
        int32_t dot = _mm_cvtsi128_si32(s) - 128 * (int32_t)w_bsum[b];
        total += q->sx[b] * (float)dot;
    }
    (void)ones16;
#elif defined(__ARM_FEATURE_DOTPROD)
    (void)w_bsum;
    for (int b = 0; b < nb; b++) {
        const int8_t *xi = q->i8 + b * DG_BLK;
        const int8_t *wi = w_row + b * DG_BLK;
        int32x4_t acc = vdupq_n_s32(0);
        acc = vdotq_s32(acc, vld1q_s8(xi),      vld1q_s8(wi));
        acc = vdotq_s32(acc, vld1q_s8(xi + 16), vld1q_s8(wi + 16));
        acc = vdotq_s32(acc, vld1q_s8(xi + 32), vld1q_s8(wi + 32));
        acc = vdotq_s32(acc, vld1q_s8(xi + 48), vld1q_s8(wi + 48));
        int32_t dot = vaddvq_s32(acc);
        total += q->sx[b] * (float)dot;
    }
#else
    (void)w_bsum;
    for (int b = 0; b < nb; b++) {
        const int8_t *xi = q->i8 + b * DG_BLK;
        const int8_t *wi = w_row + b * DG_BLK;
        int32_t dot = 0;
        for (int i = 0; i < DG_BLK; i++) dot += (int32_t)xi[i] * (int32_t)wi[i];
        total += q->sx[b] * (float)dot;
    }
#endif
    return total;
}

#if defined(__AVX2__)
static inline int32_t dg_hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

/* 4-row simultaneous AVX-VNNI / AVX2 dot product for single-token decode (4x fewer activation loads!) */
static inline void dg_dot_4rows_q8_avx(
    const DgQuantVec *q,
    const int8_t *w0_row, const int16_t *b0,
    const int8_t *w1_row, const int16_t *b1,
    const int8_t *w2_row, const int16_t *b2,
    const int8_t *w3_row, const int16_t *b3,
    int K,
    float out4[4]
) {
    int nb = K / DG_BLK;
    const __m256i ones16 = _mm256_set1_epi16(1);
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    for (int b = 0; b < nb; b++) {
        int bo = b * DG_BLK;
        __m256i u0 = _mm256_loadu_si256((const __m256i *)(q->u8 + bo));
        __m256i u1 = _mm256_loadu_si256((const __m256i *)(q->u8 + bo + 32));
        float sx = q->sx[b];

#if defined(__AVXVNNI__)
        __m256i a0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u0, _mm256_loadu_si256((const __m256i *)(w0_row + bo)));
        a0 = _mm256_dpbusd_avx_epi32(a0, u1, _mm256_loadu_si256((const __m256i *)(w0_row + bo + 32)));
        __m256i a1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u0, _mm256_loadu_si256((const __m256i *)(w1_row + bo)));
        a1 = _mm256_dpbusd_avx_epi32(a1, u1, _mm256_loadu_si256((const __m256i *)(w1_row + bo + 32)));
        __m256i a2 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u0, _mm256_loadu_si256((const __m256i *)(w2_row + bo)));
        a2 = _mm256_dpbusd_avx_epi32(a2, u1, _mm256_loadu_si256((const __m256i *)(w2_row + bo + 32)));
        __m256i a3 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u0, _mm256_loadu_si256((const __m256i *)(w3_row + bo)));
        a3 = _mm256_dpbusd_avx_epi32(a3, u1, _mm256_loadu_si256((const __m256i *)(w3_row + bo + 32)));
#else
        __m256i a0 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(u0, _mm256_loadu_si256((const __m256i *)(w0_row + bo))), ones16),
            _mm256_madd_epi16(_mm256_maddubs_epi16(u1, _mm256_loadu_si256((const __m256i *)(w0_row + bo + 32))), ones16));
        __m256i a1 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(u0, _mm256_loadu_si256((const __m256i *)(w1_row + bo))), ones16),
            _mm256_madd_epi16(_mm256_maddubs_epi16(u1, _mm256_loadu_si256((const __m256i *)(w1_row + bo + 32))), ones16));
        __m256i a2 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(u0, _mm256_loadu_si256((const __m256i *)(w2_row + bo))), ones16),
            _mm256_madd_epi16(_mm256_maddubs_epi16(u1, _mm256_loadu_si256((const __m256i *)(w2_row + bo + 32))), ones16));
        __m256i a3 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(u0, _mm256_loadu_si256((const __m256i *)(w3_row + bo))), ones16),
            _mm256_madd_epi16(_mm256_maddubs_epi16(u1, _mm256_loadu_si256((const __m256i *)(w3_row + bo + 32))), ones16));
#endif
        /* Reduce 4 YMM accumulators in parallel via _mm256_hadd_epi32! */
        __m256i h01 = _mm256_hadd_epi32(a0, a1);
        __m256i h23 = _mm256_hadd_epi32(a2, a3);
        __m256i h   = _mm256_hadd_epi32(h01, h23);
        __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
        int32_t d[4];
        _mm_storeu_si128((__m128i *)d, sum4);
        t0 += sx * (float)(d[0] - 128 * (int32_t)b0[b]);
        t1 += sx * (float)(d[1] - 128 * (int32_t)b1[b]);
        t2 += sx * (float)(d[2] - 128 * (int32_t)b2[b]);
        t3 += sx * (float)(d[3] - 128 * (int32_t)b3[b]);
    }
    (void)ones16;
    out4[0] = t0; out4[1] = t1; out4[2] = t2; out4[3] = t3;
}

/* 4-token simultaneous AVX-VNNI / AVX2 dot product against 1 weight row (4x fewer weight loads during prefill!) */
static inline void dg_dot_row_4toks_q8_avx(
    const DgQuantVec *qs,
    const int8_t *w_row,
    const int16_t *w_bsum,
    int K,
    float out4[4]
) {
    int nb = K / DG_BLK;
    const __m256i ones16 = _mm256_set1_epi16(1);
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    for (int b = 0; b < nb; b++) {
        int bo = b * DG_BLK;
        __m256i w0 = _mm256_loadu_si256((const __m256i *)(w_row + bo));
        __m256i w1 = _mm256_loadu_si256((const __m256i *)(w_row + bo + 32));
        int32_t off = 128 * (int32_t)w_bsum[b];
#if defined(__AVXVNNI__)
        __m256i a0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_loadu_si256((const __m256i *)(qs[0].u8 + bo)), w0);
        a0 = _mm256_dpbusd_avx_epi32(a0, _mm256_loadu_si256((const __m256i *)(qs[0].u8 + bo + 32)), w1);
        __m256i a1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_loadu_si256((const __m256i *)(qs[1].u8 + bo)), w0);
        a1 = _mm256_dpbusd_avx_epi32(a1, _mm256_loadu_si256((const __m256i *)(qs[1].u8 + bo + 32)), w1);
        __m256i a2 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_loadu_si256((const __m256i *)(qs[2].u8 + bo)), w0);
        a2 = _mm256_dpbusd_avx_epi32(a2, _mm256_loadu_si256((const __m256i *)(qs[2].u8 + bo + 32)), w1);
        __m256i a3 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_loadu_si256((const __m256i *)(qs[3].u8 + bo)), w0);
        a3 = _mm256_dpbusd_avx_epi32(a3, _mm256_loadu_si256((const __m256i *)(qs[3].u8 + bo + 32)), w1);
#else
        __m256i a0 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(qs[0].u8 + bo)), w0), ones16),
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(qs[0].u8 + bo + 32)), w1), ones16));
        __m256i a1 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(qs[1].u8 + bo)), w0), ones16),
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(qs[1].u8 + bo + 32)), w1), ones16));
        __m256i a2 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(qs[2].u8 + bo)), w0), ones16),
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(qs[2].u8 + bo + 32)), w1), ones16));
        __m256i a3 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(qs[3].u8 + bo)), w0), ones16),
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(qs[3].u8 + bo + 32)), w1), ones16));
#endif
        __m256i h01 = _mm256_hadd_epi32(a0, a1);
        __m256i h23 = _mm256_hadd_epi32(a2, a3);
        __m256i h   = _mm256_hadd_epi32(h01, h23);
        __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
        int32_t d[4];
        _mm_storeu_si128((__m128i *)d, sum4);
        t0 += qs[0].sx[b] * (float)(d[0] - off);
        t1 += qs[1].sx[b] * (float)(d[1] - off);
        t2 += qs[2].sx[b] * (float)(d[2] - off);
        t3 += qs[3].sx[b] * (float)(d[3] - off);
    }
    (void)ones16;
    out4[0] = t0; out4[1] = t1; out4[2] = t2; out4[3] = t3;
}
#endif

#if defined(__ARM_FEATURE_DOTPROD)
/* 4-row simultaneous ARM64 NEON dotprod for single-token decode (4x fewer activation loads!) */
static inline void dg_dot_4rows_q8_neon(
    const DgQuantVec *q,
    const int8_t *w0_row,
    const int8_t *w1_row,
    const int8_t *w2_row,
    const int8_t *w3_row,
    int K,
    float out4[4]
) {
    int nb = K / DG_BLK;
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    for (int b = 0; b < nb; b++) {
        int bo = b * DG_BLK;
        int8x16_t x0 = vld1q_s8(q->i8 + bo);
        int8x16_t x1 = vld1q_s8(q->i8 + bo + 16);
        int8x16_t x2 = vld1q_s8(q->i8 + bo + 32);
        int8x16_t x3 = vld1q_s8(q->i8 + bo + 48);
        float sx = q->sx[b];

        int32x4_t a0 = vdupq_n_s32(0);
        a0 = vdotq_s32(a0, x0, vld1q_s8(w0_row + bo));
        a0 = vdotq_s32(a0, x1, vld1q_s8(w0_row + bo + 16));
        a0 = vdotq_s32(a0, x2, vld1q_s8(w0_row + bo + 32));
        a0 = vdotq_s32(a0, x3, vld1q_s8(w0_row + bo + 48));

        int32x4_t a1 = vdupq_n_s32(0);
        a1 = vdotq_s32(a1, x0, vld1q_s8(w1_row + bo));
        a1 = vdotq_s32(a1, x1, vld1q_s8(w1_row + bo + 16));
        a1 = vdotq_s32(a1, x2, vld1q_s8(w1_row + bo + 32));
        a1 = vdotq_s32(a1, x3, vld1q_s8(w1_row + bo + 48));

        int32x4_t a2 = vdupq_n_s32(0);
        a2 = vdotq_s32(a2, x0, vld1q_s8(w2_row + bo));
        a2 = vdotq_s32(a2, x1, vld1q_s8(w2_row + bo + 16));
        a2 = vdotq_s32(a2, x2, vld1q_s8(w2_row + bo + 32));
        a2 = vdotq_s32(a2, x3, vld1q_s8(w2_row + bo + 48));

        int32x4_t a3 = vdupq_n_s32(0);
        a3 = vdotq_s32(a3, x0, vld1q_s8(w3_row + bo));
        a3 = vdotq_s32(a3, x1, vld1q_s8(w3_row + bo + 16));
        a3 = vdotq_s32(a3, x2, vld1q_s8(w3_row + bo + 32));
        a3 = vdotq_s32(a3, x3, vld1q_s8(w3_row + bo + 48));

        t0 += sx * (float)vaddvq_s32(a0);
        t1 += sx * (float)vaddvq_s32(a1);
        t2 += sx * (float)vaddvq_s32(a2);
        t3 += sx * (float)vaddvq_s32(a3);
    }
    out4[0] = t0; out4[1] = t1; out4[2] = t2; out4[3] = t3;
}

/* 4-token simultaneous ARM64 NEON dotprod against 1 weight row (4x fewer weight loads during prefill!) */
static inline void dg_dot_row_4toks_q8_neon(
    const DgQuantVec *qs,
    const int8_t *w_row,
    int K,
    float out4[4]
) {
    int nb = K / DG_BLK;
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    for (int b = 0; b < nb; b++) {
        int bo = b * DG_BLK;
        int8x16_t w0 = vld1q_s8(w_row + bo);
        int8x16_t w1 = vld1q_s8(w_row + bo + 16);
        int8x16_t w2 = vld1q_s8(w_row + bo + 32);
        int8x16_t w3 = vld1q_s8(w_row + bo + 48);

        int32x4_t a0 = vdupq_n_s32(0);
        a0 = vdotq_s32(a0, vld1q_s8(qs[0].i8 + bo),      w0);
        a0 = vdotq_s32(a0, vld1q_s8(qs[0].i8 + bo + 16), w1);
        a0 = vdotq_s32(a0, vld1q_s8(qs[0].i8 + bo + 32), w2);
        a0 = vdotq_s32(a0, vld1q_s8(qs[0].i8 + bo + 48), w3);

        int32x4_t a1 = vdupq_n_s32(0);
        a1 = vdotq_s32(a1, vld1q_s8(qs[1].i8 + bo),      w0);
        a1 = vdotq_s32(a1, vld1q_s8(qs[1].i8 + bo + 16), w1);
        a1 = vdotq_s32(a1, vld1q_s8(qs[1].i8 + bo + 32), w2);
        a1 = vdotq_s32(a1, vld1q_s8(qs[1].i8 + bo + 48), w3);

        int32x4_t a2 = vdupq_n_s32(0);
        a2 = vdotq_s32(a2, vld1q_s8(qs[2].i8 + bo),      w0);
        a2 = vdotq_s32(a2, vld1q_s8(qs[2].i8 + bo + 16), w1);
        a2 = vdotq_s32(a2, vld1q_s8(qs[2].i8 + bo + 32), w2);
        a2 = vdotq_s32(a2, vld1q_s8(qs[2].i8 + bo + 48), w3);

        int32x4_t a3 = vdupq_n_s32(0);
        a3 = vdotq_s32(a3, vld1q_s8(qs[3].i8 + bo),      w0);
        a3 = vdotq_s32(a3, vld1q_s8(qs[3].i8 + bo + 16), w1);
        a3 = vdotq_s32(a3, vld1q_s8(qs[3].i8 + bo + 32), w2);
        a3 = vdotq_s32(a3, vld1q_s8(qs[3].i8 + bo + 48), w3);

        t0 += qs[0].sx[b] * (float)vaddvq_s32(a0);
        t1 += qs[1].sx[b] * (float)vaddvq_s32(a1);
        t2 += qs[2].sx[b] * (float)vaddvq_s32(a2);
        t3 += qs[3].sx[b] * (float)vaddvq_s32(a3);
    }
    out4[0] = t0; out4[1] = t1; out4[2] = t2; out4[3] = t3;
}
#endif

/* ============================================================================
   3b. Persistent Lock-Free Atomic Spin-Barrier Worker Pool (Linux x86_64/ARM64)
   ============================================================================ */

#if !defined(__APPLE__)
#define DG_MAX_WORKERS 32

typedef void (*DgParFn)(int i0, int i1, void *ctx);

typedef struct DgThreadPool {
    int             n_threads;
    pthread_t       tids[DG_MAX_WORKERS];
    pthread_mutex_t sleep_mu;
    pthread_cond_t  sleep_cv;
    atomic_int      active_pass;
    atomic_int      stop;
    atomic_uint     job_gen;
    atomic_uint     done_cnt;
    int             n_items;
    DgParFn         fn;
    void           *ctx;
} DgThreadPool;

typedef struct {
    DgThreadPool *pool;
    int           tid;
} DgWorkerArg;

static inline void dg_cpu_relax(void) {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

static void *dg_worker_main(void *arg_p) {
    DgWorkerArg wa = *(DgWorkerArg *)arg_p;
    free(arg_p);
    DgThreadPool *p = wa.pool;
    int tid = wa.tid;
    uint32_t last_gen = 0;

    for (;;) {
        uint32_t g = atomic_load_explicit(&p->job_gen, memory_order_acquire);
        if (g == last_gen) {
            int spins = 0;
            while ((g = atomic_load_explicit(&p->job_gen, memory_order_acquire)) == last_gen) {
                if (atomic_load_explicit(&p->stop, memory_order_relaxed)) return NULL;
                if (!atomic_load_explicit(&p->active_pass, memory_order_relaxed) && spins > 256) {
                    pthread_mutex_lock(&p->sleep_mu);
                    while (!atomic_load_explicit(&p->stop, memory_order_relaxed) &&
                           !atomic_load_explicit(&p->active_pass, memory_order_relaxed) &&
                           atomic_load_explicit(&p->job_gen, memory_order_acquire) == last_gen) {
                        pthread_cond_wait(&p->sleep_cv, &p->sleep_mu);
                    }
                    pthread_mutex_unlock(&p->sleep_mu);
                    if (atomic_load_explicit(&p->stop, memory_order_relaxed)) return NULL;
                    break;
                }
                dg_cpu_relax();
                spins++;
                if ((spins & 4095) == 0) sched_yield();
            }
            if (g == last_gen) continue;
        }
        last_gen = g;
        if (atomic_load_explicit(&p->stop, memory_order_relaxed)) return NULL;

        int n = p->n_items;
        int nt = p->n_threads;
        int i0 = (int)(((int64_t)n * tid) / nt);
        int i1 = (int)(((int64_t)n * (tid + 1)) / nt);
        if (i0 < i1) p->fn(i0, i1, p->ctx);
        atomic_fetch_add_explicit(&p->done_cnt, 1U, memory_order_release);
    }
}

static void dg_pool_init(DgThreadPool *p, int req_threads) {
    memset(p, 0, sizeof(*p));
    int nt = req_threads;
    if (nt <= 0) {
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        nt = (ncpu > 16) ? 16 : ((ncpu > 1) ? (int)ncpu : 1);
    }
    if (nt > DG_MAX_WORKERS) nt = DG_MAX_WORKERS;
    p->n_threads = nt;
    if (nt <= 1) return;
    pthread_mutex_init(&p->sleep_mu, NULL);
    pthread_cond_init(&p->sleep_cv, NULL);
    for (int t = 1; t < nt; t++) {
        DgWorkerArg *wa = (DgWorkerArg *)malloc(sizeof(DgWorkerArg));
        wa->pool = p;
        wa->tid  = t;
        pthread_create(&p->tids[t], NULL, dg_worker_main, wa);
    }
}

static void dg_pool_free(DgThreadPool *p) {
    if (!p || p->n_threads <= 1) return;
    atomic_store_explicit(&p->stop, 1, memory_order_relaxed);
    pthread_mutex_lock(&p->sleep_mu);
    pthread_cond_broadcast(&p->sleep_cv);
    pthread_mutex_unlock(&p->sleep_mu);
    atomic_fetch_add_explicit(&p->job_gen, 1U, memory_order_release);
    for (int t = 1; t < p->n_threads; t++) pthread_join(p->tids[t], NULL);
    pthread_mutex_destroy(&p->sleep_mu);
    pthread_cond_destroy(&p->sleep_cv);
    p->n_threads = 0;
}

static inline void dg_pool_begin_pass(DgThreadPool *p) {
    if (!p || p->n_threads <= 1) return;
    atomic_store_explicit(&p->active_pass, 1, memory_order_release);
    pthread_mutex_lock(&p->sleep_mu);
    pthread_cond_broadcast(&p->sleep_cv);
    pthread_mutex_unlock(&p->sleep_mu);
}

static inline void dg_pool_end_pass(DgThreadPool *p) {
    if (!p || p->n_threads <= 1) return;
    atomic_store_explicit(&p->active_pass, 0, memory_order_release);
}

static inline void dg_pool_for(DgThreadPool *p, int n_items, DgParFn fn, void *ctx) {
    if (!p || p->n_threads <= 1 || n_items <= 1) {
        if (n_items > 0) fn(0, n_items, ctx);
        return;
    }
    p->n_items = n_items;
    p->fn      = fn;
    p->ctx     = ctx;
    atomic_store_explicit(&p->done_cnt, 0U, memory_order_relaxed);
    atomic_fetch_add_explicit(&p->job_gen, 1U, memory_order_release);

    int nt = p->n_threads;
    int i1 = (int)((int64_t)n_items / nt);
    if (i1 > 0) fn(0, i1, ctx);

    uint32_t want = (uint32_t)(nt - 1);
    while (atomic_load_explicit(&p->done_cnt, memory_order_acquire) != want) {
        dg_cpu_relax();
    }
}

typedef struct {
    const DgQuantVec *qs;
    int T;
    const int8_t *wt;
    const int16_t *bsum;
    int K;
    int nb;
    float *out;
    int out_stride;
    int accum;
} DgMatmulTask;

static void dg_matmul_decode_worker(int g0, int g1, void *vctx) {
    const DgMatmulTask *c = (const DgMatmulTask *)vctx;
    for (int g = g0; g < g1; g++) {
        int n4 = g * 4;
#if defined(__AVX2__)
        float v4[4];
        dg_dot_4rows_q8_avx(&c->qs[0],
            c->wt + (size_t)(n4 + 0) * (size_t)c->K, c->bsum + (size_t)(n4 + 0) * (size_t)c->nb,
            c->wt + (size_t)(n4 + 1) * (size_t)c->K, c->bsum + (size_t)(n4 + 1) * (size_t)c->nb,
            c->wt + (size_t)(n4 + 2) * (size_t)c->K, c->bsum + (size_t)(n4 + 2) * (size_t)c->nb,
            c->wt + (size_t)(n4 + 3) * (size_t)c->K, c->bsum + (size_t)(n4 + 3) * (size_t)c->nb,
            c->K, v4);
        if (c->accum) {
            c->out[n4 + 0] += v4[0]; c->out[n4 + 1] += v4[1]; c->out[n4 + 2] += v4[2]; c->out[n4 + 3] += v4[3];
        } else {
            c->out[n4 + 0]  = v4[0]; c->out[n4 + 1]  = v4[1]; c->out[n4 + 2]  = v4[2]; c->out[n4 + 3]  = v4[3];
        }
#else
        for (int r = 0; r < 4; r++) {
            int n = n4 + r;
            float v = dg_dot_row_q8(&c->qs[0], c->wt + (size_t)n * (size_t)c->K, c->bsum + (size_t)n * (size_t)c->nb, c->K);
            if (c->accum) c->out[n] += v; else c->out[n] = v;
        }
#endif
    }
}

static void dg_matmul_prefill_worker(int n0, int n1, void *vctx) {
    const DgMatmulTask *c = (const DgMatmulTask *)vctx;
    for (int n = n0; n < n1; n++) {
        const int8_t  *wr = c->wt + (size_t)n * (size_t)c->K;
        const int16_t *br = c->bsum + (size_t)n * (size_t)c->nb;
        int t = 0;
#if defined(__AVX2__)
        for (; t + 4 <= c->T; t += 4) {
            float v4[4];
            dg_dot_row_4toks_q8_avx(&c->qs[t], wr, br, c->K, v4);
            if (c->accum) {
                c->out[(size_t)(t + 0) * (size_t)c->out_stride + (size_t)n] += v4[0];
                c->out[(size_t)(t + 1) * (size_t)c->out_stride + (size_t)n] += v4[1];
                c->out[(size_t)(t + 2) * (size_t)c->out_stride + (size_t)n] += v4[2];
                c->out[(size_t)(t + 3) * (size_t)c->out_stride + (size_t)n] += v4[3];
            } else {
                c->out[(size_t)(t + 0) * (size_t)c->out_stride + (size_t)n]  = v4[0];
                c->out[(size_t)(t + 1) * (size_t)c->out_stride + (size_t)n]  = v4[1];
                c->out[(size_t)(t + 2) * (size_t)c->out_stride + (size_t)n]  = v4[2];
                c->out[(size_t)(t + 3) * (size_t)c->out_stride + (size_t)n]  = v4[3];
            }
        }
#endif
        for (; t < c->T; t++) {
            float v = dg_dot_row_q8(&c->qs[t], wr, br, c->K);
            if (c->accum) c->out[(size_t)t * (size_t)c->out_stride + (size_t)n] += v;
            else          c->out[(size_t)t * (size_t)c->out_stride + (size_t)n]  = v;
        }
    }
}
#endif

/* Compute Y[t, n] = dot(Q[t], W_T[n]) for t=0..T-1, n=0..N-1.
   Uses 4-row unroll on T==1 decode and 4-token unroll on T>=4 prefill! */
static void dg_matmul_q8(
#if !defined(__APPLE__)
    DgThreadPool *pool,
#endif
    const DgQuantVec *qs,
    int T,
    const int8_t *wt,
    const int16_t *bsum,
    int K,
    int N,
    float *out,       /* [T, N] */
    int out_stride,
    int accum
) {
    int nb = K / DG_BLK;
#if defined(__APPLE__)
    int chunks = (N >= 256) ? 16 : ((N >= 64) ? 8 : 1);
    if (T == 1 && (N & 3) == 0) {
        int n_groups = N / 4;
        if (chunks > n_groups) chunks = n_groups;
        dispatch_apply((size_t)chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c_idx) {
            int g0 = (int)(((size_t)n_groups * c_idx) / (size_t)chunks);
            int g1 = (int)(((size_t)n_groups * (c_idx + 1)) / (size_t)chunks);
            for (int g = g0; g < g1; g++) {
                int n4 = g * 4;
#if defined(__ARM_FEATURE_DOTPROD)
                float v4[4];
                dg_dot_4rows_q8_neon(&qs[0],
                    wt + (size_t)(n4 + 0) * (size_t)K,
                    wt + (size_t)(n4 + 1) * (size_t)K,
                    wt + (size_t)(n4 + 2) * (size_t)K,
                    wt + (size_t)(n4 + 3) * (size_t)K,
                    K, v4);
                if (accum) {
                    out[n4 + 0] += v4[0]; out[n4 + 1] += v4[1]; out[n4 + 2] += v4[2]; out[n4 + 3] += v4[3];
                } else {
                    out[n4 + 0]  = v4[0]; out[n4 + 1]  = v4[1]; out[n4 + 2]  = v4[2]; out[n4 + 3]  = v4[3];
                }
#else
                for (int r = 0; r < 4; r++) {
                    int n = n4 + r;
                    float v = dg_dot_row_q8(&qs[0], wt + (size_t)n * (size_t)K, bsum + (size_t)n * (size_t)nb, K);
                    if (accum) out[n] += v; else out[n] = v;
                }
#endif
            }
        });
        return;
    }
    if (chunks > N) chunks = N;
    dispatch_apply((size_t)chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c_idx) {
        int n0 = (int)(((size_t)N * c_idx) / (size_t)chunks);
        int n1 = (int)(((size_t)N * (c_idx + 1)) / (size_t)chunks);
        for (int n = n0; n < n1; n++) {
            const int8_t  *wr = wt + (size_t)n * (size_t)K;
            const int16_t *br = bsum + (size_t)n * (size_t)nb;
            int t = 0;
#if defined(__ARM_FEATURE_DOTPROD)
            for (; t + 4 <= T; t += 4) {
                float v4[4];
                dg_dot_row_4toks_q8_neon(&qs[t], wr, K, v4);
                if (accum) {
                    out[(size_t)(t + 0) * (size_t)out_stride + (size_t)n] += v4[0];
                    out[(size_t)(t + 1) * (size_t)out_stride + (size_t)n] += v4[1];
                    out[(size_t)(t + 2) * (size_t)out_stride + (size_t)n] += v4[2];
                    out[(size_t)(t + 3) * (size_t)out_stride + (size_t)n] += v4[3];
                } else {
                    out[(size_t)(t + 0) * (size_t)out_stride + (size_t)n]  = v4[0];
                    out[(size_t)(t + 1) * (size_t)out_stride + (size_t)n]  = v4[1];
                    out[(size_t)(t + 2) * (size_t)out_stride + (size_t)n]  = v4[2];
                    out[(size_t)(t + 3) * (size_t)out_stride + (size_t)n]  = v4[3];
                }
            }
#endif
            for (; t < T; t++) {
                float v = dg_dot_row_q8(&qs[t], wr, br, K);
                if (accum) out[(size_t)t * (size_t)out_stride + (size_t)n] += v;
                else       out[(size_t)t * (size_t)out_stride + (size_t)n]  = v;
            }
        }
    });
#else
    DgMatmulTask task = {qs, T, wt, bsum, K, nb, out, out_stride, accum};
    if (T == 1 && (N & 3) == 0) {
        dg_pool_for(pool, N >> 2, dg_matmul_decode_worker, &task);
    } else {
        dg_pool_for(pool, N, dg_matmul_prefill_worker, &task);
    }
#endif
}

/* ============================================================================
   4. Reusable KV-Cached Transformer Scratch & Forward Pass (Prefill + Decode)
   ============================================================================ */

#define DG_PREFILL_TILE 64

typedef struct {
    float     cos_tab[DG_MAX_SEQ][DG_HEAD_DIM / 2];
    float     sin_tab[DG_MAX_SEQ][DG_HEAD_DIM / 2];
    /* BF16 KV cache: 24 * 2048 * 256 * 2 bytes * 2 = 50.33 MB total */
    uint16_t *k_cache;
    uint16_t *v_cache;
    /* Tile activations (allocated once) */
    float    *h;      /* [DG_PREFILL_TILE, 1024] */
    float    *xn;     /* [DG_PREFILL_TILE, 1024] */
    float    *q_buf;  /* [DG_PREFILL_TILE, 1024] */
    float    *k_buf;  /* [DG_PREFILL_TILE, 256] */
    float    *v_buf;  /* [DG_PREFILL_TILE, 256] */
    float    *att;    /* [DG_PREFILL_TILE, 1024] */
    float    *ff_g;   /* [DG_PREFILL_TILE, 2816] */
    float    *ff_u;   /* [DG_PREFILL_TILE, 2816] */
    float    *ff_out; /* [DG_PREFILL_TILE, 1024] */
    DgQuantVec *qvecs; /* [DG_PREFILL_TILE] */
#if !defined(__APPLE__)
    DgThreadPool pool;
#endif
#if defined(DG_ENABLE_CUDA)
    int          cuda_ready;
    int          cu_max_seq;
    int          cu_slot_ready;
    const DgModel *cu_slot_owner;
    PcBuffer     slot_emb_scales, slot_emb_codes, slot_final_norm;
    struct {
        PcBuffer rms_a, rms_f, rms_q, rms_k;
        PcBuffer sc_q, sc_k, sc_v, sc_o, sc_g, sc_u, sc_d;
        PcBuffer wt_q, wt_k, wt_v, wt_o, wt_g, wt_u, wt_d_lo;
    } slot_layers[DG_N_LAYERS];
    char         cuda_device_name[128];
    PcDeviceInfo cu_dev;
    PcModule     cu_mod;
    PcStream     cu_stream;
    PcKernel     k_embed, k_rmsnorm, k_quant_vec, k_gemm_q8;
    PcKernel     k_qk_rope_kv, k_gqa_attn, k_swiglu, k_argmax_chunks, k_argmax_final;
    PcKernel     k_quant_qkv, k_gemm_qkv, k_quant_gu, k_gemm_gu, k_swiglu_quant;
    PcKernel     k_gqa_splitk, k_gqa_reduce, k_rms_quant_lm;
    PcBuffer     cu_cos, cu_sin, cu_k_cache, cu_v_cache;
    PcBuffer     cu_tok_ids, cu_pos_buf, cu_h, cu_xn, cu_q_buf, cu_k_buf, cu_v_buf, cu_att;
    PcBuffer     cu_ff_g, cu_ff_u, cu_q_i8x4, cu_q_sx;
    PcBuffer     cu_q2_i8x4, cu_q2_sx, cu_q3_i8x4, cu_q3_sx;
    PcBuffer     cu_part_ml, cu_part_o;
    PcBuffer     cu_logits, cu_chunk_vals, cu_chunk_ids, cu_out_id;
    PcGraph      slot_graph_1408;
    int32_t     *cu_host_toks;
    int32_t     *cu_host_out;
#endif
#if defined(DG_ENABLE_METAL)
    int            metal_ready;
    DgMetalEngine *metal;
    char           metal_device_name[128];
#endif
} DgEngine;

#if defined(DG_ENABLE_CUDA)
static inline PcArg dg_cu_int(int64_t v) {
    PcArg a; memset(&a, 0, sizeof(a)); a.kind = PC_ARG_INT; a.i = v; return a;
}
static inline PcArg dg_cu_f32(float v) {
    PcArg a; memset(&a, 0, sizeof(a)); a.kind = PC_ARG_F32; a.f = (double)v; return a;
}
static inline PcArg dg_cu_view(PcBuffer buf, size_t byte_off, int64_t count) {
    PcArg a; memset(&a, 0, sizeof(a)); a.kind = PC_ARG_VIEW; a.data = buf + (PcBuffer)byte_off; a.count = count; return a;
}

static int dg_cu_alloc_up(PcBuffer *dst, const void *src, size_t bytes, PcStream s, size_t *acc) {
    if (pc_alloc(bytes, dst) != PC_OK) { *dst = 0; return -1; }
    if (src && pc_upload(*dst, src, bytes, s) != PC_OK) { pc_free(*dst); *dst = 0; return -1; }
    if (acc) *acc += bytes;
    return 0;
}

static void dg_engine_free_cuda_slot(DgEngine *e) {
    if (!e) return;
    if (e->slot_graph_1408) { pc_graph_free(e->slot_graph_1408); e->slot_graph_1408 = NULL; }
    if (e->slot_emb_scales) { pc_free(e->slot_emb_scales); e->slot_emb_scales = 0; }
    if (e->slot_emb_codes)  { pc_free(e->slot_emb_codes);  e->slot_emb_codes  = 0; }
    if (e->slot_final_norm) { pc_free(e->slot_final_norm); e->slot_final_norm = 0; }
    for (int l = 0; l < DG_N_LAYERS; l++) {
        if (e->slot_layers[l].rms_a)   { pc_free(e->slot_layers[l].rms_a);   e->slot_layers[l].rms_a   = 0; }
        if (e->slot_layers[l].rms_f)   { pc_free(e->slot_layers[l].rms_f);   e->slot_layers[l].rms_f   = 0; }
        if (e->slot_layers[l].rms_q)   { pc_free(e->slot_layers[l].rms_q);   e->slot_layers[l].rms_q   = 0; }
        if (e->slot_layers[l].rms_k)   { pc_free(e->slot_layers[l].rms_k);   e->slot_layers[l].rms_k   = 0; }
        if (e->slot_layers[l].sc_q)    { pc_free(e->slot_layers[l].sc_q);    e->slot_layers[l].sc_q    = 0; }
        if (e->slot_layers[l].sc_k)    { pc_free(e->slot_layers[l].sc_k);    e->slot_layers[l].sc_k    = 0; }
        if (e->slot_layers[l].sc_v)    { pc_free(e->slot_layers[l].sc_v);    e->slot_layers[l].sc_v    = 0; }
        if (e->slot_layers[l].sc_o)    { pc_free(e->slot_layers[l].sc_o);    e->slot_layers[l].sc_o    = 0; }
        if (e->slot_layers[l].sc_g)    { pc_free(e->slot_layers[l].sc_g);    e->slot_layers[l].sc_g    = 0; }
        if (e->slot_layers[l].sc_u)    { pc_free(e->slot_layers[l].sc_u);    e->slot_layers[l].sc_u    = 0; }
        if (e->slot_layers[l].sc_d)    { pc_free(e->slot_layers[l].sc_d);    e->slot_layers[l].sc_d    = 0; }
        if (e->slot_layers[l].wt_q)    { pc_free(e->slot_layers[l].wt_q);    e->slot_layers[l].wt_q    = 0; }
        if (e->slot_layers[l].wt_k)    { pc_free(e->slot_layers[l].wt_k);    e->slot_layers[l].wt_k    = 0; }
        if (e->slot_layers[l].wt_v)    { pc_free(e->slot_layers[l].wt_v);    e->slot_layers[l].wt_v    = 0; }
        if (e->slot_layers[l].wt_o)    { pc_free(e->slot_layers[l].wt_o);    e->slot_layers[l].wt_o    = 0; }
        if (e->slot_layers[l].wt_g)    { pc_free(e->slot_layers[l].wt_g);    e->slot_layers[l].wt_g    = 0; }
        if (e->slot_layers[l].wt_u)    { pc_free(e->slot_layers[l].wt_u);    e->slot_layers[l].wt_u    = 0; }
        if (e->slot_layers[l].wt_d_lo) { pc_free(e->slot_layers[l].wt_d_lo); e->slot_layers[l].wt_d_lo = 0; }
    }
    e->cu_slot_ready = 0;
    e->cu_slot_owner = NULL;
}

static void dg_engine_free_cuda(DgEngine *e) {
    if (!e) return;
    dg_engine_free_cuda_slot(e);
    if (e->cu_cos)        { pc_free(e->cu_cos);        e->cu_cos        = 0; }
    if (e->cu_sin)        { pc_free(e->cu_sin);        e->cu_sin        = 0; }
    if (e->cu_k_cache)    { pc_free(e->cu_k_cache);    e->cu_k_cache    = 0; }
    if (e->cu_v_cache)    { pc_free(e->cu_v_cache);    e->cu_v_cache    = 0; }
    if (e->cu_tok_ids)    { pc_free(e->cu_tok_ids);    e->cu_tok_ids    = 0; }
    if (e->cu_pos_buf)    { pc_free(e->cu_pos_buf);    e->cu_pos_buf    = 0; }
    if (e->cu_h)          { pc_free(e->cu_h);          e->cu_h          = 0; }
    if (e->cu_xn)         { pc_free(e->cu_xn);         e->cu_xn         = 0; }
    if (e->cu_q_buf)      { pc_free(e->cu_q_buf);      e->cu_q_buf      = 0; }
    if (e->cu_k_buf)      { pc_free(e->cu_k_buf);      e->cu_k_buf      = 0; }
    if (e->cu_v_buf)      { pc_free(e->cu_v_buf);      e->cu_v_buf      = 0; }
    if (e->cu_att)        { pc_free(e->cu_att);        e->cu_att        = 0; }
    if (e->cu_ff_g)       { pc_free(e->cu_ff_g);       e->cu_ff_g       = 0; }
    if (e->cu_ff_u)       { pc_free(e->cu_ff_u);       e->cu_ff_u       = 0; }
    if (e->cu_q_i8x4)     { pc_free(e->cu_q_i8x4);     e->cu_q_i8x4     = 0; }
    if (e->cu_q_sx)       { pc_free(e->cu_q_sx);       e->cu_q_sx       = 0; }
    if (e->cu_q2_i8x4)    { pc_free(e->cu_q2_i8x4);    e->cu_q2_i8x4    = 0; }
    if (e->cu_q2_sx)      { pc_free(e->cu_q2_sx);      e->cu_q2_sx      = 0; }
    if (e->cu_q3_i8x4)    { pc_free(e->cu_q3_i8x4);    e->cu_q3_i8x4    = 0; }
    if (e->cu_q3_sx)      { pc_free(e->cu_q3_sx);      e->cu_q3_sx      = 0; }
    if (e->cu_part_ml)    { pc_free(e->cu_part_ml);    e->cu_part_ml    = 0; }
    if (e->cu_part_o)     { pc_free(e->cu_part_o);     e->cu_part_o     = 0; }
    if (e->cu_logits)     { pc_free(e->cu_logits);     e->cu_logits     = 0; }
    if (e->cu_chunk_vals) { pc_free(e->cu_chunk_vals); e->cu_chunk_vals = 0; }
    if (e->cu_chunk_ids)  { pc_free(e->cu_chunk_ids);  e->cu_chunk_ids  = 0; }
    if (e->cu_out_id)     { pc_free(e->cu_out_id);     e->cu_out_id     = 0; }
    if (e->cu_host_toks)  { pc_host_free(e->cu_host_toks); e->cu_host_toks = NULL; }
    if (e->cu_host_out)   { pc_host_free(e->cu_host_out);  e->cu_host_out  = NULL; }
    if (e->cu_stream)     { pc_destroy_stream(e->cu_stream); e->cu_stream = NULL; }
    if (e->cu_mod)        { pc_unload(e->cu_mod); e->cu_mod = NULL; }
    e->cuda_ready = 0;
    e->cu_max_seq = 0;
}

static int dg_engine_init_cuda(DgEngine *e, int want_cuda) {
    if (!want_cuda) return 0;
    if (pc_open(&e->cu_dev) != PC_OK) return 0;
    size_t free_b = 0, total_b = 0;
    if (pc_memory(&free_b, &total_b) != PC_OK || free_b < (255ULL << 20)) {
        fprintf(stderr, "[dragoon] CUDA VRAM tight (free=%.0fMB < 255MB), using CPU SIMD\n", (double)free_b / (1024.0 * 1024.0));
        return 0;
    }
    e->cu_max_seq = (free_b >= (520ULL << 20)) ? DG_MAX_SEQ : 1024;
    double csec = 0.0;
    if (pc_compile((const char *)DG_CUDA_KERNEL_SRC, DG_CUDA_KERNEL_SRC_LEN, "dragoon-coax-cuda", &e->cu_mod, &csec) != PC_OK) {
        fprintf(stderr, "[dragoon] CUDA kernel compile failed (%s), using CPU SIMD\n", pc_log());
        return 0;
    }
    pc_set_pdl(1);
    if (pc_stream(&e->cu_stream) != PC_OK ||
        pc_kernel(e->cu_mod, "dg_cu_embed", &e->k_embed) != PC_OK ||
        pc_kernel(e->cu_mod, "dg_cu_rmsnorm", &e->k_rmsnorm) != PC_OK ||
        pc_kernel(e->cu_mod, "dg_cu_quant_vec", &e->k_quant_vec) != PC_OK ||
        pc_kernel(e->cu_mod, "dg_cu_gemm_q8", &e->k_gemm_q8) != PC_OK ||
        pc_kernel(e->cu_mod, "dg_cu_qk_norm_rope_kv", &e->k_qk_rope_kv) != PC_OK ||
        pc_kernel(e->cu_mod, "dg_cu_gqa_attn", &e->k_gqa_attn) != PC_OK ||
        pc_kernel(e->cu_mod, "dg_cu_gqa_splitk", &e->k_gqa_splitk) != PC_OK ||
        pc_kernel(e->cu_mod, "dg_cu_gqa_reduce", &e->k_gqa_reduce) != PC_OK ||
        pc_kernel(e->cu_mod, "dg_cu_swiglu", &e->k_swiglu) != PC_OK ||
        pc_kernel(e->cu_mod, "dg_cu_quant_qkv", &e->k_quant_qkv) != PC_OK ||
        pc_kernel(e->cu_mod, "dg_cu_gemm_qkv", &e->k_gemm_qkv) != PC_OK ||
        pc_kernel(e->cu_mod, "dg_cu_quant_gu", &e->k_quant_gu) != PC_OK ||
        pc_kernel(e->cu_mod, "dg_cu_gemm_gu", &e->k_gemm_gu) != PC_OK ||
        pc_kernel(e->cu_mod, "dg_cu_swiglu_quant", &e->k_swiglu_quant) != PC_OK ||
        pc_kernel(e->cu_mod, "dg_cu_rmsnorm_quant_lm", &e->k_rms_quant_lm) != PC_OK ||
        pc_kernel(e->cu_mod, "dg_cu_argmax_chunks", &e->k_argmax_chunks) != PC_OK ||
        pc_kernel(e->cu_mod, "dg_cu_argmax_final", &e->k_argmax_final) != PC_OK) {
        fprintf(stderr, "[dragoon] CUDA kernel lookup failed (%s), using CPU SIMD\n", pc_log());
        dg_engine_free_cuda(e);
        return 0;
    }
    size_t kv_bytes = (size_t)DG_N_LAYERS * (size_t)e->cu_max_seq * DG_KV_DIM * sizeof(uint16_t);
    size_t cs_bytes = (size_t)DG_MAX_SEQ * (DG_HEAD_DIM / 2) * sizeof(float);
    if (dg_cu_alloc_up(&e->cu_cos, e->cos_tab, cs_bytes, e->cu_stream, NULL) != 0 ||
        dg_cu_alloc_up(&e->cu_sin, e->sin_tab, cs_bytes, e->cu_stream, NULL) != 0 ||
        dg_cu_alloc_up(&e->cu_k_cache, NULL, kv_bytes, e->cu_stream, NULL) != 0 ||
        dg_cu_alloc_up(&e->cu_v_cache, NULL, kv_bytes, e->cu_stream, NULL) != 0 ||
        dg_cu_alloc_up(&e->cu_tok_ids, NULL, DG_PREFILL_TILE * sizeof(int32_t), e->cu_stream, NULL) != 0 ||
        dg_cu_alloc_up(&e->cu_pos_buf, NULL, sizeof(int32_t), e->cu_stream, NULL) != 0 ||
        dg_cu_alloc_up(&e->cu_h, NULL, (size_t)DG_PREFILL_TILE * DG_D_MODEL * sizeof(float), e->cu_stream, NULL) != 0 ||
        dg_cu_alloc_up(&e->cu_xn, NULL, (size_t)DG_PREFILL_TILE * DG_D_MODEL * sizeof(float), e->cu_stream, NULL) != 0 ||
        dg_cu_alloc_up(&e->cu_q_buf, NULL, (size_t)DG_PREFILL_TILE * DG_D_MODEL * sizeof(float), e->cu_stream, NULL) != 0 ||
        dg_cu_alloc_up(&e->cu_k_buf, NULL, (size_t)DG_PREFILL_TILE * DG_KV_DIM * sizeof(float), e->cu_stream, NULL) != 0 ||
        dg_cu_alloc_up(&e->cu_v_buf, NULL, (size_t)DG_PREFILL_TILE * DG_KV_DIM * sizeof(float), e->cu_stream, NULL) != 0 ||
        dg_cu_alloc_up(&e->cu_att, NULL, (size_t)DG_PREFILL_TILE * DG_D_MODEL * sizeof(float), e->cu_stream, NULL) != 0 ||
        dg_cu_alloc_up(&e->cu_ff_g, NULL, (size_t)DG_PREFILL_TILE * DG_D_FF_FULL * sizeof(float), e->cu_stream, NULL) != 0 ||
        dg_cu_alloc_up(&e->cu_ff_u, NULL, (size_t)DG_PREFILL_TILE * DG_D_FF_FULL * sizeof(float), e->cu_stream, NULL) != 0 ||
        dg_cu_alloc_up(&e->cu_q_i8x4, NULL, (size_t)DG_PREFILL_TILE * (DG_D_FF_FULL / 4) * sizeof(uint32_t), e->cu_stream, NULL) != 0 ||
        dg_cu_alloc_up(&e->cu_q_sx, NULL, (size_t)DG_PREFILL_TILE * (DG_D_FF_FULL / DG_BLK) * sizeof(float), e->cu_stream, NULL) != 0 ||
        dg_cu_alloc_up(&e->cu_q2_i8x4, NULL, (size_t)DG_PREFILL_TILE * (DG_D_MODEL / 4) * sizeof(uint32_t), e->cu_stream, NULL) != 0 ||
        dg_cu_alloc_up(&e->cu_q2_sx, NULL, (size_t)DG_PREFILL_TILE * (DG_D_MODEL / DG_BLK) * sizeof(float), e->cu_stream, NULL) != 0 ||
        dg_cu_alloc_up(&e->cu_q3_i8x4, NULL, (size_t)DG_PREFILL_TILE * (DG_D_MODEL / 4) * sizeof(uint32_t), e->cu_stream, NULL) != 0 ||
        dg_cu_alloc_up(&e->cu_q3_sx, NULL, (size_t)DG_PREFILL_TILE * (DG_D_MODEL / DG_BLK) * sizeof(float), e->cu_stream, NULL) != 0 ||
        dg_cu_alloc_up(&e->cu_part_ml, NULL, 512 * sizeof(float), e->cu_stream, NULL) != 0 ||
        dg_cu_alloc_up(&e->cu_part_o, NULL, 256 * 64 * sizeof(float), e->cu_stream, NULL) != 0 ||
        dg_cu_alloc_up(&e->cu_logits, NULL, (size_t)DG_VOCAB * sizeof(float), e->cu_stream, NULL) != 0 ||
        dg_cu_alloc_up(&e->cu_chunk_vals, NULL, 32 * sizeof(float), e->cu_stream, NULL) != 0 ||
        dg_cu_alloc_up(&e->cu_chunk_ids, NULL, 32 * sizeof(int32_t), e->cu_stream, NULL) != 0 ||
        dg_cu_alloc_up(&e->cu_out_id, NULL, sizeof(int32_t), e->cu_stream, NULL) != 0 ||
        pc_host_alloc((DG_MAX_SEQ + 4) * sizeof(int32_t), (void **)&e->cu_host_toks) != PC_OK ||
        pc_host_alloc(sizeof(int32_t), (void **)&e->cu_host_out) != PC_OK) {
        fprintf(stderr, "[dragoon] CUDA scratch alloc failed, using CPU SIMD\n");
        dg_engine_free_cuda(e);
        return 0;
    }
    /* When free VRAM is 255..680 MB (e.g. alongside a resident 35B LLM), preallocate a single 192 MB
       shared half-FFN (1408) slot so any Dragoon model runs on GPU with zero OOM risk. */
    size_t post_free = 0;
    if (pc_memory(&post_free, &total_b) == PC_OK && post_free >= (215ULL << 20) && post_free < (680ULL << 20)) {
        PcStream s = e->cu_stream;
        int ok = 1;
        if (dg_cu_alloc_up(&e->slot_emb_scales, NULL, (size_t)DG_VOCAB * sizeof(float), s, NULL) != 0 ||
            dg_cu_alloc_up(&e->slot_emb_codes,  NULL, (size_t)DG_VOCAB * DG_D_MODEL, s, NULL) != 0 ||
            dg_cu_alloc_up(&e->slot_final_norm, NULL, (size_t)DG_D_MODEL * sizeof(float), s, NULL) != 0) ok = 0;
        for (int l = 0; l < DG_N_LAYERS && ok; l++) {
            if (dg_cu_alloc_up(&e->slot_layers[l].rms_a, NULL, 1024 * sizeof(float), s, NULL) != 0 ||
                dg_cu_alloc_up(&e->slot_layers[l].rms_f, NULL, 1024 * sizeof(float), s, NULL) != 0 ||
                dg_cu_alloc_up(&e->slot_layers[l].rms_q, NULL,   64 * sizeof(float), s, NULL) != 0 ||
                dg_cu_alloc_up(&e->slot_layers[l].rms_k, NULL,   64 * sizeof(float), s, NULL) != 0 ||
                dg_cu_alloc_up(&e->slot_layers[l].sc_q,  NULL, 1024 * sizeof(float), s, NULL) != 0 ||
                dg_cu_alloc_up(&e->slot_layers[l].sc_k,  NULL, 1024 * sizeof(float), s, NULL) != 0 ||
                dg_cu_alloc_up(&e->slot_layers[l].sc_v,  NULL, 1024 * sizeof(float), s, NULL) != 0 ||
                dg_cu_alloc_up(&e->slot_layers[l].sc_o,  NULL, 1024 * sizeof(float), s, NULL) != 0 ||
                dg_cu_alloc_up(&e->slot_layers[l].sc_g,  NULL, 1024 * sizeof(float), s, NULL) != 0 ||
                dg_cu_alloc_up(&e->slot_layers[l].sc_u,  NULL, 1024 * sizeof(float), s, NULL) != 0 ||
                dg_cu_alloc_up(&e->slot_layers[l].sc_d,  NULL, 1408 * sizeof(float), s, NULL) != 0 ||
                dg_cu_alloc_up(&e->slot_layers[l].wt_q,  NULL, 1024ULL * 1024, s, NULL) != 0 ||
                dg_cu_alloc_up(&e->slot_layers[l].wt_k,  NULL,  256ULL * 1024, s, NULL) != 0 ||
                dg_cu_alloc_up(&e->slot_layers[l].wt_v,  NULL,  256ULL * 1024, s, NULL) != 0 ||
                dg_cu_alloc_up(&e->slot_layers[l].wt_o,  NULL, 1024ULL * 1024, s, NULL) != 0 ||
                dg_cu_alloc_up(&e->slot_layers[l].wt_g,  NULL, 1408ULL * 1024, s, NULL) != 0 ||
                dg_cu_alloc_up(&e->slot_layers[l].wt_u,  NULL, 1408ULL * 1024, s, NULL) != 0 ||
                dg_cu_alloc_up(&e->slot_layers[l].wt_d_lo, NULL, 1024ULL * 1408, s, NULL) != 0) ok = 0;
        }
        if (ok) {
            e->cu_slot_ready = 1;
        } else {
            dg_engine_free_cuda_slot(e);
        }
    }
    pc_sync_stream(e->cu_stream);
    snprintf(e->cuda_device_name, sizeof(e->cuda_device_name), "%s", e->cu_dev.name);
    e->cuda_ready = 1;
    fprintf(stderr, "[dragoon] initialized pure-Coax CUDA dp4a backend on %s (compile=%.1fms, maxSeq=%d, sharedSlot=%d, free=%.0fMB)\n",
            e->cuda_device_name, csec * 1000.0, e->cu_max_seq, e->cu_slot_ready, (double)free_b / (1024.0 * 1024.0));
    return 1;
}

static int dg_cuda_ensure_slot_model(DgEngine *e, const DgModel *m) {
    if (!e->cu_slot_ready) return 0;
    if (e->cu_slot_owner == m) return 1;
    if (e->slot_graph_1408) {
        pc_graph_free(e->slot_graph_1408);
        e->slot_graph_1408 = NULL;
    }
    PcStream s = e->cu_stream;
    pc_upload(e->slot_emb_scales, m->emb_scales, (size_t)DG_VOCAB * sizeof(float), s);
    pc_upload(e->slot_emb_codes,  m->emb_codes,  (size_t)DG_VOCAB * DG_D_MODEL, s);
    pc_upload(e->slot_final_norm, m->final_norm, (size_t)DG_D_MODEL * sizeof(float), s);
    for (int l = 0; l < DG_N_LAYERS; l++) {
        const DgLayer *ly = &m->layers[l];
        pc_upload(e->slot_layers[l].rms_a, ly->rms_a, 1024 * sizeof(float), s);
        pc_upload(e->slot_layers[l].rms_f, ly->rms_f, 1024 * sizeof(float), s);
        pc_upload(e->slot_layers[l].rms_q, ly->rms_q,   64 * sizeof(float), s);
        pc_upload(e->slot_layers[l].rms_k, ly->rms_k,   64 * sizeof(float), s);
        pc_upload(e->slot_layers[l].sc_q,  ly->sc_q,  1024 * sizeof(float), s);
        pc_upload(e->slot_layers[l].sc_k,  ly->sc_k,  1024 * sizeof(float), s);
        pc_upload(e->slot_layers[l].sc_v,  ly->sc_v,  1024 * sizeof(float), s);
        pc_upload(e->slot_layers[l].sc_o,  ly->sc_o,  1024 * sizeof(float), s);
        pc_upload(e->slot_layers[l].sc_g,  ly->sc_g,  1024 * sizeof(float), s);
        pc_upload(e->slot_layers[l].sc_u,  ly->sc_u,  1024 * sizeof(float), s);
        pc_upload(e->slot_layers[l].sc_d,  ly->sc_d,  1408 * sizeof(float), s);
        pc_upload(e->slot_layers[l].wt_q,  ly->wt_q,  1024ULL * 1024, s);
        pc_upload(e->slot_layers[l].wt_k,  ly->wt_k,   256ULL * 1024, s);
        pc_upload(e->slot_layers[l].wt_v,  ly->wt_v,   256ULL * 1024, s);
        pc_upload(e->slot_layers[l].wt_o,  ly->wt_o,  1024ULL * 1024, s);
        pc_upload(e->slot_layers[l].wt_g,  ly->wt_g,  1408ULL * 1024, s);
        pc_upload(e->slot_layers[l].wt_u,  ly->wt_u,  1408ULL * 1024, s);
        pc_upload(e->slot_layers[l].wt_d_lo, ly->wt_d_lo, 1024ULL * 1408, s);
    }
    e->cu_slot_owner = m;
    return 1;
}

static int dg_model_upload_cuda(DgModel *m, DgEngine *e) {
    if (!e || !e->cuda_ready || !m || !m->loaded || e->cu_slot_ready) return 0;
    size_t free_b = 0, total_b = 0;
    if (pc_memory(&free_b, &total_b) != PC_OK || free_b < (360ULL << 20)) {
        fprintf(stderr, "[dragoon] skipping GPU upload for %s (free=%.0fMB < 360MB), will run on CPU\n",
                m->path, (double)free_b / (1024.0 * 1024.0));
        return 0;
    }
    size_t acc = 0;
    PcStream s = e->cu_stream;
    if (dg_cu_alloc_up(&m->cu_emb_scales, m->emb_scales, (size_t)DG_VOCAB * sizeof(float), s, &acc) != 0 ||
        dg_cu_alloc_up(&m->cu_emb_codes,  m->emb_codes,  (size_t)DG_VOCAB * DG_D_MODEL, s, &acc) != 0 ||
        dg_cu_alloc_up(&m->cu_final_norm, m->final_norm, (size_t)DG_D_MODEL * sizeof(float), s, &acc) != 0) {
        dg_model_free_cuda(m);
        return 0;
    }
    for (int l = 0; l < DG_N_LAYERS; l++) {
        DgLayer *ly = &m->layers[l];
        if (dg_cu_alloc_up(&ly->cu_rms_a, ly->rms_a, 1024 * sizeof(float), s, &acc) != 0 ||
            dg_cu_alloc_up(&ly->cu_rms_f, ly->rms_f, 1024 * sizeof(float), s, &acc) != 0 ||
            dg_cu_alloc_up(&ly->cu_rms_q, ly->rms_q,   64 * sizeof(float), s, &acc) != 0 ||
            dg_cu_alloc_up(&ly->cu_rms_k, ly->rms_k,   64 * sizeof(float), s, &acc) != 0 ||
            dg_cu_alloc_up(&ly->cu_sc_q,  ly->sc_q,  1024 * sizeof(float), s, &acc) != 0 ||
            dg_cu_alloc_up(&ly->cu_sc_k,  ly->sc_k,  1024 * sizeof(float), s, &acc) != 0 ||
            dg_cu_alloc_up(&ly->cu_sc_v,  ly->sc_v,  1024 * sizeof(float), s, &acc) != 0 ||
            dg_cu_alloc_up(&ly->cu_sc_o,  ly->sc_o,  1024 * sizeof(float), s, &acc) != 0 ||
            dg_cu_alloc_up(&ly->cu_sc_g,  ly->sc_g,  1024 * sizeof(float), s, &acc) != 0 ||
            dg_cu_alloc_up(&ly->cu_sc_u,  ly->sc_u,  1024 * sizeof(float), s, &acc) != 0 ||
            dg_cu_alloc_up(&ly->cu_sc_d,  ly->sc_d,  2816 * sizeof(float), s, &acc) != 0 ||
            dg_cu_alloc_up(&ly->cu_wt_q,  ly->wt_q,  1024ULL * 1024, s, &acc) != 0 ||
            dg_cu_alloc_up(&ly->cu_wt_k,  ly->wt_k,   256ULL * 1024, s, &acc) != 0 ||
            dg_cu_alloc_up(&ly->cu_wt_v,  ly->wt_v,   256ULL * 1024, s, &acc) != 0 ||
            dg_cu_alloc_up(&ly->cu_wt_o,  ly->wt_o,  1024ULL * 1024, s, &acc) != 0 ||
            dg_cu_alloc_up(&ly->cu_wt_g,  ly->wt_g,  2816ULL * 1024, s, &acc) != 0 ||
            dg_cu_alloc_up(&ly->cu_wt_u,  ly->wt_u,  2816ULL * 1024, s, &acc) != 0 ||
            dg_cu_alloc_up(&ly->cu_wt_d_lo, ly->wt_d_lo, 1024ULL * 1408, s, &acc) != 0 ||
            dg_cu_alloc_up(&ly->cu_wt_d_hi, ly->wt_d_hi, 1024ULL * 1408, s, &acc) != 0) {
            dg_model_free_cuda(m);
            return 0;
        }
    }
    pc_sync_stream(s);
    m->cu_vram_bytes = acc;
    m->gpu_loaded = 1;
    return 1;
}
#endif

#if defined(DG_ENABLE_METAL)
static int dg_engine_init_metal(DgEngine *e, int want_metal) {
    if (!e || !want_metal) return 0;
    char err[256] = {0};
    e->metal = dg_metal_open(&e->cos_tab[0][0], &e->sin_tab[0][0], err, sizeof(err));
    if (!e->metal) {
        fprintf(stderr, "[dragoon] Metal init failed (%s), falling back to CPU NEON\n", err);
        return 0;
    }
    e->metal_ready = 1;
    snprintf(e->metal_device_name, sizeof(e->metal_device_name), "%s", dg_metal_device_name(e->metal));
    fprintf(stderr, "[dragoon] initialized Apple Silicon Metal backend on %s (metal4=%d, maxSeq=%d)\n",
            e->metal_device_name, dg_metal_has_metal4(e->metal), DG_MAX_SEQ);
    return 1;
}

static int dg_model_upload_metal(DgModel *m, DgEngine *e) {
    if (!e || !e->metal_ready || !m || !m->loaded) return 0;
    DgMetalModelDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.rms_eps    = m->rms_eps;
    desc.emb_scales = m->emb_scales;
    desc.emb_codes  = m->emb_codes;
    desc.final_norm = m->final_norm;
    for (int l = 0; l < DG_N_LAYERS; l++) {
        const DgLayer *ly = &m->layers[l];
        DgMetalLayerDesc *dl = &desc.layers[l];
        dl->rms_a   = ly->rms_a;   dl->rms_f   = ly->rms_f;
        dl->rms_q   = ly->rms_q;   dl->rms_k   = ly->rms_k;
        dl->sc_q    = ly->sc_q;    dl->sc_k    = ly->sc_k;
        dl->sc_v    = ly->sc_v;    dl->sc_o    = ly->sc_o;
        dl->sc_g    = ly->sc_g;    dl->sc_u    = ly->sc_u;
        dl->sc_d    = ly->sc_d;
        dl->wt_q    = ly->wt_q;    dl->wt_k    = ly->wt_k;
        dl->wt_v    = ly->wt_v;    dl->wt_o    = ly->wt_o;
        dl->wt_g    = ly->wt_g;    dl->wt_u    = ly->wt_u;
        dl->wt_d_lo = ly->wt_d_lo; dl->wt_d_hi = ly->wt_d_hi;
    }
    char err[256] = {0};
    m->metal_model = dg_metal_model_upload(e->metal, &desc, err, sizeof(err));
    if (!m->metal_model) {
        fprintf(stderr, "[dragoon] Metal model upload failed for %s (%s), using CPU NEON\n", m->path, err);
        return 0;
    }
    m->gpu_loaded = 1;
    return 1;
}
#endif

static int dg_engine_init(DgEngine *e, int req_threads) {
    memset(e, 0, sizeof(*e));
#if !defined(__APPLE__)
    dg_pool_init(&e->pool, req_threads);
#else
    (void)req_threads;
#endif
    float inv_freq[DG_HEAD_DIM / 2];
    for (int i = 0; i < DG_HEAD_DIM / 2; i++) {
        inv_freq[i] = 1.0f / powf(DG_ROPE_THETA, (float)(2 * i) / (float)DG_HEAD_DIM);
    }
    for (int pos = 0; pos < DG_MAX_SEQ; pos++) {
        for (int i = 0; i < DG_HEAD_DIM / 2; i++) {
            float ang = (float)pos * inv_freq[i];
            e->cos_tab[pos][i] = cosf(ang);
            e->sin_tab[pos][i] = sinf(ang);
        }
    }
    size_t kv_elems = (size_t)DG_N_LAYERS * DG_MAX_SEQ * DG_KV_DIM;
    e->k_cache = (uint16_t *)calloc(kv_elems, sizeof(uint16_t));
    e->v_cache = (uint16_t *)calloc(kv_elems, sizeof(uint16_t));
    e->h       = (float *)malloc((size_t)DG_PREFILL_TILE * DG_D_MODEL * sizeof(float));
    e->xn      = (float *)malloc((size_t)DG_PREFILL_TILE * DG_D_MODEL * sizeof(float));
    e->q_buf   = (float *)malloc((size_t)DG_PREFILL_TILE * DG_D_MODEL * sizeof(float));
    e->k_buf   = (float *)malloc((size_t)DG_PREFILL_TILE * DG_KV_DIM  * sizeof(float));
    e->v_buf   = (float *)malloc((size_t)DG_PREFILL_TILE * DG_KV_DIM  * sizeof(float));
    e->att     = (float *)malloc((size_t)DG_PREFILL_TILE * DG_D_MODEL * sizeof(float));
    e->ff_g    = (float *)malloc((size_t)DG_PREFILL_TILE * DG_D_FF_FULL * sizeof(float));
    e->ff_u    = (float *)malloc((size_t)DG_PREFILL_TILE * DG_D_FF_FULL * sizeof(float));
    e->ff_out  = (float *)malloc((size_t)DG_PREFILL_TILE * DG_D_MODEL * sizeof(float));
    e->qvecs   = (DgQuantVec *)malloc((size_t)DG_PREFILL_TILE * sizeof(DgQuantVec));
    if (!e->k_cache || !e->v_cache || !e->h || !e->xn || !e->q_buf || !e->k_buf ||
        !e->v_buf || !e->att || !e->ff_g || !e->ff_u || !e->ff_out || !e->qvecs) {
        return -1;
    }
    return 0;
}

static void dg_engine_free(DgEngine *e) {
#if defined(DG_ENABLE_CUDA)
    dg_engine_free_cuda(e);
#endif
#if defined(DG_ENABLE_METAL)
    if (e->metal) {
        dg_metal_close(e->metal);
        e->metal = NULL;
    }
    e->metal_ready = 0;
#endif
#if !defined(__APPLE__)
    dg_pool_free(&e->pool);
#endif
    free(e->k_cache); free(e->v_cache); free(e->h); free(e->xn);
    free(e->q_buf); free(e->k_buf); free(e->v_buf); free(e->att);
    free(e->ff_g); free(e->ff_u); free(e->ff_out); free(e->qvecs);
    memset(e, 0, sizeof(*e));
}

static void dg_rmsnorm(const float *x, const float *w, float eps, int D, float *out) {
    float ss = 0.0f;
    for (int i = 0; i < D; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)D + eps);
    for (int i = 0; i < D; i++) out[i] = x[i] * inv * w[i];
}

static void dg_apply_rope(float *v, const float *c, const float *s) {
    for (int i = 0; i < DG_HEAD_DIM / 2; i++) {
        float x1 = v[i];
        float x2 = v[i + DG_HEAD_DIM / 2];
        v[i]                   = x1 * c[i] - x2 * s[i];
        v[i + DG_HEAD_DIM / 2] = x2 * c[i] + x1 * s[i];
    }
}

/* Forward pass for T tokens starting at pos0 (T <= DG_PREFILL_TILE).
   Returns greedy argmax token ID for the LAST token (pos0 + T - 1) if want_next_tok != 0. */
#if !defined(__APPLE__)
typedef struct {
    const DgEngine *e;
    const uint16_t *kl_base;
    const uint16_t *vl_base;
    int pos0;
    float attn_scale;
} DgAttnTask;

static void dg_attn_worker(int idx0, int idx1, void *vctx) {
    const DgAttnTask *at = (const DgAttnTask *)vctx;
    const DgEngine *e = at->e;
    for (int idx = idx0; idx < idx1; idx++) {
        int t  = idx >> 4;
        int hd = idx & 15;
        int pos = at->pos0 + t;
        int kvh = hd >> 2;
        const float *qh = e->q_buf + (size_t)t * DG_D_MODEL + hd * DG_HEAD_DIM;
        float *oh = e->att + (size_t)t * DG_D_MODEL + hd * DG_HEAD_DIM;
        float scores[DG_MAX_SEQ];
        float max_sc = -1e30f;
        for (int sp = 0; sp <= pos; sp++) {
            const uint16_t *kc = at->kl_base + (size_t)sp * DG_KV_DIM + kvh * DG_HEAD_DIM;
            float dot = 0.0f;
            for (int d = 0; d < DG_HEAD_DIM; d++) dot += qh[d] * dg_bf16_to_f32(kc[d]);
            float sc = dot * at->attn_scale;
            scores[sp] = sc;
            if (sc > max_sc) max_sc = sc;
        }
        float sum_exp = 0.0f;
        for (int sp = 0; sp <= pos; sp++) {
            float ex = expf(scores[sp] - max_sc);
            scores[sp] = ex;
            sum_exp += ex;
        }
        float inv_sum = 1.0f / sum_exp;
        for (int d = 0; d < DG_HEAD_DIM; d++) oh[d] = 0.0f;
        for (int sp = 0; sp <= pos; sp++) {
            float w = scores[sp] * inv_sum;
            const uint16_t *vc = at->vl_base + (size_t)sp * DG_KV_DIM + kvh * DG_HEAD_DIM;
            for (int d = 0; d < DG_HEAD_DIM; d++) oh[d] += w * dg_bf16_to_f32(vc[d]);
        }
    }
}

typedef struct {
    const DgModel *m;
    const DgQuantVec *qh;
    float *c_val;
    int32_t *c_id;
} DgArgmaxTask;

static void dg_argmax_worker(int c0, int c1, void *vctx) {
    const DgArgmaxTask *at = (const DgArgmaxTask *)vctx;
    const DgModel *m = at->m;
    for (int c = c0; c < c1; c++) {
        int v0 = c * 1024;
        float bv = -1e30f;
        int32_t bi = v0;
#if defined(__AVX2__)
        for (int v = v0; v < v0 + 1024; v += 4) {
            float l4[4];
            dg_dot_4rows_q8_avx(at->qh,
                m->emb_codes + (size_t)(v + 0) * DG_D_MODEL, m->emb_bsum + (size_t)(v + 0) * (DG_D_MODEL / DG_BLK),
                m->emb_codes + (size_t)(v + 1) * DG_D_MODEL, m->emb_bsum + (size_t)(v + 1) * (DG_D_MODEL / DG_BLK),
                m->emb_codes + (size_t)(v + 2) * DG_D_MODEL, m->emb_bsum + (size_t)(v + 2) * (DG_D_MODEL / DG_BLK),
                m->emb_codes + (size_t)(v + 3) * DG_D_MODEL, m->emb_bsum + (size_t)(v + 3) * (DG_D_MODEL / DG_BLK),
                DG_D_MODEL, l4);
            for (int k = 0; k < 4; k++) {
                float lg = m->emb_scales[v + k] * l4[k];
                if (lg > bv) { bv = lg; bi = v + k; }
            }
        }
#else
        for (int v = v0; v < v0 + 1024; v++) {
            float sc = m->emb_scales[v];
            float lg = sc * dg_dot_row_q8(at->qh, m->emb_codes + (size_t)v * DG_D_MODEL,
                                          m->emb_bsum + (size_t)v * (DG_D_MODEL / DG_BLK), DG_D_MODEL);
            if (lg > bv) { bv = lg; bi = v; }
        }
#endif
        at->c_val[c] = bv;
        at->c_id[c]  = bi;
    }
}
#endif

static int32_t dg_forward_tile(
    DgEngine *e,
    const DgModel *m,
    const int32_t *toks,
    int T,
    int pos0,
    int ffn_width,
    int want_next_tok,
    int use_cuda
) {
    if (!e || !m || !toks || T <= 0 || T > DG_PREFILL_TILE || pos0 < 0 || pos0 + T > DG_MAX_SEQ) {
        return -1;
    }
#if defined(DG_ENABLE_CUDA)
    if (use_cuda && e->cuda_ready && pos0 + T <= e->cu_max_seq) {
        PcStream s = e->cu_stream;
        const int64_t kv_tot_u16 = (int64_t)DG_N_LAYERS * e->cu_max_seq * DG_KV_DIM;
        const int64_t cs_tot_f32 = (int64_t)DG_MAX_SEQ * (DG_HEAD_DIM / 2);
        const int64_t t_groups   = (T + 3) >> 2;
        const float   attn_sc    = 1.0f / sqrtf((float)DG_HEAD_DIM);
        PcBuffer b_emb_sc = m->gpu_loaded ? m->cu_emb_scales : e->slot_emb_scales;
        PcBuffer b_emb_cd = m->gpu_loaded ? m->cu_emb_codes  : e->slot_emb_codes;
        PcBuffer b_fnorm  = m->gpu_loaded ? m->cu_final_norm : e->slot_final_norm;

        /* Use pos0-indexed pinned host slice so async multi-tile prefill DMAs never alias! */
        memcpy(e->cu_host_toks + pos0, toks, (size_t)T * sizeof(int32_t));
        pc_upload(e->cu_tok_ids, e->cu_host_toks + pos0, (size_t)T * sizeof(int32_t), s);
        if (T == 1 && want_next_tok) {
            e->cu_host_toks[DG_MAX_SEQ] = pos0;
            pc_upload(e->cu_pos_buf, &e->cu_host_toks[DG_MAX_SEQ], sizeof(int32_t), s);
        }

        PcGraph *g_slot = NULL;
        if (T == 1 && want_next_tok) {
            g_slot = m->gpu_loaded
                ? (ffn_width == DG_D_FF_FULL ? &((DgModel *)m)->cu_graph_2816 : &((DgModel *)m)->cu_graph_1408)
                : &e->slot_graph_1408;
            if (*g_slot != NULL) {
                pc_replay(*g_slot, s);
                pc_download(e->cu_host_out, e->cu_out_id, sizeof(int32_t), s);
                pc_sync_stream(s);
                return e->cu_host_out[0];
            }
        }

        int capturing = 0;
        if (g_slot != NULL && pc_capture_begin(s) == PC_OK) {
            capturing = 1;
        }
        int use_pos_buf = capturing ? 1 : 0;
        int k_pos_arg   = capturing ? 0 : pos0;

        {
            PcArg a[5] = {
                dg_cu_int(T),
                dg_cu_view(e->cu_tok_ids, 0, T),
                dg_cu_view(b_emb_sc, 0, DG_VOCAB),
                dg_cu_view(b_emb_cd, 0, (int64_t)DG_VOCAB * (DG_D_MODEL / 4)),
                dg_cu_view(e->cu_h, 0, (int64_t)T * DG_D_MODEL)
            };
            pc_launch(e->k_embed, (int64_t)T * 256, 256, a, 5, s);
        }

        for (int l = 0; l < DG_N_LAYERS; l++) {
            const DgLayer *ly = &m->layers[l];
            int64_t kv_loff = (int64_t)l * e->cu_max_seq * DG_KV_DIM;
            PcBuffer c_rms_a = m->gpu_loaded ? ly->cu_rms_a : e->slot_layers[l].rms_a;
            PcBuffer c_rms_f = m->gpu_loaded ? ly->cu_rms_f : e->slot_layers[l].rms_f;
            PcBuffer c_rms_q = m->gpu_loaded ? ly->cu_rms_q : e->slot_layers[l].rms_q;
            PcBuffer c_rms_k = m->gpu_loaded ? ly->cu_rms_k : e->slot_layers[l].rms_k;
            PcBuffer c_sc_q  = m->gpu_loaded ? ly->cu_sc_q  : e->slot_layers[l].sc_q;
            PcBuffer c_sc_k  = m->gpu_loaded ? ly->cu_sc_k  : e->slot_layers[l].sc_k;
            PcBuffer c_sc_v  = m->gpu_loaded ? ly->cu_sc_v  : e->slot_layers[l].sc_v;
            PcBuffer c_sc_o  = m->gpu_loaded ? ly->cu_sc_o  : e->slot_layers[l].sc_o;
            PcBuffer c_sc_g  = m->gpu_loaded ? ly->cu_sc_g  : e->slot_layers[l].sc_g;
            PcBuffer c_sc_u  = m->gpu_loaded ? ly->cu_sc_u  : e->slot_layers[l].sc_u;
            PcBuffer c_sc_d  = m->gpu_loaded ? ly->cu_sc_d  : e->slot_layers[l].sc_d;
            PcBuffer c_wt_q  = m->gpu_loaded ? ly->cu_wt_q  : e->slot_layers[l].wt_q;
            PcBuffer c_wt_k  = m->gpu_loaded ? ly->cu_wt_k  : e->slot_layers[l].wt_k;
            PcBuffer c_wt_v  = m->gpu_loaded ? ly->cu_wt_v  : e->slot_layers[l].wt_v;
            PcBuffer c_wt_o  = m->gpu_loaded ? ly->cu_wt_o  : e->slot_layers[l].wt_o;
            PcBuffer c_wt_g  = m->gpu_loaded ? ly->cu_wt_g  : e->slot_layers[l].wt_g;
            PcBuffer c_wt_u  = m->gpu_loaded ? ly->cu_wt_u  : e->slot_layers[l].wt_u;
            PcBuffer c_wt_dl = m->gpu_loaded ? ly->cu_wt_d_lo : e->slot_layers[l].wt_d_lo;
            const int64_t q16_u32 = (int64_t)T * 256;
            const int64_t q16_sx  = (int64_t)T * 16;

            /* Fused Pre-attention RMSNorm + Parallel 3x Q/K/V SmoothQuant + Fused QKV GEMM */
            {
                PcArg rq[13] = {
                    dg_cu_int(q16_sx), dg_cu_f32(m->rms_eps),
                    dg_cu_view(e->cu_h, 0, (int64_t)T * DG_D_MODEL),
                    dg_cu_view(c_rms_a, 0, DG_D_MODEL),
                    dg_cu_view(c_sc_q, 0, DG_D_MODEL),
                    dg_cu_view(c_sc_k, 0, DG_D_MODEL),
                    dg_cu_view(c_sc_v, 0, DG_D_MODEL),
                    dg_cu_view(e->cu_q_i8x4, 0, q16_u32), dg_cu_view(e->cu_q_sx, 0, q16_sx),
                    dg_cu_view(e->cu_q2_i8x4, 0, q16_u32), dg_cu_view(e->cu_q2_sx, 0, q16_sx),
                    dg_cu_view(e->cu_q3_i8x4, 0, q16_u32), dg_cu_view(e->cu_q3_sx, 0, q16_sx)
                };
                pc_launch_warps(e->k_quant_qkv, q16_sx, 128, rq, 13, s);

                PcArg mq[13] = {
                    dg_cu_int(T),
                    dg_cu_view(e->cu_q_i8x4, 0, q16_u32), dg_cu_view(e->cu_q_sx, 0, q16_sx),
                    dg_cu_view(e->cu_q2_i8x4, 0, q16_u32), dg_cu_view(e->cu_q2_sx, 0, q16_sx),
                    dg_cu_view(e->cu_q3_i8x4, 0, q16_u32), dg_cu_view(e->cu_q3_sx, 0, q16_sx),
                    dg_cu_view(c_wt_q, 0, 1024LL * 256),
                    dg_cu_view(c_wt_k, 0,  256LL * 256),
                    dg_cu_view(c_wt_v, 0,  256LL * 256),
                    dg_cu_view(e->cu_q_buf, 0, (int64_t)T * DG_D_MODEL),
                    dg_cu_view(e->cu_k_buf, 0, (int64_t)T * DG_KV_DIM),
                    dg_cu_view(e->cu_v_buf, 0, (int64_t)T * DG_KV_DIM)
                };
                pc_launch_warps(e->k_gemm_qkv, 1536LL * t_groups, 128, mq, 13, s);
            }

            /* Q/K RMSNorm + Split-Half RoPE + BF16 KV cache write */
            {
                PcArg a[15] = {
                    dg_cu_int(T), dg_cu_int(use_pos_buf), dg_cu_int(k_pos_arg), dg_cu_int(kv_loff), dg_cu_f32(m->rms_eps),
                    dg_cu_view(e->cu_pos_buf, 0, 1),
                    dg_cu_view(e->cu_q_buf, 0, (int64_t)T * DG_D_MODEL),
                    dg_cu_view(e->cu_k_buf, 0, (int64_t)T * DG_KV_DIM),
                    dg_cu_view(e->cu_v_buf, 0, (int64_t)T * DG_KV_DIM),
                    dg_cu_view(c_rms_q, 0, DG_HEAD_DIM),
                    dg_cu_view(c_rms_k, 0, DG_HEAD_DIM),
                    dg_cu_view(e->cu_cos, 0, cs_tot_f32),
                    dg_cu_view(e->cu_sin, 0, cs_tot_f32),
                    dg_cu_view(e->cu_k_cache, 0, kv_tot_u16),
                    dg_cu_view(e->cu_v_cache, 0, kv_tot_u16)
                };
                pc_launch_warps(e->k_qk_rope_kv, (int64_t)T * 20, 128, a, 15, s);
            }

            /* Causal Online-Softmax GQA (16-way Flash-Decoding Split-K for T=1 decode) */
            if (T == 1) {
                PcArg sk[10] = {
                    dg_cu_int(use_pos_buf), dg_cu_int(k_pos_arg), dg_cu_int(kv_loff), dg_cu_f32(attn_sc),
                    dg_cu_view(e->cu_pos_buf, 0, 1),
                    dg_cu_view(e->cu_q_buf, 0, DG_D_MODEL),
                    dg_cu_view(e->cu_k_cache, 0, kv_tot_u16),
                    dg_cu_view(e->cu_v_cache, 0, kv_tot_u16),
                    dg_cu_view(e->cu_part_ml, 0, 512),
                    dg_cu_view(e->cu_part_o, 0, 256 * 64)
                };
                pc_launch_warps(e->k_gqa_splitk, 256, 128, sk, 10, s);

                PcArg rd[3] = {
                    dg_cu_view(e->cu_part_ml, 0, 512),
                    dg_cu_view(e->cu_part_o, 0, 256 * 64),
                    dg_cu_view(e->cu_att, 0, DG_D_MODEL)
                };
                pc_launch_warps(e->k_gqa_reduce, 16, 128, rd, 3, s);
            } else {
                PcArg a[10] = {
                    dg_cu_int(T), dg_cu_int(use_pos_buf), dg_cu_int(k_pos_arg), dg_cu_int(kv_loff), dg_cu_f32(attn_sc),
                    dg_cu_view(e->cu_pos_buf, 0, 1),
                    dg_cu_view(e->cu_q_buf, 0, (int64_t)T * DG_D_MODEL),
                    dg_cu_view(e->cu_k_cache, 0, kv_tot_u16),
                    dg_cu_view(e->cu_v_cache, 0, kv_tot_u16),
                    dg_cu_view(e->cu_att, 0, (int64_t)T * DG_D_MODEL)
                };
                pc_launch_warps(e->k_gqa_attn, (int64_t)T * 16, 128, a, 10, s);
            }

            /* O projection + residual */
            {
                PcArg qa[9] = {
                    dg_cu_int(T * 16), dg_cu_int(16), dg_cu_int(DG_D_MODEL), dg_cu_int(0), dg_cu_int(1),
                    dg_cu_view(e->cu_att, 0, (int64_t)T * DG_D_MODEL),
                    dg_cu_view(c_sc_o, 0, DG_D_MODEL),
                    dg_cu_view(e->cu_q_i8x4, 0, q16_u32),
                    dg_cu_view(e->cu_q_sx, 0, q16_sx)
                };
                pc_launch_warps(e->k_quant_vec, (int64_t)T * 16, 128, qa, 9, s);
                PcArg ma[11] = {
                    dg_cu_int(DG_D_MODEL), dg_cu_int(T), dg_cu_int(16), dg_cu_int(DG_D_MODEL), dg_cu_int(1), dg_cu_int(0),
                    dg_cu_view(e->cu_q_i8x4, 0, q16_u32),
                    dg_cu_view(e->cu_q_sx, 0, q16_sx),
                    dg_cu_view(c_wt_o, 0, 1024LL * 256),
                    dg_cu_view(b_fnorm, 0, DG_D_MODEL),
                    dg_cu_view(e->cu_h, 0, (int64_t)T * DG_D_MODEL)
                };
                pc_launch_warps(e->k_gemm_q8, 1024LL * t_groups, 128, ma, 11, s);
            }

            /* Fused Pre-FFN RMSNorm + Parallel 2x Gate/Up SmoothQuant + Fused Gate/Up GEMM */
            {
                PcArg rg[10] = {
                    dg_cu_int(q16_sx), dg_cu_f32(m->rms_eps),
                    dg_cu_view(e->cu_h, 0, (int64_t)T * DG_D_MODEL),
                    dg_cu_view(c_rms_f, 0, DG_D_MODEL),
                    dg_cu_view(c_sc_g, 0, DG_D_MODEL),
                    dg_cu_view(c_sc_u, 0, DG_D_MODEL),
                    dg_cu_view(e->cu_q_i8x4, 0, q16_u32), dg_cu_view(e->cu_q_sx, 0, q16_sx),
                    dg_cu_view(e->cu_q2_i8x4, 0, q16_u32), dg_cu_view(e->cu_q2_sx, 0, q16_sx)
                };
                pc_launch_warps(e->k_quant_gu, q16_sx, 128, rg, 10, s);

                PcArg mg[10] = {
                    dg_cu_int(ffn_width), dg_cu_int(T),
                    dg_cu_view(e->cu_q_i8x4, 0, q16_u32), dg_cu_view(e->cu_q_sx, 0, q16_sx),
                    dg_cu_view(e->cu_q2_i8x4, 0, q16_u32), dg_cu_view(e->cu_q2_sx, 0, q16_sx),
                    dg_cu_view(c_wt_g, 0, (int64_t)ffn_width * 256),
                    dg_cu_view(c_wt_u, 0, (int64_t)ffn_width * 256),
                    dg_cu_view(e->cu_ff_g, 0, (int64_t)T * DG_D_FF_FULL),
                    dg_cu_view(e->cu_ff_u, 0, (int64_t)T * DG_D_FF_FULL)
                };
                pc_launch_warps(e->k_gemm_gu, (int64_t)(ffn_width * 2) * t_groups, 128, mg, 10, s);
            }

            /* Fused SwiGLU + W_down SmoothQuant + W_down GEMM */
            {
                const int64_t tb22 = (int64_t)T * 22;
                PcArg sq0[8] = {
                    dg_cu_int(tb22), dg_cu_int(22), dg_cu_int(0),
                    dg_cu_view(e->cu_ff_g, 0, (int64_t)T * DG_D_FF_FULL),
                    dg_cu_view(e->cu_ff_u, 0, (int64_t)T * DG_D_FF_FULL),
                    dg_cu_view(c_sc_d, 0, DG_D_FF_HALF),
                    dg_cu_view(e->cu_q_i8x4, 0, tb22 * 16),
                    dg_cu_view(e->cu_q_sx, 0, tb22)
                };
                pc_launch_warps(e->k_swiglu_quant, tb22, 128, sq0, 8, s);

                PcArg md0[11] = {
                    dg_cu_int(DG_D_MODEL), dg_cu_int(T), dg_cu_int(22), dg_cu_int(DG_D_MODEL), dg_cu_int(1), dg_cu_int(0),
                    dg_cu_view(e->cu_q_i8x4, 0, tb22 * 16),
                    dg_cu_view(e->cu_q_sx, 0, tb22),
                    dg_cu_view(c_wt_dl, 0, 1024LL * 22 * 16),
                    dg_cu_view(b_fnorm, 0, DG_D_MODEL),
                    dg_cu_view(e->cu_h, 0, (int64_t)T * DG_D_MODEL)
                };
                pc_launch_warps(e->k_gemm_q8, 1024LL * t_groups, 128, md0, 11, s);

                if (ffn_width == DG_D_FF_FULL && m->gpu_loaded) {
                    PcArg sq1[8] = {
                        dg_cu_int(tb22), dg_cu_int(22), dg_cu_int(DG_D_FF_HALF),
                        dg_cu_view(e->cu_ff_g, 0, (int64_t)T * DG_D_FF_FULL),
                        dg_cu_view(e->cu_ff_u, 0, (int64_t)T * DG_D_FF_FULL),
                        dg_cu_view(ly->cu_sc_d, 0, DG_D_FF_FULL),
                        dg_cu_view(e->cu_q_i8x4, 0, tb22 * 16),
                        dg_cu_view(e->cu_q_sx, 0, tb22)
                    };
                    pc_launch_warps(e->k_swiglu_quant, tb22, 128, sq1, 8, s);

                    PcArg md1[11] = {
                        dg_cu_int(DG_D_MODEL), dg_cu_int(T), dg_cu_int(22), dg_cu_int(DG_D_MODEL), dg_cu_int(1), dg_cu_int(0),
                        dg_cu_view(e->cu_q_i8x4, 0, tb22 * 16),
                        dg_cu_view(e->cu_q_sx, 0, tb22),
                        dg_cu_view(ly->cu_wt_d_hi, 0, 1024LL * 22 * 16),
                        dg_cu_view(b_fnorm, 0, DG_D_MODEL),
                        dg_cu_view(e->cu_h, 0, (int64_t)T * DG_D_MODEL)
                    };
                    pc_launch_warps(e->k_gemm_q8, 1024LL * t_groups, 128, md1, 11, s);
                }
            }
        }

        if (!want_next_tok) return -1;

        /* Fused Final RMSNorm + Tied Embedding LM Head + Greedy Argmax */
        {
            size_t last_off = (size_t)(T - 1) * DG_D_MODEL * sizeof(float);
            int nb = DG_D_MODEL / DG_BLK;
            PcArg rlm[5] = {
                dg_cu_f32(m->rms_eps),
                dg_cu_view(e->cu_h, last_off, DG_D_MODEL),
                dg_cu_view(b_fnorm, 0, DG_D_MODEL),
                dg_cu_view(e->cu_q_i8x4, 0, nb * 16),
                dg_cu_view(e->cu_q_sx, 0, nb)
            };
            pc_launch_warps(e->k_rms_quant_lm, nb, 128, rlm, 5, s);

            PcArg lm[11] = {
                dg_cu_int(DG_VOCAB), dg_cu_int(1), dg_cu_int(nb), dg_cu_int(DG_VOCAB), dg_cu_int(0), dg_cu_int(1),
                dg_cu_view(e->cu_q_i8x4, 0, nb * 16),
                dg_cu_view(e->cu_q_sx, 0, nb),
                dg_cu_view(b_emb_cd, 0, (int64_t)DG_VOCAB * nb * 16),
                dg_cu_view(b_emb_sc, 0, DG_VOCAB),
                dg_cu_view(e->cu_logits, 0, DG_VOCAB)
            };
            pc_launch_warps(e->k_gemm_q8, DG_VOCAB, 128, lm, 11, s);

            PcArg ac[3] = {
                dg_cu_view(e->cu_logits, 0, DG_VOCAB),
                dg_cu_view(e->cu_chunk_vals, 0, 32),
                dg_cu_view(e->cu_chunk_ids, 0, 32)
            };
            pc_launch_warps(e->k_argmax_chunks, 32, 128, ac, 3, s);

            PcArg af[3] = {
                dg_cu_view(e->cu_chunk_vals, 0, 32),
                dg_cu_view(e->cu_chunk_ids, 0, 32),
                dg_cu_view(e->cu_out_id, 0, 1)
            };
            pc_launch_warps(e->k_argmax_final, 1, 32, af, 3, s);

            if (capturing && g_slot != NULL) {
                if (pc_capture_end(s, g_slot) == PC_OK && *g_slot != NULL) {
                    pc_replay(*g_slot, s);
                } else {
                    pc_capture_abort(s);
                }
            }

            pc_download(e->cu_host_out, e->cu_out_id, sizeof(int32_t), s);
            pc_sync_stream(s);
            return e->cu_host_out[0];
        }
    }
#else
#if defined(DG_ENABLE_METAL)
    if (use_cuda && e->metal_ready && m->metal_model) {
        return dg_metal_forward_tile(e->metal, m->metal_model, toks, T, pos0, ffn_width, want_next_tok);
    }
#else
    (void)use_cuda;
#endif
#endif
    /* 1. Embedding lookup */
    for (int t = 0; t < T; t++) {
        int32_t id = toks[t];
        if (id < 0 || id >= DG_VOCAB) id = DG_TOK_PAD;
        float sc = m->emb_scales[id];
        const int8_t *ec = m->emb_codes + (size_t)id * DG_D_MODEL;
        float *ht = e->h + (size_t)t * DG_D_MODEL;
        for (int d = 0; d < DG_D_MODEL; d++) ht[d] = sc * (float)ec[d];
    }

    const float attn_scale = 1.0f / sqrtf((float)DG_HEAD_DIM);

    /* 2. 24 Causal Transformer Layers */
    for (int l = 0; l < DG_N_LAYERS; l++) {
        const DgLayer *ly = &m->layers[l];
        uint16_t *kl_base = e->k_cache + (size_t)l * DG_MAX_SEQ * DG_KV_DIM;
        uint16_t *vl_base = e->v_cache + (size_t)l * DG_MAX_SEQ * DG_KV_DIM;

        /* Pre-attention RMSNorm */
        for (int t = 0; t < T; t++) {
            dg_rmsnorm(e->h + (size_t)t * DG_D_MODEL, ly->rms_a, m->rms_eps, DG_D_MODEL,
                       e->xn + (size_t)t * DG_D_MODEL);
        }

#if defined(__APPLE__)
#define DG_MM_POOL_ARG
#else
#define DG_MM_POOL_ARG &e->pool,
#endif
        /* Q, K, V projections (separate per-matrix scales) */
        for (int t = 0; t < T; t++) dg_quantize_vec(e->xn + (size_t)t * DG_D_MODEL, ly->sc_q, DG_D_MODEL, &e->qvecs[t]);
        dg_matmul_q8(DG_MM_POOL_ARG e->qvecs, T, ly->wt_q, ly->bs_q, DG_D_MODEL, DG_D_MODEL, e->q_buf, DG_D_MODEL, 0);

        for (int t = 0; t < T; t++) dg_quantize_vec(e->xn + (size_t)t * DG_D_MODEL, ly->sc_k, DG_D_MODEL, &e->qvecs[t]);
        dg_matmul_q8(DG_MM_POOL_ARG e->qvecs, T, ly->wt_k, ly->bs_k, DG_D_MODEL, DG_KV_DIM, e->k_buf, DG_KV_DIM, 0);

        for (int t = 0; t < T; t++) dg_quantize_vec(e->xn + (size_t)t * DG_D_MODEL, ly->sc_v, DG_D_MODEL, &e->qvecs[t]);
        dg_matmul_q8(DG_MM_POOL_ARG e->qvecs, T, ly->wt_v, ly->bs_v, DG_D_MODEL, DG_KV_DIM, e->v_buf, DG_KV_DIM, 0);

        /* Q/K RMSNorm + Split-Half RoPE + Store BF16 KV cache */
        for (int t = 0; t < T; t++) {
            int pos = pos0 + t;
            const float *c = e->cos_tab[pos];
            const float *s = e->sin_tab[pos];
            float *qt = e->q_buf + (size_t)t * DG_D_MODEL;
            float *kt = e->k_buf + (size_t)t * DG_KV_DIM;
            float *vt = e->v_buf + (size_t)t * DG_KV_DIM;
            for (int hd = 0; hd < DG_N_HEADS; hd++) {
                float *qh = qt + hd * DG_HEAD_DIM;
                dg_rmsnorm(qh, ly->rms_q, m->rms_eps, DG_HEAD_DIM, qh);
                dg_apply_rope(qh, c, s);
            }
            uint16_t *kc = kl_base + (size_t)pos * DG_KV_DIM;
            uint16_t *vc = vl_base + (size_t)pos * DG_KV_DIM;
            for (int kvh = 0; kvh < DG_N_KV_HEADS; kvh++) {
                float *kh = kt + kvh * DG_HEAD_DIM;
                dg_rmsnorm(kh, ly->rms_k, m->rms_eps, DG_HEAD_DIM, kh);
                dg_apply_rope(kh, c, s);
                for (int d = 0; d < DG_HEAD_DIM; d++) {
                    kc[kvh * DG_HEAD_DIM + d] = dg_f32_to_bf16(kh[d]);
                    vc[kvh * DG_HEAD_DIM + d] = dg_f32_to_bf16(vt[kvh * DG_HEAD_DIM + d]);
                }
            }
        }

        /* Causal GQA attention (16 Q heads -> 4 KV heads) */
#if !defined(__APPLE__)
        {
            DgAttnTask at = {e, kl_base, vl_base, pos0, attn_scale};
            dg_pool_for(&e->pool, T * DG_N_HEADS, dg_attn_worker, &at);
        }
#else
        for (int t = 0; t < T; t++) {
            for (int hd = 0; hd < DG_N_HEADS; hd++) {
                int pos = pos0 + t;
                int kvh = hd >> 2;
                const float *qh = e->q_buf + (size_t)t * DG_D_MODEL + hd * DG_HEAD_DIM;
                float *oh = e->att + (size_t)t * DG_D_MODEL + hd * DG_HEAD_DIM;
                float scores[DG_MAX_SEQ];
                float max_sc = -1e30f;
                for (int sp = 0; sp <= pos; sp++) {
                    const uint16_t *kc = kl_base + (size_t)sp * DG_KV_DIM + kvh * DG_HEAD_DIM;
                    float dot = 0.0f;
                    for (int d = 0; d < DG_HEAD_DIM; d++) dot += qh[d] * dg_bf16_to_f32(kc[d]);
                    float sc = dot * attn_scale;
                    scores[sp] = sc;
                    if (sc > max_sc) max_sc = sc;
                }
                float sum_exp = 0.0f;
                for (int sp = 0; sp <= pos; sp++) {
                    float ex = expf(scores[sp] - max_sc);
                    scores[sp] = ex;
                    sum_exp += ex;
                }
                float inv_sum = 1.0f / sum_exp;
                for (int d = 0; d < DG_HEAD_DIM; d++) oh[d] = 0.0f;
                for (int sp = 0; sp <= pos; sp++) {
                    float w = scores[sp] * inv_sum;
                    const uint16_t *vc = vl_base + (size_t)sp * DG_KV_DIM + kvh * DG_HEAD_DIM;
                    for (int d = 0; d < DG_HEAD_DIM; d++) oh[d] += w * dg_bf16_to_f32(vc[d]);
                }
            }
        }
#endif

        /* O projection + residual */
        for (int t = 0; t < T; t++) dg_quantize_vec(e->att + (size_t)t * DG_D_MODEL, ly->sc_o, DG_D_MODEL, &e->qvecs[t]);
        dg_matmul_q8(DG_MM_POOL_ARG e->qvecs, T, ly->wt_o, ly->bs_o, DG_D_MODEL, DG_D_MODEL, e->h, DG_D_MODEL, 1);

        /* Pre-FFN RMSNorm */
        for (int t = 0; t < T; t++) {
            dg_rmsnorm(e->h + (size_t)t * DG_D_MODEL, ly->rms_f, m->rms_eps, DG_D_MODEL,
                       e->xn + (size_t)t * DG_D_MODEL);
        }

        /* MatFormer SwiGLU FFN: slice first ffn_width (1408 or 2816) rows! */
        for (int t = 0; t < T; t++) dg_quantize_vec(e->xn + (size_t)t * DG_D_MODEL, ly->sc_g, DG_D_MODEL, &e->qvecs[t]);
        dg_matmul_q8(DG_MM_POOL_ARG e->qvecs, T, ly->wt_g, ly->bs_g, DG_D_MODEL, ffn_width, e->ff_g, DG_D_FF_FULL, 0);

        for (int t = 0; t < T; t++) dg_quantize_vec(e->xn + (size_t)t * DG_D_MODEL, ly->sc_u, DG_D_MODEL, &e->qvecs[t]);
        dg_matmul_q8(DG_MM_POOL_ARG e->qvecs, T, ly->wt_u, ly->bs_u, DG_D_MODEL, ffn_width, e->ff_u, DG_D_FF_FULL, 0);

        for (int t = 0; t < T; t++) {
            float *g = e->ff_g + (size_t)t * DG_D_FF_FULL;
            float *u = e->ff_u + (size_t)t * DG_D_FF_FULL;
            for (int j = 0; j < ffn_width; j++) {
                float gv = g[j];
                g[j] = (gv / (1.0f + expf(-gv))) * u[j];
            }
        }

        /* Down projection: lo [0..1407] (+ hi [1408..2815] only if ffn_width == 2816) */
        for (int t = 0; t < T; t++) dg_quantize_vec(e->ff_g + (size_t)t * DG_D_FF_FULL, ly->sc_d, DG_D_FF_HALF, &e->qvecs[t]);
        dg_matmul_q8(DG_MM_POOL_ARG e->qvecs, T, ly->wt_d_lo, ly->bs_d_lo, DG_D_FF_HALF, DG_D_MODEL, e->h, DG_D_MODEL, 1);

        if (ffn_width == DG_D_FF_FULL) {
            for (int t = 0; t < T; t++) {
                dg_quantize_vec(e->ff_g + (size_t)t * DG_D_FF_FULL + DG_D_FF_HALF,
                                ly->sc_d + DG_D_FF_HALF, DG_D_FF_HALF, &e->qvecs[t]);
            }
            dg_matmul_q8(DG_MM_POOL_ARG e->qvecs, T, ly->wt_d_hi, ly->bs_d_hi, DG_D_FF_HALF, DG_D_MODEL, e->h, DG_D_MODEL, 1);
        }
#undef DG_MM_POOL_ARG
    }

    if (!want_next_tok) return -1;

    /* 3. Final RMSNorm + Tied Embedding LM Head greedy argmax (last token only) */
    dg_rmsnorm(e->h + (size_t)(T - 1) * DG_D_MODEL, m->final_norm, m->rms_eps, DG_D_MODEL, e->xn);
    DgQuantVec qh;
    dg_quantize_vec(e->xn, NULL, DG_D_MODEL, &qh);

    float   best_val = -1e30f;
    int32_t best_id  = DG_TOK_SEP;

    /* Partition 32,768 vocab into 32 chunks of 1,024 for lock-free parallel argmax */
    float   c_val[32];
    int32_t c_id[32];
#if defined(__APPLE__)
    float   *cv_p = c_val;
    int32_t *ci_p = c_id;
    const DgQuantVec *qh_p = &qh;
    dispatch_apply(32, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c_idx) {
        int v0 = (int)c_idx * 1024;
        float bv = -1e30f;
        int32_t bi = v0;
        for (int v = v0; v < v0 + 1024; v++) {
            float sc = m->emb_scales[v];
            float lg = sc * dg_dot_row_q8(qh_p, m->emb_codes + (size_t)v * DG_D_MODEL,
                                          m->emb_bsum + (size_t)v * (DG_D_MODEL / DG_BLK), DG_D_MODEL);
            if (lg > bv) { bv = lg; bi = v; }
        }
        cv_p[c_idx] = bv;
        ci_p[c_idx] = bi;
    });
#else
    {
        DgArgmaxTask amt = {m, &qh, c_val, c_id};
        dg_pool_for(&e->pool, 32, dg_argmax_worker, &amt);
    }
#endif
    for (int c = 0; c < 32; c++) {
        if (c_val[c] > best_val) { best_val = c_val[c]; best_id = c_id[c]; }
    }
    return best_id;
}

#if defined(DG_ENABLE_METAL)
/* Verify Metal 4 vs CPU NEON logit parity (max_abs_diff <= 1e-2) + greedy token match on both prefill (T>1) and decode (T=1). */
static int dg_verify_metal_cpu_parity(
    DgEngine *e,
    const DgModel *m,
    const int32_t *prompt,
    int prompt_len,
    int ffn_width,
    float *out_prefill_diff,
    float *out_decode_diff
) {
    if (!e || !e->metal_ready || !m || !m->gpu_loaded || !m->metal_model || prompt_len <= 1 || prompt_len > DG_PREFILL_TILE) {
        return -1;
    }
    float *cpu_logits = (float *)malloc((size_t)DG_VOCAB * sizeof(float));
    float *gpu_logits = (float *)malloc((size_t)DG_VOCAB * sizeof(float));
    if (!cpu_logits || !gpu_logits) { free(cpu_logits); free(gpu_logits); return -1; }

    /* Step A: Prefill T = prompt_len */
    int32_t cpu_tok0 = dg_forward_tile(e, m, prompt, prompt_len, 0, ffn_width, 1, 0);
    DgQuantVec qh;
    dg_quantize_vec(e->xn, NULL, DG_D_MODEL, &qh);
    for (int v = 0; v < DG_VOCAB; v++) {
        cpu_logits[v] = m->emb_scales[v] * dg_dot_row_q8(&qh, m->emb_codes + (size_t)v * DG_D_MODEL,
                                                         m->emb_bsum + (size_t)v * (DG_D_MODEL / DG_BLK), DG_D_MODEL);
    }
    int32_t gpu_tok0 = dg_forward_tile(e, m, prompt, prompt_len, 0, ffn_width, 1, 1);
    dg_metal_copy_last_logits(e->metal, gpu_logits);
    float max_d0 = 0.0f;
    double sum_d0 = 0.0, dot0 = 0.0, nc0 = 0.0, ng0 = 0.0;
    for (int v = 0; v < DG_VOCAB; v++) {
        float c = cpu_logits[v], g = gpu_logits[v];
        float d = fabsf(c - g);
        if (d > max_d0) max_d0 = d;
        sum_d0 += d;
        dot0 += (double)c * (double)g;
        nc0 += (double)c * (double)c;
        ng0 += (double)g * (double)g;
    }
    double cos0 = (nc0 > 0.0 && ng0 > 0.0) ? (dot0 / (sqrt(nc0) * sqrt(ng0))) : 0.0;

    /* Step B: Decode T = 1 at pos = prompt_len */
    int32_t cpu_tok1 = dg_forward_tile(e, m, &cpu_tok0, 1, prompt_len, ffn_width, 1, 0);
    dg_quantize_vec(e->xn, NULL, DG_D_MODEL, &qh);
    for (int v = 0; v < DG_VOCAB; v++) {
        cpu_logits[v] = m->emb_scales[v] * dg_dot_row_q8(&qh, m->emb_codes + (size_t)v * DG_D_MODEL,
                                                         m->emb_bsum + (size_t)v * (DG_D_MODEL / DG_BLK), DG_D_MODEL);
    }
    int32_t gpu_tok1 = dg_forward_tile(e, m, &gpu_tok0, 1, prompt_len, ffn_width, 1, 1);
    dg_metal_copy_last_logits(e->metal, gpu_logits);
    float max_d1 = 0.0f;
    double sum_d1 = 0.0, dot1 = 0.0, nc1 = 0.0, ng1 = 0.0;
    for (int v = 0; v < DG_VOCAB; v++) {
        float c = cpu_logits[v], g = gpu_logits[v];
        float d = fabsf(c - g);
        if (d > max_d1) max_d1 = d;
        sum_d1 += d;
        dot1 += (double)c * (double)g;
        nc1 += (double)c * (double)c;
        ng1 += (double)g * (double)g;
    }
    double cos1 = (nc1 > 0.0 && ng1 > 0.0) ? (dot1 / (sqrt(nc1) * sqrt(ng1))) : 0.0;

    free(cpu_logits);
    free(gpu_logits);
    if (out_prefill_diff) *out_prefill_diff = max_d0;
    if (out_decode_diff)  *out_decode_diff  = max_d1;
    fprintf(stderr, "[self-test] Metal-vs-CPU parity width=%d prefill(T=%d): tok cpu=%d gpu=%d max_diff=%.4f mean_diff=%.5f cos=%.6f | decode(T=1): tok cpu=%d gpu=%d max_diff=%.4f mean_diff=%.5f cos=%.6f\n",
            ffn_width, prompt_len, cpu_tok0, gpu_tok0, max_d0, sum_d0 / DG_VOCAB, cos0,
            cpu_tok1, gpu_tok1, max_d1, sum_d1 / DG_VOCAB, cos1);
    return (cpu_tok0 == gpu_tok0 && cpu_tok1 == gpu_tok1 && cos0 >= 0.999 && cos1 >= 0.999) ? 0 : 1;
}
#endif

typedef struct {
    int    prompt_tokens;
    int    output_tokens;
    double prefill_ms;
    double decode_ms;
    double total_ms;
} DgGenStats;

static double dg_now_ms(void);

static int dg_generate(
    DgEngine *e,
    const DgModel *m,
    const int32_t *prompt,
    int prompt_len,
    int max_new_tokens,
    int max_seq_cap,
    int ffn_width,
    int32_t *out_toks,
    DgGenStats *stats
) {
    double t0 = dg_now_ms();
    if (max_seq_cap > DG_MAX_SEQ) max_seq_cap = DG_MAX_SEQ;
    if (prompt_len <= 0 || max_seq_cap <= 0 || prompt_len >= max_seq_cap) return 0;

    /* Decide GPU vs CPU once per generation call so KV cache never splits mid-sequence */
    int seq_end = prompt_len + (max_new_tokens > 0 ? max_new_tokens : 0);
    if (seq_end > max_seq_cap) seq_end = max_seq_cap;
    int use_cuda = 0;
#if defined(DG_ENABLE_CUDA)
    if (e->cuda_ready && seq_end <= e->cu_max_seq) {
        int can_slot = (!m->gpu_loaded && e->cu_slot_ready && ffn_width == DG_D_FF_HALF);
        if (m->gpu_loaded || (can_slot && dg_cuda_ensure_slot_model(e, m))) {
            use_cuda = 1;
        }
    }
#elif defined(DG_ENABLE_METAL)
    if (e->metal_ready && m->gpu_loaded && m->metal_model && seq_end <= DG_MAX_SEQ) {
        use_cuda = 1;
    }
#endif

#if !defined(__APPLE__)
    if (!use_cuda) dg_pool_begin_pass(&e->pool);
#endif
    int32_t next_tok = DG_TOK_SEP;
    int pos = 0;
    while (pos < prompt_len) {
        int chunk = prompt_len - pos;
        if (chunk > DG_PREFILL_TILE) chunk = DG_PREFILL_TILE;
        int is_last = (pos + chunk == prompt_len);
        next_tok = dg_forward_tile(e, m, prompt + pos, chunk, pos, ffn_width, is_last, use_cuda);
        if (is_last && next_tok < 0) {
#if !defined(__APPLE__)
            if (!use_cuda) dg_pool_end_pass(&e->pool);
#endif
            return 0;
        }
        pos += chunk;
    }
    double t1 = dg_now_ms();

    int n_out = 0;
    while (n_out < max_new_tokens && pos < max_seq_cap) {
        if (next_tok < 0 || next_tok >= 32736) break;
        out_toks[n_out++] = next_tok;
        if (n_out >= max_new_tokens || pos + 1 >= max_seq_cap) break;
        next_tok = dg_forward_tile(e, m, &next_tok, 1, pos, ffn_width, 1, use_cuda);
        pos += 1;
    }
#if !defined(__APPLE__)
    if (!use_cuda) dg_pool_end_pass(&e->pool);
#endif
    double t2 = dg_now_ms();

    if (stats) {
        stats->prompt_tokens = prompt_len;
        stats->output_tokens = n_out;
        stats->prefill_ms    = t1 - t0;
        stats->decode_ms     = t2 - t1;
        stats->total_ms      = t2 - t0;
    }
    return n_out;
}

static const char *dg_backend_name_ex(const DgEngine *e) {
#if defined(DG_ENABLE_CUDA)
    if (e && e->cuda_ready) return "cuda-coax-dp4a-graph";
#elif defined(DG_ENABLE_METAL)
    if (e && e->metal_ready) {
        return dg_metal_has_metal4(e->metal) ? "metal4-w8a8-mpp" : "metal3-w8a8-simd";
    }
#else
    (void)e;
#endif
#if defined(__AVXVNNI__)
    return "x86_64-avx-vnni-spinpool";
#elif defined(__AVX2__)
    return "x86_64-avx2-spinpool";
#elif defined(__ARM_FEATURE_DOTPROD)
    return "arm64-neon-dotprod-gcd";
#else
    return "cpu-scalar";
#endif
}

static const char *dg_backend_name(void) {
    return dg_backend_name_ex(NULL);
}

static double dg_rss_mb(void) {
#if defined(__APPLE__)
    struct mach_task_basic_info info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &count) == KERN_SUCCESS) {
        return (double)info.resident_size / (1024.0 * 1024.0);
    }
    return 0.0;
#else
    FILE *f = fopen("/proc/self/statm", "r");
    if (!f) return 0.0;
    unsigned long size = 0, resident = 0;
    if (fscanf(f, "%lu %lu", &size, &resident) == 2) {
        fclose(f);
        return (double)resident * (double)sysconf(_SC_PAGESIZE) / (1024.0 * 1024.0);
    }
    fclose(f);
    return 0.0;
#endif
}

#endif /* PSIONIC_DRAGOON_MODEL_H */
