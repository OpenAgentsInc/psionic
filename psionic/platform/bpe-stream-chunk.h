/* Firm reason: 5 (C11/C++14 thread-local zero-alloc BPE scratch arena, certified
   32 KiB stream cut-point helper, min-heap ByteLevel BPE, and ARM NEON / x86_64
   AVX2+SSE2 ASCII pre-tokenizer fast scanners for qwen4-tokenizer.c and
   decision-serve.c; #authority specifications and #forall proofs live in
   psionic/lib/text/tokenizer.coax, psionic/lib/tokenizer-families.coax, and
   psionic/lib/qwen4/gguf-admit.coax). */
#ifndef PSIONIC_BPE_STREAM_CHUNK_H
#define PSIONIC_BPE_STREAM_CHUNK_H

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && !defined(__ARMEB__)
#  include <arm_neon.h>
#  define PSIONIC_BPE_HAVE_NEON 1
#else
#  define PSIONIC_BPE_HAVE_NEON 0
#endif

#if defined(__AVX2__)
#  include <immintrin.h>
#  define PSIONIC_BPE_HAVE_AVX2 1
#elif defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#  include <emmintrin.h>
#  define PSIONIC_BPE_HAVE_AVX2 0
#  define PSIONIC_BPE_HAVE_SSE2 1
#else
#  define PSIONIC_BPE_HAVE_AVX2 0
#  define PSIONIC_BPE_HAVE_SSE2 0
#endif

#ifndef PSIONIC_BPE_HAVE_SSE2
#  define PSIONIC_BPE_HAVE_SSE2 0
#endif

#if defined(__cplusplus)
#  define PSIONIC_BPE_TLS thread_local
#elif defined(_MSC_VER)
#  define PSIONIC_BPE_TLS __declspec(thread)
#else
#  define PSIONIC_BPE_TLS _Thread_local
#endif

/* Default certified stream chunk size: 32 KiB (overridable via PSIONIC_BPE_CHUNK_BYTES). */
#define PSIONIC_BPE_DEFAULT_CHUNK_BYTES (32u << 10)
/* Per-thread scratch retention ceiling: 32 MiB (larger transient calls allocate once). */
#define PSIONIC_BPE_SCRATCH_KEEP_MAX    (32u << 20)
/* Hard single-call scratch guard: 256 MiB. */
#define PSIONIC_BPE_SCRATCH_CALL_MAX    (256u << 20)

typedef struct {
    uint8_t *buf;
    size_t   cap;
    uint64_t grow_allocs;
    uint64_t reuse_hits;
    uint64_t transient_allocs;
} PsionicBpeTlsArena;

static PSIONIC_BPE_TLS PsionicBpeTlsArena g_psionic_bpe_tls = { NULL, 0, 0, 0, 0 };

static inline void *psionic_bpe_tls_acquire(size_t need_bytes, void **out_transient) {
    *out_transient = NULL;
    if (need_bytes == 0) need_bytes = 64u;
    if (need_bytes > PSIONIC_BPE_SCRATCH_CALL_MAX) return NULL;
    if (need_bytes > PSIONIC_BPE_SCRATCH_KEEP_MAX) {
        void *tmp = malloc(need_bytes);
        if (!tmp) return NULL;
        g_psionic_bpe_tls.transient_allocs++;
        *out_transient = tmp;
        return tmp;
    }
    if (g_psionic_bpe_tls.cap >= need_bytes && g_psionic_bpe_tls.buf != NULL) {
        g_psionic_bpe_tls.reuse_hits++;
        return g_psionic_bpe_tls.buf;
    }
    /* Round up to at least 64 KiB or next power-of-two multiple so normal 32 KiB
       chunks warm the thread-local arena on the first call and never reallocate. */
    size_t new_cap = g_psionic_bpe_tls.cap ? g_psionic_bpe_tls.cap : (64u << 10);
    while (new_cap < need_bytes) {
        if (new_cap >= (PSIONIC_BPE_SCRATCH_KEEP_MAX >> 1)) {
            new_cap = PSIONIC_BPE_SCRATCH_KEEP_MAX;
            break;
        }
        new_cap <<= 1;
    }
    uint8_t *nb = (uint8_t *)realloc(g_psionic_bpe_tls.buf, new_cap);
    if (!nb) return NULL;
    g_psionic_bpe_tls.buf = nb;
    g_psionic_bpe_tls.cap = new_cap;
    g_psionic_bpe_tls.grow_allocs++;
    return nb;
}

static inline void psionic_bpe_tls_release_transient(void *transient_ptr) {
    if (transient_ptr) free(transient_ptr);
}

static inline PsionicBpeTlsArena psionic_bpe_tls_snapshot(void) {
    return g_psionic_bpe_tls;
}

static inline void psionic_bpe_tls_free_thread(void) {
    free(g_psionic_bpe_tls.buf);
    g_psionic_bpe_tls.buf = NULL;
    g_psionic_bpe_tls.cap = 0;
}

/* Resolves chunk size in bytes:
 *   - unset / empty         -> 32768 (32 KiB)
 *   - "0"                   -> 0 (unchunked reference mode)
 *   - integer >= 16         -> exact byte target (e.g. 64, 512, 4096, 32768)
 */
static inline size_t psionic_bpe_chunk_bytes(void) {
    const char *env = getenv("PSIONIC_BPE_CHUNK_BYTES");
    if (!env || env[0] == '\0') return PSIONIC_BPE_DEFAULT_CHUNK_BYTES;
    if (env[0] == '0' && env[1] == '\0') return 0;
    size_t v = 0;
    for (const char *p = env; *p != '\0'; p++) {
        if (*p < '0' || *p > '9') return PSIONIC_BPE_DEFAULT_CHUNK_BYTES;
        size_t d = (size_t)(*p - '0');
        if (v > (SIZE_MAX - d) / 10u) return PSIONIC_BPE_SCRATCH_KEEP_MAX;
        v = v * 10u + d;
    }
    return (v >= 16u) ? v : 16u;
}

/* ==========================================================================
 * Certified Stream Cut-Point Finder (C11 twin of pt_certified_cut in
 * psionic/lib/text/tokenizer.coax)
 * ========================================================================== */

static inline int psionic_bpe_is_ascii_alpha(uint8_t b) {
    return (uint8_t)((b | 0x20u) - (uint8_t)'a') < 26u;
}

static inline int psionic_bpe_is_ascii_digit(uint8_t b) {
    return (uint8_t)(b - (uint8_t)'0') < 10u;
}

static inline int psionic_bpe_no_dangling_utf8_lead(const uint8_t *s, size_t at) {
    /* Guarantees an invalid truncated UTF-8 lead byte immediately before `at - 1`
       cannot swallow `s[at - 1]` in permissive decoders; always 1 on valid UTF-8. */
    if (at >= 2u && s[at - 2u] >= 0xC0u) return 0;
    if (at >= 3u && s[at - 3u] >= 0xE0u && (s[at - 2u] & 0xC0u) == 0x80u) return 0;
    if (at >= 4u && s[at - 4u] >= 0xF0u &&
        (s[at - 3u] & 0xC0u) == 0x80u && (s[at - 2u] & 0xC0u) == 0x80u) return 0;
    return 1;
}

static inline int psionic_bpe_is_certified_cut(const uint8_t *s, size_t n, size_t at,
                                               int single_digit_mode) {
    if (at == 0 || at >= n) return 0;
    uint8_t prev = s[at - 1u];
    uint8_t curr = s[at];
    if (prev >= 0x80u) return 0;
    if (!psionic_bpe_no_dangling_utf8_lead(s, at)) return 0;

    /* 1. Post-LF cut before printable non-whitespace ASCII (excluding '/' for Tekken [\r\n/]*). */
    if (prev == '\n') {
        return (curr >= 0x21u && curr <= 0x7Eu && curr != '/') ? 1 : 0;
    }
    /* 2. ASCII digit cut: in 1-digit pre-tokenizers (Qwen4 / Tekken), any ASCII successor
          starts a fresh piece; in 3-digit pre-tokenizers (Llama4 / Harmony / DeepSeek),
          only non-digit ASCII successors end the digit run cleanly. */
    if (psionic_bpe_is_ascii_digit(prev)) {
        if (curr >= 0x80u) return 0;
        return (single_digit_mode || !psionic_bpe_is_ascii_digit(curr)) ? 1 : 0;
    }
    /* 3. ASCII word-end cut before non-alpha, non-apostrophe ASCII. */
    if (psionic_bpe_is_ascii_alpha(prev)) {
        return (curr < 0x80u && !psionic_bpe_is_ascii_alpha(curr) && curr != '\'') ? 1 : 0;
    }
    return 0;
}

static inline size_t psionic_bpe_certified_cut(const uint8_t *s, size_t n, size_t target,
                                               int single_digit_mode) {
    if (target == 0) return 0;
    if (target >= n) return n;
    for (size_t back = 0; back < target; back++) {
        size_t at = target - back;
        if (psionic_bpe_is_certified_cut(s, n, at, single_digit_mode)) return at;
    }
    for (size_t at = target + 1u; at < n; at++) {
        if (psionic_bpe_is_certified_cut(s, n, at, single_digit_mode)) return at;
    }
    return n;
}

/* ==========================================================================
 * ARM NEON + x86_64 AVX2/SSE2 Fast ASCII Pre-Tokenizer Scanners + Scalar Twins
 * ========================================================================== */

static inline const char *psionic_bpe_simd_tier_name(void) {
#if PSIONIC_BPE_HAVE_NEON
    return "neon";
#elif PSIONIC_BPE_HAVE_AVX2
    return "avx2";
#elif PSIONIC_BPE_HAVE_SSE2
    return "sse2";
#else
    return "scalar";
#endif
}

#if PSIONIC_BPE_HAVE_NEON
static inline uint64_t psionic_neon_stop_mask(uint8x16_t match) {
    uint8x16_t stop = vmvnq_u8(match);
    uint8x8_t narrow = vshrn_n_u16(vreinterpretq_u16_u8(stop), 4);
    return vget_lane_u64(vreinterpret_u64_u8(narrow), 0);
}
#endif

static inline size_t psionic_simd_scan_ascii_alpha(const uint8_t *s, size_t n,
                                                   size_t cur, int force_scalar) {
    if (!force_scalar) {
#if PSIONIC_BPE_HAVE_NEON
        const uint8x16_t v_case = vdupq_n_u8(0x20u);
        const uint8x16_t v_a    = vdupq_n_u8((uint8_t)'a');
        const uint8x16_t v_26   = vdupq_n_u8(26u);
        while (cur + 16u <= n) {
            uint8x16_t v = vld1q_u8(s + cur);
            uint8x16_t m = vcltq_u8(vsubq_u8(vorrq_u8(v, v_case), v_a), v_26);
            uint64_t stop = psionic_neon_stop_mask(m);
            if (stop != 0) return cur + ((size_t)__builtin_ctzll(stop) >> 2);
            cur += 16u;
        }
#elif PSIONIC_BPE_HAVE_AVX2
        const __m256i v_case = _mm256_set1_epi8(0x20);
        const __m256i v_off  = _mm256_set1_epi8((char)((uint8_t)'a' + 0x80u));
        const __m256i v_thr  = _mm256_set1_epi8((char)(-128 + 25));
        while (cur + 32u <= n) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(s + cur));
            __m256i sh = _mm256_sub_epi8(_mm256_or_si256(v, v_case), v_off);
            uint32_t stop = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(sh, v_thr));
            if (stop != 0) return cur + (size_t)__builtin_ctz(stop);
            cur += 32u;
        }
#elif PSIONIC_BPE_HAVE_SSE2
        const __m128i v_case = _mm_set1_epi8(0x20);
        const __m128i v_off  = _mm_set1_epi8((char)((uint8_t)'a' + 0x80u));
        const __m128i v_thr  = _mm_set1_epi8((char)(-128 + 25));
        while (cur + 16u <= n) {
            __m128i v = _mm_loadu_si128((const __m128i *)(const void *)(s + cur));
            __m128i sh = _mm_sub_epi8(_mm_or_si128(v, v_case), v_off);
            uint32_t stop = (uint32_t)_mm_movemask_epi8(_mm_cmpgt_epi8(sh, v_thr));
            if (stop != 0) return cur + (size_t)__builtin_ctz(stop);
            cur += 16u;
        }
#endif
    }
    while (cur < n && psionic_bpe_is_ascii_alpha(s[cur])) cur++;
    return cur;
}

static inline size_t psionic_simd_scan_ascii_lower(const uint8_t *s, size_t n,
                                                   size_t cur, int force_scalar) {
    if (!force_scalar) {
#if PSIONIC_BPE_HAVE_NEON
        const uint8x16_t v_a  = vdupq_n_u8((uint8_t)'a');
        const uint8x16_t v_26 = vdupq_n_u8(26u);
        while (cur + 16u <= n) {
            uint8x16_t v = vld1q_u8(s + cur);
            uint8x16_t m = vcltq_u8(vsubq_u8(v, v_a), v_26);
            uint64_t stop = psionic_neon_stop_mask(m);
            if (stop != 0) return cur + ((size_t)__builtin_ctzll(stop) >> 2);
            cur += 16u;
        }
#elif PSIONIC_BPE_HAVE_AVX2
        const __m256i v_off = _mm256_set1_epi8((char)((uint8_t)'a' + 0x80u));
        const __m256i v_thr = _mm256_set1_epi8((char)(-128 + 25));
        while (cur + 32u <= n) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(s + cur));
            uint32_t stop = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(_mm256_sub_epi8(v, v_off), v_thr));
            if (stop != 0) return cur + (size_t)__builtin_ctz(stop);
            cur += 32u;
        }
#endif
    }
    while (cur < n && (uint8_t)(s[cur] - (uint8_t)'a') < 26u) cur++;
    return cur;
}

static inline size_t psionic_simd_scan_ascii_upper(const uint8_t *s, size_t n,
                                                   size_t cur, int force_scalar) {
    if (!force_scalar) {
#if PSIONIC_BPE_HAVE_NEON
        const uint8x16_t v_a  = vdupq_n_u8((uint8_t)'A');
        const uint8x16_t v_26 = vdupq_n_u8(26u);
        while (cur + 16u <= n) {
            uint8x16_t v = vld1q_u8(s + cur);
            uint8x16_t m = vcltq_u8(vsubq_u8(v, v_a), v_26);
            uint64_t stop = psionic_neon_stop_mask(m);
            if (stop != 0) return cur + ((size_t)__builtin_ctzll(stop) >> 2);
            cur += 16u;
        }
#elif PSIONIC_BPE_HAVE_AVX2
        const __m256i v_off = _mm256_set1_epi8((char)((uint8_t)'A' + 0x80u));
        const __m256i v_thr = _mm256_set1_epi8((char)(-128 + 25));
        while (cur + 32u <= n) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(s + cur));
            uint32_t stop = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(_mm256_sub_epi8(v, v_off), v_thr));
            if (stop != 0) return cur + (size_t)__builtin_ctz(stop);
            cur += 32u;
        }
#endif
    }
    while (cur < n && (uint8_t)(s[cur] - (uint8_t)'A') < 26u) cur++;
    return cur;
}

static inline size_t psionic_simd_scan_ascii_hspace(const uint8_t *s, size_t n,
                                                    size_t cur, size_t *inout_prev_ws_end,
                                                    int force_scalar) {
    size_t start = cur;
    if (!force_scalar) {
#if PSIONIC_BPE_HAVE_NEON
        const uint8x16_t v_sp  = vdupq_n_u8((uint8_t)' ');
        const uint8x16_t v_tab = vdupq_n_u8((uint8_t)'\t');
        while (cur + 16u <= n) {
            uint8x16_t v = vld1q_u8(s + cur);
            uint8x16_t m = vorrq_u8(vceqq_u8(v, v_sp), vceqq_u8(v, v_tab));
            uint64_t stop = psionic_neon_stop_mask(m);
            if (stop != 0) {
                cur += (size_t)__builtin_ctzll(stop) >> 2;
                if (cur > start) *inout_prev_ws_end = cur - 1u;
                return cur;
            }
            cur += 16u;
        }
#elif PSIONIC_BPE_HAVE_AVX2
        const __m256i v_sp  = _mm256_set1_epi8(' ');
        const __m256i v_tab = _mm256_set1_epi8('\t');
        while (cur + 32u <= n) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(s + cur));
            __m256i m = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_sp), _mm256_cmpeq_epi8(v, v_tab));
            uint32_t stop = ~(uint32_t)_mm256_movemask_epi8(m);
            if (stop != 0) {
                cur += (size_t)__builtin_ctz(stop);
                if (cur > start) *inout_prev_ws_end = cur - 1u;
                return cur;
            }
            cur += 32u;
        }
#elif PSIONIC_BPE_HAVE_SSE2
        const __m128i v_sp  = _mm_set1_epi8(' ');
        const __m128i v_tab = _mm_set1_epi8('\t');
        while (cur + 16u <= n) {
            __m128i v = _mm_loadu_si128((const __m128i *)(const void *)(s + cur));
            __m128i m = _mm_or_si128(_mm_cmpeq_epi8(v, v_sp), _mm_cmpeq_epi8(v, v_tab));
            uint32_t stop = (~(uint32_t)_mm_movemask_epi8(m)) & 0xFFFFu;
            if (stop != 0) {
                cur += (size_t)__builtin_ctz(stop);
                if (cur > start) *inout_prev_ws_end = cur - 1u;
                return cur;
            }
            cur += 16u;
        }
#endif
    }
    while (cur < n && (s[cur] == ' ' || s[cur] == '\t')) cur++;
    if (cur > start) *inout_prev_ws_end = cur - 1u;
    return cur;
}

static inline int psionic_bpe_is_ascii_punct(uint8_t b) {
    return ((uint8_t)(b - 0x21u) < 94u) && !psionic_bpe_is_ascii_alpha(b) && !psionic_bpe_is_ascii_digit(b);
}

static inline size_t psionic_simd_scan_ascii_punct(const uint8_t *s, size_t n,
                                                   size_t cur, int force_scalar) {
    if (!force_scalar) {
#if PSIONIC_BPE_HAVE_NEON
        const uint8x16_t v_21   = vdupq_n_u8(0x21u);
        const uint8x16_t v_94   = vdupq_n_u8(94u);
        const uint8x16_t v_case = vdupq_n_u8(0x20u);
        const uint8x16_t v_a    = vdupq_n_u8((uint8_t)'a');
        const uint8x16_t v_26   = vdupq_n_u8(26u);
        const uint8x16_t v_0    = vdupq_n_u8((uint8_t)'0');
        const uint8x16_t v_10   = vdupq_n_u8(10u);
        while (cur + 16u <= n) {
            uint8x16_t v = vld1q_u8(s + cur);
            uint8x16_t pr = vcltq_u8(vsubq_u8(v, v_21), v_94);
            uint8x16_t al = vcltq_u8(vsubq_u8(vorrq_u8(v, v_case), v_a), v_26);
            uint8x16_t dg = vcltq_u8(vsubq_u8(v, v_0), v_10);
            uint8x16_t m  = vbicq_u8(pr, vorrq_u8(al, dg));
            uint64_t stop = psionic_neon_stop_mask(m);
            if (stop != 0) return cur + ((size_t)__builtin_ctzll(stop) >> 2);
            cur += 16u;
        }
#elif PSIONIC_BPE_HAVE_AVX2
        const __m256i v_pr_off = _mm256_set1_epi8((char)(0x21u + 0x80u));
        const __m256i v_pr_thr = _mm256_set1_epi8((char)(-128 + 93));
        const __m256i v_case   = _mm256_set1_epi8(0x20);
        const __m256i v_a_off  = _mm256_set1_epi8((char)((uint8_t)'a' + 0x80u));
        const __m256i v_a_thr  = _mm256_set1_epi8((char)(-128 + 25));
        const __m256i v_0_off  = _mm256_set1_epi8((char)((uint8_t)'0' + 0x80u));
        const __m256i v_0_thr  = _mm256_set1_epi8((char)(-128 + 9));
        while (cur + 32u <= n) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(s + cur));
            __m256i not_pr = _mm256_cmpgt_epi8(_mm256_sub_epi8(v, v_pr_off), v_pr_thr);
            __m256i not_al = _mm256_cmpgt_epi8(_mm256_sub_epi8(_mm256_or_si256(v, v_case), v_a_off), v_a_thr);
            __m256i not_dg = _mm256_cmpgt_epi8(_mm256_sub_epi8(v, v_0_off), v_0_thr);
            /* Stop where not_pr OR is_al (!not_al) OR is_dg (!not_dg) == not_pr | ~(not_al & not_dg). */
            uint32_t pr_stop = (uint32_t)_mm256_movemask_epi8(not_pr);
            uint32_t non_alnum = (uint32_t)_mm256_movemask_epi8(_mm256_and_si256(not_al, not_dg));
            uint32_t stop = pr_stop | (~non_alnum);
            if (stop != 0) return cur + (size_t)__builtin_ctz(stop);
            cur += 32u;
        }
#endif
    }
    while (cur < n && psionic_bpe_is_ascii_punct(s[cur])) cur++;
    return cur;
}

/* ==========================================================================
 * Reusable Min-Heap + Zero-Alloc Scratch ByteLevel BPE & Tekken Chunker
 * ========================================================================== */

typedef struct {
    int32_t rank;
    int32_t pos;
} PsionicBpeHeapNode;

static inline int psionic_bpe_heap_less(PsionicBpeHeapNode a, PsionicBpeHeapNode b) {
    return (a.rank < b.rank) || (a.rank == b.rank && a.pos < b.pos);
}

static inline void psionic_bpe_heap_push(PsionicBpeHeapNode *h, size_t *sz, int32_t rank, int32_t pos) {
    size_t i = (*sz)++;
    PsionicBpeHeapNode node = { rank, pos };
    while (i > 0) {
        size_t p = (i - 1u) >> 1;
        if (!psionic_bpe_heap_less(node, h[p])) break;
        h[i] = h[p];
        i = p;
    }
    h[i] = node;
}

static inline PsionicBpeHeapNode psionic_bpe_heap_pop(PsionicBpeHeapNode *h, size_t *sz) {
    PsionicBpeHeapNode top = h[0];
    size_t n = --(*sz);
    if (n > 0) {
        PsionicBpeHeapNode last = h[n];
        size_t i = 0;
        for (;;) {
            size_t l = (i << 1) + 1u;
            size_t r = l + 1u;
            if (l >= n) break;
            size_t best = (r < n && psionic_bpe_heap_less(h[r], h[l])) ? r : l;
            if (!psionic_bpe_heap_less(h[best], last)) break;
            h[i] = h[best];
            i = best;
        }
        h[i] = last;
    }
    return top;
}

typedef int32_t (*PsionicBpeLookupFn)(const void *ctx, const char *key, size_t len);

static inline int32_t psionic_bytelevel_pair_rank(const void *ctx, PsionicBpeLookupFn merge_fn,
                                                  const char *raw, const uint32_t *byte_off,
                                                  int32_t L, const int32_t *next, int32_t left,
                                                  char *kbuf) {
    int32_t right = next[left];
    if (right >= L) return INT32_MAX;
    int32_t after = next[right];
    size_t o0 = byte_off[left];
    size_t o1 = byte_off[right];
    size_t o2 = byte_off[after];
    size_t l0 = o1 - o0;
    size_t l1 = o2 - o1;
    memcpy(kbuf, raw + o0, l0);
    kbuf[l0] = '\x01';
    memcpy(kbuf + l0 + 1u, raw + o1, l1);
    int32_t r = merge_fn(ctx, kbuf, l0 + 1u + l1);
    return (r >= 0) ? r : INT32_MAX;
}

/* Zero-alloc (after thread-local warmup) O(n log n) min-heap ByteLevel BPE piece encoder. */
static inline int psionic_bytelevel_encode_piece(
    const void *ctx,
    PsionicBpeLookupFn vocab_fn,
    PsionicBpeLookupFn merge_fn,
    const char byte_utf8[256][4],
    const uint8_t byte_utf8_len[256],
    const char *bytes,
    size_t n,
    int32_t *out,
    int cap
) {
    if (n == 0) return 0;
    if (n > (size_t)(INT32_MAX / 8)) return -1;

    char               stack_raw[512];
    char               stack_key[516];
    uint32_t           stack_boff[129];
    int32_t            stack_next[129];
    int32_t            stack_prev[129];
    int32_t            stack_rank[129];
    uint8_t            stack_dead[129];
    PsionicBpeHeapNode stack_heap[384];

    char               *raw      = stack_raw;
    char               *kbuf     = stack_key;
    uint32_t           *byte_off = stack_boff;
    int32_t            *next     = stack_next;
    int32_t            *prev     = stack_prev;
    int32_t            *cur_rank = stack_rank;
    uint8_t            *dead     = stack_dead;
    PsionicBpeHeapNode *heap     = stack_heap;
    void               *trans    = NULL;

    if (n > 128u) {
        size_t raw_cap = n * 2u + 8u;
        size_t key_cap = raw_cap + 4u;
        size_t heap_cnt = 3u * n;
        size_t need = heap_cnt * sizeof(PsionicBpeHeapNode) +
                      (n + 1u) * (sizeof(uint32_t) + 3u * sizeof(int32_t) + sizeof(uint8_t)) +
                      raw_cap + key_cap + 64u;
        uint8_t *scr = (uint8_t *)psionic_bpe_tls_acquire(need, &trans);
        if (!scr) return -1;
        heap     = (PsionicBpeHeapNode *)(void *)scr; scr += heap_cnt * sizeof(PsionicBpeHeapNode);
        byte_off = (uint32_t *)(void *)scr;           scr += (n + 1u) * sizeof(uint32_t);
        next     = (int32_t *)(void *)scr;            scr += (n + 1u) * sizeof(int32_t);
        prev     = (int32_t *)(void *)scr;            scr += (n + 1u) * sizeof(int32_t);
        cur_rank = (int32_t *)(void *)scr;            scr += (n + 1u) * sizeof(int32_t);
        dead     = scr;                               scr += (n + 1u);
        raw      = (char *)scr;                       scr += raw_cap;
        kbuf     = (char *)scr;
    }

    int32_t L = (int32_t)n;
    uint32_t pos = 0;
    for (int32_t i = 0; i < L; i++) {
        uint8_t b = (uint8_t)bytes[i];
        uint8_t bl = byte_utf8_len[b];
        byte_off[i] = pos;
        memcpy(raw + pos, byte_utf8[b], bl);
        pos += bl;
        next[i] = i + 1;
        prev[i] = i - 1;
        dead[i] = 0;
    }
    byte_off[L] = pos;
    next[L] = L;

    /* Fast whole-piece vocabulary check (handles single-token words with 0 heap pushes!). */
    if (L == 1) {
        int32_t id = vocab_fn(ctx, raw, pos);
        if (id < 0) id = 0;
        if (0 < cap) out[0] = id;
        psionic_bpe_tls_release_transient(trans);
        return 1;
    }

    size_t hsz = 0;
    for (int32_t i = 0; i < L - 1; i++) {
        int32_t r = psionic_bytelevel_pair_rank(ctx, merge_fn, raw, byte_off, L, next, i, kbuf);
        cur_rank[i] = r;
        if (r < INT32_MAX) psionic_bpe_heap_push(heap, &hsz, r, i);
    }
    cur_rank[L - 1] = INT32_MAX;

    while (hsz > 0) {
        PsionicBpeHeapNode top = psionic_bpe_heap_pop(heap, &hsz);
        int32_t left = top.pos;
        if (dead[left] || cur_rank[left] != top.rank) continue;
        int32_t right = next[left];
        if (right >= L || dead[right]) continue;

        dead[right] = 1;
        int32_t after = next[right];
        next[left] = after;
        if (after < L) prev[after] = left;

        int32_t nr = psionic_bytelevel_pair_rank(ctx, merge_fn, raw, byte_off, L, next, left, kbuf);
        cur_rank[left] = nr;
        if (nr < INT32_MAX) psionic_bpe_heap_push(heap, &hsz, nr, left);

        int32_t p = prev[left];
        if (p >= 0) {
            int32_t pr = psionic_bytelevel_pair_rank(ctx, merge_fn, raw, byte_off, L, next, p, kbuf);
            cur_rank[p] = pr;
            if (pr < INT32_MAX) psionic_bpe_heap_push(heap, &hsz, pr, p);
        }
    }

    int written = 0;
    int32_t cur = 0;
    while (cur < L) {
        int32_t end = next[cur];
        size_t o0 = byte_off[cur];
        size_t o1 = byte_off[end];
        int32_t id = vocab_fn(ctx, raw + o0, o1 - o0);
        if (id < 0) id = 0;
        if (written < cap) out[written] = id;
        written++;
        cur = end;
    }

    psionic_bpe_tls_release_transient(trans);
    return written;
}

/* ==========================================================================
 * Tekken 7-Branch Pre-Tokenizer + Certified 32 KiB Stream Chunker
 * ========================================================================== */

static inline size_t psionic_tekken_decode_cp(const char *s, size_t len, size_t pos, uint32_t *out_cp) {
    unsigned char b0 = (unsigned char)s[pos];
    if (b0 < 0x80u) { *out_cp = b0; return 1u; }
    if ((b0 & 0xe0u) == 0xc0u && pos + 1u < len) {
        *out_cp = ((uint32_t)(b0 & 0x1fu) << 6) | ((uint32_t)((unsigned char)s[pos + 1u] & 0x3fu));
        return 2u;
    }
    if ((b0 & 0xf0u) == 0xe0u && pos + 2u < len) {
        *out_cp = ((uint32_t)(b0 & 0x0fu) << 12) |
                  ((uint32_t)((unsigned char)s[pos + 1u] & 0x3fu) << 6) |
                  ((uint32_t)((unsigned char)s[pos + 2u] & 0x3fu));
        return 3u;
    }
    if ((b0 & 0xf8u) == 0xf0u && pos + 3u < len) {
        *out_cp = ((uint32_t)(b0 & 0x07u) << 18) |
                  ((uint32_t)((unsigned char)s[pos + 1u] & 0x3fu) << 12) |
                  ((uint32_t)((unsigned char)s[pos + 2u] & 0x3fu) << 6) |
                  ((uint32_t)((unsigned char)s[pos + 3u] & 0x3fu));
        return 4u;
    }
    *out_cp = b0;
    return 1u;
}

static inline int psionic_tekken_is_nl(uint32_t cp) { return cp == '\r' || cp == '\n'; }
static inline int psionic_tekken_is_ws(uint32_t cp) {
    if (cp < 0x80u) return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f';
    return cp == 0x00a0u || cp == 0x1680u || (cp >= 0x2000u && cp <= 0x200au) ||
           cp == 0x2028u || cp == 0x2029u || cp == 0x202fu || cp == 0x205fu || cp == 0x3000u;
}
static inline int psionic_tekken_is_digit(uint32_t cp) {
    if (cp < 0x80u) return cp >= '0' && cp <= '9';
    return (cp >= 0x0660u && cp <= 0x0669u) || (cp >= 0x06f0u && cp <= 0x06f9u) ||
           (cp >= 0xff10u && cp <= 0xff19u);
}
static inline int psionic_tekken_is_upper_or_other(uint32_t cp) {
    if (cp < 0x80u) return cp >= 'A' && cp <= 'Z';
    if ((cp >= 0x00c0u && cp <= 0x00d6u) || (cp >= 0x00d8u && cp <= 0x00deu)) return 1;
    if (cp >= 0x00dfu && cp <= 0x00ffu) return 0;
    if (psionic_tekken_is_ws(cp) || psionic_tekken_is_digit(cp)) return 0;
    if ((cp >= 0x00a1u && cp <= 0x00bfu) || (cp >= 0x2000u && cp <= 0x206fu) ||
        (cp >= 0x2190u && cp <= 0x27bfu) || (cp >= 0x3000u && cp <= 0x303fu) ||
        (cp >= 0x1f000u)) return 0;
    return 1;
}
static inline int psionic_tekken_is_lower_or_other(uint32_t cp) {
    if (cp < 0x80u) return cp >= 'a' && cp <= 'z';
    if ((cp >= 0x00c0u && cp <= 0x00d6u) || (cp >= 0x00d8u && cp <= 0x00deu)) return 0;
    if ((cp >= 0x00dfu && cp <= 0x00f6u) || (cp >= 0x00f8u && cp <= 0x00ffu)) return 1;
    if (psionic_tekken_is_ws(cp) || psionic_tekken_is_digit(cp)) return 0;
    if ((cp >= 0x00a1u && cp <= 0x00bfu) || (cp >= 0x2000u && cp <= 0x206fu) ||
        (cp >= 0x2190u && cp <= 0x27bfu) || (cp >= 0x3000u && cp <= 0x303fu) ||
        (cp >= 0x1f000u)) return 0;
    return 1;
}
static inline int psionic_tekken_is_letter(uint32_t cp) {
    return psionic_tekken_is_upper_or_other(cp) || psionic_tekken_is_lower_or_other(cp);
}

static inline size_t psionic_tekken_next_piece(const char *text, size_t len, size_t start,
                                               int force_scalar) {
    const uint8_t *u = (const uint8_t *)text;
    uint32_t cp0 = 0;
    size_t step0 = psionic_tekken_decode_cp(text, len, start, &cp0);

    /* Branch 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+ */
    {
        size_t p = start;
        if (!psionic_tekken_is_nl(cp0) && !psionic_tekken_is_letter(cp0) && !psionic_tekken_is_digit(cp0)) {
            p += step0;
        }
        size_t q = psionic_simd_scan_ascii_upper(u, len, p, force_scalar);
        size_t last_l_end = 0;
        while (q < len) {
            uint32_t cp = 0;
            size_t st = psionic_tekken_decode_cp(text, len, q, &cp);
            if (!psionic_tekken_is_upper_or_other(cp)) break;
            if (psionic_tekken_is_lower_or_other(cp)) last_l_end = q + st;
            q += st;
            q = psionic_simd_scan_ascii_upper(u, len, q, force_scalar);
        }
        size_t l_start = q;
        q = psionic_simd_scan_ascii_lower(u, len, q, force_scalar);
        while (q < len) {
            uint32_t cp = 0;
            size_t st = psionic_tekken_decode_cp(text, len, q, &cp);
            if (!psionic_tekken_is_lower_or_other(cp)) break;
            q += st;
            q = psionic_simd_scan_ascii_lower(u, len, q, force_scalar);
        }
        if (q > l_start) return q;
        if (last_l_end > p) return last_l_end;
    }

    /* Branch 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]* */
    {
        size_t p = start;
        if (!psionic_tekken_is_nl(cp0) && !psionic_tekken_is_letter(cp0) && !psionic_tekken_is_digit(cp0)) {
            p += step0;
        }
        size_t q = psionic_simd_scan_ascii_upper(u, len, p, force_scalar);
        while (q < len) {
            uint32_t cp = 0;
            size_t st = psionic_tekken_decode_cp(text, len, q, &cp);
            if (!psionic_tekken_is_upper_or_other(cp)) break;
            q += st;
            q = psionic_simd_scan_ascii_upper(u, len, q, force_scalar);
        }
        if (q > p) {
            q = psionic_simd_scan_ascii_lower(u, len, q, force_scalar);
            while (q < len) {
                uint32_t cp = 0;
                size_t st = psionic_tekken_decode_cp(text, len, q, &cp);
                if (!psionic_tekken_is_lower_or_other(cp)) break;
                q += st;
                q = psionic_simd_scan_ascii_lower(u, len, q, force_scalar);
            }
            return q;
        }
    }

    /* Branch 3: \p{N} */
    if (psionic_tekken_is_digit(cp0)) return start + step0;

    /* Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]* */
    {
        size_t p = (cp0 == ' ') ? (start + step0) : start;
        size_t q = psionic_simd_scan_ascii_punct(u, len, p, force_scalar);
        while (q < len) {
            uint32_t cp = 0;
            size_t st = psionic_tekken_decode_cp(text, len, q, &cp);
            if (psionic_tekken_is_ws(cp) || psionic_tekken_is_letter(cp) || psionic_tekken_is_digit(cp)) break;
            q += st;
            q = psionic_simd_scan_ascii_punct(u, len, q, force_scalar);
        }
        if (q > p) {
            while (q < len && (text[q] == '\r' || text[q] == '\n' || text[q] == '/')) q++;
            return q;
        }
    }

    /* Branch 5: \s*[\r\n]+ | Branch 6: \s+(?!\S) | Branch 7: \s+ */
    if (psionic_tekken_is_ws(cp0)) {
        size_t last_nl_end = psionic_tekken_is_nl(cp0) ? (start + step0) : 0;
        size_t prev_ws_start = 0;
        size_t q = psionic_simd_scan_ascii_hspace(u, len, start + step0, &prev_ws_start, force_scalar);
        while (q < len) {
            uint32_t cp = 0;
            size_t st = psionic_tekken_decode_cp(text, len, q, &cp);
            if (!psionic_tekken_is_ws(cp)) break;
            prev_ws_start = q;
            q += st;
            if (psionic_tekken_is_nl(cp)) last_nl_end = q;
            q = psionic_simd_scan_ascii_hspace(u, len, q, &prev_ws_start, force_scalar);
        }
        if (last_nl_end > start) return last_nl_end;
        if (q == len) return q;
        if (prev_ws_start > start) return prev_ws_start;
        return q;
    }

    return start + step0;
}

static inline int psionic_tekken_encode_span(
    const void *ctx,
    PsionicBpeLookupFn vocab_fn,
    PsionicBpeLookupFn merge_fn,
    const char byte_utf8[256][4],
    const uint8_t byte_utf8_len[256],
    const char *text,
    size_t len,
    size_t max_piece_bytes,
    int force_scalar,
    int32_t *out,
    int cap
) {
    int total = 0;
    size_t i = 0;
    while (i < len) {
        size_t next = psionic_tekken_next_piece(text, len, i, force_scalar);
        if (next <= i) next = i + 1u;
        size_t seg_pos = i;
        while (seg_pos < next) {
            size_t seg_end = next;
            if (max_piece_bytes > 0 && seg_end - seg_pos > max_piece_bytes) {
                seg_end = seg_pos + max_piece_bytes;
                while (seg_end > seg_pos + 1u && ((unsigned char)text[seg_end] & 0xC0u) == 0x80u) {
                    seg_end--;
                }
            }
            int rem_cap = (cap > total) ? (cap - total) : 0;
            int w = psionic_bytelevel_encode_piece(ctx, vocab_fn, merge_fn,
                                                   byte_utf8, byte_utf8_len,
                                                   text + seg_pos, seg_end - seg_pos,
                                                   out ? (out + total) : NULL, rem_cap);
            if (w < 0) return -1;
            total += w;
            if (out && total > cap) return -1;
            seg_pos = seg_end;
        }
        i = next;
    }
    return total;
}

static inline int psionic_tekken_encode_chunked(
    const void *ctx,
    PsionicBpeLookupFn vocab_fn,
    PsionicBpeLookupFn merge_fn,
    const char byte_utf8[256][4],
    const uint8_t byte_utf8_len[256],
    const char *text,
    size_t len,
    size_t max_piece_bytes,
    int force_scalar,
    int32_t *out,
    int cap
) {
    size_t chunk_bytes = psionic_bpe_chunk_bytes();
    if (chunk_bytes == 0 || len <= chunk_bytes) {
        return psionic_tekken_encode_span(ctx, vocab_fn, merge_fn,
                                          byte_utf8, byte_utf8_len,
                                          text, len, max_piece_bytes, force_scalar, out, cap);
    }
    int total = 0;
    size_t pos = 0;
    const uint8_t *u = (const uint8_t *)text;
    while (pos < len) {
        size_t rem = len - pos;
        size_t cut = (rem <= chunk_bytes)
                   ? rem
                   : psionic_bpe_certified_cut(u + pos, rem, chunk_bytes, 1);
        int rem_cap = (cap > total) ? (cap - total) : 0;
        int w = psionic_tekken_encode_span(ctx, vocab_fn, merge_fn,
                                           byte_utf8, byte_utf8_len,
                                           text + pos, cut, max_piece_bytes, force_scalar,
                                           out ? (out + total) : NULL, rem_cap);
        if (w < 0) return -1;
        total += w;
        if (out && total > cap) return -1;
        pos += cut;
    }
    return total;
}

#endif /* PSIONIC_BPE_STREAM_CHUNK_H */
