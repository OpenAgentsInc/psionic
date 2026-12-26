/* Shared Q4C1 ragged-width 16-channel-tiled MoE cartridge loader, SHA-256 + SHA256SUMS verifier,
   #authority admission wrapper, and dropped_route_mass statistics helper (`psionic#1310`).
   Included by both `qwen4-cuda.c` and `qwen4-metal.c`; holds zero GPU-backend-specific state. */
#ifndef PSIONIC_QWEN4_CARTRIDGE_H
#define PSIONIC_QWEN4_CARTRIDGE_H

#include "qwen4-engine.h"
#include "qwen4-coax-bundle.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dirent.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define Q4C1_HAVE_X86_SHANI 1
#else
#define Q4C1_HAVE_X86_SHANI 0
#endif

#define Q4C1_DROP_CAP_PREFILL 2048
#define Q4C1_DROP_CAP_DECODE  64
#define Q4C1_DROP_STRIDE      (Q4C1_DROP_CAP_PREFILL + Q4C1_DROP_CAP_DECODE)

/* ---- Portable + Hardware-Accelerated SHA-256 ---- */

#ifndef __APPLE__
static const uint32_t g_q4c1_sha256_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static inline uint32_t q4c1_rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

static void q4c1_sha256_blocks_scalar(uint32_t st[8], const uint8_t *data, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; b++) {
        const uint8_t *blk = data + b * 64u;
        uint32_t w[64];
        for (int i = 0; i < 16; i++) {
            w[i] = ((uint32_t)blk[i * 4 + 0] << 24) |
                   ((uint32_t)blk[i * 4 + 1] << 16) |
                   ((uint32_t)blk[i * 4 + 2] << 8)  |
                   ((uint32_t)blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = q4c1_rotr32(w[i - 15], 7) ^ q4c1_rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = q4c1_rotr32(w[i - 2], 17) ^ q4c1_rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = st[0], bb = st[1], c = st[2], d = st[3];
        uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
        for (int i = 0; i < 64; i++) {
            uint32_t S1 = q4c1_rotr32(e, 6) ^ q4c1_rotr32(e, 11) ^ q4c1_rotr32(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + g_q4c1_sha256_k[i] + w[i];
            uint32_t S0 = q4c1_rotr32(a, 2) ^ q4c1_rotr32(a, 13) ^ q4c1_rotr32(a, 22);
            uint32_t maj = (a & bb) ^ (a & c) ^ (bb & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = bb; bb = a; a = t1 + t2;
        }
        st[0] += a; st[1] += bb; st[2] += c; st[3] += d;
        st[4] += e; st[5] += f;  st[6] += g; st[7] += h;
    }
}

#if Q4C1_HAVE_X86_SHANI
__attribute__((target("sha,sse4.1,ssse3")))
static void q4c1_sha256_blocks_shani(uint32_t st[8], const uint8_t *data, size_t n_blocks) {
    const __m128i shuf_mask = _mm_set_epi64x(0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL);
    __m128i tmp = _mm_loadu_si128((const __m128i *)&st[0]);
    __m128i state1 = _mm_loadu_si128((const __m128i *)&st[4]);
    tmp = _mm_shuffle_epi32(tmp, 0xB1);
    state1 = _mm_shuffle_epi32(state1, 0x1B);
    __m128i state0 = _mm_alignr_epi8(tmp, state1, 8);
    state1 = _mm_blend_epi16(state1, tmp, 0xF0);

    for (size_t b = 0; b < n_blocks; b++) {
        const __m128i *blk = (const __m128i *)(data + b * 64u);
        __m128i abef_save = state0;
        __m128i cdgh_save = state1;

        __m128i msg0 = _mm_shuffle_epi8(_mm_loadu_si128(blk + 0), shuf_mask);
        __m128i msg1 = _mm_shuffle_epi8(_mm_loadu_si128(blk + 1), shuf_mask);
        __m128i msg2 = _mm_shuffle_epi8(_mm_loadu_si128(blk + 2), shuf_mask);
        __m128i msg3 = _mm_shuffle_epi8(_mm_loadu_si128(blk + 3), shuf_mask);
        __m128i msg;

#define Q4C1_RND4(m0, m3, m1, k0, k1, k2, k3, do_msg2, do_msg1) do { \
            msg = _mm_add_epi32(m0, _mm_set_epi32((int)(k3), (int)(k2), (int)(k1), (int)(k0))); \
            state1 = _mm_sha256rnds2_epu32(state1, state0, msg); \
            msg = _mm_shuffle_epi32(msg, 0x0E); \
            state0 = _mm_sha256rnds2_epu32(state0, state1, msg); \
            if (do_msg2) { \
                tmp = _mm_alignr_epi8(m0, m3, 4); \
                m1 = _mm_add_epi32(m1, tmp); \
                m1 = _mm_sha256msg2_epu32(m1, m0); \
            } \
            if (do_msg1) { \
                m3 = _mm_sha256msg1_epu32(m3, m0); \
            } \
        } while (0)

        Q4C1_RND4(msg0, msg3, msg1, 0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0, 0);
        Q4C1_RND4(msg1, msg0, msg2, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0, 1);
        Q4C1_RND4(msg2, msg1, msg3, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0, 1);
        Q4C1_RND4(msg3, msg2, msg0, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 1, 1);
        Q4C1_RND4(msg0, msg3, msg1, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 1, 1);
        Q4C1_RND4(msg1, msg0, msg2, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 1, 1);
        Q4C1_RND4(msg2, msg1, msg3, 0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 1, 1);
        Q4C1_RND4(msg3, msg2, msg0, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u, 1, 1);
        Q4C1_RND4(msg0, msg3, msg1, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 1, 1);
        Q4C1_RND4(msg1, msg0, msg2, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 1, 1);
        Q4C1_RND4(msg2, msg1, msg3, 0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 1, 1);
        Q4C1_RND4(msg3, msg2, msg0, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u, 1, 1);
        Q4C1_RND4(msg0, msg3, msg1, 0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 1, 1);
        Q4C1_RND4(msg1, msg0, msg2, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u, 1, 0);
        Q4C1_RND4(msg2, msg1, msg3, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 1, 0);
        Q4C1_RND4(msg3, msg2, msg0, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u, 0, 0);
#undef Q4C1_RND4

        state0 = _mm_add_epi32(state0, abef_save);
        state1 = _mm_add_epi32(state1, cdgh_save);
    }

    tmp = _mm_shuffle_epi32(state0, 0x1B);
    state1 = _mm_shuffle_epi32(state1, 0xB1);
    _mm_storeu_si128((__m128i *)&st[0], _mm_blend_epi16(tmp, state1, 0xF0));
    _mm_storeu_si128((__m128i *)&st[4], _mm_alignr_epi8(state1, tmp, 8));
}
#endif
#endif /* !__APPLE__ */

static void q4c1_sha256_bytes(const void *data, size_t len, uint8_t out32[32]) {
#ifdef __APPLE__
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    const uint8_t *p = (const uint8_t *)data;
    size_t rem = len;
    while (rem > 0) {
        size_t chunk = rem > (1ULL << 30) ? (1ULL << 30) : rem;
        CC_SHA256_Update(&ctx, p, (CC_LONG)chunk);
        p += chunk;
        rem -= chunk;
    }
    CC_SHA256_Final(out32, &ctx);
#else
    uint32_t st[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    const uint8_t *p = (const uint8_t *)data;
    size_t n_blocks = len / 64u;
    if (n_blocks > 0) {
#if Q4C1_HAVE_X86_SHANI
        if (__builtin_cpu_supports("sha") && __builtin_cpu_supports("sse4.1") && __builtin_cpu_supports("ssse3")) {
            q4c1_sha256_blocks_shani(st, p, n_blocks);
        } else
#endif
        {
            q4c1_sha256_blocks_scalar(st, p, n_blocks);
        }
    }
    uint8_t tail[128];
    memset(tail, 0, sizeof(tail));
    size_t rem = len - n_blocks * 64u;
    if (rem > 0) memcpy(tail, p + n_blocks * 64u, rem);
    tail[rem] = 0x80u;
    size_t tail_blocks = (rem >= 56u) ? 2u : 1u;
    uint64_t bits = (uint64_t)len * 8ULL;
    size_t len_off = tail_blocks * 64u - 8u;
    for (int i = 0; i < 8; i++) {
        tail[len_off + (size_t)i] = (uint8_t)(bits >> (56 - i * 8));
    }
    q4c1_sha256_blocks_scalar(st, tail, tail_blocks);
    for (int i = 0; i < 8; i++) {
        out32[i * 4 + 0] = (uint8_t)(st[i] >> 24);
        out32[i * 4 + 1] = (uint8_t)(st[i] >> 16);
        out32[i * 4 + 2] = (uint8_t)(st[i] >> 8);
        out32[i * 4 + 3] = (uint8_t)(st[i]);
    }
#endif
}

static int q4c1_hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int q4c1_parse_hex32(const char *hex, size_t len, uint8_t out32[32]) {
    if (!hex || len != 64u) return -1;
    for (size_t i = 0; i < 32u; i++) {
        int hi = q4c1_hex_nibble(hex[i * 2u]);
        int lo = q4c1_hex_nibble(hex[i * 2u + 1u]);
        if (hi < 0 || lo < 0) return -1;
        out32[i] = (uint8_t)((hi << 4) | lo);
    }
    return 0;
}

/* ---- In-RAM Verified File Receipt Cache (invalidated on any size/ino/mtime change) ---- */

#ifndef _WIN32
typedef struct {
    int      valid;
    dev_t    dev;
    ino_t    ino;
    int64_t  size;
    int64_t  mtime_sec;
    int64_t  mtime_nsec;
    uint8_t  sha256[32];
} Q4C1VerifiedCacheSlot;

static Q4C1VerifiedCacheSlot g_q4c1_vcache[16];
static int                   g_q4c1_vcache_cursor = 0;
static pthread_mutex_t       g_q4c1_vcache_mu = PTHREAD_MUTEX_INITIALIZER;

static void q4c1_stat_mtime(const struct stat *st, int64_t *sec, int64_t *nsec) {
    *sec = (int64_t)st->st_mtime;
#if defined(__APPLE__) && (!defined(_POSIX_C_SOURCE) || defined(_DARWIN_C_SOURCE))
    *nsec = (int64_t)st->st_mtimespec.tv_nsec;
#elif defined(__APPLE__)
    *nsec = 0;
#else
    *nsec = (int64_t)st->st_mtim.tv_nsec;
#endif
}
#endif

static void q4c1_sha256_mmap_verified(const void *map, size_t len,
#ifndef _WIN32
                                      const struct stat *st,
#else
                                      const void *st,
#endif
                                      uint8_t out32[32]) {
#ifndef _WIN32
    const char *force_env = getenv("QWEN4_Q4C1_FORCE_REHASH");
    int force = (force_env && force_env[0] && atoi(force_env) != 0) ? 1 : 0;
    int64_t msec = 0, mnsec = 0;
    if (st && !force) {
        q4c1_stat_mtime(st, &msec, &mnsec);
        pthread_mutex_lock(&g_q4c1_vcache_mu);
        for (int i = 0; i < 16; i++) {
            const Q4C1VerifiedCacheSlot *sl = &g_q4c1_vcache[i];
            if (sl->valid && sl->dev == st->st_dev && sl->ino == st->st_ino &&
                sl->size == (int64_t)len && sl->mtime_sec == msec && sl->mtime_nsec == mnsec) {
                memcpy(out32, sl->sha256, 32u);
                pthread_mutex_unlock(&g_q4c1_vcache_mu);
                return;
            }
        }
        pthread_mutex_unlock(&g_q4c1_vcache_mu);
    }
    q4c1_sha256_bytes(map, len, out32);
    if (st) {
        pthread_mutex_lock(&g_q4c1_vcache_mu);
        Q4C1VerifiedCacheSlot *sl = &g_q4c1_vcache[g_q4c1_vcache_cursor];
        g_q4c1_vcache_cursor = (g_q4c1_vcache_cursor + 1) & 15;
        sl->valid = 1;
        sl->dev = st->st_dev;
        sl->ino = st->st_ino;
        sl->size = (int64_t)len;
        sl->mtime_sec = msec;
        sl->mtime_nsec = mnsec;
        memcpy(sl->sha256, out32, 32u);
        pthread_mutex_unlock(&g_q4c1_vcache_mu);
    }
#else
    (void)st;
    q4c1_sha256_bytes(map, len, out32);
#endif
}

#ifndef _WIN32
typedef struct {
    char shard_path[1152];
} Q4C1PrewarmEntry;

static void *q4c1_prewarm_worker(void *arg) {
    const Q4C1PrewarmEntry *ent = (const Q4C1PrewarmEntry *)arg;
    int fd = open(ent->shard_path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) == 0 && st.st_size >= 128) {
        void *mp = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mp != MAP_FAILED) {
#if defined(MADV_SEQUENTIAL)
            (void)madvise(mp, (size_t)st.st_size, MADV_SEQUENTIAL);
#endif
#if defined(MADV_WILLNEED)
            (void)madvise(mp, (size_t)st.st_size, MADV_WILLNEED);
#endif
            uint8_t digest[32];
            q4c1_sha256_mmap_verified(mp, (size_t)st.st_size, &st, digest);
            munmap(mp, (size_t)st.st_size);
        }
    }
    close(fd);
    return NULL;
}
#endif

static inline void q4c1_prewarm_cartridge_dir(const char *cartridge_dir) {
#ifndef _WIN32
    if (!cartridge_dir || !cartridge_dir[0]) return;
    DIR *dp = opendir(cartridge_dir);
    if (!dp) return;
    Q4C1PrewarmEntry entries[16];
    int n_ent = 0;
    struct dirent *de = NULL;
    while (n_ent < 16 && (de = readdir(dp)) != NULL) {
        if (de->d_name[0] == '.') continue;
        char cand[1152];
        snprintf(cand, sizeof(cand), "%s/%s/cartridge.q4c1", cartridge_dir, de->d_name);
        struct stat st;
        if (stat(cand, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 128) {
            snprintf(entries[n_ent].shard_path, sizeof(entries[n_ent].shard_path), "%s", cand);
            n_ent++;
        }
    }
    closedir(dp);
    for (int i = 0; i < n_ent; i += 8) {
        int batch = (n_ent - i > 8) ? 8 : (n_ent - i);
        pthread_t ths[8];
        int spawned[8] = {0};
        for (int b = 0; b < batch; b++) {
            if (pthread_create(&ths[b], NULL, q4c1_prewarm_worker, &entries[i + b]) == 0) {
                spawned[b] = 1;
            } else {
                q4c1_prewarm_worker(&entries[i + b]);
            }
        }
        for (int b = 0; b < batch; b++) {
            if (spawned[b]) pthread_join(ths[b], NULL);
        }
    }
#else
    (void)cartridge_dir;
#endif
}

/* ---- Minimal Manifest JSON & SHA256SUMS Readers ---- */

static const char *q4c1_json_find_key(const char *js, const char *end, const char *key) {
    size_t klen = strlen(key);
    const char *p = js;
    while (p < end) {
        const char *q = (const char *)memchr(p, '"', (size_t)(end - p));
        if (!q || q + klen + 2 >= end) return NULL;
        if (memcmp(q + 1, key, klen) == 0 && q[1 + klen] == '"') {
            const char *c = q + 2 + klen;
            while (c < end && isspace((unsigned char)*c)) c++;
            if (c < end && *c == ':') {
                c++;
                while (c < end && isspace((unsigned char)*c)) c++;
                return c;
            }
        }
        p = q + 1;
    }
    return NULL;
}

static int q4c1_json_get_str(const char *js, const char *end, const char *key, char *out, size_t cap) {
    if (!out || cap == 0) return -1;
    out[0] = '\0';
    const char *v = q4c1_json_find_key(js, end, key);
    if (!v || v >= end || *v != '"') return -1;
    v++;
    size_t w = 0;
    while (v < end && *v != '"') {
        char c = *v++;
        if (c == '\\' && v < end) c = *v++;
        if (w + 1 < cap) out[w++] = c;
    }
    if (v >= end || *v != '"') return -1;
    out[w] = '\0';
    return 0;
}

static int q4c1_json_get_double(const char *js, const char *end, const char *key, double *out) {
    const char *v = q4c1_json_find_key(js, end, key);
    if (!v || v >= end) return -1;
    char *ep = NULL;
    double d = strtod(v, &ep);
    if (!ep || ep == v) return -1;
    *out = d;
    return 0;
}

static int q4c1_json_get_bool(const char *js, const char *end, const char *key, int *out) {
    const char *v = q4c1_json_find_key(js, end, key);
    if (!v || v >= end) return -1;
    if (end - v >= 4 && memcmp(v, "true", 4) == 0)  { *out = 1; return 0; }
    if (end - v >= 5 && memcmp(v, "false", 5) == 0) { *out = 0; return 0; }
    return -1;
}

static int q4c1_read_small_file(const char *path, size_t max_bytes, uint8_t **out_buf, size_t *out_len) {
    *out_buf = NULL;
    *out_len = 0;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    long sz = ftell(fp);
    if (sz <= 0 || (size_t)sz > max_bytes || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return -1; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); return -1; }
    if (fread(buf, 1, (size_t)sz, fp) != (size_t)sz) { free(buf); fclose(fp); return -1; }
    fclose(fp);
    buf[sz] = 0;
    *out_buf = buf;
    *out_len = (size_t)sz;
    return 0;
}

static int q4c1_sha256sums_lookup(const char *sums, size_t sums_len, const char *filename, uint8_t out32[32]) {
    size_t flen = strlen(filename);
    const char *p = sums;
    const char *end = sums + sums_len;
    while (p < end) {
        const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        const char *le = nl ? nl : end;
        while (le > p && (le[-1] == '\r' || le[-1] == ' ' || le[-1] == '\t')) le--;
        while (p < le && (*p == ' ' || *p == '\t')) p++;
        if (le - p >= (ptrdiff_t)(64u + 1u + flen)) {
            uint8_t cand[32];
            if (q4c1_parse_hex32(p, 64u, cand) == 0) {
                const char * q = p + 64u;
                if (*q == ' ' || *q == '\t') {
                    while (q < le && (*q == ' ' || *q == '\t' || *q == '*')) q++;
                    if (q + 2 <= le && q[0] == '.' && q[1] == '/') q += 2;
                    if ((size_t)(le - q) == flen && memcmp(q, filename, flen) == 0) {
                        memcpy(out32, cand, 32u);
                        return 0;
                    }
                }
            }
        }
        p = nl ? (nl + 1) : end;
    }
    return -1;
}

static int q4c1_safe_basename(const char *name) {
    if (!name || !name[0] || name[0] == '.') return 0;
    if (strstr(name, "..") != NULL) return 0;
    for (const char *p = name; *p; p++) {
        if (*p == '/' || *p == '\\') return 0;
    }
    return 1;
}

static const char *q4c1_admit_status_str(coax_t_Q4C1AdmitStatus st) {
    switch (st) {
        case COAX_Q4C1AdmitStatus_ok:              return "ok";
        case COAX_Q4C1AdmitStatus_bad_magic:       return "bad_magic";
        case COAX_Q4C1AdmitStatus_bad_version:     return "bad_version";
        case COAX_Q4C1AdmitStatus_bad_hparams:     return "bad_hparams";
        case COAX_Q4C1AdmitStatus_bad_quant:       return "bad_quant";
        case COAX_Q4C1AdmitStatus_bad_tile:        return "bad_tile";
        case COAX_Q4C1AdmitStatus_bad_pad_ratio:   return "bad_pad_ratio";
        case COAX_Q4C1AdmitStatus_bad_density:     return "bad_density (unstructured zeros forbidden)";
        case COAX_Q4C1AdmitStatus_bad_structure:   return "bad_structure (PLE disabled, DN_out compressed, or philosophy G_pull)";
        case COAX_Q4C1AdmitStatus_bad_parent_hash: return "bad_parent_hash (parent GGUF digest mismatch)";
        case COAX_Q4C1AdmitStatus_bad_shard_hash:  return "bad_shard_hash (SHA256SUMS / shard digest mismatch)";
        case COAX_Q4C1AdmitStatus_bad_byte_size:   return "bad_byte_size";
        default:                                   return "unknown_status";
    }
}

/* ---- Loaded & #authority-Admitted Q4C1 Cartridge View ---- */

typedef struct {
    const uint8_t *map;
    size_t         map_bytes;
#ifdef _WIN32
    HANDLE         win_file;
    HANDLE         win_map;
#else
    int            fd;
#endif
    char           cartridge_id[128];
    char           dir_path[1024];
    char           shard_path[1024];
    char           profile_name[32];
    uint32_t       quant_type;
    int64_t        row_bytes;
    int64_t        n_layers;
    int64_t        n_embd;
    int64_t        n_experts;
    int64_t        n_experts_used;
    int64_t        logical_channels;
    int64_t        padded_channels;
    int64_t        data_offset;
    int64_t        routed_bytes;
    int            has_shared_down_delta;
    int64_t        shared_delta_offset;
    int64_t        shared_delta_bytes;

    /* Per-layer 0-based CSR tables + global slot start in [0..padded_channels) */
    int32_t        offsets[QWEN4_MAX_LAYERS][256];
    int32_t        widths[QWEN4_MAX_LAYERS][256];
    int64_t        layer_slot_start[QWEN4_MAX_LAYERS];
    int64_t        layer_padded_slots[QWEN4_MAX_LAYERS];
    int32_t        layer_max_width[QWEN4_MAX_LAYERS];
} Q4C1LoadedCartridge;

static void q4c1_loaded_cartridge_close(Q4C1LoadedCartridge *c) {
    if (!c) return;
#ifdef _WIN32
    if (c->map) UnmapViewOfFile(c->map);
    if (c->win_map) CloseHandle(c->win_map);
    if (c->win_file && c->win_file != INVALID_HANDLE_VALUE) CloseHandle(c->win_file);
#else
    if (c->map && c->map_bytes > 0) munmap((void *)c->map, c->map_bytes);
    if (c->fd >= 0) close(c->fd);
#endif
    memset(c, 0, sizeof(*c));
#ifndef _WIN32
    c->fd = -1;
#endif
}

static coax_t_Qwen4Hparams q4c1_make_coax_hparams(const Qwen4GGUFHParams *hp) {
    static const int64_t k_ple_mult[4] = { 23703573157769LL, 20109073645365LL, 8052911324071LL, 0LL };
    static const int64_t k_ple_off[16] = {
        0LL, 10000019LL, 20000098LL, 30000201LL, 40000322LL, 50000461LL, 60000602LL, 70000771LL,
        80000960LL, 90001183LL, 100001412LL, 110001659LL, 120001912LL, 130002173LL, 140002444LL, 150002747LL
    };
    static const int64_t k_ple_voc[16] = {
        10000019LL, 10000079LL, 10000103LL, 10000121LL, 10000139LL, 10000141LL, 10000169LL, 10000189LL,
        10000223LL, 10000229LL, 10000247LL, 10000253LL, 10000261LL, 10000271LL, 10000303LL, 10000339LL
    };
    coax_t_Qwen4Hparams out;
    memset(&out, 0, sizeof(out));
    out.n_layer                  = 40;
    out.n_layer_nextn            = 0;
    out.context_length           = 1048576;
    out.n_embd                   = 2048;
    out.n_vocab                  = 248320;
    out.n_head                   = 16;
    out.n_head_kv                = 2;
    out.key_length               = 256;
    out.value_length             = 256;
    out.rope_dim                 = 64;
    out.rope_sections.e[0]       = 11;
    out.rope_sections.e[1]       = 11;
    out.rope_sections.e[2]       = 10;
    out.rope_sections.e[3]       = 0;
    out.n_expert                 = 256;
    out.n_expert_used            = 8;
    out.n_ff_exp                 = 512;
    out.n_ff_shexp               = 512;
    out.ssm_conv_kernel          = 4;
    out.ssm_state_size           = 128;
    out.ssm_group_count          = 16;
    out.ssm_dt_rank              = 32;
    out.ssm_inner_size           = 4096;
    out.hc_count                 = 4;
    out.hc_lowrank               = 256;
    out.indexer_head_count       = 4;
    out.indexer_key_length       = 128;
    out.indexer_top_k            = 2048;
    out.full_attention_interval  = 4;
    for (int i = 0; i < 40; i++) {
        out.is_recurrent.e[i]    = ((i % 4) != 3);
        out.compress_ratios.e[i] = ((i % 4) == 3) ? 4 : 0;
    }
    out.n_ple                    = 1;
    out.ple_layer                = 1;
    out.ple_ngram_size           = 3;
    out.ple_heads_per_ngram      = 8;
    out.ple_conv_kernel          = 4;
    out.ple_head_dim             = 128;
    out.ple_eos_token_id         = 248044;
    out.ple_image_token_id       = 248056;
    out.ple_multipliers_len      = 3;
    out.ple_offsets_len          = 16;
    out.ple_vocabs_len           = 16;
    for (int i = 0; i < 4; i++) out.ple_layer_multipliers.e[i] = k_ple_mult[i];
    for (int i = 0; i < 16; i++) {
        out.ple_head_offsets.e[i]     = k_ple_off[i];
        out.ple_head_vocab_sizes.e[i] = k_ple_voc[i];
    }
    out.ple_rows                 = 160003584LL;
    if (!hp) return out;
    out.n_layer        = hp->n_layer;
    out.n_embd         = hp->n_embd;
    out.n_vocab        = hp->n_vocab;
    out.n_expert       = hp->n_expert;
    out.n_expert_used  = hp->n_expert_used;
    out.n_ff_exp       = hp->n_ff_exp;
    out.n_ff_shexp     = hp->n_ff_shexp;
    out.hc_count       = hp->hc_count;
    out.n_ple          = hp->n_ple;
    return out;
}

static int q4c1_open_and_admit(const char *cartridge_path,
                               const char *cartridge_id_opt,
                               const Qwen4GGUF *gguf,
                               Q4C1LoadedCartridge *out,
                               char *err, size_t err_bytes) {
    if (err && err_bytes > 0) err[0] = '\0';
    if (!out || !cartridge_path || !cartridge_path[0] || !gguf) {
        if (err && err_bytes > 0) snprintf(err, err_bytes, "missing cartridge_path or GGUF session");
        return -1;
    }
    memset(out, 0, sizeof(*out));
#ifndef _WIN32
    out->fd = -1;
#endif

    /* 1. Resolve directory + manifest path + SHA256SUMS path */
    char dir[1024] = {0};
    char manifest_path[1152] = {0};
    char manifest_base[128] = "cartridge_manifest.json";
    struct stat st_in;
    if (stat(cartridge_path, &st_in) != 0) {
        if (err && err_bytes > 0) snprintf(err, err_bytes, "cannot stat cartridge path '%s': %s", cartridge_path, strerror(errno));
        return -1;
    }
    if (S_ISDIR(st_in.st_mode)) {
        snprintf(dir, sizeof(dir), "%s", cartridge_path);
        size_t dl = strlen(dir);
        while (dl > 1 && (dir[dl - 1] == '/' || dir[dl - 1] == '\\')) dir[--dl] = '\0';
        snprintf(manifest_path, sizeof(manifest_path), "%s/cartridge_manifest.json", dir);
    } else {
        const char *sl = strrchr(cartridge_path, '/');
#ifdef _WIN32
        const char *bsl = strrchr(cartridge_path, '\\');
        if (bsl && (!sl || bsl > sl)) sl = bsl;
#endif
        if (sl) {
            size_t dlen = (size_t)(sl - cartridge_path);
            if (dlen == 0) dlen = 1;
            if (dlen >= sizeof(dir)) dlen = sizeof(dir) - 1;
            memcpy(dir, cartridge_path, dlen);
            dir[dlen] = '\0';
            const char *base = sl + 1;
            size_t bl = strlen(base);
            if (bl >= 5 && strcmp(base + bl - 5, ".json") == 0) {
                snprintf(manifest_base, sizeof(manifest_base), "%s", base);
                snprintf(manifest_path, sizeof(manifest_path), "%s", cartridge_path);
            } else {
                snprintf(manifest_path, sizeof(manifest_path), "%s/cartridge_manifest.json", dir);
            }
        } else {
            snprintf(dir, sizeof(dir), ".");
            snprintf(manifest_path, sizeof(manifest_path), "cartridge_manifest.json");
        }
    }

    char sums_path[1152] = {0};
    snprintf(sums_path, sizeof(sums_path), "%s/SHA256SUMS", dir);

    uint8_t *man_buf = NULL, *sums_buf = NULL;
    size_t man_len = 0, sums_len = 0;
    if (q4c1_read_small_file(manifest_path, 1024u * 1024u, &man_buf, &man_len) != 0) {
        if (err && err_bytes > 0) snprintf(err, err_bytes, "missing or unreadable '%s'", manifest_path);
        return -1;
    }
    if (q4c1_read_small_file(sums_path, 1024u * 1024u, &sums_buf, &sums_len) != 0) {
        free(man_buf);
        if (err && err_bytes > 0) snprintf(err, err_bytes, "missing or unreadable '%s'", sums_path);
        return -1;
    }

    const char *js = (const char *)man_buf;
    const char *jend = js + man_len;
    char schema[96] = {0}, cid[128] = {0}, prof[32] = {0}, parent_hex[80] = {0};
    char shard_file[256] = {0}, shard_hex[80] = {0}, gpull_dom[96] = {0};
    double dens_gu = 0.0, dens_dn = 0.0;
    int ple_en = 0, dn_out_comp = 0;

    if (q4c1_json_get_str(js, jend, "schema", schema, sizeof(schema)) != 0 ||
        strcmp(schema, "openagents.psionic.q4c1-cartridge.v1") != 0) {
        free(man_buf); free(sums_buf);
        if (err && err_bytes > 0) snprintf(err, err_bytes, "invalid manifest schema '%s' (expected openagents.psionic.q4c1-cartridge.v1)", schema);
        return -1;
    }
    (void)q4c1_json_get_str(js, jend, "cartridge_id", cid, sizeof(cid));
    if (q4c1_json_get_str(js, jend, "profile", prof, sizeof(prof)) != 0 ||
        q4c1_json_get_str(js, jend, "parent_gguf_sha256", parent_hex, sizeof(parent_hex)) != 0 ||
        q4c1_json_get_str(js, jend, "shard_file", shard_file, sizeof(shard_file)) != 0 ||
        q4c1_json_get_str(js, jend, "shard_sha256", shard_hex, sizeof(shard_hex)) != 0 ||
        q4c1_json_get_double(js, jend, "density_gu", &dens_gu) != 0 ||
        q4c1_json_get_double(js, jend, "density_dn", &dens_dn) != 0 ||
        q4c1_json_get_bool(js, jend, "ple_enabled", &ple_en) != 0 ||
        q4c1_json_get_bool(js, jend, "dn_out_compressed", &dn_out_comp) != 0 ||
        q4c1_json_get_str(js, jend, "gpull_domain", gpull_dom, sizeof(gpull_dom)) != 0) {
        free(man_buf); free(sums_buf);
        if (err && err_bytes > 0) snprintf(err, err_bytes, "incomplete required fields in '%s'", manifest_path);
        return -1;
    }
    if (!q4c1_safe_basename(shard_file)) {
        free(man_buf); free(sums_buf);
        if (err && err_bytes > 0) snprintf(err, err_bytes, "unsafe shard_file '%s' in manifest", shard_file);
        return -1;
    }

    int64_t prof_code = -1;
    if (strcmp(prof, "6b_specialist") == 0) prof_code = 1;
    else if (strcmp(prof, "probe_0p5") == 0) prof_code = 2;
    else if (strcmp(prof, "custom") == 0) prof_code = 3;

    int is_philo = (!gpull_dom[0] ||
                    strcmp(gpull_dom, "philosophy") == 0 ||
                    strcmp(gpull_dom, "hardcoded_philosophy") == 0 ||
                    strcmp(gpull_dom, "cale_philo") == 0) ? 1 : 0;

    uint8_t man_sha_actual[32], man_sha_sums[32], sums_shard_sha[32];
    q4c1_sha256_bytes(man_buf, man_len, man_sha_actual);
    if (q4c1_sha256sums_lookup((const char *)sums_buf, sums_len, manifest_base, man_sha_sums) != 0 ||
        memcmp(man_sha_actual, man_sha_sums, 32u) != 0) {
        free(man_buf); free(sums_buf);
        if (err && err_bytes > 0) snprintf(err, err_bytes, "SHA256SUMS verification failed for '%s'", manifest_base);
        return -1;
    }
    if (q4c1_sha256sums_lookup((const char *)sums_buf, sums_len, shard_file, sums_shard_sha) != 0) {
        free(man_buf); free(sums_buf);
        if (err && err_bytes > 0) snprintf(err, err_bytes, "SHA256SUMS missing entry for shard '%s'", shard_file);
        return -1;
    }

    coax_t_Q4C1ManifestSpec spec;
    memset(&spec, 0, sizeof(spec));
    spec.profile                  = prof_code;
    spec.density_gu_milli         = (int64_t)llround(dens_gu * 1000.0);
    spec.density_dn_milli         = (int64_t)llround(dens_dn * 1000.0);
    spec.ple_enabled              = ple_en ? true : false;
    spec.dn_out_compressed        = dn_out_comp ? true : false;
    spec.gpull_is_hardcoded_philo = is_philo ? true : false;

    if (q4c1_parse_hex32(parent_hex, strlen(parent_hex), spec.parent_sha256.e) != 0 ||
        q4c1_parse_hex32(shard_hex, strlen(shard_hex), spec.shard_sha256.e) != 0 ||
        memcmp(spec.shard_sha256.e, sums_shard_sha, 32u) != 0) {
        free(man_buf); free(sums_buf);
        if (err && err_bytes > 0) snprintf(err, err_bytes, "manifest shard_sha256 does not match SHA256SUMS");
        return -1;
    }
    free(man_buf);
    free(sums_buf);

    /* 2. Compute expected parent GGUF header SHA-256 directly from mapped base GGUF */
    if (gguf->n_shards > 0 && gguf->shards[0].map && gguf->shards[0].data_offset > 0 &&
        gguf->shards[0].data_offset <= gguf->shards[0].file_size) {
        q4c1_sha256_bytes(gguf->shards[0].map, (size_t)gguf->shards[0].data_offset, spec.expected_parent_sha256.e);
    }

    /* 3. Open & mmap shard file */
    snprintf(out->dir_path, sizeof(out->dir_path), "%s", dir);
    snprintf(out->shard_path, sizeof(out->shard_path), "%s/%s", dir, shard_file);
    snprintf(out->profile_name, sizeof(out->profile_name), "%s", prof);
    if (cartridge_id_opt && cartridge_id_opt[0]) {
        snprintf(out->cartridge_id, sizeof(out->cartridge_id), "%s", cartridge_id_opt);
    } else if (cid[0]) {
        snprintf(out->cartridge_id, sizeof(out->cartridge_id), "%s", cid);
    } else {
        const char *sl = strrchr(dir, '/');
        snprintf(out->cartridge_id, sizeof(out->cartridge_id), "%s", sl ? (sl + 1) : dir);
    }

#ifdef _WIN32
    out->win_file = CreateFileA(out->shard_path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (out->win_file == INVALID_HANDLE_VALUE) {
        if (err && err_bytes > 0) snprintf(err, err_bytes, "cannot open '%s'", out->shard_path);
        q4c1_loaded_cartridge_close(out);
        return -1;
    }
    LARGE_INTEGER fsz;
    if (!GetFileSizeEx(out->win_file, &fsz) || fsz.QuadPart < 128) {
        if (err && err_bytes > 0) snprintf(err, err_bytes, "invalid shard file size '%s'", out->shard_path);
        q4c1_loaded_cartridge_close(out);
        return -1;
    }
    out->map_bytes = (size_t)fsz.QuadPart;
    out->win_map = CreateFileMappingA(out->win_file, NULL, PAGE_READONLY, 0, 0, NULL);
    out->map = out->win_map ? (const uint8_t *)MapViewOfFile(out->win_map, FILE_MAP_READ, 0, 0, 0) : NULL;
    if (!out->map) {
        if (err && err_bytes > 0) snprintf(err, err_bytes, "MapViewOfFile failed on '%s'", out->shard_path);
        q4c1_loaded_cartridge_close(out);
        return -1;
    }
    q4c1_sha256_mmap_verified(out->map, out->map_bytes, NULL, spec.computed_shard_sha256.e);
#else
    out->fd = open(out->shard_path, O_RDONLY);
    struct stat st_sh;
    if (out->fd < 0 || fstat(out->fd, &st_sh) != 0 || st_sh.st_size < 128) {
        if (err && err_bytes > 0) snprintf(err, err_bytes, "cannot open/stat shard '%s': %s", out->shard_path, strerror(errno));
        q4c1_loaded_cartridge_close(out);
        return -1;
    }
    out->map_bytes = (size_t)st_sh.st_size;
    void *mp = mmap(NULL, out->map_bytes, PROT_READ, MAP_PRIVATE, out->fd, 0);
    if (mp == MAP_FAILED) {
        if (err && err_bytes > 0) snprintf(err, err_bytes, "mmap failed on '%s': %s", out->shard_path, strerror(errno));
        q4c1_loaded_cartridge_close(out);
        return -1;
    }
    out->map = (const uint8_t *)mp;
#if defined(MADV_SEQUENTIAL)
    (void)madvise(mp, out->map_bytes, MADV_SEQUENTIAL);
#endif
#if defined(MADV_WILLNEED)
    (void)madvise(mp, out->map_bytes, MADV_WILLNEED);
#endif
    q4c1_sha256_mmap_verified(out->map, out->map_bytes, &st_sh, spec.computed_shard_sha256.e);
#endif

    spec.actual_file_bytes = (int64_t)out->map_bytes;

    /* 4. Run #authority header + manifest + SHA-256 + pad_ratio + structure admission */
    coax_rv_u8 hdr_rv = { out->map, 64 };
    coax_t_Qwen4Hparams coax_hp = q4c1_make_coax_hparams(&gguf->hp);
    coax_t_Q4C1AdmitStatus ast = q4c1_admit_cartridge(hdr_rv, coax_hp, spec);
    if (ast != COAX_Q4C1AdmitStatus_ok) {
        if (err && err_bytes > 0) {
            snprintf(err, err_bytes, "Q4C1 #authority admission refused '%s': %s",
                     out->cartridge_id, q4c1_admit_status_str(ast));
        }
        q4c1_loaded_cartridge_close(out);
        return -1;
    }

    coax_t_Q4C1Header hdr;
    memset(&hdr, 0, sizeof(hdr));
    coax_v_t_Q4C1Header hv = { &hdr, 1 };
    if (q4c1_decode_header(hdr_rv, hv) != COAX_Q4C1AdmitStatus_ok) {
        if (err && err_bytes > 0) snprintf(err, err_bytes, "Q4C1 header decode failed");
        q4c1_loaded_cartridge_close(out);
        return -1;
    }

    out->quant_type            = (uint32_t)hdr.quant_type;
    out->row_bytes             = (int64_t)qwen4_type_row_bytes((uint32_t)hdr.quant_type, (uint64_t)hdr.n_embd);
    out->n_layers              = hdr.n_layers;
    out->n_embd                = hdr.n_embd;
    out->n_experts             = hdr.n_experts;
    out->n_experts_used        = hdr.n_experts_used;
    out->logical_channels      = hdr.logical_channels;
    out->padded_channels       = hdr.padded_channels;
    out->data_offset           = q4c1_data_offset(hdr.n_layers, hdr.n_experts);
    out->routed_bytes          = hdr.padded_channels * 3LL * out->row_bytes;
    out->has_shared_down_delta = hdr.has_shared_down_delta ? 1 : 0;
    out->shared_delta_offset   = out->data_offset + out->routed_bytes;
    out->shared_delta_bytes    = out->has_shared_down_delta ? (hdr.n_layers * gguf->hp.n_ff_shexp * hdr.n_embd * 2LL) : 0LL;

    if (out->row_bytes <= 0 || out->n_experts > 256 || out->n_layers > QWEN4_MAX_LAYERS) {
        if (err && err_bytes > 0) snprintf(err, err_bytes, "unsupported Q4C1 geometry");
        q4c1_loaded_cartridge_close(out);
        return -1;
    }

    /* 5. Parse & #authority-validate every layer's 16-channel-tiled CSR directory */
    int64_t cum_padded = 0;
    int64_t cum_logical = 0;
    const uint8_t *dir_ptr = out->map + 64u;
    for (int64_t il = 0; il < out->n_layers; il++) {
        int64_t offs64[256];
        int64_t wids64[256];
        int64_t l_pad = 0;
        int32_t max_w = 16;
        for (int64_t e = 0; e < out->n_experts; e++) {
            const uint8_t *ep = dir_ptr + (size_t)((il * out->n_experts + e) * 8LL);
            uint32_t o_u = (uint32_t)ep[0] | ((uint32_t)ep[1] << 8) | ((uint32_t)ep[2] << 16) | ((uint32_t)ep[3] << 24);
            uint32_t w_u = (uint32_t)ep[4] | ((uint32_t)ep[5] << 8) | ((uint32_t)ep[6] << 16) | ((uint32_t)ep[7] << 24);
            out->offsets[il][e] = (int32_t)o_u;
            out->widths[il][e]  = (int32_t)w_u;
            offs64[e] = (int64_t)o_u;
            wids64[e] = (int64_t)w_u;
            int64_t pw = q4c1_tile_pad_width((int64_t)w_u);
            if (pw < 0) {
                if (err && err_bytes > 0) snprintf(err, err_bytes, "invalid width at layer %lld expert %lld", (long long)il, (long long)e);
                q4c1_loaded_cartridge_close(out);
                return -1;
            }
            l_pad += pw;
            cum_logical += (int64_t)w_u;
            if ((int32_t)w_u > max_w) max_w = (int32_t)w_u;
        }
        int64_t n_ff_ex = (gguf->hp.n_ff_exp_arr[il] > 0) ? gguf->hp.n_ff_exp_arr[il] : gguf->hp.n_ff_exp;
        /* Allow neuron-algebra / OBS wide experts up to max(n_ff_ex, max_w) <= 16384 while enforcing 16-tile alignment */
        int64_t cap_ff = (max_w > (int32_t)n_ff_ex) ? (int64_t)max_w : n_ff_ex;
        coax_t_Q4MoeShape ms = {
            out->n_embd, cap_ff, gguf->hp.n_ff_shexp,
            out->n_experts, out->n_experts_used,
            gguf->hp.has_expert_weights_scale ? gguf->hp.expert_weights_scale : 1.0f
        };
        coax_rv_s64 rv_o = { offs64, out->n_experts };
        coax_rv_s64 rv_w = { wids64, out->n_experts };
        if (!q4c1_ragged_table_valid(ms, rv_o, rv_w, l_pad)) {
            if (err && err_bytes > 0) {
                snprintf(err, err_bytes, "Q4C1 #authority q4c1_ragged_table_valid refused layer %lld", (long long)il);
            }
            q4c1_loaded_cartridge_close(out);
            return -1;
        }
        out->layer_slot_start[il]   = cum_padded;
        out->layer_padded_slots[il] = l_pad;
        out->layer_max_width[il]    = ((max_w + 15) / 16) * 16;
        cum_padded += l_pad;
    }

    if (cum_padded != out->padded_channels || cum_logical != out->logical_channels) {
        if (err && err_bytes > 0) {
            snprintf(err, err_bytes, "Q4C1 directory channel totals (%lld logical / %lld padded) mismatch header (%lld / %lld)",
                     (long long)cum_logical, (long long)cum_padded,
                     (long long)out->logical_channels, (long long)out->padded_channels);
        }
        q4c1_loaded_cartridge_close(out);
        return -1;
    }

    return 0;
}

/* ---- Deterministic `dropped_route_mass` Summary ---- */

static int q4c1_cmp_f32_asc(const void *a, const void *b) {
    float fa = *(const float *)a;
    float fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

static inline void q4c1_compute_dropped_stats(const float *h_drop,
                                       int n_layers,
                                       int stride,
                                       int prefill_cols,
                                       int decode_cols,
                                       Qwen4DroppedRouteTelemetry *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!h_drop || n_layers <= 0 || stride <= 0) return;
    out->active = 1;
    out->prefill_tokens = prefill_cols;
    out->early_think_tokens = decode_cols;

    int total_cols = prefill_cols + decode_cols;
    if (total_cols <= 0) return;

    float max_layer_mean = 0.0f;
    for (int il = 0; il < n_layers; il++) {
        const float *row = h_drop + (size_t)il * (size_t)stride;
        double lsum = 0.0;
        for (int c = 0; c < prefill_cols; c++) lsum += (double)row[c];
        for (int c = 0; c < decode_cols; c++)  lsum += (double)row[Q4C1_DROP_CAP_PREFILL + c];
        float lmean = (float)(lsum / (double)total_cols);
        if (lmean > max_layer_mean) max_layer_mean = lmean;
    }
    out->max_layer = max_layer_mean;

    if (prefill_cols > 0) {
        float *tok_means = (float *)malloc((size_t)prefill_cols * sizeof(float));
        double psum = 0.0;
        for (int c = 0; c < prefill_cols; c++) {
            double tsum = 0.0;
            for (int il = 0; il < n_layers; il++) {
                tsum += (double)h_drop[(size_t)il * (size_t)stride + (size_t)c];
            }
            float tm = (float)(tsum / (double)n_layers);
            if (tok_means) tok_means[c] = tm;
            psum += (double)tm;
        }
        out->prefill_mean = (float)(psum / (double)prefill_cols);
        if (tok_means) {
            qsort(tok_means, (size_t)prefill_cols, sizeof(float), q4c1_cmp_f32_asc);
            int idx95 = (int)((95LL * (int64_t)(prefill_cols - 1) + 99LL) / 100LL);
            if (idx95 < 0) idx95 = 0;
            if (idx95 >= prefill_cols) idx95 = prefill_cols - 1;
            out->prefill_p95 = tok_means[idx95];
            free(tok_means);
        } else {
            out->prefill_p95 = out->prefill_mean;
        }
    }

    if (decode_cols > 0) {
        double dsum = 0.0;
        for (int c = 0; c < decode_cols; c++) {
            double tsum = 0.0;
            for (int il = 0; il < n_layers; il++) {
                tsum += (double)h_drop[(size_t)il * (size_t)stride + (size_t)(Q4C1_DROP_CAP_PREFILL + c)];
            }
            dsum += tsum / (double)n_layers;
        }
        out->early_think_mean = (float)(dsum / (double)decode_cols);
    } else {
        out->early_think_mean = out->prefill_mean;
    }
}

#endif /* PSIONIC_QWEN4_CARTRIDGE_H */
