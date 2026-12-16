/* Firm reason: 5 (zero-Python mmap safetensors + Maya-S binary checkpoint loader for DeepSeek-V4.1-Flash-1214 on Confidential GPU and Metal; all math and #authority admission live in psionic/lib/deepseek/) */
#ifndef PSIONIC_DEEPSEEK_V41_CUDA_LOADER_H
#define PSIONIC_DEEPSEEK_V41_CUDA_LOADER_H

#include "deepseek-engine.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DS_MAYA_HEADER_MAGIC "PSMAYA12"
#define DS_MAYA_TRUNK_MAGIC  "PSTRUNK1"

typedef struct {
    uint8_t magic[8];           /* "PSMAYA12" */
    uint32_t version;           /* 1 */
    uint32_t layers;            /* 40 */
    uint32_t dim;               /* 5120 */
    uint32_t vocab;             /* 129280 */
    uint32_t inter;             /* 2304 */
    uint32_t n_experts;         /* 384 */
    uint32_t top_k;             /* 6 */
    uint32_t dspark_layers;     /* 3 */
    int32_t embed_qtype;        /* DS_QT_Q8_0 */
    int32_t head_qtype;         /* DS_QT_Q8_0 */
    int32_t dense_qtype;        /* DS_QT_Q8_0 */
    int32_t engram_qtype;       /* DS_QT_Q6_K */
    int32_t layer_qtype_gu[40];
    int32_t layer_qtype_dn[40];
    uint64_t layer_expert_stride[40];
    uint64_t layer_w3_off[40];
    uint64_t layer_w2_off[40];
    uint64_t engram_rows[2];
    uint16_t initial_heat[40][384];
    uint64_t source_merkle_root[4];
} DsMayaDiskHeader;

typedef struct {
    char name[96];
    int32_t qtype;
    int32_t reserved;
    uint64_t w_off;
    uint64_t w_bytes;
    uint64_t s_off;
    uint64_t s_bytes;
} DsMayaTrunkEntry;

typedef struct {
    uint8_t magic[8];           /* "PSTRUNK1" */
    uint32_t version;           /* 1 */
    uint32_t n_entries;
} DsMayaTrunkFileHeader;

typedef struct {
    int fd;
    uint8_t *base;
    size_t size;
    size_t data_base_off;
    int is_engram_nvme;
} DsMmapFile;

typedef struct {
    char name[112];
    int dtype; /* DS_QT_* or -1 for raw U8/I8 */
    int ndim;
    int64_t shape[4];
    int shard_idx;
    size_t byte_off;
    size_t byte_len;
} DsStTensorRef;

typedef struct {
    int is_maya;
    DsModelConfig cfg;
    DsModelWeights weights;
    uint64_t model_merkle_root[4];
    char model_merkle_hex[65];

    DsMmapFile shards[96];
    int n_shards;

    DsStTensorRef *tensors;
    int n_tensors;
    int cap_tensors;

    DsMayaDiskHeader maya_hdr;
    const DsMayaTrunkEntry *maya_entries;
    int n_maya_entries;
    const uint8_t *maya_trunk_base;
    size_t maya_trunk_size;

    uint32_t *engram_token_map;
    uint8_t *packed_experts_w[DS_MAX_LAYERS];
    size_t packed_experts_w_len[DS_MAX_LAYERS];
    uint8_t *packed_experts_sc[DS_MAX_LAYERS];
    size_t packed_experts_sc_len[DS_MAX_LAYERS];

    uint8_t *packed_dspark_w[DS_DSPARK_LAYERS];
    size_t packed_dspark_w_len[DS_DSPARK_LAYERS];
    uint8_t *packed_dspark_sc[DS_DSPARK_LAYERS];
    size_t packed_dspark_sc_len[DS_DSPARK_LAYERS];
} DsLoadedCheckpoint;

/* ---- Minimal FIPS-180-4 SHA-256 for deterministic Merkle root binding ---- */

typedef struct {
    uint32_t h[8];
    uint8_t block[64];
    size_t block_len;
    uint64_t total_bits;
} DsSha256Ctx;

static inline uint32_t ds_rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

static void ds_sha256_compress(uint32_t h[8], const uint8_t blk[64]) {
    static const uint32_t k[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t w[64];
    uint32_t a, b, c, d, e, f, g, hh;
    int i;
    for (i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[i * 4] << 24) | ((uint32_t)blk[i * 4 + 1] << 16) |
               ((uint32_t)blk[i * 4 + 2] << 8) | (uint32_t)blk[i * 4 + 3];
    }
    for (i = 16; i < 64; i++) {
        uint32_t s0 = ds_rotr32(w[i - 15], 7) ^ ds_rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = ds_rotr32(w[i - 2], 17) ^ ds_rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    a = h[0]; b = h[1]; c = h[2]; d = h[3];
    e = h[4]; f = h[5]; g = h[6]; hh = h[7];
    for (i = 0; i < 64; i++) {
        uint32_t s1 = ds_rotr32(e, 6) ^ ds_rotr32(e, 11) ^ ds_rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = hh + s1 + ch + k[i] + w[i];
        uint32_t s0 = ds_rotr32(a, 2) ^ ds_rotr32(a, 13) ^ ds_rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;
        hh = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

static void ds_sha256_init(DsSha256Ctx *ctx) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->h[0] = 0x6a09e667u; ctx->h[1] = 0xbb67ae85u;
    ctx->h[2] = 0x3c6ef372u; ctx->h[3] = 0xa54ff53au;
    ctx->h[4] = 0x510e527fu; ctx->h[5] = 0x9b05688cu;
    ctx->h[6] = 0x1f83d9abu; ctx->h[7] = 0x5be0cd19u;
}

static void ds_sha256_update(DsSha256Ctx *ctx, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    ctx->total_bits += (uint64_t)len * 8u;
    while (len > 0) {
        size_t take = 64u - ctx->block_len;
        if (take > len) take = len;
        memcpy(ctx->block + ctx->block_len, p, take);
        ctx->block_len += take;
        p += take;
        len -= take;
        if (ctx->block_len == 64u) {
            ds_sha256_compress(ctx->h, ctx->block);
            ctx->block_len = 0;
        }
    }
}

static void ds_sha256_final(DsSha256Ctx *ctx, uint8_t out32[32]) {
    int i;
    ctx->block[ctx->block_len++] = 0x80u;
    if (ctx->block_len > 56u) {
        memset(ctx->block + ctx->block_len, 0, 64u - ctx->block_len);
        ds_sha256_compress(ctx->h, ctx->block);
        ctx->block_len = 0;
    }
    memset(ctx->block + ctx->block_len, 0, 56u - ctx->block_len);
    for (i = 0; i < 8; i++) {
        ctx->block[56 + i] = (uint8_t)(ctx->total_bits >> (56 - 8 * i));
    }
    ds_sha256_compress(ctx->h, ctx->block);
    for (i = 0; i < 8; i++) {
        out32[i * 4 + 0] = (uint8_t)(ctx->h[i] >> 24);
        out32[i * 4 + 1] = (uint8_t)(ctx->h[i] >> 16);
        out32[i * 4 + 2] = (uint8_t)(ctx->h[i] >> 8);
        out32[i * 4 + 3] = (uint8_t)(ctx->h[i]);
    }
}

static void ds_bytes32_to_u64x4_be(const uint8_t d[32], uint64_t out[4], char out_hex[65]) {
    static const char hx[] = "0123456789abcdef";
    int i, b;
    for (i = 0; i < 4; i++) {
        uint64_t v = 0;
        for (b = 0; b < 8; b++) v = (v << 8) | (uint64_t)d[i * 8 + b];
        out[i] = v;
    }
    if (out_hex) {
        for (i = 0; i < 32; i++) {
            out_hex[i * 2 + 0] = hx[(d[i] >> 4) & 0xf];
            out_hex[i * 2 + 1] = hx[d[i] & 0xf];
        }
        out_hex[64] = '\0';
    }
}

static int ds_hash_file_into_sha256(DsSha256Ctx *ctx, const char *path) {
    FILE *f = fopen(path, "rb");
    uint8_t buf[65536];
    size_t n;
    if (!f) return -1;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) {
        ds_sha256_update(ctx, buf, n);
    }
    fclose(f);
    return 0;
}

/* ---- Safetensors JSON Header Parser (zero external deps) ---- */

static const char *ds_skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static const char *ds_parse_json_str(const char *p, const char *end, char *out, size_t out_cap) {
    size_t w = 0;
    p = ds_skip_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    p++;
    while (p < end && *p != '"') {
        char c = *p++;
        if (c == '\\' && p < end) c = *p++;
        if (w + 1 < out_cap) out[w++] = c;
    }
    if (p >= end || *p != '"') return NULL;
    if (out_cap > 0) out[w] = '\0';
    return p + 1;
}

static const char *ds_skip_json_val(const char *p, const char *end) {
    p = ds_skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') {
        char dummy[4];
        return ds_parse_json_str(p, end, dummy, sizeof(dummy));
    }
    if (*p == '{' || *p == '[') {
        char open_c = *p, close_c = (*p == '{') ? '}' : ']';
        int depth = 1;
        p++;
        while (p < end && depth > 0) {
            if (*p == '"') {
                char dummy[4];
                p = ds_parse_json_str(p, end, dummy, sizeof(dummy));
                if (!p) return NULL;
                continue;
            }
            if (*p == open_c) depth++;
            else if (*p == close_c) depth--;
            p++;
        }
        return depth == 0 ? p : NULL;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' &&
           *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') {
        p++;
    }
    return p;
}

static const char *ds_parse_u64_json(const char *p, const char *end, uint64_t *out) {
    uint64_t v = 0;
    int any = 0;
    p = ds_skip_ws(p, end);
    while (p < end && *p >= '0' && *p <= '9') {
        v = v * 10u + (uint64_t)(*p - '0');
        p++;
        any = 1;
    }
    if (!any) return NULL;
    *out = v;
    return p;
}

static int ds_st_dtype_code(const char *s) {
    if (strcmp(s, "F32") == 0) return DS_QT_F32;
    if (strcmp(s, "BF16") == 0) return DS_QT_BF16;
    if (strcmp(s, "F8_E4M3") == 0) return DS_QT_FP8_UE8M0;
    if (strcmp(s, "F8_E8M0") == 0 || strcmp(s, "U8") == 0 || strcmp(s, "I8") == 0) return -1;
    return -2;
}

static int ds_append_st_tensor(DsLoadedCheckpoint *ck, const DsStTensorRef *ref) {
    if (ck->n_tensors >= ck->cap_tensors) {
        int ncap = ck->cap_tensors == 0 ? 4096 : ck->cap_tensors * 2;
        DsStTensorRef *nt = (DsStTensorRef *)realloc(ck->tensors, (size_t)ncap * sizeof(DsStTensorRef));
        if (!nt) return -1;
        ck->tensors = nt;
        ck->cap_tensors = ncap;
    }
    ck->tensors[ck->n_tensors++] = *ref;
    return 0;
}

static int ds_cmp_st_tensor(const void *a, const void *b) {
    return strcmp(((const DsStTensorRef *)a)->name, ((const DsStTensorRef *)b)->name);
}

static const DsStTensorRef *ds_find_st_tensor(const DsLoadedCheckpoint *ck, const char *name) {
    int lo = 0, hi = ck->n_tensors - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        int c = strcmp(ck->tensors[mid].name, name);
        if (c == 0) return &ck->tensors[mid];
        if (c < 0) lo = mid + 1;
        else hi = mid - 1;
    }
    return NULL;
}

static const uint8_t *ds_st_tensor_ptr(const DsLoadedCheckpoint *ck, const DsStTensorRef *r) {
    const DsMmapFile *sf = &ck->shards[r->shard_idx];
    return sf->base + sf->data_base_off + r->byte_off;
}

static int ds_open_safetensors_shard(DsLoadedCheckpoint *ck, const char *path, int populate_ram, char *err, size_t err_cap) {
    struct stat st;
    int fd;
    uint8_t *base;
    uint64_t hdr_len = 0;
    const char *p, *end;
    int shard_idx = ck->n_shards;

    if (shard_idx >= (int)(sizeof(ck->shards) / sizeof(ck->shards[0]))) {
        snprintf(err, err_cap, "too many shards (>96) at %.240s", path);
        return -1;
    }
    fd = open(path, O_RDONLY);
    if (fd < 0 || fstat(fd, &st) != 0 || st.st_size < 16) {
        if (fd >= 0) close(fd);
        snprintf(err, err_cap, "failed to open safetensors shard %.240s", path);
        return -1;
    }
    base = (uint8_t *)mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        snprintf(err, err_cap, "mmap failed on %.240s (%zu bytes)", path, (size_t)st.st_size);
        return -1;
    }
#ifdef MADV_WILLNEED
    if (populate_ram) {
        (void)madvise(base, (size_t)st.st_size, MADV_WILLNEED);
    }
#else
    (void)populate_ram;
#endif

    memcpy(&hdr_len, base, 8);
    if (hdr_len > (uint64_t)st.st_size - 8u || hdr_len > (64u << 20)) {
        munmap(base, (size_t)st.st_size);
        close(fd);
        snprintf(err, err_cap, "invalid safetensors header length %llu in %.240s", (unsigned long long)hdr_len, path);
        return -1;
    }

    ck->shards[shard_idx].fd = fd;
    ck->shards[shard_idx].base = base;
    ck->shards[shard_idx].size = (size_t)st.st_size;
    ck->shards[shard_idx].data_base_off = 8u + (size_t)hdr_len;
    ck->n_shards++;

    p = (const char *)(base + 8);
    end = p + (size_t)hdr_len;
    p = ds_skip_ws(p, end);
    if (p >= end || *p != '{') {
        snprintf(err, err_cap, "malformed JSON header in %.240s", path);
        return -1;
    }
    p++;
    while (p < end) {
        char key[112];
        DsStTensorRef ref;
        p = ds_skip_ws(p, end);
        if (p < end && *p == '}') break;
        p = ds_parse_json_str(p, end, key, sizeof(key));
        if (!p) { snprintf(err, err_cap, "bad key in %.240s", path); return -1; }
        p = ds_skip_ws(p, end);
        if (p >= end || *p != ':') { snprintf(err, err_cap, "expected ':' in %.240s", path); return -1; }
        p++;
        if (strcmp(key, "__metadata__") == 0) {
            p = ds_skip_json_val(p, end);
            if (!p) { snprintf(err, err_cap, "bad __metadata__ in %.240s", path); return -1; }
        } else {
            uint64_t d0 = 0, d1 = 0;
            memset(&ref, 0, sizeof(ref));
            snprintf(ref.name, sizeof(ref.name), "%s", key);
            ref.shard_idx = shard_idx;
            p = ds_skip_ws(p, end);
            if (p >= end || *p != '{') { snprintf(err, err_cap, "expected '{' for %.96s", key); return -1; }
            p++;
            while (p < end) {
                char fkey[32];
                p = ds_skip_ws(p, end);
                if (p < end && *p == '}') { p++; break; }
                p = ds_parse_json_str(p, end, fkey, sizeof(fkey));
                if (!p) return -1;
                p = ds_skip_ws(p, end);
                if (p >= end || *p != ':') return -1;
                p++;
                if (strcmp(fkey, "dtype") == 0) {
                    char dt[24];
                    p = ds_parse_json_str(p, end, dt, sizeof(dt));
                    if (!p) return -1;
                    ref.dtype = ds_st_dtype_code(dt);
                } else if (strcmp(fkey, "shape") == 0) {
                    p = ds_skip_ws(p, end);
                    if (p >= end || *p != '[') return -1;
                    p++;
                    ref.ndim = 0;
                    while (p < end) {
                        uint64_t sv = 0;
                        p = ds_skip_ws(p, end);
                        if (p < end && *p == ']') { p++; break; }
                        p = ds_parse_u64_json(p, end, &sv);
                        if (!p) return -1;
                        if (ref.ndim < 4) ref.shape[ref.ndim++] = (int64_t)sv;
                        p = ds_skip_ws(p, end);
                        if (p < end && *p == ',') p++;
                    }
                } else if (strcmp(fkey, "data_offsets") == 0) {
                    p = ds_skip_ws(p, end);
                    if (p >= end || *p != '[') return -1;
                    p++;
                    p = ds_parse_u64_json(p, end, &d0);
                    if (!p) return -1;
                    p = ds_skip_ws(p, end);
                    if (p >= end || *p != ',') return -1;
                    p++;
                    p = ds_parse_u64_json(p, end, &d1);
                    if (!p) return -1;
                    p = ds_skip_ws(p, end);
                    if (p >= end || *p != ']') return -1;
                    p++;
                    ref.byte_off = (size_t)d0;
                    ref.byte_len = (size_t)(d1 - d0);
                } else {
                    p = ds_skip_json_val(p, end);
                    if (!p) return -1;
                }
                p = ds_skip_ws(p, end);
                if (p < end && *p == ',') p++;
            }
            if (ck->shards[shard_idx].data_base_off + ref.byte_off + ref.byte_len > ck->shards[shard_idx].size) {
                snprintf(err, err_cap, "tensor %.96s out of shard bounds in %.240s", key, path);
                return -1;
            }
            if (ds_append_st_tensor(ck, &ref) != 0) {
                snprintf(err, err_cap, "OOM appending tensor %.96s", key);
                return -1;
            }
        }
        p = ds_skip_ws(p, end);
        if (p < end && *p == ',') p++;
    }
    return 0;
}

/* ---- Parallel Multi-Threaded FP4_UE8M0 Expert Packer ---- */

typedef struct {
    const DsLoadedCheckpoint *ck;
    const char *prefix; /* "layers.L" or "mtp.L" */
    int n_experts;
    size_t w1_bytes;
    size_t sc1_bytes;
    size_t exp_w_stride;
    size_t exp_sc_stride;
    uint8_t *dst_w;
    uint8_t *dst_sc;
    int tid;
    int n_threads;
    int failed;
} DsExpertPackTask;

static void *ds_pack_experts_worker(void *arg) {
    DsExpertPackTask *t = (DsExpertPackTask *)arg;
    int e;
    for (e = t->tid; e < t->n_experts; e += t->n_threads) {
        char k_w1[112], k_s1[112], k_w3[112], k_s3[112], k_w2[112], k_s2[112];
        const DsStTensorRef *rw1, *rs1, *rw3, *rs3, *rw2, *rs2;
        uint8_t *ew = t->dst_w + (size_t)e * t->exp_w_stride;
        uint8_t *es = t->dst_sc + (size_t)e * t->exp_sc_stride;
        snprintf(k_w1, sizeof(k_w1), "%s.ffn.experts.%d.w1.weight", t->prefix, e);
        snprintf(k_s1, sizeof(k_s1), "%s.ffn.experts.%d.w1.scale",  t->prefix, e);
        snprintf(k_w3, sizeof(k_w3), "%s.ffn.experts.%d.w3.weight", t->prefix, e);
        snprintf(k_s3, sizeof(k_s3), "%s.ffn.experts.%d.w3.scale",  t->prefix, e);
        snprintf(k_w2, sizeof(k_w2), "%s.ffn.experts.%d.w2.weight", t->prefix, e);
        snprintf(k_s2, sizeof(k_s2), "%s.ffn.experts.%d.w2.scale",  t->prefix, e);
        rw1 = ds_find_st_tensor(t->ck, k_w1); rs1 = ds_find_st_tensor(t->ck, k_s1);
        rw3 = ds_find_st_tensor(t->ck, k_w3); rs3 = ds_find_st_tensor(t->ck, k_s3);
        rw2 = ds_find_st_tensor(t->ck, k_w2); rs2 = ds_find_st_tensor(t->ck, k_s2);
        if (!rw1 || !rs1 || !rw3 || !rs3 || !rw2 || !rs2 ||
            rw1->byte_len != t->w1_bytes || rw3->byte_len != t->w1_bytes || rw2->byte_len != t->w1_bytes ||
            rs1->byte_len != t->sc1_bytes || rs3->byte_len != t->sc1_bytes || rs2->byte_len != t->sc1_bytes) {
            t->failed = 1;
            return NULL;
        }
        memcpy(ew,                    ds_st_tensor_ptr(t->ck, rw1), t->w1_bytes);
        memcpy(ew + t->w1_bytes,      ds_st_tensor_ptr(t->ck, rw3), t->w1_bytes);
        memcpy(ew + 2u * t->w1_bytes, ds_st_tensor_ptr(t->ck, rw2), t->w1_bytes);
        memcpy(es,                     ds_st_tensor_ptr(t->ck, rs1), t->sc1_bytes);
        memcpy(es + t->sc1_bytes,      ds_st_tensor_ptr(t->ck, rs3), t->sc1_bytes);
        memcpy(es + 2u * t->sc1_bytes, ds_st_tensor_ptr(t->ck, rs2), t->sc1_bytes);
    }
    return NULL;
}

static int ds_pack_layer_fp4_experts(
    const DsLoadedCheckpoint *ck,
    const char *prefix,
    int n_experts,
    int dim,
    int inter,
    uint8_t **out_w,
    size_t *out_w_len,
    uint8_t **out_sc,
    size_t *out_sc_len,
    DsLayerWeights *lw,
    char *err,
    size_t err_cap
) {
    size_t w1_b = (size_t)inter * (size_t)(dim / 2);
    size_t sc1_b = (size_t)inter * (size_t)(dim / 32);
    size_t exp_w_stride = 3u * w1_b;
    size_t exp_sc_stride = 3u * sc1_b;
    size_t tot_w = (size_t)n_experts * exp_w_stride;
    size_t tot_sc = (size_t)n_experts * exp_sc_stride;
    uint8_t *dw, *dsc;
    pthread_t th[16];
    DsExpertPackTask tasks[16];
    int n_th = 16, i;

    dw = (uint8_t *)mmap(NULL, tot_w, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (dw == MAP_FAILED) {
        snprintf(err, err_cap, "mmap failed packing %s experts (%zu B)", prefix, tot_w);
        return -1;
    }
    dsc = (uint8_t *)mmap(NULL, tot_sc, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (dsc == MAP_FAILED) {
        munmap(dw, tot_w);
        snprintf(err, err_cap, "mmap failed packing %s expert scales (%zu B)", prefix, tot_sc);
        return -1;
    }

    for (i = 0; i < n_th; i++) {
        memset(&tasks[i], 0, sizeof(tasks[i]));
        tasks[i].ck = ck;
        tasks[i].prefix = prefix;
        tasks[i].n_experts = n_experts;
        tasks[i].w1_bytes = w1_b;
        tasks[i].sc1_bytes = sc1_b;
        tasks[i].exp_w_stride = exp_w_stride;
        tasks[i].exp_sc_stride = exp_sc_stride;
        tasks[i].dst_w = dw;
        tasks[i].dst_sc = dsc;
        tasks[i].tid = i;
        tasks[i].n_threads = n_th;
        pthread_create(&th[i], NULL, ds_pack_experts_worker, &tasks[i]);
    }
    for (i = 0; i < n_th; i++) pthread_join(th[i], NULL);
    for (i = 0; i < n_th; i++) {
        if (tasks[i].failed) {
            munmap(dw, tot_w);
            munmap(dsc, tot_sc);
            snprintf(err, err_cap, "missing or invalid expert tensor in %s", prefix);
            return -1;
        }
    }

    *out_w = dw;
    *out_w_len = tot_w;
    *out_sc = dsc;
    *out_sc_len = tot_sc;

    lw->has_moe = 1;
    lw->qtype_routed_gu = DS_QT_FP4_UE8M0;
    lw->qtype_routed_dn = DS_QT_FP4_UE8M0;
    lw->expert_stride_bytes = exp_w_stride;
    lw->expert_scale_stride = exp_sc_stride;
    lw->w3_byte_off = w1_b;
    lw->w2_byte_off = 2u * w1_b;
    lw->w3_scale_off = sc1_b;
    lw->w2_scale_off = 2u * sc1_b;
    lw->host_experts_w = dw;
    lw->host_experts_sc = dsc;
    return 0;
}

static int ds_bind_st_vec(
    const DsLoadedCheckpoint *ck, const char *name, size_t need_bytes, const void **out_ptr, char *err, size_t err_cap
) {
    const DsStTensorRef *r = ds_find_st_tensor(ck, name);
    if (!r || r->byte_len < need_bytes) {
        snprintf(err, err_cap, "missing or short tensor '%s' (need %zu B)", name, need_bytes);
        return -1;
    }
    *out_ptr = ds_st_tensor_ptr(ck, r);
    return 0;
}

static int ds_bind_st_mat(
    const DsLoadedCheckpoint *ck, const char *base_name, int rows, int cols, DsQuantMatrix *out, char *err, size_t err_cap
) {
    char wname[112], sname[112];
    const DsStTensorRef *rw;
    memset(out, 0, sizeof(*out));
    snprintf(wname, sizeof(wname), "%s.weight", base_name);
    rw = ds_find_st_tensor(ck, wname);
    if (!rw) rw = ds_find_st_tensor(ck, base_name);
    if (!rw) {
        snprintf(err, err_cap, "missing matrix tensor '%s'", wname);
        return -1;
    }
    if (rw->dtype == DS_QT_BF16) {
        size_t need = (size_t)rows * (size_t)cols * 2u;
        if (rw->byte_len < need) {
            snprintf(err, err_cap, "short BF16 tensor '%s' (%zu < %zu)", rw->name, rw->byte_len, need);
            return -1;
        }
        out->qtype = DS_QT_BF16;
        out->weights = ds_st_tensor_ptr(ck, rw);
        out->weight_bytes = need;
        return 0;
    }
    if (rw->dtype == DS_QT_FP8_UE8M0) {
        size_t need_w = (size_t)rows * (size_t)cols;
        size_t need_s = (((size_t)rows + 31u) / 32u) * ((size_t)cols / 32u);
        const DsStTensorRef *rs;
        snprintf(sname, sizeof(sname), "%s.scale", base_name);
        rs = ds_find_st_tensor(ck, sname);
        if (!rs || rw->byte_len < need_w || rs->byte_len < need_s) {
            snprintf(err, err_cap, "missing/short FP8 scale for '%s'", base_name);
            return -1;
        }
        out->qtype = DS_QT_FP8_UE8M0;
        out->weights = ds_st_tensor_ptr(ck, rw);
        out->weight_bytes = need_w;
        out->scales = ds_st_tensor_ptr(ck, rs);
        out->scale_bytes = need_s;
        return 0;
    }
    snprintf(err, err_cap, "unsupported dtype=%d for '%s'", rw->dtype, rw->name);
    return -1;
}

static int ds_bind_st_layer_common(
    DsLoadedCheckpoint *ck,
    const char *pfx,
    int layer_idx, /* >= 0 for main layers, -1 for mtp */
    int n_exp,
    DsLayerWeights *lw,
    uint8_t **out_exp_w,
    size_t *out_exp_w_len,
    uint8_t **out_exp_sc,
    size_t *out_exp_sc_len,
    int pack_experts,
    char *err,
    size_t err_cap
) {
    const DsModelConfig *cfg = &ck->cfg;
    char key[112];
    const void *p = NULL;
    memset(lw, 0, sizeof(*lw));

    #define BIND_VEC(suf, bytes, dst_cast, dst_field) do { \
        snprintf(key, sizeof(key), "%s." suf, pfx); \
        if (ds_bind_st_vec(ck, key, (bytes), &p, err, err_cap) != 0) return -1; \
        lw->dst_field = (dst_cast)p; \
    } while (0)

    #define BIND_MAT(suf, r, c, dst_field) do { \
        snprintf(key, sizeof(key), "%s." suf, pfx); \
        if (ds_bind_st_mat(ck, key, (r), (c), &lw->dst_field, err, err_cap) != 0) return -1; \
    } while (0)

    BIND_VEC("hc_attn_fn",    24u * 4u * (size_t)cfg->dim * sizeof(float), const float *, hc_attn_fn);
    BIND_VEC("hc_attn_scale", 3u * sizeof(float),                          const float *, hc_attn_scale);
    BIND_VEC("hc_attn_base",  24u * sizeof(float),                         const float *, hc_attn_base);
    BIND_VEC("hc_ffn_fn",     24u * 4u * (size_t)cfg->dim * sizeof(float), const float *, hc_ffn_fn);
    BIND_VEC("hc_ffn_scale",  3u * sizeof(float),                          const float *, hc_ffn_scale);
    BIND_VEC("hc_ffn_base",   24u * sizeof(float),                         const float *, hc_ffn_base);

    BIND_VEC("attn_norm.weight",    (size_t)cfg->dim * 2u,          const uint16_t *, attn_norm_bf16);
    BIND_MAT("attn.wq_a",           cfg->q_lora_rank, cfg->dim,                       wq_a);
    BIND_VEC("attn.q_norm.weight",  (size_t)cfg->q_lora_rank * 2u,  const uint16_t *, q_norm_bf16);
    BIND_MAT("attn.wq_b",           cfg->q_heads * cfg->head_dim, cfg->q_lora_rank,   wq_b);
    BIND_MAT("attn.wkv",            cfg->head_dim, cfg->dim,                          wkv);
    BIND_VEC("attn.kv_norm.weight", (size_t)cfg->head_dim * 2u,     const uint16_t *, kv_norm_bf16);
    BIND_MAT("attn.wo_a",           cfg->o_groups * cfg->o_lora_rank, (cfg->q_heads * cfg->head_dim) / cfg->o_groups, wo_a);
    BIND_MAT("attn.wo_b",           cfg->dim, cfg->o_groups * cfg->o_lora_rank,       wo_b);
    BIND_VEC("attn.attn_sink",      (size_t)cfg->q_heads * sizeof(float), const float *, attn_sink_f32);

    if (layer_idx >= 0) {
        int k;
        for (k = 0; k < DS_KV_OWNERS; k++) {
            if (cfg->kv_sources[k] == layer_idx) {
                lw->is_kv_owner = 1;
                BIND_MAT("attn.compressor.wkv", cfg->head_dim, cfg->dim, comp_wkv);
                if (cfg->ratios[layer_idx] == 2) {
                    BIND_MAT("attn.compressor.wgate", cfg->head_dim, cfg->dim, comp_wgate);
                }
                BIND_VEC("attn.compressor.norm.weight", (size_t)cfg->head_dim * 2u, const uint16_t *, comp_norm_bf16);
                BIND_VEC("attn.indexer.wk.weight", (size_t)cfg->idx_dim * (size_t)cfg->head_dim * 2u, const uint16_t *, idx_wk_bf16);
                BIND_VEC("attn.indexer.k_norm.weight", (size_t)cfg->idx_dim * 2u, const uint16_t *, idx_knorm_bf16);
                break;
            }
        }
        for (k = 0; k < DS_INDEX_OWNERS; k++) {
            if (cfg->index_sources[k] == layer_idx) {
                lw->has_indexer = 1;
                BIND_MAT("attn.indexer.wq_b", cfg->idx_heads * cfg->idx_dim, cfg->q_lora_rank, idx_wq);
                BIND_MAT("attn.indexer.weights_proj", cfg->idx_heads, cfg->dim, idx_ww);
                break;
            }
        }
        if (layer_idx == 1 || layer_idx == 14) {
            int sp = (layer_idx == 1) ? 0 : 1;
            size_t nrows = (size_t)cfg->engram_rows_per_slot[sp];
            const DsStTensorRef *rew, *res;
            snprintf(key, sizeof(key), "%s.engram.embed.weight", pfx);
            rew = ds_find_st_tensor(ck, key);
            snprintf(key, sizeof(key), "%s.engram.embed.scale", pfx);
            res = ds_find_st_tensor(ck, key);
            if (!rew || !res || rew->byte_len < nrows * 256u || res->byte_len < nrows * 8u) {
                snprintf(err, err_cap, "missing Engram shard tensors on layer %d", layer_idx);
                return -1;
            }
            lw->has_engram = 1;
            lw->host_engram_table = ds_st_tensor_ptr(ck, rew);
            lw->host_engram_bytes = nrows * 256u;
            lw->host_engram_scales = ds_st_tensor_ptr(ck, res);
            lw->host_engram_scales_bytes = nrows * 8u;
            BIND_VEC("engram.q_weight", 4u * (size_t)cfg->dim * 2u, const uint16_t *, engram_q_bf16);
            BIND_VEC("engram.k_weight", 4u * (size_t)cfg->dim * 2u, const uint16_t *, engram_k_bf16);
            BIND_MAT("engram.wkv", 5 * cfg->dim, 6144, engram_wkv);
        }
    }

    BIND_VEC("ffn_norm.weight",       (size_t)cfg->dim * 2u, const uint16_t *, ffn_norm_bf16);
    BIND_MAT("ffn.shared_experts.w1", cfg->shared_inter, cfg->dim,             shared_w1);
    BIND_MAT("ffn.shared_experts.w3", cfg->shared_inter, cfg->dim,             shared_w3);
    BIND_MAT("ffn.shared_experts.w2", cfg->dim, cfg->shared_inter,             shared_w2);
    BIND_MAT("ffn.gate",              n_exp, cfg->dim,                         router_gate);
    BIND_VEC("ffn.gate.bias",         (size_t)n_exp * sizeof(float), const float *, router_bias_f32);

    #undef BIND_VEC
    #undef BIND_MAT

    if (pack_experts) {
        if (ds_pack_layer_fp4_experts(ck, pfx, n_exp, cfg->dim, cfg->inter,
                                      out_exp_w, out_exp_w_len, out_exp_sc, out_exp_sc_len,
                                      lw, err, err_cap) != 0) {
            return -1;
        }
    }
    return 0;
}

static int ds_load_engram_token_map(const char *model_dir, uint32_t **out_map, char *err, size_t err_cap) {
    char path[512];
    FILE *f;
    uint32_t *m;
    snprintf(path, sizeof(path), "%s/engram-map.u32", model_dir);
    f = fopen(path, "rb");
    if (!f) {
        snprintf(err, err_cap, "missing %.240s", path);
        return -1;
    }
    m = (uint32_t *)malloc(129280u * sizeof(uint32_t));
    if (!m || fread(m, sizeof(uint32_t), 129280u, f) != 129280u) {
        free(m);
        fclose(f);
        snprintf(err, err_cap, "failed reading 129,280 u32s from %.240s", path);
        return -1;
    }
    fclose(f);
    *out_map = m;
    return 0;
}

static void ds_checkpoint_close(DsLoadedCheckpoint *ck) {
    int i;
    if (!ck) return;
    for (i = 0; i < DS_MAX_LAYERS; i++) {
        if (ck->packed_experts_w[i]) munmap(ck->packed_experts_w[i], ck->packed_experts_w_len[i]);
        if (ck->packed_experts_sc[i]) munmap(ck->packed_experts_sc[i], ck->packed_experts_sc_len[i]);
    }
    for (i = 0; i < DS_DSPARK_LAYERS; i++) {
        if (ck->packed_dspark_w[i]) munmap(ck->packed_dspark_w[i], ck->packed_dspark_w_len[i]);
        if (ck->packed_dspark_sc[i]) munmap(ck->packed_dspark_sc[i], ck->packed_dspark_sc_len[i]);
    }
    for (i = 0; i < ck->n_shards; i++) {
        if (ck->shards[i].base && ck->shards[i].base != MAP_FAILED) {
            munmap(ck->shards[i].base, ck->shards[i].size);
        }
        if (ck->shards[i].fd >= 0) close(ck->shards[i].fd);
    }
    free(ck->tensors);
    free(ck->engram_token_map);
    memset(ck, 0, sizeof(*ck));
}

/* Reclaims temporary host DDR5 FP4 expert copies after GPU VRAM upload when all 384 experts live in HBM! */
static inline void ds_checkpoint_release_host_experts_if_vram_resident(DsLoadedCheckpoint *ck) {
    int i;
    if (!ck || ck->is_maya || ck->cfg.vram_slots_per_layer < ck->cfg.n_experts) return;
#ifdef MADV_DONTNEED
    for (i = 0; i < DS_MAX_LAYERS; i++) {
        if (ck->packed_experts_w[i]) (void)madvise(ck->packed_experts_w[i], ck->packed_experts_w_len[i], MADV_DONTNEED);
        if (ck->packed_experts_sc[i]) (void)madvise(ck->packed_experts_sc[i], ck->packed_experts_sc_len[i], MADV_DONTNEED);
    }
    for (i = 0; i < DS_DSPARK_LAYERS; i++) {
        if (ck->packed_dspark_w[i]) (void)madvise(ck->packed_dspark_w[i], ck->packed_dspark_w_len[i], MADV_DONTNEED);
        if (ck->packed_dspark_sc[i]) (void)madvise(ck->packed_dspark_sc[i], ck->packed_dspark_sc_len[i], MADV_DONTNEED);
    }
#endif
}

/* Loads raw DeepSeek-V4.1-Flash-1214 safetensors shards for `[layer_start .. layer_end)`.
   When `pack_experts == 0` (used by `psionic-deepseek-maya-quantize` streaming layer-by-layer),
   expert tensors stay zero-copy in the mmapped shards without allocating 384-expert host packs. */
static int ds_checkpoint_open_raw_1214(
    const char *model_dir,
    int role,
    int layer_start,
    int layer_end,
    int max_seq,
    int max_chunk,
    int vram_slots_per_layer,
    int enable_dspark,
    int pack_experts,
    int populate_engram_ram,
    DsLoadedCheckpoint *ck,
    char *err,
    size_t err_cap
) {
    DsSha256Ctx mctx;
    uint8_t mdig[32];
    char path[512];
    int s, l;

    memset(ck, 0, sizeof(*ck));
    ds_default_v41_1214_topology(&ck->cfg);
    ck->cfg.role = role;
    ck->cfg.layer_start = layer_start;
    ck->cfg.layer_end = layer_end;
    ck->cfg.max_seq = max_seq > 0 ? max_seq : 8192;
    ck->cfg.max_chunk = max_chunk > 0 ? max_chunk : 64;
    ck->cfg.vram_slots_per_layer = vram_slots_per_layer;
    ck->cfg.has_embed = (layer_start == 0) || (layer_end == 40 && enable_dspark);
    ck->cfg.has_readout = (layer_end == 40);
    ck->cfg.dspark_layers = (layer_end == 40 && enable_dspark) ? 3 : 0;

    /* Compute deterministic checkpoint Merkle root over config.json + model.safetensors.index.json + engram-map.u32. */
    ds_sha256_init(&mctx);
    snprintf(path, sizeof(path), "%.480s/config.json", model_dir);
    if (ds_hash_file_into_sha256(&mctx, path) != 0) {
        snprintf(err, err_cap, "missing %.240s", path);
        return -1;
    }
    snprintf(path, sizeof(path), "%.480s/model.safetensors.index.json", model_dir);
    if (ds_hash_file_into_sha256(&mctx, path) != 0) {
        snprintf(err, err_cap, "missing %.240s", path);
        return -1;
    }
    snprintf(path, sizeof(path), "%.480s/engram-map.u32", model_dir);
    if (ds_hash_file_into_sha256(&mctx, path) != 0) {
        snprintf(err, err_cap, "missing %.240s", path);
        return -1;
    }
    ds_sha256_final(&mctx, mdig);
    ds_bytes32_to_u64x4_be(mdig, ck->model_merkle_root, ck->model_merkle_hex);

    if (ds_load_engram_token_map(model_dir, &ck->engram_token_map, err, err_cap) != 0) {
        ds_checkpoint_close(ck);
        return -1;
    }
    ck->weights.engram_token_map = ck->engram_token_map;

    /* Mmap every present `model-000XX-of-00048.safetensors` shard in `model_dir`. */
    for (s = 1; s <= 48; s++) {
        struct stat st;
        int is_eng = (s == 47 || s == 48);
        snprintf(path, sizeof(path), "%s/model-%05d-of-00048.safetensors", model_dir, s);
        if (stat(path, &st) != 0) continue;
        if (is_eng && !((s == 47 && layer_start <= 1 && layer_end > 1) ||
                        (s == 48 && layer_start <= 14 && layer_end > 14))) {
            continue;
        }
        if (ds_open_safetensors_shard(ck, path, is_eng ? populate_engram_ram : 0, err, err_cap) != 0) {
            ds_checkpoint_close(ck);
            return -1;
        }
    }
    if (ck->n_tensors == 0) {
        snprintf(err, err_cap, "no safetensors shards found in %s", model_dir);
        ds_checkpoint_close(ck);
        return -1;
    }
    qsort(ck->tensors, (size_t)ck->n_tensors, sizeof(DsStTensorRef), ds_cmp_st_tensor);

    if (ck->cfg.has_embed) {
        if (ds_bind_st_mat(ck, "embed", ck->cfg.vocab, ck->cfg.dim, &ck->weights.embed, err, err_cap) != 0) {
            ds_checkpoint_close(ck);
            return -1;
        }
    }
    if (ck->cfg.has_readout) {
        const void *p = NULL;
        if (ds_bind_st_vec(ck, "norm.weight", (size_t)ck->cfg.dim * 2u, &p, err, err_cap) != 0 ||
            ds_bind_st_mat(ck, "head", ck->cfg.vocab, ck->cfg.dim, &ck->weights.lm_head, err, err_cap) != 0) {
            ds_checkpoint_close(ck);
            return -1;
        }
        ck->weights.final_norm_bf16 = (const uint16_t *)p;
    }

    for (l = layer_start; l < layer_end; l++) {
        char pfx[32];
        snprintf(pfx, sizeof(pfx), "layers.%d", l);
        if (ds_bind_st_layer_common(
                ck, pfx, l, ck->cfg.n_experts, &ck->weights.layers[l],
                &ck->packed_experts_w[l], &ck->packed_experts_w_len[l],
                &ck->packed_experts_sc[l], &ck->packed_experts_sc_len[l],
                pack_experts, err, err_cap) != 0) {
            ds_checkpoint_close(ck);
            return -1;
        }
    }

    if (ck->cfg.dspark_layers == 3) {
        const void *p_mn = NULL, *p_fn = NULL, *p_me = NULL, *p_cp = NULL;
        if (ds_bind_st_mat(ck, "mtp.0.main_proj", ck->cfg.dim, 3 * ck->cfg.dim, &ck->weights.dspark_main_proj, err, err_cap) != 0 ||
            ds_bind_st_vec(ck, "mtp.0.main_norm.weight", (size_t)ck->cfg.dim * 2u, &p_mn, err, err_cap) != 0 ||
            ds_bind_st_vec(ck, "mtp.2.norm.weight", (size_t)ck->cfg.dim * 2u, &p_fn, err, err_cap) != 0 ||
            ds_bind_st_vec(ck, "mtp.2.markov_head.embed.weight", (size_t)ck->cfg.vocab * (size_t)ck->cfg.dspark_markov_rank * 2u, &p_me, err, err_cap) != 0 ||
            ds_bind_st_mat(ck, "mtp.2.markov_head.head", ck->cfg.vocab, ck->cfg.dspark_markov_rank, &ck->weights.dspark_markov_head, err, err_cap) != 0 ||
            ds_bind_st_vec(ck, "mtp.2.confidence_head.proj.weight", (size_t)(ck->cfg.dim + ck->cfg.dspark_markov_rank) * 2u, &p_cp, err, err_cap) != 0) {
            ds_checkpoint_close(ck);
            return -1;
        }
        ck->weights.dspark_main_norm_bf16 = (const uint16_t *)p_mn;
        ck->weights.dspark_final_norm_bf16 = (const uint16_t *)p_fn;
        ck->weights.dspark_markov_embed_bf16 = (const uint16_t *)p_me;
        ck->weights.dspark_conf_proj_bf16 = (const uint16_t *)p_cp;

        for (l = 0; l < DS_DSPARK_LAYERS; l++) {
            char pfx[32];
            snprintf(pfx, sizeof(pfx), "mtp.%d", l);
            if (ds_bind_st_layer_common(
                    ck, pfx, -1, ck->cfg.dspark_n_experts, &ck->weights.dspark_layers[l],
                    &ck->packed_dspark_w[l], &ck->packed_dspark_w_len[l],
                    &ck->packed_dspark_sc[l], &ck->packed_dspark_sc_len[l],
                    1, err, err_cap) != 0) {
                ds_checkpoint_close(ck);
                return -1;
            }
        }
    }

    return 0;
}

/* ---- Quantized Maya-S Checkpoint Loader (`maya-header.bin` + `trunk.bin` + `experts_l*.bin` + `engram_slot*.q6k`) ---- */

static inline int ds_cmp_maya_entry(const void *a, const void *b) {
    return strcmp(((const DsMayaTrunkEntry *)a)->name, ((const DsMayaTrunkEntry *)b)->name);
}

static const DsMayaTrunkEntry *ds_find_maya_entry(const DsLoadedCheckpoint *ck, const char *name) {
    int lo = 0, hi = ck->n_maya_entries - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        int c = strcmp(ck->maya_entries[mid].name, name);
        if (c == 0) return &ck->maya_entries[mid];
        if (c < 0) lo = mid + 1;
        else hi = mid - 1;
    }
    return NULL;
}

static int ds_bind_maya_vec(
    const DsLoadedCheckpoint *ck, const char *name, size_t need_bytes, const void **out_ptr, char *err, size_t err_cap
) {
    const DsMayaTrunkEntry *e = ds_find_maya_entry(ck, name);
    if (!e || e->w_bytes < need_bytes || e->w_off + e->w_bytes > ck->maya_trunk_size) {
        snprintf(err, err_cap, "missing or short Maya-S vector '%s'", name);
        return -1;
    }
    *out_ptr = ck->maya_trunk_base + e->w_off;
    return 0;
}

static int ds_bind_maya_mat(
    const DsLoadedCheckpoint *ck, const char *name, DsQuantMatrix *out, char *err, size_t err_cap
) {
    const DsMayaTrunkEntry *e = ds_find_maya_entry(ck, name);
    if (!e || e->w_off + e->w_bytes > ck->maya_trunk_size) {
        snprintf(err, err_cap, "missing Maya-S matrix '%s'", name);
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->qtype = e->qtype;
    out->weights = ck->maya_trunk_base + e->w_off;
    out->weight_bytes = (size_t)e->w_bytes;
    if (e->s_bytes > 0) {
        if (e->s_off + e->s_bytes > ck->maya_trunk_size) {
            snprintf(err, err_cap, "Maya-S scale out of bounds for '%s'", name);
            return -1;
        }
        out->scales = ck->maya_trunk_base + e->s_off;
        out->scale_bytes = (size_t)e->s_bytes;
    }
    return 0;
}

static int ds_mmap_ro(DsLoadedCheckpoint *ck, const char *path, int advise_mode, const uint8_t **out_ptr, size_t *out_sz, char *err, size_t err_cap) {
    struct stat st;
    int fd, idx = ck->n_shards;
    uint8_t *base;
    if (idx >= (int)(sizeof(ck->shards) / sizeof(ck->shards[0]))) {
        snprintf(err, err_cap, "too many mmapped files opening %.240s", path);
        return -1;
    }
    fd = open(path, O_RDONLY);
    if (fd < 0 || fstat(fd, &st) != 0 || st.st_size < 1) {
        if (fd >= 0) close(fd);
        snprintf(err, err_cap, "failed to open %.240s", path);
        return -1;
    }
    base = (uint8_t *)mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        snprintf(err, err_cap, "mmap failed on %.240s", path);
        return -1;
    }
#ifdef MADV_WILLNEED
    if (advise_mode == 1) (void)madvise(base, (size_t)st.st_size, MADV_WILLNEED);
#endif
#ifdef MADV_RANDOM
    if (advise_mode == 2) (void)madvise(base, (size_t)st.st_size, MADV_RANDOM);
#endif
    ck->shards[idx].fd = fd;
    ck->shards[idx].base = base;
    ck->shards[idx].size = (size_t)st.st_size;
    ck->shards[idx].data_base_off = 0;
    ck->n_shards++;
    *out_ptr = base;
    *out_sz = (size_t)st.st_size;
    return 0;
}

static int ds_checkpoint_open_maya_1214(
    const char *maya_dir,
    int max_seq,
    int max_chunk,
    int vram_slots_per_layer,
    int enable_dspark,
    DsLoadedCheckpoint *ck,
    char *err,
    size_t err_cap
) {
    char path[512];
    FILE *hf;
    DsSha256Ctx mctx;
    uint8_t mdig[32];
    const DsMayaTrunkFileHeader *thdr;
    int l;

    memset(ck, 0, sizeof(*ck));
    ck->is_maya = 1;
    snprintf(path, sizeof(path), "%s/maya-header.bin", maya_dir);
    hf = fopen(path, "rb");
    if (!hf || fread(&ck->maya_hdr, sizeof(ck->maya_hdr), 1, hf) != 1) {
        if (hf) fclose(hf);
        snprintf(err, err_cap, "missing or invalid %.240s", path);
        return -1;
    }
    fclose(hf);
    if (memcmp(ck->maya_hdr.magic, DS_MAYA_HEADER_MAGIC, 8) != 0 || ck->maya_hdr.version != 1) {
        snprintf(err, err_cap, "bad magic/version in %.240s", path);
        return -1;
    }

    ds_sha256_init(&mctx);
    ds_sha256_update(&mctx, &ck->maya_hdr, sizeof(ck->maya_hdr));
    snprintf(path, sizeof(path), "%s/qzcard.json", maya_dir);
    (void)ds_hash_file_into_sha256(&mctx, path);
    ds_sha256_final(&mctx, mdig);
    ds_bytes32_to_u64x4_be(mdig, ck->model_merkle_root, ck->model_merkle_hex);

    ds_default_v41_1214_topology(&ck->cfg);
    ck->cfg.role = DS_ROLE_COLOCATED;
    ck->cfg.max_seq = max_seq > 0 ? max_seq : 8192;
    ck->cfg.max_chunk = (max_chunk > 0 && max_chunk <= 8) ? max_chunk : 8;
    ck->cfg.engram_qtype = DS_QT_Q6_K;
    {
        uint64_t sum_stride = 0;
        for (l = 0; l < 40; l++) sum_stride += ck->maya_hdr.layer_expert_stride[l];
        size_t free_vram = ds_gpu_vram_free_bytes();
        uint64_t reserve_b = (ck->maya_hdr.dspark_layers == 3)
            ? (21500ULL << 20)
            : (17500ULL << 20);
        if (ck->cfg.max_seq > 8192) {
            reserve_b += (uint64_t)(ck->cfg.max_seq - 8192) * 160ULL * 1024ULL;
        }
        uint64_t budget_b = (free_vram > reserve_b + (4096ULL << 20))
            ? ((uint64_t)free_vram - reserve_b)
            : (62700ULL << 20);
        int max_fit = (sum_stride > 0) ? (int)(budget_b / sum_stride) : 108;
        if (max_fit > 384) max_fit = 384;
        if (max_fit < 16) max_fit = 16;
        int def_slots = vram_slots_per_layer > 0 ? vram_slots_per_layer : max_fit;
        if (def_slots > max_fit) def_slots = max_fit;
        if (def_slots < 16) def_slots = 16;
        ck->cfg.vram_slots_per_layer = def_slots;
    }
    ck->cfg.maya_tail_miss_thresh = 0.57f;
    snprintf(ck->cfg.cold_cache_dir, sizeof(ck->cfg.cold_cache_dir), "%s", maya_dir);
    ck->cfg.dspark_layers = (enable_dspark && ck->maya_hdr.dspark_layers == 3) ? 3 : 0;

    if (ds_load_engram_token_map(maya_dir, &ck->engram_token_map, err, err_cap) != 0) {
        ds_checkpoint_close(ck);
        return -1;
    }
    ck->weights.engram_token_map = ck->engram_token_map;

    snprintf(path, sizeof(path), "%s/trunk.bin", maya_dir);
    if (ds_mmap_ro(ck, path, 1, &ck->maya_trunk_base, &ck->maya_trunk_size, err, err_cap) != 0) {
        ds_checkpoint_close(ck);
        return -1;
    }
    if (ck->maya_trunk_size < sizeof(DsMayaTrunkFileHeader)) {
        snprintf(err, err_cap, "short trunk.bin in %s", maya_dir);
        ds_checkpoint_close(ck);
        return -1;
    }
    thdr = (const DsMayaTrunkFileHeader *)ck->maya_trunk_base;
    if (memcmp(thdr->magic, DS_MAYA_TRUNK_MAGIC, 8) != 0 ||
        ck->maya_trunk_size < sizeof(DsMayaTrunkFileHeader) + (size_t)thdr->n_entries * sizeof(DsMayaTrunkEntry)) {
        snprintf(err, err_cap, "corrupt trunk.bin header in %s", maya_dir);
        ds_checkpoint_close(ck);
        return -1;
    }
    ck->maya_entries = (const DsMayaTrunkEntry *)(ck->maya_trunk_base + sizeof(DsMayaTrunkFileHeader));
    ck->n_maya_entries = (int)thdr->n_entries;

    {
        const void *p_fn = NULL;
        if (ds_bind_maya_mat(ck, "embed", &ck->weights.embed, err, err_cap) != 0 ||
            ds_bind_maya_vec(ck, "norm.weight", (size_t)ck->cfg.dim * 2u, &p_fn, err, err_cap) != 0 ||
            ds_bind_maya_mat(ck, "head", &ck->weights.lm_head, err, err_cap) != 0) {
            ds_checkpoint_close(ck);
            return -1;
        }
        ck->weights.final_norm_bf16 = (const uint16_t *)p_fn;
    }

    for (l = 0; l < 40; l++) {
        DsLayerWeights *lw = &ck->weights.layers[l];
        char key[96], pfx[32];
        const void *p = NULL;
        const uint8_t *exp_ptr = NULL;
        size_t exp_sz = 0;
        int k;

        snprintf(pfx, sizeof(pfx), "layers.%d", l);
        #define MBIND_V(suf, nb, cast_t, fld) do { \
            snprintf(key, sizeof(key), "%s." suf, pfx); \
            if (ds_bind_maya_vec(ck, key, (nb), &p, err, err_cap) != 0) { ds_checkpoint_close(ck); return -1; } \
            lw->fld = (cast_t)p; \
        } while (0)
        #define MBIND_M(suf, fld) do { \
            snprintf(key, sizeof(key), "%s." suf, pfx); \
            if (ds_bind_maya_mat(ck, key, &lw->fld, err, err_cap) != 0) { ds_checkpoint_close(ck); return -1; } \
        } while (0)

        MBIND_V("hc_attn_fn",    24u * 4u * (size_t)ck->cfg.dim * 4u, const float *, hc_attn_fn);
        MBIND_V("hc_attn_scale", 3u * 4u,                             const float *, hc_attn_scale);
        MBIND_V("hc_attn_base",  24u * 4u,                            const float *, hc_attn_base);
        MBIND_V("hc_ffn_fn",     24u * 4u * (size_t)ck->cfg.dim * 4u, const float *, hc_ffn_fn);
        MBIND_V("hc_ffn_scale",  3u * 4u,                             const float *, hc_ffn_scale);
        MBIND_V("hc_ffn_base",   24u * 4u,                            const float *, hc_ffn_base);

        MBIND_V("attn_norm.weight",    (size_t)ck->cfg.dim * 2u,         const uint16_t *, attn_norm_bf16);
        MBIND_M("attn.wq_a",           wq_a);
        MBIND_V("attn.q_norm.weight",  (size_t)ck->cfg.q_lora_rank * 2u, const uint16_t *, q_norm_bf16);
        MBIND_M("attn.wq_b",           wq_b);
        MBIND_M("attn.wkv",            wkv);
        MBIND_V("attn.kv_norm.weight", (size_t)ck->cfg.head_dim * 2u,    const uint16_t *, kv_norm_bf16);
        MBIND_M("attn.wo_a",           wo_a);
        MBIND_M("attn.wo_b",           wo_b);
        MBIND_V("attn.attn_sink",      (size_t)ck->cfg.q_heads * 4u,     const float *,    attn_sink_f32);

        for (k = 0; k < DS_KV_OWNERS; k++) {
            if (ck->cfg.kv_sources[k] == l) {
                lw->is_kv_owner = 1;
                MBIND_M("attn.compressor.wkv", comp_wkv);
                if (ck->cfg.ratios[l] == 2) MBIND_M("attn.compressor.wgate", comp_wgate);
                MBIND_V("attn.compressor.norm.weight", (size_t)ck->cfg.head_dim * 2u, const uint16_t *, comp_norm_bf16);
                MBIND_V("attn.indexer.wk.weight", (size_t)ck->cfg.idx_dim * (size_t)ck->cfg.head_dim * 2u, const uint16_t *, idx_wk_bf16);
                MBIND_V("attn.indexer.k_norm.weight", (size_t)ck->cfg.idx_dim * 2u, const uint16_t *, idx_knorm_bf16);
                break;
            }
        }
        for (k = 0; k < DS_INDEX_OWNERS; k++) {
            if (ck->cfg.index_sources[k] == l) {
                lw->has_indexer = 1;
                MBIND_M("attn.indexer.wq_b", idx_wq);
                MBIND_M("attn.indexer.weights_proj", idx_ww);
                break;
            }
        }
        if (l == 1 || l == 14) {
            int sp = (l == 1) ? 0 : 1;
            const uint8_t *ep = NULL;
            size_t esz = 0;
            size_t need_e = (size_t)ck->cfg.engram_rows_per_slot[sp] * 210u;
            snprintf(path, sizeof(path), "%s/engram_slot%d.q6k", maya_dir, sp);
            if (ds_mmap_ro(ck, path, 2, &ep, &esz, err, err_cap) != 0 || esz < need_e) {
                snprintf(err, err_cap, "missing/short %.240s (got %zu, need %zu)", path, esz, need_e);
                ds_checkpoint_close(ck);
                return -1;
            }
            lw->has_engram = 1;
            lw->host_engram_table = ep;
            lw->host_engram_bytes = need_e;
            MBIND_V("engram.q_weight", 4u * (size_t)ck->cfg.dim * 2u, const uint16_t *, engram_q_bf16);
            MBIND_V("engram.k_weight", 4u * (size_t)ck->cfg.dim * 2u, const uint16_t *, engram_k_bf16);
            MBIND_M("engram.wkv", engram_wkv);
        }

        MBIND_V("ffn_norm.weight",       (size_t)ck->cfg.dim * 2u,       const uint16_t *, ffn_norm_bf16);
        MBIND_M("ffn.shared_experts.w1", shared_w1);
        MBIND_M("ffn.shared_experts.w3", shared_w3);
        MBIND_M("ffn.shared_experts.w2", shared_w2);
        MBIND_M("ffn.gate",              router_gate);
        MBIND_V("ffn.gate.bias",         (size_t)ck->cfg.n_experts * 4u, const float *,    router_bias_f32);

        /* Mmap packed IQ2/IQ3 experts with MADV_NORMAL (14.5 MiB contiguous per expert benefits from 128 KiB readahead). */
        snprintf(path, sizeof(path), "%s/experts_l%02d.bin", maya_dir, l);
        if (ds_mmap_ro(ck, path, 0, &exp_ptr, &exp_sz, err, err_cap) != 0 ||
            exp_sz < (size_t)ck->cfg.n_experts * (size_t)ck->maya_hdr.layer_expert_stride[l]) {
            snprintf(err, err_cap, "missing/short %.240s", path);
            ds_checkpoint_close(ck);
            return -1;
        }
        lw->has_moe = 1;
        lw->qtype_routed_gu = ck->maya_hdr.layer_qtype_gu[l];
        lw->qtype_routed_dn = ck->maya_hdr.layer_qtype_dn[l];
        lw->expert_stride_bytes = (size_t)ck->maya_hdr.layer_expert_stride[l];
        lw->expert_scale_stride = 0;
        lw->w3_byte_off = (size_t)ck->maya_hdr.layer_w3_off[l];
        lw->w2_byte_off = (size_t)ck->maya_hdr.layer_w2_off[l];
        lw->host_experts_w = exp_ptr;
        lw->initial_heat = ck->maya_hdr.initial_heat[l];
    }

    if (ck->cfg.dspark_layers == 3) {
        const void *p_mn = NULL, *p_fn = NULL, *p_me = NULL, *p_cp = NULL;
        if (ds_bind_maya_mat(ck, "mtp.0.main_proj", &ck->weights.dspark_main_proj, err, err_cap) != 0 ||
            ds_bind_maya_vec(ck, "mtp.0.main_norm.weight", (size_t)ck->cfg.dim * 2u, &p_mn, err, err_cap) != 0 ||
            ds_bind_maya_vec(ck, "mtp.2.norm.weight", (size_t)ck->cfg.dim * 2u, &p_fn, err, err_cap) != 0 ||
            ds_bind_maya_vec(ck, "mtp.2.markov_head.embed.weight", (size_t)ck->cfg.vocab * (size_t)ck->cfg.dspark_markov_rank * 2u, &p_me, err, err_cap) != 0 ||
            ds_bind_maya_mat(ck, "mtp.2.markov_head.head", &ck->weights.dspark_markov_head, err, err_cap) != 0 ||
            ds_bind_maya_vec(ck, "mtp.2.confidence_head.proj.weight", (size_t)(ck->cfg.dim + ck->cfg.dspark_markov_rank) * 2u, &p_cp, err, err_cap) != 0) {
            ds_checkpoint_close(ck);
            return -1;
        }
        ck->weights.dspark_main_norm_bf16 = (const uint16_t *)p_mn;
        ck->weights.dspark_final_norm_bf16 = (const uint16_t *)p_fn;
        ck->weights.dspark_markov_embed_bf16 = (const uint16_t *)p_me;
        ck->weights.dspark_conf_proj_bf16 = (const uint16_t *)p_cp;

        for (l = 0; l < DS_DSPARK_LAYERS; l++) {
            DsLayerWeights *lw = &ck->weights.dspark_layers[l];
            char key[96], pfx[32];
            const void *p = NULL;
            const DsMayaTrunkEntry *ew = NULL;
            snprintf(pfx, sizeof(pfx), "mtp.%d", l);

            MBIND_V("hc_attn_fn",    24u * 4u * (size_t)ck->cfg.dim * 4u, const float *, hc_attn_fn);
            MBIND_V("hc_attn_scale", 3u * 4u,                             const float *, hc_attn_scale);
            MBIND_V("hc_attn_base",  24u * 4u,                            const float *, hc_attn_base);
            MBIND_V("hc_ffn_fn",     24u * 4u * (size_t)ck->cfg.dim * 4u, const float *, hc_ffn_fn);
            MBIND_V("hc_ffn_scale",  3u * 4u,                             const float *, hc_ffn_scale);
            MBIND_V("hc_ffn_base",   24u * 4u,                            const float *, hc_ffn_base);

            MBIND_V("attn_norm.weight",    (size_t)ck->cfg.dim * 2u,         const uint16_t *, attn_norm_bf16);
            MBIND_M("attn.wq_a",           wq_a);
            MBIND_V("attn.q_norm.weight",  (size_t)ck->cfg.q_lora_rank * 2u, const uint16_t *, q_norm_bf16);
            MBIND_M("attn.wq_b",           wq_b);
            MBIND_M("attn.wkv",            wkv);
            MBIND_V("attn.kv_norm.weight", (size_t)ck->cfg.head_dim * 2u,    const uint16_t *, kv_norm_bf16);
            MBIND_M("attn.wo_a",           wo_a);
            MBIND_M("attn.wo_b",           wo_b);
            MBIND_V("attn.attn_sink",      (size_t)ck->cfg.q_heads * 4u,     const float *,    attn_sink_f32);

            MBIND_V("ffn_norm.weight",       (size_t)ck->cfg.dim * 2u,              const uint16_t *, ffn_norm_bf16);
            MBIND_M("ffn.shared_experts.w1", shared_w1);
            MBIND_M("ffn.shared_experts.w3", shared_w3);
            MBIND_M("ffn.shared_experts.w2", shared_w2);
            MBIND_M("ffn.gate",              router_gate);
            MBIND_V("ffn.gate.bias",         (size_t)ck->cfg.dspark_n_experts * 4u, const float *,    router_bias_f32);

            snprintf(key, sizeof(key), "%s.ffn.experts_packed", pfx);
            ew = ds_find_maya_entry(ck, key);
            if (!ew) {
                snprintf(err, err_cap, "missing %s in trunk.bin", key);
                ds_checkpoint_close(ck);
                return -1;
            }
            {
                size_t w1_b = (size_t)ck->cfg.inter * (size_t)(ck->cfg.dim / 2);
                size_t sc1_b = (size_t)ck->cfg.inter * (size_t)(ck->cfg.dim / 32);
                lw->has_moe = 1;
                lw->qtype_routed_gu = DS_QT_FP4_UE8M0;
                lw->qtype_routed_dn = DS_QT_FP4_UE8M0;
                lw->expert_stride_bytes = 3u * w1_b;
                lw->expert_scale_stride = 3u * sc1_b;
                lw->w3_byte_off = w1_b;
                lw->w2_byte_off = 2u * w1_b;
                lw->w3_scale_off = sc1_b;
                lw->w2_scale_off = 2u * sc1_b;
                lw->host_experts_w = ck->maya_trunk_base + ew->w_off;
                lw->host_experts_sc = ck->maya_trunk_base + ew->s_off;
            }
        }
        #undef MBIND_V
        #undef MBIND_M
    }

    return 0;
}

static inline int ds_dir_is_maya_checkpoint(const char *model_dir) {
    char path[512];
    struct stat st;
    snprintf(path, sizeof(path), "%s/maya-header.bin", model_dir);
    return stat(path, &st) == 0;
}

static inline void ds_checkpoint_drop_page_cache(const DsLoadedCheckpoint *ck) {
    int i;
    if (!ck) return;
    for (i = 0; i < ck->n_shards; i++) {
        if (ck->shards[i].base && ck->shards[i].size > 0) {
            (void)posix_madvise((void *)(uintptr_t)ck->shards[i].base, ck->shards[i].size, POSIX_MADV_DONTNEED);
        }
    }
}

typedef struct {
    const uint8_t *base;
    size_t len;
    int tid;
    int n_threads;
    uint64_t sink;
} DsPrefaultTask;

static void *ds_prefault_worker(void *arg) {
    DsPrefaultTask *t = (DsPrefaultTask *)arg;
    size_t chunk = (t->len + (size_t)t->n_threads - 1u) / (size_t)t->n_threads;
    size_t s = ((size_t)t->tid * chunk) & ~(size_t)4095u;
    size_t e = ((size_t)(t->tid + 1) * chunk);
    uint64_t acc = 0;
    if (e > t->len) e = t->len;
    if (s < e) {
        const volatile uint8_t *vp = (const volatile uint8_t *)t->base;
        (void)posix_madvise((void *)(uintptr_t)(t->base + s), e - s, POSIX_MADV_SEQUENTIAL);
        for (size_t off = s; off < e; off += 4096u) {
            acc += (uint64_t)vp[off];
        }
    }
    t->sink = acc;
    return NULL;
}

static inline void ds_checkpoint_prefault_pp_engram(DsLoadedCheckpoint *ck, int l_start, int l_end) {
    int i, l;
    if (!ck) return;
    /* Unmap temporary host packed expert copies already uploaded to GPU HBM3 (~65 GiB on PP=4). */
    for (i = 0; i < DS_MAX_LAYERS; i++) {
        if (ck->packed_experts_w[i])  { munmap(ck->packed_experts_w[i], ck->packed_experts_w_len[i]);   ck->packed_experts_w[i] = NULL;  ck->packed_experts_w_len[i] = 0; }
        if (ck->packed_experts_sc[i]) { munmap(ck->packed_experts_sc[i], ck->packed_experts_sc_len[i]); ck->packed_experts_sc[i] = NULL; ck->packed_experts_sc_len[i] = 0; }
    }
    for (i = 0; i < DS_DSPARK_LAYERS; i++) {
        if (ck->packed_dspark_w[i])  { munmap(ck->packed_dspark_w[i], ck->packed_dspark_w_len[i]);   ck->packed_dspark_w[i] = NULL;  ck->packed_dspark_w_len[i] = 0; }
        if (ck->packed_dspark_sc[i]) { munmap(ck->packed_dspark_sc[i], ck->packed_dspark_sc_len[i]); ck->packed_dspark_sc[i] = NULL; ck->packed_dspark_sc_len[i] = 0; }
    }
    ds_checkpoint_drop_page_cache(ck);
    for (l = l_start; l < l_end; l++) {
        const DsLayerWeights *lw = &ck->weights.layers[l];
        if (!lw->has_engram || !lw->host_engram_table || lw->host_engram_bytes == 0) continue;
        const uint8_t *bases[2] = { lw->host_engram_table, lw->host_engram_scales };
        size_t lens[2] = { lw->host_engram_bytes, lw->host_engram_scales_bytes };
        for (int bi = 0; bi < 2; bi++) {
            if (!bases[bi] || lens[bi] == 0) continue;
            pthread_t th[8];
            DsPrefaultTask tasks[8];
            for (int t = 0; t < 8; t++) {
                tasks[t].base = bases[bi];
                tasks[t].len = lens[bi];
                tasks[t].tid = t;
                tasks[t].n_threads = 8;
                tasks[t].sink = 0;
                pthread_create(&th[t], NULL, ds_prefault_worker, &tasks[t]);
            }
            volatile uint64_t guard = 0;
            for (int t = 0; t < 8; t++) {
                pthread_join(th[t], NULL);
                guard += tasks[t].sink;
            }
            (void)guard;
        }
    }
}

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_DEEPSEEK_V41_CUDA_LOADER_H */
