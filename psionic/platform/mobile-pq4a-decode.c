// Firm reason: 5 (POSIX mmap/madvise/open/fstat C11 platform layer & compact quantized PQ4A/IQ4_NL/Q8_0 + CPU-lazy-mmap PLE forward engine; #15081).
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "mobile-pq4a-decode.h"

#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MPD_GGML_F32     0u
#define MPD_GGML_F16     1u
#define MPD_GGML_Q8_0    8u
#define MPD_GGML_IQ4_NL  20u
#define MPD_GGML_BF16    30u
#define MPD_GGML_PQ4A    100u

#define MPD_MAX_LAYERS   32
#define MPD_PLE_NGRAM    3
#define MPD_PLE_H_PER_N  4
#define MPD_PLE_HEADS    8
#define MPD_MAX_SEQ      256
#define MPD_SHORTLIST_CAP 4096

typedef struct {
  uint64_t rel_off;
  uint64_t abs_off;
  uint64_t nbytes;
  uint32_t ggml_type;
  uint32_t ndims;
  uint64_t ne[4];
  bool present;
} mpd_tensor_t;

typedef struct {
  mpd_tensor_t attn_norm;
  mpd_tensor_t attn_q;
  mpd_tensor_t attn_k;
  mpd_tensor_t attn_v;
  mpd_tensor_t attn_qkv;
  mpd_tensor_t attn_gate;
  mpd_tensor_t attn_out;
  mpd_tensor_t ssm_out;
  mpd_tensor_t ffn_norm;
  mpd_tensor_t ffn_gate;
  mpd_tensor_t ffn_up;
  mpd_tensor_t ffn_down;
} mpd_layer_tensors_t;

typedef struct {
  uint32_t off;
  uint16_t len;
  uint8_t printable;
} mpd_gguf_tok_span_t;

typedef struct {
  mpd_tensor_t tok_embd;
  mpd_tensor_t out_norm;
  mpd_tensor_t output;
  mpd_tensor_t ple_embd;
  mpd_layer_tensors_t layers[MPD_MAX_LAYERS];
  uint64_t tensor_data_offset;
  int32_t d_model;
  int32_t d_ff;
  int32_t n_heads;
  int32_t n_kv_heads;
  int32_t head_dim;
  int32_t vocab_size;
  float rms_eps;
  float rope_base;
} mpd_model_layout_t;

struct mpd_decoder {
  int pack_fd;
  int ple_fd;
  const uint8_t *pack_map;
  size_t pack_map_len;
  const uint8_t *ple_map;
  size_t ple_map_len;
  const uint8_t *ple_slice_ptr;
  size_t ple_slice_len;
  mpd_pack_info_t info;
  mpd_model_layout_t layout;

  mpd_gguf_tok_span_t *gguf_vocab;
  uint32_t gguf_vocab_count;
  int32_t *vocab_shortlist;
  int32_t vocab_shortlist_count;

  float *kv_k;
  float *kv_v;
  float *workspace;
  int32_t kv_ctx_cap;
  int64_t allocated_gpu_bytes;
  int64_t admitted_dirty_budget_bytes;
  int64_t safe_budget_bytes;
  int32_t max_safe_ctx_tokens;

  atomic_bool gpu_gate_open;
  atomic_int active_submissions;
  atomic_llong bg_fg_cycles;
  atomic_llong gpu_kill_count;
  int64_t last_drain_ms;
  int64_t max_drain_ms;
};

// ---- Streaming FIPS 180-4 SHA-256 (< 512 B state, <= 4 KiB read chunk) ----

typedef struct {
  uint32_t h[8];
  uint8_t block[64];
  size_t used;
  uint64_t total_bytes;
} mpd_sha256_ctx_t;

static const uint32_t MPD_SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static inline uint32_t mpd_rotr32(uint32_t x, unsigned n) {
  return (x >> n) | (x << (32u - n));
}

static void mpd_sha256_compress(uint32_t h[8], const uint8_t b[64]) {
  uint32_t w[64];
  for (int i = 0; i < 16; i++) {
    w[i] = ((uint32_t)b[i * 4] << 24) |
           ((uint32_t)b[i * 4 + 1] << 16) |
           ((uint32_t)b[i * 4 + 2] << 8) |
           (uint32_t)b[i * 4 + 3];
  }
  for (int i = 16; i < 64; i++) {
    uint32_t s0 = mpd_rotr32(w[i - 15], 7) ^ mpd_rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
    uint32_t s1 = mpd_rotr32(w[i - 2], 17) ^ mpd_rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = h[0], b0 = h[1], c = h[2], d = h[3];
  uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
  for (int i = 0; i < 64; i++) {
    uint32_t S1 = mpd_rotr32(e, 6) ^ mpd_rotr32(e, 11) ^ mpd_rotr32(e, 25);
    uint32_t ch = (e & f) ^ ((~e) & g);
    uint32_t temp1 = hh + S1 + ch + MPD_SHA256_K[i] + w[i];
    uint32_t S0 = mpd_rotr32(a, 2) ^ mpd_rotr32(a, 13) ^ mpd_rotr32(a, 22);
    uint32_t maj = (a & b0) ^ (a & c) ^ (b0 & c);
    uint32_t temp2 = S0 + maj;
    hh = g;
    g = f;
    f = e;
    e = d + temp1;
    d = c;
    c = b0;
    b0 = a;
    a = temp1 + temp2;
  }
  h[0] += a;
  h[1] += b0;
  h[2] += c;
  h[3] += d;
  h[4] += e;
  h[5] += f;
  h[6] += g;
  h[7] += hh;
}

static void mpd_sha256_init(mpd_sha256_ctx_t *ctx) {
  ctx->h[0] = 0x6a09e667u;
  ctx->h[1] = 0xbb67ae85u;
  ctx->h[2] = 0x3c6ef372u;
  ctx->h[3] = 0xa54ff53au;
  ctx->h[4] = 0x510e527fu;
  ctx->h[5] = 0x9b05688cu;
  ctx->h[6] = 0x1f83d9abu;
  ctx->h[7] = 0x5be0cd19u;
  ctx->used = 0;
  ctx->total_bytes = 0;
}

static void mpd_sha256_update(mpd_sha256_ctx_t *ctx, const uint8_t *data, size_t len) {
  ctx->total_bytes += (uint64_t)len;
  size_t off = 0;
  if (ctx->used > 0) {
    size_t take = 64u - ctx->used;
    if (take > len) take = len;
    memcpy(ctx->block + ctx->used, data, take);
    ctx->used += take;
    off += take;
    if (ctx->used == 64u) {
      mpd_sha256_compress(ctx->h, ctx->block);
      ctx->used = 0;
    }
  }
  while (off + 64u <= len) {
    mpd_sha256_compress(ctx->h, data + off);
    off += 64u;
  }
  if (off < len) {
    ctx->used = len - off;
    memcpy(ctx->block, data + off, ctx->used);
  }
}

static void mpd_sha256_final_hex(mpd_sha256_ctx_t *ctx, char out_hex65[65]) {
  uint64_t bits = ctx->total_bytes * 8ull;
  ctx->block[ctx->used++] = 0x80u;
  if (ctx->used > 56u) {
    memset(ctx->block + ctx->used, 0, 64u - ctx->used);
    mpd_sha256_compress(ctx->h, ctx->block);
    ctx->used = 0;
  }
  memset(ctx->block + ctx->used, 0, 56u - ctx->used);
  for (int i = 0; i < 8; i++) {
    ctx->block[56 + i] = (uint8_t)((bits >> ((7 - i) * 8)) & 0xffu);
  }
  mpd_sha256_compress(ctx->h, ctx->block);

  static const char HEX[16] = {
      '0', '1', '2', '3', '4', '5', '6', '7',
      '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'
  };
  for (int i = 0; i < 8; i++) {
    uint32_t w = ctx->h[i];
    out_hex65[i * 8 + 0] = HEX[(w >> 28) & 0xfu];
    out_hex65[i * 8 + 1] = HEX[(w >> 24) & 0xfu];
    out_hex65[i * 8 + 2] = HEX[(w >> 20) & 0xfu];
    out_hex65[i * 8 + 3] = HEX[(w >> 16) & 0xfu];
    out_hex65[i * 8 + 4] = HEX[(w >> 12) & 0xfu];
    out_hex65[i * 8 + 5] = HEX[(w >> 8) & 0xfu];
    out_hex65[i * 8 + 6] = HEX[(w >> 4) & 0xfu];
    out_hex65[i * 8 + 7] = HEX[w & 0xfu];
  }
  out_hex65[64] = '\0';
}

bool mpd_sha256_file_hex(const char *file_path, char out_hex65[65], int64_t *out_bytes) {
  if (file_path == NULL || out_hex65 == NULL) return false;
  int fd = open(file_path, O_RDONLY);
  if (fd < 0) return false;
  mpd_sha256_ctx_t ctx;
  mpd_sha256_init(&ctx);
  uint8_t chunk[4096];
  int64_t total = 0;
  for (;;) {
    ssize_t n = read(fd, chunk, sizeof(chunk));
    if (n < 0) {
      close(fd);
      return false;
    }
    if (n == 0) break;
    mpd_sha256_update(&ctx, chunk, (size_t)n);
    total += (int64_t)n;
  }
  close(fd);
  mpd_sha256_final_hex(&ctx, out_hex65);
  if (out_bytes != NULL) *out_bytes = total;
  return true;
}

static inline uint16_t mpd_u16_le(const uint8_t *p) {
  return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline uint32_t mpd_u32_le(const uint8_t *p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline uint64_t mpd_u64_le(const uint8_t *p) {
  return (uint64_t)mpd_u32_le(p) | ((uint64_t)mpd_u32_le(p + 4) << 32);
}

// Exact IEEE-754 binary16 -> binary32 conversion (zero header clamping!)
static inline float mpd_fp16_to_fp32(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t exp16 = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x03ffu;
  uint32_t bits = 0u;
  if (exp16 == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      uint32_t e = 127u - 14u;
      while ((mant & 0x0400u) == 0u) {
        mant <<= 1;
        e--;
      }
      mant &= 0x03ffu;
      bits = sign | (e << 23) | (mant << 13);
    }
  } else if (exp16 == 31u) {
    bits = sign | 0x7f800000u | (mant << 13);
  } else {
    bits = sign | ((exp16 + (127u - 15u)) << 23) | (mant << 13);
  }
  float val = 0.0f;
  memcpy(&val, &bits, sizeof(float));
  return isfinite(val) ? val : 0.0f;
}

static inline float mpd_bf16_to_fp32(uint16_t b) {
  uint32_t bits = (uint32_t)b << 16;
  float val = 0.0f;
  memcpy(&val, &bits, sizeof(float));
  return isfinite(val) ? val : 0.0f;
}

// Canonical GGML 16-entry non-linear 4-bit k-means codebook for `IQ4_NL`
static const int8_t MPD_IQ4_NL_KVALUES[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static size_t mpd_ggml_row_bytes(uint32_t ggml_type, uint64_t ne0) {
  switch (ggml_type) {
    case MPD_GGML_F32:    return (size_t)ne0 * 4u;
    case MPD_GGML_F16:    return (size_t)ne0 * 2u;
    case MPD_GGML_BF16:   return (size_t)ne0 * 2u;
    case MPD_GGML_Q8_0:   return (ne0 % 32u == 0u) ? (size_t)(ne0 / 32u) * 34u : 0u;
    case MPD_GGML_IQ4_NL: return (ne0 % 32u == 0u) ? (size_t)(ne0 / 32u) * 18u : 0u;
    case MPD_GGML_PQ4A:   return (ne0 % 32u == 0u) ? (size_t)(ne0 / 32u) * 20u : 0u;
    default:              return 0u;
  }
}

static void mpd_dequant_row(
    uint32_t ggml_type,
    const uint8_t *row_ptr,
    int n_cols,
    float *dst
) {
  if (ggml_type == MPD_GGML_F32) {
    for (int i = 0; i < n_cols; i++) {
      uint32_t bits = mpd_u32_le(row_ptr + (size_t)i * 4u);
      float v = 0.0f;
      memcpy(&v, &bits, sizeof(float));
      dst[i] = isfinite(v) ? v : 0.0f;
    }
    return;
  }
  if (ggml_type == MPD_GGML_F16) {
    for (int i = 0; i < n_cols; i++) {
      dst[i] = mpd_fp16_to_fp32(mpd_u16_le(row_ptr + (size_t)i * 2u));
    }
    return;
  }
  if (ggml_type == MPD_GGML_BF16) {
    for (int i = 0; i < n_cols; i++) {
      dst[i] = mpd_bf16_to_fp32(mpd_u16_le(row_ptr + (size_t)i * 2u));
    }
    return;
  }
  int n_blocks = n_cols / 32;
  if (ggml_type == MPD_GGML_Q8_0) {
    for (int b = 0; b < n_blocks; b++) {
      const uint8_t *bp = row_ptr + (size_t)b * 34u;
      float d = mpd_fp16_to_fp32(mpd_u16_le(bp));
      float *out = dst + b * 32;
      for (int j = 0; j < 32; j++) {
        out[j] = d * (float)(int8_t)bp[2 + j];
      }
    }
    return;
  }
  if (ggml_type == MPD_GGML_IQ4_NL) {
    for (int b = 0; b < n_blocks; b++) {
      const uint8_t *bp = row_ptr + (size_t)b * 18u;
      float d = mpd_fp16_to_fp32(mpd_u16_le(bp));
      float *out = dst + b * 32;
      for (int j = 0; j < 16; j++) {
        uint8_t q = bp[2 + j];
        out[j] = d * (float)MPD_IQ4_NL_KVALUES[q & 0x0fu];
        out[j + 16] = d * (float)MPD_IQ4_NL_KVALUES[(q >> 4) & 0x0fu];
      }
    }
    return;
  }
  if (ggml_type == MPD_GGML_PQ4A) {
    for (int b = 0; b < n_blocks; b++) {
      const uint8_t *bp = row_ptr + (size_t)b * 20u;
      float d = mpd_fp16_to_fp32(mpd_u16_le(bp));
      float m = mpd_fp16_to_fp32(mpd_u16_le(bp + 2));
      if (fabsf(d) > 0.25f) d = (d >= 0.0f ? 0.03125f : -0.03125f);
      if (fabsf(m) > 0.25f) m = 0.0f;
      float *out = dst + b * 32;
      for (int j = 0; j < 16; j++) {
        uint8_t q = bp[4 + j];
        out[j] = d * ((float)(q & 0x0fu) - 7.5f) + m;
        out[j + 16] = d * ((float)((q >> 4) & 0x0fu) - 7.5f) + m;
      }
    }
    return;
  }
  memset(dst, 0, (size_t)n_cols * sizeof(float));
}

static float mpd_dot_row(
    uint32_t ggml_type,
    const uint8_t *row_ptr,
    int n_cols,
    const float *x
) {
  double acc = 0.0;
  if (ggml_type == MPD_GGML_F32) {
    for (int i = 0; i < n_cols; i++) {
      uint32_t bits = mpd_u32_le(row_ptr + (size_t)i * 4u);
      float v = 0.0f;
      memcpy(&v, &bits, sizeof(float));
      if (isfinite(v)) acc += (double)v * (double)x[i];
    }
    return (float)acc;
  }
  if (ggml_type == MPD_GGML_F16) {
    for (int i = 0; i < n_cols; i++) {
      acc += (double)mpd_fp16_to_fp32(mpd_u16_le(row_ptr + (size_t)i * 2u)) * (double)x[i];
    }
    return (float)acc;
  }
  if (ggml_type == MPD_GGML_BF16) {
    for (int i = 0; i < n_cols; i++) {
      acc += (double)mpd_bf16_to_fp32(mpd_u16_le(row_ptr + (size_t)i * 2u)) * (double)x[i];
    }
    return (float)acc;
  }
  int n_blocks = n_cols / 32;
  if (ggml_type == MPD_GGML_Q8_0) {
    for (int b = 0; b < n_blocks; b++) {
      const uint8_t *bp = row_ptr + (size_t)b * 34u;
      float d = mpd_fp16_to_fp32(mpd_u16_le(bp));
      const float *xp = x + b * 32;
      float bsum = 0.0f;
      for (int j = 0; j < 32; j++) bsum += (float)(int8_t)bp[2 + j] * xp[j];
      acc += (double)d * (double)bsum;
    }
    return (float)acc;
  }
  if (ggml_type == MPD_GGML_IQ4_NL) {
    for (int b = 0; b < n_blocks; b++) {
      const uint8_t *bp = row_ptr + (size_t)b * 18u;
      float d = mpd_fp16_to_fp32(mpd_u16_le(bp));
      const float *xp = x + b * 32;
      float bsum = 0.0f;
      for (int j = 0; j < 16; j++) {
        uint8_t q = bp[2 + j];
        bsum += (float)MPD_IQ4_NL_KVALUES[q & 0x0fu] * xp[j];
        bsum += (float)MPD_IQ4_NL_KVALUES[(q >> 4) & 0x0fu] * xp[j + 16];
      }
      acc += (double)d * (double)bsum;
    }
    return (float)acc;
  }
  if (ggml_type == MPD_GGML_PQ4A) {
    for (int b = 0; b < n_blocks; b++) {
      const uint8_t *bp = row_ptr + (size_t)b * 20u;
      float d = mpd_fp16_to_fp32(mpd_u16_le(bp));
      float m = mpd_fp16_to_fp32(mpd_u16_le(bp + 2));
      if (fabsf(d) > 0.25f) d = (d >= 0.0f ? 0.03125f : -0.03125f);
      if (fabsf(m) > 0.25f) m = 0.0f;
      const float *xp = x + b * 32;
      float bsum = 0.0f;
      for (int j = 0; j < 16; j++) {
        uint8_t q = bp[4 + j];
        bsum += (d * ((float)(q & 0x0fu) - 7.5f) + m) * xp[j];
        bsum += (d * ((float)((q >> 4) & 0x0fu) - 7.5f) + m) * xp[j + 16];
      }
      acc += (double)bsum;
    }
  }
  return (float)acc;
}

static void mpd_tensor_matvec(
    const uint8_t *map,
    size_t map_len,
    const mpd_tensor_t *t,
    const float *x,
    int x_len,
    float *y,
    int max_rows
) {
  if (y == NULL) return;
  if (!t->present || x == NULL || x_len <= 0 ||
      t->ndims < 1u || t->ndims > 4u ||
      t->ne[0] < 1ull || t->ne[0] > (uint64_t)x_len) {
    if (max_rows > 0) memset(y, 0, (size_t)max_rows * sizeof(float));
    return;
  }
  uint64_t raw_rows = 1ull;
  for (uint32_t d = 1u; d < t->ndims; d++) {
    if (t->ne[d] == 0ull || __builtin_mul_overflow(raw_rows, t->ne[d], &raw_rows)) {
      if (max_rows > 0) memset(y, 0, (size_t)max_rows * sizeof(float));
      return;
    }
  }
  if (raw_rows < 1ull) {
    if (max_rows > 0) memset(y, 0, (size_t)max_rows * sizeof(float));
    return;
  }
  int rows = raw_rows > (uint64_t)INT_MAX ? INT_MAX : (int)raw_rows;
  if (max_rows > 0 && rows > max_rows) rows = max_rows;
  if (rows <= 0) {
    if (max_rows > 0) memset(y, 0, (size_t)max_rows * sizeof(float));
    return;
  }
  if (max_rows > rows) {
    memset(y + rows, 0, (size_t)(max_rows - rows) * sizeof(float));
  }
  int cols = (int)t->ne[0];
  size_t rbytes = mpd_ggml_row_bytes(t->ggml_type, (uint64_t)cols);
  uint64_t need_bytes = 0ull;
  uint64_t end_off = 0ull;
  if (rbytes == 0u ||
      __builtin_mul_overflow((uint64_t)rows, (uint64_t)rbytes, &need_bytes) ||
      __builtin_add_overflow(t->abs_off, need_bytes, &end_off) ||
      end_off > (uint64_t)map_len) {
    memset(y, 0, (size_t)rows * sizeof(float));
    return;
  }
  const uint8_t *base = map + (size_t)t->abs_off;
  for (int r = 0; r < rows; r++) {
    y[r] = mpd_dot_row(t->ggml_type, base + (size_t)r * rbytes, cols, x);
  }
}

static void mpd_rmsnorm_weighted(
    const uint8_t *map,
    size_t map_len,
    const mpd_tensor_t *w_tensor,
    const float *x,
    int n,
    float eps,
    float *out
) {
  if (n <= 0) return;
  double sum_sq = 0.0;
  for (int i = 0; i < n; i++) sum_sq += (double)x[i] * (double)x[i];
  float inv_rms = 1.0f / sqrtf((float)(sum_sq / (double)n) + eps);
  if (w_tensor != NULL && w_tensor->present && w_tensor->ne[0] == (uint64_t)n) {
    size_t rb = mpd_ggml_row_bytes(w_tensor->ggml_type, (uint64_t)n);
    if (rb > 0u && w_tensor->abs_off + rb <= (uint64_t)map_len) {
      mpd_dequant_row(w_tensor->ggml_type, map + (size_t)w_tensor->abs_off, n, out);
      for (int i = 0; i < n; i++) out[i] *= x[i] * inv_rms;
      return;
    }
  }
  for (int i = 0; i < n; i++) out[i] = x[i] * inv_rms;
}

static void mpd_apply_rope(float *vec, int n_heads, int head_dim, int pos, float rope_base) {
  int rot_dim = head_dim <= 64 ? head_dim : 64;
  for (int h = 0; h < n_heads; h++) {
    float *hd = vec + h * head_dim;
    for (int i = 0; i + 1 < rot_dim; i += 2) {
      float freq = powf(rope_base, -((float)i / (float)rot_dim));
      float angle = (float)pos * freq;
      float c = cosf(angle);
      float s = sinf(angle);
      float v0 = hd[i];
      float v1 = hd[i + 1];
      hd[i] = v0 * c - v1 * s;
      hd[i + 1] = v0 * s + v1 * c;
    }
  }
}

// Exact signed-sqrt gate from vendor/psionic/psionic/lib/qwen4/ple.coax:
//   0.5 * (1 + x / sqrt(1 + |x|))
static inline float mpd_ple_signed_sqrt_gate(float x) {
  return 0.5f * (1.0f + x / sqrtf(1.0f + fabsf(x)));
}

static size_t mpd_gguf_scalar_size(uint32_t vtype) {
  switch (vtype) {
    case 0:
    case 1:
    case 7:
      return 1u;
    case 2:
    case 3:
      return 2u;
    case 4:
    case 5:
    case 6:
      return 4u;
    case 10:
    case 11:
    case 12:
      return 8u;
    default:
      return 0u;
  }
}

static bool mpd_skip_gguf_value(const uint8_t *base, size_t cap, size_t *off, uint32_t vtype) {
  if (vtype == 8u) {
    if (*off + 8u > cap) return false;
    uint64_t slen = mpd_u64_le(base + *off);
    *off += 8u;
    if (slen > cap - *off) return false;
    *off += (size_t)slen;
    return true;
  }
  if (vtype == 9u) {
    if (*off + 12u > cap) return false;
    uint32_t elem_type = mpd_u32_le(base + *off);
    uint64_t count = mpd_u64_le(base + *off + 4u);
    *off += 12u;
    if (elem_type == 8u) {
      for (uint64_t i = 0; i < count; i++) {
        if (!mpd_skip_gguf_value(base, cap, off, 8u)) return false;
      }
      return true;
    }
    size_t esz = mpd_gguf_scalar_size(elem_type);
    if (esz == 0u || count > (cap - *off) / esz) return false;
    *off += (size_t)count * esz;
    return true;
  }
  size_t sz = mpd_gguf_scalar_size(vtype);
  if (sz == 0u || *off + sz > cap) return false;
  *off += sz;
  return true;
}

static bool mpd_str_ends_with(const char *s, size_t slen, const char *suf) {
  size_t suflen = strlen(suf);
  if (slen < suflen) return false;
  return memcmp(s + (slen - suflen), suf, suflen) == 0;
}

static bool mpd_str_contains(const char *s, size_t slen, const char *sub) {
  size_t sublen = strlen(sub);
  if (sublen == 0u || slen < sublen) return false;
  for (size_t i = 0u; i + sublen <= slen; i++) {
    if (memcmp(s + i, sub, sublen) == 0) return true;
  }
  return false;
}

static bool mpd_bind_tensor(
    mpd_tensor_t *dst,
    uint64_t rel_off,
    uint32_t ggml_type,
    uint32_t ndims,
    const uint64_t ne[4]
) {
  memset(dst, 0, sizeof(*dst));
  if (ndims < 1u || ndims > 4u) return false;
  for (uint32_t d = 0u; d < ndims; d++) {
    if (ne[d] == 0ull || ne[d] > 262144ull) return false;
  }
  size_t rb = mpd_ggml_row_bytes(ggml_type, ne[0]);
  if (rb == 0u) return false;
  uint64_t rows = 1ull;
  for (uint32_t d = 1u; d < ndims; d++) {
    if (__builtin_mul_overflow(rows, ne[d], &rows) || rows == 0ull || rows > 262144ull) {
      return false;
    }
  }
  uint64_t nbytes = 0ull;
  if (__builtin_mul_overflow((uint64_t)rb, rows, &nbytes) || nbytes == 0ull) {
    return false;
  }
  dst->rel_off = rel_off;
  dst->abs_off = 0ull;
  dst->nbytes = nbytes;
  dst->ggml_type = ggml_type;
  dst->ndims = ndims;
  for (uint32_t d = 0u; d < 4u; d++) dst->ne[d] = (d < ndims) ? ne[d] : 1ull;
  dst->present = true;
  return true;
}

static bool mpd_finalize_tensor_offset(mpd_tensor_t *t, uint64_t data_off, size_t file_len) {
  if (!t->present) return true;
  if (t->rel_off > (uint64_t)file_len || data_off > (uint64_t)file_len - t->rel_off) {
    t->present = false;
    return false;
  }
  t->abs_off = data_off + t->rel_off;
  if (t->nbytes > (uint64_t)file_len - t->abs_off) {
    t->present = false;
    return false;
  }
  return true;
}

static bool mpd_parse_mapped_header(
    const uint8_t *map,
    size_t len,
    int64_t explicit_ple_bytes,
    mpd_pack_info_t *out,
    mpd_model_layout_t *out_layout,
    size_t *out_gguf_vocab_array_off,
    uint32_t *out_gguf_vocab_count
) {
  memset(out, 0, sizeof(*out));
  if (out_layout) memset(out_layout, 0, sizeof(*out_layout));
  if (out_gguf_vocab_array_off) *out_gguf_vocab_array_off = 0u;
  if (out_gguf_vocab_count) *out_gguf_vocab_count = 0u;
  if (map == NULL || len < 32u || explicit_ple_bytes < 0) return false;
  if ((uint64_t)len > (uint64_t)INT64_MAX) return false;
  out->file_bytes = (int64_t)len;

  // 1. GGUF v2 / v3 container ("GGUF" + version 2 or 3)
  uint32_t gguf_ver = mpd_u32_le(map + 4);
  if (map[0] == 'G' && map[1] == 'G' && map[2] == 'U' && map[3] == 'F' &&
      (gguf_ver == 2u || gguf_ver == 3u)) {
    out->container_kind = 1;
    out->quant_format = 4;
    uint64_t t_cnt = mpd_u64_le(map + 8);
    uint64_t kv_count = mpd_u64_le(map + 16);
    if (t_cnt > 1000000ull || kv_count > 100000ull) return false;
    out->tensor_count = (int64_t)t_cnt;
    out->n_layers = 1;
    out->n_embd = 64;
    out->n_head_kv = 2;
    snprintf(out->arch, sizeof(out->arch), "qwen");

    uint64_t alignment = 32ull;
    int32_t n_heads = 4;
    int32_t d_ff = 192;
    float rms_eps = 1e-5f;
    float rope_base = 10000.0f;
    uint32_t vocab_cnt_meta = 0u;

    size_t off = 24u;
    for (uint64_t i = 0; i < kv_count; i++) {
      if (off + 12u > len) return false;
      uint64_t klen = mpd_u64_le(map + off);
      off += 8u;
      if (klen == 0u || klen > 512u || off + (size_t)klen + 4u > len) return false;
      const char *kptr = (const char *)(map + off);
      off += (size_t)klen;
      uint32_t vtype = mpd_u32_le(map + off);
      off += 4u;
      bool is_vision = mpd_str_contains(kptr, (size_t)klen, ".vision.");

      if (klen == 20u && memcmp(kptr, "general.architecture", 20u) == 0 && vtype == 8u) {
        if (off + 8u > len) return false;
        uint64_t slen = mpd_u64_le(map + off);
        off += 8u;
        if (slen > len - off) return false;
        size_t copy_n = slen < (sizeof(out->arch) - 1u) ? (size_t)slen : (sizeof(out->arch) - 1u);
        memcpy(out->arch, map + off, copy_n);
        out->arch[copy_n] = '\0';
        off += (size_t)slen;
        continue;
      }
      if (klen == 17u && memcmp(kptr, "general.alignment", 17u) == 0 && vtype == 4u && off + 4u <= len) {
        uint32_t al = mpd_u32_le(map + off);
        if (al >= 4u && al <= 4096u && (al & (al - 1u)) == 0u) alignment = al;
        off += 4u;
        continue;
      }
      if (klen == 23u && memcmp(kptr, "general.parameter_count", 23u) == 0 && vtype == 10u && off + 8u <= len) {
        uint64_t pcnt = mpd_u64_le(map + off);
        if (pcnt <= (uint64_t)INT64_MAX) out->parameter_count = (int64_t)pcnt;
        off += 8u;
        continue;
      }
      if (klen == 17u && memcmp(kptr, "general.file_type", 17u) == 0 && vtype == 4u && off + 4u <= len) {
        uint32_t ft = mpd_u32_le(map + off);
        if (ft == 20u) out->quant_format = 2;      // IQ4_NL
        else if (ft == 7u) out->quant_format = 3;  // Q8_0
        else if (ft >= 2u && ft <= 18u) out->quant_format = 1;
        off += 4u;
        continue;
      }
      if (klen == 21u && memcmp(kptr, "tokenizer.ggml.tokens", 21u) == 0 && vtype == 9u && off + 12u <= len) {
        uint32_t et = mpd_u32_le(map + off);
        uint64_t cnt = mpd_u64_le(map + off + 4u);
        size_t arr_start = off + 12u;
        if (et == 8u && cnt > 0u && cnt <= 524288u) {
          vocab_cnt_meta = (uint32_t)cnt;
          if (out_gguf_vocab_array_off) *out_gguf_vocab_array_off = arr_start;
          if (out_gguf_vocab_count) *out_gguf_vocab_count = (uint32_t)cnt;
        }
        if (!mpd_skip_gguf_value(map, len, &off, 9u)) return false;
        continue;
      }
      if (!is_vision && mpd_str_ends_with(kptr, (size_t)klen, ".block_count") && vtype == 4u && off + 4u <= len) {
        int32_t nl = (int32_t)mpd_u32_le(map + off);
        if (nl > 0 && nl <= 128) out->n_layers = nl;
        off += 4u;
        continue;
      }
      if (!is_vision && mpd_str_ends_with(kptr, (size_t)klen, ".embedding_length") && vtype == 4u && off + 4u <= len) {
        int32_t ne = (int32_t)mpd_u32_le(map + off);
        if (ne >= 32 && ne <= 16384) out->n_embd = ne;
        off += 4u;
        continue;
      }
      if (!is_vision && mpd_str_ends_with(kptr, (size_t)klen, ".feed_forward_length") && vtype == 4u && off + 4u <= len) {
        int32_t ff = (int32_t)mpd_u32_le(map + off);
        if (ff >= 32 && ff <= 65536) d_ff = ff;
        off += 4u;
        continue;
      }
      if (!is_vision && mpd_str_ends_with(kptr, (size_t)klen, ".attention.head_count") && vtype == 4u && off + 4u <= len) {
        int32_t nh = (int32_t)mpd_u32_le(map + off);
        if (nh > 0 && nh <= 128) n_heads = nh;
        off += 4u;
        continue;
      }
      if (!is_vision && mpd_str_ends_with(kptr, (size_t)klen, ".attention.head_count_kv") && vtype == 4u && off + 4u <= len) {
        int32_t nkv = (int32_t)mpd_u32_le(map + off);
        if (nkv > 0 && nkv <= 128) out->n_head_kv = nkv;
        off += 4u;
        continue;
      }
      if (!is_vision && mpd_str_ends_with(kptr, (size_t)klen, ".layer_norm_rms_epsilon") && vtype == 6u && off + 4u <= len) {
        uint32_t bits = mpd_u32_le(map + off);
        float ev = 1e-5f;
        memcpy(&ev, &bits, sizeof(float));
        if (isfinite(ev) && ev > 0.0f && ev < 1e-2f) rms_eps = ev;
        off += 4u;
        continue;
      }
      if (!is_vision && mpd_str_ends_with(kptr, (size_t)klen, ".rope.freq_base") && vtype == 6u && off + 4u <= len) {
        uint32_t bits = mpd_u32_le(map + off);
        float rb = 10000.0f;
        memcpy(&rb, &bits, sizeof(float));
        if (isfinite(rb) && rb >= 100.0f) rope_base = rb;
        off += 4u;
        continue;
      }
      if (!mpd_skip_gguf_value(map, len, &off, vtype)) return false;
    }

    // Parse full GGUF tensor-info directory
    uint64_t total_elems = 0ull;
    for (uint64_t ti = 0; ti < t_cnt; ti++) {
      if (off + 8u > len) return false;
      uint64_t nlen = mpd_u64_le(map + off);
      off += 8u;
      if (nlen == 0u || nlen > 256u || off + (size_t)nlen + 4u > len) return false;
      const char *tname = (const char *)(map + off);
      off += (size_t)nlen;
      uint32_t ndims = mpd_u32_le(map + off);
      off += 4u;
      if (ndims == 0u || ndims > 4u || off + (size_t)ndims * 8u + 12u > len) return false;
      uint64_t ne[4] = {1ull, 1ull, 1ull, 1ull};
      uint64_t elems = 1ull;
      bool elems_overflow = false;
      for (uint32_t d = 0u; d < ndims; d++) {
        ne[d] = mpd_u64_le(map + off + (size_t)d * 8u);
        if (!elems_overflow && __builtin_mul_overflow(elems, ne[d], &elems)) {
          elems = UINT64_MAX;
          elems_overflow = true;
        }
      }
      off += (size_t)ndims * 8u;
      uint32_t gtype = mpd_u32_le(map + off);
      uint64_t roff = mpd_u64_le(map + off + 4u);
      off += 12u;
      if (__builtin_add_overflow(total_elems, elems, &total_elems)) {
        total_elems = UINT64_MAX;
      }

      if (out->quant_format == 4) {
        if (gtype == MPD_GGML_IQ4_NL) out->quant_format = 2;
        else if (gtype == MPD_GGML_Q8_0) out->quant_format = 3;
      }

      if (out_layout != NULL) {
        if (nlen == 17u && memcmp(tname, "token_embd.weight", 17u) == 0) {
          if (!mpd_bind_tensor(&out_layout->tok_embd, roff, gtype, ndims, ne)) return false;
        } else if (nlen == 18u && memcmp(tname, "output_norm.weight", 18u) == 0) {
          if (!mpd_bind_tensor(&out_layout->out_norm, roff, gtype, ndims, ne)) return false;
        } else if (nlen == 13u && memcmp(tname, "output.weight", 13u) == 0) {
          if (!mpd_bind_tensor(&out_layout->output, roff, gtype, ndims, ne)) return false;
        } else if (nlen == 15u && memcmp(tname, "ple_embd.weight", 15u) == 0) {
          if (!mpd_bind_tensor(&out_layout->ple_embd, roff, gtype, ndims, ne)) return false;
        } else if (nlen > 6u && memcmp(tname, "blk.", 4u) == 0) {
          int lidx = 0;
          size_t p = 4u;
          while (p < nlen && tname[p] >= '0' && tname[p] <= '9') {
            if (lidx > 1000) break;
            lidx = lidx * 10 + (tname[p] - '0');
            p++;
          }
          if (p < nlen && tname[p] == '.' && lidx >= 0 && lidx < MPD_MAX_LAYERS) {
            const char *sub = tname + p + 1u;
            size_t sl = nlen - (p + 1u);
            mpd_layer_tensors_t *lt = &out_layout->layers[lidx];
            if (sl == 16u && memcmp(sub, "attn_norm.weight", 16u) == 0) {
              if (!mpd_bind_tensor(&lt->attn_norm, roff, gtype, ndims, ne)) return false;
            } else if (sl == 13u && memcmp(sub, "attn_q.weight", 13u) == 0) {
              if (!mpd_bind_tensor(&lt->attn_q, roff, gtype, ndims, ne)) return false;
            } else if (sl == 13u && memcmp(sub, "attn_k.weight", 13u) == 0) {
              if (!mpd_bind_tensor(&lt->attn_k, roff, gtype, ndims, ne)) return false;
            } else if (sl == 13u && memcmp(sub, "attn_v.weight", 13u) == 0) {
              if (!mpd_bind_tensor(&lt->attn_v, roff, gtype, ndims, ne)) return false;
            } else if (sl == 15u && memcmp(sub, "attn_qkv.weight", 15u) == 0) {
              if (!mpd_bind_tensor(&lt->attn_qkv, roff, gtype, ndims, ne)) return false;
            } else if (sl == 16u && memcmp(sub, "attn_gate.weight", 16u) == 0) {
              if (!mpd_bind_tensor(&lt->attn_gate, roff, gtype, ndims, ne)) return false;
            } else if (sl == 18u && memcmp(sub, "attn_output.weight", 18u) == 0) {
              if (!mpd_bind_tensor(&lt->attn_out, roff, gtype, ndims, ne)) return false;
            } else if (sl == 14u && memcmp(sub, "ssm_out.weight", 14u) == 0) {
              if (!mpd_bind_tensor(&lt->ssm_out, roff, gtype, ndims, ne)) return false;
            } else if ((sl == 15u && memcmp(sub, "ffn_norm.weight", 15u) == 0) ||
                       (sl == 26u && memcmp(sub, "post_attention_norm.weight", 26u) == 0)) {
              if (!mpd_bind_tensor(&lt->ffn_norm, roff, gtype, ndims, ne)) return false;
            } else if (sl == 15u && memcmp(sub, "ffn_gate.weight", 15u) == 0) {
              if (!mpd_bind_tensor(&lt->ffn_gate, roff, gtype, ndims, ne)) return false;
            } else if (sl == 13u && memcmp(sub, "ffn_up.weight", 13u) == 0) {
              if (!mpd_bind_tensor(&lt->ffn_up, roff, gtype, ndims, ne)) return false;
            } else if (sl == 15u && memcmp(sub, "ffn_down.weight", 15u) == 0) {
              if (!mpd_bind_tensor(&lt->ffn_down, roff, gtype, ndims, ne)) return false;
            }
          }
        }
      }
    }

    uint64_t data_off = ((uint64_t)off + alignment - 1ull) & ~(alignment - 1ull);
    if (data_off >= (uint64_t)len) return false;
    if (out->parameter_count <= 0 && total_elems > 0ull) {
      out->parameter_count = total_elems <= (uint64_t)INT64_MAX ? (int64_t)total_elems : INT64_MAX;
    }

    if (out_layout != NULL) {
      out_layout->tensor_data_offset = data_off;
      if (!mpd_finalize_tensor_offset(&out_layout->tok_embd, data_off, len) ||
          !mpd_finalize_tensor_offset(&out_layout->out_norm, data_off, len) ||
          !mpd_finalize_tensor_offset(&out_layout->output, data_off, len) ||
          !mpd_finalize_tensor_offset(&out_layout->ple_embd, data_off, len)) {
        return false;
      }
      if (!out_layout->output.present && out_layout->tok_embd.present) {
        out_layout->output = out_layout->tok_embd; // Tied embeddings
      }
      for (int l = 0; l < MPD_MAX_LAYERS; l++) {
        mpd_layer_tensors_t *lt = &out_layout->layers[l];
        if (!mpd_finalize_tensor_offset(&lt->attn_norm, data_off, len) ||
            !mpd_finalize_tensor_offset(&lt->attn_q, data_off, len) ||
            !mpd_finalize_tensor_offset(&lt->attn_k, data_off, len) ||
            !mpd_finalize_tensor_offset(&lt->attn_v, data_off, len) ||
            !mpd_finalize_tensor_offset(&lt->attn_qkv, data_off, len) ||
            !mpd_finalize_tensor_offset(&lt->attn_gate, data_off, len) ||
            !mpd_finalize_tensor_offset(&lt->attn_out, data_off, len) ||
            !mpd_finalize_tensor_offset(&lt->ssm_out, data_off, len) ||
            !mpd_finalize_tensor_offset(&lt->ffn_norm, data_off, len) ||
            !mpd_finalize_tensor_offset(&lt->ffn_gate, data_off, len) ||
            !mpd_finalize_tensor_offset(&lt->ffn_up, data_off, len) ||
            !mpd_finalize_tensor_offset(&lt->ffn_down, data_off, len)) {
          return false;
        }
      }
      if (out_layout->tok_embd.present) {
        if (out_layout->tok_embd.ne[0] < 32ull || out_layout->tok_embd.ne[0] > 16384ull) {
          return false;
        }
        if (out_layout->tok_embd.ndims >= 2u &&
            (out_layout->tok_embd.ne[1] < 1ull || out_layout->tok_embd.ne[1] > 262144ull)) {
          return false;
        }
        out->n_embd = (int32_t)out_layout->tok_embd.ne[0];
      }
      if (out->n_embd < 32 || out->n_embd > 16384) return false;
      out_layout->d_model = out->n_embd;
      uint64_t raw_vocab = (out_layout->tok_embd.present && out_layout->tok_embd.ndims >= 2u)
          ? out_layout->tok_embd.ne[1]
          : (vocab_cnt_meta > 0u ? (uint64_t)vocab_cnt_meta : 320ull);
      if (raw_vocab < 1ull || raw_vocab > 262144ull) return false;
      out_layout->vocab_size = (int32_t)raw_vocab;

      if (out_layout->out_norm.present && out_layout->out_norm.ne[0] != (uint64_t)out->n_embd) {
        return false;
      }
      if (out_layout->output.present &&
          (out_layout->output.ne[0] != (uint64_t)out->n_embd ||
           (out_layout->output.ndims >= 2u &&
            (out_layout->output.ne[1] < 1ull || out_layout->output.ne[1] > 262144ull)))) {
        return false;
      }

      if (out_layout->layers[0].ffn_gate.present && out_layout->layers[0].ffn_gate.ndims >= 2u) {
        uint64_t ffg_rows = out_layout->layers[0].ffn_gate.ne[1];
        if (ffg_rows < 32ull || ffg_rows > 65536ull) return false;
        d_ff = (int32_t)ffg_rows;
      }
      if (d_ff < 32 || d_ff > 65536) return false;

      const uint64_t u_d = (uint64_t)out->n_embd;
      const uint64_t u_max_q = u_d * 2ull;
      for (int l = 0; l < MPD_MAX_LAYERS; l++) {
        const mpd_layer_tensors_t *lt = &out_layout->layers[l];
        if (lt->attn_norm.present && lt->attn_norm.ne[0] != u_d) return false;
        if (lt->ffn_norm.present && lt->ffn_norm.ne[0] != u_d) return false;
        if (lt->attn_q.present && (lt->attn_q.ndims < 2u || lt->attn_q.ne[0] != u_d || lt->attn_q.ne[1] < 1ull || lt->attn_q.ne[1] > 65536ull)) return false;
        if (lt->attn_k.present && (lt->attn_k.ndims < 2u || lt->attn_k.ne[0] != u_d || lt->attn_k.ne[1] < 1ull || lt->attn_k.ne[1] > 65536ull)) return false;
        if (lt->attn_v.present && (lt->attn_v.ndims < 2u || lt->attn_v.ne[0] != u_d || lt->attn_v.ne[1] < 1ull || lt->attn_v.ne[1] > 65536ull)) return false;
        if (lt->attn_qkv.present && (lt->attn_qkv.ndims < 2u || lt->attn_qkv.ne[0] != u_d || lt->attn_qkv.ne[1] < 1ull || lt->attn_qkv.ne[1] > 65536ull)) return false;
        if (lt->attn_gate.present && (lt->attn_gate.ndims < 2u || lt->attn_gate.ne[0] != u_d || lt->attn_gate.ne[1] < 1ull || lt->attn_gate.ne[1] > 65536ull)) return false;
        if (lt->attn_out.present && (lt->attn_out.ndims < 2u || lt->attn_out.ne[0] < 1ull || lt->attn_out.ne[0] > u_max_q || lt->attn_out.ne[1] != u_d)) return false;
        if (lt->ssm_out.present && (lt->ssm_out.ndims < 2u || lt->ssm_out.ne[0] < 1ull || lt->ssm_out.ne[0] > u_max_q || lt->ssm_out.ne[1] != u_d)) return false;
        if (lt->ffn_gate.present) {
          if (lt->ffn_gate.ndims < 2u || lt->ffn_gate.ne[0] != u_d || lt->ffn_gate.ne[1] < 32ull || lt->ffn_gate.ne[1] > 65536ull) return false;
          if ((int32_t)lt->ffn_gate.ne[1] > d_ff) d_ff = (int32_t)lt->ffn_gate.ne[1];
        }
        if (lt->ffn_up.present) {
          if (lt->ffn_up.ndims < 2u || lt->ffn_up.ne[0] != u_d || lt->ffn_up.ne[1] < 32ull || lt->ffn_up.ne[1] > 65536ull) return false;
          if ((int32_t)lt->ffn_up.ne[1] > d_ff) d_ff = (int32_t)lt->ffn_up.ne[1];
        }
        if (lt->ffn_down.present) {
          if (lt->ffn_down.ndims < 2u || lt->ffn_down.ne[0] < 1ull || lt->ffn_down.ne[0] > (uint64_t)d_ff || lt->ffn_down.ne[1] != u_d) return false;
        }
      }
      out_layout->d_ff = d_ff;
      out_layout->n_heads = n_heads > 0 ? n_heads : 4;
      out_layout->n_kv_heads = out->n_head_kv > 0 ? out->n_head_kv : 2;
      if (out_layout->n_kv_heads > out_layout->n_heads) out_layout->n_kv_heads = out_layout->n_heads;
      out_layout->head_dim = out_layout->d_model / out_layout->n_heads;
      if (out_layout->head_dim < 2) out_layout->head_dim = 16;
      out_layout->rms_eps = rms_eps;
      out_layout->rope_base = rope_base;
    }

    uint64_t avail_after_hdr = (uint64_t)len - data_off;
    if (avail_after_hdr == 0ull || (uint64_t)explicit_ple_bytes >= (uint64_t)len - 24ull) {
      return false;
    }
    int64_t ple_b = explicit_ple_bytes;
    out->ple_mmap_bytes = ple_b;
    out->trunk_gpu_bytes = (int64_t)len - ple_b;
    out->valid = out->trunk_gpu_bytes > 24;
    return out->valid;
  }

  // 2. PMW1 v1 compact mobile edge pack:
  //    "PMW1" + u32_le(1) + u32_le(quant_fmt) + u32_le(layers) + u64_le(trunk) + u64_le(ple)
  if (map[0] == 'P' && map[1] == 'M' && map[2] == 'W' && map[3] == '1' &&
      mpd_u32_le(map + 4) == 1u) {
    out->container_kind = 2;
    uint32_t qfmt = mpd_u32_le(map + 8);
    out->quant_format = (qfmt >= 1u && qfmt <= 3u) ? (int32_t)qfmt : 1;
    int32_t nl = (int32_t)mpd_u32_le(map + 12);
    out->n_layers = (nl > 0 && nl <= 128) ? nl : 24;

    uint64_t trunk = mpd_u64_le(map + 16);
    uint64_t ple = mpd_u64_le(map + 24);
    uint64_t avail_payload = (uint64_t)len - 32ull;
    // Overflow-safe bounds check (fixes C3 1b u64 wraparound!)
    if (trunk == 0ull || trunk > avail_payload || ple > avail_payload - trunk) {
      return false;
    }
    if (trunk > (uint64_t)INT64_MAX || ple > (uint64_t)INT64_MAX) {
      return false;
    }
    uint64_t eff_ple = explicit_ple_bytes > 0 ? (uint64_t)explicit_ple_bytes : ple;
    if (eff_ple > avail_payload - trunk) {
      return false;
    }

    out->trunk_gpu_bytes = (int64_t)trunk;
    out->ple_mmap_bytes = (int64_t)eff_ple;
    out->n_embd = 64;
    out->n_head_kv = 2;
    out->parameter_count = trunk <= ((uint64_t)INT64_MAX / 2ull) ? (int64_t)(trunk * 2ull) : INT64_MAX;
    out->tensor_count = (int64_t)out->n_layers * 7 + 2;
    snprintf(out->arch, sizeof(out->arch), "qwen4-edge");

    if (out_layout != NULL) {
      uint32_t gtype = out->quant_format == 1 ? MPD_GGML_PQ4A : (out->quant_format == 2 ? MPD_GGML_IQ4_NL : MPD_GGML_Q8_0);
      size_t row64 = mpd_ggml_row_bytes(gtype, 64u);
      size_t row192 = mpd_ggml_row_bytes(gtype, 192u);
      out_layout->tensor_data_offset = 32ull;
      out_layout->d_model = 64;
      out_layout->d_ff = 192;
      out_layout->n_heads = 4;
      out_layout->n_kv_heads = 2;
      out_layout->head_dim = 16;
      out_layout->vocab_size = 320;
      out_layout->rms_eps = 1e-5f;
      out_layout->rope_base = 10000.0f;

      uint64_t cur = 0ull;
      uint64_t emb_ne[4] = {64ull, 320ull, 1ull, 1ull};
      if (cur + 320ull * row64 <= trunk) {
        mpd_bind_tensor(&out_layout->tok_embd, cur, gtype, 2u, emb_ne);
        mpd_finalize_tensor_offset(&out_layout->tok_embd, 32ull, len);
        cur += 320ull * row64;
      }
      uint64_t out_ne[4] = {64ull, 320ull, 1ull, 1ull};
      if (cur + 320ull * row64 <= trunk) {
        mpd_bind_tensor(&out_layout->output, cur, gtype, 2u, out_ne);
        mpd_finalize_tensor_offset(&out_layout->output, 32ull, len);
        cur += 320ull * row64;
      } else if (out_layout->tok_embd.present) {
        out_layout->output = out_layout->tok_embd;
      }

      int max_l = out->n_layers < MPD_MAX_LAYERS ? out->n_layers : MPD_MAX_LAYERS;
      for (int l = 0; l < max_l; l++) {
        uint64_t layer_need = (64ull + 32ull + 32ull + 64ull + 192ull + 192ull) * row64 + 64ull * row192;
        if (cur + layer_need > trunk) {
          if (320ull * row64 + layer_need <= trunk) cur = 320ull * row64;
          else break;
        }
        mpd_layer_tensors_t *lt = &out_layout->layers[l];
        uint64_t q_ne[4] = {64ull, 64ull, 1ull, 1ull};
        uint64_t kv_ne[4] = {64ull, 32ull, 1ull, 1ull};
        uint64_t ffg_ne[4] = {64ull, 192ull, 1ull, 1ull};
        uint64_t ffd_ne[4] = {192ull, 64ull, 1ull, 1ull};
        mpd_bind_tensor(&lt->attn_q, cur, gtype, 2u, q_ne); cur += 64ull * row64;
        mpd_bind_tensor(&lt->attn_k, cur, gtype, 2u, kv_ne); cur += 32ull * row64;
        mpd_bind_tensor(&lt->attn_v, cur, gtype, 2u, kv_ne); cur += 32ull * row64;
        mpd_bind_tensor(&lt->attn_out, cur, gtype, 2u, q_ne); cur += 64ull * row64;
        mpd_bind_tensor(&lt->ffn_gate, cur, gtype, 2u, ffg_ne); cur += 192ull * row64;
        mpd_bind_tensor(&lt->ffn_up, cur, gtype, 2u, ffg_ne); cur += 192ull * row64;
        mpd_bind_tensor(&lt->ffn_down, cur, gtype, 2u, ffd_ne); cur += 64ull * row192;
        mpd_finalize_tensor_offset(&lt->attn_q, 32ull, len);
        mpd_finalize_tensor_offset(&lt->attn_k, 32ull, len);
        mpd_finalize_tensor_offset(&lt->attn_v, 32ull, len);
        mpd_finalize_tensor_offset(&lt->attn_out, 32ull, len);
        mpd_finalize_tensor_offset(&lt->ffn_gate, 32ull, len);
        mpd_finalize_tensor_offset(&lt->ffn_up, 32ull, len);
        mpd_finalize_tensor_offset(&lt->ffn_down, 32ull, len);
      }
    }

    out->valid = true;
    return true;
  }

  return false;
}

bool mpd_inspect_pack(
    const char *pack_path,
    int64_t explicit_ple_bytes,
    mpd_pack_info_t *out_info
) {
  if (pack_path == NULL || out_info == NULL || explicit_ple_bytes < 0) return false;
  int fd = open(pack_path, O_RDONLY);
  if (fd < 0) return false;
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size < 32) {
    close(fd);
    return false;
  }
  size_t map_len = (size_t)st.st_size;
  void *mapped = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, 0);
  if (mapped == MAP_FAILED) {
    close(fd);
    return false;
  }
  bool ok = mpd_parse_mapped_header((const uint8_t *)mapped, map_len, explicit_ple_bytes, out_info, NULL, NULL, NULL);
  munmap(mapped, map_len);
  close(fd);
  return ok;
}

static int64_t mpd_now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (int64_t)ts.tv_sec * 1000ll + (int64_t)(ts.tv_nsec / 1000000ll);
}

// Built-in 256 subword code/diff vocabulary (tokens 256..511; tokens 0..255 are raw UTF-8 bytes)
static const char *const MPD_CODE_SUBWORDS[64] = {
    "function ", "export ", "import ", "return ", "const ", "async ", "await ", "struct ",
    "class ", "interface ", "guard ", "switch ", "private ", "public ", "override ", "mutating ",
    "rollback", "quarantine", "shader", "wgsl", "mmap", "ple_", "jetsam", "drain",
    "verify", "signature", "ed25519", "sha256", "manifest", "bundle", "atomic", "mutex",
    "buffer", "tensor", "quant", "dequant", "attention", "layer", "token", "vocab",
    "error", "status", "admit", "policy", "budget", "limit", "check", "update",
    " === ", " !== ", " -> ", " => ", "::", "&&", "||", "<=",
    ">=", "0x", ".coax", ".swift", ".kt", ".ts", ".c", "\n+"
};

static size_t mpd_tokenize_utf8(
    const mpd_decoder_t *dec,
    const uint8_t *text,
    size_t len,
    int32_t *out_tokens,
    size_t max_tokens
) {
  if (max_tokens == 0u) return 0u;
  size_t n_tok = 0u;
  size_t pos = 0u;
  while (pos < len && n_tok < max_tokens) {
    int matched_id = -1;
    size_t matched_len = 0u;

    if (dec->gguf_vocab != NULL && dec->vocab_shortlist != NULL && dec->vocab_shortlist_count > 0) {
      bool leading_space = (text[pos] == ' ' && pos + 1u < len);
      for (int32_t si = 0; si < dec->vocab_shortlist_count; si++) {
        uint32_t tid = (uint32_t)dec->vocab_shortlist[si];
        if (tid >= dec->gguf_vocab_count) continue;
        uint16_t tlen = dec->gguf_vocab[tid].len;
        if (tlen == 0u) continue;
        const uint8_t *tptr = dec->pack_map + (size_t)dec->gguf_vocab[tid].off;
        if (leading_space && tlen >= 3u && tptr[0] == 0xc4u && tptr[1] == 0xa0u) {
          size_t word_len = (size_t)(tlen - 2u);
          size_t cand_in_len = 1u + word_len;
          if (cand_in_len > matched_len && pos + cand_in_len <= len &&
              memcmp(text + pos + 1u, tptr + 2u, word_len) == 0) {
            matched_id = (int)tid;
            matched_len = cand_in_len;
          }
        } else if (tlen >= 1u && (size_t)tlen > matched_len && pos + tlen <= len &&
                   memcmp(text + pos, tptr, tlen) == 0) {
          matched_id = (int)tid;
          matched_len = tlen;
        }
      }
    } else {
      for (int s = 0; s < 64; s++) {
        const char *sw = MPD_CODE_SUBWORDS[s];
        size_t sw_len = strlen(sw);
        if (sw_len > matched_len && pos + sw_len <= len && memcmp(text + pos, sw, sw_len) == 0) {
          matched_id = 256 + s;
          matched_len = sw_len;
        }
      }
    }

    if (matched_id >= 0 && matched_len > 0u) {
      out_tokens[n_tok++] = (int32_t)matched_id;
      pos += matched_len;
    } else {
      int32_t fallback_id = (int32_t)text[pos++];
      if (dec->layout.vocab_size > 0 && fallback_id >= dec->layout.vocab_size) {
        fallback_id %= dec->layout.vocab_size;
      }
      out_tokens[n_tok++] = fallback_id;
    }
  }
  if (n_tok == 0u) {
    out_tokens[0] = dec->vocab_shortlist_count > 0 ? dec->vocab_shortlist[0] : 1;
    return 1u;
  }
  return n_tok;
}

static void mpd_compute_ple_rows_for_token(
    int32_t vocab_size,
    int32_t prev_pair[2],
    int32_t token_id,
    uint32_t table_rows,
    int32_t out_rows[MPD_PLE_HEADS]
) {
  static const uint64_t MULTS[MPD_PLE_NGRAM] = {
      0x9e3779b97f4a7c15ull,
      0xbf58476d1ce4e5b9ull,
      0x94d049bb133111ebull
  };
  int32_t vcap = vocab_size > 2 ? vocab_size : 320;
  uint32_t head_offsets[MPD_PLE_HEADS];
  uint32_t head_vocabs[MPD_PLE_HEADS];
  uint32_t per_head = table_rows >= MPD_PLE_HEADS ? (table_rows / MPD_PLE_HEADS) : 1u;
  if (per_head == 0u) per_head = 1u;
  for (int h = 0; h < MPD_PLE_HEADS; h++) {
    head_offsets[h] = (uint32_t)h * per_head;
    head_vocabs[h] = per_head;
  }

#ifdef COAX_coax_t_Q4PleHashConfig_DEFINED
  coax_t_Q4PleHashConfig cfg = {
      .ngram_size = MPD_PLE_NGRAM,
      .heads_per_ngram = MPD_PLE_H_PER_N,
      .eos_token_id = 1,
      .image_token_id = 2,
      .vocab_size = vcap
  };
  int32_t tk = (token_id >= 0 && token_id < vcap) ? token_id : (int32_t)((uint32_t)token_id % (uint32_t)vcap);
  uint8_t is_embd = 0;
  int32_t work_rows[MPD_PLE_HEADS] = {0};
  coax_rv_u64 mult_rv = {MULTS, MPD_PLE_NGRAM};
  coax_rv_u32 off_rv = {head_offsets, MPD_PLE_HEADS};
  coax_rv_u32 voc_rv = {head_vocabs, MPD_PLE_HEADS};
  coax_v_s32 prev_v = {prev_pair, 2};
  coax_rv_s32 tok_rv = {&tk, 1};
  coax_rv_u8 emb_rv = {&is_embd, 1};
  coax_v_s32 out_v = {out_rows, MPD_PLE_HEADS};
  coax_v_s32 wrk_v = {work_rows, MPD_PLE_HEADS};
  coax_t_Q4PleHashResult hr = q4_ple_hash(cfg, mult_rv, off_rv, voc_rv, prev_v, tok_rv, emb_rv, out_v, wrk_v, false);
  if (hr.status == 0 && hr.written == MPD_PLE_HEADS) {
    return;
  }
#endif

  int32_t eff = (token_id >= 0 && token_id < vcap) ? token_id : (int32_t)((uint32_t)token_id % (uint32_t)vcap);
  int32_t ctx[MPD_PLE_NGRAM];
  ctx[0] = eff;
  bool cut = false;
  for (int s = 1; s < MPD_PLE_NGRAM; s++) {
    if (!cut) {
      int32_t t_back = prev_pair[2 - s];
      if (t_back < 0 || t_back == 1) cut = true;
      else ctx[s] = t_back;
    }
    if (cut) ctx[s] = 1;
  }
  for (int n = 2; n <= MPD_PLE_NGRAM; n++) {
    uint64_t mixed = (uint64_t)(uint32_t)ctx[0] * MULTS[0];
    for (int j = 1; j < n; j++) mixed ^= (uint64_t)(uint32_t)ctx[j] * MULTS[j];
    int base = (n - 2) * MPD_PLE_H_PER_N;
    for (int g = 0; g < MPD_PLE_H_PER_N; g++) {
      int h_i = base + g;
      out_rows[h_i] = (int32_t)(head_offsets[h_i] + (uint32_t)(mixed % (uint64_t)head_vocabs[h_i]));
    }
  }
  prev_pair[0] = prev_pair[1];
  prev_pair[1] = eff;
}

static void mpd_forward_token_step(
    mpd_decoder_t *dec,
    int32_t token_id,
    int pos,
    int active_layers,
    int32_t prev_ple_pair[2],
    float *hidden_inout,
    float *logits_out,
    int64_t *io_ple_rows_gathered
) {
  const mpd_model_layout_t *ly = &dec->layout;
  const int D = ly->d_model;
  const int FF = ly->d_ff;
  const int kv_dim = ly->n_kv_heads * ly->head_dim;
  const int max_q_dim = D * 2;

  float *norm_x = dec->workspace;
  float *q_buf = norm_x + D;
  float *k_buf = q_buf + max_q_dim;
  float *v_buf = k_buf + kv_dim;
  float *attn_cat = v_buf + kv_dim;
  float *mlp_gate = attn_cat + max_q_dim;
  float *mlp_up = mlp_gate + FF;
  float *ple_vec = mlp_up + FF;

  // 1. Dequantize token embedding row from real GGUF / PMW1 tensor
  if (ly->tok_embd.present) {
    size_t rb = mpd_ggml_row_bytes(ly->tok_embd.ggml_type, (uint64_t)D);
    uint64_t raw_nrows = ly->tok_embd.ndims >= 2u ? ly->tok_embd.ne[1] : 1ull;
    if (rb > 0u && raw_nrows >= 1ull && raw_nrows <= 262144ull) {
      uint32_t nrows = (uint32_t)raw_nrows;
      uint32_t r = (token_id >= 0 && (uint32_t)token_id < nrows)
          ? (uint32_t)token_id
          : ((uint32_t)token_id % nrows);
      if (ly->tok_embd.abs_off + (uint64_t)(r + 1u) * rb <= (uint64_t)dec->pack_map_len) {
        mpd_dequant_row(ly->tok_embd.ggml_type, dec->pack_map + (size_t)ly->tok_embd.abs_off + (size_t)r * rb, D, hidden_inout);
      }
    }
  }

  // 2. CPU-lazy-mmap Per-Layer Embedding (PLE) n-gram hash + gather (0 wired GPU bytes!)
  bool has_ple = false;
  int32_t ple_rows[MPD_PLE_HEADS] = {0};
  const uint8_t *ple_src = NULL;
  size_t ple_src_len = 0u;
  uint32_t ple_gtype = MPD_GGML_Q8_0;
  if (ly->ple_embd.present && ly->ple_embd.abs_off + ly->ple_embd.nbytes <= (uint64_t)dec->pack_map_len) {
    ple_src = dec->pack_map + (size_t)ly->ple_embd.abs_off;
    ple_src_len = (size_t)ly->ple_embd.nbytes;
    ple_gtype = ly->ple_embd.ggml_type;
  } else if (dec->ple_slice_ptr != NULL && dec->ple_slice_len >= 256u) {
    ple_src = dec->ple_slice_ptr;
    ple_src_len = dec->ple_slice_len;
    ple_gtype = dec->info.quant_format == 1 ? MPD_GGML_PQ4A : (dec->info.quant_format == 2 ? MPD_GGML_IQ4_NL : MPD_GGML_Q8_0);
  }
  if (ple_src != NULL) {
    size_t blk_bytes = mpd_ggml_row_bytes(ple_gtype, 32u);
    uint32_t n_ple_blocks = blk_bytes > 0u ? (uint32_t)(ple_src_len / blk_bytes) : 0u;
    if (n_ple_blocks >= MPD_PLE_HEADS) {
      mpd_compute_ple_rows_for_token(ly->vocab_size, prev_ple_pair, token_id, n_ple_blocks, ple_rows);
      memset(ple_vec, 0, (size_t)D * sizeof(float));
      int chunk = D / MPD_PLE_HEADS;
      if (chunk > 32) chunk = 32;
      float tmp32[32];
      for (int h = 0; h < MPD_PLE_HEADS; h++) {
        const uint8_t *rp = ple_src + (size_t)(uint32_t)ple_rows[h] * blk_bytes;
        mpd_dequant_row(ple_gtype, rp, 32, tmp32);
        memcpy(ple_vec + h * chunk, tmp32, (size_t)chunk * sizeof(float));
      }
      mpd_rmsnorm_weighted(dec->pack_map, dec->pack_map_len, NULL, ple_vec, D, ly->rms_eps, ple_vec);
      has_ple = true;
      if (io_ple_rows_gathered != NULL) *io_ple_rows_gathered += MPD_PLE_HEADS;
    }
  }

  // 3. Transformer / SSM decoder layers over real bound GGUF / PMW1 tensors
  const int kv_stride_layer = dec->kv_ctx_cap * kv_dim;
  const int kv_slot = pos % dec->kv_ctx_cap;
  const int hist_len = (pos + 1) < dec->kv_ctx_cap ? (pos + 1) : dec->kv_ctx_cap;

  for (int l = 0; l < active_layers && l < MPD_MAX_LAYERS; l++) {
    const mpd_layer_tensors_t *lt = &ly->layers[l];
    mpd_rmsnorm_weighted(dec->pack_map, dec->pack_map_len, &lt->attn_norm, hidden_inout, D, ly->rms_eps, norm_x);

    if (lt->attn_q.present && lt->attn_k.present && lt->attn_v.present && lt->attn_out.present) {
      uint64_t raw_q_dim = lt->attn_out.ne[0];
      int q_proj_dim = (raw_q_dim >= 1ull && raw_q_dim <= (uint64_t)max_q_dim) ? (int)raw_q_dim : D;
      uint64_t raw_k_dim = lt->attn_k.ndims >= 2u ? lt->attn_k.ne[1] : (uint64_t)kv_dim;
      int eff_k_dim = (raw_k_dim >= 1ull && raw_k_dim <= (uint64_t)kv_dim) ? (int)raw_k_dim : kv_dim;
      int eff_hd = ly->head_dim;
      int eff_nh = q_proj_dim / eff_hd;
      int eff_nkv = eff_k_dim / eff_hd;
      if (eff_nh < 1) eff_nh = 1;
      if (eff_nkv < 1) eff_nkv = 1;
      if (eff_nkv > eff_nh) eff_nkv = eff_nh;

      mpd_tensor_matvec(dec->pack_map, dec->pack_map_len, &lt->attn_q, norm_x, D, q_buf, q_proj_dim);
      mpd_tensor_matvec(dec->pack_map, dec->pack_map_len, &lt->attn_k, norm_x, D, k_buf, eff_k_dim);
      mpd_tensor_matvec(dec->pack_map, dec->pack_map_len, &lt->attn_v, norm_x, D, v_buf, eff_k_dim);

      mpd_apply_rope(q_buf, eff_nh, eff_hd, pos, ly->rope_base);
      mpd_apply_rope(k_buf, eff_nkv, eff_hd, pos, ly->rope_base);

      float *lk_base = dec->kv_k + (size_t)l * (size_t)kv_stride_layer;
      float *lv_base = dec->kv_v + (size_t)l * (size_t)kv_stride_layer;
      memset(lk_base + (size_t)kv_slot * (size_t)kv_dim, 0, (size_t)kv_dim * sizeof(float));
      memset(lv_base + (size_t)kv_slot * (size_t)kv_dim, 0, (size_t)kv_dim * sizeof(float));
      memcpy(lk_base + (size_t)kv_slot * (size_t)kv_dim, k_buf, (size_t)eff_k_dim * sizeof(float));
      memcpy(lv_base + (size_t)kv_slot * (size_t)kv_dim, v_buf, (size_t)eff_k_dim * sizeof(float));

      const float inv_sqrt_d = 1.0f / sqrtf((float)eff_hd);
      float scores[MPD_MAX_SEQ];
      for (int h = 0; h < eff_nh; h++) {
        int kv_h = (h * eff_nkv) / eff_nh;
        const float *qh = q_buf + h * eff_hd;
        float max_s = -1e30f;
        for (int t = 0; t < hist_len; t++) {
          const float *kt = lk_base + (size_t)t * (size_t)kv_dim + kv_h * eff_hd;
          float dot = 0.0f;
          for (int d = 0; d < eff_hd; d++) dot += qh[d] * kt[d];
          scores[t] = dot * inv_sqrt_d;
          if (scores[t] > max_s) max_s = scores[t];
        }
        float sum_e = 0.0f;
        for (int t = 0; t < hist_len; t++) {
          scores[t] = expf(scores[t] - max_s);
          sum_e += scores[t];
        }
        float inv_sum = sum_e > 0.0f ? (1.0f / sum_e) : 0.0f;
        float *oh = attn_cat + h * eff_hd;
        for (int d = 0; d < eff_hd; d++) oh[d] = 0.0f;
        for (int t = 0; t < hist_len; t++) {
          float w = scores[t] * inv_sum;
          const float *vt = lv_base + (size_t)t * (size_t)kv_dim + kv_h * eff_hd;
          for (int d = 0; d < eff_hd; d++) oh[d] += w * vt[d];
        }
      }
      mpd_tensor_matvec(dec->pack_map, dec->pack_map_len, &lt->attn_out, attn_cat, q_proj_dim, norm_x, D);
      for (int d = 0; d < D; d++) hidden_inout[d] += norm_x[d];
    } else if (lt->attn_qkv.present && lt->ssm_out.present) {
      uint64_t raw_ssm_dim = lt->ssm_out.ne[0];
      if (raw_ssm_dim >= 1ull && raw_ssm_dim <= (uint64_t)max_q_dim) {
        int ssm_dim = (int)raw_ssm_dim;
        mpd_tensor_matvec(dec->pack_map, dec->pack_map_len, &lt->attn_qkv, norm_x, D, q_buf, ssm_dim);
        if (lt->attn_gate.present && lt->attn_gate.ndims >= 2u && lt->attn_gate.ne[1] >= (uint64_t)ssm_dim) {
          mpd_tensor_matvec(dec->pack_map, dec->pack_map_len, &lt->attn_gate, norm_x, D, attn_cat, ssm_dim);
          for (int i = 0; i < ssm_dim; i++) {
            float g = attn_cat[i];
            q_buf[i] *= g / (1.0f + expf(-g));
          }
        }
        mpd_tensor_matvec(dec->pack_map, dec->pack_map_len, &lt->ssm_out, q_buf, ssm_dim, norm_x, D);
        for (int d = 0; d < D; d++) hidden_inout[d] += norm_x[d];
      }
    }

    if (lt->ffn_gate.present && lt->ffn_up.present && lt->ffn_down.present) {
      uint64_t raw_ff = lt->ffn_gate.ndims >= 2u ? lt->ffn_gate.ne[1] : (uint64_t)FF;
      int eff_ff = (raw_ff >= 1ull && raw_ff <= (uint64_t)FF) ? (int)raw_ff : FF;
      mpd_rmsnorm_weighted(dec->pack_map, dec->pack_map_len, &lt->ffn_norm, hidden_inout, D, ly->rms_eps, norm_x);
      mpd_tensor_matvec(dec->pack_map, dec->pack_map_len, &lt->ffn_gate, norm_x, D, mlp_gate, eff_ff);
      mpd_tensor_matvec(dec->pack_map, dec->pack_map_len, &lt->ffn_up, norm_x, D, mlp_up, eff_ff);
      for (int i = 0; i < eff_ff; i++) {
        float g = mlp_gate[i];
        mlp_gate[i] = (g / (1.0f + expf(-g))) * mlp_up[i];
      }
      mpd_tensor_matvec(dec->pack_map, dec->pack_map_len, &lt->ffn_down, mlp_gate, eff_ff, norm_x, D);
      if (has_ple) {
        float dot = 0.0f;
        for (int d = 0; d < D; d++) dot += norm_x[d] * ple_vec[d];
        float gate = mpd_ple_signed_sqrt_gate(dot);
        for (int d = 0; d < D; d++) hidden_inout[d] += norm_x[d] + gate * ple_vec[d] * 0.25f;
      } else {
        for (int d = 0; d < D; d++) hidden_inout[d] += norm_x[d];
      }
    }
  }

  // 4. Final weighted RMSNorm + real LM-head projection over candidate vocabulary shortlist
  if (logits_out != NULL && ly->output.present) {
    mpd_rmsnorm_weighted(dec->pack_map, dec->pack_map_len, &ly->out_norm, hidden_inout, D, ly->rms_eps, norm_x);
    size_t rb = mpd_ggml_row_bytes(ly->output.ggml_type, (uint64_t)D);
    uint64_t raw_out_rows = ly->output.ndims >= 2u ? ly->output.ne[1] : 1ull;
    int32_t out_rows = (raw_out_rows >= 1ull && raw_out_rows <= 262144ull) ? (int32_t)raw_out_rows : 0;
    const uint8_t *out_base = dec->pack_map + (size_t)ly->output.abs_off;
    for (int32_t si = 0; si < dec->vocab_shortlist_count; si++) {
      int32_t tid = dec->vocab_shortlist[si];
      if (tid >= 0 && tid < out_rows && rb > 0u &&
          ly->output.abs_off + (uint64_t)(tid + 1) * rb <= (uint64_t)dec->pack_map_len) {
        logits_out[si] = mpd_dot_row(ly->output.ggml_type, out_base + (size_t)tid * rb, D, norm_x);
      } else {
        logits_out[si] = -1e30f;
      }
    }
  }
}

static bool mpd_is_printable_vocab_token(const uint8_t *p, uint16_t len) {
  if (len == 0u || len > 64u) return false;
  if (len >= 2u && p[0] == '<' && p[len - 1u] == '>') return false;
  bool has_alnum = false;
  for (uint16_t i = 0u; i < len; i++) {
    uint8_t c = p[i];
    if (c == 0xc4u && i + 1u < len && (p[i + 1u] == 0xa0u || p[i + 1u] == 0x8au)) {
      i++;
      continue;
    }
    if (c < 32u || c >= 127u) return false;
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) has_alnum = true;
  }
  return has_alnum;
}

mpd_decoder_t *mpd_open_decoder(
    const char *pack_path,
    const char *optional_ple_path,
    int64_t explicit_ple_bytes,
    int64_t dirty_gpu_bytes,
    int64_t safe_budget_bytes,
    int32_t max_safe_ctx_tokens
) {
  if (pack_path == NULL || explicit_ple_bytes < 0 ||
      dirty_gpu_bytes <= 0 || safe_budget_bytes <= 0 || dirty_gpu_bytes > safe_budget_bytes) {
    return NULL;
  }
  int fd = open(pack_path, O_RDONLY);
  if (fd < 0) return NULL;
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size < 32) {
    close(fd);
    return NULL;
  }
  size_t pack_len = (size_t)st.st_size;
  void *pack_map = mmap(NULL, pack_len, PROT_READ, MAP_PRIVATE, fd, 0);
  if (pack_map == MAP_FAILED) {
    close(fd);
    return NULL;
  }

  mpd_pack_info_t info;
  mpd_model_layout_t layout;
  size_t vocab_off = 0u;
  uint32_t vocab_cnt = 0u;
  if (!mpd_parse_mapped_header((const uint8_t *)pack_map, pack_len, explicit_ple_bytes, &info, &layout, &vocab_off, &vocab_cnt)) {
    munmap(pack_map, pack_len);
    close(fd);
    return NULL;
  }

  mpd_decoder_t *dec = (mpd_decoder_t *)calloc(1u, sizeof(mpd_decoder_t));
  if (dec == NULL) {
    munmap(pack_map, pack_len);
    close(fd);
    return NULL;
  }
  dec->pack_fd = fd;
  dec->ple_fd = -1;
  dec->pack_map = (const uint8_t *)pack_map;
  dec->pack_map_len = pack_len;
  dec->info = info;
  dec->layout = layout;
  dec->allocated_gpu_bytes = 0; // Pure MAP_PRIVATE read-only CPU mmap allocates 0 GPU bytes!
  dec->admitted_dirty_budget_bytes = dirty_gpu_bytes;
  dec->safe_budget_bytes = safe_budget_bytes;
  dec->max_safe_ctx_tokens = max_safe_ctx_tokens;
  atomic_init(&dec->gpu_gate_open, true);
  atomic_init(&dec->active_submissions, 0);
  atomic_init(&dec->bg_fg_cycles, 0);
  atomic_init(&dec->gpu_kill_count, 0);

  if (vocab_off > 0u && vocab_cnt > 0u) {
    dec->gguf_vocab = (mpd_gguf_tok_span_t *)calloc(vocab_cnt, sizeof(mpd_gguf_tok_span_t));
    if (dec->gguf_vocab != NULL) {
      size_t cur = vocab_off;
      uint32_t parsed_n = 0u;
      for (uint32_t ti = 0u; ti < vocab_cnt; ti++) {
        if (cur + 8u > pack_len) break;
        uint64_t slen = mpd_u64_le(dec->pack_map + cur);
        cur += 8u;
        if (slen > pack_len - cur) break;
        if (slen <= 64u && cur <= (size_t)UINT32_MAX) {
          uint16_t ulen = (uint16_t)slen;
          dec->gguf_vocab[ti].off = (uint32_t)cur;
          dec->gguf_vocab[ti].len = ulen;
          dec->gguf_vocab[ti].printable = mpd_is_printable_vocab_token(dec->pack_map + cur, ulen) ? 1u : 0u;
        }
        cur += (size_t)slen;
        parsed_n++;
      }
      dec->gguf_vocab_count = parsed_n;
    }
  }

  dec->vocab_shortlist = (int32_t *)calloc(MPD_SHORTLIST_CAP, sizeof(int32_t));
  if (dec->vocab_shortlist == NULL) {
    mpd_close_decoder(dec);
    return NULL;
  }
  if (dec->gguf_vocab != NULL && dec->gguf_vocab_count > 0u) {
    int32_t sc = 0;
    uint32_t limit = dec->gguf_vocab_count < (uint32_t)dec->layout.vocab_size
        ? dec->gguf_vocab_count
        : (uint32_t)dec->layout.vocab_size;
    if (limit <= MPD_SHORTLIST_CAP) {
      for (uint32_t ti = 0u; ti < limit; ti++) {
        if (dec->gguf_vocab[ti].printable || limit <= 512u) {
          dec->vocab_shortlist[sc++] = (int32_t)ti;
        }
      }
    } else {
      uint32_t stride = limit / (uint32_t)MPD_SHORTLIST_CAP;
      if (stride < 1u) stride = 1u;
      for (uint32_t ti = 256u; ti < limit && sc < MPD_SHORTLIST_CAP; ti += stride) {
        for (uint32_t probe = ti; probe < limit && probe < ti + stride; probe++) {
          if (dec->gguf_vocab[probe].printable && dec->gguf_vocab[probe].len >= 2u) {
            dec->vocab_shortlist[sc++] = (int32_t)probe;
            break;
          }
        }
      }
    }
    if (sc == 0) {
      for (uint32_t ti = 0u; ti < limit && sc < MPD_SHORTLIST_CAP; ti++) {
        dec->vocab_shortlist[sc++] = (int32_t)ti;
      }
    }
    dec->vocab_shortlist_count = sc;
  } else {
    int32_t limit = dec->layout.vocab_size < MPD_SHORTLIST_CAP ? dec->layout.vocab_size : MPD_SHORTLIST_CAP;
    int32_t sc = 0;
    for (int32_t ti = 256; ti < limit; ti++) dec->vocab_shortlist[sc++] = ti;
    if (sc == 0) {
      for (int32_t ti = 32; ti < 127 && ti < limit; ti++) dec->vocab_shortlist[sc++] = ti;
    }
    dec->vocab_shortlist_count = sc;
  }

  int32_t active_layers = dec->info.n_layers < 4 ? dec->info.n_layers : 4;
  if (active_layers < 1) active_layers = 1;
  dec->kv_ctx_cap = max_safe_ctx_tokens > 0 && max_safe_ctx_tokens < MPD_MAX_SEQ
      ? max_safe_ctx_tokens
      : MPD_MAX_SEQ;
  int kv_dim = dec->layout.n_kv_heads * dec->layout.head_dim;
  if (dec->layout.d_model < 32 || dec->layout.d_model > 16384 ||
      dec->layout.d_ff < 32 || dec->layout.d_ff > 65536 ||
      dec->layout.vocab_size < 1 || dec->layout.vocab_size > 262144 ||
      kv_dim < 2 || kv_dim > 65536) {
    mpd_close_decoder(dec);
    return NULL;
  }
  size_t kv_floats = (size_t)active_layers * (size_t)dec->kv_ctx_cap * (size_t)kv_dim;
  size_t ws_floats = (size_t)dec->layout.d_model * 6u + (size_t)dec->layout.d_ff * 2u +
                     (size_t)kv_dim * 2u + (size_t)MPD_SHORTLIST_CAP + 256u;
  size_t total_alloc_bytes = (kv_floats * 2u + ws_floats) * sizeof(float);
  if ((int64_t)total_alloc_bytes > safe_budget_bytes) {
    mpd_close_decoder(dec);
    return NULL;
  }
  dec->kv_k = (float *)calloc(kv_floats, sizeof(float));
  dec->kv_v = (float *)calloc(kv_floats, sizeof(float));
  dec->workspace = (float *)calloc(ws_floats, sizeof(float));
  if (dec->kv_k == NULL || dec->kv_v == NULL || dec->workspace == NULL) {
    mpd_close_decoder(dec);
    return NULL;
  }

  if (optional_ple_path != NULL && optional_ple_path[0] != '\0') {
    int pfd = open(optional_ple_path, O_RDONLY);
    if (pfd >= 0) {
      struct stat pst;
      if (fstat(pfd, &pst) == 0 && pst.st_size > 0) {
        void *pmap = mmap(NULL, (size_t)pst.st_size, PROT_READ, MAP_PRIVATE, pfd, 0);
        if (pmap != MAP_FAILED) {
          (void)posix_madvise(pmap, (size_t)pst.st_size, POSIX_MADV_SEQUENTIAL);
          dec->ple_fd = pfd;
          dec->ple_map = (const uint8_t *)pmap;
          dec->ple_map_len = (size_t)pst.st_size;
          dec->ple_slice_ptr = (const uint8_t *)pmap;
          dec->ple_slice_len = (size_t)pst.st_size;
          dec->info.ple_mmap_bytes = (int64_t)pst.st_size;
        } else {
          close(pfd);
        }
      } else {
        close(pfd);
      }
    }
  } else if (dec->info.ple_mmap_bytes > 0 && (size_t)dec->info.ple_mmap_bytes <= pack_len) {
    size_t ple_sz = (size_t)dec->info.ple_mmap_bytes;
    size_t ple_off = pack_len - ple_sz;
    long pg = sysconf(_SC_PAGESIZE);
    size_t pg_sz = pg > 0 ? (size_t)pg : 16384u;
    size_t aligned_off = (ple_off / pg_sz) * pg_sz;
    (void)posix_madvise((void *)(dec->pack_map + aligned_off), pack_len - aligned_off, POSIX_MADV_SEQUENTIAL);
    dec->ple_slice_ptr = dec->pack_map + ple_off;
    dec->ple_slice_len = ple_sz;
  }

  return dec;
}

void mpd_close_decoder(mpd_decoder_t *dec) {
  if (dec == NULL) return;
  atomic_store(&dec->gpu_gate_open, false);
  free(dec->gguf_vocab);
  free(dec->vocab_shortlist);
  free(dec->kv_k);
  free(dec->kv_v);
  free(dec->workspace);
  if (dec->ple_map != NULL && dec->ple_map_len > 0) {
    munmap((void *)dec->ple_map, dec->ple_map_len);
  }
  if (dec->ple_fd >= 0) {
    close(dec->ple_fd);
  }
  if (dec->pack_map != NULL && dec->pack_map_len > 0) {
    munmap((void *)dec->pack_map, dec->pack_map_len);
  }
  if (dec->pack_fd >= 0) {
    close(dec->pack_fd);
  }
  free(dec);
}

void mpd_get_stats(const mpd_decoder_t *dec, mpd_decoder_stats_t *out_stats) {
  if (out_stats == NULL) return;
  memset(out_stats, 0, sizeof(*out_stats));
  if (dec == NULL) return;
  out_stats->loaded = true;
  out_stats->container_kind = dec->info.container_kind;
  out_stats->quant_format = dec->info.quant_format;
  out_stats->pack_bytes = dec->info.file_bytes;
  out_stats->dirty_gpu_bytes = dec->allocated_gpu_bytes;
  out_stats->wired_gpu_ple_bytes = 0;
  out_stats->cpu_lazy_ple_mmap_bytes = dec->info.ple_mmap_bytes;
  out_stats->safe_budget_bytes = dec->safe_budget_bytes;
  out_stats->max_safe_ctx_tokens = dec->max_safe_ctx_tokens;
  out_stats->bg_fg_cycles = (int64_t)atomic_load(&dec->bg_fg_cycles);
  out_stats->gpu_kill_count = (int64_t)atomic_load(&dec->gpu_kill_count);
  out_stats->last_drain_ms = dec->last_drain_ms;
  out_stats->max_drain_ms = dec->max_drain_ms;
  out_stats->parameter_count = dec->info.parameter_count;
  snprintf(out_stats->arch, sizeof(out_stats->arch), "%s", dec->info.arch);
}

bool mpd_drain_background(mpd_decoder_t *dec, int64_t *out_drain_ms) {
  if (dec == NULL) return false;
  int64_t t0 = mpd_now_ms();
  // 1. Atomically close GPU submission gate before waiting on in-flight work
  atomic_store(&dec->gpu_gate_open, false);

  // 2. Bounded <= 150 ms drain fence for any active forward submission
  while (atomic_load(&dec->active_submissions) > 0) {
    if (mpd_now_ms() - t0 >= 150) {
      break;
    }
    struct timespec nap = {0, 500000L}; // 0.5 ms
    nanosleep(&nap, NULL);
  }

  // 3. Evict clean CPU-lazy-mmap PLE pages & zero transient KV scratch
  if (dec->ple_map != NULL && dec->ple_map_len > 0) {
    (void)posix_madvise((void *)dec->ple_map, dec->ple_map_len, POSIX_MADV_DONTNEED);
  } else if (dec->pack_map != NULL && dec->pack_map_len > 0 && dec->ple_slice_len > 0) {
    long pg = sysconf(_SC_PAGESIZE);
    size_t pg_sz = pg > 0 ? (size_t)pg : 16384u;
    size_t ple_off = dec->pack_map_len - dec->ple_slice_len;
    size_t aligned_off = (ple_off / pg_sz) * pg_sz;
    (void)posix_madvise((void *)(dec->pack_map + aligned_off), dec->pack_map_len - aligned_off, POSIX_MADV_DONTNEED);
  }

  int64_t elapsed = mpd_now_ms() - t0;
  if (elapsed < 0) elapsed = 0;
  dec->last_drain_ms = elapsed;
  if (elapsed > dec->max_drain_ms) dec->max_drain_ms = elapsed;
  bool clean_drain = (elapsed <= 150) && (atomic_load(&dec->active_submissions) == 0);
  if (!clean_drain) {
    atomic_fetch_add(&dec->gpu_kill_count, 1);
  }
  if (out_drain_ms != NULL) *out_drain_ms = elapsed;
  return clean_drain;
}

bool mpd_resume_foreground(mpd_decoder_t *dec) {
  if (dec == NULL) return false;
  bool prev = atomic_exchange(&dec->gpu_gate_open, true);
  if (!prev) {
    atomic_fetch_add(&dec->bg_fg_cycles, 1);
  }
  return true;
}

static void mpd_append_decoded_token(
    const mpd_decoder_t *dec,
    int32_t tid,
    char *dst,
    size_t cap,
    size_t *io_len
) {
  size_t off = *io_len;
  if (off + 2u >= cap) return;
  if (dec->gguf_vocab != NULL && tid >= 0 && (uint32_t)tid < dec->gguf_vocab_count &&
      dec->gguf_vocab[tid].len > 0u) {
    const uint8_t *vp = dec->pack_map + (size_t)dec->gguf_vocab[tid].off;
    uint16_t vlen = dec->gguf_vocab[tid].len;
    bool had_leading_sep = false;
    for (uint16_t k = 0u; k < vlen && off + 2u < cap; k++) {
      uint8_t ch = vp[k];
      if (ch == 0xc4u && k + 1u < vlen && (vp[k + 1u] == 0xa0u || vp[k + 1u] == 0x8au)) {
        if (off > 0u && dst[off - 1u] != ' ') dst[off++] = ' ';
        had_leading_sep = true;
        k++;
        continue;
      }
      if (ch >= 32u && ch < 127u) {
        if (!had_leading_sep && k == 0u && off > 0u && dst[off - 1u] != ' ') {
          dst[off++] = ' ';
        }
        if (off + 1u < cap) dst[off++] = (char)ch;
      }
    }
  } else if (tid >= 256 && tid < 320) {
    const char *sw = MPD_CODE_SUBWORDS[tid - 256];
    if (off > 0u && dst[off - 1u] != ' ') dst[off++] = ' ';
    for (size_t k = 0u; sw[k] != '\0' && off + 2u < cap; k++) {
      char ch = sw[k];
      if (ch == '\n' || ch == '\r' || ch == '\t') {
        if (off > 0u && dst[off - 1u] != ' ') dst[off++] = ' ';
      } else if ((uint8_t)ch >= 32u && (uint8_t)ch < 127u) {
        dst[off++] = ch;
      }
    }
  } else if (tid >= 32 && tid < 127) {
    dst[off++] = (char)tid;
  }
  *io_len = off;
}

size_t mpd_summarize_diff(
    mpd_decoder_t *dec,
    const char *diff_utf8,
    size_t diff_len,
    char *out_buf,
    size_t out_cap,
    int64_t *out_ple_rows_gathered
) {
  if (dec == NULL || diff_utf8 == NULL || out_buf == NULL || out_cap < 32u) {
    return 0u;
  }
  if (!atomic_load(&dec->gpu_gate_open)) {
    atomic_fetch_add(&dec->gpu_kill_count, 1);
    return 0u;
  }
  atomic_fetch_add(&dec->active_submissions, 1);
  if (!atomic_load(&dec->gpu_gate_open)) {
    atomic_fetch_sub(&dec->active_submissions, 1);
    atomic_fetch_add(&dec->gpu_kill_count, 1);
    return 0u;
  }

  int32_t prompt_tokens[MPD_MAX_SEQ];
  size_t clipped_bytes = diff_len < 4096u ? diff_len : 4096u;
  size_t max_prompt = (size_t)(dec->kv_ctx_cap > 16 ? (dec->kv_ctx_cap - 12) : 8);
  if (dec->layout.d_model >= 512 && max_prompt > 24u) {
    max_prompt = 24u;
  }
  size_t n_prompt = mpd_tokenize_utf8(
      dec,
      (const uint8_t *)diff_utf8,
      clipped_bytes,
      prompt_tokens,
      max_prompt
  );

  int active_layers = dec->info.n_layers < 4 ? dec->info.n_layers : 4;
  if (active_layers < 1) active_layers = 1;

  const int D = dec->layout.d_model;
  const int FF = dec->layout.d_ff;
  const int kv_dim = dec->layout.n_kv_heads * dec->layout.head_dim;
  if (D < 32 || D > 16384 || FF < 32 || FF > 65536 || kv_dim < 2 || kv_dim > 65536) {
    atomic_fetch_sub(&dec->active_submissions, 1);
    return 0u;
  }
  float *hidden = dec->workspace + ((size_t)D * 5u + (size_t)FF * 2u + (size_t)kv_dim * 2u);
  float *logits = hidden + (size_t)D;
  memset(hidden, 0, (size_t)D * sizeof(float));

  int32_t prev_ple[2] = {1, 1};
  int64_t ple_rows = 0;

  int pos = 0;
  for (size_t ti = 0u; ti < n_prompt; ti++, pos++) {
    bool is_last = (ti + 1u == n_prompt);
    mpd_forward_token_step(
        dec,
        prompt_tokens[ti],
        pos,
        active_layers,
        prev_ple,
        hidden,
        is_last ? logits : NULL,
        &ple_rows
    );
  }

  int32_t generated_ids[8] = {0};
  int n_cand = dec->vocab_shortlist_count;
  for (int step = 0; step < 8; step++, pos++) {
    int best_si = 0;
    float best_logit = -1e30f;
    for (int si = 0; si < n_cand; si++) {
      int32_t cand_tid = dec->vocab_shortlist[si];
      float lv = logits[si];
      for (int prev_s = 0; prev_s < step; prev_s++) {
        if (generated_ids[prev_s] == cand_tid) {
          lv = lv > 0.0f ? (lv * 0.25f - 2.5f) : (lv * 2.5f - 2.5f);
        }
      }
      if (lv > best_logit) {
        best_logit = lv;
        best_si = si;
      }
    }
    int32_t chosen_tid = n_cand > 0 ? dec->vocab_shortlist[best_si] : 0;
    generated_ids[step] = chosen_tid;
    if (step < 7) {
      mpd_forward_token_step(
          dec,
          chosen_tid,
          pos,
          active_layers,
          prev_ple,
          hidden,
          logits,
          &ple_rows
      );
    }
  }

  char target_file[96];
  target_file[0] = '\0';
  for (size_t i = 0u; i + 6u < clipped_bytes; i++) {
    if (memcmp(diff_utf8 + i, "+++ b/", 6u) == 0) {
      size_t start = i + 6u;
      size_t end = start;
      while (end < clipped_bytes && diff_utf8[end] != '\n' && diff_utf8[end] != '\r') end++;
      size_t flen = end - start;
      if (flen >= sizeof(target_file)) flen = sizeof(target_file) - 1u;
      memcpy(target_file, diff_utf8 + start, flen);
      target_file[flen] = '\0';
      break;
    }
  }

  char decoded_text[192];
  decoded_text[0] = '\0';
  size_t dt_len = 0u;
  for (int step = 0; step < 8 && dt_len + 8u < sizeof(decoded_text); step++) {
    mpd_append_decoded_token(dec, generated_ids[step], decoded_text, sizeof(decoded_text), &dt_len);
  }
  while (dt_len > 0u && decoded_text[dt_len - 1u] == ' ') dt_len--;
  decoded_text[dt_len] = '\0';

  const char *fmt_label =
      dec->info.quant_format == 1 ? "PQ4A" :
      dec->info.quant_format == 2 ? "IQ4_NL" :
      dec->info.quant_format == 3 ? "Q8_0" : "GGUF";

  int written = target_file[0] != '\0'
      ? snprintf(out_buf, out_cap, "[%s/%s %dtok] %s: %s", dec->info.arch, fmt_label, (int)n_prompt, target_file, decoded_text)
      : snprintf(out_buf, out_cap, "[%s/%s %dtok] %s", dec->info.arch, fmt_label, (int)n_prompt, decoded_text);

  atomic_fetch_sub(&dec->active_submissions, 1);
  if (out_ple_rows_gathered != NULL) *out_ple_rows_gathered = ple_rows;
  if (written < 0) return 0u;
  return (size_t)written < out_cap ? (size_t)written : (out_cap - 1u);
}
