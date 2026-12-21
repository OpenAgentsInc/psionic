/* Native NVIDIA CUDA GGUF + DFlash-2 B=16 + SuffixDrafter B=128 runtime for Meta Muse Glimmer 1.5 (30B).
 * Implements the exact C ABI of `glimmer-metal.h` so `glimmer-serve.h` runs identically across Metal 4 and CUDA.
 */
#ifndef GL_METAL_SERVE_ONLY

#include "glimmer-metal.h"
#include "cuda-host.h"
#if defined(__has_include)
#if __has_include("glimmer-config-gen.h")
#include "glimmer-config-gen.h"
#define GL_HAS_COAX_CONFIG 1
#endif
#endif

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

#define GL_GGUF_MAGIC         0x46554747u /* 'GGUF' */
#define GL_DTYPE_F32          0u
#define GL_DTYPE_Q4_K         12u
#define GL_DTYPE_BF16         30u
#define GL_DTYPE_NVFP4_W4A16  40u
#define GL_DTYPE_NVFP4_W4A4   41u
#define GL_DTYPE_FQ4          42u

#define GL_MAX_LAYERS  64
#define GL_SWA_CAP     4096
#define GL_ATTN_SPLITS 32
#define GL_MAX_SPEC_B  128

enum {
    GT_UINT8   = 0, GT_INT8    = 1, GT_UINT16  = 2, GT_INT16   = 3,
    GT_UINT32  = 4, GT_INT32   = 5, GT_FLOAT32 = 6, GT_BOOL    = 7,
    GT_STRING  = 8, GT_ARRAY   = 9, GT_UINT64  = 10, GT_INT64  = 11,
    GT_FLOAT64 = 12
};

enum {
    K_EMBED_Q4K_RMS = 0,
    K_PACK_F32_BF16,
    K_RMSNORM_F32_BF16,
    K_POSTNORM_RES_PRENORM_BF16,
    K_SWIGLU_F32_BF16,
    K_COPY_TAP,
    K_GEMV_Q4KS_BF16,
    K_MMA_Q4KS_64X16,
    K_MMA_Q4KS_64X64,
    K_GEMV_BF16,
    K_MMA_BF16_32X16,
    K_QKNORM_ROPE_KV,
    K_ATTN_TRUNK_FLASH_CUDA,
    K_ATTN_TRUNK_REDUCE,
    K_DFLASH_CONV2_BF16,
    K_DFLASH_ATTN_BLOCK_CUDA,
    K_LOGITS_SOFTCAP_TOPK,
    K_DFLASH_CHAIN_SELECT,
    K_EMBED_NVFP4_RMS,
    K_EMBED_FQ4_RMS,
    K_EMBED_BF16_RMS,
    K_INJECT_VISION_EMBEDS,
    K_RMSNORM_F32_NVFP4,
    K_SWIGLU_F32_NVFP4,
    K_NVFP4_W4A4_16,
    K_NVFP4_W4A4_64,
    K_NVFP4_W4A16_GEMV,
    K_NVFP4_W4A16_MMA16,
    K_RMSNORM_F32_I8_FQ4,
    K_QUANT_F32_I8_FQ4,
    K_SWIGLU_F32_I8_FQ4,
    K_FQ4_W4A8_GEMV,
    K_FQ4_W4A8_MMA16,
    K_FQ4_W4A8_MMA64,
    K_MMA_BF16_64X64,
    K_LORA_UP_ADD_BF16,
    K_POSTNORM_RES_PRENORM_NVFP4,
    K_POSTNORM_RES_PRENORM_FQ4,
    K_COUNT
};

static const char *const k_gl_kernel_names[K_COUNT] = {
    "gl_embed_q4k_rmsnorm",
    "gl_pack_f32_bf16",
    "gl_rmsnorm_f32_bf16",
    "gl_postnorm_res_prenorm_bf16",
    "gl_swiglu_f32_bf16",
    "gl_copy_tap",
    "gl_gemv_q4ks_bf16",
    "gl_mma_q4ks_64x16",
    "gl_mma_q4ks_64x64",
    "gl_gemv_bf16",
    "gl_mma_bf16_32x16",
    "gl_qknorm_rope_kv",
    "gl_attn_trunk_flash_cuda",
    "gl_attn_trunk_reduce",
    "gl_dflash_conv2_bf16",
    "gl_dflash_attn_block_cuda",
    "gl_logits_softcap_topk",
    "gl_dflash_chain_select",
    "gl_embed_nvfp4_rmsnorm",
    "gl_embed_fq4_rmsnorm",
    "gl_embed_bf16_rmsnorm",
    "gl_inject_vision_embeds",
    "gl_rmsnorm_f32_nvfp4",
    "gl_swiglu_f32_nvfp4",
    "gl_nvfp4_w4a4_gemm_16",
    "gl_nvfp4_w4a4_gemm_64",
    "gl_nvfp4_w4a16_gemv",
    "gl_nvfp4_w4a16_mma_16",
    "gl_rmsnorm_f32_i8_fq4",
    "gl_quant_f32_i8_fq4",
    "gl_swiglu_f32_i8_fq4",
    "gl_fq4_w4a8_gemv",
    "gl_fq4_w4a8_mma_16",
    "gl_fq4_w4a8_mma_64",
    "gl_mma_bf16_64x64",
    "gl_lora_up_add_bf16",
    "gl_postnorm_res_prenorm_nvfp4",
    "gl_postnorm_res_prenorm_fq4"
};

/* Portable IEEE-754 binary16 <-> binary32 helpers (zero ARM-only __fp16 dependency). */
static inline float gl_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e    = (h >> 10) & 31u;
    uint32_t m    = h & 0x03ffu;
    uint32_t bits;
    if (e == 0u) {
        if (m == 0u) {
            bits = sign;
        } else {
            float v = (float)m * (1.0f / 16777216.0f);
            memcpy(&bits, &v, 4);
            bits |= sign;
        }
    } else if (e == 31u) {
        bits = sign | 0x7f800000u | (m << 13);
    } else {
        bits = sign | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static inline uint16_t gl_f32_to_f16(float x) {
    uint32_t bits;
    memcpy(&bits, &x, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t e    = (bits >> 23) & 0xffu;
    uint32_t m    = bits & 0x7fffffu;
    if (e == 255u) return (uint16_t)(sign | 0x7c00u | (m ? 0x0200u : 0u));
    if (e >= 143u) return (uint16_t)(sign | 0x7c00u);
    if (e >= 113u) {
        uint32_t h = ((e - 112u) << 10) | (m >> 13);
        uint32_t rest = m & 0x1fffu;
        if (rest > 0x1000u || (rest == 0x1000u && (h & 1u))) h++;
        return (uint16_t)(sign | h);
    }
    if (e < 102u) return (uint16_t)sign;
    uint32_t full  = m | 0x800000u;
    uint32_t shift = 126u - e;
    uint32_t h     = full >> shift;
    uint32_t rest  = full & ((1u << shift) - 1u);
    uint32_t half  = 1u << (shift - 1u);
    if (rest > half || (rest == half && (h & 1u))) h++;
    return (uint16_t)(sign | h);
}

typedef struct {
    uint64_t offset;
    uint64_t nbytes;
    uint64_t ds_off;
    uint64_t mn_off;
    uint32_t type;
    uint32_t ndims;
    uint64_t dims[4];
    int      present;
} GlTensor;

typedef struct {
    GlTensor attn_norm;
    GlTensor attn_q;
    GlTensor attn_k;
    GlTensor attn_v;
    GlTensor attn_gate;
    GlTensor attn_qkvg;
    GlTensor attn_output;
    GlTensor attn_q_norm;
    GlTensor attn_k_norm;
    GlTensor post_attn_norm;
    GlTensor ffn_norm;
    GlTensor ffn_gate;
    GlTensor ffn_up;
    GlTensor ffn_13;
    GlTensor ffn_down;
    GlTensor post_ffw_norm;
} GlTrunkLayer;

typedef struct {
    GlTensor attn_norm;
    GlTensor attn_q;
    GlTensor attn_k;
    GlTensor attn_v;
    GlTensor attn_qkv;
    GlTensor attn_kv_sub;
    GlTensor attn_output;
    GlTensor attn_q_norm;
    GlTensor attn_k_norm;
    GlTensor attn_conv_base;
    GlTensor attn_conv_proj;
    GlTensor ffn_norm;
    GlTensor ffn_gate;
    GlTensor ffn_up;
    GlTensor ffn_13;
    GlTensor ffn_down;
    GlTensor ffn_conv_base;
    GlTensor ffn_conv_proj;
} GlDFlashLayer;

typedef struct {
    char    *text;
    uint32_t len;
    int32_t  type;
} GlVocabTok;

typedef struct {
    uint64_t hash;
    int32_t  id;
} GlTokHashEntry;

typedef struct {
    uint64_t key;
    int32_t  rank;
    int32_t  merged_id;
} GlMergeEntry;

typedef struct {
    int64_t         n_tokens;
    GlVocabTok     *tokens;
    GlTokHashEntry *tok_map;
    size_t          tok_cap;
    GlMergeEntry   *merge_map;
    size_t          merge_cap;
    int32_t        *special_ids;
    int64_t         n_special;
    int             byte_encoder[256];
    uint8_t         byte_decoder[512];
} GlTokenizer;

struct GlStateSnap {
    int      pos;
    int      dflash_pos;
    int      n_global_layers;
    size_t   swa_bytes;
    size_t   glb_row_bytes;
    size_t   df_bytes;
    uint8_t *k_swa;
    uint8_t *v_swa;
    uint8_t *k_glb;
    uint8_t *v_glb;
    uint8_t *k_df;
    uint8_t *v_df;
};

struct GlMetalEngine {
    /* Mmap'd trunk & DFlash-2 GGUFs (released via munmap right after VRAM upload) */
    uint8_t  *trunk_map;
    size_t    trunk_file_size;
    size_t    trunk_map_size;
    PcBuffer  trunk_buf;

    uint8_t  *df_map;
    size_t    df_file_size;
    size_t    df_map_size;
    PcBuffer  df_buf;

    /* Host-mapped lookup tables (`tok_embd`, `df_sel_pred`, `df_sel_succ`, `taps_f32`) & 72 MiB 4-chunk/layer DMA ring */
    uint8_t  *h_lookup_pinned;
    size_t    lookup_bytes;
    PcBuffer  tok_embd_base;
    PcBuffer  df_sel_base;
    float    *h_taps_pinned;

    int       n_gpu_layers;
    int       n_host_layers;
    int       n_host_chunks;
    int       host_slot_of[GL_MAX_LAYERS];
    int       host_layer_il[GL_MAX_LAYERS];
    size_t    host_layer_bytes;
    size_t    ring_chunk_cap;
    size_t    host_chunk_off[GL_MAX_LAYERS * 4];
    size_t    host_chunk_bytes[GL_MAX_LAYERS * 4];
    uint8_t  *h_host_layers;
    PcBuffer  layer_ring_buf[2];
    PcStream  stream_dma;
    PcEvent   ev_dma_ready[2];
    PcEvent   ev_slot_free[2];
    PcEvent   ev_step_done;
    int       dma_prefetched;

    int       vision_ready;
    int       lora_ready;
    int       weight_mode;
    int       global_kv_mode;
    int       verbose;
    void     *vision_ptr;
    const void *vis_w_keys[512];
    size_t    vis_w_sizes[512];
    PcBuffer  vis_w_bufs[512];
    int       vis_w_count;
    int       vis_w_cache_ok;
    void     *lora_ptr;
    PcBuffer  lora_buf;
    PcBuffer  lora_ax_buf;
    GlLayerProbeCb probe_cb;
    void     *probe_ctx;
    GlVisionProgressCb vis_progress_cb;
    void     *vis_progress_ctx;
    float     layer_ffn13_in_scale[GL_MAX_LAYERS];
    float     layer_down_in_scale[GL_MAX_LAYERS];

    /* Hyperparameters */
    int   n_layers;
    int   n_swa_layers;
    int   n_global_layers;
    int   swa_slot_of[GL_MAX_LAYERS];
    int   glb_slot_of[GL_MAX_LAYERS];
    int   is_swa[GL_MAX_LAYERS];
    int   dim;
    int   hidden_dim;
    int   n_heads;
    int   n_kv_heads;
    int   head_dim;
    int   vocab_size;
    int   swa_window;
    int   swa_cap;
    int   max_seq;
    int   prefill_chunk;
    int   super_prefill_chunk;
    int   max_batch;
    int   max_spec_b;
    float rms_eps;
    float post_rms_eps;
    float rope_theta;
    float logit_scale;
    float logit_softcap;
    float df_logit_scale;
    float df_logit_softcap;

    /* Trunk tensors */
    GlTensor     tok_embd;
    GlTensor     output_norm;
    GlTensor     output;
    GlTrunkLayer layers[GL_MAX_LAYERS];
    GlTokenizer  tok;

    /* DFlash-2 companion */
    int           dflash_ready;
    int           draft_k;
    int           df_block_size;
    int           df_n_kv_heads;
    int           df_mask_tok;
    int32_t       df_target_layers[5];
    GlTensor      df_fc;
    GlTensor      df_enc_norm;
    GlTensor      df_out_norm;
    GlTensor      df_sel_hidden;
    GlTensor      df_sel_pred;
    GlTensor      df_sel_succ;
    GlDFlashLayer df_layers[5];

    /* CUDA module, stream, events & kernels */
    PcModule module;
    PcKernel kernels[K_COUNT];
    PcStream stream;
    PcEvent  ev_start;
    PcEvent  ev_end;

    /* KV Caches (VRAM BF16) */
    size_t   swa_kv_bytes;
    size_t   glb_kv_bytes;
    size_t   df_kv_bytes;
    PcBuffer k_swa_buf;
    PcBuffer v_swa_buf;
    PcBuffer k_glb_buf;
    PcBuffer v_glb_buf;
    PcBuffer k_df_buf;
    PcBuffer v_df_buf;

    /* Scratch activation buffers (VRAM; non-overlapping buffers share `work_buf`) */
    PcBuffer work_buf;
    size_t   work_bytes;
    PcBuffer tok_buf;
    PcBuffer h_buf;
    PcBuffer u_buf;
    PcBuffer act_qs_buf;
    PcBuffer act_ds_buf;
    PcBuffer act_sum_buf;
    PcBuffer act_bf16_buf;
    PcBuffer act_nvfp4_buf;
    PcBuffer act_nvfp4_sc_buf;
    PcBuffer act_fq4_i8_buf;
    PcBuffer act_fq4_sum_buf;
    PcBuffer act_fq4_sc_buf;
    PcBuffer vis_map_buf;
    PcBuffer vis_emb_buf;
    int      vis_emb_cap_toks;
    PcBuffer w_bf16_scratch_buf;
    int64_t  w_bf16_scratch_elems;
    PcBuffer qkvg_buf;
    PcBuffer q_buf;
    PcBuffer attn_out_buf;
    PcBuffer wo_buf;
    PcBuffer ffn_in_buf;
    PcBuffer w13_buf;
    PcBuffer ffn_down_buf;
    PcBuffer part_out_buf;
    PcBuffer part_ml_buf;

    /* DFlash-2 scratch & logits (VRAM) */
    PcBuffer taps_f32_buf;
    PcBuffer df_h_buf;
    PcBuffer df_dyn_buf;
    PcBuffer df_k_buf;
    PcBuffer df_v_buf;
    PcBuffer df_gate_buf;
    PcBuffer df_top_ids_buf;
    PcBuffer df_top_vals_buf;
    PcBuffer df_urand_buf;
    PcBuffer df_qprobs_buf;

    PcBuffer logits_buf;
    PcBuffer top_ids_buf;
    PcBuffer top_vals_buf;

    /* Pinned host buffers (`pc_host_alloc`, CC/TDX/SEV bounce-safe) */
    uint32_t *h_tok;
    uint32_t *h_top_ids;
    float    *h_top_vals;
    uint32_t *h_df_top_ids;
    float    *h_df_urand;
    float    *h_df_qprobs;
    float    *h_logits;
    int       h_logits_synced_rows;

    /* Live cursor & speculative state */
    int pos;
    int dflash_pos;
    int pending_inject_pos0;
    int pending_inject_n;
    int last_spec_accepted;
    int logits_row;
    int gpu_argmax_valid;
    int gpu_topk_n;
};

/* ---- File mmap & binary slurp helpers ---- */
static int gl_map_file(const char *path, uint8_t **base, size_t *file_size, size_t *map_size,
                       char *err, size_t err_cap) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        if (err) snprintf(err, err_cap, "open %s: %s", path, strerror(errno));
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 64) {
        if (err) snprintf(err, err_cap, "stat %s failed", path);
        close(fd);
        return -1;
    }
    long pg = sysconf(_SC_PAGESIZE);
    size_t page = (pg > 0) ? (size_t)pg : 4096u;
    size_t fsize = (size_t)st.st_size;
    size_t msize = (fsize + page - 1u) & ~(page - 1u);
    void *map = mmap(NULL, msize, PROT_READ, MAP_PRIVATE, fd, 0);
    int why = errno;
    close(fd);
    if (map == MAP_FAILED) {
        if (err) snprintf(err, err_cap, "mmap %s: %s", path, strerror(why));
        return -1;
    }
    *base = (uint8_t *)map;
    *file_size = fsize;
    *map_size = msize;
    return 0;
}

static uint8_t *gl_slurp_bytes(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return NULL; }
    size_t rd = fread(buf, 1u, (size_t)sz, f);
    fclose(f);
    if (rd != (size_t)sz) { free(buf); return NULL; }
    buf[sz] = 0u;
    if (out_len) *out_len = (size_t)sz;
    return buf;
}

/* ---- GGUF Reader & o200k/inkling2 BPE Tokenizer ---- */
typedef struct {
    const uint8_t *p;
    const uint8_t *end;
} GlReader;

static int rd_bytes(GlReader *r, void *dst, size_t n) {
    if ((size_t)(r->end - r->p) < n) return -1;
    if (dst) memcpy(dst, r->p, n);
    r->p += n;
    return 0;
}
static int rd_u32(GlReader *r, uint32_t *v) { return rd_bytes(r, v, 4); }
static int rd_u64(GlReader *r, uint64_t *v) { return rd_bytes(r, v, 8); }
static int rd_str_view(GlReader *r, const char **ptr, uint64_t *len) {
    if (rd_u64(r, len) != 0) return -1;
    if ((uint64_t)(r->end - r->p) < *len) return -1;
    *ptr = (const char *)r->p;
    r->p += *len;
    return 0;
}
static int rd_scalar_i64(GlReader *r, uint32_t t, int64_t *out) {
    uint8_t u8; int8_t i8; uint16_t u16; int16_t i16;
    uint32_t u32; int32_t i32; uint64_t u64; int64_t i64;
    switch (t) {
        case GT_UINT8:  if (rd_bytes(r, &u8, 1)) return -1; *out = u8; return 0;
        case GT_INT8:   if (rd_bytes(r, &i8, 1)) return -1; *out = i8; return 0;
        case GT_UINT16: if (rd_bytes(r, &u16, 2)) return -1; *out = u16; return 0;
        case GT_INT16:  if (rd_bytes(r, &i16, 2)) return -1; *out = i16; return 0;
        case GT_UINT32: if (rd_bytes(r, &u32, 4)) return -1; *out = u32; return 0;
        case GT_INT32:  if (rd_bytes(r, &i32, 4)) return -1; *out = i32; return 0;
        case GT_UINT64: if (rd_bytes(r, &u64, 8)) return -1; *out = (int64_t)u64; return 0;
        case GT_INT64:  if (rd_bytes(r, &i64, 8)) return -1; *out = i64; return 0;
        case GT_BOOL:   if (rd_bytes(r, &u8, 1)) return -1; *out = u8 != 0; return 0;
        default: return -1;
    }
}
static int rd_scalar_f32(GlReader *r, uint32_t t, float *out) {
    float f; double d; int64_t iv;
    if (t == GT_FLOAT32) { if (rd_bytes(r, &f, 4)) return -1; *out = f; return 0; }
    if (t == GT_FLOAT64) { if (rd_bytes(r, &d, 8)) return -1; *out = (float)d; return 0; }
    if (rd_scalar_i64(r, t, &iv) == 0) { *out = (float)iv; return 0; }
    return -1;
}
static int skip_val(GlReader *r, uint32_t t) {
    switch (t) {
        case GT_UINT8: case GT_INT8: case GT_BOOL: return rd_bytes(r, NULL, 1);
        case GT_UINT16: case GT_INT16: return rd_bytes(r, NULL, 2);
        case GT_UINT32: case GT_INT32: case GT_FLOAT32: return rd_bytes(r, NULL, 4);
        case GT_UINT64: case GT_INT64: case GT_FLOAT64: return rd_bytes(r, NULL, 8);
        case GT_STRING: { const char *s; uint64_t l; return rd_str_view(r, &s, &l); }
        case GT_ARRAY: {
            uint32_t at; uint64_t al;
            if (rd_u32(r, &at) || rd_u64(r, &al)) return -1;
            for (uint64_t i = 0; i < al; i++) if (skip_val(r, at)) return -1;
            return 0;
        }
        default: return -1;
    }
}

static int key_eq(const char *k, uint64_t kl, const char *lit) {
    size_t ll = strlen(lit);
    return kl == ll && memcmp(k, lit, ll) == 0;
}

static uint64_t gl_fnv1a(const char *s, size_t n) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; i++) { h ^= (uint8_t)s[i]; h *= 1099511628211ull; }
    return h ? h : 1;
}

static uint64_t gl_pair_key(int32_t a, int32_t b) {
    return (((uint64_t)(uint32_t)a) << 32) | (uint32_t)b;
}

static void gl_init_gpt2_byte_maps(GlTokenizer *tok) {
    int is_direct[256];
    memset(is_direct, 0, sizeof(is_direct));
    for (int b = 33; b <= 126; b++) is_direct[b] = 1;
    for (int b = 161; b <= 172; b++) is_direct[b] = 1;
    for (int b = 174; b <= 255; b++) is_direct[b] = 1;
    int next_cp = 256;
    memset(tok->byte_decoder, 0, sizeof(tok->byte_decoder));
    for (int b = 0; b < 256; b++) {
        int cp = is_direct[b] ? b : next_cp++;
        tok->byte_encoder[b] = cp;
        if (cp < 512) tok->byte_decoder[cp] = (uint8_t)b;
    }
}

static int gl_tok_lookup(const GlTokenizer *tok, const char *s, size_t n) {
    if (!tok->tok_map || tok->tok_cap == 0) return -1;
    uint64_t h = gl_fnv1a(s, n);
    size_t mask = tok->tok_cap - 1;
    size_t idx = (size_t)h & mask;
    for (;;) {
        GlTokHashEntry e = tok->tok_map[idx];
        if (e.hash == 0) return -1;
        if (e.hash == h) {
            const GlVocabTok *vt = &tok->tokens[e.id];
            if (vt->len == n && memcmp(vt->text, s, n) == 0) return e.id;
        }
        idx = (idx + 1) & mask;
    }
}

#include "glimmer-safetensors.h"
#include "glimmer-vision.h"

static int gl_merge_lookup(const GlTokenizer *tok, int32_t a, int32_t b, int32_t *out_merged) {
    if (!tok->merge_map || tok->merge_cap == 0) return -1;
    uint64_t k = gl_pair_key(a, b) + 1;
    uint64_t h = (k ^ (k >> 30)) * 0xbf58476d1ce4e5b9ull;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebull;
    size_t mask = tok->merge_cap - 1;
    size_t idx = (size_t)h & mask;
    for (;;) {
        GlMergeEntry e = tok->merge_map[idx];
        if (e.key == 0) return -1;
        if (e.key == k) {
            if (out_merged) *out_merged = e.merged_id;
            return e.rank;
        }
        idx = (idx + 1) & mask;
    }
}

static size_t gl_encode_utf8_cp(int32_t cp, char *out) {
    if (cp < 0x80) { out[0] = (char)cp; return 1; }
    if (cp < 0x800) { out[0] = (char)(0xC0 | (cp >> 6)); out[1] = (char)(0x80 | (cp & 0x3F)); return 2; }
    out[0] = (char)(0xE0 | (cp >> 12));
    out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[2] = (char)(0x80 | (cp & 0x3F));
    return 3;
}

static int64_t gl_bpe_encode_chunk(const GlTokenizer *tok, const uint8_t *bytes, size_t n,
                                   uint32_t *out, int64_t max_out) {
    if (n == 0 || max_out <= 0) return 0;
    if (n <= 256) {
        char mapped[768];
        size_t mlen = 0;
        for (size_t i = 0; i < n; i++) {
            mlen += gl_encode_utf8_cp(tok->byte_encoder[bytes[i]], mapped + mlen);
        }
        int direct_id = gl_tok_lookup(tok, mapped, mlen);
        if (direct_id >= 0 && tok->tokens[direct_id].type != 3) {
            out[0] = (uint32_t)direct_id;
            return 1;
        }
    }
    int32_t *syms = (int32_t *)malloc(n * sizeof(int32_t));
    if (!syms) return 0;
    size_t count = 0;
    char u8[4];
    for (size_t i = 0; i < n; i++) {
        size_t ul = gl_encode_utf8_cp(tok->byte_encoder[bytes[i]], u8);
        int id = gl_tok_lookup(tok, u8, ul);
        if (id >= 0) syms[count++] = id;
    }
    while (count >= 2) {
        int32_t best_rank = 0x7fffffff;
        size_t best_pos = (size_t)-1;
        int32_t best_mid = -1;
        for (size_t i = 0; i + 1 < count; i++) {
            int32_t mid = -1;
            int r = gl_merge_lookup(tok, syms[i], syms[i + 1], &mid);
            if (r >= 0 && r < best_rank) {
                best_rank = r;
                best_pos = i;
                best_mid = mid;
            }
        }
        if (best_pos == (size_t)-1) break;
        syms[best_pos] = best_mid;
        memmove(&syms[best_pos + 1], &syms[best_pos + 2], (count - best_pos - 2) * sizeof(int32_t));
        count--;
    }
    int64_t written = 0;
    for (size_t i = 0; i < count && written < max_out; i++) out[written++] = (uint32_t)syms[i];
    free(syms);
    return written;
}

static int gl_is_letter(uint8_t c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c >= 0x80; }
static int gl_is_digit(uint8_t c)  { return (c >= '0' && c <= '9'); }
static int gl_is_ws_non_nl(uint8_t c) { return c == ' ' || c == '\t' || c == '\v' || c == '\f'; }
static int gl_is_nl(uint8_t c)    { return c == '\n' || c == '\r'; }

static size_t gl_next_chunk_len(const uint8_t *s, size_t n) {
    if (n == 0) return 0;
    if (s[0] == '\'' && n >= 2) {
        uint8_t c1 = (uint8_t)tolower(s[1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        if (n >= 3) {
            uint8_t c2 = (uint8_t)tolower(s[2]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
        }
    }
    size_t i = 0;
    if (gl_is_letter(s[0])) {
        while (i < n && gl_is_letter(s[i])) i++;
        return i;
    }
    if (!gl_is_digit(s[0]) && !gl_is_nl(s[0]) && !gl_is_letter(s[0]) && n >= 2 && gl_is_letter(s[1])) {
        i = 1;
        while (i < n && gl_is_letter(s[i])) i++;
        return i;
    }
    if (gl_is_digit(s[0])) {
        while (i < n && i < 3 && gl_is_digit(s[i])) i++;
        return i;
    }
    if (gl_is_nl(s[0])) {
        while (i < n && gl_is_nl(s[i])) i++;
        return i;
    }
    if (s[0] == ' ' && n >= 2 && !gl_is_ws_non_nl(s[1]) && !gl_is_nl(s[1]) && !gl_is_letter(s[1]) && !gl_is_digit(s[1])) {
        i = 1;
        while (i < n && !gl_is_ws_non_nl(s[i]) && !gl_is_nl(s[i]) && !gl_is_letter(s[i]) && !gl_is_digit(s[i])) i++;
        while (i < n && gl_is_nl(s[i])) i++;
        return i;
    }
    if (gl_is_ws_non_nl(s[0])) {
        while (i < n && gl_is_ws_non_nl(s[i])) i++;
        if (i < n && gl_is_nl(s[i])) {
            while (i < n && gl_is_nl(s[i])) i++;
            return i;
        }
        if (i > 1 && i < n) return i - 1;
        return i;
    }
    while (i < n && !gl_is_ws_non_nl(s[i]) && !gl_is_nl(s[i]) && !gl_is_letter(s[i]) && !gl_is_digit(s[i])) i++;
    while (i < n && gl_is_nl(s[i])) i++;
    return i ? i : 1;
}

int64_t gl_metal_tokenize(const GlMetalEngine *eng, const char *text, size_t len,
                          uint32_t *out_ids, int64_t max_ids) {
    if (!eng || !text || !out_ids || max_ids <= 0) return 0;
    const GlTokenizer *tok = &eng->tok;
    int64_t out_n = 0;
    size_t pos = 0;
    while (pos < len && out_n < max_ids) {
        int32_t matched_spec = -1;
        size_t matched_len = 0;
        if (text[pos] == '<') {
            for (int64_t s = 0; s < tok->n_special; s++) {
                int32_t sid = tok->special_ids[s];
                const GlVocabTok *vt = &tok->tokens[sid];
                if (vt->len <= len - pos && memcmp(text + pos, vt->text, vt->len) == 0) {
                    matched_spec = sid;
                    matched_len = vt->len;
                    break;
                }
            }
        }
        if (matched_spec >= 0) {
            out_ids[out_n++] = (uint32_t)matched_spec;
            pos += matched_len;
            continue;
        }
        size_t seg_end = pos + 1;
        while (seg_end < len) {
            if (text[seg_end] == '<') {
                int hit = 0;
                for (int64_t s = 0; s < tok->n_special; s++) {
                    const GlVocabTok *vt = &tok->tokens[tok->special_ids[s]];
                    if (vt->len <= len - seg_end && memcmp(text + seg_end, vt->text, vt->len) == 0) {
                        hit = 1;
                        break;
                    }
                }
                if (hit) break;
            }
            seg_end++;
        }
        size_t p = pos;
        while (p < seg_end && out_n < max_ids) {
            size_t cl = gl_next_chunk_len((const uint8_t *)(text + p), seg_end - p);
            out_n += gl_bpe_encode_chunk(tok, (const uint8_t *)(text + p), cl, out_ids + out_n, max_ids - out_n);
            p += cl;
        }
        pos = seg_end;
    }
    return out_n;
}

size_t gl_metal_decode_token(const GlMetalEngine *eng, uint32_t id, char *out, size_t max_out) {
    if (!eng || !out || max_out == 0 || (int64_t)id >= eng->tok.n_tokens) return 0;
    const GlVocabTok *vt = &eng->tok.tokens[id];
    if (vt->type == 3) {
        size_t n = vt->len < max_out ? vt->len : max_out;
        memcpy(out, vt->text, n);
        return n;
    }
    size_t i = 0, o = 0;
    const uint8_t *s = (const uint8_t *)vt->text;
    while (i < vt->len && o < max_out) {
        uint32_t cp = 0;
        if (s[i] < 0x80) {
            cp = s[i++];
        } else if ((s[i] & 0xE0) == 0xC0 && i + 1 < vt->len) {
            cp = ((uint32_t)(s[i] & 0x1F) << 6) | (s[i + 1] & 0x3F);
            i += 2;
        } else if ((s[i] & 0xF0) == 0xE0 && i + 2 < vt->len) {
            cp = ((uint32_t)(s[i] & 0x0F) << 12) | ((uint32_t)(s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F);
            i += 3;
        } else {
            i++;
            continue;
        }
        if (cp < 512) out[o++] = (char)eng->tok.byte_decoder[cp];
    }
    return o;
}

int gl_metal_is_special_token(const GlMetalEngine *eng, uint32_t id) {
    if (!eng || (int64_t)id >= eng->tok.n_tokens) return 0;
    return eng->tok.tokens[id].type == 3;
}

static uint64_t gl_tensor_nbytes(uint32_t type, uint32_t ndims, const uint64_t dims[4]) {
    uint64_t ne = 1;
    for (uint32_t i = 0; i < ndims; i++) ne *= dims[i];
    switch (type) {
        case GL_DTYPE_F32:  return ne * 4ull;
        case GL_DTYPE_BF16: return ne * 2ull;
        case GL_DTYPE_Q4_K: return (ne / 256ull) * 144ull;
        default:            return 0ull;
    }
}

static void gl_bind_trunk_tensor(GlMetalEngine *e, const char *name, uint64_t nlen, const GlTensor *t) {
    char buf[128];
    if (nlen >= sizeof(buf)) return;
    memcpy(buf, name, nlen);
    buf[nlen] = '\0';

    if (!strcmp(buf, "token_embd.weight"))  { e->tok_embd = *t; return; }
    if (!strcmp(buf, "output_norm.weight")) { e->output_norm = *t; return; }
    if (!strcmp(buf, "output.weight"))      { e->output = *t; return; }

    if (strncmp(buf, "blk.", 4) != 0) return;
    char *dot = strchr(buf + 4, '.');
    if (!dot) return;
    int il = atoi(buf + 4);
    if (il < 0 || il >= GL_MAX_LAYERS) return;
    const char *s = dot + 1;
    GlTrunkLayer *L = &e->layers[il];

    if (!strcmp(s, "attn_norm.weight"))               L->attn_norm = *t;
    else if (!strcmp(s, "attn_q.weight"))             L->attn_q = *t;
    else if (!strcmp(s, "attn_k.weight"))             L->attn_k = *t;
    else if (!strcmp(s, "attn_v.weight"))             L->attn_v = *t;
    else if (!strcmp(s, "attn_gate.weight"))          L->attn_gate = *t;
    else if (!strcmp(s, "attn_output.weight"))        L->attn_output = *t;
    else if (!strcmp(s, "attn_q_norm.weight"))        L->attn_q_norm = *t;
    else if (!strcmp(s, "attn_k_norm.weight"))        L->attn_k_norm = *t;
    else if (!strcmp(s, "post_attention_norm.weight")) L->post_attn_norm = *t;
    else if (!strcmp(s, "ffn_norm.weight"))           L->ffn_norm = *t;
    else if (!strcmp(s, "ffn_gate.weight"))           L->ffn_gate = *t;
    else if (!strcmp(s, "ffn_up.weight"))             L->ffn_up = *t;
    else if (!strcmp(s, "ffn_down.weight"))           L->ffn_down = *t;
    else if (!strcmp(s, "post_ffw_norm.weight"))      L->post_ffw_norm = *t;
}

static void gl_bind_dflash_tensor(GlMetalEngine *e, const char *name, uint64_t nlen, const GlTensor *t) {
    char buf[128];
    if (nlen >= sizeof(buf)) return;
    memcpy(buf, name, nlen);
    buf[nlen] = '\0';

    if (!strcmp(buf, "fc.weight"))                   { e->df_fc = *t; return; }
    if (!strcmp(buf, "enc.output_norm.weight"))      { e->df_enc_norm = *t; return; }
    if (!strcmp(buf, "output_norm.weight"))          { e->df_out_norm = *t; return; }
    if (!strcmp(buf, "selector_hidden.weight"))      { e->df_sel_hidden = *t; return; }
    if (!strcmp(buf, "selector_predecessor.weight")) { e->df_sel_pred = *t; return; }
    if (!strcmp(buf, "selector_successor.weight"))   { e->df_sel_succ = *t; return; }

    if (strncmp(buf, "blk.", 4) != 0) return;
    char *dot = strchr(buf + 4, '.');
    if (!dot) return;
    int il = atoi(buf + 4);
    if (il < 0 || il >= 5) return;
    const char *s = dot + 1;
    GlDFlashLayer *L = &e->df_layers[il];

    if (!strcmp(s, "attn_norm.weight"))            L->attn_norm = *t;
    else if (!strcmp(s, "attn_q.weight"))          L->attn_q = *t;
    else if (!strcmp(s, "attn_k.weight"))          L->attn_k = *t;
    else if (!strcmp(s, "attn_v.weight"))          L->attn_v = *t;
    else if (!strcmp(s, "attn_output.weight"))     L->attn_output = *t;
    else if (!strcmp(s, "attn_q_norm.weight"))     L->attn_q_norm = *t;
    else if (!strcmp(s, "attn_k_norm.weight"))     L->attn_k_norm = *t;
    else if (!strcmp(s, "attn_conv_base"))         L->attn_conv_base = *t;
    else if (!strcmp(s, "attn_conv_proj.weight"))  L->attn_conv_proj = *t;
    else if (!strcmp(s, "ffn_norm.weight"))        L->ffn_norm = *t;
    else if (!strcmp(s, "ffn_gate.weight"))        L->ffn_gate = *t;
    else if (!strcmp(s, "ffn_up.weight"))          L->ffn_up = *t;
    else if (!strcmp(s, "ffn_down.weight"))        L->ffn_down = *t;
    else if (!strcmp(s, "ffn_conv_base"))          L->ffn_conv_base = *t;
    else if (!strcmp(s, "ffn_conv_proj.weight"))   L->ffn_conv_proj = *t;
}

static int gl_load_trunk_gguf(GlMetalEngine *e, const char *path, char *err, size_t err_cap) {
    if (gl_map_file(path, &e->trunk_map, &e->trunk_file_size, &e->trunk_map_size, err, err_cap) != 0) return -1;

    GlReader r = { e->trunk_map, e->trunk_map + e->trunk_file_size };
    uint32_t magic = 0, ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (rd_u32(&r, &magic) || magic != GL_GGUF_MAGIC || rd_u32(&r, &ver) || (ver != 2 && ver != 3) ||
        rd_u64(&r, &n_tensors) || rd_u64(&r, &n_kv)) {
        if (err) snprintf(err, err_cap, "invalid GGUF v3 header in %s", path);
        return -1;
    }

    uint64_t alignment = 32;
    const uint8_t *merges_start = NULL;
    uint64_t merges_count = 0;
    int32_t *tok_types = NULL;
    uint64_t tok_types_count = 0;
    int has_swa_pattern = 0;

    for (uint64_t i = 0; i < n_kv; i++) {
        const char *k; uint64_t kl; uint32_t vt;
        if (rd_str_view(&r, &k, &kl) || rd_u32(&r, &vt)) goto fail_kv;
        if (key_eq(k, kl, "general.alignment")) {
            int64_t a = 32; if (rd_scalar_i64(&r, vt, &a)) goto fail_kv;
            if (a > 0) alignment = (uint64_t)a;
        } else if (key_eq(k, kl, "general.architecture")) {
            const char *arch; uint64_t al;
            if (vt != GT_STRING || rd_str_view(&r, &arch, &al)) goto fail_kv;
            if (!key_eq(arch, al, "muse-glimmer")) {
                if (err) snprintf(err, err_cap, "expected general.architecture='muse-glimmer', got '%.*s'", (int)al, arch);
                goto fail_kv;
            }
        } else if (key_eq(k, kl, "muse-glimmer.block_count")) {
            int64_t v; if (rd_scalar_i64(&r, vt, &v)) goto fail_kv; e->n_layers = (int)v;
        } else if (key_eq(k, kl, "muse-glimmer.embedding_length")) {
            int64_t v; if (rd_scalar_i64(&r, vt, &v)) goto fail_kv; e->dim = (int)v;
        } else if (key_eq(k, kl, "muse-glimmer.feed_forward_length")) {
            int64_t v; if (rd_scalar_i64(&r, vt, &v)) goto fail_kv; e->hidden_dim = (int)v;
        } else if (key_eq(k, kl, "muse-glimmer.attention.head_count")) {
            int64_t v; if (rd_scalar_i64(&r, vt, &v)) goto fail_kv; e->n_heads = (int)v;
        } else if (key_eq(k, kl, "muse-glimmer.attention.head_count_kv")) {
            int64_t v; if (rd_scalar_i64(&r, vt, &v)) goto fail_kv; e->n_kv_heads = (int)v;
        } else if (key_eq(k, kl, "muse-glimmer.attention.key_length")) {
            int64_t v; if (rd_scalar_i64(&r, vt, &v)) goto fail_kv; e->head_dim = (int)v;
        } else if (key_eq(k, kl, "muse-glimmer.vocab_size")) {
            int64_t v; if (rd_scalar_i64(&r, vt, &v)) goto fail_kv; e->vocab_size = (int)v;
        } else if (key_eq(k, kl, "muse-glimmer.attention.sliding_window")) {
            int64_t v; if (rd_scalar_i64(&r, vt, &v)) goto fail_kv; e->swa_window = (int)v;
        } else if (key_eq(k, kl, "muse-glimmer.attention.layer_norm_rms_epsilon")) {
            if (rd_scalar_f32(&r, vt, &e->rms_eps)) goto fail_kv;
        } else if (key_eq(k, kl, "muse-glimmer.rope.freq_base")) {
            if (rd_scalar_f32(&r, vt, &e->rope_theta)) goto fail_kv;
        } else if (key_eq(k, kl, "muse-glimmer.logit_scale")) {
            if (rd_scalar_f32(&r, vt, &e->logit_scale)) goto fail_kv;
        } else if (key_eq(k, kl, "muse-glimmer.final_logit_softcapping")) {
            if (rd_scalar_f32(&r, vt, &e->logit_softcap)) goto fail_kv;
        } else if (key_eq(k, kl, "muse-glimmer.attention.sliding_window_pattern")) {
            if (vt != GT_ARRAY) goto fail_kv;
            uint32_t at; uint64_t al; if (rd_u32(&r, &at) || rd_u64(&r, &al)) goto fail_kv;
            for (uint64_t j = 0; j < al; j++) {
                int64_t v = 0; if (rd_scalar_i64(&r, at, &v)) goto fail_kv;
                if (j < GL_MAX_LAYERS) e->is_swa[j] = v ? 1 : 0;
            }
            has_swa_pattern = 1;
        } else if (key_eq(k, kl, "tokenizer.ggml.tokens")) {
            if (vt != GT_ARRAY) goto fail_kv;
            uint32_t at; uint64_t al; if (rd_u32(&r, &at) || rd_u64(&r, &al) || at != GT_STRING) goto fail_kv;
            e->tok.n_tokens = (int64_t)al;
            e->tok.tokens = (GlVocabTok *)calloc(al, sizeof(GlVocabTok));
            size_t cap = 1; while (cap < (size_t)al * 2) cap <<= 1;
            e->tok.tok_cap = cap;
            e->tok.tok_map = (GlTokHashEntry *)calloc(cap, sizeof(GlTokHashEntry));
            if (!e->tok.tokens || !e->tok.tok_map) goto fail_kv;
            size_t mask = cap - 1;
            for (uint64_t j = 0; j < al; j++) {
                const char *sp; uint64_t sl; if (rd_str_view(&r, &sp, &sl)) goto fail_kv;
                char *copy = (char *)malloc((size_t)sl + 1);
                if (!copy) goto fail_kv;
                memcpy(copy, sp, (size_t)sl); copy[sl] = '\0';
                e->tok.tokens[j].text = copy;
                e->tok.tokens[j].len = (uint32_t)sl;
                e->tok.tokens[j].type = 1;
                uint64_t h = gl_fnv1a(copy, (size_t)sl);
                size_t idx = (size_t)h & mask;
                while (e->tok.tok_map[idx].hash != 0) idx = (idx + 1) & mask;
                e->tok.tok_map[idx].hash = h;
                e->tok.tok_map[idx].id = (int32_t)j;
            }
        } else if (key_eq(k, kl, "tokenizer.ggml.token_type")) {
            if (vt != GT_ARRAY) goto fail_kv;
            uint32_t at; uint64_t al; if (rd_u32(&r, &at) || rd_u64(&r, &al)) goto fail_kv;
            tok_types = (int32_t *)calloc(al, sizeof(int32_t));
            tok_types_count = al;
            for (uint64_t j = 0; j < al; j++) {
                int64_t v = 1; if (rd_scalar_i64(&r, at, &v)) goto fail_kv;
                tok_types[j] = (int32_t)v;
            }
        } else if (key_eq(k, kl, "tokenizer.ggml.merges")) {
            if (vt != GT_ARRAY) goto fail_kv;
            uint32_t at; uint64_t al; if (rd_u32(&r, &at) || rd_u64(&r, &al) || at != GT_STRING) goto fail_kv;
            merges_start = r.p;
            merges_count = al;
            for (uint64_t j = 0; j < al; j++) {
                const char *sp; uint64_t sl; if (rd_str_view(&r, &sp, &sl)) goto fail_kv;
            }
        } else {
            if (skip_val(&r, vt)) goto fail_kv;
        }
    }

    if (!has_swa_pattern) {
        for (int il = 0; il < e->n_layers; il++) {
            e->is_swa[il] = ((il % 4) != 3) ? 1 : 0;
        }
    }

    gl_init_gpt2_byte_maps(&e->tok);
    if (tok_types) {
        int64_t nspec = 0;
        for (int64_t j = 0; j < e->tok.n_tokens && (uint64_t)j < tok_types_count; j++) {
            e->tok.tokens[j].type = tok_types[j];
            if (tok_types[j] == 3 && e->tok.tokens[j].len > 0) nspec++;
        }
        e->tok.special_ids = (int32_t *)malloc((size_t)(nspec + 1) * sizeof(int32_t));
        e->tok.n_special = 0;
        for (int64_t j = 0; j < e->tok.n_tokens && (uint64_t)j < tok_types_count; j++) {
            if (tok_types[j] == 3 && e->tok.tokens[j].len > 0) {
                e->tok.special_ids[e->tok.n_special++] = (int32_t)j;
            }
        }
        for (int64_t a = 0; a < e->tok.n_special; a++) {
            for (int64_t b = a + 1; b < e->tok.n_special; b++) {
                if (e->tok.tokens[e->tok.special_ids[b]].len > e->tok.tokens[e->tok.special_ids[a]].len) {
                    int32_t tmp = e->tok.special_ids[a];
                    e->tok.special_ids[a] = e->tok.special_ids[b];
                    e->tok.special_ids[b] = tmp;
                }
            }
        }
        free(tok_types);
        tok_types = NULL;
    }

    if (merges_start && merges_count > 0 && e->tok.n_tokens > 0) {
        size_t cap = 1; while (cap < (size_t)merges_count * 2) cap <<= 1;
        e->tok.merge_cap = cap;
        e->tok.merge_map = (GlMergeEntry *)calloc(cap, sizeof(GlMergeEntry));
        if (!e->tok.merge_map) goto fail_kv;
        size_t mask = cap - 1;
        GlReader mr = { merges_start, e->trunk_map + e->trunk_file_size };
        char joined[1024];
        for (uint64_t rank = 0; rank < merges_count; rank++) {
            const char *sp; uint64_t sl; if (rd_str_view(&mr, &sp, &sl)) break;
            const char *space = (const char *)memchr(sp, ' ', (size_t)sl);
            if (!space) continue;
            size_t l1 = (size_t)(space - sp);
            size_t l2 = (size_t)sl - l1 - 1;
            if (l1 + l2 >= sizeof(joined)) continue;
            int id1 = gl_tok_lookup(&e->tok, sp, l1);
            int id2 = gl_tok_lookup(&e->tok, space + 1, l2);
            if (id1 < 0 || id2 < 0) continue;
            memcpy(joined, sp, l1);
            memcpy(joined + l1, space + 1, l2);
            int mid = gl_tok_lookup(&e->tok, joined, l1 + l2);
            if (mid < 0) continue;
            uint64_t k = gl_pair_key(id1, id2) + 1;
            uint64_t h = (k ^ (k >> 30)) * 0xbf58476d1ce4e5b9ull;
            h = (h ^ (h >> 27)) * 0x94d049bb133111ebull;
            size_t idx = (size_t)h & mask;
            while (e->tok.merge_map[idx].key != 0 && e->tok.merge_map[idx].key != k) idx = (idx + 1) & mask;
            if (e->tok.merge_map[idx].key == 0) {
                e->tok.merge_map[idx].key = k;
                e->tok.merge_map[idx].rank = (int32_t)rank;
                e->tok.merge_map[idx].merged_id = mid;
            }
        }
    }

    {
        typedef struct { const char *name; uint64_t nlen; GlTensor t; } RawT;
        RawT *raw = (RawT *)calloc((size_t)n_tensors, sizeof(RawT));
        if (!raw) goto fail_kv;
        for (uint64_t i = 0; i < n_tensors; i++) {
            const char *name; uint64_t nlen; uint32_t nd = 0, tt = 0; uint64_t off = 0;
            if (rd_str_view(&r, &name, &nlen) || rd_u32(&r, &nd) || nd > 4) { free(raw); goto fail_kv; }
            GlTensor t; memset(&t, 0, sizeof(t));
            t.ndims = nd; t.present = 1;
            for (uint32_t d = 0; d < nd; d++) if (rd_u64(&r, &t.dims[d])) { free(raw); goto fail_kv; }
            if (rd_u32(&r, &tt) || rd_u64(&r, &off)) { free(raw); goto fail_kv; }
            t.type = tt; t.offset = off; t.nbytes = gl_tensor_nbytes(tt, nd, t.dims);
            raw[i].name = name; raw[i].nlen = nlen; raw[i].t = t;
        }
        uint64_t pos = (uint64_t)(r.p - e->trunk_map);
        uint64_t data_offset = (pos + alignment - 1) & ~(alignment - 1);
        for (uint64_t i = 0; i < n_tensors; i++) {
            raw[i].t.offset += data_offset;
            if (raw[i].t.offset + raw[i].t.nbytes > e->trunk_file_size) {
                free(raw);
                if (err) snprintf(err, err_cap, "truncated tensor in %s", path);
                return -1;
            }
            gl_bind_trunk_tensor(e, raw[i].name, raw[i].nlen, &raw[i].t);
        }
        free(raw);
    }

    if (!e->tok_embd.present || !e->output_norm.present || !e->output.present) {
        if (err) snprintf(err, err_cap, "missing required Muse Glimmer tensors in %s", path);
        return -1;
    }
    return 0;

fail_kv:
    free(tok_types);
    if (err && !err[0]) snprintf(err, err_cap, "failed parsing trunk GGUF %s", path);
    return -1;
}

static int gl_load_dflash_gguf(GlMetalEngine *e, const char *path, char *err, size_t err_cap) {
    if (gl_map_file(path, &e->df_map, &e->df_file_size, &e->df_map_size, err, err_cap) != 0) return -1;

    GlReader r = { e->df_map, e->df_map + e->df_file_size };
    uint32_t magic = 0, ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (rd_u32(&r, &magic) || magic != GL_GGUF_MAGIC || rd_u32(&r, &ver) || (ver != 2 && ver != 3) ||
        rd_u64(&r, &n_tensors) || rd_u64(&r, &n_kv)) {
        if (err) snprintf(err, err_cap, "invalid DFlash GGUF header in %s", path);
        return -1;
    }

    uint64_t alignment = 32;
    e->df_block_size = 16;
    e->df_n_kv_heads = 8;
    e->df_mask_tok = 201818;
    const int32_t default_taps[5] = { 2, 14, 26, 38, 50 };
    memcpy(e->df_target_layers, default_taps, sizeof(default_taps));

    for (uint64_t i = 0; i < n_kv; i++) {
        const char *k; uint64_t kl; uint32_t vt;
        if (rd_str_view(&r, &k, &kl) || rd_u32(&r, &vt)) goto fail_df;
        if (key_eq(k, kl, "general.alignment")) {
            int64_t a = 32; if (rd_scalar_i64(&r, vt, &a)) goto fail_df;
            if (a > 0) alignment = (uint64_t)a;
        } else if (key_eq(k, kl, "dflash.block_size")) {
            int64_t v; if (rd_scalar_i64(&r, vt, &v)) goto fail_df; e->df_block_size = (int)v;
        } else if (key_eq(k, kl, "dflash.attention.head_count_kv")) {
            int64_t v; if (rd_scalar_i64(&r, vt, &v)) goto fail_df; e->df_n_kv_heads = (int)v;
        } else if (key_eq(k, kl, "tokenizer.ggml.mask_token_id")) {
            int64_t v; if (rd_scalar_i64(&r, vt, &v)) goto fail_df; e->df_mask_tok = (int)v;
        } else if (key_eq(k, kl, "dflash.logit_scale")) {
            if (rd_scalar_f32(&r, vt, &e->df_logit_scale)) goto fail_df;
        } else if (key_eq(k, kl, "dflash.final_logit_softcapping")) {
            if (rd_scalar_f32(&r, vt, &e->df_logit_softcap)) goto fail_df;
        } else if (key_eq(k, kl, "dflash.target_layers")) {
            if (vt != GT_ARRAY) goto fail_df;
            uint32_t at; uint64_t al; if (rd_u32(&r, &at) || rd_u64(&r, &al) || al != 5) goto fail_df;
            for (uint64_t j = 0; j < 5; j++) {
                int64_t v = 0; if (rd_scalar_i64(&r, at, &v)) goto fail_df;
                e->df_target_layers[j] = (int32_t)v;
            }
        } else {
            if (skip_val(&r, vt)) goto fail_df;
        }
    }

    {
        typedef struct { const char *name; uint64_t nlen; GlTensor t; } RawT;
        RawT *raw = (RawT *)calloc((size_t)n_tensors, sizeof(RawT));
        if (!raw) goto fail_df;
        for (uint64_t i = 0; i < n_tensors; i++) {
            const char *name; uint64_t nlen; uint32_t nd = 0, tt = 0; uint64_t off = 0;
            if (rd_str_view(&r, &name, &nlen) || rd_u32(&r, &nd) || nd > 4) { free(raw); goto fail_df; }
            GlTensor t; memset(&t, 0, sizeof(t));
            t.ndims = nd; t.present = 1;
            for (uint32_t d = 0; d < nd; d++) if (rd_u64(&r, &t.dims[d])) { free(raw); goto fail_df; }
            if (rd_u32(&r, &tt) || rd_u64(&r, &off)) { free(raw); goto fail_df; }
            t.type = tt; t.offset = off; t.nbytes = gl_tensor_nbytes(tt, nd, t.dims);
            raw[i].name = name; raw[i].nlen = nlen; raw[i].t = t;
        }
        uint64_t pos = (uint64_t)(r.p - e->df_map);
        uint64_t data_offset = (pos + alignment - 1) & ~(alignment - 1);
        for (uint64_t i = 0; i < n_tensors; i++) {
            raw[i].t.offset += data_offset;
            if (raw[i].t.offset + raw[i].t.nbytes > e->df_file_size) { free(raw); goto fail_df; }
            gl_bind_dflash_tensor(e, raw[i].name, raw[i].nlen, &raw[i].t);
        }
        free(raw);
    }

    if (!e->df_fc.present || !e->df_enc_norm.present || !e->df_out_norm.present ||
        !e->df_sel_hidden.present || !e->df_sel_pred.present || !e->df_sel_succ.present) {
        if (err) snprintf(err, err_cap, "missing required DFlash-2 tensors in %s", path);
        return -1;
    }
    return 0;

fail_df:
    if (err && !err[0]) snprintf(err, err_cap, "failed parsing DFlash GGUF %s", path);
    return -1;
}

static int gl_resolve_kernels_path(const char *explicit_path, char *out, size_t out_cap) {
    struct stat st;
    if (explicit_path && explicit_path[0] && stat(explicit_path, &st) == 0 && S_ISREG(st.st_mode)) {
        snprintf(out, out_cap, "%s", explicit_path);
        return 0;
    }
    static const char *const names[2] = { "glimmer-kernels-cuda.ptxb", "glimmer-kernels-cuda.cu" };
#if defined(__linux__)
    {
        char exe[960];
        ssize_t elen = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
        if (elen > 0) {
            exe[elen] = '\0';
            char *slash = strrchr(exe, '/');
            if (slash) {
                *slash = '\0';
                for (int i = 0; i < 2; i++) {
                    int n = snprintf(out, out_cap, "%s/%s", exe, names[i]);
                    if (n > 0 && (size_t)n < out_cap && stat(out, &st) == 0 && S_ISREG(st.st_mode)) return 0;
                }
            }
        }
    }
#elif defined(__APPLE__)
    {
        char exe[1024];
        uint32_t esz = sizeof(exe);
        if (_NSGetExecutablePath(exe, &esz) == 0) {
            char *slash = strrchr(exe, '/');
            if (slash) {
                *slash = '\0';
                for (int i = 0; i < 2; i++) {
                    snprintf(out, out_cap, "%s/%s", exe, names[i]);
                    if (stat(out, &st) == 0 && S_ISREG(st.st_mode)) return 0;
                }
            }
        }
    }
#endif
    const char *home = getenv("HOME");
    if (home && home[0]) {
        for (int i = 0; i < 2; i++) {
            snprintf(out, out_cap, "%s/.openagents/bin/%s", home, names[i]);
            if (stat(out, &st) == 0 && S_ISREG(st.st_mode)) return 0;
        }
    }
    for (int i = 0; i < 2; i++) {
        snprintf(out, out_cap, "psionic/build-glimmer/%s", names[i]);
        if (stat(out, &st) == 0 && S_ISREG(st.st_mode)) return 0;
    }
    return -1;
}

/* Confidential-Compute-safe staged upload/download via a 32 MiB pinned host bounce buffer. */
static int gl_upload_staged(PcBuffer dst, const void *src, size_t bytes, PcStream stream) {
    if (bytes == 0) return 0;
    const size_t chunk_cap = 32u * 1024u * 1024u;
    size_t bounce_sz = bytes < chunk_cap ? bytes : chunk_cap;
    void *pinned = NULL;
    if (pc_host_alloc(bounce_sz, &pinned) != PC_OK || !pinned) return -1;
    const uint8_t *sp = (const uint8_t *)src;
    size_t done = 0;
    while (done < bytes) {
        size_t n = bytes - done;
        if (n > bounce_sz) n = bounce_sz;
        memcpy(pinned, sp + done, n);
        if (pc_upload(dst + (PcBuffer)done, pinned, n, stream) != PC_OK ||
            pc_sync_stream(stream) != PC_OK) {
            pc_host_free(pinned);
            return -1;
        }
        done += n;
    }
    pc_host_free(pinned);
    return 0;
}

static int gl_download_staged(void *dst, PcBuffer src, size_t bytes, PcStream stream) {
    if (bytes == 0) return 0;
    const size_t chunk_cap = 32u * 1024u * 1024u;
    size_t bounce_sz = bytes < chunk_cap ? bytes : chunk_cap;
    void *pinned = NULL;
    if (pc_host_alloc(bounce_sz, &pinned) != PC_OK || !pinned) return -1;
    uint8_t *dp = (uint8_t *)dst;
    size_t done = 0;
    while (done < bytes) {
        size_t n = bytes - done;
        if (n > bounce_sz) n = bounce_sz;
        if (pc_download(pinned, src + (PcBuffer)done, n, stream) != PC_OK ||
            pc_sync_stream(stream) != PC_OK) {
            pc_host_free(pinned);
            return -1;
        }
        memcpy(dp + done, pinned, n);
        done += n;
    }
    pc_host_free(pinned);
    return 0;
}

/* ---- Parallel Q4_K -> CUDA `Q4B` (`GK = 32`, `has_dmin = 1`) Repacker & Row Concatenator ---- */
typedef struct {
    GlTensor       *t;
    int             repack_q4b;
    int             n_srcs;
    const GlTensor *srcs[4];
    uint64_t        src_off;
    uint64_t        src_bytes;
    uint64_t        dst_qs_off;
    uint64_t        dst_ds_off;
    uint64_t        dst_mn_off;
    uint64_t        qs_bytes;
} GlPackJob;

typedef struct {
    int      job_idx;
    uint64_t src_off;
    int      dst_row_off;
    int      r_beg;
    int      r_end;
} GlPackUnit;

typedef struct {
    const uint8_t *src_base;
    uint8_t       *dst_base;
    GlPackJob     *jobs;
    GlPackUnit    *units;
    int            n_units;
    atomic_int     next_unit;
} GlPackCtx;

static inline void gl_pack_q4ks_lane(const uint8_t *qs, int c0, uint32_t *out0, uint32_t *out1) {
    uint8_t b0 = qs[c0 + 0],  b1 = qs[c0 + 1];
    uint8_t b2 = qs[c0 + 8],  b3 = qs[c0 + 9];
    uint8_t b4 = qs[c0 + 16], b5 = qs[c0 + 17];
    uint8_t b6 = qs[c0 + 24], b7 = qs[c0 + 25];
    *out0 = (uint32_t)(b0 & 15u) | ((uint32_t)(b1 & 15u) << 4) |
            ((uint32_t)(b2 & 15u) << 8) | ((uint32_t)(b3 & 15u) << 12) |
            ((uint32_t)(b4 & 15u) << 16) | ((uint32_t)(b5 & 15u) << 20) |
            ((uint32_t)(b6 & 15u) << 24) | ((uint32_t)(b7 & 15u) << 28);
    *out1 = (uint32_t)(b0 >> 4) | ((uint32_t)(b1 >> 4) << 4) |
            ((uint32_t)(b2 >> 4) << 8) | ((uint32_t)(b3 >> 4) << 12) |
            ((uint32_t)(b4 >> 4) << 16) | ((uint32_t)(b5 >> 4) << 20) |
            ((uint32_t)(b6 >> 4) << 24) | ((uint32_t)(b7 >> 4) << 28);
}

static void gl_repack_q4ks_rows(const uint8_t *src_tensor,
                                uint32_t *dst_qs_u32, uint32_t *dst_hdr_u32,
                                int tot_rows, int cols, int dst_row_off, int r_beg, int r_end) {
    int n_sb = cols >> 8;
    size_t src_row_bytes = (size_t)n_sb * 144u;
    uint8_t zero32[32];
    memset(zero32, 0, sizeof(zero32));
    (void)tot_rows;

    for (int r_loc = r_beg; r_loc < r_end; r_loc += 16) {
        int mt = (dst_row_off + r_loc) >> 4;
        for (int sb = 0; sb < n_sb; sb++) {
            size_t st_idx = (size_t)mt * (size_t)n_sb + (size_t)sb;
            for (int dr = 0; dr < 16; dr++) {
                uint32_t *hdst = dst_hdr_u32 + (st_idx * 16u + (size_t)dr) * 4u;
                if (r_loc + dr < r_end) {
                    memcpy(hdst, src_tensor + (size_t)(r_loc + dr) * src_row_bytes + (size_t)sb * 144u, 16u);
                } else {
                    memset(hdst, 0, 16u);
                }
            }
            for (int p = 0; p < 4; p++) {
                size_t p_off = 16u + (size_t)p * 32u;
                for (int g = 0; g < 8; g++) {
                    const uint8_t *qs_l = (r_loc + g < r_end)
                        ? (src_tensor + (size_t)(r_loc + g) * src_row_bytes + (size_t)sb * 144u + p_off)
                        : zero32;
                    const uint8_t *qs_h = (r_loc + 8 + g < r_end)
                        ? (src_tensor + (size_t)(r_loc + 8 + g) * src_row_bytes + (size_t)sb * 144u + p_off)
                        : zero32;
                    for (int t = 0; t < 4; t++) {
                        int lane = g * 4 + t;
                        uint32_t *qdst = dst_qs_u32 + ((st_idx * 4u + (size_t)p) * 32u + (size_t)lane) * 4u;
                        gl_pack_q4ks_lane(qs_l, t * 2, &qdst[0], &qdst[2]);
                        gl_pack_q4ks_lane(qs_h, t * 2, &qdst[1], &qdst[3]);
                    }
                }
            }
        }
    }
}

static void *gl_pack_worker_fn(void *arg) {
    GlPackCtx *ctx = (GlPackCtx *)arg;
    for (;;) {
        int u = atomic_fetch_add_explicit(&ctx->next_unit, 1, memory_order_relaxed);
        if (u >= ctx->n_units) break;
        const GlPackUnit *un = &ctx->units[u];
        const GlPackJob *jb = &ctx->jobs[un->job_idx];
        if (!jb->repack_q4b) {
            memcpy(ctx->dst_base + jb->dst_qs_off, ctx->src_base + jb->src_off, (size_t)jb->src_bytes);
        } else {
            int cols = (int)jb->t->dims[0];
            int tot_rows = (int)jb->t->dims[1];
            gl_repack_q4ks_rows(ctx->src_base + un->src_off,
                                (uint32_t *)(ctx->dst_base + jb->dst_qs_off),
                                (uint32_t *)(ctx->dst_base + jb->dst_ds_off),
                                tot_rows, cols, un->dst_row_off, un->r_beg, un->r_end);
        }
    }
    return NULL;
}

static size_t gl_layout_pack_jobs(GlPackJob *jobs, int n_jobs, int *out_max_units) {
    uint64_t cur_off = 0;
    int max_units = 0;
    for (int i = 0; i < n_jobs; i++) {
        GlTensor *t = jobs[i].t;
        cur_off = (cur_off + 63ull) & ~63ull;
        jobs[i].dst_qs_off = cur_off;
        if (jobs[i].repack_q4b) {
            if (jobs[i].n_srcs == 0) {
                jobs[i].n_srcs = 1;
                jobs[i].srcs[0] = t;
            }
            uint64_t cols = jobs[i].srcs[0]->dims[0];
            uint64_t tot_rows = 0;
            for (int s = 0; s < jobs[i].n_srcs; s++) {
                uint64_t sr = jobs[i].srcs[s]->dims[1];
                tot_rows += sr;
                max_units += (int)((sr + 511ull) / 512ull);
            }
            uint64_t m_tiles16 = (tot_rows + 15ull) >> 4;
            uint64_t sb_cols = cols >> 8;
            uint64_t qs_b = m_tiles16 * sb_cols * 2048ull;
            uint64_t hdr_b = m_tiles16 * sb_cols * 256ull;
            jobs[i].qs_bytes = qs_b;
            cur_off += qs_b;
            cur_off = (cur_off + 63ull) & ~63ull;
            jobs[i].dst_ds_off = cur_off;
            jobs[i].dst_mn_off = hdr_b;
            cur_off += hdr_b;
        } else {
            jobs[i].src_off = t->offset;
            jobs[i].src_bytes = t->nbytes;
            jobs[i].qs_bytes = t->nbytes;
            jobs[i].dst_ds_off = 0;
            jobs[i].dst_mn_off = 0;
            cur_off += t->nbytes;
            max_units += 1;
        }
    }
    if (out_max_units) *out_max_units = max_units;
    return (size_t)((cur_off + 4095ull) & ~4095ull);
}

static int gl_exec_pack_jobs_to_mem(GlPackJob *jobs, int n_jobs, int max_units,
                                    const uint8_t *src_map, uint8_t *dst_mem) {
    if (n_jobs <= 0) return 0;
    for (int i = 0; i < n_jobs; i++) {
        if (jobs[i].repack_q4b) {
            uint64_t cols = jobs[i].srcs[0]->dims[0];
            uint64_t tot_rows = 0;
            for (int s = 0; s < jobs[i].n_srcs; s++) tot_rows += jobs[i].srcs[s]->dims[1];
            jobs[i].t->dims[0] = cols;
            jobs[i].t->dims[1] = tot_rows;
            jobs[i].t->ndims = 2;
            jobs[i].t->present = 1;
        }
    }
    GlPackUnit *units = (GlPackUnit *)calloc((size_t)(max_units + 1), sizeof(GlPackUnit));
    if (!units) return -1;
    int nu = 0;
    for (int i = 0; i < n_jobs; i++) {
        if (!jobs[i].repack_q4b) {
            units[nu].job_idx = i;
            nu++;
        } else {
            int row_acc = 0;
            for (int s = 0; s < jobs[i].n_srcs; s++) {
                int srows = (int)jobs[i].srcs[s]->dims[1];
                uint64_t soff = jobs[i].srcs[s]->offset;
                for (int r0 = 0; r0 < srows; r0 += 512) {
                    int r1 = r0 + 512;
                    if (r1 > srows) r1 = srows;
                    units[nu].job_idx = i;
                    units[nu].src_off = soff;
                    units[nu].dst_row_off = row_acc;
                    units[nu].r_beg = r0;
                    units[nu].r_end = r1;
                    nu++;
                }
                row_acc += srows;
            }
        }
    }

    GlPackCtx ctx;
    ctx.src_base = src_map;
    ctx.dst_base = dst_mem;
    ctx.jobs = jobs;
    ctx.units = units;
    ctx.n_units = nu;
    atomic_init(&ctx.next_unit, 0);

    pthread_t th[8];
    int n_th = 8;
    for (int k = 0; k < n_th; k++) pthread_create(&th[k], NULL, gl_pack_worker_fn, &ctx);
    for (int k = 0; k < n_th; k++) pthread_join(th[k], NULL);
    free(units);

    for (int i = 0; i < n_jobs; i++) {
        jobs[i].t->offset = jobs[i].dst_qs_off;
        jobs[i].t->nbytes = jobs[i].qs_bytes;
        jobs[i].t->ds_off = jobs[i].dst_ds_off;
        jobs[i].t->mn_off = jobs[i].dst_mn_off;
    }
    return 0;
}

static int gl_pack_gguf_to_cuda(GlPackJob *jobs, int n_jobs, const uint8_t *src_map,
                                PcStream stream, PcBuffer *out_buf, size_t *out_bytes,
                                char *err, size_t err_cap) {
    int max_units = 0;
    size_t total = gl_layout_pack_jobs(jobs, n_jobs, &max_units);
    if (total == 0) {
        *out_buf = 0;
        if (out_bytes) *out_bytes = 0;
        return 0;
    }
    if (pc_alloc(total, out_buf) != PC_OK) {
        if (err) snprintf(err, err_cap, "CUDA weight VRAM alloc failed (%0.2f GiB): %s",
                          (double)total / (1024.0 * 1024.0 * 1024.0), pc_log());
        return -1;
    }

    /* Stream-pack job-by-job through a bounded host buffer so 16 GiB loads never spike 15 GiB of anon RAM. */
    size_t max_job_end = 0;
    for (int i = 0; i < n_jobs; i++) {
        size_t jsz = 0;
        if (jobs[i].repack_q4b) {
            jsz = (size_t)((jobs[i].dst_ds_off - jobs[i].dst_qs_off) + jobs[i].dst_mn_off);
        } else {
            jsz = (size_t)jobs[i].qs_bytes;
        }
        if (jsz > max_job_end) max_job_end = jsz;
    }
    size_t stage_cap = (max_job_end + 4095u) & ~(size_t)4095u;
    if (stage_cap < 4096u) stage_cap = 4096u;
    uint8_t *host_stage = (uint8_t *)malloc(stage_cap);
    if (!host_stage) {
        if (err) snprintf(err, err_cap, "host staging alloc failed (%0.2f MiB)",
                          (double)stage_cap / (1024.0 * 1024.0));
        return -1;
    }

    for (int i = 0; i < n_jobs; i++) {
        uint64_t orig_qs = jobs[i].dst_qs_off;
        uint64_t orig_ds = jobs[i].dst_ds_off;
        uint64_t orig_mn = jobs[i].dst_mn_off;
        size_t jbytes = 0;
        jobs[i].dst_qs_off = 0;
        if (jobs[i].repack_q4b) {
            uint64_t rel_ds = orig_ds - orig_qs;
            jobs[i].dst_ds_off = rel_ds;
            jbytes = (size_t)(rel_ds + orig_mn);
        } else {
            jobs[i].dst_ds_off = 0;
            jbytes = (size_t)jobs[i].qs_bytes;
        }
        int u_max = 2;
        if (jobs[i].repack_q4b) {
            for (int s = 0; s < jobs[i].n_srcs; s++) {
                u_max += (int)((jobs[i].srcs[s]->dims[1] + 511ull) / 512ull);
            }
        }
        if (gl_exec_pack_jobs_to_mem(&jobs[i], 1, u_max, src_map, host_stage) != 0 ||
            gl_upload_staged(*out_buf + (PcBuffer)orig_qs, host_stage, jbytes, stream) != 0) {
            free(host_stage);
            if (err) snprintf(err, err_cap, "CUDA weight upload failed: %s", pc_log());
            return -1;
        }
        jobs[i].dst_qs_off = orig_qs;
        jobs[i].dst_ds_off = orig_ds;
        jobs[i].dst_mn_off = orig_mn;
        jobs[i].t->offset = orig_qs;
        jobs[i].t->nbytes = jobs[i].qs_bytes;
        jobs[i].t->ds_off = orig_ds;
        jobs[i].t->mn_off = orig_mn;
    }
    free(host_stage);
    if (out_bytes) *out_bytes = total;
    return 0;
}

/* ---- Safetensors (`NVFP4`, `fractional_q4` `INT4`, `BF16`) Multi-Shard Loader & Packer ---- */
static int gl_st_pack_linear(const GlStArchive *ar, int wmode,
                             const char *const *prefixes, const int *unperm_h, int n_srcs,
                             int cols, int is_w4a4, float *out_in_scale,
                             uint8_t *dst, GlTensor *out_t, uint64_t *inout_off,
                             char *err, size_t err_cap) {
    uint64_t base_off = (*inout_off + 63ull) & ~63ull;
    int tot_rows = 0;
    const GlStEntry *ew[4] = {0}, *esc[4] = {0}, *eof[4] = {0};
    float ws2[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float ins[4] = {1.0f, 1.0f, 1.0f, 1.0f};

    for (int s = 0; s < n_srcs; s++) {
        char kw[160], ksc[160], kof[160], ks2[160], kin[160];
        if (wmode == GL_WMODE_NVFP4) {
            snprintf(kw,  sizeof(kw),  "%s.weight",         prefixes[s]);
            snprintf(ksc, sizeof(ksc), "%s.weight_scale",   prefixes[s]);
            snprintf(ks2, sizeof(ks2), "%s.weight_scale_2", prefixes[s]);
            snprintf(kin, sizeof(kin), "%s.input_scale",    prefixes[s]);
            ew[s]  = gl_st_find(ar, kw);
            esc[s] = gl_st_find(ar, ksc);
            if (!ew[s] || !esc[s] || ew[s]->ndims != 2 || esc[s]->ndims != 2 ||
                ew[s]->shape[1] != (cols / 2) || esc[s]->shape[1] != (cols / 16) ||
                gl_st_read_scalar_f32(ar, ks2, &ws2[s]) != 0) {
                if (err) snprintf(err, err_cap, "missing/invalid NVFP4 tensor %s", prefixes[s]);
                return -1;
            }
            if (is_w4a4) {
                if (gl_st_read_scalar_f32(ar, kin, &ins[s]) != 0) {
                    if (err) snprintf(err, err_cap, "missing NVFP4 input_scale on %s", prefixes[s]);
                    return -1;
                }
            }
            int srows = (int)ew[s]->shape[0];
#ifdef GL_HAS_COAX_CONFIG
            coax_t_GlNvfp4TensorSpec nsp;
            nsp.rows            = (int64_t)srows;
            nsp.cols            = (int64_t)cols;
            nsp.packed_cols     = (int64_t)ew[s]->shape[1];
            nsp.scale_cols      = (int64_t)esc[s]->shape[1];
            nsp.block_size      = 16;
            nsp.has_input_scale = is_w4a4 ? 1 : 0;
            nsp.weight_scale_2  = ws2[s];
            nsp.input_scale     = is_w4a4 ? ins[s] : 1.0f;
            if (gl_admit_nvfp4_tensor(nsp) != COAX_GlStatus_ok) {
                if (err) snprintf(err, err_cap, "#authority gl_admit_nvfp4_tensor rejected %s", prefixes[s]);
                return -1;
            }
#endif
            tot_rows += srows;
        } else if (wmode == GL_WMODE_FQ4) {
            snprintf(kw,  sizeof(kw),  "%s.weight_packed", prefixes[s]);
            snprintf(ksc, sizeof(ksc), "%s.weight_scale",  prefixes[s]);
            snprintf(kof, sizeof(kof), "%s.weight_offset", prefixes[s]);
            ew[s]  = gl_st_find(ar, kw);
            esc[s] = gl_st_find(ar, ksc);
            eof[s] = gl_st_find(ar, kof);
            if (!ew[s] || !esc[s] || !eof[s] || ew[s]->ndims != 2 ||
                ew[s]->shape[1] != (cols / 2) || esc[s]->shape[1] != (cols / 256) || eof[s]->shape[1] != (cols / 256)) {
                if (err) snprintf(err, err_cap, "missing/invalid fractional_q4 tensor %s", prefixes[s]);
                return -1;
            }
            int srows = (int)ew[s]->shape[0];
#ifdef GL_HAS_COAX_CONFIG
            coax_t_GlFq4TensorSpec fsp;
            fsp.rows          = (int64_t)srows;
            fsp.cols          = (int64_t)cols;
            fsp.packed_cols   = (int64_t)ew[s]->shape[1];
            fsp.scale_cols    = (int64_t)esc[s]->shape[1];
            fsp.group_size    = 256;
            fsp.kv_group_size = 32;
            fsp.act_bits      = 8;
            fsp.act_clamp     = 127;
            if (gl_admit_fq4_tensor(fsp) != COAX_GlStatus_ok) {
                if (err) snprintf(err, err_cap, "#authority gl_admit_fq4_tensor rejected %s", prefixes[s]);
                return -1;
            }
#endif
            tot_rows += srows;
        } else {
            snprintf(kw, sizeof(kw), "%s.weight", prefixes[s]);
            ew[s] = gl_st_find(ar, kw);
            if (!ew[s] || ew[s]->ndims != 2 || ew[s]->shape[1] != cols || ew[s]->dtype != GL_ST_BF16) {
                if (err) snprintf(err, err_cap, "missing/invalid BF16 tensor %s", prefixes[s]);
                return -1;
            }
            tot_rows += (int)ew[s]->shape[0];
        }
    }

    if (out_in_scale) *out_in_scale = ins[0];

    memset(out_t, 0, sizeof(*out_t));
    out_t->present = 1;
    out_t->ndims = 2;
    out_t->dims[0] = (uint64_t)cols;
    out_t->dims[1] = (uint64_t)tot_rows;

    if (wmode == GL_WMODE_NVFP4) {
        uint64_t qs_b = (uint64_t)tot_rows * (uint64_t)(cols / 2);
        uint64_t sc_b = (uint64_t)tot_rows * (uint64_t)(cols / 16);
        uint64_t s2_b = (uint64_t)tot_rows * 4ull;
        uint64_t qs_off = base_off;
        uint64_t sc_off = (qs_off + qs_b + 63ull) & ~63ull;
        uint64_t s2_off = (sc_off + sc_b + 63ull) & ~63ull;
        *inout_off = (s2_off + s2_b + 63ull) & ~63ull;
        out_t->type   = is_w4a4 ? GL_DTYPE_NVFP4_W4A4 : GL_DTYPE_NVFP4_W4A16;
        out_t->offset = qs_off;
        out_t->nbytes = qs_b;
        out_t->ds_off = sc_off;
        out_t->mn_off = s2_off;
        if (dst) {
            uint8_t *dq = dst;
            uint8_t *ds = dst + (sc_off - qs_off);
            float   *d2 = (float *)(dst + (s2_off - qs_off));
            int r_acc = 0;
            for (int s = 0; s < n_srcs; s++) {
                int sr = (int)ew[s]->shape[0];
                const uint8_t *sq = gl_st_ptr(ar, ew[s],  NULL);
                const uint8_t *ss = gl_st_ptr(ar, esc[s], NULL);
                int uh = unperm_h ? unperm_h[s] : 0;
                if (uh > 0) {
                    gl_unpermute_qk_rows(dq + (size_t)r_acc * (size_t)(cols / 2),  sq, uh, 128, (size_t)(cols / 2));
                    gl_unpermute_qk_rows(ds + (size_t)r_acc * (size_t)(cols / 16), ss, uh, 128, (size_t)(cols / 16));
                } else {
                    memcpy(dq + (size_t)r_acc * (size_t)(cols / 2),  sq, (size_t)sr * (size_t)(cols / 2));
                    memcpy(ds + (size_t)r_acc * (size_t)(cols / 16), ss, (size_t)sr * (size_t)(cols / 16));
                }
                float eff_s2 = is_w4a4 ? (ws2[s] * ins[s]) : ws2[s];
                for (int r = 0; r < sr; r++) d2[r_acc + r] = eff_s2;
                r_acc += sr;
            }
        }
        return 0;
    }

    if (wmode == GL_WMODE_FQ4) {
        int ng = cols / 256;
        uint64_t qs_b = (uint64_t)tot_rows * (uint64_t)(cols / 2);
        uint64_t so_b = (uint64_t)tot_rows * (uint64_t)ng * 4ull;
        uint64_t qs_off = base_off;
        uint64_t so_off = (qs_off + qs_b + 63ull) & ~63ull;
        *inout_off = (so_off + so_b + 63ull) & ~63ull;
        out_t->type   = GL_DTYPE_FQ4;
        out_t->offset = qs_off;
        out_t->nbytes = qs_b;
        out_t->ds_off = so_off;
        out_t->mn_off = so_b;
        if (dst) {
            uint8_t  *dq = dst;
            uint32_t *dso = (uint32_t *)(dst + (so_off - qs_off));
            int r_acc = 0;
            for (int s = 0; s < n_srcs; s++) {
                int sr = (int)ew[s]->shape[0];
                const uint8_t  *sq  = gl_st_ptr(ar, ew[s],  NULL);
                const uint16_t *ssc = (const uint16_t *)gl_st_ptr(ar, esc[s], NULL);
                const uint16_t *sof = (const uint16_t *)gl_st_ptr(ar, eof[s], NULL);
                int uh = unperm_h ? unperm_h[s] : 0;
                uint32_t *so_dst = dso + (size_t)r_acc * (size_t)ng;
                uint32_t *so_tmp = (uh > 0) ? (uint32_t *)malloc((size_t)sr * (size_t)ng * 4u) : so_dst;
                for (size_t i = 0; i < (size_t)sr * (size_t)ng; i++) {
                    so_tmp[i] = (uint32_t)ssc[i] | ((uint32_t)sof[i] << 16);
                }
                if (uh > 0) {
                    gl_unpermute_qk_rows(dq + (size_t)r_acc * (size_t)(cols / 2), sq, uh, 128, (size_t)(cols / 2));
                    gl_unpermute_qk_rows(so_dst, so_tmp, uh, 128, (size_t)ng * 4u);
                    free(so_tmp);
                } else {
                    memcpy(dq + (size_t)r_acc * (size_t)(cols / 2), sq, (size_t)sr * (size_t)(cols / 2));
                }
                r_acc += sr;
            }
        }
        return 0;
    }

    /* GL_WMODE_BF16 */
    uint64_t bf_b = (uint64_t)tot_rows * (uint64_t)cols * 2ull;
    *inout_off = (base_off + bf_b + 63ull) & ~63ull;
    out_t->type   = GL_DTYPE_BF16;
    out_t->offset = base_off;
    out_t->nbytes = bf_b;
    if (dst) {
        int r_acc = 0;
        for (int s = 0; s < n_srcs; s++) {
            int sr = (int)ew[s]->shape[0];
            const uint8_t *sq = gl_st_ptr(ar, ew[s], NULL);
            int uh = unperm_h ? unperm_h[s] : 0;
            if (uh > 0) {
                gl_unpermute_qk_rows(dst + (size_t)r_acc * (size_t)cols * 2u, sq, uh, 128, (size_t)cols * 2u);
            } else {
                memcpy(dst + (size_t)r_acc * (size_t)cols * 2u, sq, (size_t)sr * (size_t)cols * 2u);
            }
            r_acc += sr;
        }
    }
    return 0;
}

static int gl_upload_dflash_safetensors_cuda(GlMetalEngine *e, const GlStArchive *ar, int wmode,
                                             int use_host_lookup, size_t te_host_off,
                                             char *err, size_t err_cap) {
    int D = e->dim, H = e->hidden_dim;
    int q_dim = e->n_heads * 128;
    int kv_dim = e->df_n_kv_heads * 128;
    const uint64_t cb_bytes = (uint64_t)e->vocab_size * 256ull * 2ull;

    /* Pass 0: compute exact VRAM byte layout (`dst == NULL`) */
    uint64_t cur_off = 0;
    const char *p_fc[1] = { "fc" };
    if (gl_st_pack_linear(ar, wmode, p_fc, NULL, 1, 5 * D, 0, NULL, NULL, &e->df_fc, &cur_off, err, err_cap) != 0) return -1;

    auto_align_f32: ;
    #define LAYOUT_F32(tensor_field, nelems) do { \
        cur_off = (cur_off + 63ull) & ~63ull; \
        memset(&(tensor_field), 0, sizeof(tensor_field)); \
        (tensor_field).present = 1; (tensor_field).ndims = 1; (tensor_field).dims[0] = (uint64_t)(nelems); \
        (tensor_field).type = GL_DTYPE_F32; (tensor_field).offset = cur_off; \
        (tensor_field).nbytes = (uint64_t)(nelems) * 4ull; \
        cur_off = (cur_off + (tensor_field).nbytes + 63ull) & ~63ull; \
    } while (0)
    #define LAYOUT_BF16(tensor_field, rows_v, cols_v) do { \
        cur_off = (cur_off + 63ull) & ~63ull; \
        memset(&(tensor_field), 0, sizeof(tensor_field)); \
        (tensor_field).present = 1; (tensor_field).ndims = 2; \
        (tensor_field).dims[0] = (uint64_t)(cols_v); (tensor_field).dims[1] = (uint64_t)(rows_v); \
        (tensor_field).type = GL_DTYPE_BF16; (tensor_field).offset = cur_off; \
        (tensor_field).nbytes = (uint64_t)(rows_v) * (uint64_t)(cols_v) * 2ull; \
        cur_off = (cur_off + (tensor_field).nbytes + 63ull) & ~63ull; \
    } while (0)
    (void)&&auto_align_f32;

    LAYOUT_F32(e->df_enc_norm, D);
    LAYOUT_F32(e->df_out_norm, D);
    LAYOUT_BF16(e->df_sel_hidden, 256, D);

    if (!use_host_lookup) {
        cur_off = (cur_off + 63ull) & ~63ull;
        e->df_sel_pred = (GlTensor){ cur_off, cb_bytes, 0, 0, GL_DTYPE_BF16, 2, { 256, (uint64_t)e->vocab_size, 0, 0 }, 1 };
        cur_off = (cur_off + cb_bytes + 63ull) & ~63ull;
        e->df_sel_succ = (GlTensor){ cur_off, cb_bytes, 0, 0, GL_DTYPE_BF16, 2, { 256, (uint64_t)e->vocab_size, 0, 0 }, 1 };
        cur_off = (cur_off + cb_bytes + 63ull) & ~63ull;
    } else {
        e->df_sel_pred = (GlTensor){ te_host_off, cb_bytes, 0, 0, GL_DTYPE_BF16, 2, { 256, (uint64_t)e->vocab_size, 0, 0 }, 1 };
        uint64_t sp_pad = (cb_bytes + 63ull) & ~63ull;
        e->df_sel_succ = (GlTensor){ te_host_off + sp_pad, cb_bytes, 0, 0, GL_DTYPE_BF16, 2, { 256, (uint64_t)e->vocab_size, 0, 0 }, 1 };
    }

    for (int dl = 0; dl < 5; dl++) {
        GlDFlashLayer *L = &e->df_layers[dl];
        char pq[96], pk[96], pv[96], po[96], pg[96], pu[96], pd[96];
        snprintf(pq, sizeof(pq), "layers.%d.self_attn.q_proj", dl);
        snprintf(pk, sizeof(pk), "layers.%d.self_attn.k_proj", dl);
        snprintf(pv, sizeof(pv), "layers.%d.self_attn.v_proj", dl);
        snprintf(po, sizeof(po), "layers.%d.self_attn.o_proj", dl);
        snprintf(pg, sizeof(pg), "layers.%d.mlp.gate_proj", dl);
        snprintf(pu, sizeof(pu), "layers.%d.mlp.up_proj", dl);
        snprintf(pd, sizeof(pd), "layers.%d.mlp.down_proj", dl);
        const char *pqkv[3] = { pq, pk, pv };
        const char *p13[2]  = { pg, pu };

        LAYOUT_F32(L->attn_norm, D);
        if (gl_st_pack_linear(ar, wmode, pqkv, NULL, 3, D, 0, NULL, NULL, &L->attn_qkv, &cur_off, err, err_cap) != 0) return -1;
        if (gl_st_pack_linear(ar, wmode, (const char *[]){ po }, NULL, 1, q_dim, 0, NULL, NULL, &L->attn_output, &cur_off, err, err_cap) != 0) return -1;
        LAYOUT_F32(L->attn_q_norm, 128);
        LAYOUT_F32(L->attn_k_norm, 128);
        LAYOUT_F32(L->attn_conv_base, 4 * D);
        LAYOUT_BF16(L->attn_conv_proj, 1664, D);
        LAYOUT_F32(L->ffn_norm, D);
        if (gl_st_pack_linear(ar, wmode, p13, NULL, 2, D, 0, NULL, NULL, &L->ffn_13, &cur_off, err, err_cap) != 0) return -1;
        if (gl_st_pack_linear(ar, wmode, (const char *[]){ pd }, NULL, 1, H, 0, NULL, NULL, &L->ffn_down, &cur_off, err, err_cap) != 0) return -1;
        LAYOUT_F32(L->ffn_conv_base, 4 * D);
        LAYOUT_BF16(L->ffn_conv_proj, 1664, D);
    }

    size_t total = (size_t)((cur_off + 4095ull) & ~4095ull);
    if (pc_alloc(total, &e->df_buf) != PC_OK) {
        if (err) snprintf(err, err_cap, "CUDA DFlash safetensors alloc failed: %s", pc_log());
        return -1;
    }

    /* Stream-pack each tensor through a bounded staging buffer (`<= 280 MiB`). */
    size_t stage_cap = (size_t)(2u * H * D * 2u + 8u * 1024u * 1024u);
    uint8_t *stage = (uint8_t *)malloc(stage_cap);
    if (!stage) return -1;

    #define UP_STAGE(dst_off, nbytes_v) do { \
        if (gl_upload_staged(e->df_buf + (PcBuffer)(dst_off), stage, (size_t)(nbytes_v), e->stream) != 0) { \
            free(stage); return -1; \
        } \
    } while (0)
    #define UP_LIN(prefixes_arr, nsrc, cols_v, t_ptr) do { \
        uint64_t _o0 = (t_ptr)->offset, _end = _o0; \
        GlTensor _tmp; \
        if (gl_st_pack_linear(ar, wmode, (prefixes_arr), NULL, (nsrc), (cols_v), 0, NULL, stage, &_tmp, &_end, err, err_cap) != 0) { \
            free(stage); return -1; \
        } \
        UP_STAGE(_o0, _end - _o0); \
    } while (0)
    #define UP_VEC(st_key, t_field, nelems) do { \
        if (gl_st_copy_vec_f32(ar, (st_key), (float *)stage, (nelems), 0.0f) != 0) { \
            free(stage); if (err) snprintf(err, err_cap, "missing DFlash vec %s", (st_key)); return -1; \
        } \
        UP_STAGE((t_field).offset, (t_field).nbytes); \
    } while (0)
    #define UP_BF16_MAT(st_key, t_field) do { \
        const GlStEntry *_eb = gl_st_find(ar, (st_key)); \
        const uint8_t *_pb = _eb ? gl_st_ptr(ar, _eb, NULL) : NULL; \
        if (!_pb) { free(stage); if (err) snprintf(err, err_cap, "missing DFlash BF16 %s", (st_key)); return -1; } \
        if (gl_upload_staged(e->df_buf + (PcBuffer)(t_field).offset, _pb, (size_t)(t_field).nbytes, e->stream) != 0) { \
            free(stage); return -1; \
        } \
    } while (0)

    UP_LIN(p_fc, 1, 5 * D, &e->df_fc);
    UP_VEC("hidden_norm.weight", e->df_enc_norm, D);
    UP_VEC("norm.weight",        e->df_out_norm, D);
    UP_BF16_MAT("candidate_selector.hidden_projection.weight", e->df_sel_hidden);

    {
        const GlStEntry *ep = gl_st_find(ar, "candidate_selector.predecessor_codebook");
        const GlStEntry *es = gl_st_find(ar, "candidate_selector.successor_codebook");
        const uint16_t *pp = ep ? (const uint16_t *)gl_st_ptr(ar, ep, NULL) : NULL;
        const uint16_t *ps = es ? (const uint16_t *)gl_st_ptr(ar, es, NULL) : NULL;
        if (!pp || !ps) { free(stage); if (err) snprintf(err, err_cap, "missing DFlash selector codebooks"); return -1; }
        if (use_host_lookup) {
            memcpy(e->h_lookup_pinned + e->df_sel_pred.offset, pp, (size_t)cb_bytes);
            memcpy(e->h_lookup_pinned + e->df_sel_succ.offset, ps, (size_t)cb_bytes);
            e->df_sel_base = (PcBuffer)(uintptr_t)e->h_lookup_pinned;
        } else {
            if (gl_upload_staged(e->df_buf + (PcBuffer)e->df_sel_pred.offset, (const uint8_t *)pp, (size_t)cb_bytes, e->stream) != 0) {
                free(stage); return -1;
            }
            if (gl_upload_staged(e->df_buf + (PcBuffer)e->df_sel_succ.offset, (const uint8_t *)ps, (size_t)cb_bytes, e->stream) != 0) {
                free(stage); return -1;
            }
            e->df_sel_base = e->df_buf;
        }
    }

    for (int dl = 0; dl < 5; dl++) {
        GlDFlashLayer *L = &e->df_layers[dl];
        char k1[96], pq[96], pk[96], pv[96], po[96], pg[96], pu[96], pd[96];
        snprintf(pq, sizeof(pq), "layers.%d.self_attn.q_proj", dl);
        snprintf(pk, sizeof(pk), "layers.%d.self_attn.k_proj", dl);
        snprintf(pv, sizeof(pv), "layers.%d.self_attn.v_proj", dl);
        snprintf(po, sizeof(po), "layers.%d.self_attn.o_proj", dl);
        snprintf(pg, sizeof(pg), "layers.%d.mlp.gate_proj", dl);
        snprintf(pu, sizeof(pu), "layers.%d.mlp.up_proj", dl);
        snprintf(pd, sizeof(pd), "layers.%d.mlp.down_proj", dl);
        const char *pqkv[3] = { pq, pk, pv };
        const char *p13[2]  = { pg, pu };

        snprintf(k1, sizeof(k1), "layers.%d.input_layernorm.weight", dl); UP_VEC(k1, L->attn_norm, D);
        UP_LIN(pqkv, 3, D, &L->attn_qkv);
        UP_LIN((const char *[]){ po }, 1, q_dim, &L->attn_output);
        snprintf(k1, sizeof(k1), "layers.%d.self_attn.q_norm.weight", dl); UP_VEC(k1, L->attn_q_norm, 128);
        snprintf(k1, sizeof(k1), "layers.%d.self_attn.k_norm.weight", dl); UP_VEC(k1, L->attn_k_norm, 128);
        snprintf(k1, sizeof(k1), "layers.%d.attention_conv.base_kernel", dl);
        {
            const GlStEntry *ec = gl_st_find(ar, k1);
            const uint16_t *pc = ec ? (const uint16_t *)gl_st_ptr(ar, ec, NULL) : NULL;
            if (!pc) { free(stage); return -1; }
            float *fc = (float *)stage;
            for (int j = 0; j < 4 * D; j++) fc[j] = gl_st_bf16_to_f32(pc[j]);
            UP_STAGE(L->attn_conv_base.offset, L->attn_conv_base.nbytes);
        }
        snprintf(k1, sizeof(k1), "layers.%d.attention_conv.kernel_projection.weight", dl); UP_BF16_MAT(k1, L->attn_conv_proj);
        snprintf(k1, sizeof(k1), "layers.%d.post_attention_layernorm.weight", dl); UP_VEC(k1, L->ffn_norm, D);
        UP_LIN(p13, 2, D, &L->ffn_13);
        UP_LIN((const char *[]){ pd }, 1, H, &L->ffn_down);
        snprintf(k1, sizeof(k1), "layers.%d.mlp_conv.base_kernel", dl);
        {
            const GlStEntry *ec = gl_st_find(ar, k1);
            const uint16_t *pc = ec ? (const uint16_t *)gl_st_ptr(ar, ec, NULL) : NULL;
            if (!pc) { free(stage); return -1; }
            float *fc = (float *)stage;
            for (int j = 0; j < 4 * D; j++) fc[j] = gl_st_bf16_to_f32(pc[j]);
            UP_STAGE(L->ffn_conv_base.offset, L->ffn_conv_base.nbytes);
        }
        snprintf(k1, sizeof(k1), "layers.%d.mlp_conv.kernel_projection.weight", dl); UP_BF16_MAT(k1, L->ffn_conv_proj);

        /* Slice `[k_proj; v_proj]` directly out of `attn_qkv` */
        uint64_t q_rows = (uint64_t)q_dim;
        uint64_t kv2_rows = (uint64_t)(2 * kv_dim);
        L->attn_kv_sub = L->attn_qkv;
        L->attn_kv_sub.dims[1] = kv2_rows;
        if (wmode == GL_WMODE_NVFP4) {
            L->attn_kv_sub.offset = L->attn_qkv.offset + q_rows * (uint64_t)(D / 2);
            L->attn_kv_sub.nbytes = kv2_rows * (uint64_t)(D / 2);
            L->attn_kv_sub.ds_off = L->attn_qkv.ds_off + q_rows * (uint64_t)(D / 16);
            L->attn_kv_sub.mn_off = L->attn_qkv.mn_off + q_rows * 4ull;
        } else if (wmode == GL_WMODE_FQ4) {
            L->attn_kv_sub.offset = L->attn_qkv.offset + q_rows * (uint64_t)(D / 2);
            L->attn_kv_sub.nbytes = kv2_rows * (uint64_t)(D / 2);
            L->attn_kv_sub.ds_off = L->attn_qkv.ds_off + q_rows * (uint64_t)(D / 256) * 4ull;
            L->attn_kv_sub.mn_off = kv2_rows * (uint64_t)(D / 256) * 4ull;
        } else {
            L->attn_kv_sub.offset = L->attn_qkv.offset + q_rows * (uint64_t)D * 2ull;
            L->attn_kv_sub.nbytes = kv2_rows * (uint64_t)D * 2ull;
        }
    }

    #undef UP_BF16_MAT
    #undef UP_VEC
    #undef UP_LIN
    #undef UP_STAGE
    #undef LAYOUT_BF16
    #undef LAYOUT_F32
    free(stage);
    e->df_file_size = total;
    return 0;
}

static int gl_upload_trunk_safetensors_cuda(GlMetalEngine *e, const GlStArchive *ar, int wmode,
                                            int use_host_lookup, char *err, size_t err_cap) {
    int D = e->dim, H = e->hidden_dim, q_dim = e->n_heads * 128;
    const char *p_emb[1] = { "model.language_model.embed_tokens" };
    const char *p_lm[1]  = { "lm_head" };
    const int unp_qkvg[4] = { e->n_heads, e->n_kv_heads, 0, 0 };

    /* 1. Measure head + norms + single-layer sizes to pick exact VRAM vs host-ring split */
    uint64_t head_off = 0;
    if (!use_host_lookup) {
        if (gl_st_pack_linear(ar, wmode, p_emb, NULL, 1, D, 0, NULL, NULL, &e->tok_embd, &head_off, err, err_cap) != 0) return -1;
    } else {
        uint64_t te_end = 0;
        if (gl_st_pack_linear(ar, wmode, p_emb, NULL, 1, D, 0, NULL, e->h_lookup_pinned, &e->tok_embd, &te_end, err, err_cap) != 0) return -1;
        e->tok_embd_base = (PcBuffer)(uintptr_t)e->h_lookup_pinned;
    }
    head_off = (head_off + 63ull) & ~63ull;
    e->output_norm = (GlTensor){ head_off, (uint64_t)D * 4ull, 0, 0, GL_DTYPE_F32, 1, { (uint64_t)D, 0, 0, 0 }, 1 };
    head_off = (head_off + e->output_norm.nbytes + 63ull) & ~63ull;
    if (gl_st_pack_linear(ar, wmode, p_lm, NULL, 1, D, 0, NULL, NULL, &e->output, &head_off, err, err_cap) != 0) return -1;

    for (int il = 0; il < e->n_layers; il++) {
        GlTrunkLayer *L = &e->layers[il];
        #define SET_NORM(tf, cnt) do { \
            head_off = (head_off + 63ull) & ~63ull; \
            (tf) = (GlTensor){ head_off, (uint64_t)(cnt) * 4ull, 0, 0, GL_DTYPE_F32, 1, { (uint64_t)(cnt), 0, 0, 0 }, 1 }; \
            head_off = (head_off + (tf).nbytes + 63ull) & ~63ull; \
        } while (0)
        SET_NORM(L->attn_norm, D);
        SET_NORM(L->attn_q_norm, 128);
        SET_NORM(L->attn_k_norm, 128);
        SET_NORM(L->post_attn_norm, D);
        SET_NORM(L->ffn_norm, D);
        SET_NORM(L->post_ffw_norm, D);
        #undef SET_NORM
    }

    uint64_t l0_nodown = 0, l0_all = 0, down_only = 0;
    {
        GlTensor td;
        const char *pq0[4] = {
            "model.language_model.layers.0.self_attn.q_proj",
            "model.language_model.layers.0.self_attn.k_proj",
            "model.language_model.layers.0.self_attn.v_proj",
            "model.language_model.layers.0.self_attn.gate_proj"
        };
        const char *po0[1]  = { "model.language_model.layers.0.self_attn.o_proj" };
        const char *p130[2] = {
            "model.language_model.layers.0.mlp.gate_proj",
            "model.language_model.layers.0.mlp.up_proj"
        };
        const char *pd0[1]  = { "model.language_model.layers.0.mlp.down_proj" };
        int w4a4 = (wmode == GL_WMODE_NVFP4) ? 1 : 0;
        if (gl_st_pack_linear(ar, wmode, pq0, unp_qkvg, 4, D, 0, NULL, NULL, &td, &l0_nodown, err, err_cap) != 0) return -1;
        if (gl_st_pack_linear(ar, wmode, po0, NULL, 1, q_dim, 0, NULL, NULL, &td, &l0_nodown, err, err_cap) != 0) return -1;
        if (gl_st_pack_linear(ar, wmode, p130, NULL, 2, D, w4a4, NULL, NULL, &td, &l0_nodown, err, err_cap) != 0) return -1;
        l0_all = l0_nodown;
        if (gl_st_pack_linear(ar, wmode, pd0, NULL, 1, H, w4a4, NULL, NULL, &td, &l0_all, err, err_cap) != 0) return -1;
        if (gl_st_pack_linear(ar, wmode, pd0, NULL, 1, H, w4a4, NULL, NULL, &td, &down_only, err, err_cap) != 0) return -1;
    }
    e->host_layer_bytes = (size_t)l0_all;
    e->ring_chunk_cap = (size_t)((down_only + 4095ull) & ~4095ull);

    size_t free_b = 0, total_b = 0;
    (void)pc_memory(&free_b, &total_b);
    size_t safety_b = 64u * 1024u * 1024u;
    size_t avail_b = (free_b > (size_t)head_off + safety_b) ? (free_b - (size_t)head_off - safety_b) : 0u;
    size_t all_layers_b = (size_t)e->n_layers * (size_t)l0_all;
    if (avail_b >= all_layers_b || pc_is_confidential_compute()) {
        e->n_gpu_layers = e->n_layers;
        e->n_host_layers = 0;
        e->n_host_chunks = 0;
    } else {
        size_t ring_need = 2u * e->ring_chunk_cap;
        size_t min_all_nodown = (size_t)e->n_layers * (size_t)l0_nodown + ring_need;
        if (avail_b < min_all_nodown) {
            if (err) snprintf(err, err_cap, "insufficient CUDA VRAM (%0.2f GiB free) for Safetensors Trunk",
                              (double)free_b / (1024.0 * 1024.0 * 1024.0));
            return -1;
        }
        size_t save_per_down = (size_t)(l0_all - l0_nodown);
        size_t need_save = (all_layers_b + ring_need > avail_b) ? ((all_layers_b + ring_need) - avail_b) : 0u;
        int k_down = (int)((need_save + save_per_down - 1u) / save_per_down);
        if (k_down < 1) k_down = 1;
        if (k_down > e->n_layers) k_down = e->n_layers;
        e->n_host_chunks = k_down;
        e->n_host_layers = (int)(((size_t)k_down * e->ring_chunk_cap + e->host_layer_bytes - 1u) / e->host_layer_bytes);
        e->n_gpu_layers = e->n_layers - e->n_host_layers;
    }

    for (int il = 0; il < e->n_layers; il++) e->host_slot_of[il] = -1;
    for (int ci = 0; ci < e->n_host_chunks; ci++) {
        int il_c = (((ci + 1) * e->n_layers) / e->n_host_chunks) - 1;
        e->host_slot_of[il_c] = ci;
        e->host_layer_il[ci] = il_c;
    }

    /* 2. Finalize offsets for all VRAM tensors */
    uint64_t cur_off = head_off;
    int w4a4 = (wmode == GL_WMODE_NVFP4) ? 1 : 0;
    for (int il = 0; il < e->n_layers; il++) {
        GlTrunkLayer *L = &e->layers[il];
        char pq[96], pk[96], pv[96], pg_a[96], po[96], pg_m[96], pu_m[96], pd_m[96];
        snprintf(pq,   sizeof(pq),   "model.language_model.layers.%d.self_attn.q_proj",    il);
        snprintf(pk,   sizeof(pk),   "model.language_model.layers.%d.self_attn.k_proj",    il);
        snprintf(pv,   sizeof(pv),   "model.language_model.layers.%d.self_attn.v_proj",    il);
        snprintf(pg_a, sizeof(pg_a), "model.language_model.layers.%d.self_attn.gate_proj", il);
        snprintf(po,   sizeof(po),   "model.language_model.layers.%d.self_attn.o_proj",    il);
        snprintf(pg_m, sizeof(pg_m), "model.language_model.layers.%d.mlp.gate_proj",       il);
        snprintf(pu_m, sizeof(pu_m), "model.language_model.layers.%d.mlp.up_proj",         il);
        snprintf(pd_m, sizeof(pd_m), "model.language_model.layers.%d.mlp.down_proj",       il);
        const char *pqkvg[4] = { pq, pk, pv, pg_a };
        const char *p13[2]   = { pg_m, pu_m };

        if (gl_st_pack_linear(ar, wmode, pqkvg, unp_qkvg, 4, D, 0, NULL, NULL, &L->attn_qkvg, &cur_off, err, err_cap) != 0) return -1;
        if (gl_st_pack_linear(ar, wmode, (const char *[]){ po }, NULL, 1, q_dim, 0, NULL, NULL, &L->attn_output, &cur_off, err, err_cap) != 0) return -1;
        if (gl_st_pack_linear(ar, wmode, p13, NULL, 2, D, w4a4, &e->layer_ffn13_in_scale[il], NULL, &L->ffn_13, &cur_off, err, err_cap) != 0) return -1;
        if (e->host_slot_of[il] < 0) {
            if (gl_st_pack_linear(ar, wmode, (const char *[]){ pd_m }, NULL, 1, H, w4a4, &e->layer_down_in_scale[il], NULL, &L->ffn_down, &cur_off, err, err_cap) != 0) return -1;
        }
    }

    size_t vram_total = (size_t)((cur_off + 4095ull) & ~4095ull);
    if (pc_alloc(vram_total, &e->trunk_buf) != PC_OK) {
        if (err) snprintf(err, err_cap, "CUDA Safetensors Trunk VRAM alloc failed (%0.2f GiB): %s",
                          (double)vram_total / (1024.0 * 1024.0 * 1024.0), pc_log());
        return -1;
    }
    if (!use_host_lookup) e->tok_embd_base = e->trunk_buf;

    /* 3. Stream-pack and upload every VRAM tensor through bounded `stage` */
    size_t stage_cap = (size_t)e->vocab_size * (size_t)D * 2u + 8u * 1024u * 1024u;
    if (wmode != GL_WMODE_BF16) {
        size_t q_cap = (size_t)e->vocab_size * (size_t)(D / 2) + (size_t)e->vocab_size * (size_t)(D / 16) + 8u * 1024u * 1024u;
        size_t m_cap = (size_t)(2 * H) * (size_t)(D / 2) + (size_t)(2 * H) * (size_t)(D / 16) + 8u * 1024u * 1024u;
        stage_cap = q_cap > m_cap ? q_cap : m_cap;
    }
    uint8_t *stage = (uint8_t *)malloc(stage_cap);
    if (!stage) return -1;

    #define UP_TRUNK(dst_off, nb_v) do { \
        if (gl_upload_staged(e->trunk_buf + (PcBuffer)(dst_off), stage, (size_t)(nb_v), e->stream) != 0) { \
            free(stage); return -1; \
        } \
    } while (0)
    #define UP_TLIN(prefs, unp, nsrc, cols_v, w4, ins_p, t_ptr) do { \
        uint64_t _o0 = (t_ptr)->offset, _end = _o0; \
        GlTensor _tmp; \
        if (gl_st_pack_linear(ar, wmode, (prefs), (unp), (nsrc), (cols_v), (w4), (ins_p), stage, &_tmp, &_end, err, err_cap) != 0) { \
            free(stage); return -1; \
        } \
        UP_TRUNK(_o0, _end - _o0); \
    } while (0)

    if (!use_host_lookup) UP_TLIN(p_emb, NULL, 1, D, 0, NULL, &e->tok_embd);
    if (gl_st_copy_vec_f32(ar, "model.language_model.norm.weight", (float *)stage, D, 0.0f) != 0) { free(stage); return -1; }
    UP_TRUNK(e->output_norm.offset, e->output_norm.nbytes);
    UP_TLIN(p_lm, NULL, 1, D, 0, NULL, &e->output);

    float qnorm_synth[128], knorm_synth[128];
    for (int i = 0; i < 128; i++) { qnorm_synth[i] = 3.87f; knorm_synth[i] = 1.0f; }

    for (int il = 0; il < e->n_layers; il++) {
        GlTrunkLayer *L = &e->layers[il];
        char kn[128], pq[96], pk[96], pv[96], pg_a[96], po[96], pg_m[96], pu_m[96], pd_m[96];
        snprintf(kn, sizeof(kn), "model.language_model.layers.%d.input_layernorm.weight", il);
        if (gl_st_copy_vec_f32(ar, kn, (float *)stage, D, 1.0f) != 0) { free(stage); return -1; }
        UP_TRUNK(L->attn_norm.offset, L->attn_norm.nbytes);

        memcpy(stage, qnorm_synth, sizeof(qnorm_synth));
        UP_TRUNK(L->attn_q_norm.offset, L->attn_q_norm.nbytes);
        memcpy(stage, knorm_synth, sizeof(knorm_synth));
        UP_TRUNK(L->attn_k_norm.offset, L->attn_k_norm.nbytes);

        snprintf(kn, sizeof(kn), "model.language_model.layers.%d.post_attention_layernorm.weight", il);
        if (gl_st_copy_vec_f32(ar, kn, (float *)stage, D, 1.0f) != 0) { free(stage); return -1; }
        UP_TRUNK(L->post_attn_norm.offset, L->post_attn_norm.nbytes);

        snprintf(kn, sizeof(kn), "model.language_model.layers.%d.pre_feedforward_layernorm.weight", il);
        if (gl_st_copy_vec_f32(ar, kn, (float *)stage, D, 1.0f) != 0) { free(stage); return -1; }
        UP_TRUNK(L->ffn_norm.offset, L->ffn_norm.nbytes);

        snprintf(kn, sizeof(kn), "model.language_model.layers.%d.post_feedforward_layernorm.weight", il);
        if (gl_st_copy_vec_f32(ar, kn, (float *)stage, D, 1.0f) != 0) { free(stage); return -1; }
        UP_TRUNK(L->post_ffw_norm.offset, L->post_ffw_norm.nbytes);

        snprintf(pq,   sizeof(pq),   "model.language_model.layers.%d.self_attn.q_proj",    il);
        snprintf(pk,   sizeof(pk),   "model.language_model.layers.%d.self_attn.k_proj",    il);
        snprintf(pv,   sizeof(pv),   "model.language_model.layers.%d.self_attn.v_proj",    il);
        snprintf(pg_a, sizeof(pg_a), "model.language_model.layers.%d.self_attn.gate_proj", il);
        snprintf(po,   sizeof(po),   "model.language_model.layers.%d.self_attn.o_proj",    il);
        snprintf(pg_m, sizeof(pg_m), "model.language_model.layers.%d.mlp.gate_proj",       il);
        snprintf(pu_m, sizeof(pu_m), "model.language_model.layers.%d.mlp.up_proj",         il);
        snprintf(pd_m, sizeof(pd_m), "model.language_model.layers.%d.mlp.down_proj",       il);
        const char *pqkvg[4] = { pq, pk, pv, pg_a };
        const char *p13[2]   = { pg_m, pu_m };

        UP_TLIN(pqkvg, unp_qkvg, 4, D, 0, NULL, &L->attn_qkvg);
        UP_TLIN((const char *[]){ po }, NULL, 1, q_dim, 0, NULL, &L->attn_output);
        UP_TLIN(p13, NULL, 2, D, w4a4, &e->layer_ffn13_in_scale[il], &L->ffn_13);
        if (e->host_slot_of[il] < 0) {
            UP_TLIN((const char *[]){ pd_m }, NULL, 1, H, w4a4, &e->layer_down_in_scale[il], &L->ffn_down);
        }
    }

    size_t host_packed_total = 0;
    if (e->n_host_chunks > 0) {
        if (pc_alloc(e->ring_chunk_cap, &e->layer_ring_buf[0]) != PC_OK ||
            pc_alloc(e->ring_chunk_cap, &e->layer_ring_buf[1]) != PC_OK) {
            free(stage);
            return -1;
        }
        host_packed_total = (size_t)e->n_host_chunks * e->ring_chunk_cap;
        void *hl = NULL;
        if (pc_host_alloc(host_packed_total, &hl) != PC_OK || !hl) { free(stage); return -1; }
        e->h_host_layers = (uint8_t *)hl;
        size_t cur_h = 0;
        for (int ci = 0; ci < e->n_host_chunks; ci++) {
            int il = e->host_layer_il[ci];
            GlTrunkLayer *L = &e->layers[il];
            char pd_m[96];
            snprintf(pd_m, sizeof(pd_m), "model.language_model.layers.%d.mlp.down_proj", il);
            uint64_t rel_end = 0;
            if (gl_st_pack_linear(ar, wmode, (const char *[]){ pd_m }, NULL, 1, H, w4a4,
                                  &e->layer_down_in_scale[il], e->h_host_layers + cur_h,
                                  &L->ffn_down, &rel_end, err, err_cap) != 0) {
                free(stage);
                return -1;
            }
            e->host_chunk_off[ci] = cur_h;
            e->host_chunk_bytes[ci] = (size_t)rel_end;
            cur_h += e->ring_chunk_cap;
        }
        (void)pc_record(e->ev_step_done, e->stream);
    }

    #undef UP_TLIN
    #undef UP_TRUNK
    free(stage);
    e->trunk_file_size = vram_total + host_packed_total;
    return 0;
}

/* ---- CUDA Launch Helpers ---- */
static inline PcArg arg_i(int64_t v) {
    PcArg a; memset(&a, 0, sizeof(a)); a.kind = PC_ARG_INT; a.i = v; return a;
}
static inline PcArg arg_f(float v) {
    PcArg a; memset(&a, 0, sizeof(a)); a.kind = PC_ARG_F32; a.f = (double)v; return a;
}
static inline PcArg arg_v(PcBuffer b, int64_t byte_off, int64_t elem_cnt) {
    PcArg a; memset(&a, 0, sizeof(a));
    a.kind = PC_ARG_VIEW;
    a.data = b + (PcBuffer)byte_off;
    a.count = elem_cnt;
    return a;
}
static inline PcArg arg_t_u32(PcBuffer b, const GlTensor *t) {
    return arg_v(b, (int64_t)t->offset, (int64_t)(t->nbytes / 4ull));
}
static inline PcArg arg_t_u16(PcBuffer b, const GlTensor *t) {
    return arg_v(b, (int64_t)t->offset, (int64_t)(t->nbytes / 2ull));
}
static inline PcArg arg_t_f32(PcBuffer b, const GlTensor *t) {
    return arg_v(b, (int64_t)t->offset, (int64_t)(t->nbytes / 4ull));
}

static PcStatus gl_launch_pack_act_mode(GlMetalEngine *e, int want_fq4, PcBuffer x_f32, int64_t x_byte_off,
                                        int n_tok, int cols) {
    if (want_fq4) {
        int ng = cols >> 8;
        PcArg args[5] = {
            arg_i(cols),
            arg_v(x_f32, x_byte_off, (int64_t)n_tok * cols),
            arg_v(e->act_fq4_i8_buf, 0, ((int64_t)n_tok * cols) >> 2),
            arg_v(e->act_fq4_sum_buf, 0, (int64_t)n_tok * ng),
            arg_v(e->act_fq4_sc_buf, 0, n_tok)
        };
        return pc_launch_groups(e->kernels[K_QUANT_F32_I8_FQ4], n_tok, 256, args, 5, e->stream);
    }
    int n_pairs = (n_tok * cols) >> 1;
    PcArg args[3] = {
        arg_i(n_pairs),
        arg_v(x_f32, x_byte_off, (int64_t)n_tok * cols),
        arg_v(e->act_bf16_buf, 0, n_pairs)
    };
    return pc_launch_groups(e->kernels[K_PACK_F32_BF16], (n_pairs + 255) / 256, 256, args, 3, e->stream);
}

static PcStatus gl_launch_pack_act(GlMetalEngine *e, PcBuffer x_f32, int64_t x_byte_off,
                                   int n_tok, int cols) {
    return gl_launch_pack_act_mode(e, e->weight_mode == GL_WMODE_FQ4, x_f32, x_byte_off, n_tok, cols);
}

static PcStatus gl_launch_rmsnorm_mode(GlMetalEngine *e, int want_fq4, PcBuffer x_in, int64_t x_byte_off,
                                       PcBuffer w_buf, const GlTensor *norm_w,
                                       int n_tok, int dim, int write_f32, int emit_act, float eps) {
    if (want_fq4 && emit_act) {
        int ng = dim >> 8;
        PcArg args[11] = {
            arg_i(dim), arg_i(1 /* has_w */), arg_i(write_f32), arg_i(1 /* emit_i8 */), arg_f(eps),
            arg_v(x_in, x_byte_off, (int64_t)n_tok * dim),
            arg_t_f32(w_buf, norm_w),
            arg_v(e->u_buf, 0, write_f32 ? (int64_t)n_tok * dim : 1),
            arg_v(e->act_fq4_i8_buf, 0, ((int64_t)n_tok * dim) >> 2),
            arg_v(e->act_fq4_sum_buf, 0, (int64_t)n_tok * ng),
            arg_v(e->act_fq4_sc_buf, 0, n_tok)
        };
        return pc_launch_groups(e->kernels[K_RMSNORM_F32_I8_FQ4], n_tok, 256, args, 11, e->stream);
    }
    int n_pairs = (n_tok * dim) >> 1;
    PcArg args[9] = {
        arg_i(dim), arg_i(1 /* has_w */), arg_i(write_f32), arg_i(emit_act), arg_f(eps),
        arg_v(x_in, x_byte_off, (int64_t)n_tok * dim),
        arg_t_f32(w_buf, norm_w),
        arg_v(e->u_buf, 0, write_f32 ? (int64_t)n_tok * dim : 1),
        arg_v(e->act_bf16_buf, 0, emit_act ? n_pairs : 1)
    };
    return pc_launch_groups(e->kernels[K_RMSNORM_F32_BF16], n_tok, 256, args, 9, e->stream);
}

static PcStatus gl_launch_rmsnorm_bf16(GlMetalEngine *e, PcBuffer x_in, int64_t x_byte_off,
                                       PcBuffer w_buf, const GlTensor *norm_w,
                                       int n_tok, int dim, int write_f32, int emit_act, float eps) {
    return gl_launch_rmsnorm_mode(e, e->weight_mode == GL_WMODE_FQ4, x_in, x_byte_off, w_buf, norm_w,
                                  n_tok, dim, write_f32, emit_act, eps);
}

static PcStatus gl_launch_rmsnorm_nvfp4(GlMetalEngine *e, PcBuffer x_in, int64_t x_byte_off,
                                        PcBuffer w_buf, const GlTensor *norm_w,
                                        int n_tok, int dim, int write_f32, float eps, float input_scale) {
    PcArg args[13] = {
        arg_i(dim), arg_i(1 /* has_w */), arg_i(write_f32), arg_i(0 /* emit_bf16 */), arg_i(1 /* emit_nvfp4 */),
        arg_f(eps), arg_f(input_scale),
        arg_v(x_in, x_byte_off, (int64_t)n_tok * dim),
        arg_t_f32(w_buf, norm_w),
        arg_v(e->u_buf, 0, write_f32 ? (int64_t)n_tok * dim : 1),
        arg_v(e->act_bf16_buf, 0, 1),
        arg_v(e->act_nvfp4_buf, 0, ((int64_t)n_tok * dim) >> 3),
        arg_v(e->act_nvfp4_sc_buf, 0, ((int64_t)n_tok * dim) >> 6)
    };
    return pc_launch_groups(e->kernels[K_RMSNORM_F32_NVFP4], n_tok, 256, args, 13, e->stream);
}

static PcStatus gl_launch_swiglu_act(GlMetalEngine *e, int n_tok, int H, float nvfp4_in_scale, int force_bf16) {
    int w13_dim = 2 * H;
    if (!force_bf16 && e->weight_mode == GL_WMODE_NVFP4) {
        int n_k64 = (n_tok * H) >> 6;
        PcArg a_sw[7] = {
            arg_i(n_k64), arg_i(H), arg_f(nvfp4_in_scale),
            arg_v(e->w13_buf, 0, (int64_t)n_tok * w13_dim),
            arg_v(e->w13_buf, 0, 1),
            arg_v(e->act_nvfp4_buf, 0, ((int64_t)n_tok * H) >> 3),
            arg_v(e->act_nvfp4_sc_buf, 0, n_k64)
        };
        return pc_launch_groups(e->kernels[K_SWIGLU_F32_NVFP4], (n_k64 + 3) / 4, 256, a_sw, 7, e->stream);
    }
    if (e->weight_mode == GL_WMODE_FQ4) {
        int ng = H >> 8;
        PcArg a_sw[7] = {
            arg_i(H), arg_i(1 /* interleaved */),
            arg_v(e->w13_buf, 0, (int64_t)n_tok * w13_dim),
            arg_v(e->w13_buf, 0, 1),
            arg_v(e->act_fq4_i8_buf, 0, ((int64_t)n_tok * H) >> 2),
            arg_v(e->act_fq4_sum_buf, 0, (int64_t)n_tok * ng),
            arg_v(e->act_fq4_sc_buf, 0, n_tok)
        };
        return pc_launch_groups(e->kernels[K_SWIGLU_F32_I8_FQ4], n_tok, 256, a_sw, 7, e->stream);
    }
    int sw_pairs = (n_tok * H) >> 1;
    PcArg a_sw[4] = {
        arg_i(sw_pairs), arg_i(H /* interleaved_h */),
        arg_v(e->w13_buf, 0, (int64_t)n_tok * w13_dim),
        arg_v(e->act_bf16_buf, 0, sw_pairs)
    };
    return pc_launch_groups(e->kernels[K_SWIGLU_F32_BF16], (sw_pairs + 255) / 256, 256, a_sw, 4, e->stream);
}

static PcStatus gl_launch_embed_cuda(GlMetalEngine *e, int n_tok, int apply_rms, PcBuffer out_f32) {
    int D = e->dim;
    if (e->tok_embd.type == GL_DTYPE_NVFP4_W4A16 || e->tok_embd.type == GL_DTYPE_NVFP4_W4A4) {
        PcArg args[8] = {
            arg_i(D), arg_i(apply_rms), arg_f(e->rms_eps),
            arg_v(e->tok_buf, 0, n_tok),
            arg_v(e->tok_embd_base, (int64_t)e->tok_embd.offset, (int64_t)(e->tok_embd.nbytes / 4ull)),
            arg_v(e->tok_embd_base, (int64_t)e->tok_embd.ds_off, (int64_t)e->vocab_size * (D / 64)),
            arg_v(e->tok_embd_base, (int64_t)e->tok_embd.mn_off, e->vocab_size),
            arg_v(out_f32, 0, (int64_t)n_tok * D)
        };
        return pc_launch_groups(e->kernels[K_EMBED_NVFP4_RMS], n_tok, 256, args, 8, e->stream);
    }
    if (e->tok_embd.type == GL_DTYPE_FQ4) {
        PcArg args[7] = {
            arg_i(D), arg_i(apply_rms), arg_f(e->rms_eps),
            arg_v(e->tok_buf, 0, n_tok),
            arg_v(e->tok_embd_base, (int64_t)e->tok_embd.offset, (int64_t)(e->tok_embd.nbytes / 4ull)),
            arg_v(e->tok_embd_base, (int64_t)e->tok_embd.ds_off, (int64_t)(e->tok_embd.mn_off / 4ull)),
            arg_v(out_f32, 0, (int64_t)n_tok * D)
        };
        return pc_launch_groups(e->kernels[K_EMBED_FQ4_RMS], n_tok, 256, args, 7, e->stream);
    }
    if (e->tok_embd.type == GL_DTYPE_BF16) {
        PcArg args[6] = {
            arg_i(D), arg_i(apply_rms), arg_f(e->rms_eps),
            arg_v(e->tok_buf, 0, n_tok),
            arg_t_u32(e->tok_embd_base, &e->tok_embd),
            arg_v(out_f32, 0, (int64_t)n_tok * D)
        };
        return pc_launch_groups(e->kernels[K_EMBED_BF16_RMS], n_tok, 256, args, 6, e->stream);
    }
    PcArg a_emb[6] = {
        arg_i(D), arg_i(apply_rms), arg_f(e->rms_eps),
        arg_v(e->tok_buf, 0, n_tok),
        arg_t_u32(e->tok_embd_base, &e->tok_embd),
        arg_v(out_f32, 0, (int64_t)n_tok * D)
    };
    return pc_launch_groups(e->kernels[K_EMBED_Q4K_RMS], n_tok, 256, a_emb, 6, e->stream);
}

static PcStatus gl_launch_q4ks_proj_slice(GlMetalEngine *e, PcBuffer w_buf, const GlTensor *wt,
                                          int rows, int cols, int n_tok,
                                          int out_row_off, int out_stride, PcBuffer out_f32) {
    int64_t out_cnt = (int64_t)n_tok * out_stride;

    if (wt->type == GL_DTYPE_NVFP4_W4A4) {
        int r_tiles64 = (rows + 63) / 64;
        int64_t qs_cnt = (int64_t)(wt->nbytes / 4ull);
        int64_t sc_cnt = (int64_t)rows * (cols / 64);
        PcArg args[11] = {
            arg_i(rows), arg_i(cols), arg_i(n_tok), arg_i(out_row_off), arg_i(out_stride),
            arg_v(w_buf, (int64_t)wt->offset, qs_cnt),
            arg_v(w_buf, (int64_t)wt->ds_off, sc_cnt),
            arg_v(w_buf, (int64_t)wt->mn_off, rows),
            arg_v(e->act_nvfp4_buf, 0, ((int64_t)n_tok * cols) >> 3),
            arg_v(e->act_nvfp4_sc_buf, 0, ((int64_t)n_tok * cols) >> 6),
            arg_v(out_f32, 0, out_cnt)
        };
        if (n_tok <= 16) {
            int r_tiles16 = (rows <= 8704) ? ((rows + 15) / 16) : ((rows + 31) / 32);
            return pc_launch_groups(e->kernels[K_NVFP4_W4A4_16], (int64_t)r_tiles16 * ((n_tok + 15) / 16), 128, args, 11, e->stream);
        }
        return pc_launch_groups(e->kernels[K_NVFP4_W4A4_64], (int64_t)r_tiles64 * ((n_tok + 63) / 64), 128, args, 11, e->stream);
    }

    if (wt->type == GL_DTYPE_NVFP4_W4A16) {
        int64_t qs_cnt = (int64_t)(wt->nbytes / 4ull);
        int64_t sc_cnt = (int64_t)rows * (cols / 64);
        int64_t x_cnt  = ((int64_t)n_tok * cols) >> 1;
        int r_tiles16 = (rows <= 8704) ? ((rows + 15) / 16) : ((rows + 31) / 32);
        PcArg args[10] = {
            arg_i(rows), arg_i(cols), arg_i(n_tok), arg_i(out_row_off), arg_i(out_stride),
            arg_v(w_buf, (int64_t)wt->offset, qs_cnt),
            arg_v(w_buf, (int64_t)wt->ds_off, sc_cnt),
            arg_v(w_buf, (int64_t)wt->mn_off, rows),
            arg_v(e->act_bf16_buf, 0, x_cnt),
            arg_v(out_f32, 0, out_cnt)
        };
        return pc_launch_groups(e->kernels[K_NVFP4_W4A16_MMA16], (int64_t)r_tiles16 * ((n_tok + 15) / 16), 128, args, 10, e->stream);
    }

    if (wt->type == GL_DTYPE_FQ4) {
        int r_tiles64 = (rows + 63) / 64;
        int ng = cols >> 8;
        int64_t qs_cnt = (int64_t)(wt->nbytes / 4ull);
        int64_t so_cnt = (int64_t)(wt->mn_off / 4ull);
        int64_t x_cnt  = ((int64_t)n_tok * cols) >> 2;
        PcArg args[11] = {
            arg_i(rows), arg_i(cols), arg_i(n_tok), arg_i(out_row_off), arg_i(out_stride),
            arg_v(w_buf, (int64_t)wt->offset, qs_cnt),
            arg_v(w_buf, (int64_t)wt->ds_off, so_cnt),
            arg_v(e->act_fq4_i8_buf, 0, x_cnt),
            arg_v(e->act_fq4_sum_buf, 0, (int64_t)n_tok * ng),
            arg_v(e->act_fq4_sc_buf, 0, n_tok),
            arg_v(out_f32, 0, out_cnt)
        };
        if (n_tok <= 16) {
            int r_tiles16 = (rows <= 8704) ? ((rows + 15) / 16) : ((rows + 31) / 32);
            return pc_launch_groups(e->kernels[K_FQ4_W4A8_MMA16], (int64_t)r_tiles16 * ((n_tok + 15) / 16), 128, args, 11, e->stream);
        }
        return pc_launch_groups(e->kernels[K_FQ4_W4A8_MMA64], (int64_t)r_tiles64 * ((n_tok + 63) / 64), 128, args, 11, e->stream);
    }

    if (wt->type == GL_DTYPE_BF16) {
        int r_tiles = (rows + 63) / 64;
        int t_tiles = (n_tok + 63) / 64;
        PcArg args[6] = {
            arg_i(rows), arg_i(cols), arg_i(n_tok),
            arg_t_u32(w_buf, wt),
            arg_v(e->act_bf16_buf, 0, ((int64_t)n_tok * cols) >> 1),
            arg_v(out_f32, 0, (int64_t)n_tok * rows)
        };
        return pc_launch_groups(e->kernels[K_MMA_BF16_64X64], (int64_t)r_tiles * t_tiles, 256, args, 6, e->stream);
    }

    int64_t qs_cnt = (int64_t)(wt->nbytes / 4ull);
    int64_t hdr_cnt = (int64_t)(wt->mn_off / 4ull);
    int64_t x_cnt = ((int64_t)n_tok * cols) >> 1;

    if (n_tok == 1) {
        int64_t groups = (rows + 63) / 64;
        PcArg args[7] = {
            arg_i(rows), arg_i(cols), arg_i(out_row_off),
            arg_v(w_buf, (int64_t)wt->offset, qs_cnt),
            arg_v(w_buf, (int64_t)wt->ds_off, hdr_cnt),
            arg_v(e->act_bf16_buf, 0, x_cnt),
            arg_v(out_f32, 0, out_row_off + rows)
        };
        return pc_launch_groups(e->kernels[K_GEMV_Q4KS_BF16], groups, 128, args, 7, e->stream);
    }

    int r_tiles64 = (rows + 63) / 64;
    if (n_tok <= 16) {
        PcArg args[9] = {
            arg_i(rows), arg_i(cols), arg_i(n_tok), arg_i(out_row_off), arg_i(out_stride),
            arg_v(w_buf, (int64_t)wt->offset, qs_cnt),
            arg_v(w_buf, (int64_t)wt->ds_off, hdr_cnt),
            arg_v(e->act_bf16_buf, 0, x_cnt),
            arg_v(out_f32, 0, out_cnt)
        };
        return pc_launch_groups(e->kernels[K_MMA_Q4KS_64X16], (int64_t)r_tiles64, 128, args, 9, e->stream);
    }

    int t_tiles64 = (n_tok + 63) / 64;
    PcArg args[9] = {
        arg_i(rows), arg_i(cols), arg_i(n_tok), arg_i(out_row_off), arg_i(out_stride),
        arg_v(w_buf, (int64_t)wt->offset, qs_cnt),
        arg_v(w_buf, (int64_t)wt->ds_off, hdr_cnt),
        arg_v(e->act_bf16_buf, 0, x_cnt),
        arg_v(out_f32, 0, out_cnt)
    };
    return pc_launch_groups(e->kernels[K_MMA_Q4KS_64X64], (int64_t)r_tiles64 * t_tiles64, 256, args, 9, e->stream);
}

static PcStatus gl_launch_q4ks_proj(GlMetalEngine *e, PcBuffer w_buf, const GlTensor *wt,
                                    int rows, int cols, int n_tok, PcBuffer out_f32) {
    return gl_launch_q4ks_proj_slice(e, w_buf, wt, rows, cols, n_tok, 0, rows, out_f32);
}

static PcStatus gl_launch_bf16_proj(GlMetalEngine *e, PcBuffer w_buf, const GlTensor *wt,
                                    int rows, int cols, int n_tok,
                                    PcBuffer x_f32, PcBuffer out_f32) {
    int r_tiles = (rows + 31) / 32;
    int t_tiles = (n_tok + 15) / 16;
    PcArg args[6] = {
        arg_i(rows), arg_i(cols), arg_i(n_tok),
        arg_t_u32(w_buf, wt),
        arg_v(x_f32, 0, (int64_t)n_tok * cols),
        arg_v(out_f32, 0, (int64_t)n_tok * rows)
    };
    return pc_launch_groups(e->kernels[K_MMA_BF16_32X16], (int64_t)r_tiles * t_tiles, 128, args, 6, e->stream);
}

static int gl_tap_slot_of(const GlMetalEngine *e, int il) {
    if (!e->dflash_ready) return -1;
    for (int ts = 0; ts < 5; ts++) {
        if (e->df_target_layers[ts] == il) return ts;
    }
    return -1;
}

static PcStatus gl_launch_postnorm_res_prenorm_bf16(GlMetalEngine *e,
                                                    PcBuffer x_in, const GlTensor *post_w,
                                                    PcBuffer res_in, PcBuffer res_out,
                                                    int tap_slot, int64_t taps_byte_off,
                                                    int do_prenorm, const GlTensor *pre_w,
                                                    int n_tok, int dim) {
    int n_pairs = (n_tok * dim) >> 1;
    PcBuffer taps_b = e->taps_f32_buf ? e->taps_f32_buf : res_out;
    int64_t taps_off = (tap_slot >= 0 && e->taps_f32_buf) ? taps_byte_off : 0;
    int64_t taps_cnt = (tap_slot >= 0 && e->taps_f32_buf) ? (int64_t)n_tok * 5 * dim : 1;
    const GlTensor *pw = do_prenorm ? pre_w : post_w;
    PcArg args[12] = {
        arg_i(dim), arg_i(tap_slot), arg_i(do_prenorm),
        arg_f(e->post_rms_eps), arg_f(e->rms_eps),
        arg_v(x_in, 0, (int64_t)n_tok * dim),
        arg_t_f32(e->trunk_buf, post_w),
        arg_v(res_in, 0, (int64_t)n_tok * dim),
        arg_v(res_out, 0, (int64_t)n_tok * dim),
        arg_v(taps_b, taps_off, taps_cnt),
        arg_t_f32(e->trunk_buf, pw),
        arg_v(e->act_bf16_buf, 0, do_prenorm ? n_pairs : 1)
    };
    return pc_launch_groups(e->kernels[K_POSTNORM_RES_PRENORM_BF16], n_tok, 256, args, 12, e->stream);
}

static PcStatus gl_launch_postnorm_res_prenorm_nvfp4(GlMetalEngine *e,
                                                     PcBuffer x_in, const GlTensor *post_w,
                                                     PcBuffer res_in, PcBuffer res_out,
                                                     int tap_slot, int64_t taps_byte_off,
                                                     int do_prenorm, const GlTensor *pre_w,
                                                     float input_scale, int n_tok, int dim) {
    PcBuffer taps_b = e->taps_f32_buf ? e->taps_f32_buf : res_out;
    int64_t taps_off = (tap_slot >= 0 && e->taps_f32_buf) ? taps_byte_off : 0;
    int64_t taps_cnt = (tap_slot >= 0 && e->taps_f32_buf) ? (int64_t)n_tok * 5 * dim : 1;
    const GlTensor *pw = do_prenorm ? pre_w : post_w;
    PcArg args[17] = {
        arg_i(dim), arg_i(tap_slot), arg_i(do_prenorm), arg_i(0 /* emit_bf16 */), arg_i(do_prenorm /* emit_nvfp4 */),
        arg_f(e->post_rms_eps), arg_f(e->rms_eps), arg_f(input_scale > 0.0f ? input_scale : 1.0f),
        arg_v(x_in, 0, (int64_t)n_tok * dim),
        arg_t_f32(e->trunk_buf, post_w),
        arg_v(res_in, 0, (int64_t)n_tok * dim),
        arg_v(res_out, 0, (int64_t)n_tok * dim),
        arg_v(taps_b, taps_off, taps_cnt),
        arg_t_f32(e->trunk_buf, pw),
        arg_v(e->act_bf16_buf, 0, 1),
        arg_v(e->act_nvfp4_buf, 0, do_prenorm ? (((int64_t)n_tok * dim) >> 3) : 1),
        arg_v(e->act_nvfp4_sc_buf, 0, do_prenorm ? (((int64_t)n_tok * dim) >> 6) : 1)
    };
    return pc_launch_groups(e->kernels[K_POSTNORM_RES_PRENORM_NVFP4], n_tok, 256, args, 17, e->stream);
}

static PcStatus gl_launch_postnorm_res_prenorm_fq4(GlMetalEngine *e,
                                                   PcBuffer x_in, const GlTensor *post_w,
                                                   PcBuffer res_in, PcBuffer res_out,
                                                   int tap_slot, int64_t taps_byte_off,
                                                   int do_prenorm, const GlTensor *pre_w,
                                                   int n_tok, int dim) {
    PcBuffer taps_b = e->taps_f32_buf ? e->taps_f32_buf : res_out;
    int64_t taps_off = (tap_slot >= 0 && e->taps_f32_buf) ? taps_byte_off : 0;
    int64_t taps_cnt = (tap_slot >= 0 && e->taps_f32_buf) ? (int64_t)n_tok * 5 * dim : 1;
    const GlTensor *pw = do_prenorm ? pre_w : post_w;
    int ng = dim >> 8;
    PcArg args[14] = {
        arg_i(dim), arg_i(tap_slot), arg_i(do_prenorm),
        arg_f(e->post_rms_eps), arg_f(e->rms_eps),
        arg_v(x_in, 0, (int64_t)n_tok * dim),
        arg_t_f32(e->trunk_buf, post_w),
        arg_v(res_in, 0, (int64_t)n_tok * dim),
        arg_v(res_out, 0, (int64_t)n_tok * dim),
        arg_v(taps_b, taps_off, taps_cnt),
        arg_t_f32(e->trunk_buf, pw),
        arg_v(e->act_fq4_i8_buf, 0, do_prenorm ? (((int64_t)n_tok * dim) >> 2) : 1),
        arg_v(e->act_fq4_sum_buf, 0, do_prenorm ? ((int64_t)n_tok * ng) : 1),
        arg_v(e->act_fq4_sc_buf, 0, do_prenorm ? n_tok : 1)
    };
    return pc_launch_groups(e->kernels[K_POSTNORM_RES_PRENORM_FQ4], n_tok, 256, args, 14, e->stream);
}

static inline int gl_glb_u16_per_head(const GlMetalEngine *e) {
    return (e->global_kv_mode == 1) ? 36 : ((e->global_kv_mode == 2) ? 40 : 128);
}
static inline int gl_glb_store_kv(const GlMetalEngine *e) {
    return (e->global_kv_mode == 1) ? 2 : ((e->global_kv_mode == 2) ? 3 : 1);
}
static inline int gl_glb_fa_is_swa(const GlMetalEngine *e) {
    return (e->global_kv_mode == 1) ? -1 : ((e->global_kv_mode == 2) ? -2 : 0);
}

static PcStatus gl_launch_lora_slot_cuda(GlMetalEngine *e, const GlLoraSlot *sl, int n_tok,
                                         PcBuffer x_f32, int out_row_off, int out_stride, PcBuffer out_f32) {
    if (!sl || !sl->present || !e->lora_buf || !e->lora_ax_buf) return PC_OK;
    GlTensor ta;
    memset(&ta, 0, sizeof(ta));
    ta.present = 1;
    ta.type = GL_DTYPE_BF16;
    ta.ndims = 2;
    ta.dims[0] = (uint64_t)sl->cols;
    ta.dims[1] = (uint64_t)sl->rank;
    ta.offset = sl->a_off;
    ta.nbytes = (uint64_t)(((sl->rank + 31) & ~31) * sl->cols * 2);
    if (gl_launch_bf16_proj(e, e->lora_buf, &ta, sl->rank, sl->cols, n_tok, x_f32, e->lora_ax_buf) != PC_OK) {
        return PC_DRIVER;
    }
    int rtiles = (sl->rows + 127) / 128;
    int ttiles = (n_tok + 15) / 16;
    PcArg args[10] = {
        arg_i(sl->rows), arg_i(sl->rank), arg_i(n_tok),
        arg_i(out_row_off), arg_i(out_stride), arg_f(sl->scale),
        arg_v(e->lora_buf, (int64_t)sl->b_off, (int64_t)sl->rows * (sl->rank / 2)),
        arg_v(e->lora_ax_buf, 0, (int64_t)n_tok * sl->rank),
        arg_v(out_f32, 0, (int64_t)n_tok * out_stride)
    };
    return pc_launch_groups(e->kernels[K_LORA_UP_ADD_BF16], (int64_t)rtiles * ttiles, 128, args, 9, e->stream);
}

/* Encode DFlash-2 KV cache injection in bounded <= 64-token sub-batches so scratch stays compact. */
static PcStatus gl_encode_dflash_inject(GlMetalEngine *e, int pos0, int taps_row_off, int n_inj) {
    if (!e->dflash_ready || n_inj <= 0) return PC_OK;
    int D = e->dim;
    int enc_dim = 5 * D;
    int kv_dim = e->df_n_kv_heads * 128;
    int kv2_dim = 2 * kv_dim;
    int64_t layer_kv_bytes = (int64_t)e->swa_cap * kv_dim * 2;

    for (int done = 0; done < n_inj; ) {
        int sub = n_inj - done;
        if (sub > 64) sub = 64;
        int sub_pos0 = pos0 + done;
        int64_t taps_f32_off = (int64_t)(taps_row_off + done) * enc_dim * 4;

        if (gl_launch_pack_act_mode(e, e->df_fc.type == GL_DTYPE_FQ4, e->taps_f32_buf, taps_f32_off, sub, enc_dim) != PC_OK) return PC_DRIVER;
        if (gl_launch_q4ks_proj(e, e->df_buf, &e->df_fc, D, enc_dim, sub, e->df_h_buf) != PC_OK) return PC_DRIVER;
        if (gl_launch_rmsnorm_mode(e, e->df_layers[0].attn_kv_sub.type == GL_DTYPE_FQ4, e->df_h_buf, 0,
                                   e->df_buf, &e->df_enc_norm, sub, D, 0 /* write_f32 */, 1 /* emit_act */, e->rms_eps) != PC_OK) return PC_DRIVER;

        int64_t kv_groups = ((int64_t)sub * e->df_n_kv_heads + 3) / 4;
        for (int dl = 0; dl < 5; dl++) {
            const GlDFlashLayer *L = &e->df_layers[dl];
            if (gl_launch_q4ks_proj(e, e->df_buf, &L->attn_kv_sub, kv2_dim, D, sub, e->qkvg_buf) != PC_OK) return PC_DRIVER;
            PcArg a_kv[22] = {
                arg_i(sub), arg_i(0), arg_i(e->df_n_kv_heads),
                arg_i(kv2_dim), arg_i(0), arg_i(0), arg_i(kv_dim),
                arg_i(sub_pos0), arg_i(2 /* NEOX */), arg_i(1 /* is_swa */), arg_i(e->swa_cap), arg_i(1 /* store_kv */),
                arg_f(e->rms_eps), arg_f(e->rope_theta),
                arg_v(e->qkvg_buf, 0, (int64_t)sub * kv2_dim),
                arg_v(e->q_buf, 0, 128),
                arg_v(e->df_k_buf, 0, 1),
                arg_v(e->df_v_buf, 0, 1),
                arg_t_f32(e->df_buf, &L->attn_q_norm),
                arg_t_f32(e->df_buf, &L->attn_k_norm),
                arg_v(e->k_df_buf, dl * layer_kv_bytes, (int64_t)e->swa_cap * kv_dim),
                arg_v(e->v_df_buf, dl * layer_kv_bytes, (int64_t)e->swa_cap * kv_dim)
            };
            if (pc_launch_groups(e->kernels[K_QKNORM_ROPE_KV], kv_groups, 128, a_kv, 22, e->stream) != PC_OK) {
                return PC_DRIVER;
            }
        }
        done += sub;
    }
    return PC_OK;
}

static int gl_flush_pending_inject(GlMetalEngine *e, double *gpu_sec_out, char *err, size_t err_cap) {
    if (!e->dflash_ready || e->pending_inject_n <= 0) return 0;
    double t0 = pc_seconds();
    if (gl_encode_dflash_inject(e, e->pending_inject_pos0, 0, e->pending_inject_n) != PC_OK ||
        pc_sync_stream(e->stream) != PC_OK) {
        if (err) snprintf(err, err_cap, "CUDA dflash inject failed: %s", pc_log());
        return -1;
    }
    if (gpu_sec_out) *gpu_sec_out += (pc_seconds() - t0);
    e->dflash_pos = e->pending_inject_pos0 + e->pending_inject_n;
    e->pending_inject_n = 0;
    return 0;
}

static PcStatus gl_kick_host_layer_prefetch(GlMetalEngine *e) {
    if (e->n_host_chunks <= 0 || e->dma_prefetched) return PC_OK;
    if (pc_wait(e->stream_dma, e->ev_step_done) != PC_OK) return PC_DRIVER;
    int init_n = e->n_host_chunks < 2 ? e->n_host_chunks : 2;
    for (int ci = 0; ci < init_n; ci++) {
        const uint8_t *src = e->h_host_layers + e->host_chunk_off[ci];
        if (pc_upload(e->layer_ring_buf[ci], src, e->host_chunk_bytes[ci], e->stream_dma) != PC_OK ||
            pc_record(e->ev_dma_ready[ci], e->stream_dma) != PC_OK) {
            return PC_DRIVER;
        }
    }
    e->dma_prefetched = 1;
    return PC_OK;
}

static PcStatus gl_release_dma_chunk(GlMetalEngine *e, int ci) {
    int slot = ci & 1;
    if (pc_record(e->ev_slot_free[slot], e->stream) != PC_OK) return PC_DRIVER;
    int next_ci = ci + 2;
    if (next_ci < e->n_host_chunks) {
        const uint8_t *src = e->h_host_layers + e->host_chunk_off[next_ci];
        if (pc_wait(e->stream_dma, e->ev_slot_free[slot]) != PC_OK ||
            pc_upload(e->layer_ring_buf[slot], src, e->host_chunk_bytes[next_ci], e->stream_dma) != PC_OK ||
            pc_record(e->ev_dma_ready[slot], e->stream_dma) != PC_OK) {
            return PC_DRIVER;
        }
    }
    return PC_OK;
}

/* Encode trunk forward pass for `n_tok` tokens at `pos0 .. pos0 + n_tok - 1`.
   `logits_mode`: 0 = none, 1 = last token only (row 0 of logits_buf), 2 = all `n_tok` rows (rows 0..n_tok-1). */
static PcStatus gl_encode_trunk_ex(GlMetalEngine *e, int pos0, int n_tok,
                                   int has_vis_inject, int n_vis_chunk,
                                   int record_taps, int taps_row_off,
                                   int logits_mode, int write_logits) {
    if (gl_kick_host_layer_prefetch(e) != PC_OK) return PC_DRIVER;
    int D = e->dim;
    int H = e->hidden_dim;
    int QH = e->n_heads;
    int KVH = e->n_kv_heads;
    int q_dim = QH * 128;
    int kv_dim = KVH * 128;
    int64_t swa_layer_elems = (int64_t)e->swa_cap * kv_dim;
    int64_t glb_layer_elems = (int64_t)e->max_seq * KVH * gl_glb_u16_per_head(e);
    int64_t taps_byte_off = (int64_t)taps_row_off * 5 * D * 4;
    const GlLoraHostPack *lp = e->lora_ready ? (const GlLoraHostPack *)e->lora_ptr : NULL;

    int qkvg_dim = 2 * q_dim + 2 * kv_dim;
    int gate_off = q_dim + 2 * kv_dim;
    int w13_dim = 2 * H;

    if (gl_launch_embed_cuda(e, n_tok, 1 /* apply_rms */, e->h_buf) != PC_OK) return PC_DRIVER;

    if (has_vis_inject && n_vis_chunk > 0 && e->vis_map_buf && e->vis_emb_buf) {
        PcArg a_vi[4] = {
            arg_i(D),
            arg_v(e->vis_map_buf, 0, n_tok),
            arg_v(e->vis_emb_buf, 0, (int64_t)n_vis_chunk * D),
            arg_v(e->h_buf, 0, (int64_t)n_tok * D)
        };
        if (pc_launch_groups(e->kernels[K_INJECT_VISION_EMBEDS], n_tok, 256, a_vi, 4, e->stream) != PC_OK) {
            return PC_DRIVER;
        }
    }

    if (record_taps) {
        int tap0 = gl_tap_slot_of(e, 0);
        if (tap0 >= 0) {
            PcArg a_tap[5] = {
                arg_i(n_tok), arg_i(D), arg_i(tap0),
                arg_v(e->h_buf, 0, (int64_t)n_tok * D),
                arg_v(e->taps_f32_buf, taps_byte_off, (int64_t)n_tok * 5 * D)
            };
            if (pc_launch_groups(e->kernels[K_COPY_TAP], (n_tok * D + 1023) / 1024, 256, a_tap, 5, e->stream) != PC_OK) {
                return PC_DRIVER;
            }
        }
    }
    int l0_need_u = (e->probe_cb != NULL || (lp && lp->layer_has_qkv[0])) ? 1 : 0;
    if (gl_launch_rmsnorm_bf16(e, e->h_buf, 0, e->trunk_buf, &e->layers[0].attn_norm,
                               n_tok, D, l0_need_u, 1 /* emit_act */, e->rms_eps) != PC_OK) return PC_DRIVER;

    int64_t qk_groups = ((int64_t)n_tok * (QH + KVH) + 3) / 4;
    int64_t rd_groups = ((int64_t)n_tok * QH + 3) / 4;
    int n_pairs = (n_tok + 1) / 2;

    for (int il = 0; il < e->n_layers; il++) {
        const GlTrunkLayer *L = &e->layers[il];
        int down_ci = e->host_slot_of[il];

        if (gl_launch_q4ks_proj(e, e->trunk_buf, &L->attn_qkvg, qkvg_dim, D, n_tok, e->qkvg_buf) != PC_OK) return PC_DRIVER;
        if (lp && lp->layer_has_qkv[il]) {
            if (gl_launch_lora_slot_cuda(e, &lp->slots[il][GL_LORA_Q], n_tok, e->u_buf, 0, qkvg_dim, e->qkvg_buf) != PC_OK ||
                gl_launch_lora_slot_cuda(e, &lp->slots[il][GL_LORA_K], n_tok, e->u_buf, q_dim, qkvg_dim, e->qkvg_buf) != PC_OK ||
                gl_launch_lora_slot_cuda(e, &lp->slots[il][GL_LORA_V], n_tok, e->u_buf, q_dim + kv_dim, qkvg_dim, e->qkvg_buf) != PC_OK) {
                return PC_DRIVER;
            }
        }

        int swa = e->is_swa[il];
        PcBuffer k_cbuf = swa ? e->k_swa_buf : e->k_glb_buf;
        PcBuffer v_cbuf = swa ? e->v_swa_buf : e->v_glb_buf;
        int64_t c_elems = swa ? swa_layer_elems : glb_layer_elems;
        int64_t c_byte_off = (swa ? (int64_t)e->swa_slot_of[il] : (int64_t)e->glb_slot_of[il]) * c_elems * 2;
        int kv_cap = swa ? e->swa_cap : e->max_seq;
        int rope_mode = swa ? 1 /* NORM interleaved RoPE */ : 0 /* NoPE on global layers */;
        int store_kv_mode = swa ? 1 : gl_glb_store_kv(e);
        int fa_swa_mode = swa ? 1 : gl_glb_fa_is_swa(e);

        PcArg a_qk[22] = {
            arg_i(n_tok), arg_i(QH), arg_i(KVH),
            arg_i(qkvg_dim), arg_i(0), arg_i(q_dim), arg_i(q_dim + kv_dim),
            arg_i(pos0), arg_i(rope_mode), arg_i(swa), arg_i(kv_cap), arg_i(store_kv_mode),
            arg_f(e->rms_eps), arg_f(e->rope_theta),
            arg_v(e->qkvg_buf, 0, (int64_t)n_tok * qkvg_dim),
            arg_v(e->q_buf, 0, (int64_t)n_tok * q_dim),
            arg_v(e->q_buf, 0, 1),
            arg_v(e->q_buf, 0, 1),
            arg_t_f32(e->trunk_buf, &L->attn_q_norm),
            arg_t_f32(e->trunk_buf, &L->attn_k_norm),
            arg_v(k_cbuf, c_byte_off, c_elems),
            arg_v(v_cbuf, c_byte_off, c_elems)
        };
        if (pc_launch_groups(e->kernels[K_QKNORM_ROPE_KV], qk_groups, 128, a_qk, 22, e->stream) != PC_OK) return PC_DRIVER;

        int max_keys = swa ? ((pos0 + n_tok < e->swa_window) ? (pos0 + n_tok) : e->swa_window) : (pos0 + n_tok);
        int split_keys = swa ? ((pos0 + 1 < e->swa_window) ? (pos0 + 1) : e->swa_window) : (pos0 + 1);
        int n_splits = 1;
        if (n_tok <= 16 && split_keys > 64) {
            n_splits = (split_keys >= 8192) ? GL_ATTN_SPLITS : ((split_keys >= 2048) ? 16 : ((split_keys >= 512) ? 8 : 4));
        } else if (n_tok > 16 && n_tok <= 32 && max_keys >= 512) {
            n_splits = 2;
        }
        int need_o_f32 = (e->probe_cb != NULL || e->weight_mode == GL_WMODE_FQ4 || (lp && lp->layer_has_o[il])) ? 1 : 0;
        {
            int attn_emit_bf16 = (!need_o_f32 && n_splits == 1) ? 1 : 0;
            int attn_bf16_pairs = (n_tok * q_dim) >> 1;
            PcArg a_fa[17] = {
                arg_i(n_tok), arg_i(n_splits),
                arg_i(qkvg_dim), arg_i(gate_off),
                arg_i(pos0), arg_i(fa_swa_mode), arg_i(e->swa_window), arg_i(kv_cap), arg_i(attn_emit_bf16),
                arg_v(e->q_buf, 0, (int64_t)n_tok * q_dim),
                arg_v(k_cbuf, c_byte_off, c_elems),
                arg_v(v_cbuf, c_byte_off, c_elems),
                arg_v(e->qkvg_buf, 0, (int64_t)n_tok * qkvg_dim),
                arg_v(e->part_out_buf, 0, n_splits > 1 ? (int64_t)n_tok * QH * n_splits * 128 : 1),
                arg_v(e->part_ml_buf, 0, n_splits > 1 ? (int64_t)n_tok * QH * n_splits * 2 : 1),
                arg_v(e->attn_out_buf, 0, attn_emit_bf16 ? 1 : (int64_t)n_tok * q_dim),
                arg_v(e->act_bf16_buf, 0, attn_emit_bf16 ? attn_bf16_pairs : 1)
            };
            if (pc_launch_groups(e->kernels[K_ATTN_TRUNK_FLASH_CUDA], (int64_t)n_pairs * 2 * n_splits, 128, a_fa, 17, e->stream) != PC_OK) {
                return PC_DRIVER;
            }
        }
        if (n_splits > 1) {
            int rd_emit_bf16 = need_o_f32 ? 0 : 1;
            int attn_bf16_pairs = (n_tok * q_dim) >> 1;
            PcArg a_rd[12] = {
                arg_i(n_tok), arg_i(QH), arg_i(n_splits), arg_i(qkvg_dim), arg_i(gate_off),
                arg_i(1 /* has_gate */), arg_i(rd_emit_bf16),
                arg_v(e->part_out_buf, 0, (int64_t)n_tok * QH * n_splits * 128),
                arg_v(e->part_ml_buf, 0, (int64_t)n_tok * QH * n_splits * 2),
                arg_v(e->qkvg_buf, 0, (int64_t)n_tok * qkvg_dim),
                arg_v(e->attn_out_buf, 0, rd_emit_bf16 ? 1 : (int64_t)n_tok * q_dim),
                arg_v(e->act_bf16_buf, 0, rd_emit_bf16 ? attn_bf16_pairs : 1)
            };
            if (pc_launch_groups(e->kernels[K_ATTN_TRUNK_REDUCE], rd_groups, 128, a_rd, 12, e->stream) != PC_OK) {
                return PC_DRIVER;
            }
        }
        if (need_o_f32) {
            if (gl_launch_pack_act(e, e->attn_out_buf, 0, n_tok, q_dim) != PC_OK) return PC_DRIVER;
        }
        if (gl_launch_q4ks_proj(e, e->trunk_buf, &L->attn_output, D, q_dim, n_tok, e->wo_buf) != PC_OK) return PC_DRIVER;
        if (lp && lp->layer_has_o[il]) {
            if (gl_launch_lora_slot_cuda(e, &lp->slots[il][GL_LORA_O], n_tok, e->attn_out_buf, 0, D, e->wo_buf) != PC_OK) {
                return PC_DRIVER;
            }
        }
        if (e->probe_cb != NULL && il >= 14 && il <= 38) {
            float *pbuf = (float *)malloc((size_t)(D + qkvg_dim + q_dim + D + D) * sizeof(float));
            if (!pbuf) return PC_DRIVER;
            float *p_u  = pbuf;
            float *p_qk = p_u + D;
            float *p_at = p_qk + qkvg_dim;
            float *p_wo = p_at + q_dim;
            float *p_pw = p_wo + D;
            int64_t last_t = (int64_t)(n_tok - 1);
            if (pc_download(p_u,  e->u_buf        + (PcBuffer)(last_t * D * 4),        (size_t)D * 4u,        e->stream) != PC_OK ||
                pc_download(p_qk, e->qkvg_buf     + (PcBuffer)(last_t * qkvg_dim * 4), (size_t)qkvg_dim * 4u, e->stream) != PC_OK ||
                pc_download(p_at, e->attn_out_buf + (PcBuffer)(last_t * q_dim * 4),    (size_t)q_dim * 4u,    e->stream) != PC_OK ||
                pc_download(p_wo, e->wo_buf       + (PcBuffer)(last_t * D * 4),        (size_t)D * 4u,        e->stream) != PC_OK ||
                pc_download(p_pw, e->trunk_buf    + (PcBuffer)L->post_attn_norm.offset,(size_t)D * 4u,        e->stream) != PC_OK ||
                pc_sync_stream(e->stream) != PC_OK) {
                free(pbuf);
                return PC_DRIVER;
            }
            e->probe_cb(il, p_u, p_qk, p_at, p_wo, p_pw, e->probe_ctx);
            free(pbuf);
        }

        int need_ffn_u = (lp && lp->layer_has_ffn13[il]) ? 1 : 0;
        if (e->weight_mode == GL_WMODE_NVFP4 && !need_ffn_u) {
            if (gl_launch_postnorm_res_prenorm_nvfp4(e, e->wo_buf, &L->post_attn_norm,
                                                     e->h_buf, e->ffn_in_buf, -1, 0,
                                                     1 /* do_prenorm */, &L->ffn_norm,
                                                     e->layer_ffn13_in_scale[il], n_tok, D) != PC_OK) {
                return PC_DRIVER;
            }
        } else if (e->weight_mode == GL_WMODE_NVFP4) {
            if (gl_launch_postnorm_res_prenorm_bf16(e, e->wo_buf, &L->post_attn_norm,
                                                    e->h_buf, e->ffn_in_buf, -1, 0,
                                                    0, &L->ffn_norm, n_tok, D) != PC_OK ||
                gl_launch_rmsnorm_nvfp4(e, e->ffn_in_buf, 0, e->trunk_buf, &L->ffn_norm,
                                        n_tok, D, need_ffn_u, e->rms_eps, e->layer_ffn13_in_scale[il]) != PC_OK) {
                return PC_DRIVER;
            }
        } else if (e->weight_mode == GL_WMODE_FQ4 && !need_ffn_u) {
            if (gl_launch_postnorm_res_prenorm_fq4(e, e->wo_buf, &L->post_attn_norm,
                                                   e->h_buf, e->ffn_in_buf, -1, 0,
                                                   1 /* do_prenorm */, &L->ffn_norm, n_tok, D) != PC_OK) {
                return PC_DRIVER;
            }
        } else if (need_ffn_u) {
            if (gl_launch_postnorm_res_prenorm_bf16(e, e->wo_buf, &L->post_attn_norm,
                                                    e->h_buf, e->ffn_in_buf, -1, 0,
                                                    0, &L->ffn_norm, n_tok, D) != PC_OK ||
                gl_launch_rmsnorm_bf16(e, e->ffn_in_buf, 0, e->trunk_buf, &L->ffn_norm,
                                       n_tok, D, need_ffn_u, 1 /* emit_act */, e->rms_eps) != PC_OK) {
                return PC_DRIVER;
            }
        } else {
            if (gl_launch_postnorm_res_prenorm_bf16(e, e->wo_buf, &L->post_attn_norm,
                                                    e->h_buf, e->ffn_in_buf, -1 /* tap_slot */, 0,
                                                    1 /* do_prenorm */, &L->ffn_norm, n_tok, D) != PC_OK) return PC_DRIVER;
        }

        if (gl_launch_q4ks_proj(e, e->trunk_buf, &L->ffn_13, w13_dim, D, n_tok, e->w13_buf) != PC_OK) return PC_DRIVER;
        if (lp && lp->layer_has_ffn13[il]) {
            if (gl_launch_lora_slot_cuda(e, &lp->slots[il][GL_LORA_GATE], n_tok, e->u_buf, 0, w13_dim, e->w13_buf) != PC_OK ||
                gl_launch_lora_slot_cuda(e, &lp->slots[il][GL_LORA_UP], n_tok, e->u_buf, H, w13_dim, e->w13_buf) != PC_OK) {
                return PC_DRIVER;
            }
        }

        if (gl_launch_swiglu_act(e, n_tok, H, e->layer_down_in_scale[il], 0) != PC_OK) return PC_DRIVER;

        if (down_ci < 0) {
            if (gl_launch_q4ks_proj(e, e->trunk_buf, &L->ffn_down, D, H, n_tok, e->ffn_down_buf) != PC_OK) return PC_DRIVER;
        } else {
            if (pc_wait(e->stream, e->ev_dma_ready[down_ci & 1]) != PC_OK ||
                gl_launch_q4ks_proj(e, e->layer_ring_buf[down_ci & 1], &L->ffn_down, D, H, n_tok, e->ffn_down_buf) != PC_OK ||
                gl_release_dma_chunk(e, down_ci) != PC_OK) return PC_DRIVER;
        }

        if (il + 1 < e->n_layers) {
            int next_tap = record_taps ? gl_tap_slot_of(e, il + 1) : -1;
            int next_need_u = (e->probe_cb != NULL || (lp && lp->layer_has_qkv[il + 1])) ? 1 : 0;
            if (e->weight_mode == GL_WMODE_FQ4 && !next_need_u) {
                if (gl_launch_postnorm_res_prenorm_fq4(e, e->ffn_down_buf, &L->post_ffw_norm,
                                                       e->ffn_in_buf, e->h_buf, next_tap, taps_byte_off,
                                                       1 /* do_prenorm */, &e->layers[il + 1].attn_norm, n_tok, D) != PC_OK) {
                    return PC_DRIVER;
                }
            } else if (next_need_u) {
                if (gl_launch_postnorm_res_prenorm_bf16(e, e->ffn_down_buf, &L->post_ffw_norm,
                                                        e->ffn_in_buf, e->h_buf, next_tap, taps_byte_off,
                                                        0, &e->layers[il + 1].attn_norm, n_tok, D) != PC_OK ||
                    gl_launch_rmsnorm_bf16(e, e->h_buf, 0, e->trunk_buf, &e->layers[il + 1].attn_norm,
                                           n_tok, D, next_need_u, 1 /* emit_act */, e->rms_eps) != PC_OK) {
                    return PC_DRIVER;
                }
            } else {
                if (gl_launch_postnorm_res_prenorm_bf16(e, e->ffn_down_buf, &L->post_ffw_norm,
                                                        e->ffn_in_buf, e->h_buf, next_tap, taps_byte_off,
                                                        1 /* do_prenorm */, &e->layers[il + 1].attn_norm,
                                                        n_tok, D) != PC_OK) return PC_DRIVER;
            }
        } else {
            int fuse_out_norm = (logits_mode == 2) || (logits_mode == 1 && n_tok == 1);
            if (e->weight_mode == GL_WMODE_FQ4 && fuse_out_norm) {
                if (gl_launch_postnorm_res_prenorm_fq4(e, e->ffn_down_buf, &L->post_ffw_norm,
                                                       e->ffn_in_buf, e->h_buf, -1, 0,
                                                       1 /* do_prenorm */, &e->output_norm, n_tok, D) != PC_OK) {
                    return PC_DRIVER;
                }
            } else {
                if (gl_launch_postnorm_res_prenorm_bf16(e, e->ffn_down_buf, &L->post_ffw_norm,
                                                        e->ffn_in_buf, e->h_buf, -1, 0,
                                                        fuse_out_norm, &e->output_norm,
                                                        n_tok, D) != PC_OK) return PC_DRIVER;
            }
        }
    }

    int top_k_gpu = (write_logits < 0) ? (-write_logits) : 1;
    int top_stride = (top_k_gpu <= 16) ? 16 : 128;
    int wl_flag = (write_logits > 0) ? 1 : 0;
    if (logits_mode == 1) {
        if (n_tok > 1) {
            int64_t last_f32_off = (int64_t)(n_tok - 1) * D * 4;
            if (gl_launch_rmsnorm_bf16(e, e->h_buf, last_f32_off, e->trunk_buf, &e->output_norm,
                                       1, D, 0 /* write_f32 */, 1 /* emit_act */, e->rms_eps) != PC_OK) return PC_DRIVER;
        }
        if (gl_launch_q4ks_proj(e, e->trunk_buf, &e->output, e->vocab_size, D, 1, e->logits_buf) != PC_OK) return PC_DRIVER;
        PcArg a_lg[8] = {
            arg_i(e->vocab_size), arg_i(top_k_gpu), arg_i(wl_flag), arg_f(e->logit_scale), arg_f(e->logit_softcap),
            arg_v(e->logits_buf, 0, e->vocab_size),
            arg_v(e->top_ids_buf, 0, top_stride),
            arg_v(e->top_vals_buf, 0, top_stride)
        };
        if (pc_launch_groups(e->kernels[K_LOGITS_SOFTCAP_TOPK], 1, 256, a_lg, 8, e->stream) != PC_OK) return PC_DRIVER;
    } else if (logits_mode == 2) {
        if (gl_launch_q4ks_proj(e, e->trunk_buf, &e->output, e->vocab_size, D, n_tok, e->logits_buf) != PC_OK) return PC_DRIVER;
        PcArg a_lg[8] = {
            arg_i(e->vocab_size), arg_i(top_k_gpu), arg_i(wl_flag), arg_f(e->logit_scale), arg_f(e->logit_softcap),
            arg_v(e->logits_buf, 0, (int64_t)n_tok * e->vocab_size),
            arg_v(e->top_ids_buf, 0, (int64_t)n_tok * top_stride),
            arg_v(e->top_vals_buf, 0, (int64_t)n_tok * top_stride)
        };
        if (pc_launch_groups(e->kernels[K_LOGITS_SOFTCAP_TOPK], n_tok, 256, a_lg, 8, e->stream) != PC_OK) return PC_DRIVER;
    }
    if (e->n_host_chunks > 0) {
        if (pc_record(e->ev_step_done, e->stream) != PC_OK) return PC_DRIVER;
        e->dma_prefetched = 0;
    }
    return PC_OK;
}

static PcStatus gl_encode_trunk(GlMetalEngine *e, int pos0, int n_tok,
                                int record_taps, int taps_row_off,
                                int logits_mode, int write_logits) {
    return gl_encode_trunk_ex(e, pos0, n_tok, 0, 0, record_taps, taps_row_off, logits_mode, write_logits);
}

/* Layer-outer multi-chunk prefill (`total_tok <= e->super_prefill_chunk`, `record_taps == 0`, `logits_mode == 0`):
   streams each host `ffn_down` matrix ONCE across PCIe while reusing it from GDDR6X across all `prefill_chunk` slices! */
static PcStatus gl_encode_trunk_super(GlMetalEngine *e, int pos0, int total_tok) {
    if (gl_kick_host_layer_prefetch(e) != PC_OK) return PC_DRIVER;
    int D = e->dim;
    int H = e->hidden_dim;
    int QH = e->n_heads;
    int KVH = e->n_kv_heads;
    int q_dim = QH * 128;
    int kv_dim = KVH * 128;
    int64_t swa_layer_elems = (int64_t)e->swa_cap * kv_dim;
    int64_t glb_layer_elems = (int64_t)e->max_seq * KVH * gl_glb_u16_per_head(e);
    int qkvg_dim = 2 * q_dim + 2 * kv_dim;
    int gate_off = q_dim + 2 * kv_dim;
    int w13_dim = 2 * H;

    if (gl_launch_embed_cuda(e, total_tok, 1 /* apply_rms */, e->h_buf) != PC_OK) return PC_DRIVER;

    for (int il = 0; il < e->n_layers; il++) {
        const GlTrunkLayer *L = &e->layers[il];
        int down_ci = e->host_slot_of[il];
        if (down_ci >= 0) {
            if (pc_wait(e->stream, e->ev_dma_ready[down_ci & 1]) != PC_OK) return PC_DRIVER;
        }
        PcBuffer down_wbuf = (down_ci < 0) ? e->trunk_buf : e->layer_ring_buf[down_ci & 1];

        int swa = e->is_swa[il];
        PcBuffer k_cbuf = swa ? e->k_swa_buf : e->k_glb_buf;
        PcBuffer v_cbuf = swa ? e->v_swa_buf : e->v_glb_buf;
        int64_t c_elems = swa ? swa_layer_elems : glb_layer_elems;
        int64_t c_byte_off = (swa ? (int64_t)e->swa_slot_of[il] : (int64_t)e->glb_slot_of[il]) * c_elems * 2;
        int kv_cap = swa ? e->swa_cap : e->max_seq;
        int rope_mode = swa ? 1 : 0;
        int store_kv_mode = swa ? 1 : gl_glb_store_kv(e);
        int fa_swa_mode = swa ? 1 : gl_glb_fa_is_swa(e);
        int is_fq4 = (e->weight_mode == GL_WMODE_FQ4) ? 1 : 0;

        for (int s_off = 0; s_off < total_tok; s_off += e->prefill_chunk) {
            int s_tok = total_tok - s_off;
            if (s_tok > e->prefill_chunk) s_tok = e->prefill_chunk;
            int s_pos0 = pos0 + s_off;
            int64_t h_byte_off = (int64_t)s_off * D * 4;
            PcBuffer h_slice = e->h_buf + (PcBuffer)h_byte_off;

            if (gl_launch_rmsnorm_bf16(e, e->h_buf, h_byte_off, e->trunk_buf, &L->attn_norm,
                                       s_tok, D, 0 /* write_f32 */, 1 /* emit_act */, e->rms_eps) != PC_OK) return PC_DRIVER;
            if (gl_launch_q4ks_proj(e, e->trunk_buf, &L->attn_qkvg, qkvg_dim, D, s_tok, e->qkvg_buf) != PC_OK) return PC_DRIVER;

            int64_t qk_groups = ((int64_t)s_tok * (QH + KVH) + 3) / 4;
            PcArg a_qk[22] = {
                arg_i(s_tok), arg_i(QH), arg_i(KVH),
                arg_i(qkvg_dim), arg_i(0), arg_i(q_dim), arg_i(q_dim + kv_dim),
                arg_i(s_pos0), arg_i(rope_mode), arg_i(swa), arg_i(kv_cap), arg_i(store_kv_mode),
                arg_f(e->rms_eps), arg_f(e->rope_theta),
                arg_v(e->qkvg_buf, 0, (int64_t)s_tok * qkvg_dim),
                arg_v(e->q_buf, 0, (int64_t)s_tok * q_dim),
                arg_v(e->q_buf, 0, 1),
                arg_v(e->q_buf, 0, 1),
                arg_t_f32(e->trunk_buf, &L->attn_q_norm),
                arg_t_f32(e->trunk_buf, &L->attn_k_norm),
                arg_v(k_cbuf, c_byte_off, c_elems),
                arg_v(v_cbuf, c_byte_off, c_elems)
            };
            if (pc_launch_groups(e->kernels[K_QKNORM_ROPE_KV], qk_groups, 128, a_qk, 22, e->stream) != PC_OK) return PC_DRIVER;

            int n_pairs = (s_tok + 1) / 2;
            int attn_bf16_pairs = (s_tok * q_dim) >> 1;
            int fa_emit_bf16 = is_fq4 ? 0 : 1;
            PcArg a_fa[17] = {
                arg_i(s_tok), arg_i(1 /* n_splits */),
                arg_i(qkvg_dim), arg_i(gate_off),
                arg_i(s_pos0), arg_i(fa_swa_mode), arg_i(e->swa_window), arg_i(kv_cap), arg_i(fa_emit_bf16),
                arg_v(e->q_buf, 0, (int64_t)s_tok * q_dim),
                arg_v(k_cbuf, c_byte_off, c_elems),
                arg_v(v_cbuf, c_byte_off, c_elems),
                arg_v(e->qkvg_buf, 0, (int64_t)s_tok * qkvg_dim),
                arg_v(e->part_out_buf, 0, 1),
                arg_v(e->part_ml_buf, 0, 1),
                arg_v(e->attn_out_buf, 0, fa_emit_bf16 ? 1 : (int64_t)s_tok * q_dim),
                arg_v(e->act_bf16_buf, 0, fa_emit_bf16 ? attn_bf16_pairs : 1)
            };
            if (pc_launch_groups(e->kernels[K_ATTN_TRUNK_FLASH_CUDA], (int64_t)n_pairs * 2, 128, a_fa, 17, e->stream) != PC_OK) {
                return PC_DRIVER;
            }
            if (is_fq4) {
                if (gl_launch_pack_act(e, e->attn_out_buf, 0, s_tok, q_dim) != PC_OK) return PC_DRIVER;
            }
            if (gl_launch_q4ks_proj(e, e->trunk_buf, &L->attn_output, D, q_dim, s_tok, e->wo_buf) != PC_OK) return PC_DRIVER;

            if (e->weight_mode == GL_WMODE_NVFP4) {
                if (gl_launch_postnorm_res_prenorm_nvfp4(e, e->wo_buf, &L->post_attn_norm,
                                                         h_slice, e->ffn_in_buf, -1, 0,
                                                         1 /* do_prenorm */, &L->ffn_norm,
                                                         e->layer_ffn13_in_scale[il], s_tok, D) != PC_OK) return PC_DRIVER;
            } else if (is_fq4) {
                if (gl_launch_postnorm_res_prenorm_fq4(e, e->wo_buf, &L->post_attn_norm,
                                                       h_slice, e->ffn_in_buf, -1, 0,
                                                       1 /* do_prenorm */, &L->ffn_norm, s_tok, D) != PC_OK) return PC_DRIVER;
            } else {
                if (gl_launch_postnorm_res_prenorm_bf16(e, e->wo_buf, &L->post_attn_norm,
                                                        h_slice, e->ffn_in_buf, -1, 0,
                                                        1 /* do_prenorm */, &L->ffn_norm, s_tok, D) != PC_OK) return PC_DRIVER;
            }
            if (gl_launch_q4ks_proj(e, e->trunk_buf, &L->ffn_13, w13_dim, D, s_tok, e->w13_buf) != PC_OK) return PC_DRIVER;
            if (gl_launch_swiglu_act(e, s_tok, H, e->layer_down_in_scale[il], 0) != PC_OK) return PC_DRIVER;
            if (gl_launch_q4ks_proj(e, down_wbuf, &L->ffn_down, D, H, s_tok, e->ffn_down_buf) != PC_OK) return PC_DRIVER;
            if (gl_launch_postnorm_res_prenorm_bf16(e, e->ffn_down_buf, &L->post_ffw_norm,
                                                    e->ffn_in_buf, h_slice, -1, 0,
                                                    0 /* do_prenorm */, &L->post_ffw_norm, s_tok, D) != PC_OK) return PC_DRIVER;
        }
        if (down_ci >= 0) {
            if (gl_release_dma_chunk(e, down_ci) != PC_OK) return PC_DRIVER;
        }
    }

    if (e->n_host_chunks > 0) {
        if (pc_record(e->ev_step_done, e->stream) != PC_OK) return PC_DRIVER;
        e->dma_prefetched = 0;
    }
    return PC_OK;
}

/* ---- Public Lifecycle ---- */
GlMetalEngine *gl_metal_open(const GlMetalConfig *cfg, char *err, size_t err_cap) {
    if (err && err_cap > 0) err[0] = '\0';
    if (!cfg || !cfg->model_path) {
        if (err) snprintf(err, err_cap, "gl_metal_open: model_path is required");
        return NULL;
    }

    PcDeviceInfo dev;
    if (pc_open(&dev) != PC_OK) {
        if (err) snprintf(err, err_cap, "CUDA unavailable: %s", pc_log());
        return NULL;
    }
    pc_set_pdl(1);

    GlMetalEngine *e = (GlMetalEngine *)calloc(1, sizeof(GlMetalEngine));
    if (!e) return NULL;
    e->n_layers = 52;
    e->dim = 6656;
    e->hidden_dim = 19968;
    e->n_heads = 32;
    e->n_kv_heads = 2;
    e->head_dim = 128;
    e->vocab_size = 202048;
    int is_tight_vram = (dev.total_bytes > 0 && dev.total_bytes < (24ULL << 30)) ? 1 : 0;
    e->swa_window = 2048;
    e->prefill_chunk = (cfg->prefill_chunk > 0) ? cfg->prefill_chunk : (is_tight_vram ? 256 : 512);
    if (e->prefill_chunk < 16) e->prefill_chunk = 16;
    if (e->prefill_chunk > 2048) e->prefill_chunk = 2048;
    int min_swa_cap = e->swa_window + e->prefill_chunk;
    if (min_swa_cap < 2304) min_swa_cap = 2304;
    e->swa_cap = is_tight_vram ? min_swa_cap : (GL_SWA_CAP > min_swa_cap ? GL_SWA_CAP : min_swa_cap);
    e->max_seq = (cfg->max_seq > 0) ? cfg->max_seq : (is_tight_vram ? 16384 : 32768);
    if (e->max_seq < e->swa_cap) e->max_seq = e->swa_cap;
    e->super_prefill_chunk = (e->prefill_chunk < 2048) ? 2048 : e->prefill_chunk;
    e->max_spec_b = is_tight_vram ? 48 : GL_MAX_SPEC_B;
    e->vis_w_cache_ok = is_tight_vram ? 0 : 1;
    e->max_batch = e->prefill_chunk > e->max_spec_b ? e->prefill_chunk : e->max_spec_b;
    e->rms_eps = 1e-5f;
    e->post_rms_eps = 1e-8f;
    e->rope_theta = 500000.0f;
    e->logit_scale = 0.1961161345243454f;
    e->logit_softcap = 20.0f;
    e->df_logit_scale = 1.0f;
    e->df_logit_softcap = 0.0f;
    e->verbose = cfg->verbose;

    if (pc_stream(&e->stream) != PC_OK ||
        pc_stream(&e->stream_dma) != PC_OK ||
        pc_event(&e->ev_start) != PC_OK ||
        pc_event(&e->ev_end) != PC_OK ||
        pc_event(&e->ev_dma_ready[0]) != PC_OK ||
        pc_event(&e->ev_dma_ready[1]) != PC_OK ||
        pc_event(&e->ev_slot_free[0]) != PC_OK ||
        pc_event(&e->ev_slot_free[1]) != PC_OK ||
        pc_event(&e->ev_step_done) != PC_OK) {
        if (err) snprintf(err, err_cap, "CUDA stream/event init failed: %s", pc_log());
        gl_metal_close(e);
        return NULL;
    }

    int has_trunk_st = gl_is_safetensors_path(cfg->model_path);
    int has_df_st = 0;
    int df_wmode = GL_WMODE_GGUF_Q4K;
    GlStArchive trunk_st;
    GlStArchive df_st;
    memset(&trunk_st, 0, sizeof(trunk_st));
    memset(&df_st, 0, sizeof(df_st));

    if (has_trunk_st) {
        if (gl_st_open_path(&trunk_st, cfg->model_path, err, err_cap) != 0) {
            gl_metal_close(e);
            return NULL;
        }
        e->weight_mode = gl_st_detect_wmode(&trunk_st);
        char tok_json[1200];
        snprintf(tok_json, sizeof(tok_json), "%s/tokenizer.json", trunk_st.dir_path);
        if (gl_load_hf_tokenizer_json(&e->tok, tok_json, err, err_cap) != 0) {
            gl_st_close(&trunk_st);
            gl_metal_close(e);
            return NULL;
        }
        for (int il = 0; il < e->n_layers; il++) {
            e->is_swa[il] = ((il % 4) != 3) ? 1 : 0;
        }
    } else {
        e->weight_mode = GL_WMODE_GGUF_Q4K;
        if (gl_load_trunk_gguf(e, cfg->model_path, err, err_cap) != 0) {
            gl_metal_close(e);
            return NULL;
        }
    }

    if (cfg->global_kv_mode == 1) e->global_kv_mode = 0;
    else if (cfg->global_kv_mode == 2) e->global_kv_mode = 1;
    else if (cfg->global_kv_mode == 3) e->global_kv_mode = 2;
    else {
        e->global_kv_mode = (e->weight_mode == GL_WMODE_NVFP4) ? 1 : ((e->weight_mode == GL_WMODE_FQ4) ? 2 : 0);
    }

    e->n_swa_layers = 0;
    e->n_global_layers = 0;
    for (int il = 0; il < e->n_layers; il++) {
        if (e->is_swa[il]) {
            e->swa_slot_of[il] = e->n_swa_layers++;
            e->glb_slot_of[il] = -1;
        } else {
            e->swa_slot_of[il] = -1;
            e->glb_slot_of[il] = e->n_global_layers++;
        }
    }

    char df_resolved[1024] = {0};
    if (cfg->draft_k != 0) {
        struct stat st;
        if (cfg->dflash_path && cfg->dflash_path[0]) {
            if (gl_is_safetensors_path(cfg->dflash_path)) {
                if (gl_st_open_path(&df_st, cfg->dflash_path, err, err_cap) != 0) {
                    if (has_trunk_st) gl_st_close(&trunk_st);
                    gl_metal_close(e);
                    return NULL;
                }
                has_df_st = 1;
                df_wmode = gl_st_detect_wmode(&df_st);
                e->df_block_size = 16;
                e->df_n_kv_heads = 8;
                e->df_mask_tok = 201818;
                const int32_t default_taps[5] = { 2, 14, 26, 38, 50 };
                memcpy(e->df_target_layers, default_taps, sizeof(default_taps));
                e->df_logit_scale = e->logit_scale;
                e->df_logit_softcap = e->logit_softcap;
                e->dflash_ready = 1;
            } else if (stat(cfg->dflash_path, &st) == 0 && S_ISDIR(st.st_mode)) {
                snprintf(df_resolved, sizeof(df_resolved), "%s/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", cfg->dflash_path);
                if (stat(df_resolved, &st) != 0) df_resolved[0] = '\0';
            } else if (stat(cfg->dflash_path, &st) == 0 && S_ISREG(st.st_mode)) {
                snprintf(df_resolved, sizeof(df_resolved), "%s", cfg->dflash_path);
            }
        } else if (!has_trunk_st) {
            const char *sl = strrchr(cfg->model_path, '/');
            if (sl) {
                size_t dlen = (size_t)(sl - cfg->model_path);
                if (dlen + 64 < sizeof(df_resolved)) {
                    memcpy(df_resolved, cfg->model_path, dlen);
                    snprintf(df_resolved + dlen, sizeof(df_resolved) - dlen,
                             "/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf");
                    if (stat(df_resolved, &st) != 0 || !S_ISREG(st.st_mode)) df_resolved[0] = '\0';
                }
            }
        }
        if (!has_df_st && df_resolved[0]) {
            if (gl_load_dflash_gguf(e, df_resolved, err, err_cap) != 0) {
                if (has_trunk_st) gl_st_close(&trunk_st);
                gl_metal_close(e);
                return NULL;
            }
            e->dflash_ready = 1;
        }
    }

    if (e->dflash_ready) {
        int max_k = e->df_block_size - 1;
        if (max_k > 15) max_k = 15;
        e->draft_k = (cfg->draft_k < 0) ? max_k : (cfg->draft_k > max_k ? max_k : cfg->draft_k);
    } else {
        e->draft_k = 0;
    }

    /* Optional 50-layer ViT-G/14 Vision & Video encoder (`0` idle VRAM; mmap'd before seccomp sandbox) */
    {
        GlVisionEncoder *vis = (GlVisionEncoder *)calloc(1, sizeof(GlVisionEncoder));
        if (vis) {
            int v_ok = -1;
            if (cfg->mmproj_path && cfg->mmproj_path[0]) {
                if (gl_is_safetensors_path(cfg->mmproj_path)) {
                    v_ok = gl_vision_open_safetensors(vis, NULL, cfg->mmproj_path, err, err_cap);
                } else {
                    v_ok = gl_vision_open_gguf(vis, cfg->mmproj_path, err, err_cap);
                }
                if (v_ok != 0) {
                    free(vis);
                    if (has_df_st) gl_st_close(&df_st);
                    if (has_trunk_st) gl_st_close(&trunk_st);
                    gl_metal_close(e);
                    return NULL;
                }
            } else if (has_trunk_st && gl_st_find(&trunk_st, "model.vision_tower.patch_embedder.patch_embedding.weight")) {
                v_ok = gl_vision_open_safetensors(vis, NULL, cfg->model_path, NULL, 0);
            } else if (!has_trunk_st) {
                const char *sl = strrchr(cfg->model_path, '/');
                if (sl) {
                    char mm_auto[1024];
                    size_t dlen = (size_t)(sl - cfg->model_path);
                    if (dlen + 64 < sizeof(mm_auto)) {
                        memcpy(mm_auto, cfg->model_path, dlen);
                        snprintf(mm_auto + dlen, sizeof(mm_auto) - dlen, "/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf");
                        struct stat mst;
                        if (stat(mm_auto, &mst) == 0 && S_ISREG(mst.st_mode)) {
                            v_ok = gl_vision_open_gguf(vis, mm_auto, NULL, 0);
                        }
                    }
                }
            }
            if (v_ok == 0 && vis->ready) {
                e->vision_ptr = vis;
                e->vision_ready = 1;
            } else {
                gl_vision_close(vis);
                free(vis);
            }
        }
    }

    /* Optional PG15A Surgical LoRA adapter (`cfg->lora_path`, mmap'd & unpacked before seccomp sandbox) */
    if (cfg->lora_path && cfg->lora_path[0]) {
        GlLoraHostPack *lp = (GlLoraHostPack *)calloc(1, sizeof(GlLoraHostPack));
        if (!lp || gl_lora_load_host(lp, cfg->lora_path, e->n_layers, e->n_heads, e->n_kv_heads, err, err_cap) != 0) {
            free(lp);
            if (has_df_st) gl_st_close(&df_st);
            if (has_trunk_st) gl_st_close(&trunk_st);
            gl_metal_close(e);
            return NULL;
        }
        e->lora_ptr = lp;
    }

#ifdef GL_HAS_COAX_CONFIG
    {
        coax_t_GlConfig cc = {
            e->n_layers, e->dim, e->hidden_dim, e->n_heads, e->n_kv_heads, e->head_dim,
            e->vocab_size, e->swa_window, 4,
            e->rms_eps, e->post_rms_eps, e->rope_theta, e->logit_scale, e->logit_softcap
        };
        if (gl_admit_config(cc) != 0) {
            if (err) snprintf(err, err_cap, "Coax gl_admit_config refused Muse Glimmer parameters");
            if (has_df_st) gl_st_close(&df_st);
            if (has_trunk_st) gl_st_close(&trunk_st);
            gl_metal_close(e);
            return NULL;
        }
        if (e->dflash_ready) {
            coax_t_GlDFlashConfig dc;
            dc.n_layers = 5;
            dc.dim = e->dim;
            dc.hidden_dim = e->hidden_dim;
            dc.n_heads = e->n_heads;
            dc.n_kv_heads = e->df_n_kv_heads;
            dc.head_dim = e->head_dim;
            dc.swa_window = e->swa_window;
            dc.block_size = e->df_block_size;
            dc.conv_kernel_size = 2;
            dc.conv_group_size = 16;
            dc.selector_rank = 256;
            dc.selector_top_k = 16;
            dc.mask_token_id = e->df_mask_tok;
            for (int i = 0; i < 5; i++) dc.target_layers.e[i] = e->df_target_layers[i];
            if (gl_admit_dflash_config(dc, cc) != 0) {
                if (err) snprintf(err, err_cap, "Coax gl_admit_dflash_config refused DFlash-2 parameters");
                if (has_df_st) gl_st_close(&df_st);
                if (has_trunk_st) gl_st_close(&trunk_st);
                gl_metal_close(e);
                return NULL;
            }
        }
        coax_t_GlMemoryBudget mb = gl_state_budget_kv(cc, e->dflash_ready, e->swa_cap, e->max_seq, e->global_kv_mode);
        if (mb.status != 0) {
            if (err) snprintf(err, err_cap, "Coax gl_state_budget_kv refused KV cache dimensions");
            if (has_df_st) gl_st_close(&df_st);
            if (has_trunk_st) gl_st_close(&trunk_st);
            gl_metal_close(e);
            return NULL;
        }
    }
#endif

    char kpath[1024];
    if (gl_resolve_kernels_path(cfg->kernels_path, kpath, sizeof(kpath)) != 0) {
        if (err) snprintf(err, err_cap, "glimmer-kernels-cuda.ptxb/.cu not found");
        gl_metal_close(e);
        return NULL;
    }
    size_t klen = 0;
    uint8_t *ksrc = gl_slurp_bytes(kpath, &klen);
    if (!ksrc) {
        if (err) snprintf(err, err_cap, "cannot read %s", kpath);
        gl_metal_close(e);
        return NULL;
    }
    double csec = 0.0;
    PcStatus cst = pc_compile_bytes(ksrc, klen, "glimmer_kernels_cuda", &e->module, &csec);
    free(ksrc);
    if (cst != PC_OK) {
        if (err) snprintf(err, err_cap, "CUDA kernel load/compile failed (%s): %s", kpath, pc_log());
        if (has_df_st) gl_st_close(&df_st);
        if (has_trunk_st) gl_st_close(&trunk_st);
        gl_metal_close(e);
        return NULL;
    }
    if (pc_verify_no_ptx_jit() != PC_OK) {
        if (err) snprintf(err, err_cap, "CUDA PTX JIT guard failed (%s): %s", kpath, pc_log());
        if (has_df_st) gl_st_close(&df_st);
        if (has_trunk_st) gl_st_close(&trunk_st);
        gl_metal_close(e);
        return NULL;
    }
    for (int i = 0; i < K_COUNT; i++) {
        if (pc_kernel(e->module, k_gl_kernel_names[i], &e->kernels[i]) != PC_OK) {
            if (err) snprintf(err, err_cap, "CUDA kernel '%s' missing: %s", k_gl_kernel_names[i], pc_log());
            gl_metal_close(e);
            return NULL;
        }
    }

    /* 1. Allocate KV caches & aliased scratch buffers FIRST so exact remaining VRAM is known. */
    int kv_dim = e->n_kv_heads * 128;
    int glb_kv_u16 = e->n_kv_heads * gl_glb_u16_per_head(e);
    e->swa_kv_bytes = (size_t)e->n_swa_layers * (size_t)e->swa_cap * (size_t)kv_dim * 2u;
    e->glb_kv_bytes = (size_t)e->n_global_layers * (size_t)e->max_seq * (size_t)glb_kv_u16 * 2u;
    e->df_kv_bytes  = e->dflash_ready ? (5u * (size_t)e->swa_cap * (size_t)(e->df_n_kv_heads * 128) * 2u) : 0u;

    size_t B = (size_t)e->max_batch;
    size_t D = (size_t)e->dim;
    size_t H = (size_t)e->hidden_dim;
    size_t Q = (size_t)(e->n_heads * 128);
    size_t KV = (size_t)kv_dim;
    size_t DF_KV = (size_t)(e->df_n_kv_heads * 128);

#define ALLOC_BUF(field, bytes) \
    do { if (pc_alloc((bytes), &(field)) != PC_OK) { \
        if (err) snprintf(err, err_cap, "CUDA VRAM alloc failed (%s): %s", #field, pc_log()); \
        if (has_df_st) gl_st_close(&df_st); \
        if (has_trunk_st) gl_st_close(&trunk_st); \
        gl_metal_close(e); return NULL; \
    } } while (0)

#define ALLOC_HOST(field, type, bytes) \
    do { void *_hp = NULL; if (pc_host_alloc((bytes), &_hp) != PC_OK || !_hp) { \
        if (err) snprintf(err, err_cap, "CUDA pinned host alloc failed (%s): %s", #field, pc_log()); \
        if (has_df_st) gl_st_close(&df_st); \
        if (has_trunk_st) gl_st_close(&trunk_st); \
        gl_metal_close(e); return NULL; \
    } (field) = (type *)_hp; memset((field), 0, (bytes)); } while (0)

    ALLOC_BUF(e->k_swa_buf, e->swa_kv_bytes);
    ALLOC_BUF(e->v_swa_buf, e->swa_kv_bytes);
    ALLOC_BUF(e->k_glb_buf, e->glb_kv_bytes);
    ALLOC_BUF(e->v_glb_buf, e->glb_kv_bytes);
    (void)pc_fill(e->k_swa_buf, 0u, e->swa_kv_bytes / 4u, e->stream);
    (void)pc_fill(e->v_swa_buf, 0u, e->swa_kv_bytes / 4u, e->stream);
    (void)pc_fill(e->k_glb_buf, 0u, e->glb_kv_bytes / 4u, e->stream);
    (void)pc_fill(e->v_glb_buf, 0u, e->glb_kv_bytes / 4u, e->stream);
    if (e->dflash_ready) {
        ALLOC_BUF(e->k_df_buf, e->df_kv_bytes);
        ALLOC_BUF(e->v_df_buf, e->df_kv_bytes);
        (void)pc_fill(e->k_df_buf, 0u, e->df_kv_bytes / 4u, e->stream);
        (void)pc_fill(e->v_df_buf, 0u, e->df_kv_bytes / 4u, e->stream);
    }

    size_t act_bf16_cols = H;
    size_t max_qkvg = 2u * Q + 2u * KV;
    if (e->dflash_ready && Q + 2u * DF_KV > max_qkvg) max_qkvg = Q + 2u * DF_KV;
    int use_host_lookup = (is_tight_vram && !pc_is_confidential_compute()) ? 1 : 0;

    /* `wo_buf`, `w13_buf`, `ffn_down_buf`, and `logits_buf` have strictly disjoint lifetimes. */
    size_t w13_bytes = B * 2u * H * 4u;
    size_t logits_bytes = (size_t)e->max_spec_b * (size_t)e->vocab_size * 4u;
    e->work_bytes = w13_bytes > logits_bytes ? w13_bytes : logits_bytes;
    ALLOC_BUF(e->work_buf, e->work_bytes);
    e->wo_buf = e->work_buf;
    e->w13_buf = e->work_buf;
    e->ffn_down_buf = e->work_buf;
    e->logits_buf = e->work_buf;

    size_t act_bf16_bytes = B * act_bf16_cols * 2u;
    if (e->dflash_ready) {
        size_t inj_bf16 = 64u * 5u * D * 2u;
        if (inj_bf16 > act_bf16_bytes) act_bf16_bytes = inj_bf16;
    }

    size_t super_B = (size_t)e->super_prefill_chunk > B ? (size_t)e->super_prefill_chunk : B;
    ALLOC_BUF(e->tok_buf, super_B * 4u);
    ALLOC_BUF(e->h_buf, super_B * D * 4u);
    ALLOC_BUF(e->u_buf, (B > GL_MAX_SPEC_B ? B : GL_MAX_SPEC_B) * D * 4u);
    ALLOC_BUF(e->act_bf16_buf, act_bf16_bytes);
    if (e->weight_mode != GL_WMODE_FQ4) {
        (void)pc_stream_pin_l2(e->stream, e->act_bf16_buf, act_bf16_bytes, 1.0f);
    }
    if (e->weight_mode == GL_WMODE_NVFP4) {
        ALLOC_BUF(e->act_nvfp4_buf, B * (H / 2u));
        ALLOC_BUF(e->act_nvfp4_sc_buf, B * (H / 16u));
    }
    if (e->weight_mode == GL_WMODE_FQ4 || df_wmode == GL_WMODE_FQ4) {
        size_t fq_cols = (e->dflash_ready && 5u * D > H) ? (5u * D) : H;
        ALLOC_BUF(e->act_fq4_i8_buf, B * fq_cols);
        ALLOC_BUF(e->act_fq4_sum_buf, B * (fq_cols / 256u) * 4u);
        ALLOC_BUF(e->act_fq4_sc_buf, B * 2u);
        if (e->weight_mode == GL_WMODE_FQ4) {
            (void)pc_stream_pin_l2(e->stream, e->act_fq4_i8_buf, B * fq_cols, 1.0f);
        }
    }
    ALLOC_BUF(e->vis_map_buf, super_B * 4u);
    ALLOC_BUF(e->qkvg_buf, B * max_qkvg * 4u);
    ALLOC_BUF(e->q_buf, B * Q * 2u);
    ALLOC_BUF(e->attn_out_buf, B * Q * 4u);
    ALLOC_BUF(e->ffn_in_buf, B * D * 4u);
    /* Split-K attention reduction only runs for `n_tok <= 16` (`GL_ATTN_SPLITS=32`) or `n_tok <= 32` (`2` splits). */
    ALLOC_BUF(e->part_out_buf, 16u * (size_t)e->n_heads * GL_ATTN_SPLITS * 128u * 4u);
    ALLOC_BUF(e->part_ml_buf, 32u * (size_t)e->n_heads * GL_ATTN_SPLITS * 2u * 4u);

    if (e->lora_ptr) {
        GlLoraHostPack *lp = (GlLoraHostPack *)e->lora_ptr;
        ALLOC_BUF(e->lora_buf, lp->total_bytes);
        ALLOC_BUF(e->lora_ax_buf, B * 64u * 4u);
        if (gl_upload_staged(e->lora_buf, lp->host_bf16, lp->total_bytes, e->stream) != PC_OK) {
            if (has_df_st) gl_st_close(&df_st);
            if (has_trunk_st) gl_st_close(&trunk_st);
            gl_metal_close(e);
            return NULL;
        }
        free(lp->host_bf16);
        lp->host_bf16 = NULL;
        e->lora_ready = 1;
    }

    if (e->dflash_ready) {
        size_t taps_bytes = B * 5u * D * 4u;
        if (use_host_lookup) {
            ALLOC_HOST(e->h_taps_pinned, float, taps_bytes);
            e->taps_f32_buf = (PcBuffer)(uintptr_t)e->h_taps_pinned;
        } else {
            ALLOC_BUF(e->taps_f32_buf, taps_bytes);
        }
        ALLOC_BUF(e->df_h_buf, 64u * D * 4u);
        ALLOC_BUF(e->df_dyn_buf, GL_MAX_SPEC_B * 1664u * 4u);
        ALLOC_BUF(e->df_k_buf, GL_MAX_SPEC_B * DF_KV * 2u);
        ALLOC_BUF(e->df_v_buf, GL_MAX_SPEC_B * DF_KV * 2u);
        ALLOC_BUF(e->df_gate_buf, GL_MAX_SPEC_B * 256u * 4u);
        ALLOC_BUF(e->df_top_ids_buf, GL_MAX_SPEC_B * 16u * 4u);
        ALLOC_BUF(e->df_top_vals_buf, GL_MAX_SPEC_B * 16u * 4u);
        ALLOC_BUF(e->df_urand_buf, GL_MAX_SPEC_B * 4u);
        ALLOC_BUF(e->df_qprobs_buf, GL_MAX_SPEC_B * 16u * 4u);

        ALLOC_HOST(e->h_df_top_ids, uint32_t, GL_MAX_SPEC_B * 16u * 4u);
        ALLOC_HOST(e->h_df_urand, float, GL_MAX_SPEC_B * 4u);
        ALLOC_HOST(e->h_df_qprobs, float, GL_MAX_SPEC_B * 16u * 4u);
    }

    ALLOC_BUF(e->top_ids_buf, GL_MAX_SPEC_B * 128u * 4u);
    ALLOC_BUF(e->top_vals_buf, GL_MAX_SPEC_B * 128u * 4u);

    ALLOC_HOST(e->h_tok, uint32_t, super_B * 4u);
    ALLOC_HOST(e->h_top_ids, uint32_t, GL_MAX_SPEC_B * 128u * 4u);
    ALLOC_HOST(e->h_top_vals, float, GL_MAX_SPEC_B * 128u * 4u);
    ALLOC_HOST(e->h_logits, float, GL_MAX_SPEC_B * (size_t)e->vocab_size * 4u);
#undef ALLOC_HOST
#undef ALLOC_BUF

    /* 2. Place sparse row-gather tables (`tok_embd`, `df_sel_pred`, `df_sel_succ`) in UVA pinned host RAM on <24 GiB non-CC GPUs. */
    size_t te_host_b = 0;
    if (use_host_lookup) {
        if (has_trunk_st) {
            uint64_t te_sz = 0;
            GlTensor tmp_te;
            const char *p_emb[1] = { "model.language_model.embed_tokens" };
            if (gl_st_pack_linear(&trunk_st, e->weight_mode, p_emb, NULL, 1, (int)D, 0, NULL, NULL, &tmp_te, &te_sz, err, err_cap) != 0) {
                if (has_df_st) gl_st_close(&df_st);
                gl_st_close(&trunk_st);
                gl_metal_close(e);
                return NULL;
            }
            te_host_b = (size_t)((te_sz + 63ull) & ~63ull);
        } else {
            te_host_b = ((size_t)e->tok_embd.nbytes + 63u) & ~(size_t)63u;
        }
        size_t cb_b = (((size_t)e->vocab_size * 256u * 2u) + 63u) & ~(size_t)63u;
        size_t sp_b = e->dflash_ready ? (has_df_st ? cb_b : (((size_t)e->df_sel_pred.nbytes + 63u) & ~(size_t)63u)) : 0u;
        size_t ss_b = e->dflash_ready ? (has_df_st ? cb_b : (((size_t)e->df_sel_succ.nbytes + 63u) & ~(size_t)63u)) : 0u;
        e->lookup_bytes = te_host_b + sp_b + ss_b;
        void *hl = NULL;
        if (pc_host_alloc(e->lookup_bytes, &hl) != PC_OK || !hl) {
            if (err) snprintf(err, err_cap, "CUDA host lookup alloc failed: %s", pc_log());
            if (has_df_st) gl_st_close(&df_st);
            if (has_trunk_st) gl_st_close(&trunk_st);
            gl_metal_close(e);
            return NULL;
        }
        e->h_lookup_pinned = (uint8_t *)hl;
        if (!has_trunk_st) {
            memcpy(e->h_lookup_pinned, e->trunk_map + e->tok_embd.offset, (size_t)e->tok_embd.nbytes);
            e->tok_embd.offset = 0;
            e->tok_embd_base = (PcBuffer)(uintptr_t)e->h_lookup_pinned;
        }
        if (e->dflash_ready && !has_df_st) {
            memcpy(e->h_lookup_pinned + te_host_b, e->df_map + e->df_sel_pred.offset, (size_t)e->df_sel_pred.nbytes);
            e->df_sel_pred.offset = te_host_b;
            memcpy(e->h_lookup_pinned + te_host_b + sp_b, e->df_map + e->df_sel_succ.offset, (size_t)e->df_sel_succ.nbytes);
            e->df_sel_succ.offset = te_host_b + sp_b;
            e->df_sel_base = (PcBuffer)(uintptr_t)e->h_lookup_pinned;
        }
    }

    /* 3. Pack DFlash-2 into VRAM */
#define ADD_JOB(arr, tensor_expr, is_q4b) \
    do { if ((tensor_expr).present) { (arr)[nj].t = &(tensor_expr); (arr)[nj].repack_q4b = (is_q4b); nj++; } } while (0)
    if (e->dflash_ready) {
        if (has_df_st) {
            int prc = gl_upload_dflash_safetensors_cuda(e, &df_st, df_wmode, use_host_lookup, te_host_b, err, err_cap);
            gl_st_close(&df_st);
            has_df_st = 0;
            if (prc != 0) {
                if (has_trunk_st) gl_st_close(&trunk_st);
                gl_metal_close(e);
                return NULL;
            }
        } else {
            GlPackJob *djobs = (GlPackJob *)calloc(128, sizeof(GlPackJob));
            if (!djobs) { if (has_trunk_st) gl_st_close(&trunk_st); gl_metal_close(e); return NULL; }
            int nj = 0;
            ADD_JOB(djobs, e->df_fc, 1);
            ADD_JOB(djobs, e->df_enc_norm, 0);
            ADD_JOB(djobs, e->df_out_norm, 0);
            ADD_JOB(djobs, e->df_sel_hidden, 0);
            if (!use_host_lookup) {
                ADD_JOB(djobs, e->df_sel_pred, 0);
                ADD_JOB(djobs, e->df_sel_succ, 0);
            }
            for (int dl = 0; dl < 5; dl++) {
                GlDFlashLayer *L = &e->df_layers[dl];
                ADD_JOB(djobs, L->attn_norm, 0);
                djobs[nj].t = &L->attn_qkv;
                djobs[nj].repack_q4b = 1;
                djobs[nj].n_srcs = 3;
                djobs[nj].srcs[0] = &L->attn_q;
                djobs[nj].srcs[1] = &L->attn_k;
                djobs[nj].srcs[2] = &L->attn_v;
                nj++;
                ADD_JOB(djobs, L->attn_output, 1);
                ADD_JOB(djobs, L->attn_q_norm, 0);
                ADD_JOB(djobs, L->attn_k_norm, 0);
                ADD_JOB(djobs, L->attn_conv_base, 0);
                ADD_JOB(djobs, L->attn_conv_proj, 0);
                ADD_JOB(djobs, L->ffn_norm, 0);
                djobs[nj].t = &L->ffn_13;
                djobs[nj].repack_q4b = 1;
                djobs[nj].n_srcs = 2;
                djobs[nj].srcs[0] = &L->ffn_gate;
                djobs[nj].srcs[1] = &L->ffn_up;
                nj++;
                ADD_JOB(djobs, L->ffn_down, 1);
                ADD_JOB(djobs, L->ffn_conv_base, 0);
                ADD_JOB(djobs, L->ffn_conv_proj, 0);
            }
            size_t packed_df_bytes = 0;
            int prc = gl_pack_gguf_to_cuda(djobs, nj, e->df_map, e->stream, &e->df_buf, &packed_df_bytes, err, err_cap);
            free(djobs);
            if (prc != 0) { if (has_trunk_st) gl_st_close(&trunk_st); gl_metal_close(e); return NULL; }
            if (!use_host_lookup) e->df_sel_base = e->df_buf;
            uint64_t q_rows = (uint64_t)(e->n_heads * 128);
            uint64_t kv2_rows = (uint64_t)(2 * e->df_n_kv_heads * 128);
            uint64_t sb_cols = (uint64_t)e->dim >> 8;
            uint64_t q_mt = q_rows >> 4;
            uint64_t kv2_mt = kv2_rows >> 4;
            for (int dl = 0; dl < 5; dl++) {
                GlDFlashLayer *L = &e->df_layers[dl];
                L->attn_kv_sub = L->attn_qkv;
                L->attn_kv_sub.dims[1] = kv2_rows;
                L->attn_kv_sub.offset = L->attn_qkv.offset + q_mt * sb_cols * 2048ull;
                L->attn_kv_sub.nbytes = kv2_mt * sb_cols * 2048ull;
                L->attn_kv_sub.ds_off = L->attn_qkv.ds_off + q_mt * sb_cols * 256ull;
                L->attn_kv_sub.mn_off = kv2_mt * sb_cols * 256ull;
            }
            munmap(e->df_map, e->df_map_size);
            e->df_map = NULL;
            e->df_map_size = 0;
            e->df_file_size = packed_df_bytes;
        }
    }

    /* 4. Upload 52-layer Trunk (Safetensors or GGUF) with automatic VRAM / DMA-ring split */
    if (has_trunk_st) {
        int prc = gl_upload_trunk_safetensors_cuda(e, &trunk_st, e->weight_mode, use_host_lookup, err, err_cap);
        gl_st_close(&trunk_st);
        has_trunk_st = 0;
        if (prc != 0) { gl_metal_close(e); return NULL; }
    } else {
        GlPackJob *head_jobs = (GlPackJob *)calloc(16 + (size_t)e->n_layers * 8u, sizeof(GlPackJob));
        if (!head_jobs) { gl_metal_close(e); return NULL; }
        int nj = 0;
        if (!use_host_lookup) ADD_JOB(head_jobs, e->tok_embd, 0);
        ADD_JOB(head_jobs, e->output_norm, 0);
        ADD_JOB(head_jobs, e->output, 1);
        for (int il = 0; il < e->n_layers; il++) {
            GlTrunkLayer *L = &e->layers[il];
            ADD_JOB(head_jobs, L->attn_norm, 0);
            ADD_JOB(head_jobs, L->attn_q_norm, 0);
            ADD_JOB(head_jobs, L->attn_k_norm, 0);
            ADD_JOB(head_jobs, L->post_attn_norm, 0);
            ADD_JOB(head_jobs, L->ffn_norm, 0);
            ADD_JOB(head_jobs, L->post_ffw_norm, 0);
        }
        size_t head_bytes = gl_layout_pack_jobs(head_jobs, nj, NULL);

        size_t no_down_layer_bytes = 0;
        size_t down_chunk_bytes = 0;
        {
            GlTrunkLayer tmpL = e->layers[0];
            GlPackJob pj[4];
            memset(pj, 0, sizeof(pj));
            pj[0].t = &tmpL.attn_qkvg; pj[0].repack_q4b = 1; pj[0].n_srcs = 4;
            pj[0].srcs[0] = &tmpL.attn_q; pj[0].srcs[1] = &tmpL.attn_k;
            pj[0].srcs[2] = &tmpL.attn_v; pj[0].srcs[3] = &tmpL.attn_gate;
            pj[1].t = &tmpL.attn_output; pj[1].repack_q4b = 1;
            pj[2].t = &tmpL.ffn_13; pj[2].repack_q4b = 1; pj[2].n_srcs = 2;
            pj[2].srcs[0] = &tmpL.ffn_gate; pj[2].srcs[1] = &tmpL.ffn_up;
            pj[3].t = &tmpL.ffn_down; pj[3].repack_q4b = 1;
            e->host_layer_bytes = gl_layout_pack_jobs(pj, 4, NULL);
            no_down_layer_bytes = gl_layout_pack_jobs(pj, 3, NULL);

            GlTrunkLayer t2 = e->layers[0];
            GlPackJob dj; memset(&dj, 0, sizeof(dj));
            dj.t = &t2.ffn_down; dj.repack_q4b = 1;
            down_chunk_bytes = gl_layout_pack_jobs(&dj, 1, NULL);
            e->ring_chunk_cap = down_chunk_bytes;
        }

        size_t free_b = 0, total_b = 0;
        (void)pc_memory(&free_b, &total_b);
        size_t safety_b = 64u * 1024u * 1024u;
        size_t avail_b = (free_b > head_bytes + safety_b) ? (free_b - head_bytes - safety_b) : 0u;
        size_t all_layers_b = (size_t)e->n_layers * e->host_layer_bytes;
        if (avail_b >= all_layers_b || pc_is_confidential_compute()) {
            e->n_gpu_layers = e->n_layers;
            e->n_host_layers = 0;
            e->n_host_chunks = 0;
        } else {
            size_t ring_need = 2u * e->ring_chunk_cap;
            size_t min_all_nodown = (size_t)e->n_layers * no_down_layer_bytes + ring_need;
            if (avail_b < min_all_nodown) {
                free(head_jobs);
                if (err) snprintf(err, err_cap, "insufficient CUDA VRAM (%0.2f GiB free) for 52-layer Trunk + DMA ring",
                                  (double)free_b / (1024.0 * 1024.0 * 1024.0));
                gl_metal_close(e);
                return NULL;
            }
            size_t save_per_down = e->host_layer_bytes - no_down_layer_bytes;
            size_t need_save = (all_layers_b + ring_need > avail_b) ? ((all_layers_b + ring_need) - avail_b) : 0u;
            int k_down = (int)((need_save + save_per_down - 1u) / save_per_down);
            if (k_down < 1) k_down = 1;
            if (k_down > e->n_layers) k_down = e->n_layers;
            e->n_host_chunks = k_down;
            e->n_host_layers = (int)(((size_t)k_down * down_chunk_bytes + e->host_layer_bytes - 1u) / e->host_layer_bytes);
            e->n_gpu_layers = e->n_layers - e->n_host_layers;
        }

        for (int il = 0; il < e->n_layers; il++) e->host_slot_of[il] = -1;
        for (int ci = 0; ci < e->n_host_chunks; ci++) {
            int il_c = (((ci + 1) * e->n_layers) / e->n_host_chunks) - 1;
            e->host_slot_of[il_c] = ci;
            e->host_layer_il[ci] = il_c;
        }

        GlPackJob *tjobs = (GlPackJob *)calloc(16 + (size_t)e->n_layers * 16u, sizeof(GlPackJob));
        if (!tjobs) { free(head_jobs); gl_metal_close(e); return NULL; }
        memcpy(tjobs, head_jobs, (size_t)nj * sizeof(GlPackJob));
        free(head_jobs);

        for (int il = 0; il < e->n_layers; il++) {
            GlTrunkLayer *L = &e->layers[il];
            tjobs[nj].t = &L->attn_qkvg; tjobs[nj].repack_q4b = 1; tjobs[nj].n_srcs = 4;
            tjobs[nj].srcs[0] = &L->attn_q; tjobs[nj].srcs[1] = &L->attn_k;
            tjobs[nj].srcs[2] = &L->attn_v; tjobs[nj].srcs[3] = &L->attn_gate; nj++;
            ADD_JOB(tjobs, L->attn_output, 1);
            tjobs[nj].t = &L->ffn_13; tjobs[nj].repack_q4b = 1; tjobs[nj].n_srcs = 2;
            tjobs[nj].srcs[0] = &L->ffn_gate; tjobs[nj].srcs[1] = &L->ffn_up; nj++;
            if (e->host_slot_of[il] < 0) {
                ADD_JOB(tjobs, L->ffn_down, 1);
            }
        }

        size_t packed_trunk_bytes = 0;
        int prc = gl_pack_gguf_to_cuda(tjobs, nj, e->trunk_map, e->stream, &e->trunk_buf, &packed_trunk_bytes, err, err_cap);
        free(tjobs);
        if (prc != 0) { gl_metal_close(e); return NULL; }
        if (!use_host_lookup) e->tok_embd_base = e->trunk_buf;

        size_t host_packed_total = 0;
        if (e->n_host_chunks > 0) {
            if (pc_alloc(e->ring_chunk_cap, &e->layer_ring_buf[0]) != PC_OK ||
                pc_alloc(e->ring_chunk_cap, &e->layer_ring_buf[1]) != PC_OK) {
                if (err) snprintf(err, err_cap, "CUDA chunk ring alloc failed: %s", pc_log());
                gl_metal_close(e);
                return NULL;
            }
            host_packed_total = (size_t)e->n_host_chunks * down_chunk_bytes;
            void *hl = NULL;
            if (pc_host_alloc(host_packed_total, &hl) != PC_OK || !hl) {
                if (err) snprintf(err, err_cap, "CUDA pinned host down-proj alloc failed (%0.2f GiB): %s",
                                  (double)host_packed_total / (1024.0 * 1024.0 * 1024.0), pc_log());
                gl_metal_close(e);
                return NULL;
            }
            e->h_host_layers = (uint8_t *)hl;
            size_t cur_h_off = 0;
            for (int ci = 0; ci < e->n_host_chunks; ci++) {
                GlTrunkLayer *L = &e->layers[e->host_layer_il[ci]];
                GlPackJob cj; memset(&cj, 0, sizeof(cj));
                cj.t = &L->ffn_down; cj.repack_q4b = 1;
                int mu = 0;
                size_t cb = gl_layout_pack_jobs(&cj, 1, &mu);
                if (gl_exec_pack_jobs_to_mem(&cj, 1, mu, e->trunk_map, e->h_host_layers + cur_h_off) != 0) {
                    gl_metal_close(e); return NULL;
                }
                e->host_chunk_off[ci] = cur_h_off;
                e->host_chunk_bytes[ci] = cb;
                cur_h_off += cb;
            }
            (void)pc_record(e->ev_step_done, e->stream);
        }

        munmap(e->trunk_map, e->trunk_map_size);
        e->trunk_map = NULL;
        e->trunk_map_size = 0;
        e->trunk_file_size = packed_trunk_bytes + host_packed_total;
    }
#undef ADD_JOB

    {
        size_t free_b = 0, total_b = 0;
        size_t scratch_elems = 2u * H * D;
        if (e->dflash_ready && 5u * D * D > scratch_elems) scratch_elems = 5u * D * D;
        size_t scratch_bytes = scratch_elems * 2u;
        if (e->n_host_layers == 0 &&
            pc_memory(&free_b, &total_b) == PC_OK && free_b >= scratch_bytes + (512u * 1024u * 1024u)) {
            if (pc_alloc(scratch_bytes, &e->w_bf16_scratch_buf) == PC_OK) {
                e->w_bf16_scratch_elems = (int64_t)scratch_elems;
            }
        }
    }

    if (e->verbose) {
        static const char *const k_wm[4] = { "q4_k", "nvfp4", "fractional_q4", "bf16" };
        static const char *const k_kv[3] = { "bf16", "nvfp4", "fq4_gs32" };
        fprintf(stderr, "[glimmer-cuda] opened %s (wmode=%s, global_kv=%s, %.2f GiB, gpu_layers=%d/%d, dflash=%s k=%d, vision=%s, lora=%s, max_seq=%d, compile=%.2fs, cubin=%d, ptx_jit=%d, gpu=%s sm_%d%d)\n",
                cfg->model_path,
                k_wm[e->weight_mode & 3], k_kv[e->global_kv_mode % 3],
                (double)(e->trunk_file_size + e->df_file_size + e->lookup_bytes) / (1024.0 * 1024.0 * 1024.0),
                e->n_gpu_layers, e->n_layers,
                e->dflash_ready ? "ready" : "off", e->draft_k,
                e->vision_ready ? "ready" : "off", e->lora_ready ? "ready" : "off",
                e->max_seq, csec,
                pc_native_cubin_load_count(), pc_ptx_jit_fallback_count(),
                dev.name, dev.major, dev.minor);
    }
    return e;
}

void gl_metal_close(GlMetalEngine *e) {
    if (!e) return;
    if (e->stream) pc_sync_stream(e->stream);
    if (e->stream_dma) pc_sync_stream(e->stream_dma);

    if (e->vision_ptr) {
        gl_vision_close((GlVisionEncoder *)e->vision_ptr);
        free(e->vision_ptr);
        e->vision_ptr = NULL;
    }
    if (e->lora_ptr) {
        gl_lora_host_free((GlLoraHostPack *)e->lora_ptr);
        free(e->lora_ptr);
        e->lora_ptr = NULL;
    }

#define FREE_HOST(p) do { if (p) { pc_host_free(p); (p) = NULL; } } while (0)
    if (e->h_taps_pinned) {
        e->taps_f32_buf = 0;
        FREE_HOST(e->h_taps_pinned);
    }
    FREE_HOST(e->h_host_layers);
    FREE_HOST(e->h_lookup_pinned);
    FREE_HOST(e->h_logits);
    FREE_HOST(e->h_top_vals);
    FREE_HOST(e->h_top_ids);
    FREE_HOST(e->h_tok);
    FREE_HOST(e->h_df_qprobs);
    FREE_HOST(e->h_df_urand);
    FREE_HOST(e->h_df_top_ids);
#undef FREE_HOST

    /* Clear aliased pointers before freeing `work_buf`. */
    e->wo_buf = 0;
    e->w13_buf = 0;
    e->ffn_down_buf = 0;
    e->logits_buf = 0;

#define FREE_BUF(b) do { if (b) { pc_free(b); (b) = 0; } } while (0)
    for (int vi = 0; vi < e->vis_w_count; vi++) {
        FREE_BUF(e->vis_w_bufs[vi]);
        e->vis_w_keys[vi] = NULL;
        e->vis_w_sizes[vi] = 0;
    }
    e->vis_w_count = 0;
    FREE_BUF(e->lora_ax_buf);
    FREE_BUF(e->lora_buf);
    FREE_BUF(e->vis_emb_buf);
    FREE_BUF(e->vis_map_buf);
    FREE_BUF(e->act_fq4_sc_buf);
    FREE_BUF(e->act_fq4_sum_buf);
    FREE_BUF(e->act_fq4_i8_buf);
    FREE_BUF(e->act_nvfp4_sc_buf);
    FREE_BUF(e->act_nvfp4_buf);
    FREE_BUF(e->layer_ring_buf[1]);
    FREE_BUF(e->layer_ring_buf[0]);
    FREE_BUF(e->top_vals_buf);
    FREE_BUF(e->top_ids_buf);
    FREE_BUF(e->df_qprobs_buf);
    FREE_BUF(e->df_urand_buf);
    FREE_BUF(e->df_top_vals_buf);
    FREE_BUF(e->df_top_ids_buf);
    FREE_BUF(e->df_gate_buf);
    FREE_BUF(e->df_v_buf);
    FREE_BUF(e->df_k_buf);
    FREE_BUF(e->df_dyn_buf);
    FREE_BUF(e->df_h_buf);
    FREE_BUF(e->taps_f32_buf);
    FREE_BUF(e->part_ml_buf);
    FREE_BUF(e->part_out_buf);
    FREE_BUF(e->ffn_in_buf);
    FREE_BUF(e->attn_out_buf);
    FREE_BUF(e->q_buf);
    FREE_BUF(e->qkvg_buf);
    FREE_BUF(e->w_bf16_scratch_buf);
    FREE_BUF(e->act_bf16_buf);
    FREE_BUF(e->act_sum_buf);
    FREE_BUF(e->act_ds_buf);
    FREE_BUF(e->act_qs_buf);
    FREE_BUF(e->u_buf);
    FREE_BUF(e->h_buf);
    FREE_BUF(e->tok_buf);
    FREE_BUF(e->work_buf);
    FREE_BUF(e->v_df_buf);
    FREE_BUF(e->k_df_buf);
    FREE_BUF(e->v_glb_buf);
    FREE_BUF(e->k_glb_buf);
    FREE_BUF(e->v_swa_buf);
    FREE_BUF(e->k_swa_buf);
    FREE_BUF(e->df_buf);
    FREE_BUF(e->trunk_buf);
#undef FREE_BUF

    if (e->module) pc_unload(e->module);
    if (e->ev_step_done) pc_destroy_event(e->ev_step_done);
    if (e->ev_slot_free[1]) pc_destroy_event(e->ev_slot_free[1]);
    if (e->ev_slot_free[0]) pc_destroy_event(e->ev_slot_free[0]);
    if (e->ev_dma_ready[1]) pc_destroy_event(e->ev_dma_ready[1]);
    if (e->ev_dma_ready[0]) pc_destroy_event(e->ev_dma_ready[0]);
    if (e->ev_end) pc_destroy_event(e->ev_end);
    if (e->ev_start) pc_destroy_event(e->ev_start);
    if (e->stream_dma) pc_destroy_stream(e->stream_dma);
    if (e->stream) pc_destroy_stream(e->stream);

    if (e->df_map && e->df_map_size) munmap(e->df_map, e->df_map_size);
    if (e->trunk_map && e->trunk_map_size) munmap(e->trunk_map, e->trunk_map_size);

    if (e->tok.tokens) {
        for (int64_t i = 0; i < e->tok.n_tokens; i++) free(e->tok.tokens[i].text);
        free(e->tok.tokens);
    }
    free(e->tok.tok_map);
    free(e->tok.merge_map);
    free(e->tok.special_ids);
    free(e);
}

void gl_metal_info(const GlMetalEngine *e, GlMetalInfo *out) {
    if (!e || !out) return;
    memset(out, 0, sizeof(*out));
    out->dim = e->dim;
    out->hidden_dim = e->hidden_dim;
    out->n_layers = e->n_layers;
    out->n_swa_layers = e->n_swa_layers;
    out->n_global_layers = e->n_global_layers;
    out->n_heads = e->n_heads;
    out->n_kv_heads = e->n_kv_heads;
    out->head_dim = e->head_dim;
    out->vocab_size = e->vocab_size;
    out->swa_window = e->swa_window;
    out->max_seq = e->max_seq;
    out->pos = e->pos;
    out->dflash_ready = e->dflash_ready;
    out->draft_k = e->draft_k;
    out->vision_ready = e->vision_ready;
    out->lora_ready = e->lora_ready;
    out->weight_mode = e->weight_mode;
    out->global_kv_mode = e->global_kv_mode;
    out->weights_bytes = (int64_t)(e->trunk_file_size + e->df_file_size);
    out->state_bytes = (int64_t)(2u * (e->swa_kv_bytes + e->glb_kv_bytes + e->df_kv_bytes));
}

void gl_metal_reset(GlMetalEngine *e) {
    if (!e) return;
    e->pos = 0;
    e->dflash_pos = 0;
    e->pending_inject_pos0 = 0;
    e->pending_inject_n = 0;
    e->last_spec_accepted = 0;
    e->logits_row = 0;
    e->h_logits_synced_rows = 0;
    e->gpu_argmax_valid = 0;
}

int gl_metal_pos(const GlMetalEngine *e) {
    return e ? e->pos : 0;
}

void gl_metal_set_layer_probe(GlMetalEngine *e, GlLayerProbeCb cb, void *user_ctx) {
    if (!e) return;
    e->probe_cb = cb;
    e->probe_ctx = user_ctx;
}

void gl_metal_set_vision_progress_cb(GlMetalEngine *e, GlVisionProgressCb cb, void *user_ctx) {
    if (!e) return;
    e->vis_progress_cb = cb;
    e->vis_progress_ctx = user_ctx;
}

void gl_metal_rewind_within_swa(GlMetalEngine *e, int new_pos) {
    if (!e || new_pos < 0 || new_pos > e->pos) return;
    int safe_rewind = e->swa_cap - e->swa_window;
    if (safe_rewind < 0) safe_rewind = 0;
    if (e->pos - new_pos > safe_rewind) {
        gl_metal_reset(e);
        return;
    }
    e->pos = new_pos;
    if (e->dflash_pos > new_pos) e->dflash_pos = new_pos;
    if (e->pending_inject_n > 0) {
        if (new_pos <= e->pending_inject_pos0) e->pending_inject_n = 0;
        else if (e->pending_inject_pos0 + e->pending_inject_n > new_pos)
            e->pending_inject_n = new_pos - e->pending_inject_pos0;
    }
    e->last_spec_accepted = 0;
}

GlStateSnap *gl_metal_snap_save(GlMetalEngine *e) {
    if (!e) return NULL;
    char err[256] = {0};
    if (gl_flush_pending_inject(e, NULL, err, sizeof(err)) != 0) return NULL;
    GlStateSnap *s = (GlStateSnap *)calloc(1, sizeof(GlStateSnap));
    if (!s) return NULL;
    s->pos = e->pos;
    s->dflash_pos = e->dflash_pos;
    s->n_global_layers = e->n_global_layers;
    s->swa_bytes = e->swa_kv_bytes;
    s->df_bytes = e->df_kv_bytes;
    size_t glb_u16 = (size_t)(e->n_kv_heads * gl_glb_u16_per_head(e));
    size_t glb_stride = (size_t)e->max_seq * glb_u16 * 2u;
    s->glb_row_bytes = (size_t)e->pos * glb_u16 * 2u;

    s->k_swa = (uint8_t *)malloc(s->swa_bytes);
    s->v_swa = (uint8_t *)malloc(s->swa_bytes);
    if (!s->k_swa || !s->v_swa ||
        gl_download_staged(s->k_swa, e->k_swa_buf, s->swa_bytes, e->stream) != 0 ||
        gl_download_staged(s->v_swa, e->v_swa_buf, s->swa_bytes, e->stream) != 0) {
        gl_metal_snap_free(s);
        return NULL;
    }

    if (s->glb_row_bytes > 0 && s->n_global_layers > 0) {
        size_t tot_glb = (size_t)s->n_global_layers * s->glb_row_bytes;
        s->k_glb = (uint8_t *)malloc(tot_glb);
        s->v_glb = (uint8_t *)malloc(tot_glb);
        if (!s->k_glb || !s->v_glb) { gl_metal_snap_free(s); return NULL; }
        for (int g = 0; g < s->n_global_layers; g++) {
            if (gl_download_staged(s->k_glb + (size_t)g * s->glb_row_bytes,
                                   e->k_glb_buf + (PcBuffer)((size_t)g * glb_stride),
                                   s->glb_row_bytes, e->stream) != 0 ||
                gl_download_staged(s->v_glb + (size_t)g * s->glb_row_bytes,
                                   e->v_glb_buf + (PcBuffer)((size_t)g * glb_stride),
                                   s->glb_row_bytes, e->stream) != 0) {
                gl_metal_snap_free(s);
                return NULL;
            }
        }
    }

    if (s->df_bytes > 0) {
        s->k_df = (uint8_t *)malloc(s->df_bytes);
        s->v_df = (uint8_t *)malloc(s->df_bytes);
        if (!s->k_df || !s->v_df ||
            gl_download_staged(s->k_df, e->k_df_buf, s->df_bytes, e->stream) != 0 ||
            gl_download_staged(s->v_df, e->v_df_buf, s->df_bytes, e->stream) != 0) {
            gl_metal_snap_free(s);
            return NULL;
        }
    }
    return s;
}

int gl_metal_snap_restore(GlMetalEngine *e, const GlStateSnap *s) {
    if (!e || !s || s->swa_bytes != e->swa_kv_bytes || s->df_bytes != e->df_kv_bytes ||
        s->n_global_layers != e->n_global_layers || s->pos > e->max_seq) return -1;
    if (gl_upload_staged(e->k_swa_buf, s->k_swa, s->swa_bytes, e->stream) != 0 ||
        gl_upload_staged(e->v_swa_buf, s->v_swa, s->swa_bytes, e->stream) != 0) return -1;
    if (s->glb_row_bytes > 0 && s->k_glb && s->v_glb) {
        size_t glb_u16 = (size_t)(e->n_kv_heads * gl_glb_u16_per_head(e));
        size_t glb_stride = (size_t)e->max_seq * glb_u16 * 2u;
        for (int g = 0; g < s->n_global_layers; g++) {
            if (gl_upload_staged(e->k_glb_buf + (PcBuffer)((size_t)g * glb_stride),
                                 s->k_glb + (size_t)g * s->glb_row_bytes,
                                 s->glb_row_bytes, e->stream) != 0 ||
                gl_upload_staged(e->v_glb_buf + (PcBuffer)((size_t)g * glb_stride),
                                 s->v_glb + (size_t)g * s->glb_row_bytes,
                                 s->glb_row_bytes, e->stream) != 0) return -1;
        }
    }
    if (s->df_bytes > 0 && s->k_df && s->v_df) {
        if (gl_upload_staged(e->k_df_buf, s->k_df, s->df_bytes, e->stream) != 0 ||
            gl_upload_staged(e->v_df_buf, s->v_df, s->df_bytes, e->stream) != 0) return -1;
    }
    e->pos = s->pos;
    e->dflash_pos = s->dflash_pos;
    e->pending_inject_n = 0;
    e->last_spec_accepted = 0;
    e->logits_row = 0;
    e->h_logits_synced_rows = 0;
    e->gpu_argmax_valid = 0;
    return 0;
}

void gl_metal_snap_free(GlStateSnap *s) {
    if (!s) return;
    free(s->k_swa);
    free(s->v_swa);
    free(s->k_glb);
    free(s->v_glb);
    free(s->k_df);
    free(s->v_df);
    free(s);
}

int gl_metal_forward_vision_cb(GlMetalEngine *e, const uint32_t *toks, int n_tok,
                               const int32_t *vis_pos_map, const float *vis_embeds_f32,
                               int n_vis_toks, int want_logits,
                               GlProgressCb cb, void *cb_ctx,
                               double *gpu_sec_out, char *err, size_t err_cap) {
    if (!e || !toks || n_tok <= 0) {
        if (err) snprintf(err, err_cap, "gl_metal_forward: invalid arguments");
        return -1;
    }
    if (e->pos + n_tok > e->max_seq) {
        if (err) snprintf(err, err_cap, "gl_metal_forward: pos %d + %d exceeds max_seq %d", e->pos, n_tok, e->max_seq);
        return -1;
    }
    if (gl_flush_pending_inject(e, gpu_sec_out, err, err_cap) != 0) return -1;

    int end_pos = e->pos + n_tok;
    int df_min_pos = (end_pos > e->swa_window + 64) ? ((end_pos - e->swa_window) & ~63) : 0;
    int32_t *chunk_vmap = NULL;
    if (vis_pos_map && vis_embeds_f32 && n_vis_toks > 0) {
        chunk_vmap = (int32_t *)malloc((size_t)e->prefill_chunk * sizeof(int32_t));
        if (!chunk_vmap) return -1;
    }

    int done = 0;
    while (done < n_tok) {
        int c_pos0 = e->pos;
        int rem = n_tok - done;
        int chunk = rem;
        int use_super = 0;
        if (!chunk_vmap && !e->lora_ready && e->n_host_chunks > 0 && e->super_prefill_chunk > e->prefill_chunk) {
            int max_no_df = (!e->dflash_ready) ? rem : ((c_pos0 < df_min_pos) ? (df_min_pos - c_pos0) : 0);
            int max_no_lg = want_logits ? (rem - 1) : rem;
            int sup_lim = max_no_df < max_no_lg ? max_no_df : max_no_lg;
            if (sup_lim > e->prefill_chunk) {
                chunk = sup_lim > e->super_prefill_chunk ? e->super_prefill_chunk : sup_lim;
                chunk = (chunk / e->prefill_chunk) * e->prefill_chunk;
                if (chunk > e->prefill_chunk) use_super = 1;
            }
        }
        if (!use_super && chunk > e->prefill_chunk) chunk = e->prefill_chunk;
        int is_last = (done + chunk == n_tok);
        int c_end = c_pos0 + chunk;
        int need_df = e->dflash_ready && (c_end > df_min_pos);

        int has_vis_chunk = 0;
        int n_vis_chunk = 0;
        int v_min = 0x7fffffff, v_max = -1;
        if (chunk_vmap) {
            for (int i = 0; i < chunk; i++) {
                int32_t vi = vis_pos_map[done + i];
                if (vi >= 0 && vi < n_vis_toks) {
                    if (vi < v_min) v_min = vi;
                    if (vi > v_max) v_max = vi;
                }
            }
            if (v_max >= v_min) {
                has_vis_chunk = 1;
                n_vis_chunk = v_max - v_min + 1;
                for (int i = 0; i < chunk; i++) {
                    int32_t vi = vis_pos_map[done + i];
                    chunk_vmap[i] = (vi >= v_min && vi <= v_max) ? (vi - v_min) : -1;
                }
                if (n_vis_chunk > e->vis_emb_cap_toks) {
                    if (e->vis_emb_buf) { pc_free(e->vis_emb_buf); e->vis_emb_buf = 0; }
                    int new_cap = n_vis_chunk < 512 ? 512 : n_vis_chunk;
                    if (pc_alloc((size_t)new_cap * (size_t)e->dim * sizeof(float), &e->vis_emb_buf) != PC_OK) {
                        free(chunk_vmap);
                        if (err) snprintf(err, err_cap, "CUDA vis_emb_buf alloc failed: %s", pc_log());
                        return -1;
                    }
                    e->vis_emb_cap_toks = new_cap;
                }
            }
        }

        memcpy(e->h_tok, toks + done, (size_t)chunk * sizeof(uint32_t));
        double t0 = pc_seconds();
        if (pc_upload(e->tok_buf, e->h_tok, (size_t)chunk * sizeof(uint32_t), e->stream) != PC_OK) {
            free(chunk_vmap);
            if (err) snprintf(err, err_cap, "CUDA tok upload failed: %s", pc_log());
            return -1;
        }
        if (has_vis_chunk) {
            if (gl_upload_staged(e->vis_map_buf, chunk_vmap, (size_t)chunk * sizeof(int32_t), e->stream) != 0 ||
                gl_upload_staged(e->vis_emb_buf, vis_embeds_f32 + (size_t)v_min * (size_t)e->dim,
                                 (size_t)n_vis_chunk * (size_t)e->dim * sizeof(float), e->stream) != 0) {
                free(chunk_vmap);
                if (err) snprintf(err, err_cap, "CUDA vision embedding upload failed: %s", pc_log());
                return -1;
            }
        }

        int lmode = (is_last && want_logits) ? 1 : 0;
        if (use_super) {
            if (gl_encode_trunk_super(e, c_pos0, chunk) != PC_OK) {
                free(chunk_vmap);
                if (err) snprintf(err, err_cap, "CUDA trunk super-prefill failed: %s", pc_log());
                return -1;
            }
        } else {
            if (gl_encode_trunk_ex(e, c_pos0, chunk, has_vis_chunk, n_vis_chunk, need_df, 0, lmode, lmode ? -128 : 0) != PC_OK) {
                free(chunk_vmap);
                if (err) snprintf(err, err_cap, "CUDA trunk encode failed: %s", pc_log());
                return -1;
            }
        }
        if (need_df) {
            int skip = (c_pos0 < df_min_pos) ? (df_min_pos - c_pos0) : 0;
            if (gl_encode_dflash_inject(e, c_pos0 + skip, skip, chunk - skip) != PC_OK) {
                free(chunk_vmap);
                if (err) snprintf(err, err_cap, "CUDA dflash prefill inject failed: %s", pc_log());
                return -1;
            }
        }
        if (lmode) {
            if (pc_download(e->h_top_ids, e->top_ids_buf, 128u * sizeof(uint32_t), e->stream) != PC_OK ||
                pc_download(e->h_top_vals, e->top_vals_buf, 128u * sizeof(float), e->stream) != PC_OK) {
                free(chunk_vmap);
                if (err) snprintf(err, err_cap, "CUDA forward topk download failed: %s", pc_log());
                return -1;
            }
        }
        if (pc_sync_stream(e->stream) != PC_OK) {
            free(chunk_vmap);
            if (err) snprintf(err, err_cap, "CUDA forward sync failed: %s", pc_log());
            return -1;
        }
        if (gpu_sec_out) *gpu_sec_out += (pc_seconds() - t0);

        e->pos += chunk;
        if (need_df) e->dflash_pos = e->pos;
        done += chunk;
        if (cb && cb(done, n_tok, cb_ctx) != 0) {
            free(chunk_vmap);
            return -2;
        }
    }

    free(chunk_vmap);
    e->logits_row = 0;
    e->h_logits_synced_rows = 0;
    e->gpu_argmax_valid = want_logits ? 1 : 0;
    e->gpu_topk_n = want_logits ? 128 : 0;
    e->last_spec_accepted = -1;
    return 0;
}

int gl_metal_forward_cb(GlMetalEngine *e, const uint32_t *toks, int n_tok,
                        int want_logits, GlProgressCb cb, void *cb_ctx,
                        double *gpu_sec_out, char *err, size_t err_cap) {
    return gl_metal_forward_vision_cb(e, toks, n_tok, NULL, NULL, 0, want_logits, cb, cb_ctx, gpu_sec_out, err, err_cap);
}

typedef struct {
    GlMetalEngine *eng;
    PcBuffer       w_bf16_buf;
    size_t         w_cap_bytes;
    PcBuffer       x_f32_buf;
    PcBuffer       x_bf16_buf;
    size_t         x_cap_elems;
    PcBuffer       y_f32_buf;
    size_t         y_cap_elems;
} GlCudaVisGemmCtx;

static void gl_cuda_vis_ctx_free(GlCudaVisGemmCtx *vc) {
    if (!vc) return;
    if (vc->w_bf16_buf) pc_free(vc->w_bf16_buf);
    if (vc->x_f32_buf)  pc_free(vc->x_f32_buf);
    if (vc->x_bf16_buf) pc_free(vc->x_bf16_buf);
    if (vc->y_f32_buf)  pc_free(vc->y_f32_buf);
    memset(vc, 0, sizeof(*vc));
}

static int gl_vis_cuda_gemm_cb(void *backend_ctx, const void *w_key, int rows, int cols, int n_tok,
                               const uint16_t *w_bf16_host, const float *x_f32, float *out_f32) {
    GlCudaVisGemmCtx *vc = (GlCudaVisGemmCtx *)backend_ctx;
    if (!vc || !vc->eng || (cols & 31) != 0) return -1;
    GlMetalEngine *e = vc->eng;
    size_t w_bytes = (size_t)rows * (size_t)cols * sizeof(uint16_t);
    size_t x_elems = (size_t)n_tok * (size_t)cols;
    size_t y_elems = (size_t)n_tok * (size_t)rows;
    PcBuffer w_dev = 0;
    if (e->vis_w_cache_ok && w_key) {
        for (int vi = 0; vi < e->vis_w_count; vi++) {
            if (e->vis_w_keys[vi] == w_key && e->vis_w_sizes[vi] == w_bytes) {
                w_dev = e->vis_w_bufs[vi];
                break;
            }
        }
        if (!w_dev && !w_bf16_host) return -1;
        if (!w_dev && w_bf16_host && e->vis_w_count < 512) {
            PcBuffer nb = 0;
            if (pc_alloc(w_bytes, &nb) == PC_OK && gl_upload_staged(nb, w_bf16_host, w_bytes, e->stream) == 0) {
                e->vis_w_keys[e->vis_w_count] = w_key;
                e->vis_w_sizes[e->vis_w_count] = w_bytes;
                e->vis_w_bufs[e->vis_w_count] = nb;
                e->vis_w_count++;
                w_dev = nb;
            } else {
                if (nb) pc_free(nb);
                e->vis_w_cache_ok = 0;
            }
        }
    }
    if (!w_dev) {
        if (!w_bf16_host) return -1;
        if (w_bytes > vc->w_cap_bytes) {
            if (vc->w_bf16_buf) { pc_free(vc->w_bf16_buf); vc->w_bf16_buf = 0; }
            if (pc_alloc(w_bytes, &vc->w_bf16_buf) != PC_OK) return -1;
            vc->w_cap_bytes = w_bytes;
        }
        if (gl_upload_staged(vc->w_bf16_buf, w_bf16_host, w_bytes, e->stream) != 0) return -1;
        w_dev = vc->w_bf16_buf;
    }
    if (x_elems > vc->x_cap_elems) {
        if (vc->x_f32_buf)  { pc_free(vc->x_f32_buf);  vc->x_f32_buf = 0; }
        if (vc->x_bf16_buf) { pc_free(vc->x_bf16_buf); vc->x_bf16_buf = 0; }
        if (pc_alloc(x_elems * sizeof(float), &vc->x_f32_buf) != PC_OK ||
            pc_alloc(x_elems * sizeof(uint16_t), &vc->x_bf16_buf) != PC_OK) return -1;
        vc->x_cap_elems = x_elems;
    }
    if (y_elems > vc->y_cap_elems) {
        if (vc->y_f32_buf) { pc_free(vc->y_f32_buf); vc->y_f32_buf = 0; }
        if (pc_alloc(y_elems * sizeof(float), &vc->y_f32_buf) != PC_OK) return -1;
        vc->y_cap_elems = y_elems;
    }
    if (gl_upload_staged(vc->x_f32_buf, x_f32, x_elems * sizeof(float), e->stream) != 0) return -1;

    int n_pairs = (int)(x_elems >> 1);
    PcArg a_pk[3] = {
        arg_i(n_pairs),
        arg_v(vc->x_f32_buf, 0, (int64_t)x_elems),
        arg_v(vc->x_bf16_buf, 0, n_pairs)
    };
    if (pc_launch_groups(e->kernels[K_PACK_F32_BF16], (n_pairs + 255) / 256, 256, a_pk, 3, e->stream) != PC_OK) return -1;

    int r_tiles = (rows + 63) / 64;
    int t_tiles = (n_tok + 63) / 64;
    PcArg a_mm[6] = {
        arg_i(rows), arg_i(cols), arg_i(n_tok),
        arg_v(w_dev, 0, (int64_t)(w_bytes / 4u)),
        arg_v(vc->x_bf16_buf, 0, n_pairs),
        arg_v(vc->y_f32_buf, 0, (int64_t)y_elems)
    };
    if (pc_launch_groups(e->kernels[K_MMA_BF16_64X64], (int64_t)r_tiles * t_tiles, 256, a_mm, 6, e->stream) != PC_OK) return -1;
    if (gl_download_staged(out_f32, vc->y_f32_buf, y_elems * sizeof(float), e->stream) != 0) return -1;
    if (e->vis_progress_cb) e->vis_progress_cb(e->vis_progress_ctx);
    return 0;
}

int gl_metal_encode_image_uri(GlMetalEngine *e, const char *uri, size_t uri_len,
                              float **out_embeds_f32, int *out_n_tokens,
                              char *err, size_t err_cap) {
    if (!e || !e->vision_ready || !e->vision_ptr) {
        if (err) snprintf(err, err_cap, "ViT-G/14 vision encoder is not loaded (pass --mmproj)");
        return -1;
    }
    PsImageRGB img = { NULL, 0, 0 };
    if (ps_image_decode_data_uri_rgb(uri, uri_len, 4096, &img, err, err_cap) != 0 || !img.rgb) return -1;
    GlCudaVisGemmCtx vc;
    memset(&vc, 0, sizeof(vc));
    vc.eng = e;
    int rc = gl_vision_encode_pair((const GlVisionEncoder *)e->vision_ptr, &img, NULL, 0,
                                   gl_vis_cuda_gemm_cb, &vc, out_embeds_f32, out_n_tokens, err, err_cap);
    gl_cuda_vis_ctx_free(&vc);
    ps_image_rgb_free(&img);
    return rc;
}

int gl_metal_encode_video_uri(GlMetalEngine *e, const char *uri, size_t uri_len,
                              float **out_embeds_f32, int *out_n_groups, int *out_toks_per_group,
                              double *out_group_times_sec, int max_groups,
                              char *err, size_t err_cap) {
    if (!e || !e->vision_ready || !e->vision_ptr) {
        if (err) snprintf(err, err_cap, "ViT-G/14 vision encoder is not loaded (pass --mmproj)");
        return -1;
    }
    PsImageRGB *frames = NULL;
    int n_frames = 0;
    double fps = 2.0;
    if (gl_vis_decode_video_uri(uri, uri_len, &frames, &n_frames, &fps, err, err_cap) != 0 || n_frames <= 0) return -1;
    if (fps <= 0.0) fps = 2.0;

    int stride = (int)lround(fps / 2.0);
    if (stride < 1) stride = 1;
    int samp_idx[64];
    int n_samp = 0;
    for (int fi = 0; fi < n_frames && n_samp < 64; fi += stride) samp_idx[n_samp++] = fi;
    int n_grp = (n_samp + 1) / 2;
    if (max_groups > 0 && n_grp > max_groups) n_grp = max_groups;

    GlCudaVisGemmCtx vc;
    memset(&vc, 0, sizeof(vc));
    vc.eng = e;
    float *all_emb = NULL;
    int toks_per_grp = 0;
    for (int g = 0; g < n_grp; g++) {
        int i0 = samp_idx[g * 2];
        int i1 = (g * 2 + 1 < n_samp) ? samp_idx[g * 2 + 1] : i0;
        float *g_emb = NULL;
        int g_nt = 0;
        if (gl_vision_encode_pair((const GlVisionEncoder *)e->vision_ptr, &frames[i0], &frames[i1], 1,
                                  gl_vis_cuda_gemm_cb, &vc, &g_emb, &g_nt, err, err_cap) != 0) {
            free(all_emb);
            gl_cuda_vis_ctx_free(&vc);
            for (int f = 0; f < n_frames; f++) ps_image_rgb_free(&frames[f]);
            free(frames);
            return -1;
        }
        if (g == 0) {
            toks_per_grp = g_nt;
            all_emb = (float *)malloc((size_t)n_grp * (size_t)toks_per_grp * (size_t)e->dim * sizeof(float));
        }
        memcpy(all_emb + (size_t)g * (size_t)toks_per_grp * (size_t)e->dim,
               g_emb, (size_t)toks_per_grp * (size_t)e->dim * sizeof(float));
        if (out_group_times_sec) out_group_times_sec[g] = (double)i0 / fps;
        free(g_emb);
    }
    gl_cuda_vis_ctx_free(&vc);
    for (int f = 0; f < n_frames; f++) ps_image_rgb_free(&frames[f]);
    free(frames);
    *out_embeds_f32 = all_emb;
    *out_n_groups = n_grp;
    *out_toks_per_group = toks_per_grp;
    return 0;
}

int gl_metal_forward(GlMetalEngine *e, const uint32_t *toks, int n_tok,
                     int want_logits, double *gpu_sec_out, char *err, size_t err_cap) {
    return gl_metal_forward_cb(e, toks, n_tok, want_logits, NULL, NULL, gpu_sec_out, err, err_cap);
}

const float *gl_metal_logits(const GlMetalEngine *e) {
    if (!e || !e->h_logits) return NULL;
    if (e->h_logits_synced_rows <= e->logits_row && e->logits_buf) {
        GlMetalEngine *me = (GlMetalEngine *)e;
        size_t row_bytes = (size_t)e->vocab_size * sizeof(float);
        int64_t off_elems = (int64_t)e->logits_row * e->vocab_size;
        PcArg a_lg[8] = {
            arg_i(e->vocab_size), arg_i(1), arg_i(1 /* write_logits */),
            arg_f(e->logit_scale), arg_f(e->logit_softcap),
            arg_v(e->logits_buf, off_elems * 4, e->vocab_size),
            arg_v(e->top_ids_buf, (int64_t)e->logits_row * 64, 16),
            arg_v(e->top_vals_buf, (int64_t)e->logits_row * 64, 16)
        };
        if (pc_launch_groups(e->kernels[K_LOGITS_SOFTCAP_TOPK], 1, 256, a_lg, 8, e->stream) == PC_OK &&
            pc_download(me->h_logits + off_elems, e->logits_buf + (PcBuffer)(off_elems * 4), row_bytes, e->stream) == PC_OK) {
            pc_sync_stream(e->stream);
            me->h_logits_synced_rows = e->logits_row + 1;
        }
    }
    return e->h_logits + (size_t)e->logits_row * (size_t)e->vocab_size;
}

/* ---- Sampling & Lossless Speculative Rejection ---- */
static inline double gl_rng_u01(uint64_t *state) {
    uint64_t x = *state ? *state : 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    uint64_t r = x * 0x2545F4914F6CDD1DULL;
    return (double)(r >> 11) * (1.0 / 9007199254740992.0);
}

typedef struct {
    uint32_t id;
    float    logit;
    float    prob;
} GlCand;

static int gl_build_filtered_dist(const float *logits, int vocab_size,
                                  float temperature, int top_k, float top_p, float min_p,
                                  GlCand *cands, int max_cands) {
    int K = (top_k > 0 && top_k < max_cands) ? top_k : 64;
    if (K > max_cands) K = max_cands;

    int count = 0;
    float floor_v = -1e38f;
    for (int v = 0; v < vocab_size; v++) {
        float lv = logits[v];
        if (count == K && lv <= floor_v) continue;
        int ins = count < K ? count++ : (K - 1);
        while (ins > 0 && lv > cands[ins - 1].logit) {
            cands[ins] = cands[ins - 1];
            ins--;
        }
        cands[ins].id = (uint32_t)v;
        cands[ins].logit = lv;
        cands[ins].prob = 0.0f;
        floor_v = cands[count - 1].logit;
    }
    if (count == 0) return 0;

    float inv_t = 1.0f / (temperature > 1e-5f ? temperature : 1e-5f);
    float max_l = cands[0].logit;
    float sum = 0.0f;
    for (int i = 0; i < count; i++) {
        float p = expf((cands[i].logit - max_l) * inv_t);
        cands[i].prob = p;
        sum += p;
    }
    float inv_s = sum > 0.0f ? (1.0f / sum) : 1.0f;
    for (int i = 0; i < count; i++) cands[i].prob *= inv_s;

    int keep = count;
    if (min_p > 0.0f) {
        float thresh = cands[0].prob * min_p;
        for (int i = 1; i < keep; i++) {
            if (cands[i].prob < thresh) { keep = i; break; }
        }
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        for (int i = 0; i < keep; i++) {
            cum += cands[i].prob;
            if (cum >= top_p) { keep = i + 1; break; }
        }
    }
    float rsum = 0.0f;
    for (int i = 0; i < keep; i++) rsum += cands[i].prob;
    float rinv = rsum > 0.0f ? (1.0f / rsum) : 1.0f;
    for (int i = 0; i < keep; i++) cands[i].prob *= rinv;
    return keep;
}

static int gl_build_filtered_dist_topk(const uint32_t *top_ids, const float *top_vals, int avail_k,
                                       float temperature, int top_k, float top_p, float min_p,
                                       GlCand *cands, int max_cands) {
    int K = (top_k > 0 && top_k < max_cands) ? top_k : 64;
    if (K > max_cands) K = max_cands;
    if (K > avail_k) K = avail_k;
    int count = 0;
    for (int i = 0; i < K; i++) {
        if (top_vals[i] <= -1e29f) break;
        cands[count].id = top_ids[i];
        cands[count].logit = top_vals[i];
        cands[count].prob = 0.0f;
        count++;
    }
    if (count == 0) return 0;

    float inv_t = 1.0f / (temperature > 1e-5f ? temperature : 1e-5f);
    float max_l = cands[0].logit;
    float sum = 0.0f;
    for (int i = 0; i < count; i++) {
        float p = expf((cands[i].logit - max_l) * inv_t);
        cands[i].prob = p;
        sum += p;
    }
    float inv_s = sum > 0.0f ? (1.0f / sum) : 1.0f;
    for (int i = 0; i < count; i++) cands[i].prob *= inv_s;

    int keep = count;
    if (min_p > 0.0f) {
        float thresh = cands[0].prob * min_p;
        for (int i = 1; i < keep; i++) {
            if (cands[i].prob < thresh) { keep = i; break; }
        }
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        for (int i = 0; i < keep; i++) {
            cum += cands[i].prob;
            if (cum >= top_p) { keep = i + 1; break; }
        }
    }
    float rsum = 0.0f;
    for (int i = 0; i < keep; i++) rsum += cands[i].prob;
    float rinv = rsum > 0.0f ? (1.0f / rsum) : 1.0f;
    for (int i = 0; i < keep; i++) cands[i].prob *= rinv;
    return keep;
}

uint32_t gl_metal_sample(const GlMetalEngine *e, float temperature, int top_k,
                         float top_p, float min_p, uint64_t *rng_state) {
    if (!e) return 0;
    int t_stride = (e->gpu_topk_n > 16) ? 128 : 16;
    if (temperature <= 0.0f && e->gpu_argmax_valid) {
        return e->h_top_ids[e->logits_row * t_stride];
    }
    GlCand cands[128];
    int n = 0;
    int req_k = (top_k > 0 && top_k < 128) ? top_k : 64;
    if (temperature > 0.0f && e->gpu_topk_n >= req_k) {
        n = gl_build_filtered_dist_topk(e->h_top_ids + e->logits_row * 128,
                                        e->h_top_vals + e->logits_row * 128,
                                        e->gpu_topk_n, temperature, top_k, top_p, min_p, cands, 128);
    } else {
        const float *logits = gl_metal_logits(e);
        if (temperature <= 0.0f) {
            uint32_t best_i = 0;
            float best_v = logits[0];
            for (int v = 1; v < e->vocab_size; v++) {
                if (logits[v] > best_v) { best_v = logits[v]; best_i = (uint32_t)v; }
            }
            return best_i;
        }
        n = gl_build_filtered_dist(logits, e->vocab_size, temperature, top_k, top_p, min_p, cands, 128);
    }
    if (n <= 0) return 0;
    uint64_t local_rng = 0x123456789abcdef0ULL;
    double u = gl_rng_u01(rng_state ? rng_state : &local_rng);
    for (int i = 0; i < n; i++) {
        u -= (double)cands[i].prob;
        if (u <= 0.0) return cands[i].id;
    }
    return cands[0].id;
}

int gl_metal_step_spec(GlMetalEngine *e, uint32_t in_tok, int max_new_toks,
                       float temperature, int top_k, float top_p, float min_p,
                       uint64_t *rng_state, uint32_t *out_toks, int *accepted_out,
                       double *gpu_sec_out, char *err, size_t err_cap) {
    if (!e || !out_toks || max_new_toks <= 0) return -1;
    if (accepted_out) *accepted_out = 0;
    if (gpu_sec_out) *gpu_sec_out = 0.0;

    int max_room = e->max_seq - e->pos - 1;
    if (max_room < 0) {
        if (err) snprintf(err, err_cap, "context window full (%d)", e->max_seq);
        return -1;
    }

    int K = (e->dflash_ready && e->draft_k > 0) ? e->draft_k : 0;
    if (K > 15) K = 15;
    if (K > max_new_toks - 1) K = max_new_toks - 1;
    if (K > max_room) K = max_room;
    if (K < 0) K = 0;

    if (K == 0) {
        double gs = 0.0;
        if (gl_metal_forward(e, &in_tok, 1, 1, &gs, err, err_cap) != 0) return -1;
        if (gpu_sec_out) *gpu_sec_out = gs;
        out_toks[0] = gl_metal_sample(e, temperature, top_k, top_p, min_p, rng_state);
        e->last_spec_accepted = 0;
        return 1;
    }

    int B = 1 + K;
    int df_B = (e->df_block_size > B && e->pos + e->df_block_size <= e->max_seq) ? e->df_block_size : B;
    int D = e->dim;
    int H = e->hidden_dim;
    int QH = e->n_heads;
    int DF_KVH = e->df_n_kv_heads;
    int q_dim = QH * 128;
    int df_kv_dim = DF_KVH * 128;
    int64_t df_layer_bytes = (int64_t)e->swa_cap * df_kv_dim * 2;
    int greedy = (temperature <= 0.0f) ? 1 : 0;

    double t0 = pc_seconds();

    if (gl_kick_host_layer_prefetch(e) != PC_OK) goto fail_spec;
    if (e->pending_inject_n > 0) {
        if (gl_encode_dflash_inject(e, e->pending_inject_pos0, 0, e->pending_inject_n) != PC_OK) goto fail_spec;
    }

    e->h_tok[0] = in_tok;
    for (int i = 1; i < df_B; i++) e->h_tok[i] = (uint32_t)e->df_mask_tok;
    if (pc_upload(e->tok_buf, e->h_tok, (size_t)df_B * sizeof(uint32_t), e->stream) != PC_OK) goto fail_spec;

    if (!greedy) {
        uint64_t local_rng = 0xfeedfacecafebeefULL;
        uint64_t *rp = rng_state ? rng_state : &local_rng;
        for (int i = 0; i < K; i++) e->h_df_urand[i] = (float)gl_rng_u01(rp);
        if (pc_upload(e->df_urand_buf, e->h_df_urand, (size_t)K * sizeof(float), e->stream) != PC_OK) goto fail_spec;
    }

    {
        if (gl_launch_embed_cuda(e, df_B, 0 /* apply_rms=0 on DFlash-2 */, e->df_h_buf) != PC_OK) goto fail_spec;

        int conv_items = (df_B * D + 255) / 256;
        int conv_pairs = (df_B * D) >> 1;
        int df_qkv_dim = q_dim + 2 * df_kv_dim;
        int w13_dim = 2 * H;
        int64_t df_qk_groups = ((int64_t)df_B * (QH + DF_KVH) + 3) / 4;
        int df_halves = (df_B + 7) / 8;
        int df_is_fq4 = (e->df_layers[0].attn_qkv.type == GL_DTYPE_FQ4) ? 1 : 0;

        for (int dl = 0; dl < 5; dl++) {
            const GlDFlashLayer *L = &e->df_layers[dl];

            if (gl_launch_rmsnorm_mode(e, 0, e->df_h_buf, 0, e->df_buf, &L->attn_norm,
                                       df_B, D, 1 /* write_f32 */, 0 /* emit_bf16 */, e->rms_eps) != PC_OK) goto fail_spec;

            if (gl_launch_bf16_proj(e, e->df_buf, &L->attn_conv_proj, 1664, D, df_B,
                                    e->u_buf, e->df_dyn_buf) != PC_OK) goto fail_spec;
            {
                PcArg a_c0[11] = {
                    arg_i(df_B), arg_i(D), arg_i(0 /* side=0 */), arg_i(0 /* add_res */), arg_i(df_is_fq4 ? 0 : 1 /* emit_bf16 */),
                    arg_v(e->u_buf, 0, (int64_t)df_B * D),
                    arg_v(e->df_dyn_buf, 0, (int64_t)df_B * 1664),
                    arg_t_f32(e->df_buf, &L->attn_conv_base),
                    arg_v(e->df_h_buf, 0, (int64_t)df_B * D),
                    arg_v(e->wo_buf, 0, df_is_fq4 ? (int64_t)df_B * D : 1),
                    arg_v(e->act_bf16_buf, 0, df_is_fq4 ? 1 : conv_pairs)
                };
                if (pc_launch_groups(e->kernels[K_DFLASH_CONV2_BF16], conv_items, 128, a_c0, 11, e->stream) != PC_OK) goto fail_spec;
                if (df_is_fq4) {
                    if (gl_launch_pack_act_mode(e, 1, e->wo_buf, 0, df_B, D) != PC_OK) goto fail_spec;
                }
            }

            if (gl_launch_q4ks_proj(e, e->df_buf, &L->attn_qkv, df_qkv_dim, D, df_B, e->qkvg_buf) != PC_OK) goto fail_spec;
            {
                PcArg a_qk[22] = {
                    arg_i(df_B), arg_i(QH), arg_i(DF_KVH),
                    arg_i(df_qkv_dim), arg_i(0), arg_i(q_dim), arg_i(q_dim + df_kv_dim),
                    arg_i(e->pos), arg_i(2 /* NEOX */), arg_i(1), arg_i(e->swa_cap), arg_i(0 /* store_kv=0 */),
                    arg_f(e->rms_eps), arg_f(e->rope_theta),
                    arg_v(e->qkvg_buf, 0, (int64_t)df_B * df_qkv_dim),
                    arg_v(e->q_buf, 0, (int64_t)df_B * q_dim),
                    arg_v(e->df_k_buf, 0, (int64_t)df_B * df_kv_dim),
                    arg_v(e->df_v_buf, 0, (int64_t)df_B * df_kv_dim),
                    arg_t_f32(e->df_buf, &L->attn_q_norm),
                    arg_t_f32(e->df_buf, &L->attn_k_norm),
                    arg_v(e->k_df_buf, dl * df_layer_bytes, (int64_t)e->swa_cap * df_kv_dim),
                    arg_v(e->v_df_buf, dl * df_layer_bytes, (int64_t)e->swa_cap * df_kv_dim)
                };
                if (pc_launch_groups(e->kernels[K_QKNORM_ROPE_KV], df_qk_groups, 128, a_qk, 22, e->stream) != PC_OK) goto fail_spec;
            }

            {
                int df_keys = (e->pos < e->swa_window) ? e->pos : e->swa_window;
                int df_splits = (df_keys >= 512) ? 8 : ((df_keys >= 128) ? 4 : ((df_keys >= 32) ? 2 : 1));
                int df_emit_bf16 = (!df_is_fq4 && df_splits == 1) ? 1 : 0;
                int df_attn_pairs = (df_B * q_dim) >> 1;
                PcArg a_da[15] = {
                    arg_i(df_B), arg_i(df_splits), arg_i(e->pos), arg_i(e->swa_window), arg_i(e->swa_cap), arg_i(df_emit_bf16),
                    arg_v(e->q_buf, 0, (int64_t)df_B * q_dim),
                    arg_v(e->df_k_buf, 0, (int64_t)df_B * df_kv_dim),
                    arg_v(e->df_v_buf, 0, (int64_t)df_B * df_kv_dim),
                    arg_v(e->k_df_buf, dl * df_layer_bytes, (int64_t)e->swa_cap * df_kv_dim),
                    arg_v(e->v_df_buf, dl * df_layer_bytes, (int64_t)e->swa_cap * df_kv_dim),
                    arg_v(e->part_out_buf, 0, df_splits > 1 ? (int64_t)df_B * QH * df_splits * 128 : 1),
                    arg_v(e->part_ml_buf, 0, df_splits > 1 ? (int64_t)df_B * QH * df_splits * 2 : 1),
                    arg_v(e->attn_out_buf, 0, (df_is_fq4 && df_splits == 1) ? (int64_t)df_B * q_dim : 1),
                    arg_v(e->act_bf16_buf, 0, df_emit_bf16 ? df_attn_pairs : 1)
                };
                if (pc_launch_groups(e->kernels[K_DFLASH_ATTN_BLOCK_CUDA], (int64_t)df_halves * 8 * df_splits, 128, a_da, 15, e->stream) != PC_OK) {
                    goto fail_spec;
                }
                if (df_splits > 1) {
                    int64_t df_rd_groups = ((int64_t)df_B * QH + 3) / 4;
                    PcArg a_drd[12] = {
                        arg_i(df_B), arg_i(QH), arg_i(df_splits), arg_i(0), arg_i(0),
                        arg_i(0 /* has_gate */), arg_i(df_is_fq4 ? 0 : 1 /* emit_bf16 */),
                        arg_v(e->part_out_buf, 0, (int64_t)df_B * QH * df_splits * 128),
                        arg_v(e->part_ml_buf, 0, (int64_t)df_B * QH * df_splits * 2),
                        arg_v(e->qkvg_buf, 0, 1),
                        arg_v(e->attn_out_buf, 0, df_is_fq4 ? (int64_t)df_B * q_dim : 1),
                        arg_v(e->act_bf16_buf, 0, df_is_fq4 ? 1 : df_attn_pairs)
                    };
                    if (pc_launch_groups(e->kernels[K_ATTN_TRUNK_REDUCE], df_rd_groups, 128, a_drd, 12, e->stream) != PC_OK) {
                        goto fail_spec;
                    }
                }
                if (df_is_fq4) {
                    if (gl_launch_pack_act_mode(e, 1, e->attn_out_buf, 0, df_B, q_dim) != PC_OK) goto fail_spec;
                }
            }
            if (gl_launch_q4ks_proj(e, e->df_buf, &L->attn_output, D, q_dim, df_B, e->wo_buf) != PC_OK) goto fail_spec;
            {
                PcArg a_c1[11] = {
                    arg_i(df_B), arg_i(D), arg_i(1 /* side=1 */), arg_i(1 /* add_res */), arg_i(0 /* emit_bf16 */),
                    arg_v(e->wo_buf, 0, (int64_t)df_B * D),
                    arg_v(e->df_dyn_buf, 0, (int64_t)df_B * 1664),
                    arg_t_f32(e->df_buf, &L->attn_conv_base),
                    arg_v(e->df_h_buf, 0, (int64_t)df_B * D),
                    arg_v(e->ffn_in_buf, 0, (int64_t)df_B * D),
                    arg_v(e->act_bf16_buf, 0, 1)
                };
                if (pc_launch_groups(e->kernels[K_DFLASH_CONV2_BF16], conv_items, 128, a_c1, 11, e->stream) != PC_OK) goto fail_spec;
            }

            if (gl_launch_rmsnorm_mode(e, 0, e->ffn_in_buf, 0, e->df_buf, &L->ffn_norm,
                                       df_B, D, 1 /* write_f32 */, 0 /* emit_bf16 */, e->rms_eps) != PC_OK) goto fail_spec;

            if (gl_launch_bf16_proj(e, e->df_buf, &L->ffn_conv_proj, 1664, D, df_B,
                                    e->u_buf, e->df_dyn_buf) != PC_OK) goto fail_spec;
            {
                PcArg a_fc0[11] = {
                    arg_i(df_B), arg_i(D), arg_i(0 /* side=0 */), arg_i(0), arg_i(df_is_fq4 ? 0 : 1 /* emit_bf16 */),
                    arg_v(e->u_buf, 0, (int64_t)df_B * D),
                    arg_v(e->df_dyn_buf, 0, (int64_t)df_B * 1664),
                    arg_t_f32(e->df_buf, &L->ffn_conv_base),
                    arg_v(e->ffn_in_buf, 0, (int64_t)df_B * D),
                    arg_v(e->wo_buf, 0, df_is_fq4 ? (int64_t)df_B * D : 1),
                    arg_v(e->act_bf16_buf, 0, df_is_fq4 ? 1 : conv_pairs)
                };
                if (pc_launch_groups(e->kernels[K_DFLASH_CONV2_BF16], conv_items, 128, a_fc0, 11, e->stream) != PC_OK) goto fail_spec;
                if (df_is_fq4) {
                    if (gl_launch_pack_act_mode(e, 1, e->wo_buf, 0, df_B, D) != PC_OK) goto fail_spec;
                }
            }

            if (gl_launch_q4ks_proj(e, e->df_buf, &L->ffn_13, w13_dim, D, df_B, e->w13_buf) != PC_OK) goto fail_spec;
            if (df_is_fq4) {
                int ng = H >> 8;
                PcArg a_sw[7] = {
                    arg_i(H), arg_i(1 /* interleaved */),
                    arg_v(e->w13_buf, 0, (int64_t)df_B * w13_dim),
                    arg_v(e->w13_buf, 0, 1),
                    arg_v(e->act_fq4_i8_buf, 0, ((int64_t)df_B * H) >> 2),
                    arg_v(e->act_fq4_sum_buf, 0, (int64_t)df_B * ng),
                    arg_v(e->act_fq4_sc_buf, 0, df_B)
                };
                if (pc_launch_groups(e->kernels[K_SWIGLU_F32_I8_FQ4], df_B, 256, a_sw, 7, e->stream) != PC_OK) goto fail_spec;
            } else {
                int sw_pairs = (df_B * H) >> 1;
                PcArg a_sw[4] = {
                    arg_i(sw_pairs), arg_i(H /* interleaved_h */),
                    arg_v(e->w13_buf, 0, (int64_t)df_B * w13_dim),
                    arg_v(e->act_bf16_buf, 0, sw_pairs)
                };
                if (pc_launch_groups(e->kernels[K_SWIGLU_F32_BF16], (sw_pairs + 255) / 256, 256, a_sw, 4, e->stream) != PC_OK) {
                    goto fail_spec;
                }
            }
            if (gl_launch_q4ks_proj(e, e->df_buf, &L->ffn_down, D, H, df_B, e->ffn_down_buf) != PC_OK) goto fail_spec;
            {
                PcArg a_fc1[11] = {
                    arg_i(df_B), arg_i(D), arg_i(1 /* side=1 */), arg_i(1 /* add_res */), arg_i(0 /* emit_bf16 */),
                    arg_v(e->ffn_down_buf, 0, (int64_t)df_B * D),
                    arg_v(e->df_dyn_buf, 0, (int64_t)df_B * 1664),
                    arg_t_f32(e->df_buf, &L->ffn_conv_base),
                    arg_v(e->ffn_in_buf, 0, (int64_t)df_B * D),
                    arg_v(e->df_h_buf, 0, (int64_t)df_B * D),
                    arg_v(e->act_bf16_buf, 0, 1)
                };
                if (pc_launch_groups(e->kernels[K_DFLASH_CONV2_BF16], conv_items, 128, a_fc1, 11, e->stream) != PC_OK) goto fail_spec;
            }
        }

        if (gl_launch_rmsnorm_mode(e, e->output.type == GL_DTYPE_FQ4, e->df_h_buf, 0, e->df_buf, &e->df_out_norm,
                                   B, D, 1 /* write_f32 */, 1 /* emit_act */, e->rms_eps) != PC_OK) goto fail_spec;

        if (gl_launch_q4ks_proj(e, e->trunk_buf, &e->output, e->vocab_size, D, B, e->logits_buf) != PC_OK) goto fail_spec;
        {
            PcArg a_lg[8] = {
                arg_i(e->vocab_size), arg_i(16), arg_i(0 /* write_logits=0 */),
                arg_f(e->df_logit_scale), arg_f(e->df_logit_softcap),
                arg_v(e->logits_buf, 0, (int64_t)B * e->vocab_size),
                arg_v(e->df_top_ids_buf, 0, (int64_t)B * 16),
                arg_v(e->df_top_vals_buf, 0, (int64_t)B * 16)
            };
            if (pc_launch_groups(e->kernels[K_LOGITS_SOFTCAP_TOPK], B, 256, a_lg, 8, e->stream) != PC_OK) goto fail_spec;
        }
        if (gl_launch_bf16_proj(e, e->df_buf, &e->df_sel_hidden, 256, D, B,
                                e->u_buf, e->df_gate_buf) != PC_OK) goto fail_spec;

        {
            float inv_t = 1.0f / (temperature > 1e-5f ? temperature : 1e-5f);
            PcArg a_cs[11] = {
                arg_i(B), arg_i(greedy), arg_f(inv_t),
                arg_v(e->df_top_ids_buf, 0, (int64_t)B * 16),
                arg_v(e->df_top_vals_buf, 0, (int64_t)B * 16),
                arg_v(e->df_gate_buf, 0, (int64_t)B * 256),
                arg_t_u16(e->df_sel_base, &e->df_sel_pred),
                arg_t_u16(e->df_sel_base, &e->df_sel_succ),
                arg_v(e->df_urand_buf, 0, K),
                arg_v(e->tok_buf, 0, B),
                arg_v(e->df_qprobs_buf, 0, (int64_t)K * 16)
            };
            if (pc_launch_groups(e->kernels[K_DFLASH_CHAIN_SELECT], 1, 256, a_cs, 11, e->stream) != PC_OK) goto fail_spec;
        }

        int tk_gpu = greedy ? 1 : ((top_k > 0 && top_k < 128) ? (top_k < 17 ? 64 : top_k) : 64);
        int tk_stride = greedy ? 16 : 128;
        if (gl_encode_trunk(e, e->pos, B, 1 /* record_taps */, 0, 2 /* all B logits */,
                            greedy ? 0 : -tk_gpu) != PC_OK) goto fail_spec;

        if (pc_download(e->h_tok, e->tok_buf, (size_t)B * sizeof(uint32_t), e->stream) != PC_OK ||
            pc_download(e->h_top_ids, e->top_ids_buf, (size_t)B * (size_t)tk_stride * sizeof(uint32_t), e->stream) != PC_OK) goto fail_spec;

        if (!greedy) {
            if (pc_download(e->h_top_vals, e->top_vals_buf, (size_t)B * 128u * sizeof(float), e->stream) != PC_OK ||
                pc_download(e->h_df_top_ids, e->df_top_ids_buf, (size_t)B * 16u * sizeof(uint32_t), e->stream) != PC_OK ||
                pc_download(e->h_df_qprobs, e->df_qprobs_buf, (size_t)K * 16u * sizeof(float), e->stream) != PC_OK) {
                goto fail_spec;
            }
        }
    }

    if (pc_sync_stream(e->stream) != PC_OK) goto fail_spec;
    if (gpu_sec_out) *gpu_sec_out = (pc_seconds() - t0);
    if (e->pending_inject_n > 0) {
        e->dflash_pos = e->pending_inject_pos0 + e->pending_inject_n;
        e->pending_inject_n = 0;
    }

    {
        int tk_gpu = greedy ? 1 : ((top_k > 0 && top_k < 128) ? (top_k < 17 ? 64 : top_k) : 64);
        uint32_t drafts[16];
        for (int i = 0; i < K; i++) drafts[i] = e->h_tok[1 + i];

        const uint32_t *v_top_ids  = e->h_top_ids;
        const float    *v_top_vals = e->h_top_vals;
        int a = 0;
        uint32_t bonus_tok = 0;
        uint64_t local_rng = 0x0ddc0ffeebadf00dULL;
        uint64_t *rp = rng_state ? rng_state : &local_rng;

        if (greedy) {
            for (int i = 0; i < K; i++) {
                uint32_t tgt = v_top_ids[i * 16];
                if (tgt == drafts[i]) {
                    out_toks[a++] = drafts[i];
                } else {
                    bonus_tok = tgt;
                    break;
                }
            }
            if (a == K) {
                bonus_tok = v_top_ids[K * 16];
            }
        } else {
            GlCand p_cands[128];
            for (int i = 0; i < K; i++) {
                int np = gl_build_filtered_dist_topk(v_top_ids + (size_t)i * 128u, v_top_vals + (size_t)i * 128u,
                                                     tk_gpu, temperature, top_k, top_p, min_p, p_cands, 128);
                uint32_t di = drafts[i];
                float p_d = 0.0f;
                for (int j = 0; j < np; j++) {
                    if (p_cands[j].id == di) { p_d = p_cands[j].prob; break; }
                }
                float q_d = 0.0f;
                for (int k = 0; k < 16; k++) {
                    if (e->h_df_top_ids[(i + 1) * 16 + k] == di) {
                        q_d = e->h_df_qprobs[i * 16 + k];
                        break;
                    }
                }
                double ratio = (q_d > 0.0f) ? ((double)p_d / (double)q_d) : 0.0;
                if (ratio >= 1.0 || gl_rng_u01(rp) < ratio) {
                    out_toks[a++] = di;
                } else {
                    float r_probs[128];
                    float r_sum = 0.0f;
                    for (int j = 0; j < np; j++) {
                        uint32_t cid = p_cands[j].id;
                        float q_c = 0.0f;
                        for (int k = 0; k < 16; k++) {
                            if (e->h_df_top_ids[(i + 1) * 16 + k] == cid) {
                                q_c = e->h_df_qprobs[i * 16 + k];
                                break;
                            }
                        }
                        float diff = p_cands[j].prob - q_c;
                        r_probs[j] = diff > 0.0f ? diff : 0.0f;
                        r_sum += r_probs[j];
                    }
                    if (r_sum > 1e-8f) {
                        double u = gl_rng_u01(rp) * (double)r_sum;
                        bonus_tok = p_cands[0].id;
                        for (int j = 0; j < np; j++) {
                            u -= (double)r_probs[j];
                            if (u <= 0.0) { bonus_tok = p_cands[j].id; break; }
                        }
                    } else {
                        bonus_tok = (np > 0) ? p_cands[0].id : v_top_ids[i * 128];
                    }
                    break;
                }
            }
            if (a == K) {
                GlCand p_cands_last[128];
                int np = gl_build_filtered_dist_topk(v_top_ids + (size_t)K * 128u, v_top_vals + (size_t)K * 128u,
                                                     tk_gpu, temperature, top_k, top_p, min_p, p_cands_last, 128);
                if (np > 0) {
                    double u = gl_rng_u01(rp);
                    bonus_tok = p_cands_last[0].id;
                    for (int j = 0; j < np; j++) {
                        u -= (double)p_cands_last[j].prob;
                        if (u <= 0.0) { bonus_tok = p_cands_last[j].id; break; }
                    }
                } else {
                    bonus_tok = v_top_ids[K * 128];
                }
            }
        }

        out_toks[a] = bonus_tok;
        e->pending_inject_pos0 = e->pos;
        e->pending_inject_n = 1 + a;
        e->last_spec_accepted = a;
        e->pos += 1 + a;
        e->logits_row = a;
        e->h_logits_synced_rows = 0;
        e->gpu_argmax_valid = 1;
        e->gpu_topk_n = greedy ? 1 : tk_gpu;
        if (accepted_out) *accepted_out = a;
        return 1 + a;
    }

fail_spec:
    if (err) snprintf(err, err_cap, "CUDA speculative step failed: %s", pc_log());
    return -1;
}

int gl_metal_step_ext_drafts(GlMetalEngine *e, uint32_t in_tok,
                             const uint32_t *ext_drafts, int n_ext,
                             float temperature, int top_k, float top_p, float min_p,
                             uint64_t *rng_state, uint32_t *out_toks, int *accepted_out,
                             double *gpu_sec_out, char *err, size_t err_cap) {
    if (!e || !out_toks) return -1;
    if (accepted_out) *accepted_out = 0;
    if (gpu_sec_out) *gpu_sec_out = 0.0;

    int max_room = e->max_seq - e->pos - 1;
    if (max_room < 0) {
        if (err) snprintf(err, err_cap, "context window full (%d)", e->max_seq);
        return -1;
    }

    int K = (ext_drafts && n_ext > 0) ? n_ext : 0;
    if (K > e->max_spec_b - 1) K = e->max_spec_b - 1;
    if (K > max_room) K = max_room;

    if (K <= 0) {
        double gs = 0.0;
        if (gl_metal_forward(e, &in_tok, 1, 1, &gs, err, err_cap) != 0) return -1;
        if (gpu_sec_out) *gpu_sec_out = gs;
        out_toks[0] = gl_metal_sample(e, temperature, top_k, top_p, min_p, rng_state);
        e->last_spec_accepted = 0;
        return 1;
    }

    int B = 1 + K;
    int greedy = (temperature <= 0.0f) ? 1 : 0;

    e->h_tok[0] = in_tok;
    for (int i = 0; i < K; i++) e->h_tok[1 + i] = ext_drafts[i];

    int need_flush_before = 0;
    if (e->dflash_ready && e->pending_inject_n > 0) {
        if (e->pos != e->pending_inject_pos0 + e->pending_inject_n ||
            e->pending_inject_n + B > e->max_batch) {
            need_flush_before = 1;
        }
    }
    int taps_row_off = need_flush_before ? 0 : e->pending_inject_n;

    double t0 = pc_seconds();
    if (pc_upload(e->tok_buf, e->h_tok, (size_t)B * sizeof(uint32_t), e->stream) != PC_OK) {
        if (err) snprintf(err, err_cap, "ext_drafts tok upload failed: %s", pc_log());
        return -1;
    }
    if (need_flush_before) {
        if (gl_encode_dflash_inject(e, e->pending_inject_pos0, 0, e->pending_inject_n) != PC_OK) {
            if (err) snprintf(err, err_cap, "ext_drafts dflash inject failed: %s", pc_log());
            return -1;
        }
    }
    int tk_gpu = greedy ? 1 : ((top_k > 0 && top_k < 128) ? (top_k < 17 ? 64 : top_k) : 64);
    int tk_stride = greedy ? 16 : 128;
    if (gl_encode_trunk(e, e->pos, B, e->dflash_ready ? 1 : 0 /* record_taps */, taps_row_off,
                        2 /* all B logits */, greedy ? 0 : -tk_gpu) != PC_OK) {
        if (err) snprintf(err, err_cap, "ext_drafts trunk encode failed: %s", pc_log());
        return -1;
    }
    if (pc_download(e->h_top_ids, e->top_ids_buf, (size_t)B * (size_t)tk_stride * sizeof(uint32_t), e->stream) != PC_OK) {
        if (err) snprintf(err, err_cap, "ext_drafts top_ids download failed: %s", pc_log());
        return -1;
    }
    if (!greedy) {
        if (pc_download(e->h_top_vals, e->top_vals_buf, (size_t)B * 128u * sizeof(float), e->stream) != PC_OK) {
            if (err) snprintf(err, err_cap, "ext_drafts top_vals download failed: %s", pc_log());
            return -1;
        }
    }
    if (pc_sync_stream(e->stream) != PC_OK) {
        if (err) snprintf(err, err_cap, "ext_drafts sync failed: %s", pc_log());
        return -1;
    }
    if (gpu_sec_out) *gpu_sec_out = (pc_seconds() - t0);
    if (need_flush_before) {
        e->dflash_pos = e->pending_inject_pos0 + e->pending_inject_n;
        e->pending_inject_n = 0;
    }

    const uint32_t *v_top_ids  = e->h_top_ids;
    const float    *v_top_vals = e->h_top_vals;
    int a = 0;
    uint32_t bonus_tok = 0;
    uint64_t local_rng = 0x0ddc0ffeebadf00dULL;
    uint64_t *rp = rng_state ? rng_state : &local_rng;

    if (greedy) {
        for (int i = 0; i < K; i++) {
            uint32_t tgt = v_top_ids[i * 16];
            if (tgt == ext_drafts[i]) {
                out_toks[a++] = ext_drafts[i];
            } else {
                bonus_tok = tgt;
                break;
            }
        }
        if (a == K) {
            bonus_tok = v_top_ids[K * 16];
        }
    } else {
        GlCand p_cands[128];
        for (int i = 0; i < K; i++) {
            int np = gl_build_filtered_dist_topk(v_top_ids + (size_t)i * 128u, v_top_vals + (size_t)i * 128u,
                                                 tk_gpu, temperature, top_k, top_p, min_p, p_cands, 128);
            uint32_t di = ext_drafts[i];
            float p_d = 0.0f;
            for (int j = 0; j < np; j++) {
                if (p_cands[j].id == di) { p_d = p_cands[j].prob; break; }
            }
            if (p_d >= 1.0f || gl_rng_u01(rp) < (double)p_d) {
                out_toks[a++] = di;
            } else {
                float r_sum = 0.0f;
                for (int j = 0; j < np; j++) {
                    if (p_cands[j].id != di) r_sum += p_cands[j].prob;
                }
                if (r_sum > 1e-8f) {
                    double u = gl_rng_u01(rp) * (double)r_sum;
                    bonus_tok = p_cands[0].id;
                    for (int j = 0; j < np; j++) {
                        if (p_cands[j].id == di) continue;
                        u -= (double)p_cands[j].prob;
                        if (u <= 0.0) { bonus_tok = p_cands[j].id; break; }
                    }
                } else {
                    bonus_tok = (np > 0) ? p_cands[0].id : v_top_ids[i * 128];
                }
                break;
            }
        }
        if (a == K) {
            GlCand p_cands_last[128];
            int np = gl_build_filtered_dist_topk(v_top_ids + (size_t)K * 128u, v_top_vals + (size_t)K * 128u,
                                                 tk_gpu, temperature, top_k, top_p, min_p, p_cands_last, 128);
            if (np > 0) {
                double u = gl_rng_u01(rp);
                bonus_tok = p_cands_last[0].id;
                for (int j = 0; j < np; j++) {
                    u -= (double)p_cands_last[j].prob;
                    if (u <= 0.0) { bonus_tok = p_cands_last[j].id; break; }
                }
            } else {
                bonus_tok = v_top_ids[K * 128];
            }
        }
    }

    out_toks[a] = bonus_tok;
    if (e->dflash_ready) {
        if (e->pending_inject_n == 0) {
            e->pending_inject_pos0 = e->pos;
            e->pending_inject_n = 1 + a;
        } else {
            e->pending_inject_n += 1 + a;
        }
    } else {
        e->pending_inject_n = 0;
    }
    e->last_spec_accepted = a;
    e->pos += 1 + a;
    e->logits_row = a;
    e->h_logits_synced_rows = 0;
    e->gpu_argmax_valid = 1;
    e->gpu_topk_n = greedy ? 1 : tk_gpu;
    if (accepted_out) *accepted_out = a;
    return 1 + a;
}

void gl_metal_trim_spec(GlMetalEngine *e, int keep_accepted) {
    if (!e || keep_accepted < 0 || keep_accepted >= e->last_spec_accepted) return;
    int drop = e->last_spec_accepted - keep_accepted;
    e->pos -= drop;
    if (e->pending_inject_n >= drop) {
        e->pending_inject_n -= drop;
    } else {
        e->pending_inject_n = 0;
    }
    e->last_spec_accepted = keep_accepted;
    e->logits_row = keep_accepted;
}

#else /* GL_METAL_SERVE_ONLY: C++17 CLI + ATEM Chat/Tool Renderer + OpenAI HTTP SSE Server */

#include "glimmer-serve.h"

#endif
