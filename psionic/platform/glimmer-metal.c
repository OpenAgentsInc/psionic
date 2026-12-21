/* Native Apple Metal 4 GGUF + DFlash-2 B=16 runtime for Meta Muse Glimmer 1.5 (30B). */
#ifndef GL_METAL_SERVE_ONLY

#include "glimmer-metal.h"
#include "metal-host.h"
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

#define GL_GGUF_MAGIC      0x46554747u /* 'GGUF' */
#define GL_DTYPE_F32       0u
#define GL_DTYPE_Q4_K      12u
#define GL_DTYPE_BF16      30u
#define GL_DTYPE_FQ4_METAL 102u

#define GL_MAX_LAYERS  64
#define GL_SWA_CAP     4096
#define GL_ATTN_SPLITS 16
#define GL_MAX_SPEC_B  128

enum {
    GT_UINT8   = 0, GT_INT8    = 1, GT_UINT16  = 2, GT_INT16   = 3,
    GT_UINT32  = 4, GT_INT32   = 5, GT_FLOAT32 = 6, GT_BOOL    = 7,
    GT_STRING  = 8, GT_ARRAY   = 9, GT_UINT64  = 10, GT_INT64  = 11,
    GT_FLOAT64 = 12
};

enum {
    K_EMBED_Q4K_RMS = 0,
    K_EMBED_FQ4_RMS,
    K_EMBED_BF16_RMS,
    K_INJECT_VISION_EMBEDS,
    K_QUANT_F32_I8,
    K_QUANT_ROW_I8,
    K_RMSNORM_F32_I8,
    K_POSTNORM_RES_PRENORM_I8,
    K_SWIGLU_F32_I8,
    K_SWIGLU_ROW_I8,
    K_COPY_TAP,
    K_GEMV_I4B,
    K_MM_I4B_8X64,
    K_MM_I4B_16X64,
    K_MM_I4B_64X64,
    K_MM_I4B_128X64,
    K_DEQUANT_ACT_I8_F16,
    K_MM_BF16_16X64,
    K_GEMV_BF16,
    K_QKNORM_ROPE_KV,
    K_ATTN_TRUNK_FLASH_M5,
    K_ATTN_TRUNK_DECODE_GQA,
    K_ATTN_TRUNK_REDUCE,
    K_DFLASH_CONV2,
    K_DFLASH_ATTN_BLOCK,
    K_LOGITS_SOFTCAP_TOPK,
    K_DFLASH_CHAIN_SELECT,
    K_LORA_UP_ADD_BF16,
    K_COUNT
};

static const char *const k_gl_kernel_names[K_COUNT] = {
    "gl_embed_q4k_rmsnorm",
    "gl_embed_fq4_rmsnorm",
    "gl_embed_bf16_rmsnorm",
    "gl_inject_vision_embeds",
    "gl_quant_f32_i8",
    "gl_quant_row_f32_i8",
    "gl_rmsnorm_f32_i8",
    "gl_postnorm_res_prenorm_i8",
    "gl_swiglu_f32_i8",
    "gl_swiglu_row_f32_i8",
    "gl_copy_tap",
    "gl_gemv_i4b",
    "gl_mm_i4b_8x64",
    "gl_mm_i4b_16x64",
    "gl_mm_i4b_64x64",
    "gl_mm_i4b_128x64",
    "gl_dequant_act_i8_f16",
    "gl_mm_bf16_16x64",
    "gl_gemv_bf16",
    "gl_qknorm_rope_kv",
    "gl_attn_trunk_flash_m5",
    "gl_attn_trunk_decode_gqa",
    "gl_attn_trunk_reduce",
    "gl_dflash_conv2",
    "gl_dflash_attn_block",
    "gl_logits_softcap_topk",
    "gl_dflash_chain_select",
    "gl_lora_up_add_bf16"
};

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
    /* Mmap'd trunk & DFlash-2 GGUFs */
    uint8_t  *trunk_map;
    size_t    trunk_file_size;
    size_t    trunk_map_size;
    PmBuffer  trunk_buf;

    uint8_t  *df_map;
    size_t    df_file_size;
    size_t    df_map_size;
    PmBuffer  df_buf;

    int       vision_ready;
    int       lora_ready;
    int       weight_mode;
    int       global_kv_mode;
    int       df_weight_mode;
    int       verbose;
    void     *vision_ptr;
    void     *lora_ptr;
    PmBuffer  lora_buf;
    PmBuffer  lora_ax_buf;
    GlLayerProbeCb probe_cb;
    void     *probe_ctx;
    GlVisionProgressCb vis_progress_cb;
    void     *vis_progress_ctx;
    PmBuffer  vis_map_buf;
    PmBuffer  vis_emb_buf;
    int       vis_emb_cap_toks;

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
    int   max_batch;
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

    /* Metal module & kernels */
    PmModule module;
    PmKernel kernels[K_COUNT];
    int      m5_prefill_ok;
    int      m5_tm64_ok;
    int      m5_fa2_ok;
    int      m4_conc_ok;

    /* KV Caches */
    size_t   swa_kv_bytes;
    size_t   glb_kv_bytes;
    size_t   df_kv_bytes;
    PmBuffer k_swa_buf;
    PmBuffer v_swa_buf;
    PmBuffer k_glb_buf;
    PmBuffer v_glb_buf;
    PmBuffer k_df_buf;
    PmBuffer v_df_buf;

    /* Scratch activation buffers */
    PmBuffer tok_buf;
    PmBuffer h_buf;
    PmBuffer u_buf;
    PmBuffer act_qs_buf;
    PmBuffer act_eo_buf;
    PmBuffer act_ds_buf;
    PmBuffer act_sum_buf;
    PmBuffer act_f16_buf;
    PmBuffer sf_unit_buf;
    PmBuffer qkvg_buf;
    PmBuffer q_buf;
    PmBuffer attn_out_buf;
    PmBuffer wo_buf;
    PmBuffer ffn_in_buf;
    PmBuffer w13_buf;
    PmBuffer ffn_down_buf;
    PmBuffer part_out_buf;
    PmBuffer part_ml_buf;

    /* DFlash-2 scratch & logits */
    PmBuffer taps_f32_buf;
    PmBuffer df_h_buf;
    PmBuffer df_dyn_buf;
    PmBuffer df_k_buf;
    PmBuffer df_v_buf;
    PmBuffer df_gate_buf;
    PmBuffer df_top_ids_buf;
    PmBuffer df_top_vals_buf;
    PmBuffer df_urand_buf;
    PmBuffer df_qprobs_buf;

    PmBuffer logits_buf;
    PmBuffer top_ids_buf;
    PmBuffer top_vals_buf;

    /* Live cursor & speculative state */
    int pos;
    int dflash_pos;
    int pending_inject_pos0;
    int pending_inject_n;
    int last_spec_accepted;
    int logits_row;
    int gpu_argmax_valid;
};

/* ---- File mmap helpers ---- */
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
    size_t page = (size_t)getpagesize();
    size_t fsize = (size_t)st.st_size;
    size_t msize = (fsize + page - 1) & ~(page - 1);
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

static char *gl_slurp_text(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t rd = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (rd != (size_t)sz) { free(buf); return NULL; }
    buf[sz] = '\0';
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
    /* `inkling2` sets `ignore_merges = true`: check direct vocabulary hit on whole GPT-2-mapped chunk first. */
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
#if defined(__APPLE__)
    char exe[1024];
    uint32_t esz = sizeof(exe);
    if (_NSGetExecutablePath(exe, &esz) == 0) {
        char *slash = strrchr(exe, '/');
        if (slash) {
            *slash = '\0';
            snprintf(out, out_cap, "%s/glimmer-kernels.metal", exe);
            if (stat(out, &st) == 0 && S_ISREG(st.st_mode)) return 0;
        }
    }
#endif
    const char *home = getenv("HOME");
    if (home && home[0]) {
        snprintf(out, out_cap, "%s/.openagents/bin/glimmer-kernels.metal", home);
        if (stat(out, &st) == 0 && S_ISREG(st.st_mode)) return 0;
    }
    snprintf(out, out_cap, "psionic/build-glimmer/glimmer-kernels.metal");
    if (stat(out, &st) == 0 && S_ISREG(st.st_mode)) return 0;
    return -1;
}

/* ---- Metal Launch Helpers ---- */
static inline PmArg arg_i(int64_t v) { PmArg a = { PM_ARG_INT, v, 0.0, NULL, 0, 0 }; return a; }
static inline PmArg arg_f(float v)   { PmArg a = { PM_ARG_F32, 0, (double)v, NULL, 0, 0 }; return a; }
static inline PmArg arg_v(PmBuffer b, int64_t byte_off, int64_t elem_cnt) {
    PmArg a = { PM_ARG_VIEW, 0, 0.0, b, byte_off, elem_cnt };
    return a;
}
static inline PmArg arg_t_u32(PmBuffer b, const GlTensor *t) {
    return arg_v(b, (int64_t)t->offset, (int64_t)(t->nbytes / 4ull));
}
static inline PmArg arg_t_u16(PmBuffer b, const GlTensor *t) {
    return arg_v(b, (int64_t)t->offset, (int64_t)(t->nbytes / 2ull));
}
static inline PmArg arg_t_f32(PmBuffer b, const GlTensor *t) {
    return arg_v(b, (int64_t)t->offset, (int64_t)(t->nbytes / 4ull));
}

static PmStatus gl_launch_quant_i8_mode(GlMetalEngine *e, PmBatch batch, int want_fq4,
                                        PmBuffer x_f32, int64_t x_byte_off,
                                        int n_tok, int cols) {
    int n_blocks = n_tok * (cols >> 7);
    int emit_eo = (!e->m5_tm64_ok && n_tok == 1) ? 1 : 0;
    if (want_fq4) {
        PmArg args[7] = {
            arg_i(cols), arg_i(emit_eo),
            arg_v(x_f32, x_byte_off, (int64_t)n_tok * cols),
            arg_v(e->act_qs_buf, 0, (int64_t)n_tok * cols),
            arg_v(e->act_eo_buf, 0, emit_eo ? (int64_t)n_blocks * 32 : 8),
            arg_v(e->act_ds_buf, 0, n_blocks),
            arg_v(e->act_sum_buf, 0, n_blocks)
        };
        return pm_launch(batch, e->kernels[K_QUANT_ROW_I8], n_tok, 256, 256, args, 7);
    }
    PmArg args[7] = {
        arg_i(n_blocks), arg_i(emit_eo),
        arg_v(x_f32, x_byte_off, (int64_t)n_tok * cols),
        arg_v(e->act_qs_buf, 0, (int64_t)n_tok * cols),
        arg_v(e->act_eo_buf, 0, emit_eo ? (int64_t)n_blocks * 32 : 8),
        arg_v(e->act_ds_buf, 0, n_blocks),
        arg_v(e->act_sum_buf, 0, n_blocks)
    };
    return pm_launch(batch, e->kernels[K_QUANT_F32_I8], (n_blocks + 1) / 2, 128, 128, args, 7);
}

static PmStatus gl_launch_quant_i8(GlMetalEngine *e, PmBatch batch,
                                   PmBuffer x_f32, int64_t x_byte_off,
                                   int n_tok, int cols) {
    return gl_launch_quant_i8_mode(e, batch, e->weight_mode == GL_WMODE_FQ4, x_f32, x_byte_off, n_tok, cols);
}

static PmStatus gl_launch_rmsnorm_i8(GlMetalEngine *e, PmBatch batch,
                                     PmBuffer x_in, int64_t x_byte_off,
                                     PmBuffer w_buf, const GlTensor *norm_w,
                                     int n_tok, int dim, int write_f32, int emit_i8, float eps) {
    int bpr = dim >> 7;
    int emit_eo = (!e->m5_tm64_ok && emit_i8 && n_tok == 1) ? 1 : 0;
    PmArg args[13] = {
        arg_i(dim), arg_i(1 /* has_w */), arg_i(write_f32), arg_i(emit_i8), arg_i(emit_eo), arg_f(eps),
        arg_v(x_in, x_byte_off, (int64_t)n_tok * dim),
        arg_t_f32(w_buf, norm_w),
        arg_v(e->u_buf, 0, write_f32 ? (int64_t)n_tok * dim : 1),
        arg_v(e->act_qs_buf, 0, emit_i8 ? (int64_t)n_tok * dim : 1),
        arg_v(e->act_eo_buf, 0, emit_eo ? (int64_t)bpr * 32 : 8),
        arg_v(e->act_ds_buf, 0, emit_i8 ? (int64_t)n_tok * bpr : 1),
        arg_v(e->act_sum_buf, 0, emit_i8 ? (int64_t)n_tok * bpr : 1)
    };
    return pm_launch(batch, e->kernels[K_RMSNORM_F32_I8], n_tok, 256, 256, args, 13);
}

static PmStatus gl_launch_embed_metal(GlMetalEngine *e, PmBatch batch, int n_tok, int apply_rms, PmBuffer out_f32) {
    int D = e->dim;
    if (e->tok_embd.type == GL_DTYPE_FQ4_METAL) {
        PmArg args[7] = {
            arg_i(D), arg_i(apply_rms), arg_f(e->rms_eps),
            arg_v(e->tok_buf, 0, n_tok),
            arg_v(e->trunk_buf, (int64_t)e->tok_embd.offset, (int64_t)(e->tok_embd.nbytes / 4ull)),
            arg_v(e->trunk_buf, (int64_t)e->tok_embd.ds_off, (int64_t)e->vocab_size * (D >> 8)),
            arg_v(out_f32, 0, (int64_t)n_tok * D)
        };
        return pm_launch(batch, e->kernels[K_EMBED_FQ4_RMS], n_tok, 256, 256, args, 7);
    }
    if (e->tok_embd.type == GL_DTYPE_BF16) {
        PmArg args[6] = {
            arg_i(D), arg_i(apply_rms), arg_f(e->rms_eps),
            arg_v(e->tok_buf, 0, n_tok),
            arg_t_u16(e->trunk_buf, &e->tok_embd),
            arg_v(out_f32, 0, (int64_t)n_tok * D)
        };
        return pm_launch(batch, e->kernels[K_EMBED_BF16_RMS], n_tok, 256, 256, args, 6);
    }
    PmArg a_emb[6] = {
        arg_i(D), arg_i(apply_rms), arg_f(e->rms_eps),
        arg_v(e->tok_buf, 0, n_tok),
        arg_t_u32(e->trunk_buf, &e->tok_embd),
        arg_v(out_f32, 0, (int64_t)n_tok * D)
    };
    return pm_launch(batch, e->kernels[K_EMBED_Q4K_RMS], n_tok, 256, 256, a_emb, 6);
}

static inline int gl_glb_u16_per_head_metal(const GlMetalEngine *e) {
    return (e->global_kv_mode == 2) ? 40 : 128;
}
static inline int gl_glb_store_kv_metal(const GlMetalEngine *e) {
    return (e->global_kv_mode == 2) ? 3 : 1;
}
static inline int gl_glb_fa_is_swa_metal(const GlMetalEngine *e) {
    return (e->global_kv_mode == 2) ? -2 : 0;
}

static inline PmStatus gl_begin_batch(const GlMetalEngine *e, PmBatch *out) {
    return e->m4_conc_ok ? pm_begin_concurrent(out) : pm_begin(out);
}

static inline void gl_barrier(const GlMetalEngine *e, PmBatch batch) {
    (void)e;
    pm_barrier(batch);
}

static PmStatus gl_launch_i4b_proj_off(GlMetalEngine *e, PmBatch batch,
                                       PmBuffer w_buf, const GlTensor *wt,
                                       int rows, int cols, int n_tok, PmBuffer out_f32, int64_t out_byte_off) {
    if (e->m5_tm64_ok && (rows & 63) == 0 && (cols & 127) == 0) {
        return pm_m5_encode_mm_i8_i4_tm64_off(batch, rows, cols, n_tok,
                                              w_buf, (int64_t)wt->offset, (int64_t)wt->ds_off,
                                              e->act_qs_buf, e->act_ds_buf, e->act_sum_buf, out_f32, out_byte_off);
    }
    int bpr128 = cols >> 7;
    int bpr32 = cols >> 5;
    if (n_tok == 1) {
        PmArg args[9] = {
            arg_i(rows), arg_i(cols),
            arg_v(w_buf, (int64_t)wt->offset, (int64_t)rows * bpr32 * 4),
            arg_v(w_buf, (int64_t)wt->ds_off, (int64_t)rows * bpr128),
            arg_v(w_buf, (int64_t)wt->mn_off, (int64_t)rows * bpr128),
            arg_v(e->act_eo_buf, 0, (int64_t)bpr32 * 8),
            arg_v(e->act_ds_buf, 0, bpr128),
            arg_v(e->act_sum_buf, 0, bpr128),
            arg_v(out_f32, out_byte_off, rows)
        };
        return pm_launch(batch, e->kernels[K_GEMV_I4B], (rows + 7) / 8, 128, 128, args, 9);
    }
    if (n_tok >= 2 && n_tok <= 32 && e->m5_prefill_ok && (cols & 127) == 0 && out_byte_off == 0) {
        return pm_m5_encode_mm_i8_i4_gk128(batch, rows, cols, n_tok,
                                           w_buf, (int64_t)wt->offset, (int64_t)wt->ds_off, (int64_t)wt->mn_off,
                                           e->act_qs_buf, e->act_ds_buf, e->act_sum_buf, out_f32);
    }
    int r_tiles = (rows + 63) / 64;
    PmArg args[10] = {
        arg_i(rows), arg_i(cols), arg_i(n_tok),
        arg_v(w_buf, (int64_t)wt->offset, (int64_t)rows * (cols >> 1)),
        arg_v(w_buf, (int64_t)wt->ds_off, (int64_t)rows * bpr128),
        arg_v(w_buf, (int64_t)wt->mn_off, (int64_t)rows * bpr128),
        arg_v(e->act_qs_buf, 0, (int64_t)n_tok * cols),
        arg_v(e->act_ds_buf, 0, (int64_t)n_tok * bpr128),
        arg_v(e->act_sum_buf, 0, (int64_t)n_tok * bpr128),
        arg_v(out_f32, out_byte_off, (int64_t)n_tok * rows)
    };
    if (n_tok <= 8) {
        int t_tiles = (n_tok + 7) / 8;
        return pm_launch(batch, e->kernels[K_MM_I4B_8X64], (int64_t)t_tiles * r_tiles, 128, 128, args, 10);
    }
    if (n_tok <= 16) {
        int t_tiles = (n_tok + 15) / 16;
        return pm_launch(batch, e->kernels[K_MM_I4B_16X64], (int64_t)t_tiles * r_tiles, 128, 128, args, 10);
    }
    if (n_tok > 16 && e->m5_prefill_ok && e->sf_unit_buf != NULL && (cols & 127) == 0) {
        /* M5 Neural Accelerator double-buffered L1-staged `i4b -> f16` `matmul2d(128, 64, 32, multiply_accumulate)` (`52+ TFLOPS`) */
        int x_blocks = n_tok * bpr128;
        PmArg a_dx[4] = {
            arg_i(x_blocks),
            arg_v(e->act_qs_buf, 0, (int64_t)n_tok * cols),
            arg_v(e->act_ds_buf, 0, x_blocks),
            arg_v(e->act_f16_buf, 0, ((int64_t)n_tok * cols) >> 1)
        };
        if (pm_launch(batch, e->kernels[K_DEQUANT_ACT_I8_F16], (x_blocks + 1) / 2, 128, 128, a_dx, 4) != PM_OK) {
            return PM_DEVICE;
        }
        gl_barrier(e, batch);
        int64_t mn_stride_h = (int64_t)(wt->mn_off - wt->ds_off) >> 1;
        return pm_m5_encode_mm_tf32_f16(batch, PM_M5_WT_I4B, rows, cols, n_tok,
                                        w_buf, (int64_t)wt->offset, (int64_t)rows * (cols >> 1),
                                        w_buf, (int64_t)wt->ds_off, mn_stride_h,
                                        e->act_f16_buf, 0, e->act_f16_buf, 0, e->sf_unit_buf, 0,
                                        out_f32, out_byte_off);
    }
    int t_tiles = (n_tok + 63) / 64;
    return pm_launch(batch, e->kernels[K_MM_I4B_64X64], (int64_t)t_tiles * r_tiles, 128, 128, args, 10);
}

static PmStatus gl_launch_i4b_proj(GlMetalEngine *e, PmBatch batch,
                                   PmBuffer w_buf, const GlTensor *wt,
                                   int rows, int cols, int n_tok, PmBuffer out_f32) {
    return gl_launch_i4b_proj_off(e, batch, w_buf, wt, rows, cols, n_tok, out_f32, 0);
}

static PmStatus gl_launch_bf16_proj(GlMetalEngine *e, PmBatch batch,
                                    PmBuffer w_buf, const GlTensor *wt,
                                    int rows, int cols, int n_tok,
                                    PmBuffer x_f32, PmBuffer out_f32) {
    if (e->m5_tm64_ok && (rows & 31) == 0 && (cols & 31) == 0) {
        return pm_m5_encode_mm_bf16_tm32(batch, rows, cols, n_tok,
                                         w_buf, (int64_t)wt->offset, x_f32, e->act_f16_buf, out_f32);
    }
    if (n_tok == 1) {
        PmArg args[5] = {
            arg_i(rows), arg_i(cols),
            arg_t_u16(w_buf, wt),
            arg_v(x_f32, 0, cols),
            arg_v(out_f32, 0, rows)
        };
        return pm_launch(batch, e->kernels[K_GEMV_BF16], (rows + 3) / 4, 128, 128, args, 5);
    }
    int r_tiles = (rows + 63) / 64;
    int t_tiles = (n_tok + 15) / 16;
    PmArg args[6] = {
        arg_i(rows), arg_i(cols), arg_i(n_tok),
        arg_t_u32(w_buf, wt),
        arg_v(x_f32, 0, (int64_t)n_tok * cols),
        arg_v(out_f32, 0, (int64_t)n_tok * rows)
    };
    return pm_launch(batch, e->kernels[K_MM_BF16_16X64], (int64_t)t_tiles * r_tiles, 128, 128, args, 6);
}

static int gl_tap_slot_of(const GlMetalEngine *e, int il) {
    if (!e->dflash_ready) return -1;
    for (int ts = 0; ts < 5; ts++) {
        if (e->df_target_layers[ts] == il) return ts;
    }
    return -1;
}

static PmStatus gl_launch_postnorm_res_prenorm_i8(GlMetalEngine *e, PmBatch batch,
                                                  PmBuffer x_in, const GlTensor *post_w,
                                                  PmBuffer res_in, PmBuffer res_out,
                                                  int tap_slot, int64_t taps_byte_off,
                                                  int do_prenorm, const GlTensor *pre_w,
                                                  int n_tok, int dim) {
    int bpr = dim >> 7;
    int emit_eo = (!e->m5_tm64_ok && do_prenorm && n_tok == 1) ? 1 : 0;
    PmBuffer taps_b = e->taps_f32_buf ? e->taps_f32_buf : res_out;
    int64_t taps_off = (tap_slot >= 0 && e->taps_f32_buf) ? taps_byte_off : 0;
    int64_t taps_cnt = (tap_slot >= 0 && e->taps_f32_buf) ? (int64_t)n_tok * 5 * dim : 1;
    const GlTensor *pw = do_prenorm ? pre_w : post_w;
    if (!emit_eo && e->m5_prefill_ok && (dim & 127) == 0 && do_prenorm != 2) {
        return pm_m5_encode_postnorm_res_prenorm_i8(batch, n_tok, dim, tap_slot, do_prenorm,
                                                    e->post_rms_eps, e->rms_eps,
                                                    x_in, e->trunk_buf, (int64_t)post_w->offset, (int64_t)pw->offset,
                                                    res_in, res_out, taps_b, taps_off, taps_cnt,
                                                    e->act_qs_buf, e->act_ds_buf, e->act_sum_buf);
    }
    PmArg args[16] = {
        arg_i(dim), arg_i(tap_slot), arg_i(do_prenorm), arg_i(emit_eo),
        arg_f(e->post_rms_eps), arg_f(e->rms_eps),
        arg_v(x_in, 0, (int64_t)n_tok * dim),
        arg_t_f32(e->trunk_buf, post_w),
        arg_v(res_in, 0, (int64_t)n_tok * dim),
        arg_v(res_out, 0, (int64_t)n_tok * dim),
        arg_v(taps_b, taps_off, taps_cnt),
        arg_t_f32(e->trunk_buf, pw),
        arg_v(e->act_qs_buf, 0, do_prenorm ? (int64_t)n_tok * dim : 1),
        arg_v(e->act_eo_buf, 0, emit_eo ? (int64_t)bpr * 32 : 8),
        arg_v(e->act_ds_buf, 0, do_prenorm ? (int64_t)n_tok * bpr : 1),
        arg_v(e->act_sum_buf, 0, do_prenorm ? (int64_t)n_tok * bpr : 1)
    };
    return pm_launch(batch, e->kernels[K_POSTNORM_RES_PRENORM_I8], n_tok, 256, 256, args, 16);
}

static PmStatus gl_launch_lora_slot_metal(GlMetalEngine *e, PmBatch batch, const GlLoraSlot *sl, int n_tok,
                                          PmBuffer x_f32, int out_row_off, int out_stride, PmBuffer out_f32) {
    if (!sl || !sl->present || !e->lora_buf || !e->lora_ax_buf) return PM_OK;
    uint64_t pad_rank = ((uint64_t)sl->rank + 31ull) & ~31ull;
    if (n_tok == 1) {
        PmArg a_dn[5] = {
            arg_i(sl->rank), arg_i(sl->cols),
            arg_v(e->lora_buf, (int64_t)sl->a_off, (int64_t)(pad_rank * (uint64_t)sl->cols)),
            arg_v(x_f32, 0, sl->cols),
            arg_v(e->lora_ax_buf, 0, sl->rank)
        };
        if (pm_launch(batch, e->kernels[K_GEMV_BF16], (sl->rank + 3) / 4, 128, 128, a_dn, 5) != PM_OK) return PM_DEVICE;
    } else {
        int r_tiles = (sl->rank + 63) / 64;
        int t_tiles = (n_tok + 15) / 16;
        PmArg a_dn[6] = {
            arg_i(sl->rank), arg_i(sl->cols), arg_i(n_tok),
            arg_v(e->lora_buf, (int64_t)sl->a_off, (int64_t)((pad_rank * (uint64_t)sl->cols) >> 1)),
            arg_v(x_f32, 0, (int64_t)n_tok * sl->cols),
            arg_v(e->lora_ax_buf, 0, (int64_t)n_tok * sl->rank)
        };
        if (pm_launch(batch, e->kernels[K_MM_BF16_16X64], (int64_t)t_tiles * r_tiles, 128, 128, a_dn, 6) != PM_OK) return PM_DEVICE;
    }
    gl_barrier(e, batch);
    int rtiles = (sl->rows + 127) / 128;
    int ttiles = (n_tok + 15) / 16;
    PmArg a_up[9] = {
        arg_i(sl->rows), arg_i(sl->rank), arg_i(n_tok),
        arg_i(out_row_off), arg_i(out_stride), arg_f(sl->scale),
        arg_v(e->lora_buf, (int64_t)sl->b_off, (int64_t)sl->rows * (sl->rank >> 1)),
        arg_v(e->lora_ax_buf, 0, (int64_t)n_tok * sl->rank),
        arg_v(out_f32, 0, (int64_t)n_tok * out_stride)
    };
    if (pm_launch(batch, e->kernels[K_LORA_UP_ADD_BF16], (int64_t)rtiles * ttiles, 128, 128, a_up, 9) != PM_OK) return PM_DEVICE;
    gl_barrier(e, batch);
    return PM_OK;
}

/* Encode DFlash-2 KV cache injection for `n_inj` rows stored in `taps_f32_buf` starting at `taps_row_off`. */
static PmStatus gl_encode_dflash_inject(GlMetalEngine *e, PmBatch batch,
                                        int pos0, int taps_row_off, int n_inj) {
    if (!e->dflash_ready || n_inj <= 0) return PM_OK;
    int D = e->dim;
    int enc_dim = 5 * D;
    int64_t taps_f32_off = (int64_t)taps_row_off * enc_dim * 4;
    int df_fq4 = (e->df_weight_mode == GL_WMODE_FQ4) ? 1 : 0;

    /* 1. Quantize taps -> INT8 + fc.weight [enc_dim -> D] + enc.output_norm -> INT8 */
    if (gl_launch_quant_i8_mode(e, batch, df_fq4, e->taps_f32_buf, taps_f32_off, n_inj, enc_dim) != PM_OK) return PM_DEVICE;
    gl_barrier(e, batch);
    if (gl_launch_i4b_proj(e, batch, e->df_buf, &e->df_fc, D, enc_dim, n_inj, e->df_h_buf) != PM_OK) return PM_DEVICE;
    gl_barrier(e, batch);
    if (gl_launch_rmsnorm_i8(e, batch, e->df_h_buf, 0, e->df_buf, &e->df_enc_norm,
                             n_inj, D, 0 /* write_f32 */, df_fq4 ? 2 : 1 /* emit_i8 */, e->rms_eps) != PM_OK) return PM_DEVICE;
    gl_barrier(e, batch);

    /* 2. Concurrent Wave A: all 5 DFlash layers' [K ; V] projections into disjoint slices of `qkvg_buf`,
          followed by 1 barrier + Concurrent Wave B: all 5 layers' attn_k_norm + NEOX RoPE -> k_df_buf/v_df_buf! */
    int kv_dim = e->df_n_kv_heads * 128;
    int kv2_dim = 2 * kv_dim;
    int64_t slice_bytes = (int64_t)n_inj * kv2_dim * 4;
    int64_t layer_kv_bytes = (int64_t)e->swa_cap * kv_dim * 2;
    for (int dl = 0; dl < 5; dl++) {
        const GlDFlashLayer *L = &e->df_layers[dl];
        if (gl_launch_i4b_proj_off(e, batch, e->df_buf, &L->attn_kv_sub, kv2_dim, D, n_inj,
                                   e->qkvg_buf, dl * slice_bytes) != PM_OK) return PM_DEVICE;
    }
    gl_barrier(e, batch);
    for (int dl = 0; dl < 5; dl++) {
        const GlDFlashLayer *L = &e->df_layers[dl];
        PmArg a_kv[22] = {
            arg_i(n_inj), arg_i(0), arg_i(e->df_n_kv_heads),
            arg_i(kv2_dim), arg_i(0), arg_i(0), arg_i(kv_dim),
            arg_i(pos0), arg_i(2 /* NEOX */), arg_i(1 /* is_swa */), arg_i(e->swa_cap), arg_i(1 /* store_kv */),
            arg_f(e->rms_eps), arg_f(e->rope_theta),
            arg_v(e->qkvg_buf, dl * slice_bytes, (int64_t)n_inj * kv2_dim),
            arg_v(e->q_buf, 0, 128),
            arg_v(e->df_k_buf, 0, 1),
            arg_v(e->df_v_buf, 0, 1),
            arg_t_f32(e->df_buf, &L->attn_q_norm),
            arg_t_f32(e->df_buf, &L->attn_k_norm),
            arg_v(e->k_df_buf, dl * layer_kv_bytes, (int64_t)e->swa_cap * kv_dim),
            arg_v(e->v_df_buf, dl * layer_kv_bytes, (int64_t)e->swa_cap * kv_dim)
        };
        if (pm_launch(batch, e->kernels[K_QKNORM_ROPE_KV], (int64_t)n_inj * e->df_n_kv_heads, 32, 128, a_kv, 22) != PM_OK) {
            return PM_DEVICE;
        }
    }
    gl_barrier(e, batch);
    return PM_OK;
}

static int gl_flush_pending_inject(GlMetalEngine *e, double *gpu_sec_out, char *err, size_t err_cap) {
    if (!e->dflash_ready || e->pending_inject_n <= 0) return 0;
    PmBatch batch = NULL;
    if (gl_begin_batch(e, &batch) != PM_OK) {
        if (err) snprintf(err, err_cap, "pm_begin failed: %s", pm_log());
        return -1;
    }
    if (gl_encode_dflash_inject(e, batch, e->pending_inject_pos0, 0, e->pending_inject_n) != PM_OK) {
        pm_abort(batch);
        if (err) snprintf(err, err_cap, "dflash inject encode failed: %s", pm_log());
        return -1;
    }
    double gsec = 0.0;
    if (pm_wait(batch, &gsec) != PM_OK) {
        if (err) snprintf(err, err_cap, "dflash inject wait failed: %s", pm_log());
        return -1;
    }
    if (gpu_sec_out) *gpu_sec_out += gsec;
    e->dflash_pos = e->pending_inject_pos0 + e->pending_inject_n;
    e->pending_inject_n = 0;
    return 0;
}

/* Encode trunk forward pass for `n_tok` tokens at `pos0 .. pos0 + n_tok - 1`.
   `logits_mode`: 0 = none, 1 = last token only (row 0 of logits_buf), 2 = all `n_tok` rows (rows 0..n_tok-1). */
static PmStatus gl_encode_trunk_ex(GlMetalEngine *e, PmBatch batch,
                                   int pos0, int n_tok,
                                   int has_vis_inject, int n_vis_chunk,
                                   int record_taps, int taps_row_off,
                                   int logits_mode, int write_logits) {
    int D = e->dim;
    int H = e->hidden_dim;
    int QH = e->n_heads;
    int KVH = e->n_kv_heads;
    int q_dim = QH * 128;
    int kv_dim = KVH * 128;
    int64_t swa_layer_elems = (int64_t)e->swa_cap * kv_dim;
    int64_t glb_layer_elems = (int64_t)e->max_seq * KVH * gl_glb_u16_per_head_metal(e);
    int64_t taps_byte_off = (int64_t)taps_row_off * 5 * D * 4;
    const GlLoraHostPack *lp = e->lora_ready ? (const GlLoraHostPack *)e->lora_ptr : NULL;
    int is_fq4 = (e->weight_mode == GL_WMODE_FQ4) ? 1 : 0;
    int i8_mode = is_fq4 ? 2 : 1;

    int qkvg_dim = 2 * q_dim + 2 * kv_dim;
    int gate_off = q_dim + 2 * kv_dim;
    int w13_dim = 2 * H;

    /* 1. Embed + unweighted RMSNorm (`eps = 1e-5`), optional ViT-G/14 injection, optional tap at il=0, and layer-0 attn_norm -> INT8 */
    if (gl_launch_embed_metal(e, batch, n_tok, 1, e->h_buf) != PM_OK) return PM_DEVICE;
    gl_barrier(e, batch);

    if (has_vis_inject && n_vis_chunk > 0 && e->vis_map_buf && e->vis_emb_buf) {
        PmArg a_vi[4] = {
            arg_i(D),
            arg_v(e->vis_map_buf, 0, n_tok),
            arg_v(e->vis_emb_buf, 0, (int64_t)n_vis_chunk * D),
            arg_v(e->h_buf, 0, (int64_t)n_tok * D)
        };
        if (pm_launch(batch, e->kernels[K_INJECT_VISION_EMBEDS], n_tok, 256, 256, a_vi, 4) != PM_OK) return PM_DEVICE;
        gl_barrier(e, batch);
    }

    if (record_taps) {
        int tap0 = gl_tap_slot_of(e, 0);
        if (tap0 >= 0) {
            PmArg a_tap[5] = {
                arg_i(n_tok), arg_i(D), arg_i(tap0),
                arg_v(e->h_buf, 0, (int64_t)n_tok * D),
                arg_v(e->taps_f32_buf, taps_byte_off, (int64_t)n_tok * 5 * D)
            };
            if (pm_launch(batch, e->kernels[K_COPY_TAP], (n_tok * D + 1023) / 1024, 256, 256, a_tap, 5) != PM_OK) return PM_DEVICE;
        }
    }
    int l0_need_u = (lp && lp->layer_has_qkv[0]) ? 1 : 0;
    if (gl_launch_rmsnorm_i8(e, batch, e->h_buf, 0, e->trunk_buf, &e->layers[0].attn_norm,
                             n_tok, D, l0_need_u, i8_mode, e->rms_eps) != PM_OK) return PM_DEVICE;
    gl_barrier(e, batch);

    for (int il = 0; il < e->n_layers; il++) {
        const GlTrunkLayer *L = &e->layers[il];

        /* Fused [wq ; wk ; wv ; w_gate] (`[8704, 6656]`) projection */
        if (gl_launch_i4b_proj(e, batch, e->trunk_buf, &L->attn_qkvg, qkvg_dim, D, n_tok, e->qkvg_buf) != PM_OK) return PM_DEVICE;
        gl_barrier(e, batch);
        if (lp && lp->layer_has_qkv[il]) {
            if (gl_launch_lora_slot_metal(e, batch, &lp->slots[il][GL_LORA_Q], n_tok, e->u_buf, 0, qkvg_dim, e->qkvg_buf) != PM_OK ||
                gl_launch_lora_slot_metal(e, batch, &lp->slots[il][GL_LORA_K], n_tok, e->u_buf, q_dim, qkvg_dim, e->qkvg_buf) != PM_OK ||
                gl_launch_lora_slot_metal(e, batch, &lp->slots[il][GL_LORA_V], n_tok, e->u_buf, q_dim + kv_dim, qkvg_dim, e->qkvg_buf) != PM_OK) {
                return PM_DEVICE;
            }
        }

        int swa = e->is_swa[il];
        PmBuffer k_cbuf = swa ? e->k_swa_buf : e->k_glb_buf;
        PmBuffer v_cbuf = swa ? e->v_swa_buf : e->v_glb_buf;
        int64_t c_elems = swa ? swa_layer_elems : glb_layer_elems;
        int64_t c_byte_off = (swa ? (int64_t)e->swa_slot_of[il] : (int64_t)e->glb_slot_of[il]) * c_elems * 2;
        int kv_cap = swa ? e->swa_cap : e->max_seq;
        int rope_mode = swa ? 1 /* NORM interleaved RoPE */ : 0 /* NoPE on global layers */;
        int store_kv_mode = swa ? 1 : gl_glb_store_kv_metal(e);
        int fa_swa_mode = swa ? 1 : gl_glb_fa_is_swa_metal(e);

        PmArg a_qk[22] = {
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
        if (pm_launch(batch, e->kernels[K_QKNORM_ROPE_KV], (int64_t)n_tok * (QH + KVH), 32, 128, a_qk, 22) != PM_OK) {
            return PM_DEVICE;
        }
        gl_barrier(e, batch);

        int max_keys = swa ? ((pos0 + n_tok < e->swa_window) ? (pos0 + n_tok) : e->swa_window) : (pos0 + n_tok);
        int use_m5_fa2 = (e->m5_fa2_ok && n_tok > 1 && fa_swa_mode >= 0) ? 1 : 0;
        int n_splits = 1;
        if (n_tok == 1 && max_keys > 64) {
            n_splits = (max_keys >= 4096) ? GL_ATTN_SPLITS : ((max_keys >= 512) ? 8 : 4);
        } else if (use_m5_fa2) {
            if (n_tok <= 16) {
                n_splits = (max_keys >= 6144) ? GL_ATTN_SPLITS : ((max_keys >= 1536) ? 8 : ((max_keys >= 512) ? 4 : ((max_keys >= 128) ? 2 : 1)));
            } else if (n_tok <= 32) {
                n_splits = (max_keys >= 4096) ? 8 : ((max_keys >= 1024) ? 4 : ((max_keys >= 256) ? 2 : 1));
            } else if (n_tok <= GL_MAX_SPEC_B) {
                n_splits = (max_keys >= 4096) ? 4 : ((max_keys >= 1024) ? 2 : 1);
            }
        } else if (n_tok > 1 && n_tok <= 16 && max_keys >= 512) {
            n_splits = (max_keys >= 8192) ? 8 : ((max_keys >= 2048) ? 4 : 2);
        } else if (n_tok > 16 && n_tok <= 32 && max_keys >= 512) {
            n_splits = 2;
        }
        int n_pairs = (n_tok + 1) / 2;
        int q_blocks = n_tok * (q_dim >> 7);
        int need_o_f32 = (is_fq4 || (lp && lp->layer_has_o[il])) ? 1 : 0;
        int fuse_i8 = (!need_o_f32 && (e->m5_tm64_ok || n_splits > 1 || n_tok > 1)) ? 1 : 0;
        int need_host_reduce = (n_splits > 1) ? 1 : 0;
        if (n_tok == 1 && n_splits > 1) {
            PmArg a_dg[15] = {
                arg_i(n_tok), arg_i(n_splits),
                arg_i(qkvg_dim), arg_i(gate_off),
                arg_i(pos0), arg_i(fa_swa_mode), arg_i(e->swa_window), arg_i(kv_cap),
                arg_v(e->q_buf, 0, ((int64_t)n_tok * q_dim) >> 1),
                arg_v(k_cbuf, c_byte_off, c_elems >> 1),
                arg_v(v_cbuf, c_byte_off, c_elems >> 1),
                arg_v(e->qkvg_buf, 0, (int64_t)n_tok * qkvg_dim),
                arg_v(e->part_out_buf, 0, (int64_t)n_tok * QH * n_splits * 128),
                arg_v(e->part_ml_buf, 0, (int64_t)n_tok * QH * n_splits * 2),
                arg_v(e->attn_out_buf, 0, 1)
            };
            if (pm_launch(batch, e->kernels[K_ATTN_TRUNK_DECODE_GQA], (int64_t)n_pairs * 2 * n_splits, 256, 256, a_dg, 15) != PM_OK) {
                return PM_DEVICE;
            }
        } else if (use_m5_fa2) {
            need_host_reduce = 0;
            if (pm_m5_encode_attn_trunk_fa2(batch, n_tok, n_splits, qkvg_dim, gate_off,
                                            pos0, swa, e->swa_window, kv_cap, need_o_f32 ? 0 : 1 /* emit_i8 */,
                                            e->q_buf, k_cbuf, c_byte_off, c_elems, v_cbuf,
                                            e->qkvg_buf, e->part_out_buf, e->part_ml_buf,
                                            e->attn_out_buf, e->act_qs_buf, e->act_ds_buf, e->act_sum_buf) != PM_OK) {
                return PM_DEVICE;
            }
        } else {
            int flash_fuse_i8 = (!need_o_f32 && n_splits == 1 && (e->m5_tm64_ok || n_tok > 1)) ? 1 : 0;
            PmArg a_fa[19] = {
                arg_i(n_tok), arg_i(n_splits),
                arg_i(qkvg_dim), arg_i(gate_off),
                arg_i(pos0), arg_i(fa_swa_mode), arg_i(e->swa_window), arg_i(kv_cap), arg_i(flash_fuse_i8),
                arg_v(e->q_buf, 0, (int64_t)n_tok * q_dim),
                arg_v(k_cbuf, c_byte_off, c_elems),
                arg_v(v_cbuf, c_byte_off, c_elems),
                arg_v(e->qkvg_buf, 0, (int64_t)n_tok * qkvg_dim),
                arg_v(e->part_out_buf, 0, n_splits > 1 ? (int64_t)n_tok * QH * n_splits * 128 : 1),
                arg_v(e->part_ml_buf, 0, n_splits > 1 ? (int64_t)n_tok * QH * n_splits * 2 : 1),
                arg_v(e->attn_out_buf, 0, flash_fuse_i8 ? 1 : (int64_t)n_tok * q_dim),
                arg_v(e->act_qs_buf, 0, flash_fuse_i8 ? (int64_t)n_tok * q_dim : 1),
                arg_v(e->act_ds_buf, 0, flash_fuse_i8 ? q_blocks : 1),
                arg_v(e->act_sum_buf, 0, flash_fuse_i8 ? q_blocks : 1)
            };
            if (pm_launch(batch, e->kernels[K_ATTN_TRUNK_FLASH_M5], (int64_t)n_pairs * 2 * n_splits, 128, 128, a_fa, 19) != PM_OK) {
                return PM_DEVICE;
            }
        }
        gl_barrier(e, batch);
        if (need_host_reduce) {
            int rd_emit_i8 = need_o_f32 ? 0 : 1;
            int rd_eo = (!e->m5_tm64_ok && rd_emit_i8 && n_tok == 1) ? 1 : 0;
            PmArg a_rd[15] = {
                arg_i(n_tok), arg_i(QH), arg_i(n_splits), arg_i(qkvg_dim), arg_i(gate_off),
                arg_i(rd_emit_i8), arg_i(rd_eo),
                arg_v(e->part_out_buf, 0, (int64_t)n_tok * QH * n_splits * 128),
                arg_v(e->part_ml_buf, 0, (int64_t)n_tok * QH * n_splits * 2),
                arg_v(e->qkvg_buf, 0, (int64_t)n_tok * qkvg_dim),
                arg_v(e->attn_out_buf, 0, rd_emit_i8 ? 1 : (int64_t)n_tok * q_dim),
                arg_v(e->act_qs_buf, 0, rd_emit_i8 ? (int64_t)n_tok * q_dim : 1),
                arg_v(e->act_eo_buf, 0, rd_eo ? (int64_t)q_blocks * 32 : 8),
                arg_v(e->act_ds_buf, 0, rd_emit_i8 ? q_blocks : 1),
                arg_v(e->act_sum_buf, 0, rd_emit_i8 ? q_blocks : 1)
            };
            if (pm_launch(batch, e->kernels[K_ATTN_TRUNK_REDUCE], (int64_t)n_tok * QH, 32, 128, a_rd, 15) != PM_OK) {
                return PM_DEVICE;
            }
            gl_barrier(e, batch);
        }

        /* Quantize attn_out -> INT8 + wo + optional LoRA + post_attn_norm */
        if (!fuse_i8) {
            if (gl_launch_quant_i8(e, batch, e->attn_out_buf, 0, n_tok, q_dim) != PM_OK) return PM_DEVICE;
            gl_barrier(e, batch);
        }
        if (gl_launch_i4b_proj(e, batch, e->trunk_buf, &L->attn_output, D, q_dim, n_tok, e->wo_buf) != PM_OK) return PM_DEVICE;
        gl_barrier(e, batch);
        if (lp && lp->layer_has_o[il]) {
            if (gl_launch_lora_slot_metal(e, batch, &lp->slots[il][GL_LORA_O], n_tok, e->attn_out_buf, 0, D, e->wo_buf) != PM_OK) {
                return PM_DEVICE;
            }
        }

        int need_ffn_u = (lp && lp->layer_has_ffn13[il]) ? 1 : 0;
        if (need_ffn_u) {
            if (gl_launch_postnorm_res_prenorm_i8(e, batch, e->wo_buf, &L->post_attn_norm,
                                                  e->h_buf, e->ffn_in_buf, -1, 0,
                                                  0, &L->ffn_norm, n_tok, D) != PM_OK) return PM_DEVICE;
            gl_barrier(e, batch);
            if (gl_launch_rmsnorm_i8(e, batch, e->ffn_in_buf, 0, e->trunk_buf, &L->ffn_norm,
                                     n_tok, D, 1 /* write_f32 */, i8_mode, e->rms_eps) != PM_OK) return PM_DEVICE;
        } else {
            if (gl_launch_postnorm_res_prenorm_i8(e, batch, e->wo_buf, &L->post_attn_norm,
                                                  e->h_buf, e->ffn_in_buf, -1 /* tap_slot */, 0,
                                                  i8_mode /* do_prenorm */, &L->ffn_norm, n_tok, D) != PM_OK) return PM_DEVICE;
        }
        gl_barrier(e, batch);

        /* Fused [w1 ; w3] (`[39936, 6656]`) + optional LoRA + Fused SwiGLU->INT8 + ffn_down */
        if (gl_launch_i4b_proj(e, batch, e->trunk_buf, &L->ffn_13, w13_dim, D, n_tok, e->w13_buf) != PM_OK) return PM_DEVICE;
        gl_barrier(e, batch);
        if (lp && lp->layer_has_ffn13[il]) {
            if (gl_launch_lora_slot_metal(e, batch, &lp->slots[il][GL_LORA_GATE], n_tok, e->u_buf, 0, w13_dim, e->w13_buf) != PM_OK ||
                gl_launch_lora_slot_metal(e, batch, &lp->slots[il][GL_LORA_UP], n_tok, e->u_buf, H, w13_dim, e->w13_buf) != PM_OK) {
                return PM_DEVICE;
            }
        }
        {
            int ff_blocks = n_tok * (H >> 7);
            int emit_eo = (!e->m5_tm64_ok && n_tok == 1) ? 1 : 0;
            if (is_fq4) {
                PmArg a_sw[9] = {
                    arg_i(H), arg_i(1 /* interleaved */), arg_i(emit_eo),
                    arg_v(e->w13_buf, 0, (int64_t)n_tok * w13_dim),
                    arg_v(e->w13_buf, 0, 1),
                    arg_v(e->act_qs_buf, 0, (int64_t)n_tok * H),
                    arg_v(e->act_eo_buf, 0, emit_eo ? (int64_t)ff_blocks * 32 : 8),
                    arg_v(e->act_ds_buf, 0, ff_blocks),
                    arg_v(e->act_sum_buf, 0, ff_blocks)
                };
                if (pm_launch(batch, e->kernels[K_SWIGLU_ROW_I8], n_tok, 256, 256, a_sw, 9) != PM_OK) {
                    return PM_DEVICE;
                }
            } else if (!emit_eo && e->m5_prefill_ok && (H & 127) == 0) {
                if (pm_m5_encode_swiglu_f32_i8(batch, ff_blocks, H, e->w13_buf,
                                               e->act_qs_buf, e->act_ds_buf, e->act_sum_buf) != PM_OK) {
                    return PM_DEVICE;
                }
            } else {
                PmArg a_sw[9] = {
                    arg_i(ff_blocks), arg_i(H /* interleaved_h */), arg_i(emit_eo),
                    arg_v(e->w13_buf, 0, (int64_t)n_tok * w13_dim),
                    arg_v(e->w13_buf, 0, 1),
                    arg_v(e->act_qs_buf, 0, (int64_t)n_tok * H),
                    arg_v(e->act_eo_buf, 0, emit_eo ? (int64_t)ff_blocks * 32 : 8),
                    arg_v(e->act_ds_buf, 0, ff_blocks),
                    arg_v(e->act_sum_buf, 0, ff_blocks)
                };
                if (pm_launch(batch, e->kernels[K_SWIGLU_F32_I8], (ff_blocks + 7) / 8, 256, 256, a_sw, 9) != PM_OK) {
                    return PM_DEVICE;
                }
            }
        }
        gl_barrier(e, batch);
        if (gl_launch_i4b_proj(e, batch, e->trunk_buf, &L->ffn_down, D, H, n_tok, e->ffn_down_buf) != PM_OK) return PM_DEVICE;
        gl_barrier(e, batch);

        /* Fused (post_ffw_norm + residual + optional next-layer tap + next attn_norm or output_norm -> INT8) */
        if (il + 1 < e->n_layers) {
            int next_tap = record_taps ? gl_tap_slot_of(e, il + 1) : -1;
            int next_need_u = (lp && lp->layer_has_qkv[il + 1]) ? 1 : 0;
            if (next_need_u) {
                if (gl_launch_postnorm_res_prenorm_i8(e, batch, e->ffn_down_buf, &L->post_ffw_norm,
                                                      e->ffn_in_buf, e->h_buf, next_tap, taps_byte_off,
                                                      0, &e->layers[il + 1].attn_norm, n_tok, D) != PM_OK) return PM_DEVICE;
                gl_barrier(e, batch);
                if (gl_launch_rmsnorm_i8(e, batch, e->h_buf, 0, e->trunk_buf, &e->layers[il + 1].attn_norm,
                                         n_tok, D, 1 /* write_f32 */, i8_mode, e->rms_eps) != PM_OK) return PM_DEVICE;
            } else {
                if (gl_launch_postnorm_res_prenorm_i8(e, batch, e->ffn_down_buf, &L->post_ffw_norm,
                                                      e->ffn_in_buf, e->h_buf, next_tap, taps_byte_off,
                                                      i8_mode /* do_prenorm */, &e->layers[il + 1].attn_norm,
                                                      n_tok, D) != PM_OK) return PM_DEVICE;
            }
        } else {
            int fuse_out_norm = ((logits_mode == 2) || (logits_mode == 1 && n_tok == 1)) ? i8_mode : 0;
            if (gl_launch_postnorm_res_prenorm_i8(e, batch, e->ffn_down_buf, &L->post_ffw_norm,
                                                  e->ffn_in_buf, e->h_buf, -1, 0,
                                                  fuse_out_norm, &e->output_norm,
                                                  n_tok, D) != PM_OK) return PM_DEVICE;
        }
        gl_barrier(e, batch);
    }

    if (logits_mode == 1) {
        /* Last token only -> row 0 of logits_buf */
        if (n_tok > 1) {
            int64_t last_f32_off = (int64_t)(n_tok - 1) * D * 4;
            if (gl_launch_rmsnorm_i8(e, batch, e->h_buf, last_f32_off, e->trunk_buf, &e->output_norm,
                                     1, D, 0 /* write_f32 */, i8_mode /* emit_i8 */, e->rms_eps) != PM_OK) return PM_DEVICE;
            gl_barrier(e, batch);
        }
        if (gl_launch_i4b_proj(e, batch, e->trunk_buf, &e->output, e->vocab_size, D, 1, e->logits_buf) != PM_OK) return PM_DEVICE;
        gl_barrier(e, batch);
        if (e->m5_tm64_ok) {
            if (pm_m5_encode_logits_softcap_topk(batch, 1, e->vocab_size, 1, write_logits, e->logit_scale, e->logit_softcap,
                                                 e->logits_buf, e->top_ids_buf, e->top_vals_buf) != PM_OK) return PM_DEVICE;
        } else {
            PmArg a_lg[8] = {
                arg_i(e->vocab_size), arg_i(1), arg_i(write_logits), arg_f(e->logit_scale), arg_f(e->logit_softcap),
                arg_v(e->logits_buf, 0, e->vocab_size),
                arg_v(e->top_ids_buf, 0, 16),
                arg_v(e->top_vals_buf, 0, 16)
            };
            if (pm_launch(batch, e->kernels[K_LOGITS_SOFTCAP_TOPK], 1, 256, 256, a_lg, 8) != PM_OK) return PM_DEVICE;
        }
        gl_barrier(e, batch);
    } else if (logits_mode == 2) {
        /* All n_tok (<= 16) rows already quantized via fused output_norm in layer 51! */
        if (gl_launch_i4b_proj(e, batch, e->trunk_buf, &e->output, e->vocab_size, D, n_tok, e->logits_buf) != PM_OK) return PM_DEVICE;
        gl_barrier(e, batch);
        if (e->m5_tm64_ok) {
            if (pm_m5_encode_logits_softcap_topk(batch, n_tok, e->vocab_size, 1, write_logits, e->logit_scale, e->logit_softcap,
                                                 e->logits_buf, e->top_ids_buf, e->top_vals_buf) != PM_OK) return PM_DEVICE;
        } else {
            PmArg a_lg[8] = {
                arg_i(e->vocab_size), arg_i(1), arg_i(write_logits), arg_f(e->logit_scale), arg_f(e->logit_softcap),
                arg_v(e->logits_buf, 0, (int64_t)n_tok * e->vocab_size),
                arg_v(e->top_ids_buf, 0, (int64_t)n_tok * 16),
                arg_v(e->top_vals_buf, 0, (int64_t)n_tok * 16)
            };
            if (pm_launch(batch, e->kernels[K_LOGITS_SOFTCAP_TOPK], n_tok, 256, 256, a_lg, 8) != PM_OK) return PM_DEVICE;
        }
        gl_barrier(e, batch);
    }
    return PM_OK;
}

static PmStatus gl_encode_trunk(GlMetalEngine *e, PmBatch batch,
                                int pos0, int n_tok, int record_taps, int taps_row_off,
                                int logits_mode, int write_logits) {
    return gl_encode_trunk_ex(e, batch, pos0, n_tok, 0, 0, record_taps, taps_row_off, logits_mode, write_logits);
}

/* ---- Parallel Q4_K -> M5 `int4b_format` (`GK = 32`, `has_dmin = 1`) Repacker & Row Concatenator ---- */
typedef struct {
    GlTensor       *t;
    int             repack_i4b;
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
    int            use_tm64;
    atomic_int     next_unit;
} GlPackCtx;

static void gl_repack_i4b_rows(const uint8_t *src_tensor,
                               uint8_t *dst_qs, uint16_t *dst_ds, uint16_t *dst_mn,
                               int cols, int dst_row_off, int r_beg, int r_end) {
    int n_sb = cols >> 8;
    int bpr128 = cols >> 7;
    size_t src_row_bytes = (size_t)n_sb * 144u;
    size_t dst_row_qs = (size_t)(cols >> 1);
    for (int r = r_beg; r < r_end; r++) {
        int dr = dst_row_off + r;
        const uint8_t *srow = src_tensor + (size_t)r * src_row_bytes;
        uint8_t *qrow = dst_qs + (size_t)dr * dst_row_qs;
        uint16_t *drow = dst_ds + (size_t)dr * (size_t)bpr128;
        uint16_t *mrow = dst_mn + (size_t)dr * (size_t)bpr128;
        for (int sb = 0; sb < n_sb; sb++) {
            const uint8_t *wb = srow + (size_t)sb * 144u;
            __fp16 d_h, dmin_h;
            memcpy(&d_h, wb, 2);
            memcpy(&dmin_h, wb + 2, 2);
            float d = (float)d_h;
            float dmin = (float)dmin_h;
            const uint8_t *sc_bytes = wb + 4;
            uint32_t sc_arr[8], mn_arr[8];
            for (int is = 0; is < 8; is++) {
                if (is < 4) {
                    sc_arr[is] = sc_bytes[is] & 63u;
                    mn_arr[is] = sc_bytes[4 + is] & 63u;
                } else {
                    int k = is - 4;
                    sc_arr[is] = (sc_bytes[8 + k] & 15u) | ((sc_bytes[k] >> 6u) << 4u);
                    mn_arr[is] = (sc_bytes[8 + k] >> 4u) | ((sc_bytes[4 + k] >> 6u) << 4u);
                }
            }
            for (int h128 = 0; h128 < 2; h128++) {
                int ib0 = h128 * 4;
                int blk128 = sb * 2 + h128;
                uint32_t s0 = sc_arr[ib0], m0 = mn_arr[ib0];
                if (sc_arr[ib0 + 1] == s0 && sc_arr[ib0 + 2] == s0 && sc_arr[ib0 + 3] == s0 &&
                    mn_arr[ib0 + 1] == m0 && mn_arr[ib0 + 2] == m0 && mn_arr[ib0 + 3] == m0) {
                    __fp16 dw_h = (__fp16)(d * (float)s0);
                    float dw = (float)dw_h;
                    __fp16 wm_h = (__fp16)(dmin * (float)m0 - 8.0f * dw);
                    memcpy(&drow[blk128], &dw_h, 2);
                    memcpy(&mrow[blk128], &wm_h, 2);
                    for (int sub = 0; sub < 4; sub++) {
                        int is = ib0 + sub;
                        const uint8_t *qs_g = wb + 16 + (is >> 1) * 32;
                        uint32_t sh = (uint32_t)((is & 1) * 4);
                        uint8_t *qdst = qrow + (sb * 8 + is) * 16;
                        for (int kp = 0; kp < 16; kp++) {
                            uint8_t lo = (qs_g[kp * 2 + 0] >> sh) & 0x0Fu;
                            uint8_t hi = (qs_g[kp * 2 + 1] >> sh) & 0x0Fu;
                            qdst[kp] = (uint8_t)((lo | (hi << 4u)) ^ 0x88u);
                        }
                    }
                } else {
                    float wv[128];
                    float min_v = 1e30f, max_v = -1e30f;
                    for (int sub = 0; sub < 4; sub++) {
                        int is = ib0 + sub;
                        float ds = d * (float)sc_arr[is];
                        float ms = dmin * (float)mn_arr[is];
                        const uint8_t *qs_g = wb + 16 + (is >> 1) * 32;
                        uint32_t sh = (uint32_t)((is & 1) * 4);
                        for (int l = 0; l < 32; l++) {
                            float v = ds * (float)((qs_g[l] >> sh) & 0x0Fu) - ms;
                            wv[sub * 32 + l] = v;
                            if (v < min_v) min_v = v;
                            if (v > max_v) max_v = v;
                        }
                    }
                    __fp16 dw_h = (__fp16)((max_v > min_v) ? ((max_v - min_v) / 15.0f) : 0.0f);
                    float dw = (float)dw_h;
                    float inv_dw = (dw > 0.0f) ? (1.0f / dw) : 0.0f;
                    __fp16 wm_h = (__fp16)(-min_v - 8.0f * dw);
                    memcpy(&drow[blk128], &dw_h, 2);
                    memcpy(&mrow[blk128], &wm_h, 2);
                    uint8_t *qdst = qrow + blk128 * 64;
                    for (int kp = 0; kp < 64; kp++) {
                        int q0 = (int)((wv[kp * 2 + 0] - min_v) * inv_dw + 0.5f);
                        int q1 = (int)((wv[kp * 2 + 1] - min_v) * inv_dw + 0.5f);
                        if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                        if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                        qdst[kp] = (uint8_t)((q0 | (q1 << 4)) ^ 0x88);
                    }
                }
            }
        }
    }
}

static void gl_repack_i4b_rows_tm64(const uint8_t *src_tensor,
                                    uint8_t *dst_qs, uint32_t *dst_wdm,
                                    int cols, int dst_row_off, int r_beg, int r_end) {
    int n_sb = cols >> 8;
    int bpr128 = cols >> 7;
    size_t src_row_bytes = (size_t)n_sb * 144u;
    for (int r = r_beg; r < r_end; r++) {
        int dr = dst_row_off + r;
        int rt64 = dr >> 6;
        int r_in = dr & 63;
        const uint8_t *srow = src_tensor + (size_t)r * src_row_bytes;
        uint8_t *qt_base = dst_qs + (size_t)rt64 * (size_t)bpr128 * 4096u + (size_t)r_in * 16u;
        uint32_t *dm_base = dst_wdm + (size_t)rt64 * (size_t)bpr128 * 64u + (size_t)r_in;
        for (int sb = 0; sb < n_sb; sb++) {
            const uint8_t *wb = srow + (size_t)sb * 144u;
            __fp16 d_h, dmin_h;
            memcpy(&d_h, wb, 2);
            memcpy(&dmin_h, wb + 2, 2);
            float d = (float)d_h;
            float dmin = (float)dmin_h;
            const uint8_t *sc_bytes = wb + 4;
            uint32_t sc_arr[8], mn_arr[8];
            for (int is = 0; is < 8; is++) {
                if (is < 4) {
                    sc_arr[is] = sc_bytes[is] & 63u;
                    mn_arr[is] = sc_bytes[4 + is] & 63u;
                } else {
                    int k = is - 4;
                    sc_arr[is] = (sc_bytes[8 + k] & 15u) | ((sc_bytes[k] >> 6u) << 4u);
                    mn_arr[is] = (sc_bytes[8 + k] >> 4u) | ((sc_bytes[4 + k] >> 6u) << 4u);
                }
            }
            for (int h128 = 0; h128 < 2; h128++) {
                int ib0 = h128 * 4;
                int blk128 = sb * 2 + h128;
                uint32_t s0 = sc_arr[ib0], m0 = mn_arr[ib0];
                uint8_t *qblk = qt_base + (size_t)blk128 * 4096u;
                if (sc_arr[ib0 + 1] == s0 && sc_arr[ib0 + 2] == s0 && sc_arr[ib0 + 3] == s0 &&
                    mn_arr[ib0 + 1] == m0 && mn_arr[ib0 + 2] == m0 && mn_arr[ib0 + 3] == m0) {
                    __fp16 dw_h = (__fp16)(d * (float)s0);
                    float dw = (float)dw_h;
                    __fp16 wm_h = (__fp16)(dmin * (float)m0 - 8.0f * dw);
                    uint16_t dw_u = 0, wm_u = 0;
                    memcpy(&dw_u, &dw_h, 2);
                    memcpy(&wm_u, &wm_h, 2);
                    dm_base[(size_t)blk128 * 64u] = (uint32_t)dw_u | ((uint32_t)wm_u << 16u);
                    for (int sub = 0; sub < 4; sub++) {
                        int is = ib0 + sub;
                        const uint8_t *qs_g = wb + 16 + (is >> 1) * 32;
                        uint32_t sh = (uint32_t)((is & 1) * 4);
                        uint8_t *qdst = qblk + (size_t)sub * 1024u;
                        for (int kp = 0; kp < 16; kp++) {
                            uint8_t lo = (qs_g[kp * 2 + 0] >> sh) & 0x0Fu;
                            uint8_t hi = (qs_g[kp * 2 + 1] >> sh) & 0x0Fu;
                            qdst[kp] = (uint8_t)((lo | (hi << 4u)) ^ 0x88u);
                        }
                    }
                } else {
                    float wv[128];
                    float min_v = 1e30f, max_v = -1e30f;
                    for (int sub = 0; sub < 4; sub++) {
                        int is = ib0 + sub;
                        float ds = d * (float)sc_arr[is];
                        float ms = dmin * (float)mn_arr[is];
                        const uint8_t *qs_g = wb + 16 + (is >> 1) * 32;
                        uint32_t sh = (uint32_t)((is & 1) * 4);
                        for (int l = 0; l < 32; l++) {
                            float v = ds * (float)((qs_g[l] >> sh) & 0x0Fu) - ms;
                            wv[sub * 32 + l] = v;
                            if (v < min_v) min_v = v;
                            if (v > max_v) max_v = v;
                        }
                    }
                    __fp16 dw_h = (__fp16)((max_v > min_v) ? ((max_v - min_v) / 15.0f) : 0.0f);
                    float dw = (float)dw_h;
                    float inv_dw = (dw > 0.0f) ? (1.0f / dw) : 0.0f;
                    __fp16 wm_h = (__fp16)(-min_v - 8.0f * dw);
                    uint16_t dw_u = 0, wm_u = 0;
                    memcpy(&dw_u, &dw_h, 2);
                    memcpy(&wm_u, &wm_h, 2);
                    dm_base[(size_t)blk128 * 64u] = (uint32_t)dw_u | ((uint32_t)wm_u << 16u);
                    for (int sub = 0; sub < 4; sub++) {
                        uint8_t *qdst = qblk + (size_t)sub * 1024u;
                        for (int kp = 0; kp < 16; kp++) {
                            int idx = (sub * 16 + kp) * 2;
                            int q0 = (int)((wv[idx + 0] - min_v) * inv_dw + 0.5f);
                            int q1 = (int)((wv[idx + 1] - min_v) * inv_dw + 0.5f);
                            if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                            if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                            qdst[kp] = (uint8_t)((q0 | (q1 << 4)) ^ 0x88);
                        }
                    }
                }
            }
        }
    }
}

static void gl_repack_bf16_rows_tm32(const uint16_t *src_bf16, uint16_t *dst_bf16,
                                     int cols, int r_beg, int r_end) {
    int k_tiles = cols >> 5;
    for (int r = r_beg; r < r_end; r++) {
        int rt32 = r >> 5, r_in = r & 31;
        const uint16_t *srow = src_bf16 + (size_t)r * (size_t)cols;
        uint16_t *dt_base = dst_bf16 + (size_t)rt32 * (size_t)k_tiles * 1024u + (size_t)r_in * 32u;
        for (int s = 0; s < k_tiles; s++) {
            memcpy(dt_base + (size_t)s * 1024u, srow + (size_t)s * 32u, 64u);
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
        if (jb->repack_i4b == 0) {
            memcpy(ctx->dst_base + jb->dst_qs_off, ctx->src_base + jb->src_off, (size_t)jb->src_bytes);
        } else if (jb->repack_i4b == 2) {
            int cols = (int)jb->t->dims[0];
            gl_repack_bf16_rows_tm32((const uint16_t *)(ctx->src_base + un->src_off),
                                     (uint16_t *)(ctx->dst_base + jb->dst_qs_off),
                                     cols, un->r_beg, un->r_end);
        } else if (ctx->use_tm64) {
            int cols = (int)jb->t->dims[0];
            gl_repack_i4b_rows_tm64(ctx->src_base + un->src_off,
                                    ctx->dst_base + jb->dst_qs_off,
                                    (uint32_t *)(ctx->dst_base + jb->dst_ds_off),
                                    cols, un->dst_row_off, un->r_beg, un->r_end);
        } else {
            int cols = (int)jb->t->dims[0];
            gl_repack_i4b_rows(ctx->src_base + un->src_off,
                               ctx->dst_base + jb->dst_qs_off,
                               (uint16_t *)(ctx->dst_base + jb->dst_ds_off),
                               (uint16_t *)(ctx->dst_base + jb->dst_mn_off),
                               cols, un->dst_row_off, un->r_beg, un->r_end);
        }
    }
    return NULL;
}

static int gl_pack_gguf_to_metal(GlPackJob *jobs, int n_jobs, const uint8_t *src_map, int use_tm64,
                                 PmBuffer *out_buf, size_t *out_bytes, char *err, size_t err_cap) {
    uint64_t cur_off = 0;
    int max_units = 0;
    for (int i = 0; i < n_jobs; i++) {
        GlTensor *t = jobs[i].t;
        cur_off = (cur_off + 63ull) & ~63ull;
        jobs[i].dst_qs_off = cur_off;
        if (jobs[i].repack_i4b == 1) {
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
            t->dims[0] = cols;
            t->dims[1] = tot_rows;
            t->ndims = 2;
            t->present = 1;
            uint64_t pad_rows = use_tm64 ? ((tot_rows + 63ull) & ~63ull) : tot_rows;
            uint64_t bpr = cols >> 7;
            uint64_t qs_b = pad_rows * (cols >> 1);
            uint64_t ds_b = pad_rows * bpr * 2ull;
            jobs[i].qs_bytes = qs_b;
            cur_off += qs_b;
            cur_off = (cur_off + 63ull) & ~63ull;
            jobs[i].dst_ds_off = cur_off;
            if (use_tm64) {
                cur_off += ds_b * 2ull;
                jobs[i].dst_mn_off = 0;
            } else {
                cur_off += ds_b;
                cur_off = (cur_off + 63ull) & ~63ull;
                jobs[i].dst_mn_off = cur_off;
                cur_off += ds_b;
            }
        } else if (jobs[i].repack_i4b == 2) {
            uint64_t cols = t->dims[0];
            uint64_t rows = t->dims[1];
            uint64_t pad_rows = (rows + 31ull) & ~31ull;
            uint64_t bf_b = pad_rows * cols * 2ull;
            jobs[i].src_off = t->offset;
            jobs[i].src_bytes = t->nbytes;
            jobs[i].qs_bytes = bf_b;
            jobs[i].dst_ds_off = 0;
            jobs[i].dst_mn_off = 0;
            cur_off += bf_b;
            max_units += (int)((rows + 511ull) / 512ull);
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
    size_t total = (size_t)((cur_off + 4095ull) & ~4095ull);
    if (pm_alloc_unset(total, out_buf) != PM_OK) {
        if (err) snprintf(err, err_cap, "Metal weight pack alloc failed (%0.2f GiB): %s",
                          (double)total / (1024.0 * 1024.0 * 1024.0), pm_log());
        return -1;
    }
    GlPackUnit *units = (GlPackUnit *)calloc((size_t)(max_units + 1), sizeof(GlPackUnit));
    if (!units) return -1;
    int nu = 0;
    for (int i = 0; i < n_jobs; i++) {
        if (jobs[i].repack_i4b == 0) {
            units[nu].job_idx = i;
            nu++;
        } else if (jobs[i].repack_i4b == 2) {
            int srows = (int)jobs[i].t->dims[1];
            uint64_t soff = jobs[i].src_off;
            for (int r0 = 0; r0 < srows; r0 += 512) {
                int r1 = r0 + 512;
                if (r1 > srows) r1 = srows;
                units[nu].job_idx = i;
                units[nu].src_off = soff;
                units[nu].dst_row_off = 0;
                units[nu].r_beg = r0;
                units[nu].r_end = r1;
                nu++;
            }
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
    ctx.dst_base = (uint8_t *)pm_contents(*out_buf);
    ctx.jobs = jobs;
    ctx.units = units;
    ctx.n_units = nu;
    ctx.use_tm64 = use_tm64;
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
    pm_mark_readonly(*out_buf);
    if (out_bytes) *out_bytes = total;
    return 0;
}

/* Pack `fractional_q4` (`gs = 256`: `weight_packed`, `weight_scale`, `weight_offset`) into M5 `int4b_format` (`tm64` or row-major). */
static int gl_st_pack_fq4_metal(const GlStArchive *ar, const char *const *prefixes, const int *unperm_heads, int n_srcs,
                                int cols, int use_tm64, int as_embed_table,
                                uint8_t *dst_base, GlTensor *out_t, uint64_t *io_off,
                                char *err, size_t err_cap) {
    uint64_t cur = (*io_off + 63ull) & ~63ull;
    int ng = cols >> 8;
    int bpr128 = cols >> 7;
    int tot_rows = 0;
    const GlStEntry *ep[4], *es[4], *eo[4];
    for (int s = 0; s < n_srcs; s++) {
        char kp[160], ks[160], ko[160];
        snprintf(kp, sizeof(kp), "%s.weight_packed", prefixes[s]);
        snprintf(ks, sizeof(ks), "%s.weight_scale",  prefixes[s]);
        snprintf(ko, sizeof(ko), "%s.weight_offset", prefixes[s]);
        ep[s] = gl_st_find(ar, kp);
        es[s] = gl_st_find(ar, ks);
        eo[s] = gl_st_find(ar, ko);
        if (!ep[s] || !es[s] || !eo[s] || ep[s]->ndims != 2 || ep[s]->shape[1] != cols / 2 ||
            es[s]->shape[0] != ep[s]->shape[0] || es[s]->shape[1] != ng ||
            eo[s]->shape[0] != ep[s]->shape[0] || eo[s]->shape[1] != ng) {
            if (err) snprintf(err, err_cap, "missing or invalid fractional_q4 tensor '%s'", prefixes[s]);
            return -1;
        }
#if defined(GL_HAS_COAX_CONFIG)
        {
            coax_t_GlFq4TensorSpec fsp;
            fsp.rows          = (int64_t)ep[s]->shape[0];
            fsp.cols          = (int64_t)cols;
            fsp.packed_cols   = (int64_t)ep[s]->shape[1];
            fsp.scale_cols    = (int64_t)es[s]->shape[1];
            fsp.group_size    = 256;
            fsp.kv_group_size = 32;
            fsp.act_bits      = 8;
            fsp.act_clamp     = 127;
            if (gl_admit_fq4_tensor(fsp) != COAX_GlStatus_ok) {
                if (err) snprintf(err, err_cap, "Coax gl_admit_fq4_tensor refused '%s'", prefixes[s]);
                return -1;
            }
        }
#endif
        tot_rows += (int)ep[s]->shape[0];
    }

    memset(out_t, 0, sizeof(*out_t));
    out_t->present = 1;
    out_t->ndims = 2;
    out_t->dims[0] = (uint64_t)cols;
    out_t->dims[1] = (uint64_t)tot_rows;

    if (as_embed_table) {
        uint64_t qs_b = (uint64_t)tot_rows * (uint64_t)(cols >> 1);
        uint64_t so_b = (uint64_t)tot_rows * (uint64_t)ng * 4ull;
        out_t->type = GL_DTYPE_FQ4_METAL;
        out_t->offset = cur;
        out_t->nbytes = qs_b;
        cur += qs_b;
        cur = (cur + 63ull) & ~63ull;
        out_t->ds_off = cur;
        cur += so_b;
        if (dst_base) {
            const uint8_t *sp = gl_st_ptr(ar, ep[0], NULL);
            const uint16_t *ss = (const uint16_t *)gl_st_ptr(ar, es[0], NULL);
            const uint16_t *so = (const uint16_t *)gl_st_ptr(ar, eo[0], NULL);
            uint8_t *dq = dst_base + out_t->offset;
            uint32_t *dso = (uint32_t *)(dst_base + out_t->ds_off);
            for (size_t i = 0; i < (size_t)qs_b; i++) dq[i] = sp[i] ^ 0x88u;
            for (size_t i = 0; i < (size_t)tot_rows * (size_t)ng; i++) {
                dso[i] = (uint32_t)ss[i] | ((uint32_t)so[i] << 16);
            }
        }
        *io_off = cur;
        return 0;
    }

    uint64_t pad_rows = use_tm64 ? (((uint64_t)tot_rows + 63ull) & ~63ull) : (uint64_t)tot_rows;
    uint64_t qs_b = pad_rows * (uint64_t)(cols >> 1);
    uint64_t ds_b = pad_rows * (uint64_t)bpr128 * 2ull;
    out_t->type = GL_DTYPE_Q4_K;
    out_t->offset = cur;
    out_t->nbytes = qs_b;
    cur += qs_b;
    cur = (cur + 63ull) & ~63ull;
    out_t->ds_off = cur;
    if (use_tm64) {
        cur += ds_b * 2ull;
        out_t->mn_off = 0;
    } else {
        cur += ds_b;
        cur = (cur + 63ull) & ~63ull;
        out_t->mn_off = cur;
        cur += ds_b;
    }

    if (dst_base) {
        uint8_t *dst_qs = dst_base + out_t->offset;
        uint32_t *dst_wdm = use_tm64 ? (uint32_t *)(dst_base + out_t->ds_off) : NULL;
        uint16_t *dst_ds  = use_tm64 ? NULL : (uint16_t *)(dst_base + out_t->ds_off);
        uint16_t *dst_mn  = use_tm64 ? NULL : (uint16_t *)(dst_base + out_t->mn_off);
        if (pad_rows > (uint64_t)tot_rows) {
            memset(dst_qs, 0x88, (size_t)qs_b);
            if (use_tm64) memset(dst_wdm, 0, (size_t)(ds_b * 2ull));
        }
        int row_acc = 0;
        size_t row_qb = (size_t)(cols >> 1);
        for (int s = 0; s < n_srcs; s++) {
            int srows = (int)ep[s]->shape[0];
            int uh = unperm_heads ? unperm_heads[s] : 0;
            const uint8_t  *sp = gl_st_ptr(ar, ep[s], NULL);
            const uint16_t *ss = (const uint16_t *)gl_st_ptr(ar, es[s], NULL);
            const uint16_t *so = (const uint16_t *)gl_st_ptr(ar, eo[s], NULL);
            for (int r_out = 0; r_out < srows; r_out++) {
                int r_src = r_out;
                if (uh > 0) {
                    int hd = srows / uh;
                    int h = r_out / hd, rem = r_out % hd;
                    int d = rem >> 1, half = rem & 1;
                    r_src = (h * 2 + half) * (hd >> 1) + d;
                }
                int dr = row_acc + r_out;
                const uint8_t  *sprow = sp + (size_t)r_src * row_qb;
                const uint16_t *ssrow = ss + (size_t)r_src * (size_t)ng;
                const uint16_t *sorow = so + (size_t)r_src * (size_t)ng;
                if (use_tm64) {
                    int rt64 = dr >> 6, r_in = dr & 63;
                    uint8_t  *qt_base = dst_qs + (size_t)rt64 * (size_t)bpr128 * 4096u + (size_t)r_in * 16u;
                    uint32_t *dm_base = dst_wdm + (size_t)rt64 * (size_t)bpr128 * 64u + (size_t)r_in;
                    for (int g = 0; g < ng; g++) {
                        uint16_t dw_u = ssrow[g];
                        float sc = gl_st_f16_to_f32(dw_u);
                        float ow = gl_st_f16_to_f32(sorow[g]);
                        __fp16 wm_h = (__fp16)(-(ow + 8.0f) * sc);
                        uint16_t wm_u = 0;
                        memcpy(&wm_u, &wm_h, 2);
                        uint32_t dm_val = (uint32_t)dw_u | ((uint32_t)wm_u << 16u);
                        for (int h128 = 0; h128 < 2; h128++) {
                            int blk128 = g * 2 + h128;
                            dm_base[(size_t)blk128 * 64u] = dm_val;
                            uint8_t *qblk = qt_base + (size_t)blk128 * 4096u;
                            const uint8_t *sq = sprow + (size_t)blk128 * 64u;
                            for (int sub = 0; sub < 4; sub++) {
                                uint8_t *qdst = qblk + (size_t)sub * 1024u;
                                for (int kp = 0; kp < 16; kp++) {
                                    qdst[kp] = sq[sub * 16 + kp] ^ 0x88u;
                                }
                            }
                        }
                    }
                } else {
                    uint8_t  *qrow = dst_qs + (size_t)dr * row_qb;
                    uint16_t *drow = dst_ds + (size_t)dr * (size_t)bpr128;
                    uint16_t *mrow = dst_mn + (size_t)dr * (size_t)bpr128;
                    for (size_t kp = 0; kp < row_qb; kp++) qrow[kp] = sprow[kp] ^ 0x88u;
                    for (int g = 0; g < ng; g++) {
                        uint16_t dw_u = ssrow[g];
                        float sc = gl_st_f16_to_f32(dw_u);
                        float ow = gl_st_f16_to_f32(sorow[g]);
                        __fp16 wm_h = (__fp16)(-(ow + 8.0f) * sc);
                        uint16_t wm_u = 0;
                        memcpy(&wm_u, &wm_h, 2);
                        drow[g * 2 + 0] = dw_u; drow[g * 2 + 1] = dw_u;
                        mrow[g * 2 + 0] = wm_u; mrow[g * 2 + 1] = wm_u;
                    }
                }
            }
            row_acc += srows;
        }
    }
    *io_off = cur;
    return 0;
}

static int gl_st_pack_bf16_metal(const GlStArchive *ar, const char *name, int unperm_heads, int use_tm32,
                                 uint8_t *dst_base, GlTensor *out_t, uint64_t *io_off,
                                 char *err, size_t err_cap) {
    const GlStEntry *ent = gl_st_find(ar, name);
    if (!ent || ent->ndims != 2 || ent->dtype != GL_ST_BF16) {
        if (err) snprintf(err, err_cap, "missing BF16 tensor '%s'", name);
        return -1;
    }
    int rows = (int)ent->shape[0];
    int cols = (int)ent->shape[1];
    uint64_t pad_rows = use_tm32 ? (((uint64_t)rows + 31ull) & ~31ull) : (uint64_t)rows;
    uint64_t cur = (*io_off + 63ull) & ~63ull;
    uint64_t nb = pad_rows * (uint64_t)cols * 2ull;
    memset(out_t, 0, sizeof(*out_t));
    out_t->present = 1;
    out_t->type = GL_DTYPE_BF16;
    out_t->ndims = 2;
    out_t->dims[0] = (uint64_t)cols;
    out_t->dims[1] = (uint64_t)rows;
    out_t->offset = cur;
    out_t->nbytes = nb;
    if (dst_base) {
        const uint16_t *src = (const uint16_t *)gl_st_ptr(ar, ent, NULL);
        uint16_t *dst = (uint16_t *)(dst_base + cur);
        if (pad_rows > (uint64_t)rows) memset(dst, 0, (size_t)nb);
        uint16_t *unp = NULL;
        if (unperm_heads > 0) {
            unp = (uint16_t *)malloc((size_t)rows * (size_t)cols * 2u);
            gl_unpermute_qk_rows(unp, src, unperm_heads, rows / unperm_heads, (size_t)cols * 2u);
            src = unp;
        }
        if (use_tm32) gl_repack_bf16_rows_tm32(src, dst, cols, 0, rows);
        else memcpy(dst, src, (size_t)rows * (size_t)cols * 2u);
        free(unp);
    }
    *io_off = cur + nb;
    return 0;
}

static int gl_upload_trunk_safetensors_metal(GlMetalEngine *e, const GlStArchive *ar, int wmode, char *err, size_t err_cap) {
    if (wmode != GL_WMODE_FQ4) {
        if (err) snprintf(err, err_cap, "Apple Metal Safetensors runtime supports Muse-Glimmer-1.5-30B-INT4 (fractional_q4); got wmode=%d", wmode);
        return -1;
    }
    int D = e->dim, H = e->hidden_dim, q_dim = e->n_heads * 128;
    const int unp_qkvg[4] = { e->n_heads, e->n_kv_heads, 0, 0 };
    const char *p_emb[1] = { "model.language_model.embed_tokens" };
    const char *p_lm[1]  = { "lm_head" };

    for (int pass = 0; pass < 2; pass++) {
        uint8_t *dst = (pass == 1) ? (uint8_t *)pm_contents(e->trunk_buf) : NULL;
        uint64_t cur = 0;
        if (gl_st_pack_fq4_metal(ar, p_emb, NULL, 1, D, e->m5_tm64_ok, 1, dst, &e->tok_embd, &cur, err, err_cap) != 0) return -1;

        cur = (cur + 63ull) & ~63ull;
        e->output_norm = (GlTensor){ cur, (uint64_t)D * 4ull, 0, 0, GL_DTYPE_F32, 1, { (uint64_t)D, 0, 0, 0 }, 1 };
        if (dst && gl_st_copy_vec_f32(ar, "model.language_model.norm.weight", (float *)(dst + cur), D, 0.0f) != 0) return -1;
        cur += (uint64_t)D * 4ull;

        if (gl_st_pack_fq4_metal(ar, p_lm, NULL, 1, D, e->m5_tm64_ok, 0, dst, &e->output, &cur, err, err_cap) != 0) return -1;

        float qnorm_synth[128], knorm_synth[128];
        for (int i = 0; i < 128; i++) { qnorm_synth[i] = 3.87f; knorm_synth[i] = 1.0f; }

        for (int il = 0; il < e->n_layers; il++) {
            GlTrunkLayer *L = &e->layers[il];
            char kn[128], pq[96], pk[96], pv[96], pg_a[96], po[96], pg_m[96], pu_m[96], pd_m[96];

            cur = (cur + 63ull) & ~63ull;
            L->attn_norm = (GlTensor){ cur, (uint64_t)D * 4ull, 0, 0, GL_DTYPE_F32, 1, { (uint64_t)D, 0, 0, 0 }, 1 };
            snprintf(kn, sizeof(kn), "model.language_model.layers.%d.input_layernorm.weight", il);
            if (dst && gl_st_copy_vec_f32(ar, kn, (float *)(dst + cur), D, 1.0f) != 0) return -1;
            cur += (uint64_t)D * 4ull;

            cur = (cur + 63ull) & ~63ull;
            L->attn_q_norm = (GlTensor){ cur, 512ull, 0, 0, GL_DTYPE_F32, 1, { 128, 0, 0, 0 }, 1 };
            if (dst) memcpy(dst + cur, qnorm_synth, 512);
            cur += 512ull;

            cur = (cur + 63ull) & ~63ull;
            L->attn_k_norm = (GlTensor){ cur, 512ull, 0, 0, GL_DTYPE_F32, 1, { 128, 0, 0, 0 }, 1 };
            if (dst) memcpy(dst + cur, knorm_synth, 512);
            cur += 512ull;

            cur = (cur + 63ull) & ~63ull;
            L->post_attn_norm = (GlTensor){ cur, (uint64_t)D * 4ull, 0, 0, GL_DTYPE_F32, 1, { (uint64_t)D, 0, 0, 0 }, 1 };
            snprintf(kn, sizeof(kn), "model.language_model.layers.%d.post_attention_layernorm.weight", il);
            if (dst && gl_st_copy_vec_f32(ar, kn, (float *)(dst + cur), D, 1.0f) != 0) return -1;
            cur += (uint64_t)D * 4ull;

            cur = (cur + 63ull) & ~63ull;
            L->ffn_norm = (GlTensor){ cur, (uint64_t)D * 4ull, 0, 0, GL_DTYPE_F32, 1, { (uint64_t)D, 0, 0, 0 }, 1 };
            snprintf(kn, sizeof(kn), "model.language_model.layers.%d.pre_feedforward_layernorm.weight", il);
            if (dst && gl_st_copy_vec_f32(ar, kn, (float *)(dst + cur), D, 1.0f) != 0) return -1;
            cur += (uint64_t)D * 4ull;

            cur = (cur + 63ull) & ~63ull;
            L->post_ffw_norm = (GlTensor){ cur, (uint64_t)D * 4ull, 0, 0, GL_DTYPE_F32, 1, { (uint64_t)D, 0, 0, 0 }, 1 };
            snprintf(kn, sizeof(kn), "model.language_model.layers.%d.post_feedforward_layernorm.weight", il);
            if (dst && gl_st_copy_vec_f32(ar, kn, (float *)(dst + cur), D, 1.0f) != 0) return -1;
            cur += (uint64_t)D * 4ull;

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

            if (gl_st_pack_fq4_metal(ar, pqkvg, unp_qkvg, 4, D, e->m5_tm64_ok, 0, dst, &L->attn_qkvg, &cur, err, err_cap) != 0) return -1;
            if (gl_st_pack_fq4_metal(ar, (const char *[]){ po }, NULL, 1, q_dim, e->m5_tm64_ok, 0, dst, &L->attn_output, &cur, err, err_cap) != 0) return -1;
            if (gl_st_pack_fq4_metal(ar, p13, NULL, 2, D, e->m5_tm64_ok, 0, dst, &L->ffn_13, &cur, err, err_cap) != 0) return -1;
            if (gl_st_pack_fq4_metal(ar, (const char *[]){ pd_m }, NULL, 1, H, e->m5_tm64_ok, 0, dst, &L->ffn_down, &cur, err, err_cap) != 0) return -1;
        }
        if (pass == 0) {
            size_t total = (size_t)((cur + 4095ull) & ~4095ull);
            if (pm_alloc_unset(total, &e->trunk_buf) != PM_OK) {
                if (err) snprintf(err, err_cap, "Metal Safetensors Trunk alloc failed (%0.2f GiB): %s",
                                  (double)total / (1024.0 * 1024.0 * 1024.0), pm_log());
                return -1;
            }
            e->trunk_file_size = total;
        }
    }
    pm_mark_readonly(e->trunk_buf);
    return 0;
}

static int gl_upload_dflash_safetensors_metal(GlMetalEngine *e, const GlStArchive *ar, int wmode, char *err, size_t err_cap) {
    if (wmode != GL_WMODE_FQ4) {
        if (err) snprintf(err, err_cap, "Apple Metal DFlash-2 Safetensors supports INT4-assistant; got wmode=%d", wmode);
        return -1;
    }
    int D = e->dim, H = e->hidden_dim, q_dim = e->n_heads * 128, enc_dim = 5 * D;
    const char *p_fc[1] = { "fc" };

    for (int pass = 0; pass < 2; pass++) {
        uint8_t *dst = (pass == 1) ? (uint8_t *)pm_contents(e->df_buf) : NULL;
        uint64_t cur = 0;
        if (gl_st_pack_fq4_metal(ar, p_fc, NULL, 1, enc_dim, e->m5_tm64_ok, 0, dst, &e->df_fc, &cur, err, err_cap) != 0) return -1;

        cur = (cur + 63ull) & ~63ull;
        e->df_enc_norm = (GlTensor){ cur, (uint64_t)D * 4ull, 0, 0, GL_DTYPE_F32, 1, { (uint64_t)D, 0, 0, 0 }, 1 };
        if (dst && gl_st_copy_vec_f32(ar, "hidden_norm.weight", (float *)(dst + cur), D, 0.0f) != 0) return -1;
        cur += (uint64_t)D * 4ull;

        cur = (cur + 63ull) & ~63ull;
        e->df_out_norm = (GlTensor){ cur, (uint64_t)D * 4ull, 0, 0, GL_DTYPE_F32, 1, { (uint64_t)D, 0, 0, 0 }, 1 };
        if (dst && gl_st_copy_vec_f32(ar, "norm.weight", (float *)(dst + cur), D, 0.0f) != 0) return -1;
        cur += (uint64_t)D * 4ull;

        if (gl_st_pack_bf16_metal(ar, "candidate_selector.hidden_projection.weight", 0, e->m5_tm64_ok, dst, &e->df_sel_hidden, &cur, err, err_cap) != 0) return -1;
        if (gl_st_pack_bf16_metal(ar, "candidate_selector.predecessor_codebook", 0, 0, dst, &e->df_sel_pred, &cur, err, err_cap) != 0) return -1;
        if (gl_st_pack_bf16_metal(ar, "candidate_selector.successor_codebook", 0, 0, dst, &e->df_sel_succ, &cur, err, err_cap) != 0) return -1;

        for (int dl = 0; dl < 5; dl++) {
            GlDFlashLayer *L = &e->df_layers[dl];
            char kn[128], pq[96], pk[96], pv[96], po[96], pg_m[96], pu_m[96], pd_m[96];

            cur = (cur + 63ull) & ~63ull;
            L->attn_norm = (GlTensor){ cur, (uint64_t)D * 4ull, 0, 0, GL_DTYPE_F32, 1, { (uint64_t)D, 0, 0, 0 }, 1 };
            snprintf(kn, sizeof(kn), "layers.%d.input_layernorm.weight", dl);
            if (dst && gl_st_copy_vec_f32(ar, kn, (float *)(dst + cur), D, 0.0f) != 0) return -1;
            cur += (uint64_t)D * 4ull;

            cur = (cur + 63ull) & ~63ull;
            L->attn_q_norm = (GlTensor){ cur, 512ull, 0, 0, GL_DTYPE_F32, 1, { 128, 0, 0, 0 }, 1 };
            snprintf(kn, sizeof(kn), "layers.%d.self_attn.q_norm.weight", dl);
            if (dst && gl_st_copy_vec_f32(ar, kn, (float *)(dst + cur), 128, 0.0f) != 0) return -1;
            cur += 512ull;

            cur = (cur + 63ull) & ~63ull;
            L->attn_k_norm = (GlTensor){ cur, 512ull, 0, 0, GL_DTYPE_F32, 1, { 128, 0, 0, 0 }, 1 };
            snprintf(kn, sizeof(kn), "layers.%d.self_attn.k_norm.weight", dl);
            if (dst && gl_st_copy_vec_f32(ar, kn, (float *)(dst + cur), 128, 0.0f) != 0) return -1;
            cur += 512ull;

            cur = (cur + 63ull) & ~63ull;
            L->attn_conv_base = (GlTensor){ cur, (uint64_t)D * 4ull * 4ull, 0, 0, GL_DTYPE_F32, 3, { (uint64_t)D, 2, 2, 0 }, 1 };
            snprintf(kn, sizeof(kn), "layers.%d.attention_conv.base_kernel", dl);
            if (dst) {
                const GlStEntry *ec = gl_st_find(ar, kn);
                const uint16_t *pc = ec ? (const uint16_t *)gl_st_ptr(ar, ec, NULL) : NULL;
                if (!pc) return -1;
                float *fc = (float *)(dst + cur);
                for (int j = 0; j < 4 * D; j++) fc[j] = gl_st_bf16_to_f32(pc[j]);
            }
            cur += (uint64_t)D * 16ull;

            snprintf(kn, sizeof(kn), "layers.%d.attention_conv.kernel_projection.weight", dl);
            if (gl_st_pack_bf16_metal(ar, kn, 0, e->m5_tm64_ok, dst, &L->attn_conv_proj, &cur, err, err_cap) != 0) return -1;

            cur = (cur + 63ull) & ~63ull;
            L->ffn_norm = (GlTensor){ cur, (uint64_t)D * 4ull, 0, 0, GL_DTYPE_F32, 1, { (uint64_t)D, 0, 0, 0 }, 1 };
            snprintf(kn, sizeof(kn), "layers.%d.post_attention_layernorm.weight", dl);
            if (dst && gl_st_copy_vec_f32(ar, kn, (float *)(dst + cur), D, 0.0f) != 0) return -1;
            cur += (uint64_t)D * 4ull;

            cur = (cur + 63ull) & ~63ull;
            L->ffn_conv_base = (GlTensor){ cur, (uint64_t)D * 4ull * 4ull, 0, 0, GL_DTYPE_F32, 3, { (uint64_t)D, 2, 2, 0 }, 1 };
            snprintf(kn, sizeof(kn), "layers.%d.mlp_conv.base_kernel", dl);
            if (dst) {
                const GlStEntry *ec = gl_st_find(ar, kn);
                const uint16_t *pc = ec ? (const uint16_t *)gl_st_ptr(ar, ec, NULL) : NULL;
                if (!pc) return -1;
                float *fc = (float *)(dst + cur);
                for (int j = 0; j < 4 * D; j++) fc[j] = gl_st_bf16_to_f32(pc[j]);
            }
            cur += (uint64_t)D * 16ull;

            snprintf(kn, sizeof(kn), "layers.%d.mlp_conv.kernel_projection.weight", dl);
            if (gl_st_pack_bf16_metal(ar, kn, 0, e->m5_tm64_ok, dst, &L->ffn_conv_proj, &cur, err, err_cap) != 0) return -1;

            snprintf(pq,   sizeof(pq),   "layers.%d.self_attn.q_proj", dl);
            snprintf(pk,   sizeof(pk),   "layers.%d.self_attn.k_proj", dl);
            snprintf(pv,   sizeof(pv),   "layers.%d.self_attn.v_proj", dl);
            snprintf(po,   sizeof(po),   "layers.%d.self_attn.o_proj", dl);
            snprintf(pg_m, sizeof(pg_m), "layers.%d.mlp.gate_proj",    dl);
            snprintf(pu_m, sizeof(pu_m), "layers.%d.mlp.up_proj",      dl);
            snprintf(pd_m, sizeof(pd_m), "layers.%d.mlp.down_proj",    dl);
            const char *pqkv[3] = { pq, pk, pv };
            const char *p13[2]  = { pg_m, pu_m };

            if (gl_st_pack_fq4_metal(ar, pqkv, NULL, 3, D, e->m5_tm64_ok, 0, dst, &L->attn_qkv, &cur, err, err_cap) != 0) return -1;
            if (gl_st_pack_fq4_metal(ar, (const char *[]){ po }, NULL, 1, q_dim, e->m5_tm64_ok, 0, dst, &L->attn_output, &cur, err, err_cap) != 0) return -1;
            if (gl_st_pack_fq4_metal(ar, p13, NULL, 2, D, e->m5_tm64_ok, 0, dst, &L->ffn_13, &cur, err, err_cap) != 0) return -1;
            if (gl_st_pack_fq4_metal(ar, (const char *[]){ pd_m }, NULL, 1, H, e->m5_tm64_ok, 0, dst, &L->ffn_down, &cur, err, err_cap) != 0) return -1;
        }
        if (pass == 0) {
            size_t total = (size_t)((cur + 4095ull) & ~4095ull);
            if (pm_alloc_unset(total, &e->df_buf) != PM_OK) {
                if (err) snprintf(err, err_cap, "Metal Safetensors DFlash alloc failed (%0.2f GiB): %s",
                                  (double)total / (1024.0 * 1024.0 * 1024.0), pm_log());
                return -1;
            }
            e->df_file_size = total;
        }
    }
    uint64_t q_rows = (uint64_t)(e->n_heads * 128);
    uint64_t kv2_rows = (uint64_t)(2 * e->df_n_kv_heads * 128);
    uint64_t cols = (uint64_t)e->dim;
    uint64_t bpr = cols >> 7;
    for (int dl = 0; dl < 5; dl++) {
        GlDFlashLayer *L = &e->df_layers[dl];
        L->attn_kv_sub = L->attn_qkv;
        L->attn_kv_sub.dims[1] = kv2_rows;
        L->attn_kv_sub.offset = L->attn_qkv.offset + q_rows * (cols >> 1);
        L->attn_kv_sub.nbytes = kv2_rows * (cols >> 1);
        L->attn_kv_sub.ds_off = L->attn_qkv.ds_off + q_rows * bpr * (e->m5_tm64_ok ? 4ull : 2ull);
        L->attn_kv_sub.mn_off = e->m5_tm64_ok ? 0ull : (L->attn_qkv.mn_off + q_rows * bpr * 2ull);
    }
    pm_mark_readonly(e->df_buf);
    return 0;
}

/* ---- Public Lifecycle ---- */
GlMetalEngine *gl_metal_open(const GlMetalConfig *cfg, char *err, size_t err_cap) {
    if (err && err_cap > 0) err[0] = '\0';
    if (!cfg || !cfg->model_path) {
        if (err) snprintf(err, err_cap, "gl_metal_open: model_path is required");
        return NULL;
    }

    PmDeviceInfo dev;
    if (pm_open(&dev) != PM_OK) {
        if (err) snprintf(err, err_cap, "Metal unavailable: %s", pm_log());
        return NULL;
    }

    GlMetalEngine *e = (GlMetalEngine *)calloc(1, sizeof(GlMetalEngine));
    if (!e) return NULL;
    e->n_layers = 52;
    e->dim = 6656;
    e->hidden_dim = 19968;
    e->n_heads = 32;
    e->n_kv_heads = 2;
    e->head_dim = 128;
    e->vocab_size = 202048;
    e->swa_window = 2048;
    e->swa_cap = GL_SWA_CAP;
    e->max_seq = (cfg->max_seq > 0) ? cfg->max_seq : 32768;
    if (e->max_seq < GL_SWA_CAP) e->max_seq = GL_SWA_CAP;
    e->max_seq = (e->max_seq + 31) & ~31;
    e->prefill_chunk = (cfg->prefill_chunk > 0) ? cfg->prefill_chunk : 512;
    if (e->prefill_chunk < 16) e->prefill_chunk = 16;
    e->max_batch = e->prefill_chunk > GL_MAX_SPEC_B ? e->prefill_chunk : GL_MAX_SPEC_B;
    e->rms_eps = 1e-5f;
    e->post_rms_eps = 1e-8f;
    e->rope_theta = 500000.0f;
    e->logit_scale = 0.1961161345243454f;
    e->logit_softcap = 20.0f;
    e->df_logit_scale = 1.0f;
    e->df_logit_softcap = 0.0f;
    e->verbose = cfg->verbose;

    int has_trunk_st = gl_is_safetensors_path(cfg->model_path);
    int has_df_st = 0;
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
    else if (cfg->global_kv_mode == 3) e->global_kv_mode = 2;
    else e->global_kv_mode = (e->weight_mode == GL_WMODE_FQ4) ? 2 : 0;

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

    /* Optional DFlash-2 discovery & load */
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
                e->df_weight_mode = gl_st_detect_wmode(&df_st);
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
            e->df_weight_mode = GL_WMODE_GGUF_Q4K;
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

    /* Optional ViT-G/14 multimodal vision encoder (`mmproj-*.gguf` or Safetensors `vision_tower`) */
    {
        char mm_resolved[1024] = {0};
        struct stat st;
        if (cfg->mmproj_path && cfg->mmproj_path[0]) {
            snprintf(mm_resolved, sizeof(mm_resolved), "%s", cfg->mmproj_path);
        } else if (!has_trunk_st) {
            const char *sl = strrchr(cfg->model_path, '/');
            if (sl) {
                size_t dlen = (size_t)(sl - cfg->model_path);
                if (dlen + 64 < sizeof(mm_resolved)) {
                    memcpy(mm_resolved, cfg->model_path, dlen);
                    snprintf(mm_resolved + dlen, sizeof(mm_resolved) - dlen,
                             "/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf");
                    if (stat(mm_resolved, &st) != 0 || !S_ISREG(st.st_mode)) mm_resolved[0] = '\0';
                }
            }
        } else if (gl_st_find(&trunk_st, "model.vision_tower.encoder.layers.0.self_attn.q_proj.weight") ||
                   gl_st_find(&trunk_st, "model.vision_tower.encoder.layers.0.self_attn.q_proj.weight_packed")) {
            snprintf(mm_resolved, sizeof(mm_resolved), "%s", cfg->model_path);
        }
        if (mm_resolved[0]) {
            GlVisionEncoder *ve = (GlVisionEncoder *)calloc(1, sizeof(GlVisionEncoder));
            int vrc = gl_is_safetensors_path(mm_resolved)
                ? gl_vision_open_safetensors(ve, has_trunk_st && strcmp(mm_resolved, cfg->model_path) == 0 ? &trunk_st : NULL, mm_resolved, err, err_cap)
                : gl_vision_open_gguf(ve, mm_resolved, err, err_cap);
            if (vrc != 0) {
                free(ve);
                if (cfg->mmproj_path && cfg->mmproj_path[0]) {
                    if (has_df_st) gl_st_close(&df_st);
                    if (has_trunk_st) gl_st_close(&trunk_st);
                    gl_metal_close(e);
                    return NULL;
                }
                if (err && err_cap > 0) err[0] = '\0';
            } else {
                e->vision_ptr = ve;
                e->vision_ready = 1;
            }
        }
    }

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
            if (err) snprintf(err, err_cap, "Coax gl_admit_config refused Muse Glimmer GGUF parameters");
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
                gl_metal_close(e);
                return NULL;
            }
        }
        coax_t_GlMemoryBudget mb = gl_state_budget(cc, e->dflash_ready, e->swa_cap, e->max_seq);
        if (mb.status != 0) {
            if (err) snprintf(err, err_cap, "Coax gl_state_budget refused KV cache dimensions");
            gl_metal_close(e);
            return NULL;
        }
    }
#endif

    /* Compile & cache Metal 4 pipelines */
    char kpath[1024];
    if (gl_resolve_kernels_path(cfg->kernels_path, kpath, sizeof(kpath)) != 0) {
        if (err) snprintf(err, err_cap, "glimmer-kernels.metal not found");
        gl_metal_close(e);
        return NULL;
    }
    size_t klen = 0;
    char *ksrc = gl_slurp_text(kpath, &klen);
    if (!ksrc) {
        if (err) snprintf(err, err_cap, "cannot read %s", kpath);
        gl_metal_close(e);
        return NULL;
    }
    double csec = 0.0;
    PmStatus st = pm_compile_fast(ksrc, klen, "glimmer_kernels", &e->module, &csec);
    free(ksrc);
    if (st != PM_OK) {
        if (err) snprintf(err, err_cap, "Metal compile failed: %s", pm_log());
        gl_metal_close(e);
        return NULL;
    }
    if (pm_kernels_batch(e->module, k_gl_kernel_names, K_COUNT, e->kernels) != PM_OK) {
        if (err) snprintf(err, err_cap, "Metal pipeline creation failed: %s", pm_log());
        gl_metal_close(e);
        return NULL;
    }

    /* Verify M5 Neural Accelerator TensorOps upfront before weight packing so tile-major `tm64`/`tm32` layout is active! */
    {
        const char *no_tm = getenv("PSIONIC_GLIMMER_NO_TM64");
        PmM5SelfTestReport m5rep;
        if (pm_m5_tensorops_selftest(&m5rep, 0) == PM_OK && m5rep.verified) {
            if (pm_m5_prewarm_wkind(PM_M5_WT_I4B) == PM_OK) {
                e->m5_prefill_ok = 1;
            }
            if ((!no_tm || atoi(no_tm) == 0) && pm_m5_prewarm_glimmer_tm64() == PM_OK) {
                e->m5_tm64_ok = 1;
                e->m5_prefill_ok = 1;
                const char *no_fa2 = getenv("PSIONIC_GLIMMER_NO_M5_FA2");
                if (!no_fa2 || atoi(no_fa2) == 0) e->m5_fa2_ok = 1;
            }
        }
    }

    /* Pack GGUF or Safetensors (`fractional_q4` W4A8) weights into M5 tile-major (`tm64` + `half2 wdm`) or row-major Metal 4 layout! */
    if (has_trunk_st) {
        int urc = gl_upload_trunk_safetensors_metal(e, &trunk_st, e->weight_mode, err, err_cap);
        gl_st_close(&trunk_st);
        if (urc != 0) {
            if (has_df_st) gl_st_close(&df_st);
            gl_metal_close(e);
            return NULL;
        }
    } else {
        double tp0 = (double)clock() / (double)CLOCKS_PER_SEC;
        GlPackJob *tjobs = (GlPackJob *)calloc(16 + (size_t)e->n_layers * 16u, sizeof(GlPackJob));
        if (!tjobs) { if (has_df_st) gl_st_close(&df_st); gl_metal_close(e); return NULL; }
        int nj = 0;
#define ADD_JOB(arr, tensor_expr, is_i4b) \
        do { if ((tensor_expr).present) { (arr)[nj].t = &(tensor_expr); (arr)[nj].repack_i4b = (is_i4b); nj++; } } while (0)
        ADD_JOB(tjobs, e->tok_embd, 0); /* kept in GGUF Q4_K for token-ID row embedding */
        ADD_JOB(tjobs, e->output_norm, 0);
        ADD_JOB(tjobs, e->output, 1);
        for (int il = 0; il < e->n_layers; il++) {
            GlTrunkLayer *L = &e->layers[il];
            ADD_JOB(tjobs, L->attn_norm, 0);
            tjobs[nj].t = &L->attn_qkvg;
            tjobs[nj].repack_i4b = 1;
            tjobs[nj].n_srcs = 4;
            tjobs[nj].srcs[0] = &L->attn_q;
            tjobs[nj].srcs[1] = &L->attn_k;
            tjobs[nj].srcs[2] = &L->attn_v;
            tjobs[nj].srcs[3] = &L->attn_gate;
            nj++;
            ADD_JOB(tjobs, L->attn_output, 1);
            ADD_JOB(tjobs, L->attn_q_norm, 0);
            ADD_JOB(tjobs, L->attn_k_norm, 0);
            ADD_JOB(tjobs, L->post_attn_norm, 0);
            ADD_JOB(tjobs, L->ffn_norm, 0);
            tjobs[nj].t = &L->ffn_13;
            tjobs[nj].repack_i4b = 1;
            tjobs[nj].n_srcs = 2;
            tjobs[nj].srcs[0] = &L->ffn_gate;
            tjobs[nj].srcs[1] = &L->ffn_up;
            nj++;
            ADD_JOB(tjobs, L->ffn_down, 1);
            ADD_JOB(tjobs, L->post_ffw_norm, 0);
        }
        size_t packed_trunk_bytes = 0;
        int prc = gl_pack_gguf_to_metal(tjobs, nj, e->trunk_map, e->m5_tm64_ok, &e->trunk_buf, &packed_trunk_bytes, err, err_cap);
        free(tjobs);
        if (prc != 0) { if (has_df_st) gl_st_close(&df_st); gl_metal_close(e); return NULL; }
        pm_mark_readonly(e->trunk_buf);
        munmap(e->trunk_map, e->trunk_map_size);
        e->trunk_map = NULL;
        e->trunk_map_size = 0;
        e->trunk_file_size = packed_trunk_bytes;
        (void)tp0;
#undef ADD_JOB
    }

    if (e->dflash_ready) {
        if (has_df_st) {
            int drc = gl_upload_dflash_safetensors_metal(e, &df_st, e->df_weight_mode, err, err_cap);
            gl_st_close(&df_st);
            if (drc != 0) { gl_metal_close(e); return NULL; }
        } else {
            GlPackJob djobs[128];
            memset(djobs, 0, sizeof(djobs));
            int nj = 0;
            int bf16_mode = e->m5_tm64_ok ? 2 : 0;
#define ADD_JOB(arr, tensor_expr, is_i4b) \
            do { if ((tensor_expr).present) { (arr)[nj].t = &(tensor_expr); (arr)[nj].repack_i4b = (is_i4b); nj++; } } while (0)
            ADD_JOB(djobs, e->df_fc, 1);
            ADD_JOB(djobs, e->df_enc_norm, 0);
            ADD_JOB(djobs, e->df_out_norm, 0);
            ADD_JOB(djobs, e->df_sel_hidden, bf16_mode);
            ADD_JOB(djobs, e->df_sel_pred, 0);
            ADD_JOB(djobs, e->df_sel_succ, 0);
            for (int dl = 0; dl < 5; dl++) {
                GlDFlashLayer *L = &e->df_layers[dl];
                ADD_JOB(djobs, L->attn_norm, 0);
                djobs[nj].t = &L->attn_qkv;
                djobs[nj].repack_i4b = 1;
                djobs[nj].n_srcs = 3;
                djobs[nj].srcs[0] = &L->attn_q;
                djobs[nj].srcs[1] = &L->attn_k;
                djobs[nj].srcs[2] = &L->attn_v;
                nj++;
                ADD_JOB(djobs, L->attn_output, 1);
                ADD_JOB(djobs, L->attn_q_norm, 0);
                ADD_JOB(djobs, L->attn_k_norm, 0);
                ADD_JOB(djobs, L->attn_conv_base, 0);
                ADD_JOB(djobs, L->attn_conv_proj, bf16_mode);
                ADD_JOB(djobs, L->ffn_norm, 0);
                djobs[nj].t = &L->ffn_13;
                djobs[nj].repack_i4b = 1;
                djobs[nj].n_srcs = 2;
                djobs[nj].srcs[0] = &L->ffn_gate;
                djobs[nj].srcs[1] = &L->ffn_up;
                nj++;
                ADD_JOB(djobs, L->ffn_down, 1);
                ADD_JOB(djobs, L->ffn_conv_base, 0);
                ADD_JOB(djobs, L->ffn_conv_proj, bf16_mode);
            }
            size_t packed_df_bytes = 0;
            int prc = gl_pack_gguf_to_metal(djobs, nj, e->df_map, e->m5_tm64_ok, &e->df_buf, &packed_df_bytes, err, err_cap);
            if (prc != 0) { gl_metal_close(e); return NULL; }
            pm_mark_readonly(e->df_buf);
            /* Initialize zero-copy [K ; V] sub-views inside each DFlash-2 layer's fused [Q ; K ; V] tensor */
            uint64_t q_rows = (uint64_t)(e->n_heads * 128);
            uint64_t kv2_rows = (uint64_t)(2 * e->df_n_kv_heads * 128);
            uint64_t cols = (uint64_t)e->dim;
            uint64_t bpr = cols >> 7;
            for (int dl = 0; dl < 5; dl++) {
                GlDFlashLayer *L = &e->df_layers[dl];
                L->attn_kv_sub = L->attn_qkv;
                L->attn_kv_sub.dims[1] = kv2_rows;
                L->attn_kv_sub.offset = L->attn_qkv.offset + q_rows * (cols >> 1);
                L->attn_kv_sub.nbytes = kv2_rows * (cols >> 1);
                L->attn_kv_sub.ds_off = L->attn_qkv.ds_off + q_rows * bpr * (e->m5_tm64_ok ? 4ull : 2ull);
                L->attn_kv_sub.mn_off = e->m5_tm64_ok ? 0ull : (L->attn_qkv.mn_off + q_rows * bpr * 2ull);
            }
            munmap(e->df_map, e->df_map_size);
            e->df_map = NULL;
            e->df_map_size = 0;
            e->df_file_size = packed_df_bytes;
#undef ADD_JOB
        }
    }

    /* Allocate KV caches & activation workspaces */
    int kv_dim = e->n_kv_heads * 128;
    int glb_u16 = e->n_kv_heads * gl_glb_u16_per_head_metal(e);
    e->swa_kv_bytes = (size_t)e->n_swa_layers * (size_t)e->swa_cap * (size_t)kv_dim * 2u;
    e->glb_kv_bytes = (size_t)e->n_global_layers * (size_t)e->max_seq * (size_t)glb_u16 * 2u;
    e->df_kv_bytes  = e->dflash_ready ? (5u * (size_t)e->swa_cap * (size_t)(e->df_n_kv_heads * 128) * 2u) : 0u;

    size_t B = (size_t)e->max_batch;
    size_t D = (size_t)e->dim;
    size_t H = (size_t)e->hidden_dim;
    size_t Q = (size_t)(e->n_heads * 128);
    size_t KV = (size_t)kv_dim;
    size_t DF_KV = (size_t)(e->df_n_kv_heads * 128);

#define ALLOC_BUF(field, bytes) \
    do { if (pm_alloc_unset((bytes), &(field)) != PM_OK) { \
        if (err) snprintf(err, err_cap, "Metal alloc failed (%s): %s", #field, pm_log()); \
        gl_metal_close(e); return NULL; \
    } } while (0)

#define ALLOC_ZERO_BUF(field, bytes) \
    do { if (pm_alloc((bytes), &(field)) != PM_OK) { \
        if (err) snprintf(err, err_cap, "Metal alloc failed (%s): %s", #field, pm_log()); \
        gl_metal_close(e); return NULL; \
    } } while (0)

    ALLOC_ZERO_BUF(e->k_swa_buf, e->swa_kv_bytes);
    ALLOC_ZERO_BUF(e->v_swa_buf, e->swa_kv_bytes);
    ALLOC_ZERO_BUF(e->k_glb_buf, e->glb_kv_bytes + 32u * (size_t)kv_dim * 2u);
    ALLOC_ZERO_BUF(e->v_glb_buf, e->glb_kv_bytes + 32u * (size_t)kv_dim * 2u);
    if (e->dflash_ready) {
        ALLOC_ZERO_BUF(e->k_df_buf, e->df_kv_bytes);
        ALLOC_ZERO_BUF(e->v_df_buf, e->df_kv_bytes);
    }

    size_t max_act_cols = e->dflash_ready ? (5u * D) : H;
    if (max_act_cols < H) max_act_cols = H;
    size_t max_act_bpr = max_act_cols >> 7;

    size_t max_qkvg = 2u * Q + 2u * KV;
    if (e->dflash_ready && Q + 2u * DF_KV > max_qkvg) max_qkvg = Q + 2u * DF_KV;
    if (e->dflash_ready && 5u * 2u * DF_KV > max_qkvg) max_qkvg = 5u * 2u * DF_KV;

    ALLOC_BUF(e->tok_buf, B * 4u);
    ALLOC_BUF(e->h_buf, B * D * 4u);
    ALLOC_BUF(e->u_buf, B * D * 4u);
    ALLOC_ZERO_BUF(e->act_qs_buf, (B + 64u) * max_act_cols);
    ALLOC_BUF(e->act_eo_buf, 16u * max_act_bpr * 32u * 4u);
    ALLOC_ZERO_BUF(e->act_ds_buf, (B + 64u) * max_act_bpr * 2u);
    ALLOC_ZERO_BUF(e->act_sum_buf, (B + 64u) * max_act_bpr * 4u);
    ALLOC_ZERO_BUF(e->act_f16_buf, (B + 64u) * max_act_cols * 2u);
    ALLOC_BUF(e->sf_unit_buf, B * 8u);
    {
        uint32_t *sfp = (uint32_t *)pm_contents(e->sf_unit_buf);
        for (size_t m = 0; m < B; m++) {
            sfp[m * 2 + 0] = 0x3f800000u; /* 1.0f */
            sfp[m * 2 + 1] = 0u;
        }
    }
    ALLOC_BUF(e->vis_map_buf, B * 4u);
    if (e->lora_ptr) {
        GlLoraHostPack *lp = (GlLoraHostPack *)e->lora_ptr;
        ALLOC_BUF(e->lora_buf, lp->total_bytes);
        ALLOC_BUF(e->lora_ax_buf, B * 64u * 4u);
        memcpy(pm_contents(e->lora_buf), lp->host_bf16, lp->total_bytes);
        pm_mark_readonly(e->lora_buf);
        free(lp->host_bf16);
        lp->host_bf16 = NULL;
        e->lora_ready = 1;
    }
    ALLOC_BUF(e->qkvg_buf, B * max_qkvg * 4u);
    ALLOC_BUF(e->q_buf, B * Q * 2u);
    ALLOC_BUF(e->attn_out_buf, B * Q * 4u);
    ALLOC_BUF(e->wo_buf, B * D * 4u);
    ALLOC_BUF(e->ffn_in_buf, B * D * 4u);
    ALLOC_BUF(e->w13_buf, B * 2u * H * 4u);
    ALLOC_BUF(e->ffn_down_buf, B * D * 4u);
    ALLOC_BUF(e->part_out_buf, GL_MAX_SPEC_B * (size_t)e->n_heads * GL_ATTN_SPLITS * 128u * 4u);
    ALLOC_BUF(e->part_ml_buf, GL_MAX_SPEC_B * (size_t)e->n_heads * GL_ATTN_SPLITS * 2u * 4u);

    if (e->dflash_ready) {
        ALLOC_BUF(e->taps_f32_buf, B * 5u * D * 4u);
        ALLOC_BUF(e->df_h_buf, B * D * 4u);
        ALLOC_BUF(e->df_dyn_buf, GL_MAX_SPEC_B * 1664u * 4u);
        ALLOC_ZERO_BUF(e->df_k_buf, GL_MAX_SPEC_B * DF_KV * 2u);
        ALLOC_ZERO_BUF(e->df_v_buf, GL_MAX_SPEC_B * DF_KV * 2u);
        ALLOC_BUF(e->df_gate_buf, GL_MAX_SPEC_B * 256u * 4u);
        ALLOC_BUF(e->df_top_ids_buf, GL_MAX_SPEC_B * 16u * 4u);
        ALLOC_BUF(e->df_top_vals_buf, GL_MAX_SPEC_B * 16u * 4u);
        ALLOC_BUF(e->df_urand_buf, GL_MAX_SPEC_B * 4u);
        ALLOC_BUF(e->df_qprobs_buf, GL_MAX_SPEC_B * 16u * 4u);
    }
#undef ALLOC_ZERO_BUF

    ALLOC_BUF(e->logits_buf, GL_MAX_SPEC_B * (size_t)e->vocab_size * 4u);
    ALLOC_BUF(e->top_ids_buf, GL_MAX_SPEC_B * 16u * 4u);
    ALLOC_BUF(e->top_vals_buf, GL_MAX_SPEC_B * 16u * 4u);
#undef ALLOC_BUF

    {
        const char *no_m4c = getenv("PSIONIC_GLIMMER_NO_M4_CONC");
        const char *penv = getenv("PM_PASS_PROF");
        if ((!no_m4c || atoi(no_m4c) == 0) && (!penv || penv[0] == '0') && pm_is_m4()) {
            e->m4_conc_ok = 1;
        }
    }

    pm_commit_residency();
    if (e->verbose) {
        static const char *const k_wm[4] = { "q4_k", "nvfp4", "fractional_q4", "bf16" };
        static const char *const k_kv[3] = { "f16", "nvfp4", "fq4_gs32" };
        fprintf(stderr, "[glimmer] opened %s (wmode=%s, global_kv=%s, %.2f GiB, dflash=%s k=%d, vision=%s, lora=%s, max_seq=%d, compile=%.2fs, gpu=%s)\n",
                cfg->model_path,
                k_wm[e->weight_mode & 3], k_kv[e->global_kv_mode % 3],
                (double)(e->trunk_file_size + e->df_file_size) / (1024.0 * 1024.0 * 1024.0),
                e->dflash_ready ? "ready" : "off", e->draft_k,
                e->vision_ready ? "ready" : "off", e->lora_ready ? "ready" : "off",
                e->max_seq, csec, dev.name);
    }
    return e;
}

void gl_metal_close(GlMetalEngine *e) {
    if (!e) return;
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
#define FREE_BUF(b) do { if (b) { pm_free(b); (b) = NULL; } } while (0)
    FREE_BUF(e->lora_ax_buf);
    FREE_BUF(e->lora_buf);
    FREE_BUF(e->vis_emb_buf);
    FREE_BUF(e->vis_map_buf);
    FREE_BUF(e->top_vals_buf);
    FREE_BUF(e->top_ids_buf);
    FREE_BUF(e->logits_buf);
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
    FREE_BUF(e->ffn_down_buf);
    FREE_BUF(e->w13_buf);
    FREE_BUF(e->ffn_in_buf);
    FREE_BUF(e->wo_buf);
    FREE_BUF(e->attn_out_buf);
    FREE_BUF(e->q_buf);
    FREE_BUF(e->qkvg_buf);
    FREE_BUF(e->sf_unit_buf);
    FREE_BUF(e->act_f16_buf);
    FREE_BUF(e->act_sum_buf);
    FREE_BUF(e->act_ds_buf);
    FREE_BUF(e->act_eo_buf);
    FREE_BUF(e->act_qs_buf);
    FREE_BUF(e->u_buf);
    FREE_BUF(e->h_buf);
    FREE_BUF(e->tok_buf);
    FREE_BUF(e->v_df_buf);
    FREE_BUF(e->k_df_buf);
    FREE_BUF(e->v_glb_buf);
    FREE_BUF(e->k_glb_buf);
    FREE_BUF(e->v_swa_buf);
    FREE_BUF(e->k_swa_buf);
    FREE_BUF(e->df_buf);
    FREE_BUF(e->trunk_buf);
#undef FREE_BUF

    for (int i = 0; i < K_COUNT; i++) {
        if (e->kernels[i]) pm_kernel_free(e->kernels[i]);
    }
    if (e->module) pm_unload(e->module);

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
    size_t glb_u16 = (size_t)(e->n_kv_heads * gl_glb_u16_per_head_metal(e));
    size_t glb_stride = (size_t)e->max_seq * glb_u16 * 2u;
    s->glb_row_bytes = (size_t)e->pos * glb_u16 * 2u;

    s->k_swa = (uint8_t *)malloc(s->swa_bytes);
    s->v_swa = (uint8_t *)malloc(s->swa_bytes);
    if (!s->k_swa || !s->v_swa) { gl_metal_snap_free(s); return NULL; }
    memcpy(s->k_swa, pm_contents(e->k_swa_buf), s->swa_bytes);
    memcpy(s->v_swa, pm_contents(e->v_swa_buf), s->swa_bytes);

    if (s->glb_row_bytes > 0 && s->n_global_layers > 0) {
        size_t tot_glb = (size_t)s->n_global_layers * s->glb_row_bytes;
        s->k_glb = (uint8_t *)malloc(tot_glb);
        s->v_glb = (uint8_t *)malloc(tot_glb);
        if (!s->k_glb || !s->v_glb) { gl_metal_snap_free(s); return NULL; }
        const uint8_t *ks = (const uint8_t *)pm_contents(e->k_glb_buf);
        const uint8_t *vs = (const uint8_t *)pm_contents(e->v_glb_buf);
        for (int g = 0; g < s->n_global_layers; g++) {
            memcpy(s->k_glb + (size_t)g * s->glb_row_bytes, ks + (size_t)g * glb_stride, s->glb_row_bytes);
            memcpy(s->v_glb + (size_t)g * s->glb_row_bytes, vs + (size_t)g * glb_stride, s->glb_row_bytes);
        }
    }

    if (s->df_bytes > 0) {
        s->k_df = (uint8_t *)malloc(s->df_bytes);
        s->v_df = (uint8_t *)malloc(s->df_bytes);
        if (!s->k_df || !s->v_df) { gl_metal_snap_free(s); return NULL; }
        memcpy(s->k_df, pm_contents(e->k_df_buf), s->df_bytes);
        memcpy(s->v_df, pm_contents(e->v_df_buf), s->df_bytes);
    }
    return s;
}

int gl_metal_snap_restore(GlMetalEngine *e, const GlStateSnap *s) {
    if (!e || !s || s->swa_bytes != e->swa_kv_bytes || s->df_bytes != e->df_kv_bytes ||
        s->n_global_layers != e->n_global_layers || s->pos > e->max_seq) return -1;
    memcpy(pm_contents(e->k_swa_buf), s->k_swa, s->swa_bytes);
    memcpy(pm_contents(e->v_swa_buf), s->v_swa, s->swa_bytes);
    if (s->glb_row_bytes > 0 && s->k_glb && s->v_glb) {
        size_t glb_u16 = (size_t)(e->n_kv_heads * gl_glb_u16_per_head_metal(e));
        size_t glb_stride = (size_t)e->max_seq * glb_u16 * 2u;
        uint8_t *kd = (uint8_t *)pm_contents(e->k_glb_buf);
        uint8_t *vd = (uint8_t *)pm_contents(e->v_glb_buf);
        for (int g = 0; g < s->n_global_layers; g++) {
            memcpy(kd + (size_t)g * glb_stride, s->k_glb + (size_t)g * s->glb_row_bytes, s->glb_row_bytes);
            memcpy(vd + (size_t)g * glb_stride, s->v_glb + (size_t)g * s->glb_row_bytes, s->glb_row_bytes);
        }
    }
    if (s->df_bytes > 0 && s->k_df && s->v_df) {
        memcpy(pm_contents(e->k_df_buf), s->k_df, s->df_bytes);
        memcpy(pm_contents(e->v_df_buf), s->v_df, s->df_bytes);
    }
    e->pos = s->pos;
    e->dflash_pos = s->dflash_pos;
    e->pending_inject_n = 0;
    e->last_spec_accepted = 0;
    e->logits_row = 0;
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

    int done = 0;
    while (done < n_tok) {
        int chunk = n_tok - done;
        if (chunk > e->prefill_chunk) chunk = e->prefill_chunk;
        int is_last = (done + chunk == n_tok);
        int c_pos0 = e->pos;
        int c_end = c_pos0 + chunk;
        int need_df = e->dflash_ready && (c_end > df_min_pos);

        int has_vis_chunk = 0;
        int n_vis_chunk = 0;
        if (vis_pos_map && vis_embeds_f32 && n_vis_toks > 0) {
            int v_min = 0x7fffffff, v_max = -1;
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
                if (n_vis_chunk > e->vis_emb_cap_toks) {
                    if (e->vis_emb_buf) { pm_free(e->vis_emb_buf); e->vis_emb_buf = NULL; }
                    int new_cap = n_vis_chunk < 512 ? 512 : n_vis_chunk;
                    if (pm_alloc_unset((size_t)new_cap * (size_t)e->dim * sizeof(float), &e->vis_emb_buf) != PM_OK) {
                        if (err) snprintf(err, err_cap, "Metal vis_emb_buf alloc failed: %s", pm_log());
                        return -1;
                    }
                    e->vis_emb_cap_toks = new_cap;
                }
                int32_t *vmp = (int32_t *)pm_contents(e->vis_map_buf);
                for (int i = 0; i < chunk; i++) {
                    int32_t vi = vis_pos_map[done + i];
                    vmp[i] = (vi >= v_min && vi <= v_max) ? (vi - v_min) : -1;
                }
                memcpy(pm_contents(e->vis_emb_buf),
                       vis_embeds_f32 + (size_t)v_min * (size_t)e->dim,
                       (size_t)n_vis_chunk * (size_t)e->dim * sizeof(float));
            }
        }

        uint32_t *tptr = (uint32_t *)pm_contents(e->tok_buf);
        memcpy(tptr, toks + done, (size_t)chunk * sizeof(uint32_t));

        PmBatch batch = NULL;
        if (gl_begin_batch(e, &batch) != PM_OK) {
            if (err) snprintf(err, err_cap, "pm_begin failed: %s", pm_log());
            return -1;
        }
        int lmode = (is_last && want_logits) ? 1 : 0;
        if (gl_encode_trunk_ex(e, batch, c_pos0, chunk, has_vis_chunk, n_vis_chunk, need_df, 0, lmode, lmode /* write_logits */) != PM_OK) {
            pm_abort(batch);
            if (err) snprintf(err, err_cap, "trunk encode failed: %s", pm_log());
            return -1;
        }
        if (need_df) {
            int skip = (c_pos0 < df_min_pos) ? (df_min_pos - c_pos0) : 0;
            if (gl_encode_dflash_inject(e, batch, c_pos0 + skip, skip, chunk - skip) != PM_OK) {
                pm_abort(batch);
                if (err) snprintf(err, err_cap, "dflash prefill inject failed: %s", pm_log());
                return -1;
            }
        }
        double gsec = 0.0;
        PmStatus ws = pm_wait(batch, &gsec);
        if (ws != PM_OK) {
            if (err) snprintf(err, err_cap, "Metal forward wait failed (%d): %s", (int)ws, pm_log());
            return -1;
        }
        if (gpu_sec_out) *gpu_sec_out += gsec;

        e->pos += chunk;
        if (need_df) e->dflash_pos = e->pos;
        done += chunk;
        if (cb && cb(done, n_tok, cb_ctx) != 0) return -2;
    }

    e->logits_row = 0;
    e->gpu_argmax_valid = want_logits ? 1 : 0;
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
    PmBuffer       w_buf;
    size_t         w_cap_bytes;
    PmBuffer       x_buf;
    size_t         x_cap_bytes;
    PmBuffer       y_buf;
    size_t         y_cap_bytes;
} GlMetalVisGemmCtx;

static void gl_metal_vis_ctx_free(GlMetalVisGemmCtx *vc) {
    if (!vc) return;
    if (vc->w_buf) pm_free(vc->w_buf);
    if (vc->x_buf) pm_free(vc->x_buf);
    if (vc->y_buf) pm_free(vc->y_buf);
    memset(vc, 0, sizeof(*vc));
}

static int gl_vis_metal_gemm_cb(void *backend_ctx, const void *w_key, int rows, int cols, int n_tok,
                                const uint16_t *w_bf16_host, const float *x_f32, float *out_f32) {
    (void)w_key;
    GlMetalVisGemmCtx *vc = (GlMetalVisGemmCtx *)backend_ctx;
    if (!vc || !vc->eng || !w_bf16_host || (cols & 31) != 0) return -1;
    GlMetalEngine *e = vc->eng;
    size_t w_bytes = (size_t)rows * (size_t)cols * sizeof(uint16_t);
    size_t x_bytes = (size_t)n_tok * (size_t)cols * sizeof(float);
    size_t y_bytes = (size_t)n_tok * (size_t)rows * sizeof(float);
    if (w_bytes > vc->w_cap_bytes) {
        if (vc->w_buf) { pm_free(vc->w_buf); vc->w_buf = NULL; }
        if (pm_alloc_unset(w_bytes, &vc->w_buf) != PM_OK) return -1;
        vc->w_cap_bytes = w_bytes;
    }
    if (x_bytes > vc->x_cap_bytes) {
        if (vc->x_buf) { pm_free(vc->x_buf); vc->x_buf = NULL; }
        if (pm_alloc_unset(x_bytes, &vc->x_buf) != PM_OK) return -1;
        vc->x_cap_bytes = x_bytes;
    }
    if (y_bytes > vc->y_cap_bytes) {
        if (vc->y_buf) { pm_free(vc->y_buf); vc->y_buf = NULL; }
        if (pm_alloc_unset(y_bytes, &vc->y_buf) != PM_OK) return -1;
        vc->y_cap_bytes = y_bytes;
    }
    memcpy(pm_contents(vc->w_buf), w_bf16_host, w_bytes);
    memcpy(pm_contents(vc->x_buf), x_f32, x_bytes);

    PmBatch batch = NULL;
    if (pm_begin(&batch) != PM_OK) return -1;
    PmStatus rc;
    if (n_tok == 1) {
        PmArg args[5] = {
            arg_i(rows), arg_i(cols),
            arg_v(vc->w_buf, 0, (int64_t)rows * cols),
            arg_v(vc->x_buf, 0, cols),
            arg_v(vc->y_buf, 0, rows)
        };
        rc = pm_launch(batch, e->kernels[K_GEMV_BF16], (rows + 3) / 4, 128, 128, args, 5);
    } else {
        int r_tiles = (rows + 63) / 64;
        int t_tiles = (n_tok + 15) / 16;
        PmArg args[6] = {
            arg_i(rows), arg_i(cols), arg_i(n_tok),
            arg_v(vc->w_buf, 0, (int64_t)(w_bytes / 4u)),
            arg_v(vc->x_buf, 0, (int64_t)n_tok * cols),
            arg_v(vc->y_buf, 0, (int64_t)n_tok * rows)
        };
        rc = pm_launch(batch, e->kernels[K_MM_BF16_16X64], (int64_t)t_tiles * r_tiles, 128, 128, args, 6);
    }
    if (rc != PM_OK) { pm_abort(batch); return -1; }
    double gs = 0.0;
    if (pm_wait(batch, &gs) != PM_OK) return -1;
    memcpy(out_f32, pm_contents(vc->y_buf), y_bytes);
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
    GlMetalVisGemmCtx vc;
    memset(&vc, 0, sizeof(vc));
    vc.eng = e;
    int rc = gl_vision_encode_pair((const GlVisionEncoder *)e->vision_ptr, &img, NULL, 0,
                                   gl_vis_metal_gemm_cb, &vc, out_embeds_f32, out_n_tokens, err, err_cap);
    gl_metal_vis_ctx_free(&vc);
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

    GlMetalVisGemmCtx vc;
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
                                  gl_vis_metal_gemm_cb, &vc, &g_emb, &g_nt, err, err_cap) != 0) {
            free(all_emb);
            gl_metal_vis_ctx_free(&vc);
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
    gl_metal_vis_ctx_free(&vc);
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
    if (!e || !e->logits_buf) return NULL;
    return (const float *)pm_contents(e->logits_buf) + (size_t)e->logits_row * (size_t)e->vocab_size;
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

/* Build filtered target probability distribution over top candidates (`top_k <= 256`, `top_p`, `min_p`). */
static int gl_build_filtered_dist(const float *logits, int vocab_size,
                                  float temperature, int top_k, float top_p, float min_p,
                                  GlCand *cands, int max_cands) {
    int K = (top_k > 0 && top_k < max_cands) ? top_k : 64;
    if (K > max_cands) K = max_cands;

    /* Maintain sorted top-K array (K <= 64, fast linear scan + register threshold) */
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

    /* Apply min_p & top_p truncation */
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
    if (temperature <= 0.0f && e->gpu_argmax_valid) {
        const uint32_t *tids = (const uint32_t *)pm_contents(e->top_ids_buf);
        return tids[e->logits_row * 16];
    }
    const float *logits = gl_metal_logits(e);
    if (temperature <= 0.0f) {
        uint32_t best_i = 0;
        float best_v = logits[0];
        for (int v = 1; v < e->vocab_size; v++) {
            if (logits[v] > best_v) { best_v = logits[v]; best_i = (uint32_t)v; }
        }
        return best_i;
    }
    GlCand cands[128];
    int n = gl_build_filtered_dist(logits, e->vocab_size, temperature, top_k, top_p, min_p, cands, 128);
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

    /* Fast T = 1 fallback when DFlash-2 is disabled or only 1 token requested */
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
    int greedy = (temperature <= 0.0f);

    /* ---- Command Buffer 1: Flush pending DFlash-2 KV inject + run 5-layer DFlash-2 block diffusion ---- */
    PmBatch batch = NULL;
    if (gl_begin_batch(e, &batch) != PM_OK) goto fail_spec;

    if (e->pending_inject_n > 0) {
        if (gl_encode_dflash_inject(e, batch, e->pending_inject_pos0, 0, e->pending_inject_n) != PM_OK) goto fail_spec;
    }

    {
        uint32_t *tptr = (uint32_t *)pm_contents(e->tok_buf);
        tptr[0] = in_tok;
        for (int i = 1; i < df_B; i++) tptr[i] = (uint32_t)e->df_mask_tok;

        /* Embed noise block via trunk token_embd (`apply_rms = 0` on DFlash-2!) */
        if (gl_launch_embed_metal(e, batch, df_B, 0, e->df_h_buf) != PM_OK) goto fail_spec;
        gl_barrier(e, batch);

        int conv_items = (df_B * D + 255) / 256;
        int conv_blocks = df_B * (D >> 7);
        int df_qkv_dim = q_dim + 2 * df_kv_dim;
        int w13_dim = 2 * H;
        int df_fq4 = (e->df_weight_mode == GL_WMODE_FQ4) ? 1 : 0;
        for (int dl = 0; dl < 5; dl++) {
            const GlDFlashLayer *L = &e->df_layers[dl];

            /* attn_norm -> u_buf (F32 for BF16 attn_conv_proj) */
            if (gl_launch_rmsnorm_i8(e, batch, e->df_h_buf, 0, e->df_buf, &L->attn_norm,
                                     df_B, D, 1 /* write_f32 */, 0 /* emit_i8 */, e->rms_eps) != PM_OK) goto fail_spec;
            gl_barrier(e, batch);

            /* attn_conv_proj [D -> 1664] + fused conv2 side=0 -> INT8 */
            if (gl_launch_bf16_proj(e, batch, e->df_buf, &L->attn_conv_proj, 1664, D, df_B,
                                    e->u_buf, e->df_dyn_buf) != PM_OK) goto fail_spec;
            gl_barrier(e, batch);
            {
                PmArg a_c0[13] = {
                    arg_i(df_B), arg_i(D), arg_i(0 /* side=0 */), arg_i(0 /* add_res */), arg_i(df_fq4 ? 0 : 1 /* emit_i8 */),
                    arg_v(e->u_buf, 0, (int64_t)df_B * D),
                    arg_v(e->df_dyn_buf, 0, (int64_t)df_B * 1664),
                    arg_t_f32(e->df_buf, &L->attn_conv_base),
                    arg_v(e->df_h_buf, 0, (int64_t)df_B * D),
                    arg_v(e->wo_buf, 0, df_fq4 ? (int64_t)df_B * D : 1),
                    arg_v(e->act_qs_buf, 0, df_fq4 ? 1 : (int64_t)df_B * D),
                    arg_v(e->act_ds_buf, 0, df_fq4 ? 1 : conv_blocks),
                    arg_v(e->act_sum_buf, 0, df_fq4 ? 1 : conv_blocks)
                };
                if (pm_launch(batch, e->kernels[K_DFLASH_CONV2], conv_items, 128, 128, a_c0, 13) != PM_OK) goto fail_spec;
            }
            gl_barrier(e, batch);
            if (df_fq4) {
                if (gl_launch_quant_i8_mode(e, batch, 1, e->wo_buf, 0, df_B, D) != PM_OK) goto fail_spec;
                gl_barrier(e, batch);
            }

            /* Fused [Q ; K ; V] (`[6144, 6656]`) + QK-norm + NEOX RoPE (store_kv = 0 -> df_k_buf / df_v_buf) */
            if (gl_launch_i4b_proj(e, batch, e->df_buf, &L->attn_qkv, df_qkv_dim, D, df_B, e->qkvg_buf) != PM_OK) goto fail_spec;
            gl_barrier(e, batch);
            {
                PmArg a_qk[22] = {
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
                if (pm_launch(batch, e->kernels[K_QKNORM_ROPE_KV], (int64_t)df_B * (QH + DF_KVH), 32, 128, a_qk, 22) != PM_OK) {
                    goto fail_spec;
                }
            }
            gl_barrier(e, batch);

            /* M5 Register-Resident Non-Causal SWA-2048 Block FlashAttention-2 + fused INT8 + wo + conv2 side=1 + residual */
            if (e->m5_fa2_ok && df_B <= 32) {
                int df_ctx = (e->pos < e->swa_window) ? e->pos : e->swa_window;
                int df_splits = (df_ctx >= 1024) ? 8 : ((df_ctx >= 256) ? 4 : ((df_ctx >= 64) ? 2 : 1));
                if (pm_m5_encode_dflash_attn_fa2(batch, df_B, df_splits, e->pos, e->swa_window, e->swa_cap, df_fq4 ? 0 : 1 /* emit_i8 */,
                                                 e->q_buf, e->df_k_buf, e->df_v_buf,
                                                 e->k_df_buf, dl * df_layer_bytes, (int64_t)e->swa_cap * df_kv_dim,
                                                 e->v_df_buf, e->part_out_buf, e->part_ml_buf,
                                                 e->attn_out_buf, e->act_qs_buf, e->act_ds_buf, e->act_sum_buf) != PM_OK) {
                    goto fail_spec;
                }
            } else {
                int df_q_blocks = df_B * (q_dim >> 7);
                int df_halves = (df_B + 7) / 8;
                PmArg a_da[14] = {
                    arg_i(df_B), arg_i(e->pos), arg_i(e->swa_window), arg_i(e->swa_cap), arg_i(df_fq4 ? 0 : 1 /* emit_i8 */),
                    arg_v(e->q_buf, 0, (int64_t)df_B * q_dim),
                    arg_v(e->df_k_buf, 0, (int64_t)df_B * df_kv_dim),
                    arg_v(e->df_v_buf, 0, (int64_t)df_B * df_kv_dim),
                    arg_v(e->k_df_buf, dl * df_layer_bytes, (int64_t)e->swa_cap * df_kv_dim),
                    arg_v(e->v_df_buf, dl * df_layer_bytes, (int64_t)e->swa_cap * df_kv_dim),
                    arg_v(e->attn_out_buf, 0, df_fq4 ? (int64_t)df_B * q_dim : 1),
                    arg_v(e->act_qs_buf, 0, df_fq4 ? 1 : (int64_t)df_B * q_dim),
                    arg_v(e->act_ds_buf, 0, df_fq4 ? 1 : df_q_blocks),
                    arg_v(e->act_sum_buf, 0, df_fq4 ? 1 : df_q_blocks)
                };
                if (pm_launch(batch, e->kernels[K_DFLASH_ATTN_BLOCK], (int64_t)df_halves * 8, 128, 128, a_da, 14) != PM_OK) {
                    goto fail_spec;
                }
            }
            gl_barrier(e, batch);
            if (df_fq4) {
                if (gl_launch_quant_i8_mode(e, batch, 1, e->attn_out_buf, 0, df_B, q_dim) != PM_OK) goto fail_spec;
                gl_barrier(e, batch);
            }
            if (gl_launch_i4b_proj(e, batch, e->df_buf, &L->attn_output, D, q_dim, df_B, e->wo_buf) != PM_OK) goto fail_spec;
            gl_barrier(e, batch);
            {
                PmArg a_c1[13] = {
                    arg_i(df_B), arg_i(D), arg_i(1 /* side=1 */), arg_i(1 /* add_res */), arg_i(0 /* emit_i8 */),
                    arg_v(e->wo_buf, 0, (int64_t)df_B * D),
                    arg_v(e->df_dyn_buf, 0, (int64_t)df_B * 1664),
                    arg_t_f32(e->df_buf, &L->attn_conv_base),
                    arg_v(e->df_h_buf, 0, (int64_t)df_B * D),
                    arg_v(e->ffn_in_buf, 0, (int64_t)df_B * D),
                    arg_v(e->act_qs_buf, 0, 1),
                    arg_v(e->act_ds_buf, 0, 1),
                    arg_v(e->act_sum_buf, 0, 1)
                };
                if (pm_launch(batch, e->kernels[K_DFLASH_CONV2], conv_items, 128, 128, a_c1, 13) != PM_OK) goto fail_spec;
            }
            gl_barrier(e, batch);

            /* ffn_norm -> ffn_conv_proj -> fused conv2 side=0 -> INT8 -> fused [w1 ; w3] -> SwiGLU -> ffn_down -> conv2 side=1 + residual */
            if (gl_launch_rmsnorm_i8(e, batch, e->ffn_in_buf, 0, e->df_buf, &L->ffn_norm,
                                     df_B, D, 1 /* write_f32 */, 0 /* emit_i8 */, e->rms_eps) != PM_OK) goto fail_spec;
            gl_barrier(e, batch);

            if (gl_launch_bf16_proj(e, batch, e->df_buf, &L->ffn_conv_proj, 1664, D, df_B,
                                    e->u_buf, e->df_dyn_buf) != PM_OK) goto fail_spec;
            gl_barrier(e, batch);
            {
                PmArg a_fc0[13] = {
                    arg_i(df_B), arg_i(D), arg_i(0 /* side=0 */), arg_i(0), arg_i(df_fq4 ? 0 : 1 /* emit_i8 */),
                    arg_v(e->u_buf, 0, (int64_t)df_B * D),
                    arg_v(e->df_dyn_buf, 0, (int64_t)df_B * 1664),
                    arg_t_f32(e->df_buf, &L->ffn_conv_base),
                    arg_v(e->ffn_in_buf, 0, (int64_t)df_B * D),
                    arg_v(e->wo_buf, 0, df_fq4 ? (int64_t)df_B * D : 1),
                    arg_v(e->act_qs_buf, 0, df_fq4 ? 1 : (int64_t)df_B * D),
                    arg_v(e->act_ds_buf, 0, df_fq4 ? 1 : conv_blocks),
                    arg_v(e->act_sum_buf, 0, df_fq4 ? 1 : conv_blocks)
                };
                if (pm_launch(batch, e->kernels[K_DFLASH_CONV2], conv_items, 128, 128, a_fc0, 13) != PM_OK) goto fail_spec;
            }
            gl_barrier(e, batch);
            if (df_fq4) {
                if (gl_launch_quant_i8_mode(e, batch, 1, e->wo_buf, 0, df_B, D) != PM_OK) goto fail_spec;
                gl_barrier(e, batch);
            }

            if (gl_launch_i4b_proj(e, batch, e->df_buf, &L->ffn_13, w13_dim, D, df_B, e->w13_buf) != PM_OK) goto fail_spec;
            gl_barrier(e, batch);
            {
                int ff_blocks = df_B * (H >> 7);
                if (df_fq4) {
                    PmArg a_sw[9] = {
                        arg_i(H), arg_i(1 /* interleaved */), arg_i(0 /* emit_eo */),
                        arg_v(e->w13_buf, 0, (int64_t)df_B * w13_dim),
                        arg_v(e->w13_buf, 0, 1),
                        arg_v(e->act_qs_buf, 0, (int64_t)df_B * H),
                        arg_v(e->act_eo_buf, 0, 8),
                        arg_v(e->act_ds_buf, 0, ff_blocks),
                        arg_v(e->act_sum_buf, 0, ff_blocks)
                    };
                    if (pm_launch(batch, e->kernels[K_SWIGLU_ROW_I8], df_B, 256, 256, a_sw, 9) != PM_OK) {
                        goto fail_spec;
                    }
                } else if (e->m5_prefill_ok && (H & 127) == 0) {
                    if (pm_m5_encode_swiglu_f32_i8(batch, ff_blocks, H, e->w13_buf,
                                                   e->act_qs_buf, e->act_ds_buf, e->act_sum_buf) != PM_OK) {
                        goto fail_spec;
                    }
                } else {
                    PmArg a_sw[9] = {
                        arg_i(ff_blocks), arg_i(H /* interleaved_h */), arg_i(0 /* emit_eo */),
                        arg_v(e->w13_buf, 0, (int64_t)df_B * w13_dim),
                        arg_v(e->w13_buf, 0, 1),
                        arg_v(e->act_qs_buf, 0, (int64_t)df_B * H),
                        arg_v(e->act_eo_buf, 0, 8),
                        arg_v(e->act_ds_buf, 0, ff_blocks),
                        arg_v(e->act_sum_buf, 0, ff_blocks)
                    };
                    if (pm_launch(batch, e->kernels[K_SWIGLU_F32_I8], (ff_blocks + 7) / 8, 256, 256, a_sw, 9) != PM_OK) {
                        goto fail_spec;
                    }
                }
            }
            gl_barrier(e, batch);
            if (gl_launch_i4b_proj(e, batch, e->df_buf, &L->ffn_down, D, H, df_B, e->ffn_down_buf) != PM_OK) goto fail_spec;
            gl_barrier(e, batch);
            {
                PmArg a_fc1[13] = {
                    arg_i(df_B), arg_i(D), arg_i(1 /* side=1 */), arg_i(1 /* add_res */), arg_i(0 /* emit_i8 */),
                    arg_v(e->ffn_down_buf, 0, (int64_t)df_B * D),
                    arg_v(e->df_dyn_buf, 0, (int64_t)df_B * 1664),
                    arg_t_f32(e->df_buf, &L->ffn_conv_base),
                    arg_v(e->ffn_in_buf, 0, (int64_t)df_B * D),
                    arg_v(e->df_h_buf, 0, (int64_t)df_B * D),
                    arg_v(e->act_qs_buf, 0, 1),
                    arg_v(e->act_ds_buf, 0, 1),
                    arg_v(e->act_sum_buf, 0, 1)
                };
                if (pm_launch(batch, e->kernels[K_DFLASH_CONV2], conv_items, 128, 128, a_fc1, 13) != PM_OK) goto fail_spec;
            }
            gl_barrier(e, batch);
        }

        /* DFlash-2 final output_norm + 2-wave concurrent overlap of (output + cvt_bf16) -> (topk + selector_hidden)! */
        if (gl_launch_rmsnorm_i8(e, batch, e->df_h_buf, 0, e->df_buf, &e->df_out_norm,
                                 B, D, 1 /* write_f32 */, (e->weight_mode == GL_WMODE_FQ4) ? 2 : 1 /* emit_i8 */, e->rms_eps) != PM_OK) goto fail_spec;
        gl_barrier(e, batch);

        if (e->m5_tm64_ok) {
            if (gl_launch_i4b_proj(e, batch, e->trunk_buf, &e->output, e->vocab_size, D, B, e->logits_buf) != PM_OK) goto fail_spec;
            if (pm_m5_encode_cvt_f32_bf16(batch, B, D, e->u_buf, e->act_f16_buf) != PM_OK) goto fail_spec;
            gl_barrier(e, batch);
            if (pm_m5_encode_logits_softcap_topk(batch, B, e->vocab_size, 16, 0 /* write_logits=0 */,
                                                 e->df_logit_scale, e->df_logit_softcap,
                                                 e->logits_buf, e->df_top_ids_buf, e->df_top_vals_buf) != PM_OK) goto fail_spec;
            if (pm_m5_encode_mm_bf16_tm32_raw(batch, 256, D, B, e->df_buf, (int64_t)e->df_sel_hidden.offset,
                                              e->act_f16_buf, e->df_gate_buf) != PM_OK) goto fail_spec;
            gl_barrier(e, batch);
        } else {
            if (gl_launch_i4b_proj(e, batch, e->trunk_buf, &e->output, e->vocab_size, D, B, e->logits_buf) != PM_OK) goto fail_spec;
            gl_barrier(e, batch);
            {
                PmArg a_lg[8] = {
                    arg_i(e->vocab_size), arg_i(16), arg_i(0 /* write_logits=0 */),
                    arg_f(e->df_logit_scale), arg_f(e->df_logit_softcap),
                    arg_v(e->logits_buf, 0, (int64_t)B * e->vocab_size),
                    arg_v(e->df_top_ids_buf, 0, (int64_t)B * 16),
                    arg_v(e->df_top_vals_buf, 0, (int64_t)B * 16)
                };
                if (pm_launch(batch, e->kernels[K_LOGITS_SOFTCAP_TOPK], B, 256, 256, a_lg, 8) != PM_OK) goto fail_spec;
            }
            if (gl_launch_bf16_proj(e, batch, e->df_buf, &e->df_sel_hidden, 256, D, B,
                                    e->u_buf, e->df_gate_buf) != PM_OK) goto fail_spec;
            gl_barrier(e, batch);
        }

        /* Pre-draw uniform random floats when stochastic (`temperature > 0`) */
        if (!greedy) {
            uint64_t local_rng = 0xfeedfacecafebeefULL;
            uint64_t *rp = rng_state ? rng_state : &local_rng;
            float *ur = (float *)pm_contents(e->df_urand_buf);
            for (int i = 0; i < K; i++) ur[i] = (float)gl_rng_u01(rp);
        }

        /* GPU-chained rank-256 bilinear selector walk -> writes `tok_buf[1 ..< B]` directly on GPU! */
        {
            float inv_t = 1.0f / (temperature > 1e-5f ? temperature : 1e-5f);
            PmArg a_cs[11] = {
                arg_i(B), arg_i(greedy), arg_f(inv_t),
                arg_v(e->df_top_ids_buf, 0, (int64_t)B * 16),
                arg_v(e->df_top_vals_buf, 0, (int64_t)B * 16),
                arg_v(e->df_gate_buf, 0, (int64_t)B * 256),
                arg_t_u16(e->df_buf, &e->df_sel_pred),
                arg_t_u16(e->df_buf, &e->df_sel_succ),
                arg_v(e->df_urand_buf, 0, K),
                arg_v(e->tok_buf, 0, B),
                arg_v(e->df_qprobs_buf, 0, (int64_t)K * 16)
            };
            if (pm_launch(batch, e->kernels[K_DFLASH_CHAIN_SELECT], 1, 256, 256, a_cs, 11) != PM_OK) goto fail_spec;
        }
        gl_barrier(e, batch);

        /* Encode 52-layer Trunk verification directly into the SAME command buffer (`1` pm_wait per step!) */
        if (gl_encode_trunk(e, batch, e->pos, B, 1 /* record_taps */, 0, 2 /* all B logits */,
                            greedy ? 0 : 1 /* write_logits */) != PM_OK) goto fail_spec;
    }

    if (batch) {
        double gs = 0.0;
        if (pm_wait(batch, &gs) != PM_OK) { batch = NULL; goto fail_spec; }
        batch = NULL;
        if (gpu_sec_out) *gpu_sec_out += gs;
        if (e->pending_inject_n > 0) {
            e->dflash_pos = e->pending_inject_pos0 + e->pending_inject_n;
            e->pending_inject_n = 0;
        }
    }

    uint32_t drafts[GL_MAX_SPEC_B];
    uint32_t draft_cands[GL_MAX_SPEC_B][16];
    float    draft_q_probs[GL_MAX_SPEC_B][16];
    {
        const uint32_t *tptr = (const uint32_t *)pm_contents(e->tok_buf);
        for (int i = 0; i < K; i++) drafts[i] = tptr[1 + i];
        if (!greedy) {
            const uint32_t *df_ids = (const uint32_t *)pm_contents(e->df_top_ids_buf);
            const float    *df_qp  = (const float *)pm_contents(e->df_qprobs_buf);
            for (int i = 0; i < K; i++) {
                for (int k = 0; k < 16; k++) {
                    draft_cands[i][k] = df_ids[(i + 1) * 16 + k];
                    draft_q_probs[i][k] = df_qp[i * 16 + k];
                }
            }
        }
    }

    /* ---- Lossless Greedy / Stochastic Speculative Acceptance ---- */
    {
        const uint32_t *v_top_ids = (const uint32_t *)pm_contents(e->top_ids_buf);
        const float    *v_logits  = (const float *)pm_contents(e->logits_buf);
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
                const float *row_logits = v_logits + (size_t)i * (size_t)e->vocab_size;
                int np = gl_build_filtered_dist(row_logits, e->vocab_size, temperature, top_k, top_p, min_p, p_cands, 128);
                uint32_t di = drafts[i];
                float p_d = 0.0f;
                for (int j = 0; j < np; j++) {
                    if (p_cands[j].id == di) { p_d = p_cands[j].prob; break; }
                }
                float q_d = 0.0f;
                for (int k = 0; k < 16; k++) {
                    if (draft_cands[i][k] == di) { q_d = draft_q_probs[i][k]; break; }
                }
                double ratio = (q_d > 0.0f) ? ((double)p_d / (double)q_d) : 0.0;
                if (ratio >= 1.0 || gl_rng_u01(rp) < ratio) {
                    out_toks[a++] = di;
                } else {
                    /* Residual distribution max(0, p(x) - q(x)) */
                    float r_probs[128];
                    float r_sum = 0.0f;
                    for (int j = 0; j < np; j++) {
                        uint32_t cid = p_cands[j].id;
                        float q_c = 0.0f;
                        for (int k = 0; k < 16; k++) {
                            if (draft_cands[i][k] == cid) { q_c = draft_q_probs[i][k]; break; }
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
                        bonus_tok = (np > 0) ? p_cands[0].id : v_top_ids[i * 16];
                    }
                    break;
                }
            }
            if (a == K) {
                const float *row_logits = v_logits + (size_t)K * (size_t)e->vocab_size;
                GlCand p_cands_last[128];
                int np = gl_build_filtered_dist(row_logits, e->vocab_size, temperature, top_k, top_p, min_p, p_cands_last, 128);
                if (np > 0) {
                    double u = gl_rng_u01(rp);
                    bonus_tok = p_cands_last[0].id;
                    for (int j = 0; j < np; j++) {
                        u -= (double)p_cands_last[j].prob;
                        if (u <= 0.0) { bonus_tok = p_cands_last[j].id; break; }
                    }
                } else {
                    bonus_tok = v_top_ids[K * 16];
                }
            }
        }

        out_toks[a] = bonus_tok;
        e->pending_inject_pos0 = e->pos;
        e->pending_inject_n = 1 + a;
        e->last_spec_accepted = a;
        e->pos += 1 + a;
        e->logits_row = a;
        e->gpu_argmax_valid = greedy;
        if (accepted_out) *accepted_out = a;
        return 1 + a;
    }

fail_spec:
    if (batch) pm_abort(batch);
    if (err) snprintf(err, err_cap, "Metal speculative step failed: %s", pm_log());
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
    if (K > GL_MAX_SPEC_B - 1) K = GL_MAX_SPEC_B - 1;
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

    {
        uint32_t *tptr = (uint32_t *)pm_contents(e->tok_buf);
        tptr[0] = in_tok;
        for (int i = 0; i < K; i++) tptr[1 + i] = ext_drafts[i];
    }

    int need_flush_before = 0;
    if (e->dflash_ready && e->pending_inject_n > 0) {
        if (e->pos != e->pending_inject_pos0 + e->pending_inject_n ||
            e->pending_inject_n + B > e->max_batch) {
            need_flush_before = 1;
        }
    }
    int taps_row_off = need_flush_before ? 0 : e->pending_inject_n;

    PmBatch batch = NULL;
    if (gl_begin_batch(e, &batch) != PM_OK) {
        if (err) snprintf(err, err_cap, "pm_begin failed: %s", pm_log());
        return -1;
    }
    if (need_flush_before) {
        if (gl_encode_dflash_inject(e, batch, e->pending_inject_pos0, 0, e->pending_inject_n) != PM_OK) {
            pm_abort(batch);
            if (err) snprintf(err, err_cap, "ext_drafts dflash inject failed: %s", pm_log());
            return -1;
        }
    }
    if (gl_encode_trunk(e, batch, e->pos, B, e->dflash_ready ? 1 : 0 /* record_taps */, taps_row_off,
                        2 /* all B logits */, greedy ? 0 : 1 /* write_logits */) != PM_OK) {
        pm_abort(batch);
        if (err) snprintf(err, err_cap, "ext_drafts trunk encode failed: %s", pm_log());
        return -1;
    }
    double gs = 0.0;
    if (pm_wait(batch, &gs) != PM_OK) {
        if (err) snprintf(err, err_cap, "ext_drafts wait failed: %s", pm_log());
        return -1;
    }
    if (gpu_sec_out) *gpu_sec_out += gs;
    if (need_flush_before) {
        e->dflash_pos = e->pending_inject_pos0 + e->pending_inject_n;
        e->pending_inject_n = 0;
    }

    const uint32_t *v_top_ids = (const uint32_t *)pm_contents(e->top_ids_buf);
    const float    *v_logits  = (const float *)pm_contents(e->logits_buf);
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
        /* Deterministic point-mass proposal q(x) = 1_{x == di}: accept iff u < p(di),
           otherwise sample from max(0, p(x) - 1_{x == di}) = p(x) * 1_{x != di}. */
        GlCand p_cands[128];
        for (int i = 0; i < K; i++) {
            const float *row_logits = v_logits + (size_t)i * (size_t)e->vocab_size;
            int np = gl_build_filtered_dist(row_logits, e->vocab_size, temperature, top_k, top_p, min_p, p_cands, 128);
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
                    bonus_tok = (np > 0) ? p_cands[0].id : v_top_ids[i * 16];
                }
                break;
            }
        }
        if (a == K) {
            const float *row_logits = v_logits + (size_t)K * (size_t)e->vocab_size;
            GlCand p_cands_last[128];
            int np = gl_build_filtered_dist(row_logits, e->vocab_size, temperature, top_k, top_p, min_p, p_cands_last, 128);
            if (np > 0) {
                double u = gl_rng_u01(rp);
                bonus_tok = p_cands_last[0].id;
                for (int j = 0; j < np; j++) {
                    u -= (double)p_cands_last[j].prob;
                    if (u <= 0.0) { bonus_tok = p_cands_last[j].id; break; }
                }
            } else {
                bonus_tok = v_top_ids[K * 16];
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
    e->gpu_argmax_valid = greedy;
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
