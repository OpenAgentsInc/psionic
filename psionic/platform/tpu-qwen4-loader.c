/* Firm reason: 5 (pure-C11 streaming Qwen/Qwen4-35B-A3B model.safetensors.index.json
   + multi-shard .safetensors reader, zero-HBM host-RAM mmap Layer-2 blk.1 128-shard
   3-gram PLE gather, atomic MoE-LoRA / rsLoRA + FP32 AdamW Spot preemption checkpoint
   writer/reader, and GGUF v3 --lora adapter exporter; all admission, layout transforms,
   3D MoE packing, PLE n-gram hashing, and GGUF extent checks execute in Coax #authority
   modules via psionic/platform/qwen4-train-coax.coax; zero Python). */
#define _POSIX_C_SOURCE 200809L
#include "tpu-qwen4-loader.h"

#if defined(__has_include)
#  if __has_include("qwen4-train-coax.h")
#    include "qwen4-train-coax.h"
#  else
#    include "tpu-coax.h"
#  endif
#else
#  include "qwen4-train-coax.h"
#endif

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define Q4_GGUF_MAGIC        0x46554747u
#define Q4_GGUF_VERSION      3u
#define Q4_GGUF_ALIGNMENT    32u
#define Q4_GGUF_TYPE_UINT32  4u
#define Q4_GGUF_TYPE_FLOAT32 6u
#define Q4_GGUF_TYPE_STRING  8u
#define Q4_GGUF_TYPE_UINT64  10u

static void q4_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static coax_string q4_cstr_view(const char *s) {
    coax_string cs;
    cs.data = s ? s : "";
    cs.count = s ? (int64_t)strlen(s) : 0;
    return cs;
}

static float q4_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static uint16_t q4_f32_to_bf16_rne(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

static float q4_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03ffu;
            u = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static size_t q4_st_dtype_bytes(PtQwen4StDtype dt) {
    switch (dt) {
        case PT_Q4_ST_BF16: return 2;
        case PT_Q4_ST_F32:  return 4;
        case PT_Q4_ST_F16:  return 2;
        case PT_Q4_ST_I64:  return 8;
        default:            return 0;
    }
}

static PtQwen4StDtype q4_parse_st_dtype(const char *s) {
    if (!s) return PT_Q4_ST_UNKNOWN;
    if (strcmp(s, "BF16") == 0) return PT_Q4_ST_BF16;
    if (strcmp(s, "F32") == 0)  return PT_Q4_ST_F32;
    if (strcmp(s, "F16") == 0)  return PT_Q4_ST_F16;
    if (strcmp(s, "I64") == 0)  return PT_Q4_ST_I64;
    return PT_Q4_ST_UNKNOWN;
}

static bool q4_decode_elems_to_f32(const uint8_t *src, PtQwen4StDtype dt, size_t count, float *dst) {
    if (!src || !dst) return false;
    if (dt == PT_Q4_ST_F32) {
        memcpy(dst, src, count * sizeof(float));
        return true;
    }
    if (dt == PT_Q4_ST_BF16) {
        for (size_t i = 0; i < count; i++) {
            uint16_t b = 0;
            memcpy(&b, src + i * 2u, 2u);
            dst[i] = q4_bf16_to_f32(b);
        }
        return true;
    }
    if (dt == PT_Q4_ST_F16) {
        for (size_t i = 0; i < count; i++) {
            uint16_t h = 0;
            memcpy(&h, src + i * 2u, 2u);
            dst[i] = q4_f16_to_f32(h);
        }
        return true;
    }
    return false;
}

static bool q4_sha256_bytes_hex(const void *data, size_t len, char out_hex65[65]) {
    uint8_t dummy = 0;
    coax_v_u8 dv = { (uint8_t *)(len > 0 ? data : &dummy), (int64_t)len };
    uint8_t hb[64];
    coax_v_u8 hv = { hb, 64 };
    if (!tpu_sha256_hex(dv, hv)) return false;
    memcpy(out_hex65, hb, 64);
    out_hex65[64] = '\0';
    return true;
}

static int q4_mkdir_p(const char *dir) {
    if (!dir || !dir[0]) return -1;
    char tmp[1024];
    size_t len = strlen(dir);
    if (len >= sizeof(tmp)) return -1;
    memcpy(tmp, dir, len + 1);
    for (size_t i = 1; i < len; i++) {
        if (tmp[i] == '/') {
            tmp[i] = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
            tmp[i] = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
    return 0;
}

static bool q4_write_atomic_file(const char *final_path, const void *bytes, size_t nbytes,
                                 char *err_buf, size_t err_cap) {
    char tmp_path[1088];
    int wn = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld", final_path, (long)getpid());
    if (wn <= 0 || (size_t)wn >= sizeof(tmp_path)) {
        q4_err(err_buf, err_cap, "checkpoint path too long: %s", final_path);
        return false;
    }
    int fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        q4_err(err_buf, err_cap, "open(%s) failed: %s", tmp_path, strerror(errno));
        return false;
    }
    const uint8_t *p = (const uint8_t *)bytes;
    size_t written = 0;
    while (written < nbytes) {
        ssize_t n = write(fd, p + written, nbytes - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            q4_err(err_buf, err_cap, "write(%s) failed: %s", tmp_path, strerror(errno));
            close(fd);
            (void)unlink(tmp_path);
            return false;
        }
        written += (size_t)n;
    }
    if (fsync(fd) != 0) {
        q4_err(err_buf, err_cap, "fsync(%s) failed: %s", tmp_path, strerror(errno));
        close(fd);
        (void)unlink(tmp_path);
        return false;
    }
    if (close(fd) != 0) {
        q4_err(err_buf, err_cap, "close(%s) failed: %s", tmp_path, strerror(errno));
        (void)unlink(tmp_path);
        return false;
    }
    if (rename(tmp_path, final_path) != 0) {
        q4_err(err_buf, err_cap, "rename(%s -> %s) failed: %s", tmp_path, final_path, strerror(errno));
        (void)unlink(tmp_path);
        return false;
    }
    return true;
}

void pt_qwen4_35b_a3b_config(PtQwen4Config *cfg, bool enable_mtp) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    coax_t_Qwen4Hparams hp = q4_default_hparams_35b_a3b(enable_mtp);
    cfg->n_layer = hp.n_layer;
    cfg->n_layer_nextn = hp.n_layer_nextn;
    cfg->context_length = hp.context_length;
    cfg->n_embd = hp.n_embd;
    cfg->n_vocab = hp.n_vocab;
    cfg->n_head = hp.n_head;
    cfg->n_head_kv = hp.n_head_kv;
    cfg->key_length = hp.key_length;
    cfg->value_length = hp.value_length;
    cfg->rope_dim = hp.rope_dim;
    for (int i = 0; i < 4; i++) cfg->rope_sections[i] = hp.rope_sections.e[i];
    cfg->n_expert = hp.n_expert;
    cfg->n_expert_used = hp.n_expert_used;
    cfg->n_ff_exp = hp.n_ff_exp;
    cfg->n_ff_shexp = hp.n_ff_shexp;
    cfg->ssm_conv_kernel = hp.ssm_conv_kernel;
    cfg->ssm_state_size = hp.ssm_state_size;
    cfg->ssm_group_count = hp.ssm_group_count;
    cfg->ssm_dt_rank = hp.ssm_dt_rank;
    cfg->ssm_inner_size = hp.ssm_inner_size;
    cfg->hc_count = hp.hc_count;
    cfg->hc_lowrank = hp.hc_lowrank;
    cfg->indexer_head_count = hp.indexer_head_count;
    cfg->indexer_key_length = hp.indexer_key_length;
    cfg->indexer_top_k = hp.indexer_top_k;
    cfg->full_attention_interval = hp.full_attention_interval;
    for (int i = 0; i < PT_QWEN4_MAX_LAYERS; i++) {
        cfg->is_recurrent[i] = hp.is_recurrent.e[i] != 0;
        cfg->compress_ratios[i] = hp.compress_ratios.e[i];
    }
    cfg->n_ple = hp.n_ple;
    cfg->ple_layer = hp.ple_layer;
    cfg->ple_ngram_size = hp.ple_ngram_size;
    cfg->ple_heads_per_ngram = hp.ple_heads_per_ngram;
    cfg->ple_conv_kernel = hp.ple_conv_kernel;
    cfg->ple_head_dim = hp.ple_head_dim;
    cfg->ple_eos_token_id = hp.ple_eos_token_id;
    cfg->ple_image_token_id = hp.ple_image_token_id;
    cfg->ple_multipliers_len = hp.ple_multipliers_len;
    cfg->ple_offsets_len = hp.ple_offsets_len;
    cfg->ple_vocabs_len = hp.ple_vocabs_len;
    for (int i = 0; i < PT_QWEN4_MAX_PLE_NGRAM; i++) {
        cfg->ple_layer_multipliers[i] = (uint64_t)hp.ple_layer_multipliers.e[i];
    }
    for (int i = 0; i < PT_QWEN4_MAX_PLE_HEADS; i++) {
        cfg->ple_head_offsets[i] = (uint32_t)hp.ple_head_offsets.e[i];
        cfg->ple_head_vocab_sizes[i] = (uint32_t)hp.ple_head_vocab_sizes.e[i];
    }
    cfg->ple_rows = hp.ple_rows;
    cfg->ple_shards = 128;
    cfg->ple_embd_scale = 1.0f;
    cfg->vlm_hf_prefix = true;
}

static coax_t_Qwen4Hparams q4_cfg_to_hparams(const PtQwen4Config *cfg) {
    coax_t_Qwen4Hparams hp;
    memset(&hp, 0, sizeof(hp));
    hp.n_layer = cfg->n_layer;
    hp.n_layer_nextn = cfg->n_layer_nextn;
    hp.context_length = cfg->context_length;
    hp.n_embd = cfg->n_embd;
    hp.n_vocab = cfg->n_vocab;
    hp.n_head = cfg->n_head;
    hp.n_head_kv = cfg->n_head_kv;
    hp.key_length = cfg->key_length;
    hp.value_length = cfg->value_length;
    hp.rope_dim = cfg->rope_dim;
    for (int i = 0; i < 4; i++) hp.rope_sections.e[i] = cfg->rope_sections[i];
    hp.n_expert = cfg->n_expert;
    hp.n_expert_used = cfg->n_expert_used;
    hp.n_ff_exp = cfg->n_ff_exp;
    hp.n_ff_shexp = cfg->n_ff_shexp;
    hp.ssm_conv_kernel = cfg->ssm_conv_kernel;
    hp.ssm_state_size = cfg->ssm_state_size;
    hp.ssm_group_count = cfg->ssm_group_count;
    hp.ssm_dt_rank = cfg->ssm_dt_rank;
    hp.ssm_inner_size = cfg->ssm_inner_size;
    hp.hc_count = cfg->hc_count;
    hp.hc_lowrank = cfg->hc_lowrank;
    hp.indexer_head_count = cfg->indexer_head_count;
    hp.indexer_key_length = cfg->indexer_key_length;
    hp.indexer_top_k = cfg->indexer_top_k;
    hp.full_attention_interval = cfg->full_attention_interval;
    for (int i = 0; i < PT_QWEN4_MAX_LAYERS; i++) {
        hp.is_recurrent.e[i] = cfg->is_recurrent[i];
        hp.compress_ratios.e[i] = cfg->compress_ratios[i];
    }
    hp.n_ple = cfg->n_ple;
    hp.ple_layer = cfg->ple_layer;
    hp.ple_ngram_size = cfg->ple_ngram_size;
    hp.ple_heads_per_ngram = cfg->ple_heads_per_ngram;
    hp.ple_conv_kernel = cfg->ple_conv_kernel;
    hp.ple_head_dim = cfg->ple_head_dim;
    hp.ple_eos_token_id = cfg->ple_eos_token_id;
    hp.ple_image_token_id = cfg->ple_image_token_id;
    hp.ple_multipliers_len = cfg->ple_multipliers_len;
    hp.ple_offsets_len = cfg->ple_offsets_len;
    hp.ple_vocabs_len = cfg->ple_vocabs_len;
    for (int i = 0; i < PT_QWEN4_MAX_PLE_NGRAM; i++) {
        hp.ple_layer_multipliers.e[i] = (int64_t)cfg->ple_layer_multipliers[i];
    }
    for (int i = 0; i < PT_QWEN4_MAX_PLE_HEADS; i++) {
        hp.ple_head_offsets.e[i] = (int64_t)cfg->ple_head_offsets[i];
        hp.ple_head_vocab_sizes.e[i] = (int64_t)cfg->ple_head_vocab_sizes[i];
    }
    hp.ple_rows = cfg->ple_rows;
    return hp;
}

/* ---- Minimal Zero-Allocation JSON Scanner & Safetensors Shard Mmap ---- */

typedef struct {
    const char *s;
    size_t      n;
    size_t      p;
} Q4JsonScan;

static void q4_js_ws(Q4JsonScan *sc) {
    while (sc->p < sc->n) {
        char c = sc->s[sc->p];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') sc->p++;
        else break;
    }
}

static bool q4_js_str(Q4JsonScan *sc, char *out, size_t cap) {
    q4_js_ws(sc);
    if (sc->p >= sc->n || sc->s[sc->p] != '"') return false;
    sc->p++;
    size_t w = 0;
    while (sc->p < sc->n) {
        char c = sc->s[sc->p++];
        if (c == '"') {
            if (out && cap > 0) out[w < cap ? w : (cap - 1)] = '\0';
            return out == NULL || w < cap;
        }
        if (c == '\\') {
            if (sc->p >= sc->n) return false;
            char e = sc->s[sc->p++];
            if (e == 'u') {
                if (sc->p + 4 > sc->n) return false;
                sc->p += 4;
                c = '?';
            } else {
                switch (e) {
                    case '"':  c = '"'; break;
                    case '\\': c = '\\'; break;
                    case '/':  c = '/'; break;
                    case 'n':  c = '\n'; break;
                    case 'r':  c = '\r'; break;
                    case 't':  c = '\t'; break;
                    default:   c = e; break;
                }
            }
        }
        if (out && w + 1 < cap) out[w] = c;
        w++;
    }
    return false;
}

static bool q4_js_u64(Q4JsonScan *sc, uint64_t *out) {
    q4_js_ws(sc);
    if (sc->p >= sc->n || sc->s[sc->p] < '0' || sc->s[sc->p] > '9') return false;
    uint64_t v = 0;
    while (sc->p < sc->n && sc->s[sc->p] >= '0' && sc->s[sc->p] <= '9') {
        uint64_t d = (uint64_t)(sc->s[sc->p] - '0');
        if (v > (UINT64_MAX - d) / 10ULL) return false;
        v = v * 10ULL + d;
        sc->p++;
    }
    *out = v;
    return true;
}

/* Upstream HF model.safetensors.index.json serializes metadata.total_size as an
   exact float literal with ".0" (e.g. 113646523896.0 on Qwen/Qwen4-35B-A3B).
   Accept integer literals or exact ".0+" suffixes while rejecting fractional bytes. */
static bool q4_js_exact_bytes_u64(Q4JsonScan *sc, uint64_t *out) {
    if (!q4_js_u64(sc, out)) return false;
    if (sc->p < sc->n && sc->s[sc->p] == '.') {
        sc->p++;
        if (sc->p >= sc->n || sc->s[sc->p] != '0') return false;
        while (sc->p < sc->n && sc->s[sc->p] == '0') sc->p++;
        if (sc->p < sc->n && sc->s[sc->p] >= '1' && sc->s[sc->p] <= '9') return false;
    }
    return true;
}

static bool q4_js_skip(Q4JsonScan *sc, int depth) {
    if (depth > 64) return false;
    q4_js_ws(sc);
    if (sc->p >= sc->n) return false;
    char c = sc->s[sc->p];
    if (c == '"') return q4_js_str(sc, NULL, 0);
    if (c == '{') {
        sc->p++;
        q4_js_ws(sc);
        if (sc->p < sc->n && sc->s[sc->p] == '}') { sc->p++; return true; }
        while (sc->p < sc->n) {
            if (!q4_js_str(sc, NULL, 0)) return false;
            q4_js_ws(sc);
            if (sc->p >= sc->n || sc->s[sc->p] != ':') return false;
            sc->p++;
            if (!q4_js_skip(sc, depth + 1)) return false;
            q4_js_ws(sc);
            if (sc->p < sc->n && sc->s[sc->p] == ',') { sc->p++; continue; }
            if (sc->p < sc->n && sc->s[sc->p] == '}') { sc->p++; return true; }
            return false;
        }
        return false;
    }
    if (c == '[') {
        sc->p++;
        q4_js_ws(sc);
        if (sc->p < sc->n && sc->s[sc->p] == ']') { sc->p++; return true; }
        while (sc->p < sc->n) {
            if (!q4_js_skip(sc, depth + 1)) return false;
            q4_js_ws(sc);
            if (sc->p < sc->n && sc->s[sc->p] == ',') { sc->p++; continue; }
            if (sc->p < sc->n && sc->s[sc->p] == ']') { sc->p++; return true; }
            return false;
        }
        return false;
    }
    size_t start = sc->p;
    while (sc->p < sc->n) {
        char ch = sc->s[sc->p];
        if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') break;
        sc->p++;
    }
    return sc->p > start;
}

static bool q4_open_shard_map(PtQwen4ShardMap *sm, const char *dir, const char *filename,
                              char *err_buf, size_t err_cap) {
    memset(sm, 0, sizeof(*sm));
    sm->fd = -1;
    if (!filename || !filename[0] || strchr(filename, '/')) {
        q4_err(err_buf, err_cap, "invalid shard filename '%s'", filename ? filename : "");
        return false;
    }
    snprintf(sm->filename, sizeof(sm->filename), "%s", filename);
    int pn = snprintf(sm->full_path, sizeof(sm->full_path), "%s/%s", dir, filename);
    if (pn <= 0 || (size_t)pn >= sizeof(sm->full_path)) {
        q4_err(err_buf, err_cap, "shard path too long: %s/%s", dir, filename);
        return false;
    }
    sm->fd = open(sm->full_path, O_RDONLY);
    if (sm->fd < 0) {
        q4_err(err_buf, err_cap, "open(%s) failed: %s", sm->full_path, strerror(errno));
        return false;
    }
    struct stat st;
    if (fstat(sm->fd, &st) < 0 || st.st_size < 10) {
        q4_err(err_buf, err_cap, "invalid safetensors shard size: %s", sm->full_path);
        close(sm->fd);
        sm->fd = -1;
        return false;
    }
    sm->file_size = (size_t)st.st_size;
    void *p = mmap(NULL, sm->file_size, PROT_READ, MAP_PRIVATE, sm->fd, 0);
    if (p == MAP_FAILED) {
        q4_err(err_buf, err_cap, "mmap(%s) failed: %s", sm->full_path, strerror(errno));
        close(sm->fd);
        sm->fd = -1;
        return false;
    }
    sm->mmap_base = (const uint8_t *)p;
    uint64_t hlen = 0;
    memcpy(&hlen, sm->mmap_base, 8);
    if (hlen < 2 || hlen > (uint64_t)(sm->file_size - 8) || hlen > (64ULL << 20)) {
        q4_err(err_buf, err_cap, "corrupt safetensors header length %llu in %s",
               (unsigned long long)hlen, sm->full_path);
        munmap((void *)sm->mmap_base, sm->file_size);
        close(sm->fd);
        memset(sm, 0, sizeof(*sm));
        sm->fd = -1;
        return false;
    }
    sm->header_json = (char *)malloc((size_t)hlen + 1u);
    if (!sm->header_json) {
        q4_err(err_buf, err_cap, "out of memory reading header of %s", sm->full_path);
        munmap((void *)sm->mmap_base, sm->file_size);
        close(sm->fd);
        memset(sm, 0, sizeof(*sm));
        sm->fd = -1;
        return false;
    }
    memcpy(sm->header_json, sm->mmap_base + 8, (size_t)hlen);
    sm->header_json[hlen] = '\0';
    sm->header_len = (size_t)hlen;
    sm->data_base = sm->mmap_base + 8 + (size_t)hlen;
    sm->data_size = sm->file_size - 8 - (size_t)hlen;
    return true;
}

static void q4_close_shard_map(PtQwen4ShardMap *sm) {
    if (!sm) return;
    if (sm->mmap_base) munmap((void *)sm->mmap_base, sm->file_size);
    if (sm->fd >= 0) close(sm->fd);
    free(sm->header_json);
    memset(sm, 0, sizeof(*sm));
    sm->fd = -1;
}

static bool q4_is_vision_or_aux_name(const char *name, PtQwen4StDtype dt, const PtQwen4Config *cfg) {
    if (strncmp(name, "model.visual.", 13) == 0 ||
        strncmp(name, "visual.", 7) == 0 ||
        strncmp(name, "model.vision_tower.", 19) == 0 ||
        strncmp(name, "vision_tower.", 13) == 0 ||
        strncmp(name, "model.multi_modal_projector.", 28) == 0 ||
        strncmp(name, "multi_modal_projector.", 22) == 0 ||
        strncmp(name, "base_model.model.model.visual.", 30) == 0 ||
        strncmp(name, "base_model.model.visual.", 24) == 0) {
        return true;
    }
    if (dt == PT_Q4_ST_I64 && strstr(name, ".ple.") != NULL) return true;
    if (cfg && cfg->n_layer_nextn == 0 &&
        (strncmp(name, "mtp.", 4) == 0 || strncmp(name, "model.mtp.", 10) == 0)) {
        return true;
    }
    return false;
}

static coax_t_Q4HfTensorDesc q4_bridge_classify_tensor(
    coax_t_Qwen4Hparams hp,
    const PtQwen4Config *cfg,
    const char *name,
    PtQwen4StDtype st_dtype,
    int ndims,
    const int64_t shape[4]
) {
    coax_t_Q4HfPrefix def_pref = cfg->vlm_hf_prefix
        ? COAX_Q4HfPrefix_vlm_language_model
        : COAX_Q4HfPrefix_text_causal_lm;
    coax_t_Q4PrecisionProfile prec = COAX_Q4PrecisionProfile_bf16_canonical;
    if (st_dtype == PT_Q4_ST_F32) prec = COAX_Q4PrecisionProfile_f32_master;
    else if (st_dtype == PT_Q4_ST_F16) prec = COAX_Q4PrecisionProfile_f16_canonical;

    int64_t lora_r = 8;
    if (strncmp(name, "base_model.model.", 17) == 0) {
        if (strstr(name, ".lora_A.weight") != NULL) {
            lora_r = (ndims == 3) ? shape[1] : shape[0];
        } else if (strstr(name, ".lora_B.weight") != NULL) {
            lora_r = (ndims == 3) ? shape[2] : shape[1];
        }
    }

    const char *sh_tag = strstr(name, ".ple.ple_embedding.ngram_embedding.shard_");
    if (sh_tag && cfg->ple_shards > 1 && cfg->ple_shards != 128) {
        const char *num_p = sh_tag + 41;
        char *ep = NULL;
        long sid = strtol(num_p, &ep, 10);
        if (ep && ep > num_p && strcmp(ep, ".weight") == 0) {
            coax_t_Q4HfPrefix pfx = (strncmp(name, "model.language_model.", 21) == 0)
                ? COAX_Q4HfPrefix_vlm_language_model
                : COAX_Q4HfPrefix_text_causal_lm;
            const char *lp = strstr(name, "layers.");
            long lay = lp ? strtol(lp + 7, NULL, 10) : -1;
            return q4_make_hf_desc(hp, COAX_Q4TensorKind_ple_token_embd, (int64_t)lay,
                                   pfx, prec, false, 0, cfg->ple_shards, (int64_t)sid, 0, false);
        }
    }

    return q4_parse_hf_name_ranked(hp, q4_cstr_view(name), def_pref, prec, lora_r);
}

static bool q4_add_or_find_shard(PtQwen4Index *idx, size_t *cap, const char *dir,
                                 const char *fname, int *out_sidx, char *err, size_t err_cap) {
    for (size_t i = 0; i < idx->num_shards; i++) {
        if (strcmp(idx->shards[i].filename, fname) == 0) {
            *out_sidx = (int)i;
            return true;
        }
    }
    if (idx->num_shards >= *cap) {
        size_t ncap = (*cap == 0) ? 8u : (*cap * 2u);
        PtQwen4ShardMap *ns = (PtQwen4ShardMap *)realloc(idx->shards, ncap * sizeof(PtQwen4ShardMap));
        if (!ns) { q4_err(err, err_cap, "out of memory growing shard table"); return false; }
        idx->shards = ns;
        *cap = ncap;
    }
    PtQwen4ShardMap *slot = &idx->shards[idx->num_shards];
    if (!q4_open_shard_map(slot, dir, fname, err, err_cap)) return false;
    *out_sidx = (int)idx->num_shards;
    idx->num_shards++;
    return true;
}

static bool q4_parse_shard_tensors(PtQwen4Index *idx, int shard_idx, coax_t_Qwen4Hparams hp,
                                   bool pack_experts_3d, size_t *t_cap, char *err, size_t err_cap) {
    const PtQwen4ShardMap *sm = &idx->shards[shard_idx];
    Q4JsonScan sc = { sm->header_json, sm->header_len, 0 };
    q4_js_ws(&sc);
    if (sc.p >= sc.n || sc.s[sc.p] != '{') {
        q4_err(err, err_cap, "safetensors header not JSON object in %s", sm->filename);
        return false;
    }
    sc.p++;
    q4_js_ws(&sc);
    if (sc.p < sc.n && sc.s[sc.p] == '}') return true;

    while (sc.p < sc.n) {
        char tname[PT_QWEN4_NAME_CAP];
        if (!q4_js_str(&sc, tname, sizeof(tname))) {
            q4_err(err, err_cap, "malformed tensor key in %s", sm->filename);
            return false;
        }
        q4_js_ws(&sc);
        if (sc.p >= sc.n || sc.s[sc.p] != ':') return false;
        sc.p++;
        if (strcmp(tname, "__metadata__") == 0) {
            if (!q4_js_skip(&sc, 1)) return false;
        } else {
            q4_js_ws(&sc);
            if (sc.p >= sc.n || sc.s[sc.p] != '{') return false;
            sc.p++;
            char dt_str[16] = {0};
            int64_t shape[PT_QWEN4_MAX_DIMS] = {1, 1, 1, 1, 1, 1, 1, 1};
            int ndims = 0;
            uint64_t off0 = 0, off1 = 0;
            bool got_offs = false;
            while (sc.p < sc.n) {
                q4_js_ws(&sc);
                if (sc.p < sc.n && sc.s[sc.p] == '}') { sc.p++; break; }
                char fk[32];
                if (!q4_js_str(&sc, fk, sizeof(fk))) return false;
                q4_js_ws(&sc);
                if (sc.p >= sc.n || sc.s[sc.p] != ':') return false;
                sc.p++;
                q4_js_ws(&sc);
                if (strcmp(fk, "dtype") == 0) {
                    if (!q4_js_str(&sc, dt_str, sizeof(dt_str))) return false;
                } else if (strcmp(fk, "shape") == 0) {
                    if (sc.p >= sc.n || sc.s[sc.p] != '[') return false;
                    sc.p++;
                    q4_js_ws(&sc);
                    if (sc.p < sc.n && sc.s[sc.p] == ']') { sc.p++; }
                    else {
                        while (sc.p < sc.n) {
                            uint64_t dv = 0;
                            if (ndims >= PT_QWEN4_MAX_DIMS || !q4_js_u64(&sc, &dv) || dv == 0 || dv > (uint64_t)INT64_MAX) {
                                q4_err(err, err_cap, "invalid shape on '%s'", tname);
                                return false;
                            }
                            shape[ndims++] = (int64_t)dv;
                            q4_js_ws(&sc);
                            if (sc.p < sc.n && sc.s[sc.p] == ',') { sc.p++; continue; }
                            if (sc.p < sc.n && sc.s[sc.p] == ']') { sc.p++; break; }
                            return false;
                        }
                    }
                } else if (strcmp(fk, "data_offsets") == 0) {
                    if (sc.p >= sc.n || sc.s[sc.p] != '[') return false;
                    sc.p++;
                    if (!q4_js_u64(&sc, &off0)) return false;
                    q4_js_ws(&sc);
                    if (sc.p >= sc.n || sc.s[sc.p] != ',') return false;
                    sc.p++;
                    if (!q4_js_u64(&sc, &off1)) return false;
                    q4_js_ws(&sc);
                    if (sc.p >= sc.n || sc.s[sc.p] != ']') return false;
                    sc.p++;
                    got_offs = true;
                } else {
                    if (!q4_js_skip(&sc, 2)) return false;
                }
                q4_js_ws(&sc);
                if (sc.p < sc.n && sc.s[sc.p] == ',') sc.p++;
            }

            PtQwen4StDtype sdt = q4_parse_st_dtype(dt_str);
            size_t eb = q4_st_dtype_bytes(sdt);
            if (!got_offs || eb == 0 || ndims < 1 || off1 < off0 || off1 > sm->data_size) {
                q4_err(err, err_cap, "invalid dtype/offsets on '%s' in %s", tname, sm->filename);
                return false;
            }
            uint64_t elems = 1;
            for (int d = 0; d < ndims; d++) {
                if ((uint64_t)shape[d] > UINT64_MAX / elems) return false;
                elems *= (uint64_t)shape[d];
            }
            uint64_t nbytes = off1 - off0;
            if (elems * eb != nbytes) {
                q4_err(err, err_cap, "byte extent mismatch on '%s': got %llu, expected %llu",
                       tname, (unsigned long long)nbytes, (unsigned long long)(elems * eb));
                return false;
            }

            if (idx->num_tensors >= *t_cap) {
                size_t ncap = (*t_cap == 0) ? 64u : (*t_cap * 2u);
                PtQwen4TensorEntry *nt = (PtQwen4TensorEntry *)realloc(
                    idx->tensors, ncap * sizeof(PtQwen4TensorEntry));
                if (!nt) { q4_err(err, err_cap, "out of memory growing tensor table"); return false; }
                idx->tensors = nt;
                *t_cap = ncap;
            }

            PtQwen4TensorEntry *te = &idx->tensors[idx->num_tensors];
            memset(te, 0, sizeof(*te));
            snprintf(te->name, sizeof(te->name), "%s", tname);
            te->shard_index = shard_idx;
            te->st_dtype = sdt;
            te->ndims = ndims;
            for (int d = 0; d < PT_QWEN4_MAX_DIMS; d++) te->shape[d] = shape[d];
            te->data_offset_start = off0;
            te->data_offset_end = off1;
            te->num_bytes = nbytes;
            idx->observed_total_bytes += nbytes;

            if (q4_is_vision_or_aux_name(tname, sdt, &idx->cfg)) {
                te->is_vision_or_aux = true;
                idx->vision_aux_bytes += nbytes;
                idx->num_tensors++;
            } else {
                coax_t_Q4HfTensorDesc hd = q4_bridge_classify_tensor(hp, &idx->cfg, tname, sdt, ndims, shape);
                if (hd.status != COAX_Q4BridgeStatus_ok) {
                    q4_err(err, err_cap, "safetensors-bridge refused '%s' (status=%u)", tname, (unsigned)hd.status);
                    return false;
                }
                if (hd.ndims != ndims || hd.dims.e[0] != shape[0] || hd.dims.e[1] != shape[1] ||
                    hd.dims.e[2] != shape[2] || (uint64_t)hd.elem_count != elems) {
                    q4_err(err, err_cap, "shape mismatch on '%s': got [%lld,%lld,%lld], want [%lld,%lld,%lld]",
                           tname, (long long)shape[0], (long long)shape[1], (long long)shape[2],
                           (long long)hd.dims.e[0], (long long)hd.dims.e[1], (long long)hd.dims.e[2]);
                    return false;
                }
                coax_t_Q4GgufTensorDesc gd = q4_hf_to_gguf(hp, hd);
                if (gd.status != COAX_Q4BridgeStatus_ok) {
                    q4_err(err, err_cap, "q4_hf_to_gguf failed on '%s' (status=%u)", tname, (unsigned)gd.status);
                    return false;
                }
                uint8_t gnb[PT_QWEN4_NAME_CAP];
                coax_v_u8 gnv = { gnb, PT_QWEN4_NAME_CAP - 1 };
                int64_t gnl = q4_format_gguf_name(hp, gd, gnv);
                if (gnl <= 0) {
                    q4_err(err, err_cap, "q4_format_gguf_name failed on '%s'", tname);
                    return false;
                }
                memcpy(te->gguf_name, gnb, (size_t)gnl);
                te->gguf_name[gnl] = '\0';

                te->kind = hd.kind;
                te->param_group = hd.param_group;
                te->lora_target = hd.lora_target;
                te->transform = hd.transform;
                te->layer = (int32_t)hd.layer;
                te->per_expert = hd.per_expert;
                te->expert_idx = (int32_t)hd.expert_idx;
                te->ple_shards = (int32_t)hd.ple_shards;
                te->shard_idx = (int32_t)hd.shard_idx;
                te->lora_rank = (int32_t)hd.lora_rank;
                te->lora_is_b = hd.lora_is_b;
                te->trainable = hd.trainable;
                te->ple_mmap_frozen = hd.ple_mmap_frozen;
                te->fp32_master = hd.fp32_master;
                te->fp32_ssm_state = hd.fp32_ssm_state;
                te->no_weight_decay = hd.no_weight_decay;
                te->tpu_transpose_2d = hd.tpu_transpose_2d;

                if (hd.param_group < 8u) {
                    idx->group_tensor_counts[hd.param_group]++;
                    idx->group_param_counts[hd.param_group] += elems;
                }
                if (hd.ple_mmap_frozen) {
                    idx->ple_mmap_bytes += nbytes;
                } else {
                    idx->trunk_bytes += nbytes;
                }

                if (hd.kind >= COAX_Q4TensorKind_qsa_idx_q_proj &&
                    hd.kind <= COAX_Q4TensorKind_qsa_idx_k_norm) {
                    idx->qsa_indexer_tensors++;
                    if (hd.trainable || hd.lora_target != COAX_Q4LoraTargetClass_frozen_lookup_or_router) {
                        idx->qsa_indexer_all_frozen = false;
                        q4_err(err, err_cap, "k-pool indexer tensor '%s' violated frozen invariant", tname);
                        return false;
                    }
                }

                const uint8_t *raw_ptr = sm->data_base + off0;
                if (hd.kind == COAX_Q4TensorKind_gdn_a_log && hd.lora_rank == 0 &&
                    hd.layer >= 0 && hd.layer < PT_QWEN4_MAX_LAYERS) {
                    float *alog_f = (float *)malloc((size_t)elems * sizeof(float));
                    float *ssma_f = (float *)malloc((size_t)elems * sizeof(float));
                    if (!alog_f || !ssma_f) { free(alog_f); free(ssma_f); return false; }
                    if (!q4_decode_elems_to_f32(raw_ptr, sdt, (size_t)elems, alog_f)) {
                        free(alog_f); free(ssma_f); return false;
                    }
                    coax_rv_f32 av = { alog_f, (int64_t)elems };
                    coax_v_f32 sv = { ssma_f, (int64_t)elems };
                    if (q4_ssm_a_from_hf_alog(av, sv) != COAX_Q4BridgeStatus_ok) {
                        free(alog_f); free(ssma_f);
                        q4_err(err, err_cap, "A_log -> ssm_a conversion failed on '%s'", tname);
                        return false;
                    }
                    free(alog_f);
                    free(idx->gdn_ssm_a_f32[hd.layer]);
                    idx->gdn_ssm_a_f32[hd.layer] = ssma_f;
                    idx->has_gdn_ssm_a[hd.layer] = true;
                } else if (hd.kind == COAX_Q4TensorKind_gdn_dt_bias && hd.lora_rank == 0 &&
                           hd.layer >= 0 && hd.layer < PT_QWEN4_MAX_LAYERS) {
                    float *dtb = (float *)malloc((size_t)elems * sizeof(float));
                    if (!dtb || !q4_decode_elems_to_f32(raw_ptr, sdt, (size_t)elems, dtb)) {
                        free(dtb); return false;
                    }
                    free(idx->gdn_dt_bias_f32[hd.layer]);
                    idx->gdn_dt_bias_f32[hd.layer] = dtb;
                }

                if (pack_experts_3d && hd.lora_rank == 0 &&
                    hd.layer >= 0 && hd.layer < PT_QWEN4_MAX_LAYERS &&
                    (hd.kind == COAX_Q4TensorKind_moe_gate_exps ||
                     hd.kind == COAX_Q4TensorKind_moe_up_exps ||
                     hd.kind == COAX_Q4TensorKind_moe_gate_up_exps ||
                     hd.kind == COAX_Q4TensorKind_moe_down_exps)) {
                    int64_t n_exp = idx->cfg.n_expert;
                    if (hd.kind == COAX_Q4TensorKind_moe_gate_up_exps) {
                        if (hd.per_expert || (shape[1] % 2) != 0) return false;
                        int64_t r_out = shape[1] / 2;
                        int64_t c_in  = shape[2];
                        size_t stride = (size_t)(r_out * c_in);
                        size_t tot3d  = (size_t)n_exp * stride;
                        if (!idx->moe_gate_tpu_3d[hd.layer]) {
                            idx->moe_gate_tpu_3d[hd.layer] = (float *)calloc(tot3d, sizeof(float));
                            if (!idx->moe_gate_tpu_3d[hd.layer]) return false;
                        }
                        if (!idx->moe_up_tpu_3d[hd.layer]) {
                            idx->moe_up_tpu_3d[hd.layer] = (float *)calloc(tot3d, sizeof(float));
                            if (!idx->moe_up_tpu_3d[hd.layer]) return false;
                        }
                        float *tmp2d = (float *)malloc(stride * sizeof(float));
                        if (!tmp2d) return false;
                        coax_v_f32 vg3d = { idx->moe_gate_tpu_3d[hd.layer], (int64_t)tot3d };
                        coax_v_f32 vu3d = { idx->moe_up_tpu_3d[hd.layer],   (int64_t)tot3d };
                        for (int64_t e = 0; e < n_exp; e++) {
                            const uint8_t *egate = raw_ptr + ((size_t)e * 2u * stride) * eb;
                            const uint8_t *eup   = egate + stride * eb;
                            if (!q4_decode_elems_to_f32(egate, sdt, stride, tmp2d)) { free(tmp2d); return false; }
                            coax_rv_f32 v2d_g = { tmp2d, (int64_t)stride };
                            if (q4_moe_pack_expert_tpu(n_exp, r_out, c_in, e, v2d_g, vg3d) != COAX_Q4BridgeStatus_ok) {
                                free(tmp2d);
                                q4_err(err, err_cap, "q4_moe_pack_expert_tpu(gate) failed on '%s' expert %lld",
                                       tname, (long long)e);
                                return false;
                            }
                            if (!q4_decode_elems_to_f32(eup, sdt, stride, tmp2d)) { free(tmp2d); return false; }
                            coax_rv_f32 v2d_u = { tmp2d, (int64_t)stride };
                            if (q4_moe_pack_expert_tpu(n_exp, r_out, c_in, e, v2d_u, vu3d) != COAX_Q4BridgeStatus_ok) {
                                free(tmp2d);
                                q4_err(err, err_cap, "q4_moe_pack_expert_tpu(up) failed on '%s' expert %lld",
                                       tname, (long long)e);
                                return false;
                            }
                        }
                        free(tmp2d);
                    } else {
                        float **slot3d = (hd.kind == COAX_Q4TensorKind_moe_gate_exps) ? &idx->moe_gate_tpu_3d[hd.layer]
                                       : (hd.kind == COAX_Q4TensorKind_moe_up_exps)   ? &idx->moe_up_tpu_3d[hd.layer]
                                                                                      : &idx->moe_down_tpu_3d[hd.layer];
                        int64_t r_out = hd.per_expert ? shape[0] : shape[1];
                        int64_t c_in  = hd.per_expert ? shape[1] : shape[2];
                        size_t stride = (size_t)(r_out * c_in);
                        size_t tot3d = (size_t)n_exp * stride;
                        if (!*slot3d) {
                            *slot3d = (float *)calloc(tot3d, sizeof(float));
                            if (!*slot3d) return false;
                        }
                        float *tmp2d = (float *)malloc(stride * sizeof(float));
                        if (!tmp2d) return false;
                        coax_v_f32 v3d = { *slot3d, (int64_t)tot3d };
                        int64_t e_begin = hd.per_expert ? hd.expert_idx : 0;
                        int64_t e_end   = hd.per_expert ? (hd.expert_idx + 1) : n_exp;
                        for (int64_t e = e_begin; e < e_end; e++) {
                            const uint8_t *esrc = raw_ptr + (hd.per_expert ? 0u : ((size_t)e * stride * eb));
                            if (!q4_decode_elems_to_f32(esrc, sdt, stride, tmp2d)) { free(tmp2d); return false; }
                            coax_rv_f32 v2d = { tmp2d, (int64_t)stride };
                            if (q4_moe_pack_expert_tpu(n_exp, r_out, c_in, e, v2d, v3d) != COAX_Q4BridgeStatus_ok) {
                                free(tmp2d);
                                q4_err(err, err_cap, "q4_moe_pack_expert_tpu failed on '%s' expert %lld",
                                       tname, (long long)e);
                                return false;
                            }
                        }
                        free(tmp2d);
                    }
                    idx->has_packed_moe[hd.layer] = (
                        idx->moe_gate_tpu_3d[hd.layer] != NULL &&
                        idx->moe_up_tpu_3d[hd.layer] != NULL &&
                        idx->moe_down_tpu_3d[hd.layer] != NULL
                    );
                }
                idx->num_tensors++;
            }
        }
        q4_js_ws(&sc);
        if (sc.p < sc.n && sc.s[sc.p] == ',') { sc.p++; continue; }
        if (sc.p < sc.n && sc.s[sc.p] == '}') break;
        return false;
    }
    return true;
}

PtStatus pt_qwen4_index_open(const char *model_dir,
                             const PtQwen4Config *cfg,
                             bool pack_experts_3d,
                             PtQwen4Index *out_idx,
                             char *err_buf,
                             size_t err_cap) {
    if (!model_dir || !cfg || !out_idx) {
        q4_err(err_buf, err_cap, "null argument to pt_qwen4_index_open");
        return PT_ARGUMENT;
    }
    memset(out_idx, 0, sizeof(*out_idx));
    out_idx->cfg = *cfg;
    if (out_idx->cfg.ple_shards <= 0) out_idx->cfg.ple_shards = 1;
    if (out_idx->cfg.ple_embd_scale <= 0.0f) out_idx->cfg.ple_embd_scale = 1.0f;
    out_idx->qsa_indexer_all_frozen = true;
    out_idx->tpu_ple_hbm_bytes = 0;

    coax_t_Qwen4Hparams hp = q4_cfg_to_hparams(&out_idx->cfg);
    coax_t_Qwen4AdmitPlan adm = q4_admit_hparams_c(hp);
    if (adm.status != COAX_Qwen4AdmitStatus_ok) {
        q4_err(err_buf, err_cap, "qwen4_admit_gguf refused PtQwen4Config (status=%u)", (unsigned)adm.status);
        return PT_ARGUMENT;
    }

    char idx_path[1088];
    int in = snprintf(idx_path, sizeof(idx_path), "%s/model.safetensors.index.json", model_dir);
    if (in <= 0 || (size_t)in >= sizeof(idx_path)) return PT_ARGUMENT;

    size_t shard_cap = 0, tensor_cap = 0;
    FILE *ifp = fopen(idx_path, "rb");
    if (ifp) {
        if (fseek(ifp, 0, SEEK_END) != 0) { fclose(ifp); return PT_ARGUMENT; }
        long isz = ftell(ifp);
        if (isz < 2 || isz > (64L << 20) || fseek(ifp, 0, SEEK_SET) != 0) {
            fclose(ifp);
            q4_err(err_buf, err_cap, "invalid model.safetensors.index.json size");
            return PT_ARGUMENT;
        }
        char *ibuf = (char *)malloc((size_t)isz + 1u);
        if (!ibuf) { fclose(ifp); return PT_MEMORY; }
        if (fread(ibuf, 1, (size_t)isz, ifp) != (size_t)isz) {
            free(ibuf); fclose(ifp); return PT_ARGUMENT;
        }
        ibuf[isz] = '\0';
        fclose(ifp);

        Q4JsonScan sc = { ibuf, (size_t)isz, 0 };
        q4_js_ws(&sc);
        if (sc.p >= sc.n || sc.s[sc.p] != '{') {
            free(ibuf);
            pt_qwen4_index_close(out_idx);
            q4_err(err_buf, err_cap, "index.json is not a JSON object");
            return PT_ARGUMENT;
        }
        sc.p++;
        while (sc.p < sc.n) {
            q4_js_ws(&sc);
            if (sc.p < sc.n && sc.s[sc.p] == '}') break;
            char top_k[64];
            if (!q4_js_str(&sc, top_k, sizeof(top_k))) { free(ibuf); pt_qwen4_index_close(out_idx); return PT_ARGUMENT; }
            q4_js_ws(&sc);
            if (sc.p >= sc.n || sc.s[sc.p] != ':') { free(ibuf); pt_qwen4_index_close(out_idx); return PT_ARGUMENT; }
            sc.p++;
            q4_js_ws(&sc);
            if (strcmp(top_k, "metadata") == 0 && sc.p < sc.n && sc.s[sc.p] == '{') {
                sc.p++;
                while (sc.p < sc.n) {
                    q4_js_ws(&sc);
                    if (sc.p < sc.n && sc.s[sc.p] == '}') { sc.p++; break; }
                    char mk[64];
                    if (!q4_js_str(&sc, mk, sizeof(mk))) { free(ibuf); pt_qwen4_index_close(out_idx); return PT_ARGUMENT; }
                    q4_js_ws(&sc);
                    if (sc.p >= sc.n || sc.s[sc.p] != ':') { free(ibuf); pt_qwen4_index_close(out_idx); return PT_ARGUMENT; }
                    sc.p++;
                    if (strcmp(mk, "total_size") == 0) {
                        if (!q4_js_exact_bytes_u64(&sc, &out_idx->declared_total_bytes)) {
                            free(ibuf); pt_qwen4_index_close(out_idx); return PT_ARGUMENT;
                        }
                    } else if (!q4_js_skip(&sc, 2)) {
                        free(ibuf); pt_qwen4_index_close(out_idx); return PT_ARGUMENT;
                    }
                    q4_js_ws(&sc);
                    if (sc.p < sc.n && sc.s[sc.p] == ',') sc.p++;
                }
            } else if (strcmp(top_k, "weight_map") == 0 && sc.p < sc.n && sc.s[sc.p] == '{') {
                sc.p++;
                while (sc.p < sc.n) {
                    q4_js_ws(&sc);
                    if (sc.p < sc.n && sc.s[sc.p] == '}') { sc.p++; break; }
                    char wname[PT_QWEN4_NAME_CAP];
                    char sfile[256];
                    if (!q4_js_str(&sc, wname, sizeof(wname))) { free(ibuf); pt_qwen4_index_close(out_idx); return PT_ARGUMENT; }
                    q4_js_ws(&sc);
                    if (sc.p >= sc.n || sc.s[sc.p] != ':') { free(ibuf); pt_qwen4_index_close(out_idx); return PT_ARGUMENT; }
                    sc.p++;
                    if (!q4_js_str(&sc, sfile, sizeof(sfile))) { free(ibuf); pt_qwen4_index_close(out_idx); return PT_ARGUMENT; }
                    int sidx = -1;
                    if (!q4_add_or_find_shard(out_idx, &shard_cap, model_dir, sfile, &sidx, err_buf, err_cap)) {
                        free(ibuf); pt_qwen4_index_close(out_idx); return PT_ARGUMENT;
                    }
                    q4_js_ws(&sc);
                    if (sc.p < sc.n && sc.s[sc.p] == ',') sc.p++;
                }
            } else if (!q4_js_skip(&sc, 1)) {
                free(ibuf); pt_qwen4_index_close(out_idx); return PT_ARGUMENT;
            }
            q4_js_ws(&sc);
            if (sc.p < sc.n && sc.s[sc.p] == ',') sc.p++;
        }
        free(ibuf);
    } else {
        int sidx = -1;
        if (!q4_add_or_find_shard(out_idx, &shard_cap, model_dir, "model.safetensors", &sidx, err_buf, err_cap) &&
            !q4_add_or_find_shard(out_idx, &shard_cap, model_dir, "adapter_model.safetensors", &sidx, err_buf, err_cap)) {
            pt_qwen4_index_close(out_idx);
            return PT_ARGUMENT;
        }
    }

    if (out_idx->num_shards == 0) {
        pt_qwen4_index_close(out_idx);
        q4_err(err_buf, err_cap, "no safetensors shards found in %s", model_dir);
        return PT_ARGUMENT;
    }

    for (size_t s = 0; s < out_idx->num_shards; s++) {
        if (!q4_parse_shard_tensors(out_idx, (int)s, hp, pack_experts_3d, &tensor_cap, err_buf, err_cap)) {
            pt_qwen4_index_close(out_idx);
            return PT_ARGUMENT;
        }
    }

    if (out_idx->declared_total_bytes > 0 && out_idx->declared_total_bytes != out_idx->observed_total_bytes) {
        q4_err(err_buf, err_cap, "index.json total_size mismatch: declared %llu vs observed %llu",
               (unsigned long long)out_idx->declared_total_bytes,
               (unsigned long long)out_idx->observed_total_bytes);
        pt_qwen4_index_close(out_idx);
        return PT_ARGUMENT;
    }

    /* Compute deterministic base_sha256 over shard header JSONs + tensor byte sizes. */
    size_t dig_cap = 512;
    for (size_t s = 0; s < out_idx->num_shards; s++) {
        dig_cap += out_idx->shards[s].header_len + strlen(out_idx->shards[s].filename) + 32u;
    }
    char *dig_buf = (char *)malloc(dig_cap);
    if (!dig_buf) { pt_qwen4_index_close(out_idx); return PT_MEMORY; }
    size_t dp = 0;
    dp += (size_t)snprintf(dig_buf + dp, dig_cap - dp, "qwen4exp:shards=%zu:bytes=%llu:",
                           out_idx->num_shards, (unsigned long long)out_idx->observed_total_bytes);
    for (size_t s = 0; s < out_idx->num_shards; s++) {
        dp += (size_t)snprintf(dig_buf + dp, dig_cap - dp, "%s:", out_idx->shards[s].filename);
        memcpy(dig_buf + dp, out_idx->shards[s].header_json, out_idx->shards[s].header_len);
        dp += out_idx->shards[s].header_len;
    }
    bool h_ok = q4_sha256_bytes_hex(dig_buf, dp, out_idx->base_sha256);
    free(dig_buf);
    if (!h_ok) { pt_qwen4_index_close(out_idx); return PT_DEVICE; }
    return PT_OK;
}

const PtQwen4TensorEntry *pt_qwen4_index_find(const PtQwen4Index *idx,
                                              const char *hf_name,
                                              const void **out_mmap_ptr) {
    if (!idx || !hf_name) return NULL;
    for (size_t i = 0; i < idx->num_tensors; i++) {
        if (strcmp(idx->tensors[i].name, hf_name) == 0) {
            if (out_mmap_ptr) {
                const PtQwen4ShardMap *sm = &idx->shards[idx->tensors[i].shard_index];
                *out_mmap_ptr = sm->data_base + idx->tensors[i].data_offset_start;
            }
            return &idx->tensors[i];
        }
    }
    return NULL;
}

void pt_qwen4_index_close(PtQwen4Index *idx) {
    if (!idx) return;
    if (idx->shards) {
        for (size_t i = 0; i < idx->num_shards; i++) q4_close_shard_map(&idx->shards[i]);
        free(idx->shards);
    }
    free(idx->tensors);
    for (int l = 0; l < PT_QWEN4_MAX_LAYERS; l++) {
        free(idx->gdn_ssm_a_f32[l]);
        free(idx->gdn_dt_bias_f32[l]);
        free(idx->moe_gate_tpu_3d[l]);
        free(idx->moe_up_tpu_3d[l]);
        free(idx->moe_down_tpu_3d[l]);
    }
    memset(idx, 0, sizeof(*idx));
}

/* ---- Zero-HBM Host-RAM mmap Layer-2 (blk.1) 128-Shard 3-Gram PLE Gather ---- */

PtStatus pt_qwen4_ple_bind_host(const PtQwen4Index *idx,
                                PtQwen4PleHost *out_ple,
                                char *err_buf,
                                size_t err_cap) {
    if (!idx || !out_ple) return PT_ARGUMENT;
    memset(out_ple, 0, sizeof(*out_ple));
    if (idx->cfg.n_ple != 1) {
        q4_err(err_buf, err_cap, "checkpoint has n_ple=%lld (expected 1)", (long long)idx->cfg.n_ple);
        return PT_ARGUMENT;
    }
    int64_t n_shards = idx->cfg.ple_shards > 0 ? idx->cfg.ple_shards : 1;
    if (n_shards < 1 || n_shards > PT_QWEN4_MAX_PLE_SHARDS || idx->cfg.ple_rows % n_shards != 0) {
        q4_err(err_buf, err_cap, "invalid ple_shards=%lld for ple_rows=%lld",
               (long long)n_shards, (long long)idx->cfg.ple_rows);
        return PT_ARGUMENT;
    }

    out_ple->ple_layer = idx->cfg.ple_layer;
    out_ple->ple_shards = n_shards;
    out_ple->rows_per_shard = idx->cfg.ple_rows / n_shards;
    out_ple->total_rows = idx->cfg.ple_rows;
    out_ple->head_dim = idx->cfg.ple_head_dim;
    out_ple->ngram_size = idx->cfg.ple_ngram_size;
    out_ple->heads_per_ngram = idx->cfg.ple_heads_per_ngram;
    out_ple->n_heads = qwen4_ple_head_count(out_ple->ngram_size, out_ple->heads_per_ngram);
    out_ple->vocab_size = idx->cfg.n_vocab;
    out_ple->eos_pad_token = (int32_t)idx->cfg.ple_eos_token_id;
    out_ple->image_token = (int32_t)(idx->cfg.ple_image_token_id != 0
                                     ? idx->cfg.ple_image_token_id
                                     : idx->cfg.ple_eos_token_id);
    out_ple->embd_scale = idx->cfg.ple_embd_scale > 0.0f ? idx->cfg.ple_embd_scale : 1.0f;
    for (int i = 0; i < PT_QWEN4_MAX_PLE_NGRAM; i++) {
        out_ple->multipliers[i] = idx->cfg.ple_layer_multipliers[i];
    }
    for (int i = 0; i < PT_QWEN4_MAX_PLE_HEADS; i++) {
        out_ple->head_offsets[i] = idx->cfg.ple_head_offsets[i];
        out_ple->head_vocab_sizes[i] = idx->cfg.ple_head_vocab_sizes[i];
    }

    int64_t found_shards = 0;
    for (size_t i = 0; i < idx->num_tensors; i++) {
        const PtQwen4TensorEntry *te = &idx->tensors[i];
        if (!te->is_vision_or_aux && te->kind == COAX_Q4TensorKind_ple_token_embd &&
            te->lora_rank == 0 && te->layer == out_ple->ple_layer) {
            if (te->ple_shards != n_shards || te->shard_idx < 0 || te->shard_idx >= n_shards ||
                out_ple->shard_ptrs[te->shard_idx] != NULL) {
                q4_err(err_buf, err_cap, "duplicate or mismatched PLE shard %d/%d",
                       te->shard_idx, te->ple_shards);
                return PT_ARGUMENT;
            }
            const PtQwen4ShardMap *sm = &idx->shards[te->shard_index];
            out_ple->shard_ptrs[te->shard_idx] = sm->data_base + te->data_offset_start;
            out_ple->shard_dtypes[te->shard_idx] = te->st_dtype;
            out_ple->host_mmap_bytes += te->num_bytes;
            found_shards++;
        }
    }
    if (found_shards != n_shards) {
        q4_err(err_buf, err_cap, "bound %lld of %lld expected PLE shards",
               (long long)found_shards, (long long)n_shards);
        return PT_ARGUMENT;
    }
    out_ple->tpu_hbm_bytes = 0;
    return PT_OK;
}

PtStatus pt_qwen4_ple_gather_host(const PtQwen4PleHost *ple,
                                  const int32_t *tokens,
                                  const int64_t *segment_id,
                                  const bool *state_reset,
                                  const uint8_t *is_embd,
                                  int64_t seq_len,
                                  int32_t *out_row_ids,
                                  uint16_t *out_bf16,
                                  float *out_f32,
                                  char *err_buf,
                                  size_t err_cap) {
    if (!ple || !tokens || !segment_id || !state_reset || seq_len < 1 || ple->n_heads < 1) {
        q4_err(err_buf, err_cap, "invalid arguments to pt_qwen4_ple_gather_host");
        return PT_ARGUMENT;
    }

    coax_t_Q4PleHashConfig hcfg;
    hcfg.ngram_size = ple->ngram_size;
    hcfg.heads_per_ngram = ple->heads_per_ngram;
    hcfg.eos_token_id = ple->eos_pad_token;
    hcfg.image_token_id = ple->image_token;
    hcfg.vocab_size = ple->vocab_size;

    coax_rv_u64 mult_v = { ple->multipliers, ple->ngram_size };
    coax_rv_u32 off_v  = { ple->head_offsets, ple->n_heads };
    coax_rv_u32 voc_v  = { ple->head_vocab_sizes, ple->n_heads };
    coax_rv_s32 tok_all_v = { tokens, seq_len };
    coax_rv_s64 seg_all_v = { segment_id, seq_len };
    coax_rv_bool rst_all_v = { (const _Bool *)state_reset, seq_len };

    int64_t n_prev = ple->ngram_size - 1;
    int64_t ple_dim = ple->n_heads * ple->head_dim;

    for (int64_t t = 0; t < seq_len; t++) {
        size_t row_base = (size_t)t * (size_t)ple->n_heads;
        size_t vec_base = (size_t)t * (size_t)ple_dim;

        if (segment_id[t] <= 0) {
            if (out_row_ids) {
                for (int64_t h = 0; h < ple->n_heads; h++) out_row_ids[row_base + (size_t)h] = -1;
            }
            if (out_bf16) memset(out_bf16 + vec_base, 0, (size_t)ple_dim * sizeof(uint16_t));
            if (out_f32)  memset(out_f32 + vec_base, 0, (size_t)ple_dim * sizeof(float));
            continue;
        }

        /* Extract state_reset-isolated lookback [tok_t, tok_{t-1}, ...] via #authority pack-doc.coax! */
        int32_t ng_lookback[8] = {0};
        coax_v_s32 ng_v = { ng_lookback, ple->ngram_size };
        if (pd_ngram_lookback(tok_all_v, seg_all_v, rst_all_v, t, ple->ngram_size,
                              ple->eos_pad_token, ng_v) != COAX_PdStatus_ok) {
            q4_err(err_buf, err_cap, "pd_ngram_lookback failed at t=%lld", (long long)t);
            return PT_ARGUMENT;
        }

        /* Convert newest-first lookback[1..n_prev] -> oldest-first prev[0..n_prev-1] for #authority ple.coax! */
        int32_t prev_buf[8] = {0};
        for (int64_t k = 0; k < n_prev; k++) {
            prev_buf[k] = ng_lookback[n_prev - k];
        }
        uint8_t eb_one = is_embd ? is_embd[t] : 0u;
        int32_t rows_t[PT_QWEN4_MAX_PLE_HEADS] = {0};
        int32_t work_t[PT_QWEN4_MAX_PLE_HEADS] = {0};
        coax_v_s32 prev_v = { prev_buf, n_prev };
        coax_rv_s32 one_tok_v = { &tokens[t], 1 };
        coax_rv_u8 one_eb_v = { &eb_one, 1 };
        coax_v_s32 rows_v = { rows_t, ple->n_heads };
        coax_v_s32 work_v = { work_t, ple->n_heads };

        coax_t_Q4PleHashResult hr = q4_ple_hash(
            hcfg, mult_v, off_v, voc_v, prev_v, one_tok_v, one_eb_v, rows_v, work_v, false);
        if (hr.status != COAX_Q4PleStatus_ok || hr.written != ple->n_heads) {
            q4_err(err_buf, err_cap, "q4_ple_hash refused token %d at t=%lld (status=%u)",
                   (int)tokens[t], (long long)t, (unsigned)hr.status);
            return PT_ARGUMENT;
        }

        for (int64_t h = 0; h < ple->n_heads; h++) {
            int64_t r = (int64_t)rows_t[h];
            if (r < 0 || r >= ple->total_rows) {
                q4_err(err_buf, err_cap, "PLE row %lld out of bounds [0, %lld)",
                       (long long)r, (long long)ple->total_rows);
                return PT_ARGUMENT;
            }
            if (out_row_ids) out_row_ids[row_base + (size_t)h] = (int32_t)r;

            int64_t s_id = r / ple->rows_per_shard;
            int64_t s_row = r % ple->rows_per_shard;
            PtQwen4StDtype dt = ple->shard_dtypes[s_id];
            size_t row_bytes = (size_t)ple->head_dim * q4_st_dtype_bytes(dt);
            const uint8_t *row_ptr = ple->shard_ptrs[s_id] + (size_t)s_row * row_bytes;
            size_t dst_off = vec_base + (size_t)(h * ple->head_dim);

            if (dt == PT_Q4_ST_BF16 && ple->embd_scale == 1.0f && out_bf16 && !out_f32) {
                memcpy(out_bf16 + dst_off, row_ptr, (size_t)ple->head_dim * sizeof(uint16_t));
            } else {
                float tmp_f[1024];
                float *f_dst = out_f32 ? (out_f32 + dst_off) : tmp_f;
                if ((size_t)ple->head_dim > 1024u && !out_f32) return PT_ARGUMENT;
                if (!q4_decode_elems_to_f32(row_ptr, dt, (size_t)ple->head_dim, f_dst)) return PT_ARGUMENT;
                if (ple->embd_scale != 1.0f) {
                    for (int64_t d = 0; d < ple->head_dim; d++) f_dst[d] *= ple->embd_scale;
                }
                if (out_bf16) {
                    for (int64_t d = 0; d < ple->head_dim; d++) {
                        out_bf16[dst_off + (size_t)d] = q4_f32_to_bf16_rne(f_dst[d]);
                    }
                }
            }
        }
    }
    return PT_OK;
}

/* ---- MoE-LoRA / rsLoRA State Allocation & Spot Preemption Checkpointing ---- */

static uint64_t q4_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static bool q4_push_lora_pair(coax_t_Qwen4Hparams hp, const PtQwen4Config *cfg,
                              coax_t_Q4TensorKind kind, int64_t layer,
                              int32_t rank, double alpha,
                              PtQwen4LoraSet *lora, size_t *cap,
                              char *err_buf, size_t err_cap) {
    coax_t_Q4HfPrefix pref = cfg->vlm_hf_prefix
        ? COAX_Q4HfPrefix_vlm_language_model
        : COAX_Q4HfPrefix_text_causal_lm;
    coax_t_Q4LoraPairPlan plan = q4_build_lora_pair(
        hp, kind, layer, pref, COAX_Q4PrecisionProfile_f32_master, rank, alpha);
    if (plan.status != COAX_Q4BridgeStatus_ok) {
        q4_err(err_buf, err_cap, "q4_build_lora_pair refused kind=%u layer=%lld r=%d alpha=%g (st=%u)",
               (unsigned)kind, (long long)layer, (int)rank, alpha, (unsigned)plan.status);
        return false;
    }
    if (lora->num_pairs >= *cap) {
        size_t ncap = (*cap == 0) ? 64u : (*cap * 2u);
        PtQwen4LoraPairDesc *np = (PtQwen4LoraPairDesc *)realloc(
            lora->pairs, ncap * sizeof(PtQwen4LoraPairDesc));
        if (!np) return false;
        lora->pairs = np;
        *cap = ncap;
    }
    PtQwen4LoraPairDesc *pd = &lora->pairs[lora->num_pairs];
    memset(pd, 0, sizeof(*pd));
    pd->kind = (uint8_t)kind;
    pd->target_class = plan.target_class;
    pd->layer = (int32_t)layer;
    pd->rank = rank;
    pd->ndims = (int32_t)plan.hf_a.ndims;
    pd->alpha = alpha;
    pd->rslora_scale = plan.rslora_scale;
    pd->effective_gguf_alpha = plan.effective_gguf_alpha;
    for (int d = 0; d < 4; d++) {
        pd->hf_a_dims[d] = plan.hf_a.dims.e[d];
        pd->hf_b_dims[d] = plan.hf_b.dims.e[d];
        pd->gguf_a_dims[d] = plan.gguf_a.dims.e[d];
        pd->gguf_b_dims[d] = plan.gguf_b.dims.e[d];
    }
    pd->a_elems = (size_t)plan.hf_a.elem_count;
    pd->b_elems = (size_t)plan.hf_b.elem_count;
    pd->offset_a = lora->total_params;
    pd->offset_b = lora->total_params + pd->a_elems;
    lora->total_params += pd->a_elems + pd->b_elems;

    uint8_t nb[PT_QWEN4_NAME_CAP];
    coax_v_u8 nv = { nb, PT_QWEN4_NAME_CAP - 1 };
    int64_t l1 = q4_format_hf_name(hp, plan.hf_a, nv);
    if (l1 <= 0) return false;
    memcpy(pd->hf_name_a, nb, (size_t)l1); pd->hf_name_a[l1] = '\0';

    int64_t l2 = q4_format_hf_name(hp, plan.hf_b, nv);
    if (l2 <= 0) return false;
    memcpy(pd->hf_name_b, nb, (size_t)l2); pd->hf_name_b[l2] = '\0';

    int64_t l3 = q4_format_gguf_name(hp, plan.gguf_a, nv);
    if (l3 <= 0) return false;
    memcpy(pd->gguf_name_a, nb, (size_t)l3); pd->gguf_name_a[l3] = '\0';

    int64_t l4 = q4_format_gguf_name(hp, plan.gguf_b, nv);
    if (l4 <= 0) return false;
    memcpy(pd->gguf_name_b, nb, (size_t)l4); pd->gguf_name_b[l4] = '\0';

    lora->num_pairs++;
    return true;
}

PtStatus pt_qwen4_lora_init(const PtQwen4Config *cfg,
                            int32_t r_attn,
                            double alpha_attn,
                            int32_t r_exp,
                            double alpha_exp,
                            bool include_routed_3d,
                            bool include_mtp,
                            bool mtp_only,
                            uint64_t init_seed,
                            PtQwen4LoraSet *out_lora,
                            char *err_buf,
                            size_t err_cap) {
    if (!cfg || !out_lora) return PT_ARGUMENT;
    memset(out_lora, 0, sizeof(*out_lora));
    out_lora->cfg = *cfg;
    if (!include_mtp) out_lora->cfg.n_layer_nextn = 0;

    coax_t_Qwen4Hparams hp = q4_cfg_to_hparams(&out_lora->cfg);
    if (q4_admit_hparams_c(hp).status != COAX_Qwen4AdmitStatus_ok) {
        q4_err(err_buf, err_cap, "invalid PtQwen4Config in pt_qwen4_lora_init");
        return PT_ARGUMENT;
    }
    double sc_attn = q4_rslora_scale(r_attn, alpha_attn);
    double sc_exp  = q4_rslora_scale(r_exp, alpha_exp);
    if (sc_attn == 0.0 || (include_routed_3d && sc_exp == 0.0)) {
        q4_err(err_buf, err_cap, "invalid rsLoRA rank/alpha (r_attn=%d, alpha_attn=%g, r_exp=%d, alpha_exp=%g)",
               (int)r_attn, alpha_attn, (int)r_exp, alpha_exp);
        return PT_ARGUMENT;
    }
    if (mtp_only && hp.n_layer_nextn != 1) {
        q4_err(err_buf, err_cap, "mtp_only requested when n_layer_nextn == 0");
        return PT_ARGUMENT;
    }

    out_lora->r_attn = r_attn;
    out_lora->alpha_attn = alpha_attn;
    out_lora->r_exp = r_exp;
    out_lora->alpha_exp = alpha_exp;
    out_lora->rslora_scale_attn = sc_attn;
    out_lora->rslora_scale_exp = sc_exp;
    out_lora->gguf_alpha_attn = alpha_attn * sqrt((double)r_attn);
    out_lora->gguf_alpha_exp = alpha_exp * sqrt((double)r_exp);
    out_lora->include_routed_3d = include_routed_3d;
    out_lora->include_mtp = include_mtp && (hp.n_layer_nextn == 1);
    out_lora->mtp_only = mtp_only;

    static const coax_t_Q4TensorKind kHcKinds[6] = {
        COAX_Q4TensorKind_hc_attn_down, COAX_Q4TensorKind_hc_attn_up, COAX_Q4TensorKind_hc_attn_inject,
        COAX_Q4TensorKind_hc_ffn_down,  COAX_Q4TensorKind_hc_ffn_up,  COAX_Q4TensorKind_hc_ffn_inject
    };
    static const coax_t_Q4TensorKind kGdnKinds[5] = {
        COAX_Q4TensorKind_gdn_wqkv, COAX_Q4TensorKind_gdn_wz,
        COAX_Q4TensorKind_gdn_beta, COAX_Q4TensorKind_gdn_alpha, COAX_Q4TensorKind_gdn_out
    };
    static const coax_t_Q4TensorKind kQsaKinds[4] = {
        COAX_Q4TensorKind_qsa_wq, COAX_Q4TensorKind_qsa_wk,
        COAX_Q4TensorKind_qsa_wv, COAX_Q4TensorKind_qsa_wo
    };
    static const coax_t_Q4TensorKind kShexpKinds[3] = {
        COAX_Q4TensorKind_moe_gate_shexp, COAX_Q4TensorKind_moe_up_shexp, COAX_Q4TensorKind_moe_down_shexp
    };
    static const coax_t_Q4TensorKind kRoutedKinds[3] = {
        COAX_Q4TensorKind_moe_gate_exps, COAX_Q4TensorKind_moe_up_exps, COAX_Q4TensorKind_moe_down_exps
    };
    static const coax_t_Q4TensorKind kMtpHeadKinds[3] = {
        COAX_Q4TensorKind_nextn_eh_proj, COAX_Q4TensorKind_nextn_hc_head_down, COAX_Q4TensorKind_nextn_hc_head_up
    };

    size_t cap = 0;
    if (!mtp_only) {
        if (!q4_push_lora_pair(hp, &out_lora->cfg, COAX_Q4TensorKind_output_hc_down, -1, r_attn, alpha_attn, out_lora, &cap, err_buf, err_cap) ||
            !q4_push_lora_pair(hp, &out_lora->cfg, COAX_Q4TensorKind_output_hc_up,   -1, r_attn, alpha_attn, out_lora, &cap, err_buf, err_cap)) {
            pt_qwen4_lora_free(out_lora); return PT_ARGUMENT;
        }
        for (int64_t il = 0; il < hp.n_layer; il++) {
            for (int k = 0; k < 6; k++) {
                if (!q4_push_lora_pair(hp, &out_lora->cfg, kHcKinds[k], il, r_attn, alpha_attn, out_lora, &cap, err_buf, err_cap)) {
                    pt_qwen4_lora_free(out_lora); return PT_ARGUMENT;
                }
            }
            if (hp.is_recurrent.e[il]) {
                for (int k = 0; k < 5; k++) {
                    if (!q4_push_lora_pair(hp, &out_lora->cfg, kGdnKinds[k], il, r_attn, alpha_attn, out_lora, &cap, err_buf, err_cap)) {
                        pt_qwen4_lora_free(out_lora); return PT_ARGUMENT;
                    }
                }
            } else {
                for (int k = 0; k < 4; k++) {
                    if (!q4_push_lora_pair(hp, &out_lora->cfg, kQsaKinds[k], il, r_attn, alpha_attn, out_lora, &cap, err_buf, err_cap)) {
                        pt_qwen4_lora_free(out_lora); return PT_ARGUMENT;
                    }
                }
            }
            if (include_routed_3d && hp.n_expert > 0) {
                for (int k = 0; k < 3; k++) {
                    if (!q4_push_lora_pair(hp, &out_lora->cfg, kRoutedKinds[k], il, r_exp, alpha_exp, out_lora, &cap, err_buf, err_cap)) {
                        pt_qwen4_lora_free(out_lora); return PT_ARGUMENT;
                    }
                }
            }
            if (hp.n_expert > 0 && hp.n_ff_shexp > 0) {
                for (int k = 0; k < 3; k++) {
                    if (!q4_push_lora_pair(hp, &out_lora->cfg, kShexpKinds[k], il, r_attn, alpha_attn, out_lora, &cap, err_buf, err_cap)) {
                        pt_qwen4_lora_free(out_lora); return PT_ARGUMENT;
                    }
                }
            }
        }
        if (hp.n_ple == 1) {
            if (!q4_push_lora_pair(hp, &out_lora->cfg, COAX_Q4TensorKind_ple_key,   hp.ple_layer, r_attn, alpha_attn, out_lora, &cap, err_buf, err_cap) ||
                !q4_push_lora_pair(hp, &out_lora->cfg, COAX_Q4TensorKind_ple_value, hp.ple_layer, r_attn, alpha_attn, out_lora, &cap, err_buf, err_cap)) {
                pt_qwen4_lora_free(out_lora); return PT_ARGUMENT;
            }
        }
    }

    if (out_lora->include_mtp) {
        int64_t ml = hp.n_layer;
        for (int k = 0; k < 3; k++) {
            if (!q4_push_lora_pair(hp, &out_lora->cfg, kMtpHeadKinds[k], ml, r_attn, alpha_attn, out_lora, &cap, err_buf, err_cap)) {
                pt_qwen4_lora_free(out_lora); return PT_ARGUMENT;
            }
        }
        for (int k = 0; k < 6; k++) {
            if (!q4_push_lora_pair(hp, &out_lora->cfg, kHcKinds[k], ml, r_attn, alpha_attn, out_lora, &cap, err_buf, err_cap)) {
                pt_qwen4_lora_free(out_lora); return PT_ARGUMENT;
            }
        }
        for (int k = 0; k < 4; k++) {
            if (!q4_push_lora_pair(hp, &out_lora->cfg, kQsaKinds[k], ml, r_attn, alpha_attn, out_lora, &cap, err_buf, err_cap)) {
                pt_qwen4_lora_free(out_lora); return PT_ARGUMENT;
            }
        }
        if (include_routed_3d && hp.n_expert > 0) {
            for (int k = 0; k < 3; k++) {
                if (!q4_push_lora_pair(hp, &out_lora->cfg, kRoutedKinds[k], ml, r_exp, alpha_exp, out_lora, &cap, err_buf, err_cap)) {
                    pt_qwen4_lora_free(out_lora); return PT_ARGUMENT;
                }
            }
        }
        if (hp.n_expert > 0 && hp.n_ff_shexp > 0) {
            for (int k = 0; k < 3; k++) {
                if (!q4_push_lora_pair(hp, &out_lora->cfg, kShexpKinds[k], ml, r_attn, alpha_attn, out_lora, &cap, err_buf, err_cap)) {
                    pt_qwen4_lora_free(out_lora); return PT_ARGUMENT;
                }
            }
        }
    }

    if (out_lora->total_params == 0) {
        pt_qwen4_lora_free(out_lora);
        return PT_ARGUMENT;
    }

    out_lora->theta_f32  = (float *)calloc(out_lora->total_params, sizeof(float));
    out_lora->adam_m_f32 = (float *)calloc(out_lora->total_params, sizeof(float));
    out_lora->adam_v_f32 = (float *)calloc(out_lora->total_params, sizeof(float));
    if (!out_lora->theta_f32 || !out_lora->adam_m_f32 || !out_lora->adam_v_f32) {
        pt_qwen4_lora_free(out_lora);
        return PT_MEMORY;
    }

    /* Initialize A deterministically ~ U(-1/sqrt(d_in), +1/sqrt(d_in)), B = 0 (exact step-0 base parity). */
    uint64_t rng = init_seed ? init_seed : 0x517cc1b727220a95ULL;
    for (size_t p = 0; p < out_lora->num_pairs; p++) {
        const PtQwen4LoraPairDesc *pd = &out_lora->pairs[p];
        int64_t in_dim = (pd->ndims == 3) ? pd->hf_a_dims[2] : pd->hf_a_dims[1];
        float bound = (float)(1.0 / sqrt((double)(in_dim > 0 ? in_dim : 1)));
        float *a_dst = out_lora->theta_f32 + pd->offset_a;
        for (size_t i = 0; i < pd->a_elems; i++) {
            uint64_t r64 = q4_splitmix64(&rng);
            double u01 = (double)(r64 >> 11) * (1.0 / 9007199254740992.0);
            a_dst[i] = (float)((2.0 * u01 - 1.0) * (double)bound);
        }
    }
    return PT_OK;
}

static bool q4_strip_lora_suffix(const char *full, char *out, size_t cap) {
    if (!full || !out || cap == 0) return false;
    size_t n = strlen(full);
    static const char *const kSufs[] = {
        ".lora_A.weight", ".lora_B.weight", ".lora_a", ".lora_b"
    };
    for (size_t i = 0; i < sizeof(kSufs) / sizeof(kSufs[0]); i++) {
        size_t sl = strlen(kSufs[i]);
        if (n > sl && strcmp(full + n - sl, kSufs[i]) == 0) {
            size_t len = n - sl;
            if (len >= cap) return false;
            memcpy(out, full, len);
            out[len] = '\0';
            return true;
        }
    }
    if (n >= cap) return false;
    memcpy(out, full, n + 1u);
    return true;
}

static bool q4_validate_surgical_pair(const PtQwen4LoraPairDesc *pd,
                                      char *err_buf,
                                      size_t err_cap) {
    char hf_base[PT_QWEN4_NAME_CAP];
    char gguf_base[PT_QWEN4_NAME_CAP];
    if (!q4_strip_lora_suffix(pd->hf_name_a, hf_base, sizeof(hf_base)) ||
        !q4_strip_lora_suffix(pd->gguf_name_a, gguf_base, sizeof(gguf_base))) {
        q4_err(err_buf, err_cap, "failed stripping LoRA suffix on '%s'", pd->hf_name_a);
        return false;
    }
    coax_string hf_s = { hf_base, (int64_t)strlen(hf_base) };
    coax_string gg_s = { gguf_base, (int64_t)strlen(gguf_base) };
    coax_t_BiStatus st_hf = bi_admit_surgical_target(hf_s, (int64_t)pd->rank, 0.0, 0.05);
    if (st_hf != COAX_BiStatus_ok) {
        q4_err(err_buf, err_cap, "bi_admit_surgical_target refused HF target '%s' (st=%u)",
               hf_base, (unsigned)st_hf);
        return false;
    }
    coax_t_BiStatus st_gg = bi_admit_surgical_target(gg_s, (int64_t)pd->rank, 0.0, 0.05);
    if (st_gg != COAX_BiStatus_ok) {
        q4_err(err_buf, err_cap, "bi_admit_surgical_target refused GGUF target '%s' (st=%u)",
               gguf_base, (unsigned)st_gg);
        return false;
    }
    return true;
}

PtStatus pt_qwen4_lora_init_attn_only(const PtQwen4Config *cfg,
                                      int32_t r_attn,
                                      double alpha_attn,
                                      uint64_t init_seed,
                                      PtQwen4LoraSet *out_lora,
                                      char *err_buf,
                                      size_t err_cap) {
    if (!cfg || !out_lora) return PT_ARGUMENT;
    memset(out_lora, 0, sizeof(*out_lora));
    out_lora->cfg = *cfg;
    out_lora->cfg.n_layer_nextn = 0;

    coax_t_Qwen4Hparams hp = q4_cfg_to_hparams(&out_lora->cfg);
    if (q4_admit_hparams_c(hp).status != COAX_Qwen4AdmitStatus_ok) {
        q4_err(err_buf, err_cap, "invalid PtQwen4Config in pt_qwen4_lora_init_attn_only");
        return PT_ARGUMENT;
    }
    double sc_attn = q4_rslora_scale(r_attn, alpha_attn);
    if (sc_attn == 0.0) {
        q4_err(err_buf, err_cap, "invalid attention-only LoRA rank/alpha (r_attn=%d, alpha_attn=%g)",
               (int)r_attn, alpha_attn);
        return PT_ARGUMENT;
    }

    out_lora->r_attn = r_attn;
    out_lora->alpha_attn = alpha_attn;
    out_lora->r_exp = 0;
    out_lora->alpha_exp = 0.0;
    out_lora->rslora_scale_attn = sc_attn;
    out_lora->rslora_scale_exp = 0.0;
    out_lora->gguf_alpha_attn = (double)r_attn; /* pre-folded alpha == r on surgical export */
    out_lora->gguf_alpha_exp = 0.0;
    out_lora->include_routed_3d = false;
    out_lora->include_mtp = false;
    out_lora->mtp_only = false;
    out_lora->attn_only = true;
    out_lora->exclude_gate = true;

    static const coax_t_Q4TensorKind kGdnAttnKinds[2] = {
        COAX_Q4TensorKind_gdn_wqkv, COAX_Q4TensorKind_gdn_out
    };
    static const coax_t_Q4TensorKind kQsaAttnKinds[4] = {
        COAX_Q4TensorKind_qsa_wq, COAX_Q4TensorKind_qsa_wk,
        COAX_Q4TensorKind_qsa_wv, COAX_Q4TensorKind_qsa_wo
    };

    size_t cap = 0;
    for (int64_t il = 0; il < hp.n_layer; il++) {
        if (hp.is_recurrent.e[il]) {
            for (int k = 0; k < 2; k++) {
                if (!q4_push_lora_pair(hp, &out_lora->cfg, kGdnAttnKinds[k], il, r_attn, alpha_attn,
                                       out_lora, &cap, err_buf, err_cap) ||
                    !q4_validate_surgical_pair(&out_lora->pairs[out_lora->num_pairs - 1u], err_buf, err_cap)) {
                    pt_qwen4_lora_free(out_lora);
                    return PT_ARGUMENT;
                }
            }
        } else {
            for (int k = 0; k < 4; k++) {
                if (!q4_push_lora_pair(hp, &out_lora->cfg, kQsaAttnKinds[k], il, r_attn, alpha_attn,
                                       out_lora, &cap, err_buf, err_cap) ||
                    !q4_validate_surgical_pair(&out_lora->pairs[out_lora->num_pairs - 1u], err_buf, err_cap)) {
                    pt_qwen4_lora_free(out_lora);
                    return PT_ARGUMENT;
                }
            }
        }
    }

    if (out_lora->total_params == 0) {
        pt_qwen4_lora_free(out_lora);
        return PT_ARGUMENT;
    }
    out_lora->theta_f32  = (float *)calloc(out_lora->total_params, sizeof(float));
    out_lora->adam_m_f32 = (float *)calloc(out_lora->total_params, sizeof(float));
    out_lora->adam_v_f32 = (float *)calloc(out_lora->total_params, sizeof(float));
    if (!out_lora->theta_f32 || !out_lora->adam_m_f32 || !out_lora->adam_v_f32) {
        pt_qwen4_lora_free(out_lora);
        return PT_MEMORY;
    }
    uint64_t rng = init_seed ? init_seed : 0x517cc1b727220a95ULL;
    for (size_t p = 0; p < out_lora->num_pairs; p++) {
        const PtQwen4LoraPairDesc *pd = &out_lora->pairs[p];
        int64_t in_dim = pd->hf_a_dims[1];
        float bound = (float)(1.0 / sqrt((double)(in_dim > 0 ? in_dim : 1)));
        float *a_dst = out_lora->theta_f32 + pd->offset_a;
        for (size_t i = 0; i < pd->a_elems; i++) {
            uint64_t r64 = q4_splitmix64(&rng);
            double u01 = (double)(r64 >> 11) * (1.0 / 9007199254740992.0);
            a_dst[i] = (float)((2.0 * u01 - 1.0) * (double)bound);
        }
    }
    return PT_OK;
}

void pt_qwen4_lora_free(PtQwen4LoraSet *lora) {
    if (!lora) return;
    free(lora->pairs);
    free(lora->theta_f32);
    free(lora->adam_m_f32);
    free(lora->adam_v_f32);
    memset(lora, 0, sizeof(*lora));
}

PtStatus pt_qwen4_lora_sha256(const PtQwen4LoraSet *lora, char out_hex65[65]) {
    if (!lora || !lora->theta_f32 || !out_hex65 || lora->total_params == 0) return PT_ARGUMENT;
    if (!q4_sha256_bytes_hex(lora->theta_f32, lora->total_params * sizeof(float), out_hex65)) {
        return PT_DEVICE;
    }
    return PT_OK;
}

static bool q4_build_f32_safetensors_blob(
    size_t n_tensors,
    const char *const *names,
    const int *ndims_arr,
    const int64_t (*shapes)[4],
    const float *const *data_ptrs,
    const size_t *elem_counts,
    uint8_t **out_blob,
    size_t *out_len
) {
    size_t hdr_cap = 256u + n_tensors * 320u;
    char *hdr = (char *)malloc(hdr_cap);
    if (!hdr) return false;

    size_t hp = 0;
    hp += (size_t)snprintf(hdr + hp, hdr_cap - hp, "{");
    uint64_t cur_off = 0;
    for (size_t i = 0; i < n_tensors; i++) {
        uint64_t nb = (uint64_t)elem_counts[i] * sizeof(float);
        if (i > 0) hp += (size_t)snprintf(hdr + hp, hdr_cap - hp, ",");
        hp += (size_t)snprintf(hdr + hp, hdr_cap - hp, "\"%s\":{\"dtype\":\"F32\",\"shape\":[", names[i]);
        for (int d = 0; d < ndims_arr[i]; d++) {
            if (d > 0) hp += (size_t)snprintf(hdr + hp, hdr_cap - hp, ",");
            hp += (size_t)snprintf(hdr + hp, hdr_cap - hp, "%lld", (long long)shapes[i][d]);
        }
        hp += (size_t)snprintf(hdr + hp, hdr_cap - hp, "],\"data_offsets\":[%llu,%llu]}",
                               (unsigned long long)cur_off, (unsigned long long)(cur_off + nb));
        cur_off += nb;
        if (hp + 256u >= hdr_cap) {
            size_t ncap = hdr_cap * 2u;
            char *nh = (char *)realloc(hdr, ncap);
            if (!nh) { free(hdr); return false; }
            hdr = nh;
            hdr_cap = ncap;
        }
    }
    hp += (size_t)snprintf(hdr + hp, hdr_cap - hp, "}");
    /* Pad JSON header with spaces to 8-byte boundary per Safetensors convention. */
    while ((hp & 7u) != 0u) hdr[hp++] = ' ';

    size_t total_len = 8u + hp + (size_t)cur_off;
    uint8_t *blob = (uint8_t *)malloc(total_len);
    if (!blob) { free(hdr); return false; }
    uint64_t hlen64 = (uint64_t)hp;
    memcpy(blob, &hlen64, 8u);
    memcpy(blob + 8u, hdr, hp);
    free(hdr);

    size_t pay_off = 8u + hp;
    for (size_t i = 0; i < n_tensors; i++) {
        size_t nb = elem_counts[i] * sizeof(float);
        if (nb > 0) memcpy(blob + pay_off, data_ptrs[i], nb);
        pay_off += nb;
    }
    *out_blob = blob;
    *out_len = total_len;
    return true;
}

PtStatus pt_qwen4_save_lora_safetensors_ex(const char *ckpt_dir,
                                           const PtQwen4LoraSet *lora,
                                           const PtQwen4CheckpointMeta *meta,
                                           bool save_optimizer,
                                           char *err_buf,
                                           size_t err_cap) {
    if (!ckpt_dir || !lora || !meta || !lora->theta_f32 ||
        (save_optimizer && (!lora->adam_m_f32 || !lora->adam_v_f32))) {
        q4_err(err_buf, err_cap, "invalid arguments to pt_qwen4_save_lora_safetensors_ex");
        return PT_ARGUMENT;
    }
    if (q4_mkdir_p(ckpt_dir) != 0) {
        q4_err(err_buf, err_cap, "mkdir_p(%s) failed", ckpt_dir);
        return PT_ARGUMENT;
    }

    /* 1. Write adapter_model.safetensors with canonical PEFT HF LoRA names. */
    size_t nt = lora->num_pairs * 2u;
    const char **names = (const char **)calloc(nt, sizeof(char *));
    int *ndims = (int *)calloc(nt, sizeof(int));
    int64_t (*shapes)[4] = (int64_t (*)[4])calloc(nt, sizeof(*shapes));
    const float **ptrs = (const float **)calloc(nt, sizeof(float *));
    size_t *ecnts = (size_t *)calloc(nt, sizeof(size_t));
    if (!names || !ndims || !shapes || !ptrs || !ecnts) {
        free(names); free(ndims); free(shapes); free(ptrs); free(ecnts);
        return PT_MEMORY;
    }
    for (size_t p = 0; p < lora->num_pairs; p++) {
        const PtQwen4LoraPairDesc *pd = &lora->pairs[p];
        size_t ia = 2u * p, ib = 2u * p + 1u;
        names[ia] = pd->hf_name_a;
        ndims[ia] = pd->ndims;
        for (int d = 0; d < 4; d++) shapes[ia][d] = pd->hf_a_dims[d];
        ptrs[ia]  = lora->theta_f32 + pd->offset_a;
        ecnts[ia] = pd->a_elems;

        names[ib] = pd->hf_name_b;
        ndims[ib] = pd->ndims;
        for (int d = 0; d < 4; d++) shapes[ib][d] = pd->hf_b_dims[d];
        ptrs[ib]  = lora->theta_f32 + pd->offset_b;
        ecnts[ib] = pd->b_elems;
    }

    uint8_t *adap_blob = NULL;
    size_t adap_len = 0;
    bool ok1 = q4_build_f32_safetensors_blob(nt, names, ndims, shapes, ptrs, ecnts, &adap_blob, &adap_len);
    free(names); free(ndims); free(shapes); free(ptrs); free(ecnts);
    if (!ok1) return PT_MEMORY;

    char adap_path[1088];
    snprintf(adap_path, sizeof(adap_path), "%s/adapter_model.safetensors", ckpt_dir);
    bool w1 = q4_write_atomic_file(adap_path, adap_blob, adap_len, err_buf, err_cap);
    free(adap_blob);
    if (!w1) return PT_ARGUMENT;

    /* 2. Optionally write optimizer_adamw.safetensors (skipped on --no-save-optimizer). */
    char opt_sha[65] = {0};
    char opt_path[1088];
    snprintf(opt_path, sizeof(opt_path), "%s/optimizer_adamw.safetensors", ckpt_dir);
    if (save_optimizer) {
        const char *opt_names[3] = { "theta", "adam_m", "adam_v" };
        int opt_nd[3] = { 1, 1, 1 };
        int64_t opt_sh[3][4] = {
            { (int64_t)lora->total_params, 1, 1, 1 },
            { (int64_t)lora->total_params, 1, 1, 1 },
            { (int64_t)lora->total_params, 1, 1, 1 }
        };
        const float *opt_ptrs[3] = { lora->theta_f32, lora->adam_m_f32, lora->adam_v_f32 };
        size_t opt_ec[3] = { lora->total_params, lora->total_params, lora->total_params };
        uint8_t *opt_blob = NULL;
        size_t opt_len = 0;
        if (!q4_build_f32_safetensors_blob(3, opt_names, opt_nd, opt_sh, opt_ptrs, opt_ec, &opt_blob, &opt_len)) {
            return PT_MEMORY;
        }
        if (!q4_sha256_bytes_hex(opt_blob, opt_len, opt_sha)) {
            free(opt_blob);
            return PT_DEVICE;
        }
        bool w2 = q4_write_atomic_file(opt_path, opt_blob, opt_len, err_buf, err_cap);
        free(opt_blob);
        if (!w2) return PT_ARGUMENT;
    } else {
        (void)unlink(opt_path);
    }

    char lora_sha[65] = {0};
    if (pt_qwen4_lora_sha256(lora, lora_sha) != PT_OK) return PT_DEVICE;

    /* 3. Write manifest.json LAST via atomic rename (commits the Spot preemption point). */
    uint64_t loss_bits = 0;
    memcpy(&loss_bits, &meta->loss, sizeof(loss_bits));
    char man_json[2048];
    int mlen = snprintf(
        man_json, sizeof(man_json),
        "{\n"
        "  \"schema\": \"psionic.qwen4.lora_checkpoint.v1\",\n"
        "  \"architecture\": \"qwen4exp\",\n"
        "  \"step\": %lld,\n"
        "  \"model_version\": %lld,\n"
        "  \"loss\": %.17g,\n"
        "  \"loss_f64_hex\": \"%016llx\",\n"
        "  \"data_cursor\": %llu,\n"
        "  \"rng_state\": %llu,\n"
        "  \"total_params\": %zu,\n"
        "  \"r_attn\": %d,\n"
        "  \"alpha_attn\": %.17g,\n"
        "  \"r_exp\": %d,\n"
        "  \"alpha_exp\": %.17g,\n"
        "  \"has_optimizer\": %s,\n"
        "  \"base_sha256\": \"%s\",\n"
        "  \"lora_sha256\": \"%s\",\n"
        "  \"opt_sha256\": \"%s\"\n"
        "}\n",
        (long long)meta->step,
        (long long)meta->model_version,
        meta->loss,
        (unsigned long long)loss_bits,
        (unsigned long long)meta->data_cursor,
        (unsigned long long)meta->rng_state,
        lora->total_params,
        (int)lora->r_attn,
        lora->alpha_attn,
        (int)lora->r_exp,
        lora->alpha_exp,
        save_optimizer ? "true" : "false",
        meta->base_sha256[0] ? meta->base_sha256 : "0000000000000000000000000000000000000000000000000000000000000000",
        lora_sha,
        opt_sha
    );
    if (mlen <= 0 || (size_t)mlen >= sizeof(man_json)) return PT_ARGUMENT;
    char man_path[1088];
    snprintf(man_path, sizeof(man_path), "%s/manifest.json", ckpt_dir);
    if (!q4_write_atomic_file(man_path, man_json, (size_t)mlen, err_buf, err_cap)) return PT_ARGUMENT;
    return PT_OK;
}

PtStatus pt_qwen4_save_lora_safetensors(const char *ckpt_dir,
                                        const PtQwen4LoraSet *lora,
                                        const PtQwen4CheckpointMeta *meta,
                                        char *err_buf,
                                        size_t err_cap) {
    return pt_qwen4_save_lora_safetensors_ex(ckpt_dir, lora, meta, true, err_buf, err_cap);
}

static bool q4_extract_st_span(const PtQwen4ShardMap *sm, const char *key_name,
                               size_t expect_bytes, const uint8_t **out_ptr) {
    char needle[128];
    snprintf(needle, sizeof(needle), "\"%s\"", key_name);
    const char *p = strstr(sm->header_json, needle);
    if (!p) return false;
    const char *off_p = strstr(p, "\"data_offsets\"");
    if (!off_p) return false;
    const char *br = strchr(off_p, '[');
    if (!br) return false;
    char *ep1 = NULL, *ep2 = NULL;
    unsigned long long a = strtoull(br + 1, &ep1, 10);
    if (!ep1 || ep1 == br + 1) return false;
    while (*ep1 == ' ' || *ep1 == ',') ep1++;
    unsigned long long b = strtoull(ep1, &ep2, 10);
    if (!ep2 || ep2 == ep1 || b < a || b > sm->data_size || (size_t)(b - a) != expect_bytes) return false;
    *out_ptr = sm->data_base + (size_t)a;
    return true;
}

static PtStatus q4_parse_checkpoint_manifest(const char *ckpt_dir,
                                             size_t expected_params,
                                             PtQwen4CheckpointMeta *out_meta,
                                             char *err_buf,
                                             size_t err_cap) {
    char man_path[1088];
    snprintf(man_path, sizeof(man_path), "%s/manifest.json", ckpt_dir);
    FILE *mfp = fopen(man_path, "rb");
    if (!mfp) {
        q4_err(err_buf, err_cap, "missing manifest.json in %s", ckpt_dir);
        return PT_ARGUMENT;
    }
    char mbuf[4096];
    size_t mn = fread(mbuf, 1, sizeof(mbuf) - 1u, mfp);
    fclose(mfp);
    mbuf[mn] = '\0';

    PtQwen4CheckpointMeta meta;
    memset(&meta, 0, sizeof(meta));
    meta.has_optimizer = true; /* legacy manifests without has_optimizer saved optimizer_adamw.safetensors */
    bool saw_has_opt = false;
    uint64_t total_params_man = 0;
    char loss_hex[32] = {0};

    Q4JsonScan sc = { mbuf, mn, 0 };
    q4_js_ws(&sc);
    if (sc.p >= sc.n || sc.s[sc.p] != '{') return PT_ARGUMENT;
    sc.p++;
    while (sc.p < sc.n) {
        q4_js_ws(&sc);
        if (sc.p < sc.n && sc.s[sc.p] == '}') break;
        char k[64];
        if (!q4_js_str(&sc, k, sizeof(k))) return PT_ARGUMENT;
        q4_js_ws(&sc);
        if (sc.p >= sc.n || sc.s[sc.p] != ':') return PT_ARGUMENT;
        sc.p++;
        q4_js_ws(&sc);
        if (strcmp(k, "step") == 0) {
            uint64_t v = 0; if (!q4_js_u64(&sc, &v)) return PT_ARGUMENT; meta.step = (int64_t)v;
        } else if (strcmp(k, "model_version") == 0) {
            uint64_t v = 0; if (!q4_js_u64(&sc, &v)) return PT_ARGUMENT; meta.model_version = (int64_t)v;
        } else if (strcmp(k, "data_cursor") == 0) {
            if (!q4_js_u64(&sc, &meta.data_cursor)) return PT_ARGUMENT;
        } else if (strcmp(k, "rng_state") == 0) {
            if (!q4_js_u64(&sc, &meta.rng_state)) return PT_ARGUMENT;
        } else if (strcmp(k, "total_params") == 0) {
            if (!q4_js_u64(&sc, &total_params_man)) return PT_ARGUMENT;
        } else if (strcmp(k, "loss") == 0) {
            char *ep = NULL; meta.loss = strtod(sc.s + sc.p, &ep);
            if (!ep || ep == sc.s + sc.p) return PT_ARGUMENT;
            sc.p = (size_t)(ep - sc.s);
        } else if (strcmp(k, "loss_f64_hex") == 0) {
            if (!q4_js_str(&sc, loss_hex, sizeof(loss_hex))) return PT_ARGUMENT;
        } else if (strcmp(k, "has_optimizer") == 0) {
            saw_has_opt = true;
            if (sc.p + 4u <= sc.n && memcmp(sc.s + sc.p, "true", 4u) == 0) {
                meta.has_optimizer = true; sc.p += 4u;
            } else if (sc.p + 5u <= sc.n && memcmp(sc.s + sc.p, "false", 5u) == 0) {
                meta.has_optimizer = false; sc.p += 5u;
            } else {
                return PT_ARGUMENT;
            }
        } else if (strcmp(k, "base_sha256") == 0) {
            if (!q4_js_str(&sc, meta.base_sha256, sizeof(meta.base_sha256))) return PT_ARGUMENT;
        } else if (strcmp(k, "lora_sha256") == 0) {
            if (!q4_js_str(&sc, meta.lora_sha256, sizeof(meta.lora_sha256))) return PT_ARGUMENT;
        } else if (strcmp(k, "opt_sha256") == 0) {
            if (!q4_js_str(&sc, meta.opt_sha256, sizeof(meta.opt_sha256))) return PT_ARGUMENT;
        } else {
            if (!q4_js_skip(&sc, 1)) return PT_ARGUMENT;
        }
        q4_js_ws(&sc);
        if (sc.p < sc.n && sc.s[sc.p] == ',') sc.p++;
    }
    if (!saw_has_opt && meta.opt_sha256[0] == '\0') {
        meta.has_optimizer = false;
    }
    if (strlen(loss_hex) == 16u) {
        uint64_t lb = (uint64_t)strtoull(loss_hex, NULL, 16);
        memcpy(&meta.loss, &lb, sizeof(meta.loss));
    }
    if (total_params_man != expected_params) {
        q4_err(err_buf, err_cap, "checkpoint total_params=%llu != expected %zu",
               (unsigned long long)total_params_man, expected_params);
        return PT_ARGUMENT;
    }
    *out_meta = meta;
    return PT_OK;
}

PtStatus pt_qwen4_load_lora_safetensors(const char *ckpt_dir,
                                        PtQwen4LoraSet *inout_lora,
                                        PtQwen4CheckpointMeta *out_meta,
                                        char *err_buf,
                                        size_t err_cap) {
    if (!ckpt_dir || !inout_lora || !inout_lora->theta_f32 || inout_lora->total_params == 0) {
        q4_err(err_buf, err_cap, "invalid arguments to pt_qwen4_load_lora_safetensors");
        return PT_ARGUMENT;
    }
    PtQwen4CheckpointMeta meta;
    PtStatus mst = q4_parse_checkpoint_manifest(ckpt_dir, inout_lora->total_params, &meta, err_buf, err_cap);
    if (mst != PT_OK) return mst;
    if (!meta.has_optimizer) {
        q4_err(err_buf, err_cap,
               "checkpoint in %s was saved with --no-save-optimizer; optimizer_adamw.safetensors required for --resume",
               ckpt_dir);
        return PT_ARGUMENT;
    }

    PtQwen4ShardMap opt_sm;
    if (!q4_open_shard_map(&opt_sm, ckpt_dir, "optimizer_adamw.safetensors", err_buf, err_cap)) {
        return PT_ARGUMENT;
    }
    char got_opt_sha[65] = {0};
    if (!q4_sha256_bytes_hex(opt_sm.mmap_base, opt_sm.file_size, got_opt_sha) ||
        (meta.opt_sha256[0] && strcmp(got_opt_sha, meta.opt_sha256) != 0)) {
        q4_close_shard_map(&opt_sm);
        q4_err(err_buf, err_cap, "optimizer_adamw.safetensors SHA-256 mismatch");
        return PT_ARGUMENT;
    }

    size_t vec_bytes = inout_lora->total_params * sizeof(float);
    const uint8_t *p_th = NULL, *p_m = NULL, *p_v = NULL;
    if (!q4_extract_st_span(&opt_sm, "theta",  vec_bytes, &p_th) ||
        !q4_extract_st_span(&opt_sm, "adam_m", vec_bytes, &p_m)  ||
        !q4_extract_st_span(&opt_sm, "adam_v", vec_bytes, &p_v)) {
        q4_close_shard_map(&opt_sm);
        q4_err(err_buf, err_cap, "corrupt theta/adam_m/adam_v spans in optimizer_adamw.safetensors");
        return PT_ARGUMENT;
    }
    char got_lora_sha[65] = {0};
    if (!q4_sha256_bytes_hex(p_th, vec_bytes, got_lora_sha) ||
        (meta.lora_sha256[0] && strcmp(got_lora_sha, meta.lora_sha256) != 0)) {
        q4_close_shard_map(&opt_sm);
        q4_err(err_buf, err_cap, "lora_sha256 mismatch on resume");
        return PT_ARGUMENT;
    }

    memcpy(inout_lora->theta_f32,  p_th, vec_bytes);
    memcpy(inout_lora->adam_m_f32, p_m,  vec_bytes);
    memcpy(inout_lora->adam_v_f32, p_v,  vec_bytes);
    q4_close_shard_map(&opt_sm);
    if (out_meta) *out_meta = meta;
    return PT_OK;
}

PtStatus pt_qwen4_load_lora_weights_only(const char *ckpt_dir,
                                         PtQwen4LoraSet *inout_lora,
                                         PtQwen4CheckpointMeta *out_meta,
                                         char *err_buf,
                                         size_t err_cap) {
    if (!ckpt_dir || !inout_lora || !inout_lora->theta_f32 || inout_lora->total_params == 0) {
        q4_err(err_buf, err_cap, "invalid arguments to pt_qwen4_load_lora_weights_only");
        return PT_ARGUMENT;
    }
    PtQwen4CheckpointMeta meta;
    PtStatus mst = q4_parse_checkpoint_manifest(ckpt_dir, inout_lora->total_params, &meta, err_buf, err_cap);
    if (mst != PT_OK) return mst;

    PtQwen4ShardMap adap_sm;
    if (!q4_open_shard_map(&adap_sm, ckpt_dir, "adapter_model.safetensors", err_buf, err_cap)) {
        return PT_ARGUMENT;
    }
    size_t vec_bytes = inout_lora->total_params * sizeof(float);
    if (adap_sm.data_size != vec_bytes) {
        q4_close_shard_map(&adap_sm);
        q4_err(err_buf, err_cap, "adapter_model.safetensors payload size=%zu != expected %zu",
               adap_sm.data_size, vec_bytes);
        return PT_ARGUMENT;
    }
    char got_lora_sha[65] = {0};
    if (!q4_sha256_bytes_hex(adap_sm.data_base, vec_bytes, got_lora_sha) ||
        (meta.lora_sha256[0] && strcmp(got_lora_sha, meta.lora_sha256) != 0)) {
        q4_close_shard_map(&adap_sm);
        q4_err(err_buf, err_cap, "lora_sha256 mismatch in adapter_model.safetensors (%s)", ckpt_dir);
        return PT_ARGUMENT;
    }
    memcpy(inout_lora->theta_f32, adap_sm.data_base, vec_bytes);
    if (inout_lora->adam_m_f32) memset(inout_lora->adam_m_f32, 0, vec_bytes);
    if (inout_lora->adam_v_f32) memset(inout_lora->adam_v_f32, 0, vec_bytes);
    q4_close_shard_map(&adap_sm);
    if (out_meta) *out_meta = meta;
    return PT_OK;
}

/* ---- Bidirectional GGUF v3 `--lora` Adapter Exporter & Loader ---- */

typedef struct {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
} Q4ByteBuf;

static bool q4_bb_append(Q4ByteBuf *b, const void *src, size_t n) {
    if (n == 0) return true;
    if (b->len + n > b->cap) {
        size_t ncap = b->cap ? b->cap : 4096u;
        while (ncap < b->len + n) ncap *= 2u;
        uint8_t *np = (uint8_t *)realloc(b->buf, ncap);
        if (!np) return false;
        b->buf = np;
        b->cap = ncap;
    }
    memcpy(b->buf + b->len, src, n);
    b->len += n;
    return true;
}

static bool q4_bb_u32(Q4ByteBuf *b, uint32_t v) { return q4_bb_append(b, &v, 4u); }
static bool q4_bb_u64(Q4ByteBuf *b, uint64_t v) { return q4_bb_append(b, &v, 8u); }
static bool q4_bb_f32(Q4ByteBuf *b, float v)    { return q4_bb_append(b, &v, 4u); }

static bool q4_bb_str(Q4ByteBuf *b, const char *s) {
    uint64_t sl = s ? (uint64_t)strlen(s) : 0ULL;
    return q4_bb_u64(b, sl) && q4_bb_append(b, s ? s : "", (size_t)sl);
}

static bool q4_bb_kv_str(Q4ByteBuf *b, const char *k, const char *v) {
    return q4_bb_str(b, k) && q4_bb_u32(b, Q4_GGUF_TYPE_STRING) && q4_bb_str(b, v);
}

static bool q4_bb_kv_u32(Q4ByteBuf *b, const char *k, uint32_t v) {
    return q4_bb_str(b, k) && q4_bb_u32(b, Q4_GGUF_TYPE_UINT32) && q4_bb_u32(b, v);
}

static bool q4_bb_kv_u64(Q4ByteBuf *b, const char *k, uint64_t v) {
    return q4_bb_str(b, k) && q4_bb_u32(b, Q4_GGUF_TYPE_UINT64) && q4_bb_u64(b, v);
}

static bool q4_bb_kv_f32(Q4ByteBuf *b, const char *k, float v) {
    return q4_bb_str(b, k) && q4_bb_u32(b, Q4_GGUF_TYPE_FLOAT32) && q4_bb_f32(b, v);
}

static bool q4_bb_pad_align(Q4ByteBuf *b, size_t align) {
    static const uint8_t kZeros[64] = {0};
    size_t rem = b->len % align;
    if (rem == 0) return true;
    size_t pad = align - rem;
    while (pad > 0) {
        size_t chunk = pad > sizeof(kZeros) ? sizeof(kZeros) : pad;
        if (!q4_bb_append(b, kZeros, chunk)) return false;
        pad -= chunk;
    }
    return true;
}

PtStatus pt_qwen4_export_lora_gguf(const char *out_gguf_path,
                                   const PtQwen4LoraSet *lora,
                                   const char *adapter_name,
                                   const PtQwen4CheckpointMeta *meta,
                                   bool export_bf16,
                                   char *err_buf,
                                   size_t err_cap) {
    if (!out_gguf_path || !lora || !lora->theta_f32 || lora->num_pairs == 0) {
        q4_err(err_buf, err_cap, "invalid arguments to pt_qwen4_export_lora_gguf");
        return PT_ARGUMENT;
    }

    if (lora->attn_only) {
        for (size_t p = 0; p < lora->num_pairs; p++) {
            if (!q4_validate_surgical_pair(&lora->pairs[p], err_buf, err_cap)) {
                return PT_ARGUMENT;
            }
        }
    }

    uint64_t n_tensors = (uint64_t)lora->num_pairs * 2ULL;
    uint64_t n_kv = 13ULL;
    uint32_t ggml_type = export_bf16 ? 30u : 0u; /* QWEN4_GGML_BF16=30, F32=0 */
    size_t elem_b = export_bf16 ? 2u : 4u;

    /* Verify header & kind classification via #authority gguf-inspect.coax! */
    if (gi_admit_header(Q4_GGUF_MAGIC, Q4_GGUF_VERSION, (int64_t)n_tensors, (int64_t)n_kv) !=
        COAX_GgufInspectStatus_ok) {
        q4_err(err_buf, err_cap, "gi_admit_header refused LoRA GGUF counts");
        return PT_ARGUMENT;
    }
    coax_t_GgufKindSpec ks;
    memset(&ks, 0, sizeof(ks));
    ks.pooling_type = -1;
    ks.general_type_is_adapter = true;
    ks.adapter_type_is_lora = true;
    ks.has_lora_keys = true;
    if (gi_classify_kind(ks) != COAX_GgufArtifactKind_lora_adapter) {
        return PT_ARGUMENT;
    }

    Q4ByteBuf bb = { NULL, 0, 0 };
    const char *nm = (adapter_name && adapter_name[0]) ? adapter_name : "psionic-qwen4-rslora";
    const char *base_sha = (meta && meta->base_sha256[0])
        ? meta->base_sha256
        : "0000000000000000000000000000000000000000000000000000000000000000";
    uint64_t step_v = (meta && meta->step >= 0) ? (uint64_t)meta->step : 0ULL;
    uint64_t mver_v = (meta && meta->model_version >= 0) ? (uint64_t)meta->model_version : 0ULL;

    bool ok = q4_bb_u32(&bb, Q4_GGUF_MAGIC) &&
              q4_bb_u32(&bb, Q4_GGUF_VERSION) &&
              q4_bb_u64(&bb, n_tensors) &&
              q4_bb_u64(&bb, n_kv) &&
              q4_bb_kv_str(&bb, "general.architecture", "qwen4exp") &&
              q4_bb_kv_str(&bb, "general.type", "adapter") &&
              q4_bb_kv_str(&bb, "general.name", nm) &&
              q4_bb_kv_u32(&bb, "general.alignment", Q4_GGUF_ALIGNMENT) &&
              q4_bb_kv_str(&bb, "adapter.type", "lora") &&
              /* Exact rsLoRA GGUF alpha = alpha * sqrt(r), or pre-folded alpha == r for attention-only! */
              q4_bb_kv_f32(&bb, "adapter.lora.alpha", (float)(lora->attn_only ? (double)lora->r_attn : lora->gguf_alpha_attn)) &&
              q4_bb_kv_f32(&bb, "psionic.lora.alpha_exp", (float)lora->gguf_alpha_exp) &&
              q4_bb_kv_u32(&bb, "psionic.lora.r_attn", (uint32_t)lora->r_attn) &&
              q4_bb_kv_u32(&bb, "psionic.lora.r_exp", (uint32_t)lora->r_exp) &&
              q4_bb_kv_f32(&bb, "psionic.lora.raw_alpha_attn", (float)lora->alpha_attn) &&
              q4_bb_kv_str(&bb, "psionic.base_sha256", base_sha) &&
              q4_bb_kv_u64(&bb, "psionic.step", step_v) &&
              q4_bb_kv_u64(&bb, "psionic.model_version", mver_v);
    if (!ok) { free(bb.buf); return PT_MEMORY; }

    /* Compute aligned relative payload offsets and emit tensor descriptors. */
    uint64_t rel_off = 0;
    for (size_t p = 0; p < lora->num_pairs; p++) {
        const PtQwen4LoraPairDesc *pd = &lora->pairs[p];
        for (int side = 0; side < 2; side++) {
            const char *tname = (side == 0) ? pd->gguf_name_a : pd->gguf_name_b;
            const int64_t *gdims = (side == 0) ? pd->gguf_a_dims : pd->gguf_b_dims;
            size_t elems = (side == 0) ? pd->a_elems : pd->b_elems;
            coax_a4_s64 d4 = {{ gdims[0], gdims[1], gdims[2], gdims[3] }};
            int64_t tb = gi_tensor_bytes((int64_t)ggml_type, pd->ndims, d4);
            if (tb <= 0 || (size_t)tb != elems * elem_b) {
                free(bb.buf);
                q4_err(err_buf, err_cap, "gi_tensor_bytes mismatch on '%s'", tname);
                return PT_ARGUMENT;
            }
            if (!q4_bb_str(&bb, tname) || !q4_bb_u32(&bb, (uint32_t)pd->ndims)) {
                free(bb.buf); return PT_MEMORY;
            }
            for (int d = 0; d < pd->ndims; d++) {
                if (!q4_bb_u64(&bb, (uint64_t)gdims[d])) { free(bb.buf); return PT_MEMORY; }
            }
            if (!q4_bb_u32(&bb, ggml_type) || !q4_bb_u64(&bb, rel_off)) {
                free(bb.buf); return PT_MEMORY;
            }
            int64_t next_off = gi_align_offset((int64_t)(rel_off + (uint64_t)tb), Q4_GGUF_ALIGNMENT);
            if (next_off < 0) { free(bb.buf); return PT_ARGUMENT; }
            rel_off = (uint64_t)next_off;
        }
    }

    if (!q4_bb_pad_align(&bb, Q4_GGUF_ALIGNMENT)) { free(bb.buf); return PT_MEMORY; }
    size_t data_offset = bb.len;

    for (size_t p = 0; p < lora->num_pairs; p++) {
        const PtQwen4LoraPairDesc *pd = &lora->pairs[p];
        for (int side = 0; side < 2; side++) {
            const float *src = lora->theta_f32 + ((side == 0) ? pd->offset_a : pd->offset_b);
            size_t elems = (side == 0) ? pd->a_elems : pd->b_elems;
            double b_scale = (lora->attn_only && side == 1) ? pd->rslora_scale : 1.0;
            size_t rel_here = bb.len - data_offset;
            if (!export_bf16) {
                if (b_scale == 1.0) {
                    if (!q4_bb_append(&bb, src, elems * sizeof(float))) { free(bb.buf); return PT_MEMORY; }
                } else {
                    float *scaled = (float *)malloc(elems * sizeof(float));
                    if (!scaled) { free(bb.buf); return PT_MEMORY; }
                    for (size_t i = 0; i < elems; i++) scaled[i] = (float)((double)src[i] * b_scale);
                    bool ap = q4_bb_append(&bb, scaled, elems * sizeof(float));
                    free(scaled);
                    if (!ap) { free(bb.buf); return PT_MEMORY; }
                }
            } else {
                uint16_t *bf = (uint16_t *)malloc(elems * sizeof(uint16_t));
                if (!bf) { free(bb.buf); return PT_MEMORY; }
                for (size_t i = 0; i < elems; i++) bf[i] = q4_f32_to_bf16_rne((float)((double)src[i] * b_scale));
                bool ap = q4_bb_append(&bb, bf, elems * sizeof(uint16_t));
                free(bf);
                if (!ap) { free(bb.buf); return PT_MEMORY; }
            }
            if (!q4_bb_pad_align(&bb, Q4_GGUF_ALIGNMENT)) { free(bb.buf); return PT_MEMORY; }
            if (gi_admit_tensor_extent((int64_t)data_offset, (int64_t)rel_here,
                                       (int64_t)(elems * elem_b), (int64_t)bb.len,
                                       Q4_GGUF_ALIGNMENT) != COAX_GgufInspectStatus_ok) {
                free(bb.buf);
                q4_err(err_buf, err_cap, "gi_admit_tensor_extent failed during GGUF export");
                return PT_ARGUMENT;
            }
        }
    }

    bool wr_ok = q4_write_atomic_file(out_gguf_path, bb.buf, bb.len, err_buf, err_cap);
    free(bb.buf);
    return wr_ok ? PT_OK : PT_ARGUMENT;
}

typedef struct {
    const uint8_t *p;
    const uint8_t *end;
} Q4GgufCursor;

static bool q4_gc_bytes(Q4GgufCursor *c, void *dst, size_t n) {
    if ((size_t)(c->end - c->p) < n) return false;
    if (dst && n > 0) memcpy(dst, c->p, n);
    c->p += n;
    return true;
}

static bool q4_gc_u32(Q4GgufCursor *c, uint32_t *v) { return q4_gc_bytes(c, v, 4u); }
static bool q4_gc_u64(Q4GgufCursor *c, uint64_t *v) { return q4_gc_bytes(c, v, 8u); }
static bool q4_gc_f32(Q4GgufCursor *c, float *v)    { return q4_gc_bytes(c, v, 4u); }

static bool q4_gc_str(Q4GgufCursor *c, char *out, size_t cap) {
    uint64_t sl = 0;
    if (!q4_gc_u64(c, &sl) || sl > (16ULL << 20) || (size_t)(c->end - c->p) < (size_t)sl) return false;
    if (out && cap > 0) {
        size_t cp = ((size_t)sl < cap - 1u) ? (size_t)sl : (cap - 1u);
        memcpy(out, c->p, cp);
        out[cp] = '\0';
    }
    c->p += (size_t)sl;
    return true;
}

static bool q4_gc_skip_val(Q4GgufCursor *c, uint32_t vt, int depth) {
    if (depth > 64) return false;
    int64_t w = gi_scalar_width((int64_t)vt);
    if (w > 0) return q4_gc_bytes(c, NULL, (size_t)w);
    if (vt == Q4_GGUF_TYPE_STRING) return q4_gc_str(c, NULL, 0);
    if (vt == 9u) {
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (!q4_gc_u32(c, &et) || !q4_gc_u64(c, &cnt)) return false;
        int64_t sk = gi_scalar_array_skip_bytes((int64_t)et, (int64_t)cnt, (int64_t)(c->end - c->p));
        if (sk >= 0) { c->p += (size_t)sk; return true; }
        if (sk == -2) return false;
        for (uint64_t i = 0; i < cnt; i++) {
            if (!q4_gc_skip_val(c, et, depth + 1)) return false;
        }
        return true;
    }
    return false;
}

PtStatus pt_qwen4_load_lora_gguf(const char *gguf_path,
                                 const PtQwen4Config *cfg,
                                 PtQwen4LoraSet *out_lora,
                                 double *out_gguf_alpha,
                                 char *err_buf,
                                 size_t err_cap) {
    if (!gguf_path || !cfg || !out_lora) return PT_ARGUMENT;
    memset(out_lora, 0, sizeof(*out_lora));

    int fd = open(gguf_path, O_RDONLY);
    if (fd < 0) {
        q4_err(err_buf, err_cap, "open(%s) failed: %s", gguf_path, strerror(errno));
        return PT_ARGUMENT;
    }
    struct stat st;
    if (fstat(fd, &st) < 0 || st.st_size < 24) {
        close(fd);
        q4_err(err_buf, err_cap, "truncated GGUF file: %s", gguf_path);
        return PT_ARGUMENT;
    }
    size_t fsize = (size_t)st.st_size;
    void *mp = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mp == MAP_FAILED) return PT_MEMORY;
    const uint8_t *map = (const uint8_t *)mp;

    Q4GgufCursor cur = { map, map + fsize };
    uint32_t magic = 0, ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!q4_gc_u32(&cur, &magic) || !q4_gc_u32(&cur, &ver) ||
        !q4_gc_u64(&cur, &n_tensors) || !q4_gc_u64(&cur, &n_kv) ||
        gi_admit_header(magic, (int64_t)ver, (int64_t)n_tensors, (int64_t)n_kv) !=
            COAX_GgufInspectStatus_ok) {
        munmap((void *)map, fsize);
        q4_err(err_buf, err_cap, "gi_admit_header rejected GGUF LoRA %s", gguf_path);
        return PT_ARGUMENT;
    }

    char arch[64] = {0}, gtype[64] = {0}, atype[64] = {0};
    uint32_t align = Q4_GGUF_ALIGNMENT;
    uint32_t r_attn = 0, r_exp = 0;
    float gguf_alpha = 0.0f, gguf_alpha_exp = 0.0f, raw_alpha_attn = 0.0f;

    for (uint64_t i = 0; i < n_kv; i++) {
        char k[128];
        uint32_t vt = 0;
        if (!q4_gc_str(&cur, k, sizeof(k)) || !q4_gc_u32(&cur, &vt)) {
            munmap((void *)map, fsize); return PT_ARGUMENT;
        }
        if (strcmp(k, "general.architecture") == 0 && vt == Q4_GGUF_TYPE_STRING) {
            if (!q4_gc_str(&cur, arch, sizeof(arch))) { munmap((void *)map, fsize); return PT_ARGUMENT; }
        } else if (strcmp(k, "general.type") == 0 && vt == Q4_GGUF_TYPE_STRING) {
            if (!q4_gc_str(&cur, gtype, sizeof(gtype))) { munmap((void *)map, fsize); return PT_ARGUMENT; }
        } else if (strcmp(k, "adapter.type") == 0 && vt == Q4_GGUF_TYPE_STRING) {
            if (!q4_gc_str(&cur, atype, sizeof(atype))) { munmap((void *)map, fsize); return PT_ARGUMENT; }
        } else if (strcmp(k, "general.alignment") == 0 && vt == Q4_GGUF_TYPE_UINT32) {
            if (!q4_gc_u32(&cur, &align) || gi_admit_alignment((int64_t)align) != COAX_GgufInspectStatus_ok) {
                munmap((void *)map, fsize); return PT_ARGUMENT;
            }
        } else if (strcmp(k, "adapter.lora.alpha") == 0 && vt == Q4_GGUF_TYPE_FLOAT32) {
            if (!q4_gc_f32(&cur, &gguf_alpha)) { munmap((void *)map, fsize); return PT_ARGUMENT; }
        } else if (strcmp(k, "psionic.lora.alpha_exp") == 0 && vt == Q4_GGUF_TYPE_FLOAT32) {
            if (!q4_gc_f32(&cur, &gguf_alpha_exp)) { munmap((void *)map, fsize); return PT_ARGUMENT; }
        } else if (strcmp(k, "psionic.lora.raw_alpha_attn") == 0 && vt == Q4_GGUF_TYPE_FLOAT32) {
            if (!q4_gc_f32(&cur, &raw_alpha_attn)) { munmap((void *)map, fsize); return PT_ARGUMENT; }
        } else if (strcmp(k, "psionic.lora.r_attn") == 0 && vt == Q4_GGUF_TYPE_UINT32) {
            if (!q4_gc_u32(&cur, &r_attn)) { munmap((void *)map, fsize); return PT_ARGUMENT; }
        } else if (strcmp(k, "psionic.lora.r_exp") == 0 && vt == Q4_GGUF_TYPE_UINT32) {
            if (!q4_gc_u32(&cur, &r_exp)) { munmap((void *)map, fsize); return PT_ARGUMENT; }
        } else {
            if (!q4_gc_skip_val(&cur, vt, 1)) { munmap((void *)map, fsize); return PT_ARGUMENT; }
        }
    }

    if (strcmp(arch, "qwen4exp") != 0 || strcmp(gtype, "adapter") != 0 || strcmp(atype, "lora") != 0 ||
        !(gguf_alpha > 0.0f)) {
        munmap((void *)map, fsize);
        q4_err(err_buf, err_cap, "GGUF LoRA metadata mismatch (arch=%s, type=%s, adapter=%s, alpha=%g)",
               arch, gtype, atype, (double)gguf_alpha);
        return PT_ARGUMENT;
    }
    if (out_gguf_alpha) *out_gguf_alpha = (double)gguf_alpha;

    typedef struct {
        char     name[PT_QWEN4_NAME_CAP];
        uint32_t ndims;
        uint64_t dims[4];
        uint32_t gtype;
        uint64_t rel_off;
    } GDesc;

    GDesc *gds = (GDesc *)calloc((size_t)n_tensors, sizeof(GDesc));
    if (!gds) { munmap((void *)map, fsize); return PT_MEMORY; }
    bool saw_3d = false, saw_mtp = false, saw_trunk = false;
    for (uint64_t i = 0; i < n_tensors; i++) {
        gds[i].dims[0] = gds[i].dims[1] = gds[i].dims[2] = gds[i].dims[3] = 1ULL;
        if (!q4_gc_str(&cur, gds[i].name, sizeof(gds[i].name)) ||
            !q4_gc_u32(&cur, &gds[i].ndims) || gds[i].ndims < 2 || gds[i].ndims > 3) {
            free(gds); munmap((void *)map, fsize); return PT_ARGUMENT;
        }
        for (uint32_t d = 0; d < gds[i].ndims; d++) {
            if (!q4_gc_u64(&cur, &gds[i].dims[d])) { free(gds); munmap((void *)map, fsize); return PT_ARGUMENT; }
        }
        if (!q4_gc_u32(&cur, &gds[i].gtype) || !q4_gc_u64(&cur, &gds[i].rel_off)) {
            free(gds); munmap((void *)map, fsize); return PT_ARGUMENT;
        }
        if (gds[i].ndims == 3) saw_3d = true;
        char pfx_blk[32];
        snprintf(pfx_blk, sizeof(pfx_blk), "blk.%lld.", (long long)cfg->n_layer);
        if (strncmp(gds[i].name, pfx_blk, strlen(pfx_blk)) == 0) saw_mtp = true;
        else saw_trunk = true;
        if (r_attn == 0 && gds[i].ndims == 2 && strstr(gds[i].name, ".lora_a") != NULL) {
            r_attn = (uint32_t)gds[i].dims[1];
        }
        if (r_exp == 0 && gds[i].ndims == 3 && strstr(gds[i].name, ".lora_a") != NULL) {
            r_exp = (uint32_t)gds[i].dims[1];
        }
    }
    if (r_attn == 0) r_attn = 8;
    if (r_exp == 0) r_exp = r_attn;
    double a_attn = (raw_alpha_attn > 0.0f) ? (double)raw_alpha_attn : ((double)gguf_alpha / sqrt((double)r_attn));
    double a_exp  = (gguf_alpha_exp > 0.0f) ? ((double)gguf_alpha_exp / sqrt((double)r_exp)) : a_attn;

    int64_t data_off = gi_align_offset((int64_t)(cur.p - map), (int64_t)align);
    if (data_off < 0 || (size_t)data_off > fsize) {
        free(gds); munmap((void *)map, fsize); return PT_ARGUMENT;
    }

    PtStatus ist = pt_qwen4_lora_init(
        cfg, (int32_t)r_attn, a_attn, (int32_t)r_exp, a_exp,
        saw_3d, saw_mtp, (saw_mtp && !saw_trunk), 1ULL, out_lora, err_buf, err_cap);
    if (ist != PT_OK) { free(gds); munmap((void *)map, fsize); return ist; }
    memset(out_lora->theta_f32, 0, out_lora->total_params * sizeof(float));

    for (uint64_t i = 0; i < n_tensors; i++) {
        coax_a4_s64 d4 = {{ (int64_t)gds[i].dims[0], (int64_t)gds[i].dims[1],
                            (int64_t)gds[i].dims[2], (int64_t)gds[i].dims[3] }};
        int64_t nb = gi_tensor_bytes((int64_t)gds[i].gtype, (int64_t)gds[i].ndims, d4);
        if (nb <= 0 || gi_admit_tensor_extent(data_off, (int64_t)gds[i].rel_off, nb,
                                              (int64_t)fsize, (int64_t)align) != COAX_GgufInspectStatus_ok) {
            pt_qwen4_lora_free(out_lora); free(gds); munmap((void *)map, fsize);
            q4_err(err_buf, err_cap, "GGUF tensor extent check failed on '%s'", gds[i].name);
            return PT_ARGUMENT;
        }
        PtQwen4StDtype sdt = (gds[i].gtype == 0u) ? PT_Q4_ST_F32
                           : (gds[i].gtype == 30u) ? PT_Q4_ST_BF16
                           : (gds[i].gtype == 1u) ? PT_Q4_ST_F16 : PT_Q4_ST_UNKNOWN;
        if (sdt == PT_Q4_ST_UNKNOWN) {
            pt_qwen4_lora_free(out_lora); free(gds); munmap((void *)map, fsize); return PT_ARGUMENT;
        }
        bool matched = false;
        for (size_t p = 0; p < out_lora->num_pairs; p++) {
            const PtQwen4LoraPairDesc *pd = &out_lora->pairs[p];
            if (strcmp(gds[i].name, pd->gguf_name_a) == 0) {
                if (!q4_decode_elems_to_f32(map + (size_t)data_off + (size_t)gds[i].rel_off,
                                            sdt, pd->a_elems, out_lora->theta_f32 + pd->offset_a)) {
                    pt_qwen4_lora_free(out_lora); free(gds); munmap((void *)map, fsize); return PT_ARGUMENT;
                }
                matched = true; break;
            }
            if (strcmp(gds[i].name, pd->gguf_name_b) == 0) {
                if (!q4_decode_elems_to_f32(map + (size_t)data_off + (size_t)gds[i].rel_off,
                                            sdt, pd->b_elems, out_lora->theta_f32 + pd->offset_b)) {
                    pt_qwen4_lora_free(out_lora); free(gds); munmap((void *)map, fsize); return PT_ARGUMENT;
                }
                matched = true; break;
            }
        }
        if (!matched) {
            pt_qwen4_lora_free(out_lora); free(gds); munmap((void *)map, fsize);
            q4_err(err_buf, err_cap, "unexpected GGUF LoRA tensor '%s'", gds[i].name);
            return PT_ARGUMENT;
        }
    }
    free(gds);
    munmap((void *)map, fsize);
    return PT_OK;
}

/* ---- #1185 P3: 3-Specialist MoE-LoRA Consolidation, Serve --lora GGUF, & imatrix ---- */

PtStatus pt_qwen4_consolidate_loras(const PtQwen4LoraSet *spec0,
                                    const PtQwen4LoraSet *spec1,
                                    const PtQwen4LoraSet *spec2,
                                    const double mix3[3],
                                    PtQwen4LoraSet *out_lora,
                                    char *err_buf,
                                    size_t err_cap) {
    if (!spec0 || !spec1 || !spec2 || !mix3 || !out_lora ||
        !spec0->theta_f32 || !spec1->theta_f32 || !spec2->theta_f32 ||
        spec0->total_params == 0 ||
        spec1->total_params != spec0->total_params ||
        spec2->total_params != spec0->total_params ||
        spec1->num_pairs != spec0->num_pairs ||
        spec2->num_pairs != spec0->num_pairs) {
        q4_err(err_buf, err_cap, "incompatible specialist MoE-LoRA checkpoints in pt_qwen4_consolidate_loras");
        return PT_ARGUMENT;
    }

    PtStatus ist = pt_qwen4_lora_init(
        &spec0->cfg, spec0->r_attn, spec0->alpha_attn,
        spec0->r_exp, spec0->alpha_exp,
        spec0->include_routed_3d, spec0->include_mtp, spec0->mtp_only,
        1ULL, out_lora, err_buf, err_cap
    );
    if (ist != PT_OK) return ist;
    if (out_lora->total_params != spec0->total_params) {
        pt_qwen4_lora_free(out_lora);
        q4_err(err_buf, err_cap, "consolidated LoRA parameter count mismatch");
        return PT_ARGUMENT;
    }

    coax_rv_f32 v0 = { spec0->theta_f32, (int64_t)spec0->total_params };
    coax_rv_f32 v1 = { spec1->theta_f32, (int64_t)spec1->total_params };
    coax_rv_f32 v2 = { spec2->theta_f32, (int64_t)spec2->total_params };
    coax_rv_f64 vm = { mix3, 3 };
    coax_v_f32  vo = { out_lora->theta_f32, (int64_t)out_lora->total_params };

    coax_t_DsStatus dst = ds_consolidate_lora_weights(v0, v1, v2, vm, vo);
    if (dst != COAX_DsStatus_ok) {
        pt_qwen4_lora_free(out_lora);
        q4_err(err_buf, err_cap, "ds_consolidate_lora_weights refused mixture (status=%u)", (unsigned)dst);
        return PT_ARGUMENT;
    }
    return PT_OK;
}

typedef struct {
    char     name_a[PT_QWEN4_NAME_CAP];
    char     name_b[PT_QWEN4_NAME_CAP];
    int64_t  in_cols;
    int64_t  out_rows;
    int64_t  rank;
    float   *a_f32;
    float   *b_f32;
} Q4ServeLoraEmitPair;

static void q4_free_serve_emit_pairs(Q4ServeLoraEmitPair *arr, size_t n) {
    if (!arr) return;
    for (size_t i = 0; i < n; i++) {
        free(arr[i].a_f32);
        free(arr[i].b_f32);
    }
    free(arr);
}

static const PtQwen4LoraPairDesc *q4_find_lora_pair(const PtQwen4LoraSet *lora,
                                                    uint8_t kind,
                                                    int32_t layer) {
    for (size_t i = 0; i < lora->num_pairs; i++) {
        if (lora->pairs[i].kind == kind && lora->pairs[i].layer == layer) {
            return &lora->pairs[i];
        }
    }
    return NULL;
}

static bool q4_is_fused_split_member(uint8_t kind) {
    return kind == COAX_Q4TensorKind_hc_attn_down ||
           kind == COAX_Q4TensorKind_hc_attn_inject ||
           kind == COAX_Q4TensorKind_hc_ffn_down ||
           kind == COAX_Q4TensorKind_hc_ffn_inject ||
           kind == COAX_Q4TensorKind_gdn_wqkv ||
           kind == COAX_Q4TensorKind_gdn_wz ||
           kind == COAX_Q4TensorKind_gdn_beta ||
           kind == COAX_Q4TensorKind_gdn_alpha;
}

PtStatus pt_qwen4_export_serve_lora_gguf(const char *out_gguf_path,
                                         const PtQwen4LoraSet *lora,
                                         const char *adapter_name,
                                         const PtQwen4CheckpointMeta *meta,
                                         bool export_bf16,
                                         bool include_mtp,
                                         char out_sha256_hex65[65],
                                         char *err_buf,
                                         size_t err_cap) {
    if (!out_gguf_path || !lora || !lora->theta_f32 || lora->num_pairs == 0 ||
        lora->gguf_alpha_attn <= 0.0) {
        q4_err(err_buf, err_cap, "invalid arguments to pt_qwen4_export_serve_lora_gguf");
        return PT_ARGUMENT;
    }
    if (out_sha256_hex65) out_sha256_hex65[0] = '\0';

    size_t cap = lora->num_pairs;
    Q4ServeLoraEmitPair *emits = (Q4ServeLoraEmitPair *)calloc(cap, sizeof(Q4ServeLoraEmitPair));
    if (!emits) return PT_MEMORY;
    size_t n_emits = 0;
    const double file_alpha = lora->attn_only ? (double)lora->r_attn : lora->gguf_alpha_attn;

    for (size_t i = 0; i < lora->num_pairs; i++) {
        const PtQwen4LoraPairDesc *pd = &lora->pairs[i];
        if (pd->ndims != 2) continue; /* 3D routed MoE lives in full trunk / TPU adapter */
        if (!include_mtp && pd->layer >= lora->cfg.n_layer) continue;
        if (lora->attn_only && !q4_validate_surgical_pair(pd, err_buf, err_cap)) {
            q4_free_serve_emit_pairs(emits, n_emits);
            return PT_ARGUMENT;
        }

        /* Skip second half of split pairs; emitted when visiting first half. */
        if (pd->kind == COAX_Q4TensorKind_hc_attn_inject ||
            pd->kind == COAX_Q4TensorKind_hc_ffn_inject ||
            pd->kind == COAX_Q4TensorKind_gdn_wz ||
            pd->kind == COAX_Q4TensorKind_gdn_alpha) {
            continue;
        }

        if (!lora->attn_only && q4_is_fused_split_member(pd->kind)) {
            uint8_t second_kind = 0;
            const char *fused_suffix = NULL;
            if (pd->kind == COAX_Q4TensorKind_hc_attn_down) {
                second_kind = COAX_Q4TensorKind_hc_attn_inject;
                fused_suffix = "hc_attn_down_inject.weight";
            } else if (pd->kind == COAX_Q4TensorKind_hc_ffn_down) {
                second_kind = COAX_Q4TensorKind_hc_ffn_inject;
                fused_suffix = "hc_ffn_down_inject.weight";
            } else if (pd->kind == COAX_Q4TensorKind_gdn_wqkv) {
                second_kind = COAX_Q4TensorKind_gdn_wz;
                fused_suffix = "attn_qkv_gate.weight";
            } else {
                second_kind = COAX_Q4TensorKind_gdn_alpha;
                fused_suffix = "ssm_beta_alpha.weight";
            }
            const PtQwen4LoraPairDesc *pd2 = q4_find_lora_pair(lora, second_kind, pd->layer);
            if (!pd2 || pd2->ndims != 2 || pd->hf_a_dims[1] != pd2->hf_a_dims[1]) {
                q4_free_serve_emit_pairs(emits, n_emits);
                q4_err(err_buf, err_cap, "missing matching split LoRA partner for layer %d", (int)pd->layer);
                return PT_ARGUMENT;
            }
            coax_t_DsFusedLoraPlan fp = ds_plan_fused_gguf_lora(
                pd->rank, pd->hf_b_dims[0], pd->rslora_scale,
                pd2->rank, pd2->hf_b_dims[0], pd2->rslora_scale,
                pd->hf_a_dims[1], file_alpha
            );
            if (fp.status != COAX_DsStatus_ok) {
                q4_free_serve_emit_pairs(emits, n_emits);
                q4_err(err_buf, err_cap, "ds_plan_fused_gguf_lora refused layer %d", (int)pd->layer);
                return PT_ARGUMENT;
            }

            Q4ServeLoraEmitPair *dst = &emits[n_emits];
            snprintf(dst->name_a, sizeof(dst->name_a), "blk.%d.%s.lora_a", (int)pd->layer, fused_suffix);
            snprintf(dst->name_b, sizeof(dst->name_b), "blk.%d.%s.lora_b", (int)pd->layer, fused_suffix);
            dst->in_cols = fp.in_cols;
            dst->out_rows = fp.out_rows;
            dst->rank = fp.fused_rank;

            size_t a_tot = (size_t)dst->rank * (size_t)dst->in_cols;
            size_t b_tot = (size_t)dst->out_rows * (size_t)dst->rank;
            dst->a_f32 = (float *)calloc(a_tot, sizeof(float));
            dst->b_f32 = (float *)calloc(b_tot, sizeof(float));
            if (!dst->a_f32 || !dst->b_f32) {
                q4_free_serve_emit_pairs(emits, n_emits + 1u);
                return PT_MEMORY;
            }

            /* A_fused = [A1; A2] */
            memcpy(dst->a_f32, lora->theta_f32 + pd->offset_a, pd->a_elems * sizeof(float));
            memcpy(dst->a_f32 + pd->a_elems, lora->theta_f32 + pd2->offset_a, pd2->a_elems * sizeof(float));

            /* B_fused = diag(prescale1 * B1, prescale2 * B2) */
            const int64_t r1 = pd->rank, r2 = pd2->rank, r_out = fp.fused_rank;
            const int64_t rows1 = pd->hf_b_dims[0], rows2 = pd2->hf_b_dims[0];
            const float *b1 = lora->theta_f32 + pd->offset_b;
            const float *b2 = lora->theta_f32 + pd2->offset_b;
            for (int64_t o = 0; o < rows1; o++) {
                float *row_dst = dst->b_f32 + (size_t)(o * r_out);
                const float *row_src = b1 + (size_t)(o * r1);
                for (int64_t r = 0; r < r1; r++) {
                    row_dst[r] = (float)((double)row_src[r] * fp.b_prescale_first);
                }
            }
            for (int64_t o = 0; o < rows2; o++) {
                float *row_dst = dst->b_f32 + (size_t)((rows1 + o) * r_out + r1);
                const float *row_src = b2 + (size_t)(o * r2);
                for (int64_t r = 0; r < r2; r++) {
                    row_dst[r] = (float)((double)row_src[r] * fp.b_prescale_second);
                }
            }
            n_emits++;
        } else {
            Q4ServeLoraEmitPair *dst = &emits[n_emits];
            snprintf(dst->name_a, sizeof(dst->name_a), "%s", pd->gguf_name_a);
            snprintf(dst->name_b, sizeof(dst->name_b), "%s", pd->gguf_name_b);
            dst->in_cols = pd->hf_a_dims[1];
            dst->out_rows = pd->hf_b_dims[0];
            dst->rank = pd->rank;
            dst->a_f32 = (float *)calloc(pd->a_elems, sizeof(float));
            dst->b_f32 = (float *)calloc(pd->b_elems, sizeof(float));
            if (!dst->a_f32 || !dst->b_f32) {
                q4_free_serve_emit_pairs(emits, n_emits + 1u);
                return PT_MEMORY;
            }
            memcpy(dst->a_f32, lora->theta_f32 + pd->offset_a, pd->a_elems * sizeof(float));
            double b_pre = (pd->rslora_scale * (double)pd->rank) / file_alpha;
            const float *b_src = lora->theta_f32 + pd->offset_b;
            for (size_t k = 0; k < pd->b_elems; k++) {
                dst->b_f32[k] = (float)((double)b_src[k] * b_pre);
            }
            n_emits++;
        }
    }

    if (n_emits == 0) {
        q4_free_serve_emit_pairs(emits, n_emits);
        q4_err(err_buf, err_cap, "zero 2D serve LoRA pairs found for GGUF export");
        return PT_ARGUMENT;
    }

    /* Prune identically-zero lora_b pairs when at least one pair is trained (0-bit mathematical
       identity y + 0*(A*x) == y, cutting 2D serve GGUF VRAM footprint from ~980 MiB to < 10 MiB
       for 16 GB RTX 4080 live hot-swapping). */
    size_t nz_emits = 0;
    for (size_t p = 0; p < n_emits; p++) {
        size_t nb = (size_t)emits[p].out_rows * (size_t)emits[p].rank;
        for (size_t k = 0; k < nb; k++) {
            if (emits[p].b_f32[k] != 0.0f) { nz_emits++; break; }
        }
    }
    if (nz_emits > 0 && nz_emits < n_emits) {
        size_t w_idx = 0;
        for (size_t p = 0; p < n_emits; p++) {
            size_t nb = (size_t)emits[p].out_rows * (size_t)emits[p].rank;
            bool has_nz = false;
            for (size_t k = 0; k < nb; k++) {
                if (emits[p].b_f32[k] != 0.0f) { has_nz = true; break; }
            }
            if (has_nz) {
                emits[w_idx++] = emits[p];
            } else {
                free(emits[p].a_f32);
                free(emits[p].b_f32);
            }
        }
        n_emits = w_idx;
    }

    uint64_t n_tensors = (uint64_t)n_emits * 2ULL;
    uint64_t n_kv = 13ULL;
    uint32_t ggml_type = export_bf16 ? 30u : 0u;
    size_t elem_b = export_bf16 ? 2u : 4u;

    if (gi_admit_header(Q4_GGUF_MAGIC, Q4_GGUF_VERSION, (int64_t)n_tensors, (int64_t)n_kv) !=
        COAX_GgufInspectStatus_ok) {
        q4_free_serve_emit_pairs(emits, n_emits);
        q4_err(err_buf, err_cap, "gi_admit_header refused serve LoRA GGUF");
        return PT_ARGUMENT;
    }

    Q4ByteBuf bb = { NULL, 0, 0 };
    const char *nm = (adapter_name && adapter_name[0]) ? adapter_name : "openagents-qwen4-mopd-lora";
    const char *base_sha = (meta && meta->base_sha256[0])
        ? meta->base_sha256
        : "0000000000000000000000000000000000000000000000000000000000000000";
    uint64_t step_v = (meta && meta->step >= 0) ? (uint64_t)meta->step : 0ULL;
    uint64_t mver_v = (meta && meta->model_version >= 0) ? (uint64_t)meta->model_version : 0ULL;

    bool ok = q4_bb_u32(&bb, Q4_GGUF_MAGIC) &&
              q4_bb_u32(&bb, Q4_GGUF_VERSION) &&
              q4_bb_u64(&bb, n_tensors) &&
              q4_bb_u64(&bb, n_kv) &&
              q4_bb_kv_str(&bb, "general.architecture", "qwen4exp") &&
              q4_bb_kv_str(&bb, "general.type", "adapter") &&
              q4_bb_kv_str(&bb, "general.name", nm) &&
              q4_bb_kv_u32(&bb, "general.alignment", Q4_GGUF_ALIGNMENT) &&
              q4_bb_kv_str(&bb, "adapter.type", "lora") &&
              q4_bb_kv_f32(&bb, "adapter.lora.alpha", (float)file_alpha) &&
              q4_bb_kv_f32(&bb, "psionic.lora.alpha_exp", (float)lora->gguf_alpha_exp) &&
              q4_bb_kv_u32(&bb, "psionic.lora.r_attn", (uint32_t)lora->r_attn) &&
              q4_bb_kv_u32(&bb, "psionic.lora.r_exp", (uint32_t)lora->r_exp) &&
              q4_bb_kv_f32(&bb, "psionic.lora.raw_alpha_attn", (float)lora->alpha_attn) &&
              q4_bb_kv_str(&bb, "psionic.base_sha256", base_sha) &&
              q4_bb_kv_u64(&bb, "psionic.step", step_v) &&
              q4_bb_kv_u64(&bb, "psionic.model_version", mver_v);
    if (!ok) { free(bb.buf); q4_free_serve_emit_pairs(emits, n_emits); return PT_MEMORY; }

    uint64_t rel_off = 0;
    for (size_t p = 0; p < n_emits; p++) {
        const Q4ServeLoraEmitPair *ep = &emits[p];
        int64_t dims_ab[2][2] = {
            { ep->in_cols, ep->rank },
            { ep->rank, ep->out_rows }
        };
        const char *names_ab[2] = { ep->name_a, ep->name_b };
        for (int side = 0; side < 2; side++) {
            size_t elems = (size_t)dims_ab[side][0] * (size_t)dims_ab[side][1];
            coax_a4_s64 d4 = {{ dims_ab[side][0], dims_ab[side][1], 1, 1 }};
            int64_t tb = gi_tensor_bytes((int64_t)ggml_type, 2, d4);
            if (tb <= 0 || (size_t)tb != elems * elem_b) {
                free(bb.buf); q4_free_serve_emit_pairs(emits, n_emits);
                q4_err(err_buf, err_cap, "gi_tensor_bytes mismatch on '%s'", names_ab[side]);
                return PT_ARGUMENT;
            }
            if (!q4_bb_str(&bb, names_ab[side]) || !q4_bb_u32(&bb, 2u) ||
                !q4_bb_u64(&bb, (uint64_t)dims_ab[side][0]) ||
                !q4_bb_u64(&bb, (uint64_t)dims_ab[side][1]) ||
                !q4_bb_u32(&bb, ggml_type) || !q4_bb_u64(&bb, rel_off)) {
                free(bb.buf); q4_free_serve_emit_pairs(emits, n_emits);
                return PT_MEMORY;
            }
            int64_t next_off = gi_align_offset((int64_t)(rel_off + (uint64_t)tb), Q4_GGUF_ALIGNMENT);
            if (next_off < 0) { free(bb.buf); q4_free_serve_emit_pairs(emits, n_emits); return PT_ARGUMENT; }
            rel_off = (uint64_t)next_off;
        }
    }

    if (!q4_bb_pad_align(&bb, Q4_GGUF_ALIGNMENT)) {
        free(bb.buf); q4_free_serve_emit_pairs(emits, n_emits); return PT_MEMORY;
    }
    size_t data_offset = bb.len;

    for (size_t p = 0; p < n_emits; p++) {
        const Q4ServeLoraEmitPair *ep = &emits[p];
        const float *ptrs_ab[2] = { ep->a_f32, ep->b_f32 };
        size_t elems_ab[2] = {
            (size_t)ep->rank * (size_t)ep->in_cols,
            (size_t)ep->out_rows * (size_t)ep->rank
        };
        for (int side = 0; side < 2; side++) {
            size_t elems = elems_ab[side];
            size_t rel_here = bb.len - data_offset;
            if (!export_bf16) {
                if (!q4_bb_append(&bb, ptrs_ab[side], elems * sizeof(float))) {
                    free(bb.buf); q4_free_serve_emit_pairs(emits, n_emits); return PT_MEMORY;
                }
            } else {
                uint16_t *bf = (uint16_t *)malloc(elems * sizeof(uint16_t));
                if (!bf) { free(bb.buf); q4_free_serve_emit_pairs(emits, n_emits); return PT_MEMORY; }
                for (size_t k = 0; k < elems; k++) bf[k] = q4_f32_to_bf16_rne(ptrs_ab[side][k]);
                bool ap = q4_bb_append(&bb, bf, elems * sizeof(uint16_t));
                free(bf);
                if (!ap) { free(bb.buf); q4_free_serve_emit_pairs(emits, n_emits); return PT_MEMORY; }
            }
            if (!q4_bb_pad_align(&bb, Q4_GGUF_ALIGNMENT)) {
                free(bb.buf); q4_free_serve_emit_pairs(emits, n_emits); return PT_MEMORY;
            }
            if (gi_admit_tensor_extent((int64_t)data_offset, (int64_t)rel_here,
                                       (int64_t)(elems * elem_b), (int64_t)bb.len,
                                       Q4_GGUF_ALIGNMENT) != COAX_GgufInspectStatus_ok) {
                free(bb.buf); q4_free_serve_emit_pairs(emits, n_emits);
                q4_err(err_buf, err_cap, "gi_admit_tensor_extent failed during serve LoRA GGUF export");
                return PT_ARGUMENT;
            }
        }
    }

    q4_free_serve_emit_pairs(emits, n_emits);
    if (out_sha256_hex65) {
        (void)q4_sha256_bytes_hex(bb.buf, bb.len, out_sha256_hex65);
    }
    bool wr_ok = q4_write_atomic_file(out_gguf_path, bb.buf, bb.len, err_buf, err_cap);
    free(bb.buf);
    return wr_ok ? PT_OK : PT_ARGUMENT;
}

static bool q4_build_peft_safetensors_blob(
    size_t n_tensors,
    const char *const *names,
    const int *ndims_arr,
    const int64_t (*shapes)[4],
    const void *const *data_ptrs,
    const size_t *byte_counts,
    bool export_bf16,
    uint8_t **out_blob,
    size_t *out_len
) {
    const char *dt_str = export_bf16 ? "BF16" : "F32";
    size_t hdr_cap = 256u + n_tensors * 320u;
    char *hdr = (char *)malloc(hdr_cap);
    if (!hdr) return false;

    size_t hp = 0;
    hp += (size_t)snprintf(hdr + hp, hdr_cap - hp, "{");
    uint64_t cur_off = 0;
    for (size_t i = 0; i < n_tensors; i++) {
        uint64_t nb = (uint64_t)byte_counts[i];
        if (i > 0) hp += (size_t)snprintf(hdr + hp, hdr_cap - hp, ",");
        hp += (size_t)snprintf(hdr + hp, hdr_cap - hp, "\"%s\":{\"dtype\":\"%s\",\"shape\":[", names[i], dt_str);
        for (int d = 0; d < ndims_arr[i]; d++) {
            if (d > 0) hp += (size_t)snprintf(hdr + hp, hdr_cap - hp, ",");
            hp += (size_t)snprintf(hdr + hp, hdr_cap - hp, "%lld", (long long)shapes[i][d]);
        }
        hp += (size_t)snprintf(hdr + hp, hdr_cap - hp, "],\"data_offsets\":[%llu,%llu]}",
                               (unsigned long long)cur_off, (unsigned long long)(cur_off + nb));
        cur_off += nb;
        if (hp + 256u >= hdr_cap) {
            size_t ncap = hdr_cap * 2u;
            char *nh = (char *)realloc(hdr, ncap);
            if (!nh) { free(hdr); return false; }
            hdr = nh;
            hdr_cap = ncap;
        }
    }
    hp += (size_t)snprintf(hdr + hp, hdr_cap - hp, "}");
    while ((hp & 7u) != 0u) hdr[hp++] = ' ';

    size_t total_len = 8u + hp + (size_t)cur_off;
    uint8_t *blob = (uint8_t *)malloc(total_len);
    if (!blob) { free(hdr); return false; }
    uint64_t hlen64 = (uint64_t)hp;
    memcpy(blob, &hlen64, 8u);
    memcpy(blob + 8u, hdr, hp);
    free(hdr);

    size_t pay_off = 8u + hp;
    for (size_t i = 0; i < n_tensors; i++) {
        if (byte_counts[i] > 0) memcpy(blob + pay_off, data_ptrs[i], byte_counts[i]);
        pay_off += byte_counts[i];
    }
    *out_blob = blob;
    *out_len = total_len;
    return true;
}

PtStatus pt_qwen4_export_peft_safetensors(const char *out_dir,
                                          const PtQwen4LoraSet *lora,
                                          const PtQwen4CheckpointMeta *meta,
                                          bool export_bf16,
                                          char out_sha256_hex65[65],
                                          char *err_buf,
                                          size_t err_cap) {
    if (!out_dir || !lora || !lora->theta_f32 || lora->num_pairs == 0) {
        q4_err(err_buf, err_cap, "invalid arguments to pt_qwen4_export_peft_safetensors");
        return PT_ARGUMENT;
    }
    if (out_sha256_hex65) out_sha256_hex65[0] = '\0';

    /* Enforce #authority bi_admit_surgical_target on EVERY tensor before writing disk artifacts! */
    for (size_t p = 0; p < lora->num_pairs; p++) {
        if (lora->pairs[p].ndims != 2) {
            q4_err(err_buf, err_cap, "PEFT surgical export refused non-2D tensor '%s'", lora->pairs[p].hf_name_a);
            return PT_ARGUMENT;
        }
        if (!q4_validate_surgical_pair(&lora->pairs[p], err_buf, err_cap)) {
            return PT_ARGUMENT;
        }
    }

    if (q4_mkdir_p(out_dir) != 0) {
        q4_err(err_buf, err_cap, "mkdir_p(%s) failed", out_dir);
        return PT_ARGUMENT;
    }

    size_t nt = lora->num_pairs * 2u;
    const char **names = (const char **)calloc(nt, sizeof(char *));
    int *ndims = (int *)calloc(nt, sizeof(int));
    int64_t (*shapes)[4] = (int64_t (*)[4])calloc(nt, sizeof(*shapes));
    void **owned_bufs = (void **)calloc(nt, sizeof(void *));
    const void **ptrs = (const void **)calloc(nt, sizeof(void *));
    size_t *bcounts = (size_t *)calloc(nt, sizeof(size_t));
    if (!names || !ndims || !shapes || !owned_bufs || !ptrs || !bcounts) {
        free(names); free(ndims); free(shapes); free(owned_bufs); free(ptrs); free(bcounts);
        return PT_MEMORY;
    }

    bool alloc_ok = true;
    for (size_t p = 0; p < lora->num_pairs && alloc_ok; p++) {
        const PtQwen4LoraPairDesc *pd = &lora->pairs[p];
        size_t ia = 2u * p, ib = 2u * p + 1u;
        names[ia] = pd->hf_name_a;
        ndims[ia] = pd->ndims;
        for (int d = 0; d < 4; d++) shapes[ia][d] = pd->hf_a_dims[d];

        names[ib] = pd->hf_name_b;
        ndims[ib] = pd->ndims;
        for (int d = 0; d < 4; d++) shapes[ib][d] = pd->hf_b_dims[d];

        const float *a_src = lora->theta_f32 + pd->offset_a;
        const float *b_src = lora->theta_f32 + pd->offset_b;
        /* Pre-fold effective rsLoRA scale directly into B so exported PEFT alpha == r! */
        double b_scale = pd->rslora_scale;
        if (!export_bf16) {
            ptrs[ia] = a_src;
            bcounts[ia] = pd->a_elems * sizeof(float);
            float *b_fold = (float *)malloc(pd->b_elems * sizeof(float));
            if (!b_fold) { alloc_ok = false; break; }
            for (size_t k = 0; k < pd->b_elems; k++) b_fold[k] = (float)((double)b_src[k] * b_scale);
            owned_bufs[ib] = b_fold;
            ptrs[ib] = b_fold;
            bcounts[ib] = pd->b_elems * sizeof(float);
        } else {
            uint16_t *a_bf = (uint16_t *)malloc(pd->a_elems * sizeof(uint16_t));
            uint16_t *b_bf = (uint16_t *)malloc(pd->b_elems * sizeof(uint16_t));
            if (!a_bf || !b_bf) { free(a_bf); free(b_bf); alloc_ok = false; break; }
            for (size_t k = 0; k < pd->a_elems; k++) a_bf[k] = q4_f32_to_bf16_rne(a_src[k]);
            for (size_t k = 0; k < pd->b_elems; k++) b_bf[k] = q4_f32_to_bf16_rne((float)((double)b_src[k] * b_scale));
            owned_bufs[ia] = a_bf; ptrs[ia] = a_bf; bcounts[ia] = pd->a_elems * sizeof(uint16_t);
            owned_bufs[ib] = b_bf; ptrs[ib] = b_bf; bcounts[ib] = pd->b_elems * sizeof(uint16_t);
        }
    }

    uint8_t *blob = NULL;
    size_t blob_len = 0;
    bool built = alloc_ok && q4_build_peft_safetensors_blob(
        nt, names, ndims, shapes, ptrs, bcounts, export_bf16, &blob, &blob_len
    );
    for (size_t i = 0; i < nt; i++) free(owned_bufs[i]);
    free(names); free(ndims); free(shapes); free(owned_bufs); free(ptrs); free(bcounts);
    if (!built) return PT_MEMORY;

    if (out_sha256_hex65 && !q4_sha256_bytes_hex(blob, blob_len, out_sha256_hex65)) {
        free(blob);
        return PT_DEVICE;
    }

    char adap_path[1088];
    snprintf(adap_path, sizeof(adap_path), "%s/adapter_model.safetensors", out_dir);
    bool w1 = q4_write_atomic_file(adap_path, blob, blob_len, err_buf, err_cap);
    free(blob);
    if (!w1) return PT_ARGUMENT;

    const char *base_sha = (meta && meta->base_sha256[0])
        ? meta->base_sha256
        : "0000000000000000000000000000000000000000000000000000000000000000";
    char cfg_json[1536];
    int clen = snprintf(
        cfg_json, sizeof(cfg_json),
        "{\n"
        "  \"peft_type\": \"LORA\",\n"
        "  \"task_type\": \"CAUSAL_LM\",\n"
        "  \"r\": %d,\n"
        "  \"lora_alpha\": %d,\n"
        "  \"use_rslora\": false,\n"
        "  \"scale_prefolded\": true,\n"
        "  \"exclude_gate\": true,\n"
        "  \"target_modules\": [\"q_proj\", \"k_proj\", \"v_proj\", \"o_proj\", \"in_proj_qkv\", \"out_proj\"],\n"
        "  \"base_sha256\": \"%s\"\n"
        "}\n",
        (int)lora->r_attn,
        (int)lora->r_attn,
        base_sha
    );
    if (clen <= 0 || (size_t)clen >= sizeof(cfg_json)) return PT_ARGUMENT;
    char cfg_path[1088];
    snprintf(cfg_path, sizeof(cfg_path), "%s/adapter_config.json", out_dir);
    if (!q4_write_atomic_file(cfg_path, cfg_json, (size_t)clen, err_buf, err_cap)) return PT_ARGUMENT;
    return PT_OK;
}

PtStatus pt_qwen4_export_imatrix_gguf(const char *out_gguf_path,
                                      const char *base_sha256,
                                      int64_t n_tokens,
                                      size_t n_entries,
                                      const char *const *tensor_names,
                                      const int64_t *channel_counts,
                                      const float *const *importance_vecs,
                                      char out_sha256_hex65[65],
                                      char *err_buf,
                                      size_t err_cap) {
    if (!out_gguf_path || n_tokens < 64 || n_entries == 0 ||
        !tensor_names || !channel_counts || !importance_vecs) {
        q4_err(err_buf, err_cap, "invalid arguments to pt_qwen4_export_imatrix_gguf");
        return PT_ARGUMENT;
    }
    if (out_sha256_hex65) out_sha256_hex65[0] = '\0';

    uint64_t n_kv = 6ULL;
    if (gi_admit_header(Q4_GGUF_MAGIC, Q4_GGUF_VERSION, (int64_t)n_entries, (int64_t)n_kv) !=
        COAX_GgufInspectStatus_ok) {
        q4_err(err_buf, err_cap, "gi_admit_header refused imatrix GGUF");
        return PT_ARGUMENT;
    }

    Q4ByteBuf bb = { NULL, 0, 0 };
    const char *bsha = (base_sha256 && base_sha256[0])
        ? base_sha256
        : "0000000000000000000000000000000000000000000000000000000000000000";
    bool ok = q4_bb_u32(&bb, Q4_GGUF_MAGIC) &&
              q4_bb_u32(&bb, Q4_GGUF_VERSION) &&
              q4_bb_u64(&bb, (uint64_t)n_entries) &&
              q4_bb_u64(&bb, n_kv) &&
              q4_bb_kv_str(&bb, "general.architecture", "qwen4exp") &&
              q4_bb_kv_str(&bb, "general.type", "imatrix") &&
              q4_bb_kv_str(&bb, "general.name", "openagents-qwen4-imatrix") &&
              q4_bb_kv_u32(&bb, "general.alignment", Q4_GGUF_ALIGNMENT) &&
              q4_bb_kv_str(&bb, "psionic.base_sha256", bsha) &&
              q4_bb_kv_u64(&bb, "imatrix.chunk_count", (uint64_t)n_tokens);
    if (!ok) { free(bb.buf); return PT_MEMORY; }

    uint64_t rel_off = 0;
    for (size_t i = 0; i < n_entries; i++) {
        int64_t ch = channel_counts[i];
        if (!tensor_names[i] || ch < 1 || !importance_vecs[i]) {
            free(bb.buf); return PT_ARGUMENT;
        }
        coax_a4_s64 d4 = {{ ch, 1, 1, 1 }};
        int64_t tb = gi_tensor_bytes(0, 1, d4); /* F32 == 0 */
        if (tb <= 0 || (size_t)tb != (size_t)ch * sizeof(float)) {
            free(bb.buf); return PT_ARGUMENT;
        }
        if (!q4_bb_str(&bb, tensor_names[i]) || !q4_bb_u32(&bb, 1u) ||
            !q4_bb_u64(&bb, (uint64_t)ch) || !q4_bb_u32(&bb, 0u) ||
            !q4_bb_u64(&bb, rel_off)) {
            free(bb.buf); return PT_MEMORY;
        }
        int64_t next_off = gi_align_offset((int64_t)(rel_off + (uint64_t)tb), Q4_GGUF_ALIGNMENT);
        if (next_off < 0) { free(bb.buf); return PT_ARGUMENT; }
        rel_off = (uint64_t)next_off;
    }

    if (!q4_bb_pad_align(&bb, Q4_GGUF_ALIGNMENT)) { free(bb.buf); return PT_MEMORY; }
    size_t data_offset = bb.len;

    for (size_t i = 0; i < n_entries; i++) {
        size_t nb = (size_t)channel_counts[i] * sizeof(float);
        size_t rel_here = bb.len - data_offset;
        if (!q4_bb_append(&bb, importance_vecs[i], nb) ||
            !q4_bb_pad_align(&bb, Q4_GGUF_ALIGNMENT)) {
            free(bb.buf); return PT_MEMORY;
        }
        if (gi_admit_tensor_extent((int64_t)data_offset, (int64_t)rel_here,
                                   (int64_t)nb, (int64_t)bb.len,
                                   Q4_GGUF_ALIGNMENT) != COAX_GgufInspectStatus_ok) {
            free(bb.buf); return PT_ARGUMENT;
        }
    }

    if (out_sha256_hex65) {
        (void)q4_sha256_bytes_hex(bb.buf, bb.len, out_sha256_hex65);
    }
    bool wr_ok = q4_write_atomic_file(out_gguf_path, bb.buf, bb.len, err_buf, err_cap);
    free(bb.buf);
    return wr_ok ? PT_OK : PT_ARGUMENT;
}
