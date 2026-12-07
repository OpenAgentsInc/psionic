/* Firm reason: 5 (pure-C11 POSIX mmap / Win32 safetensors & config.json reader for RadixArk/Qwen4-35B-A3B-Dflash2; config admission, ring indexing, supplement tracking, and acceptance logic live in #authority psionic/lib/qwen4/dflash.coax) */
#ifndef _WIN32
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#else
#define _DEFAULT_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "qwen4-dflash.h"
#ifdef QWEN4_HAS_COAX_BUNDLE
#include "qwen4-coax-bundle.h"
#endif

#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void df_set_err(char *err, size_t err_bytes, const char *fmt, ...) {
    if (!err || err_bytes == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, err_bytes, fmt, ap);
    va_end(ap);
}

static int df_file_exists(const char *path) {
    if (!path || !path[0]) return 0;
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}

int qwen4_dflash_resolve_dir(const char *gguf_path, const char *dflash_dir, int no_dflash,
                             char *out_dir, size_t out_bytes) {
    if (!out_dir || out_bytes == 0) return 0;
    out_dir[0] = '\0';
    if (no_dflash) return 0;

    if (dflash_dir && dflash_dir[0]) {
        /* Accept either a directory containing model.safetensors or a direct path to model.safetensors */
        size_t n = strlen(dflash_dir);
        const char *slash = strrchr(dflash_dir, '/');
#ifdef _WIN32
        const char *bslash = strrchr(dflash_dir, '\\');
        if (bslash && (!slash || bslash > slash)) slash = bslash;
#endif
        if (n > 12 && strcmp(dflash_dir + n - 12, ".safetensors") == 0 && slash) {
            size_t dlen = (size_t)(slash - dflash_dir);
            if (dlen == 0 || dlen + 1 > out_bytes) return 0;
            memcpy(out_dir, dflash_dir, dlen);
            out_dir[dlen] = '\0';
            return 1;
        }
        snprintf(out_dir, out_bytes, "%s", dflash_dir);
        while (n > 1 && (out_dir[n - 1] == '/' || out_dir[n - 1] == '\\')) {
            out_dir[--n] = '\0';
        }
        return 1;
    }

    if (!gguf_path || !gguf_path[0]) return 0;
    const char *slash = strrchr(gguf_path, '/');
#ifdef _WIN32
    const char *bslash = strrchr(gguf_path, '\\');
    if (bslash && (!slash || bslash > slash)) slash = bslash;
#endif
    char cand_dir[1024];
    if (slash) {
        int dlen = (int)(slash - gguf_path);
        snprintf(cand_dir, sizeof(cand_dir), "%.*s/dflash2", dlen, gguf_path);
    } else {
        snprintf(cand_dir, sizeof(cand_dir), "dflash2");
    }
    char cfg_p[1152], st_p[1152];
    snprintf(cfg_p, sizeof(cfg_p), "%s/config.json", cand_dir);
    snprintf(st_p, sizeof(st_p), "%s/model.safetensors", cand_dir);
    if (df_file_exists(cfg_p) && df_file_exists(st_p)) {
        snprintf(out_dir, out_bytes, "%s", cand_dir);
        return 1;
    }
    return 0;
}

static const char *df_json_find_key(const char *json, const char *end, const char *key) {
    char pat[128];
    int plen = snprintf(pat, sizeof(pat), "\"%s\"", key);
    if (plen <= 0 || (size_t)plen >= sizeof(pat)) return NULL;
    const char *p = json;
    while (p + plen < end) {
        const char *hit = (const char *)memmem(p, (size_t)(end - p), pat, (size_t)plen);
        if (!hit) return NULL;
        const char *q = hit + plen;
        while (q < end && isspace((unsigned char)*q)) q++;
        if (q < end && *q == ':') {
            q++;
            while (q < end && isspace((unsigned char)*q)) q++;
            return q;
        }
        p = hit + plen;
    }
    return NULL;
}

static int df_json_get_int(const char *json, const char *end, const char *key, int def_val) {
    const char *v = df_json_find_key(json, end, key);
    if (!v || v >= end) return def_val;
    char *ep = NULL;
    long val = strtol(v, &ep, 10);
    return (ep && ep > v) ? (int)val : def_val;
}

static double df_json_get_double(const char *json, const char *end, const char *key, double def_val) {
    const char *v = df_json_find_key(json, end, key);
    if (!v || v >= end) return def_val;
    char *ep = NULL;
    double val = strtod(v, &ep);
    return (ep && ep > v) ? val : def_val;
}

static int df_json_get_bool(const char *json, const char *end, const char *key, int def_val) {
    const char *v = df_json_find_key(json, end, key);
    if (!v || v >= end) return def_val;
    if (end - v >= 4 && memcmp(v, "true", 4) == 0) return 1;
    if (end - v >= 5 && memcmp(v, "false", 5) == 0) return 0;
    return def_val;
}

static int df_json_get_int_array5(const char *json, const char *end, const char *key, int32_t out5[5]) {
    const char *v = df_json_find_key(json, end, key);
    if (!v || v >= end || *v != '[') return 0;
    v++;
    for (int i = 0; i < 5; i++) {
        while (v < end && (isspace((unsigned char)*v) || *v == ',')) v++;
        char *ep = NULL;
        long val = strtol(v, &ep, 10);
        if (!ep || ep == v) return 0;
        out5[i] = (int32_t)val;
        v = ep;
    }
    while (v < end && isspace((unsigned char)*v)) v++;
    return (v < end && *v == ']') ? 1 : 0;
}

/* Finds `"<tensor_name>": { ... "dtype": "BF16", "shape": [d0, ...], "data_offsets": [off0, off1] }`
   in the safetensors JSON header and validates exact BF16 byte range & shape. */
static const uint16_t *df_st_bind_bf16(const char *hdr, const char *hdr_end,
                                       const uint8_t *payload, size_t payload_bytes,
                                       const char *name, int ndim, const int64_t *want_dims,
                                       char *err, size_t err_bytes) {
    const char *obj = df_json_find_key(hdr, hdr_end, name);
    if (!obj || obj >= hdr_end || *obj != '{') {
        df_set_err(err, err_bytes, "dflash2 safetensors missing tensor '%s'", name);
        return NULL;
    }
    /* Find matching closing brace of this tensor entry */
    int depth = 0;
    const char *obj_end = obj;
    while (obj_end < hdr_end) {
        if (*obj_end == '{') depth++;
        else if (*obj_end == '}') {
            depth--;
            if (depth == 0) { obj_end++; break; }
        }
        obj_end++;
    }

    const char *dt = df_json_find_key(obj, obj_end, "dtype");
    if (!dt || obj_end - dt < 6 || memcmp(dt, "\"BF16\"", 6) != 0) {
        df_set_err(err, err_bytes, "dflash2 tensor '%s' must have dtype BF16", name);
        return NULL;
    }

    const char *sh = df_json_find_key(obj, obj_end, "shape");
    if (!sh || sh >= obj_end || *sh != '[') {
        df_set_err(err, err_bytes, "dflash2 tensor '%s' missing shape", name);
        return NULL;
    }
    sh++;
    uint64_t numel = 1;
    for (int d = 0; d < ndim; d++) {
        while (sh < obj_end && (isspace((unsigned char)*sh) || *sh == ',')) sh++;
        char *ep = NULL;
        long long got = strtoll(sh, &ep, 10);
        if (!ep || ep == sh || got != (long long)want_dims[d]) {
            df_set_err(err, err_bytes, "dflash2 tensor '%s' dim %d mismatch (got %lld, expected %lld)",
                       name, d, got, (long long)want_dims[d]);
            return NULL;
        }
        numel *= (uint64_t)got;
        sh = ep;
    }
    while (sh < obj_end && isspace((unsigned char)*sh)) sh++;
    if (sh >= obj_end || *sh != ']') {
        df_set_err(err, err_bytes, "dflash2 tensor '%s' rank mismatch (expected %dD)", name, ndim);
        return NULL;
    }

    const char *doff = df_json_find_key(obj, obj_end, "data_offsets");
    if (!doff || doff >= obj_end || *doff != '[') {
        df_set_err(err, err_bytes, "dflash2 tensor '%s' missing data_offsets", name);
        return NULL;
    }
    doff++;
    char *ep0 = NULL, *ep1 = NULL;
    unsigned long long off0 = strtoull(doff, &ep0, 10);
    if (!ep0 || ep0 == doff) {
        df_set_err(err, err_bytes, "dflash2 tensor '%s' invalid offset start", name);
        return NULL;
    }
    const char *p1 = ep0;
    while (p1 < obj_end && (isspace((unsigned char)*p1) || *p1 == ',')) p1++;
    unsigned long long off1 = strtoull(p1, &ep1, 10);
    if (!ep1 || ep1 == p1 || off1 < off0) {
        df_set_err(err, err_bytes, "dflash2 tensor '%s' invalid offset end", name);
        return NULL;
    }

    uint64_t want_bytes = numel * 2ULL;
    if ((uint64_t)(off1 - off0) != want_bytes || off1 > payload_bytes || (off0 & 1ULL) != 0ULL) {
        df_set_err(err, err_bytes, "dflash2 tensor '%s' byte span [%llu, %llu) != %llu or out of bounds",
                   name, off0, off1, (unsigned long long)want_bytes);
        return NULL;
    }
    return (const uint16_t *)(const void *)(payload + (size_t)off0);
}

void qwen4_dflash_close(Qwen4DFlashCheckpoint *ck) {
    if (!ck) return;
    if (ck->mapped_base) {
#ifndef _WIN32
        if (ck->used_mmap) {
            munmap(ck->mapped_base, ck->mapped_bytes);
        } else {
            free(ck->mapped_base);
        }
#else
        free(ck->mapped_base);
#endif
    }
    memset(ck, 0, sizeof(*ck));
}

int qwen4_dflash_open(const char *dir_or_file, int trunk_layers, int vocab_size,
                      Qwen4DFlashCheckpoint *out, char *err, size_t err_bytes) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!dir_or_file || !dir_or_file[0]) {
        df_set_err(err, err_bytes, "empty dflash2 directory path");
        return -1;
    }

    char dir[1024];
    if (!qwen4_dflash_resolve_dir(NULL, dir_or_file, 0, dir, sizeof(dir))) {
        df_set_err(err, err_bytes, "invalid dflash2 path '%s'", dir_or_file);
        return -1;
    }
    snprintf(out->dir_path, sizeof(out->dir_path), "%s", dir);

    char cfg_path[1152], st_path[1152];
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", dir);
    snprintf(st_path, sizeof(st_path), "%s/model.safetensors", dir);

    FILE *fc = fopen(cfg_path, "rb");
    if (!fc) {
        df_set_err(err, err_bytes, "cannot open '%s'", cfg_path);
        return -1;
    }
    if (fseek(fc, 0, SEEK_END) != 0) { fclose(fc); df_set_err(err, err_bytes, "fseek failed on '%s'", cfg_path); return -1; }
    long cfg_len = ftell(fc);
    if (cfg_len <= 0 || cfg_len > (1 << 20)) { fclose(fc); df_set_err(err, err_bytes, "invalid config.json size %ld", cfg_len); return -1; }
    rewind(fc);
    char *cfg_buf = (char *)malloc((size_t)cfg_len + 1);
    if (!cfg_buf || fread(cfg_buf, 1, (size_t)cfg_len, fc) != (size_t)cfg_len) {
        free(cfg_buf);
        fclose(fc);
        df_set_err(err, err_bytes, "failed reading '%s'", cfg_path);
        return -1;
    }
    fclose(fc);
    cfg_buf[cfg_len] = '\0';
    const char *cfg_end = cfg_buf + cfg_len;

    out->hidden_size       = df_json_get_int(cfg_buf, cfg_end, "hidden_size", 2048);
    out->num_layers        = df_json_get_int(cfg_buf, cfg_end, "num_hidden_layers", 5);
    out->intermediate_size = df_json_get_int(cfg_buf, cfg_end, "intermediate_size", 6144);
    out->num_q_heads       = df_json_get_int(cfg_buf, cfg_end, "num_attention_heads", 16);
    out->num_kv_heads      = df_json_get_int(cfg_buf, cfg_end, "num_key_value_heads", 2);
    out->head_dim          = df_json_get_int(cfg_buf, cfg_end, "head_dim", 128);
    out->sliding_window    = df_json_get_int(cfg_buf, cfg_end, "sliding_window", 2048);
    out->ring_capacity     = QWEN4_DFLASH_RING_CAP;
    out->block_size        = df_json_get_int(cfg_buf, cfg_end, "block_size", 8);
    out->mask_token_id     = df_json_get_int(cfg_buf, cfg_end, "mask_token_id", 248077);
    out->conv_kernel_size  = df_json_get_int(cfg_buf, cfg_end, "conv_kernel_size", 2);
    out->conv_group_size   = df_json_get_int(cfg_buf, cfg_end, "conv_group_size", 16);
    out->selector_rank     = df_json_get_int(cfg_buf, cfg_end, "candidate_selector_rank", 256);
    out->selector_top_k    = df_json_get_int(cfg_buf, cfg_end, "candidate_selector_top_k", 16);
    out->is_causal         = df_json_get_bool(cfg_buf, cfg_end, "is_causal", 1);
    out->rms_norm_eps      = (float)df_json_get_double(cfg_buf, cfg_end, "rms_norm_eps", 1e-6);
    out->rope_theta        = df_json_get_double(cfg_buf, cfg_end, "rope_theta", 10000000.0);

    const int32_t def_taps[5] = { 19, 23, 27, 31, 35 };
    if (!df_json_get_int_array5(cfg_buf, cfg_end, "target_layer_ids", out->target_layer_ids)) {
        memcpy(out->target_layer_ids, def_taps, sizeof(def_taps));
    }
    free(cfg_buf);

    for (int i = 0; i < QWEN4_DFLASH_NUM_TAPS; i++) {
        out->tap_trunk_layers[i] = out->target_layer_ids[i] + 1;
    }

#ifdef QWEN4_HAS_COAX_BUNDLE
    coax_t_Q4DFlashConfig ccfg;
    memset(&ccfg, 0, sizeof(ccfg));
    ccfg.hidden_size       = out->hidden_size;
    ccfg.num_layers        = out->num_layers;
    ccfg.intermediate_size = out->intermediate_size;
    ccfg.num_q_heads       = out->num_q_heads;
    ccfg.num_kv_heads      = out->num_kv_heads;
    ccfg.head_dim          = out->head_dim;
    ccfg.sliding_window    = out->sliding_window;
    ccfg.ring_capacity     = out->ring_capacity;
    ccfg.block_size        = out->block_size;
    ccfg.mask_token_id     = out->mask_token_id;
    ccfg.conv_kernel_size  = out->conv_kernel_size;
    ccfg.conv_group_size   = out->conv_group_size;
    ccfg.selector_rank     = out->selector_rank;
    ccfg.selector_top_k    = out->selector_top_k;
    ccfg.rms_norm_eps      = out->rms_norm_eps;
    ccfg.rope_theta        = out->rope_theta;
    ccfg.rope_neox_style   = 1;
    ccfg.is_causal         = out->is_causal ? 1 : 0;
    for (int i = 0; i < 5; i++) ccfg.target_layer_ids.e[i] = out->target_layer_ids[i];
    uint8_t st_code = q4_dflash_admit_config(ccfg, trunk_layers, vocab_size);
    if (st_code != COAX_Q4DFlashStatus_ok) {
        df_set_err(err, err_bytes, "dflash2 config rejected by #authority q4_dflash_admit_config (code=%u)", (unsigned)st_code);
        return -1;
    }
#endif

    /* Map model.safetensors */
#ifndef _WIN32
    int fd = open(st_path, O_RDONLY);
    if (fd < 0) {
        df_set_err(err, err_bytes, "cannot open '%s'", st_path);
        return -1;
    }
    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size < 16) {
        close(fd);
        df_set_err(err, err_bytes, "invalid safetensors file '%s'", st_path);
        return -1;
    }
    size_t st_size = (size_t)sb.st_size;
    void *map = mmap(NULL, st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) {
        df_set_err(err, err_bytes, "mmap failed on '%s'", st_path);
        return -1;
    }
    out->mapped_base  = (uint8_t *)map;
    out->mapped_bytes = st_size;
    out->used_mmap    = 1;
#else
    FILE *fs = fopen(st_path, "rb");
    if (!fs) {
        df_set_err(err, err_bytes, "cannot open '%s'", st_path);
        return -1;
    }
    _fseeki64(fs, 0, SEEK_END);
    long long sz64 = _ftelli64(fs);
    rewind(fs);
    if (sz64 < 16) { fclose(fs); df_set_err(err, err_bytes, "invalid safetensors '%s'", st_path); return -1; }
    size_t st_size = (size_t)sz64;
    out->mapped_base = (uint8_t *)malloc(st_size);
    if (!out->mapped_base || fread(out->mapped_base, 1, st_size, fs) != st_size) {
        fclose(fs);
        qwen4_dflash_close(out);
        df_set_err(err, err_bytes, "failed reading '%s'", st_path);
        return -1;
    }
    fclose(fs);
    out->mapped_bytes = st_size;
    out->used_mmap    = 0;
#endif

    uint64_t hlen = 0;
    for (int b = 0; b < 8; b++) {
        hlen |= ((uint64_t)out->mapped_base[b]) << (b * 8);
    }
    if (hlen == 0 || hlen > (16ULL << 20) || 8ULL + hlen > (uint64_t)out->mapped_bytes) {
        df_set_err(err, err_bytes, "corrupt safetensors header length %llu in '%s'", (unsigned long long)hlen, st_path);
        qwen4_dflash_close(out);
        return -1;
    }

    const char    *hdr          = (const char *)(out->mapped_base + 8);
    const char    *hdr_end      = hdr + (size_t)hlen;
    const uint8_t *payload      = out->mapped_base + 8 + (size_t)hlen;
    size_t         payload_size = out->mapped_bytes - 8 - (size_t)hlen;

    const int64_t d_fc[2]    = { 2048, 10240 };
    const int64_t d_h1[1]    = { 2048 };
    const int64_t d_hd[1]    = { 128 };
    const int64_t d_qq[2]    = { 2048, 2048 };
    const int64_t d_kv[2]    = { 256, 2048 };
    const int64_t d_bk[3]    = { 2, 2, 2048 };
    const int64_t d_cp[2]    = { 512, 2048 };
    const int64_t d_gu[2]    = { 6144, 2048 };
    const int64_t d_dn[2]    = { 2048, 6144 };
    const int64_t d_sp[2]    = { 256, 2048 };
    const int64_t d_cb[2]    = { (int64_t)vocab_size, 256 };

    #define BIND_DF(dst, tname, nd, dims) do { \
        (dst) = df_st_bind_bf16(hdr, hdr_end, payload, payload_size, (tname), (nd), (dims), err, err_bytes); \
        if (!(dst)) { qwen4_dflash_close(out); return -1; } \
    } while (0)

    BIND_DF(out->fc_weight,          "fc.weight",                                 2, d_fc);
    BIND_DF(out->hidden_norm_weight, "hidden_norm.weight",                        1, d_h1);
    BIND_DF(out->norm_weight,        "norm.weight",                               1, d_h1);
    BIND_DF(out->sel_hidden_proj,    "candidate_selector.hidden_projection.weight", 2, d_sp);
    BIND_DF(out->sel_pred_codebook,  "candidate_selector.predecessor_codebook",   2, d_cb);
    BIND_DF(out->sel_succ_codebook,  "candidate_selector.successor_codebook",     2, d_cb);

    for (int l = 0; l < QWEN4_DFLASH_LAYERS; l++) {
        Qwen4DFlashLayerTensors *L = &out->layers[l];
        char nm[128];
        snprintf(nm, sizeof(nm), "layers.%d.input_layernorm.weight", l);
        BIND_DF(L->input_layernorm, nm, 1, d_h1);
        snprintf(nm, sizeof(nm), "layers.%d.post_attention_layernorm.weight", l);
        BIND_DF(L->post_attention_layernorm, nm, 1, d_h1);
        snprintf(nm, sizeof(nm), "layers.%d.self_attn.q_norm.weight", l);
        BIND_DF(L->q_norm, nm, 1, d_hd);
        snprintf(nm, sizeof(nm), "layers.%d.self_attn.k_norm.weight", l);
        BIND_DF(L->k_norm, nm, 1, d_hd);
        snprintf(nm, sizeof(nm), "layers.%d.self_attn.q_proj.weight", l);
        BIND_DF(L->q_proj, nm, 2, d_qq);
        snprintf(nm, sizeof(nm), "layers.%d.self_attn.k_proj.weight", l);
        BIND_DF(L->k_proj, nm, 2, d_kv);
        snprintf(nm, sizeof(nm), "layers.%d.self_attn.v_proj.weight", l);
        BIND_DF(L->v_proj, nm, 2, d_kv);
        snprintf(nm, sizeof(nm), "layers.%d.self_attn.o_proj.weight", l);
        BIND_DF(L->o_proj, nm, 2, d_qq);
        snprintf(nm, sizeof(nm), "layers.%d.attention_conv.base_kernel", l);
        BIND_DF(L->attn_conv_base_kernel, nm, 3, d_bk);
        snprintf(nm, sizeof(nm), "layers.%d.attention_conv.kernel_projection.weight", l);
        BIND_DF(L->attn_conv_proj, nm, 2, d_cp);
        snprintf(nm, sizeof(nm), "layers.%d.mlp_conv.base_kernel", l);
        BIND_DF(L->mlp_conv_base_kernel, nm, 3, d_bk);
        snprintf(nm, sizeof(nm), "layers.%d.mlp_conv.kernel_projection.weight", l);
        BIND_DF(L->mlp_conv_proj, nm, 2, d_cp);
        snprintf(nm, sizeof(nm), "layers.%d.mlp.gate_proj.weight", l);
        BIND_DF(L->gate_proj, nm, 2, d_gu);
        snprintf(nm, sizeof(nm), "layers.%d.mlp.up_proj.weight", l);
        BIND_DF(L->up_proj, nm, 2, d_gu);
        snprintf(nm, sizeof(nm), "layers.%d.mlp.down_proj.weight", l);
        BIND_DF(L->down_proj, nm, 2, d_dn);
    }

    #undef BIND_DF
    out->loaded = 1;
    return 0;
}

void qwen4_dflash_build_inv_freq(double rope_theta, float out_inv_freq_128[128]) {
    for (int pair = 0; pair < 64; pair++) {
        double inv_d = pow(rope_theta, -2.0 * (double)pair / 128.0);
        float hi = (float)inv_d;
        float lo = (float)(inv_d - (double)hi);
        out_inv_freq_128[pair * 2 + 0] = hi;
        out_inv_freq_128[pair * 2 + 1] = lo;
    }
}

static uint16_t df_f32_to_fp16_rne(float x) {
    uint32_t bits = 0;
    memcpy(&bits, &x, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t e    = (bits >> 23) & 255u;
    uint32_t m    = bits & 0x7fffffu;
    if (e == 255u) return (uint16_t)(sign | 0x7c00u | (m ? 0x200u : 0u));
    if (e >= 143u) return (uint16_t)(sign | 0x7c00u);
    if (e >= 113u) {
        uint32_t h = ((e - 112u) << 10) | (m >> 13);
        uint32_t rest = m & 0x1fffu;
        if (rest > 0x1000u || (rest == 0x1000u && (h & 1u) != 0u)) h++;
        return (uint16_t)(sign | h);
    }
    if (e < 102u) return (uint16_t)sign;
    uint32_t full  = m | 0x800000u;
    uint32_t shift = 126u - e;
    uint32_t h     = full >> shift;
    uint32_t rest  = full & ((1u << shift) - 1u);
    uint32_t half  = 1u << (shift - 1u);
    if (rest > half || (rest == half && (h & 1u) != 0u)) h++;
    return (uint16_t)(sign | h);
}

static float df_fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t fb;
    if (exp == 0) {
        if (mant == 0) {
            fb = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3ffu;
            fb = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        fb = sign | 0x7f800000u | (mant << 13);
    } else {
        fb = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    memcpy(&out, &fb, sizeof(out));
    return out;
}

static uint32_t df_round_s8_u8(float v) {
    int ri = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
    if (ri > 127) ri = 127;
    else if (ri < -127) ri = -127;
    return (uint32_t)(uint8_t)(int8_t)ri;
}

void qwen4_dflash_quantize_output_row_q8s(const Qwen4Tensor *t_output, int row,
                                          uint32_t *out_qs_512, uint16_t *out_ds_64) {
    float row_f32[QWEN4_DFLASH_HIDDEN];
    memset(row_f32, 0, sizeof(row_f32));
    if (t_output && t_output->present && t_output->data && row >= 0 && (uint64_t)row < t_output->dims[1]) {
        uint64_t rb = qwen4_type_row_bytes(t_output->type, QWEN4_DFLASH_HIDDEN);
        const uint8_t *src = (const uint8_t *)t_output->data + (size_t)row * (size_t)rb;
        (void)qwen4_dequant_row_f32(t_output->type, src, row_f32, QWEN4_DFLASH_HIDDEN);
    }
    for (int blk = 0; blk < 64; blk++) {
        const float *b = row_f32 + blk * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float a = fabsf(b[j]);
            if (a > amax) amax = a;
        }
        uint16_t sc_u16 = df_f32_to_fp16_rne(amax * (1.0f / 127.0f));
        out_ds_64[blk] = sc_u16;
        float sc = df_fp16_to_f32(sc_u16);
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        for (int w = 0; w < 8; w++) {
            uint32_t b0 = df_round_s8_u8(b[w * 4 + 0] * inv);
            uint32_t b1 = df_round_s8_u8(b[w * 4 + 1] * inv);
            uint32_t b2 = df_round_s8_u8(b[w * 4 + 2] * inv);
            uint32_t b3 = df_round_s8_u8(b[w * 4 + 3] * inv);
            out_qs_512[blk * 8 + w] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }
}

void qwen4_dflash_dequant_embd_row_bf16(const Qwen4Tensor *t_embd, int row,
                                        uint16_t *out_bf16_2048) {
    float row_f32[QWEN4_DFLASH_HIDDEN];
    memset(row_f32, 0, sizeof(row_f32));
    if (t_embd && t_embd->present && t_embd->data && row >= 0 && (uint64_t)row < t_embd->dims[1]) {
        uint64_t rb = qwen4_type_row_bytes(t_embd->type, QWEN4_DFLASH_HIDDEN);
        const uint8_t *src = (const uint8_t *)t_embd->data + (size_t)row * (size_t)rb;
        (void)qwen4_dequant_row_f32(t_embd->type, src, row_f32, QWEN4_DFLASH_HIDDEN);
    }
    for (int i = 0; i < QWEN4_DFLASH_HIDDEN; i++) {
        out_bf16_2048[i] = q4_df_f32_to_bf16(row_f32[i]);
    }
}
