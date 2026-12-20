/* Shared Multi-Shard Safetensors (`NVFP4`, `fractional_q4` `INT4`, `BF16`, and `PG15A` Surgical LoRA)
 * + Hugging Face `tokenizer.json` (`o200k` / `inkling2`) Loader for Meta Muse Glimmer 1.5 (30B + DFlash-2).
 */
#ifndef PSIONIC_GLIMMER_SAFETENSORS_H
#define PSIONIC_GLIMMER_SAFETENSORS_H

#include <ctype.h>
#include <dirent.h>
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

enum {
    GL_WMODE_GGUF_Q4K = 0,
    GL_WMODE_NVFP4    = 1,
    GL_WMODE_FQ4      = 2,
    GL_WMODE_BF16     = 3
};

enum {
    GL_ST_U8      = 1,
    GL_ST_I8      = 2,
    GL_ST_F8_E4M3 = 3,
    GL_ST_F16     = 4,
    GL_ST_BF16    = 5,
    GL_ST_F32     = 6
};

typedef struct {
    uint8_t *map;
    size_t   file_size;
    size_t   map_size;
    size_t   data_base;
} GlStShard;

typedef struct {
    char        name[160];
    int         shard_idx;
    int         dtype;
    int         ndims;
    int64_t     shape[5];
    uint64_t    off_begin;
    uint64_t    off_end;
} GlStEntry;

typedef struct {
    int        n_shards;
    GlStShard  shards[24];
    int        n_entries;
    int        cap_entries;
    GlStEntry *entries;
    char       dir_path[1024];
} GlStArchive;

static void gl_st_close(GlStArchive *ar) {
    if (!ar) return;
    for (int i = 0; i < ar->n_shards; i++) {
        if (ar->shards[i].map && ar->shards[i].map != MAP_FAILED) {
            munmap(ar->shards[i].map, ar->shards[i].map_size);
        }
        ar->shards[i].map = NULL;
    }
    free(ar->entries);
    memset(ar, 0, sizeof(*ar));
}

static const GlStEntry *gl_st_find(const GlStArchive *ar, const char *name) {
    if (!ar || !name) return NULL;
    for (int i = 0; i < ar->n_entries; i++) {
        if (strcmp(ar->entries[i].name, name) == 0) return &ar->entries[i];
    }
    return NULL;
}

static const uint8_t *gl_st_ptr(const GlStArchive *ar, const GlStEntry *ent, size_t *out_nbytes) {
    if (!ar || !ent || ent->shard_idx < 0 || ent->shard_idx >= ar->n_shards) return NULL;
    const GlStShard *sh = &ar->shards[ent->shard_idx];
    if (ent->off_end < ent->off_begin || sh->data_base + ent->off_end > sh->file_size) return NULL;
    if (out_nbytes) *out_nbytes = (size_t)(ent->off_end - ent->off_begin);
    return sh->map + sh->data_base + ent->off_begin;
}

static const char *gl_json_skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static int gl_json_hex4(const char *p) {
    int v = 0;
    for (int i = 0; i < 4; i++) {
        char c = p[i];
        int h = (c >= '0' && c <= '9') ? (c - '0') :
                (c >= 'a' && c <= 'f') ? (c - 'a' + 10) :
                (c >= 'A' && c <= 'F') ? (c - 'A' + 10) : -1;
        if (h < 0) return -1;
        v = (v << 4) | h;
    }
    return v;
}

static size_t gl_utf8_put(uint32_t cp, char *dst) {
    if (cp <= 0x7Fu) { dst[0] = (char)cp; return 1; }
    if (cp <= 0x7FFu) {
        dst[0] = (char)(0xC0u | (cp >> 6));
        dst[1] = (char)(0x80u | (cp & 0x3Fu));
        return 2;
    }
    if (cp <= 0xFFFFu) {
        dst[0] = (char)(0xE0u | (cp >> 12));
        dst[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        dst[2] = (char)(0x80u | (cp & 0x3Fu));
        return 3;
    }
    dst[0] = (char)(0xF0u | (cp >> 18));
    dst[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
    dst[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
    dst[3] = (char)(0x80u | (cp & 0x3Fu));
    return 4;
}

static const char *gl_json_parse_str(const char *p, const char *end, char *dst, size_t dst_cap, size_t *out_len) {
    p = gl_json_skip_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    p++;
    size_t o = 0;
    while (p < end) {
        char c = *p++;
        if (c == '"') {
            if (dst && dst_cap > 0) dst[o < dst_cap ? o : dst_cap - 1] = '\0';
            if (out_len) *out_len = o;
            return p;
        }
        if (c == '\\') {
            if (p >= end) return NULL;
            char e = *p++;
            char ch = e;
            if (e == 'n') ch = '\n';
            else if (e == 'r') ch = '\r';
            else if (e == 't') ch = '\t';
            else if (e == 'b') ch = '\b';
            else if (e == 'f') ch = '\f';
            else if (e == 'u') {
                if (p + 4 > end) return NULL;
                int cp = gl_json_hex4(p);
                if (cp < 0) return NULL;
                p += 4;
                if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= end && p[0] == '\\' && p[1] == 'u') {
                    int lo = gl_json_hex4(p + 2);
                    if (lo >= 0xDC00 && lo <= 0xDFFF) {
                        p += 6;
                        cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                    }
                }
                char u8[4];
                size_t ul = gl_utf8_put((uint32_t)cp, u8);
                for (size_t k = 0; k < ul; k++) {
                    if (dst && o + 1 < dst_cap) dst[o] = u8[k];
                    o++;
                }
                continue;
            }
            if (dst && o + 1 < dst_cap) dst[o] = ch;
            o++;
        } else {
            if (dst && o + 1 < dst_cap) dst[o] = c;
            o++;
        }
    }
    return NULL;
}

static const char *gl_json_skip_val(const char *p, const char *end) {
    p = gl_json_skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') return gl_json_parse_str(p, end, NULL, 0, NULL);
    if (*p == '{' || *p == '[') {
        char open_c = *p, close_c = (*p == '{') ? '}' : ']';
        int depth = 1;
        p++;
        while (p < end && depth > 0) {
            if (*p == '"') {
                p = gl_json_parse_str(p, end, NULL, 0, NULL);
                if (!p) return NULL;
                continue;
            }
            if (*p == open_c) depth++;
            else if (*p == close_c) depth--;
            p++;
        }
        return (depth == 0) ? p : NULL;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') p++;
    return p;
}

static int gl_st_parse_dtype(const char *s) {
    if (!strcmp(s, "U8")) return GL_ST_U8;
    if (!strcmp(s, "I8")) return GL_ST_I8;
    if (!strcmp(s, "F8_E4M3")) return GL_ST_F8_E4M3;
    if (!strcmp(s, "F16")) return GL_ST_F16;
    if (!strcmp(s, "BF16")) return GL_ST_BF16;
    if (!strcmp(s, "F32")) return GL_ST_F32;
    return 0;
}

static int gl_st_open_shard(GlStArchive *ar, const char *path, char *err, size_t err_cap) {
    if (ar->n_shards >= 24) {
        if (err) snprintf(err, err_cap, "too many safetensors shards");
        return -1;
    }
    int sidx = ar->n_shards;
    GlStShard *sh = &ar->shards[sidx];
    if (gl_map_file(path, &sh->map, &sh->file_size, &sh->map_size, err, err_cap) != 0) return -1;
    if (sh->file_size < 16) {
        if (err) snprintf(err, err_cap, "safetensors header too small in %s", path);
        return -1;
    }
    uint64_t hlen = 0;
    memcpy(&hlen, sh->map, 8);
    if (hlen > sh->file_size - 8 || hlen > (64ull << 20)) {
        if (err) snprintf(err, err_cap, "invalid safetensors header length in %s", path);
        return -1;
    }
    sh->data_base = (size_t)(8ull + hlen);
    ar->n_shards++;

    const char *p = (const char *)(sh->map + 8);
    const char *end = p + hlen;
    p = gl_json_skip_ws(p, end);
    if (p >= end || *p != '{') return -1;
    p++;
    for (;;) {
        p = gl_json_skip_ws(p, end);
        if (p >= end) return -1;
        if (*p == '}') break;
        char tname[160];
        p = gl_json_parse_str(p, end, tname, sizeof(tname), NULL);
        if (!p) return -1;
        p = gl_json_skip_ws(p, end);
        if (p >= end || *p != ':') return -1;
        p = gl_json_skip_ws(p + 1, end);
        if (strcmp(tname, "__metadata__") == 0) {
            p = gl_json_skip_val(p, end);
            if (!p) return -1;
        } else {
            if (p >= end || *p != '{') return -1;
            p++;
            GlStEntry ent;
            memset(&ent, 0, sizeof(ent));
            snprintf(ent.name, sizeof(ent.name), "%s", tname);
            ent.shard_idx = sidx;
            while (p < end) {
                p = gl_json_skip_ws(p, end);
                if (p < end && *p == '}') { p++; break; }
                char fk[64];
                p = gl_json_parse_str(p, end, fk, sizeof(fk), NULL);
                if (!p) return -1;
                p = gl_json_skip_ws(p, end);
                if (p >= end || *p != ':') return -1;
                p = gl_json_skip_ws(p + 1, end);
                if (!strcmp(fk, "dtype")) {
                    char dt[32];
                    p = gl_json_parse_str(p, end, dt, sizeof(dt), NULL);
                    if (!p) return -1;
                    ent.dtype = gl_st_parse_dtype(dt);
                } else if (!strcmp(fk, "shape")) {
                    if (p >= end || *p != '[') return -1;
                    p++;
                    ent.ndims = 0;
                    for (;;) {
                        p = gl_json_skip_ws(p, end);
                        if (p < end && *p == ']') { p++; break; }
                        char *ep = NULL;
                        long long dv = strtoll(p, &ep, 10);
                        if (!ep || ep == p) return -1;
                        if (ent.ndims < 5) ent.shape[ent.ndims++] = (int64_t)dv;
                        p = gl_json_skip_ws(ep, end);
                        if (p < end && *p == ',') p++;
                    }
                } else if (!strcmp(fk, "data_offsets")) {
                    if (p >= end || *p != '[') return -1;
                    p = gl_json_skip_ws(p + 1, end);
                    char *ep = NULL;
                    ent.off_begin = strtoull(p, &ep, 10);
                    if (!ep) return -1;
                    p = gl_json_skip_ws(ep, end);
                    if (p >= end || *p != ',') return -1;
                    p = gl_json_skip_ws(p + 1, end);
                    ent.off_end = strtoull(p, &ep, 10);
                    if (!ep) return -1;
                    p = gl_json_skip_ws(ep, end);
                    if (p >= end || *p != ']') return -1;
                    p++;
                } else {
                    p = gl_json_skip_val(p, end);
                    if (!p) return -1;
                }
                p = gl_json_skip_ws(p, end);
                if (p < end && *p == ',') p++;
            }
            if (ar->n_entries == ar->cap_entries) {
                int ncap = ar->cap_entries ? ar->cap_entries * 2 : 1024;
                GlStEntry *ne = (GlStEntry *)realloc(ar->entries, (size_t)ncap * sizeof(GlStEntry));
                if (!ne) return -1;
                ar->entries = ne;
                ar->cap_entries = ncap;
            }
            ar->entries[ar->n_entries++] = ent;
        }
        p = gl_json_skip_ws(p, end);
        if (p < end && *p == ',') p++;
    }
    return 0;
}

static int gl_is_safetensors_path(const char *path) {
    if (!path || !path[0]) return 0;
    size_t l = strlen(path);
    if (l > 12 && strcmp(path + l - 12, ".safetensors") == 0) return 1;
    struct stat st;
    if (stat(path, &st) == 0 && S_ISDIR(st.st_mode)) {
        char p1[1200], p2[1200];
        snprintf(p1, sizeof(p1), "%s/model.safetensors.index.json", path);
        snprintf(p2, sizeof(p2), "%s/model.safetensors", path);
        if (stat(p1, &st) == 0 || stat(p2, &st) == 0) return 1;
    }
    return 0;
}

static int gl_st_open_path(GlStArchive *ar, const char *path, char *err, size_t err_cap) {
    memset(ar, 0, sizeof(*ar));
    struct stat st;
    if (stat(path, &st) != 0) {
        if (err) snprintf(err, err_cap, "stat %s: %s", path, strerror(errno));
        return -1;
    }
    if (S_ISREG(st.st_mode)) {
        const char *sl = strrchr(path, '/');
        if (sl) {
            size_t dl = (size_t)(sl - path);
            if (dl >= sizeof(ar->dir_path)) dl = sizeof(ar->dir_path) - 1;
            memcpy(ar->dir_path, path, dl);
            ar->dir_path[dl] = '\0';
        } else {
            snprintf(ar->dir_path, sizeof(ar->dir_path), ".");
        }
        return gl_st_open_shard(ar, path, err, err_cap);
    }
    snprintf(ar->dir_path, sizeof(ar->dir_path), "%s", path);
    char single_p[1200];
    snprintf(single_p, sizeof(single_p), "%s/model.safetensors", path);
    if (stat(single_p, &st) == 0 && S_ISREG(st.st_mode)) {
        return gl_st_open_shard(ar, single_p, err, err_cap);
    }
    for (int total = 1; total <= 24; total++) {
        char probe[1200];
        snprintf(probe, sizeof(probe), "%s/model-00001-of-%05d.safetensors", path, total);
        if (stat(probe, &st) == 0 && S_ISREG(st.st_mode)) {
            for (int idx = 1; idx <= total; idx++) {
                snprintf(probe, sizeof(probe), "%s/model-%05d-of-%05d.safetensors", path, idx, total);
                if (gl_st_open_shard(ar, probe, err, err_cap) != 0) {
                    gl_st_close(ar);
                    return -1;
                }
            }
            return 0;
        }
    }
    char lora_p[1200];
    snprintf(lora_p, sizeof(lora_p), "%s/adapter_model.safetensors", path);
    if (stat(lora_p, &st) == 0 && S_ISREG(st.st_mode)) {
        return gl_st_open_shard(ar, lora_p, err, err_cap);
    }
    if (err) snprintf(err, err_cap, "no safetensors shards found in %s", path);
    return -1;
}

static int gl_st_detect_wmode(const GlStArchive *ar) {
    if (gl_st_find(ar, "model.language_model.layers.0.mlp.gate_proj.weight_scale_2") ||
        gl_st_find(ar, "layers.0.mlp.gate_proj.weight_scale_2")) {
        return GL_WMODE_NVFP4;
    }
    if (gl_st_find(ar, "model.language_model.layers.0.mlp.gate_proj.weight_packed") ||
        gl_st_find(ar, "layers.0.mlp.gate_proj.weight_packed")) {
        return GL_WMODE_FQ4;
    }
    return GL_WMODE_BF16;
}

/* Unpermute HF half-split `(n_heads, 2, head_dim/2, row_bytes)` -> GGUF NORM `(n_heads, head_dim/2, 2, row_bytes)`. */
static void gl_unpermute_qk_rows(void *dst, const void *src, int n_heads, int head_dim, size_t row_bytes) {
    const uint8_t *s = (const uint8_t *)src;
    uint8_t *d = (uint8_t *)dst;
    int half = head_dim / 2;
    for (int h = 0; h < n_heads; h++) {
        for (int r = 0; r < half; r++) {
            for (int c = 0; c < 2; c++) {
                int src_row = h * head_dim + c * half + r;
                int dst_row = h * head_dim + r * 2 + c;
                memcpy(d + (size_t)dst_row * row_bytes, s + (size_t)src_row * row_bytes, row_bytes);
            }
        }
    }
}

/* Streaming Hugging Face `tokenizer.json` (`o200k` / `inkling2`) loader into `GlTokenizer`. */
static int gl_load_hf_tokenizer_json(GlTokenizer *tok, const char *json_path, char *err, size_t err_cap) {
    uint8_t *jmap = NULL;
    size_t fsz = 0, msz = 0;
    if (gl_map_file(json_path, &jmap, &fsz, &msz, err, err_cap) != 0) return -1;
    const char *base = (const char *)jmap;
    const char *end  = base + fsz;

    const int64_t max_vocab = 202048;
    tok->n_tokens = max_vocab;
    tok->tokens = (GlVocabTok *)calloc((size_t)max_vocab, sizeof(GlVocabTok));
    size_t cap = 1;
    while (cap < (size_t)max_vocab * 2u) cap <<= 1;
    tok->tok_cap = cap;
    tok->tok_map = (GlTokHashEntry *)calloc(cap, sizeof(GlTokHashEntry));
    if (!tok->tokens || !tok->tok_map) {
        munmap(jmap, msz);
        return -1;
    }
    gl_init_gpt2_byte_maps(tok);
    size_t mask = cap - 1;
    char *sbuf = (char *)malloc(8192);
    if (!sbuf) { munmap(jmap, msz); return -1; }

    /* 1. Parse `"added_tokens": [ { "id": ..., "content": "...", "special": true/false }, ... ]` */
    const char *at_pos = strstr(base, "\"added_tokens\"");
    if (at_pos) {
        const char *p = strchr(at_pos + 14, '[');
        if (p) {
            p++;
            while (p < end) {
                p = gl_json_skip_ws(p, end);
                if (p >= end || *p == ']') break;
                if (*p != '{') { p++; continue; }
                p++;
                int64_t tid = -1;
                int is_spec = 0;
                sbuf[0] = '\0';
                size_t slen = 0;
                while (p < end) {
                    p = gl_json_skip_ws(p, end);
                    if (p < end && *p == '}') { p++; break; }
                    char k[64];
                    p = gl_json_parse_str(p, end, k, sizeof(k), NULL);
                    if (!p) break;
                    p = gl_json_skip_ws(p, end);
                    if (p >= end || *p != ':') break;
                    p = gl_json_skip_ws(p + 1, end);
                    if (!strcmp(k, "id")) {
                        char *ep = NULL;
                        tid = strtoll(p, &ep, 10);
                        p = ep ? ep : p + 1;
                    } else if (!strcmp(k, "content")) {
                        p = gl_json_parse_str(p, end, sbuf, 8192, &slen);
                        if (!p) break;
                    } else if (!strcmp(k, "special")) {
                        if (p + 4 <= end && memcmp(p, "true", 4) == 0) { is_spec = 1; p += 4; }
                        else if (p + 5 <= end && memcmp(p, "false", 5) == 0) { is_spec = 0; p += 5; }
                        else p = gl_json_skip_val(p, end);
                    } else {
                        p = gl_json_skip_val(p, end);
                        if (!p) break;
                    }
                    p = gl_json_skip_ws(p, end);
                    if (p < end && *p == ',') p++;
                }
                if (tid >= 0 && tid < max_vocab && slen < 8192) {
                    free(tok->tokens[tid].text);
                    char *cp = (char *)malloc(slen + 1);
                    memcpy(cp, sbuf, slen); cp[slen] = '\0';
                    tok->tokens[tid].text = cp;
                    tok->tokens[tid].len = (uint32_t)slen;
                    tok->tokens[tid].type = is_spec ? 3 : 1;
                }
                p = gl_json_skip_ws(p, end);
                if (p < end && *p == ',') p++;
            }
        }
    }

    /* 2. Parse `"model": { ... "vocab": { "tok": id, ... }, "merges": [ ... ] }` */
    const char *mod_pos = strstr(base, "\"model\"");
    const char *voc_pos = mod_pos ? strstr(mod_pos, "\"vocab\"") : strstr(base, "\"vocab\"");
    if (!voc_pos) {
        free(sbuf);
        munmap(jmap, msz);
        if (err) snprintf(err, err_cap, "missing vocab in %s", json_path);
        return -1;
    }
    const char *vp = strchr(voc_pos + 7, '{');
    if (!vp) { free(sbuf); munmap(jmap, msz); return -1; }
    vp++;
    while (vp < end) {
        vp = gl_json_skip_ws(vp, end);
        if (vp >= end || *vp == '}') { if (vp < end) vp++; break; }
        size_t slen = 0;
        vp = gl_json_parse_str(vp, end, sbuf, 8192, &slen);
        if (!vp) break;
        vp = gl_json_skip_ws(vp, end);
        if (vp >= end || *vp != ':') break;
        vp = gl_json_skip_ws(vp + 1, end);
        char *ep = NULL;
        long long tid = strtoll(vp, &ep, 10);
        if (!ep) break;
        vp = gl_json_skip_ws(ep, end);
        if (vp < end && *vp == ',') vp++;
        if (tid >= 0 && tid < max_vocab && slen < 8192 && !tok->tokens[tid].text) {
            char *cp = (char *)malloc(slen + 1);
            memcpy(cp, sbuf, slen); cp[slen] = '\0';
            tok->tokens[tid].text = cp;
            tok->tokens[tid].len = (uint32_t)slen;
            tok->tokens[tid].type = 1;
        }
    }

    /* Populate empty slots + hash table + sorted special_ids */
    int64_t nspec = 0;
    for (int64_t j = 0; j < max_vocab; j++) {
        if (!tok->tokens[j].text) {
            char *z = (char *)calloc(1, 1);
            tok->tokens[j].text = z;
            tok->tokens[j].len = 0;
            tok->tokens[j].type = 3;
        } else {
            uint64_t h = gl_fnv1a(tok->tokens[j].text, tok->tokens[j].len);
            size_t idx = (size_t)h & mask;
            while (tok->tok_map[idx].hash != 0) idx = (idx + 1) & mask;
            tok->tok_map[idx].hash = h;
            tok->tok_map[idx].id = (int32_t)j;
            if (tok->tokens[j].type == 3 && tok->tokens[j].len > 0) nspec++;
        }
    }
    tok->special_ids = (int32_t *)malloc((size_t)(nspec + 1) * sizeof(int32_t));
    tok->n_special = 0;
    for (int64_t j = 0; j < max_vocab; j++) {
        if (tok->tokens[j].type == 3 && tok->tokens[j].len > 0) {
            tok->special_ids[tok->n_special++] = (int32_t)j;
        }
    }
    for (int64_t a = 0; a < tok->n_special; a++) {
        for (int64_t b = a + 1; b < tok->n_special; b++) {
            if (tok->tokens[tok->special_ids[b]].len > tok->tokens[tok->special_ids[a]].len) {
                int32_t tmp = tok->special_ids[a];
                tok->special_ids[a] = tok->special_ids[b];
                tok->special_ids[b] = tmp;
            }
        }
    }

    /* 3. Parse `"merges": [ ["a", "b"] | "a b", ... ]` */
    const char *mrg_pos = strstr(vp, "\"merges\"");
    if (mrg_pos) {
        const char *mp = strchr(mrg_pos + 8, '[');
        if (mp) {
            size_t mcap = 1u << 20; /* 1,048,576 slots (> 2 * 400K merges) */
            tok->merge_cap = mcap;
            tok->merge_map = (GlMergeEntry *)calloc(mcap, sizeof(GlMergeEntry));
            size_t mmask = mcap - 1;
            char *s2 = (char *)malloc(4096);
            char *joined = (char *)malloc(8192);
            mp++;
            int32_t rank = 0;
            while (mp < end && tok->merge_map && s2 && joined) {
                mp = gl_json_skip_ws(mp, end);
                if (mp >= end || *mp == ']') break;
                size_t l1 = 0, l2 = 0;
                const char *p1 = sbuf, *p2 = s2;
                if (*mp == '[') {
                    mp = gl_json_parse_str(mp + 1, end, sbuf, 4096, &l1);
                    if (!mp) break;
                    mp = gl_json_skip_ws(mp, end);
                    if (mp >= end || *mp != ',') break;
                    mp = gl_json_parse_str(mp + 1, end, s2, 4096, &l2);
                    if (!mp) break;
                    mp = gl_json_skip_ws(mp, end);
                    if (mp < end && *mp == ']') mp++;
                } else if (*mp == '"') {
                    size_t sl = 0;
                    mp = gl_json_parse_str(mp, end, sbuf, 8192, &sl);
                    if (!mp) break;
                    const char *sp = (const char *)memchr(sbuf, ' ', sl);
                    if (!sp) { rank++; goto next_m; }
                    l1 = (size_t)(sp - sbuf);
                    l2 = sl - l1 - 1;
                    p2 = sp + 1;
                } else {
                    break;
                }
                if (l1 + l2 < 8192) {
                    int id1 = gl_tok_lookup(tok, p1, l1);
                    int id2 = gl_tok_lookup(tok, p2, l2);
                    if (id1 >= 0 && id2 >= 0) {
                        memcpy(joined, p1, l1);
                        memcpy(joined + l1, p2, l2);
                        int mid = gl_tok_lookup(tok, joined, l1 + l2);
                        if (mid >= 0) {
                            uint64_t k = gl_pair_key(id1, id2) + 1;
                            uint64_t h = (k ^ (k >> 30)) * 0xbf58476d1ce4e5b9ull;
                            h = (h ^ (h >> 27)) * 0x94d049bb133111ebull;
                            size_t idx = (size_t)h & mmask;
                            while (tok->merge_map[idx].key != 0 && tok->merge_map[idx].key != k) idx = (idx + 1) & mmask;
                            if (tok->merge_map[idx].key == 0) {
                                tok->merge_map[idx].key = k;
                                tok->merge_map[idx].rank = rank;
                                tok->merge_map[idx].merged_id = mid;
                            }
                        }
                    }
                }
                rank++;
            next_m:
                mp = gl_json_skip_ws(mp, end);
                if (mp < end && *mp == ',') mp++;
            }
            free(s2);
            free(joined);
        }
    }

    free(sbuf);
    munmap(jmap, msz);
    return 0;
}

static inline float gl_st_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t gl_st_f32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)(u >> 16);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static inline float gl_st_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e    = (h >> 10) & 31u;
    uint32_t m    = h & 0x03ffu;
    uint32_t bits;
    if (e == 0u) {
        if (m == 0u) bits = sign;
        else { float v = (float)m * (1.0f / 16777216.0f); memcpy(&bits, &v, 4); bits |= sign; }
    } else if (e == 31u) {
        bits = sign | 0x7f800000u | (m << 13);
    } else {
        bits = sign | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static inline uint16_t gl_st_f32_to_f16(float x) {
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

static int gl_st_read_scalar_f32(const GlStArchive *ar, const char *name, float *out) {
    const GlStEntry *e = gl_st_find(ar, name);
    if (!e) return -1;
    size_t nb = 0;
    const uint8_t *p = gl_st_ptr(ar, e, &nb);
    if (!p) return -1;
    if (e->dtype == GL_ST_F32 && nb >= 4) { memcpy(out, p, 4); return 0; }
    if (e->dtype == GL_ST_BF16 && nb >= 2) { uint16_t u; memcpy(&u, p, 2); *out = gl_st_bf16_to_f32(u); return 0; }
    if (e->dtype == GL_ST_F16 && nb >= 2) { uint16_t u; memcpy(&u, p, 2); *out = gl_st_f16_to_f32(u); return 0; }
    return -1;
}

static int gl_st_copy_vec_f32(const GlStArchive *ar, const char *name, float *dst, int n, float add_bias) {
    const GlStEntry *e = gl_st_find(ar, name);
    if (!e || e->ndims < 1 || e->shape[0] != n) return -1;
    size_t nb = 0;
    const uint8_t *p = gl_st_ptr(ar, e, &nb);
    if (!p) return -1;
    if (e->dtype == GL_ST_BF16 && nb >= (size_t)n * 2u) {
        const uint16_t *u = (const uint16_t *)p;
        for (int i = 0; i < n; i++) dst[i] = gl_st_bf16_to_f32(u[i]) + add_bias;
        return 0;
    }
    if (e->dtype == GL_ST_F32 && nb >= (size_t)n * 4u) {
        const float *f = (const float *)p;
        for (int i = 0; i < n; i++) dst[i] = f[i] + add_bias;
        return 0;
    }
    if (e->dtype == GL_ST_F16 && nb >= (size_t)n * 2u) {
        const uint16_t *u = (const uint16_t *)p;
        for (int i = 0; i < n; i++) dst[i] = gl_st_f16_to_f32(u[i]) + add_bias;
        return 0;
    }
    return -1;
}

/* Quantize one `256`-element `BF16` row into one `144`-byte `Q4_K` superblock (`8` x `32` sub-blocks). */
static inline void gl_st_bf16_row_to_q4k_256(const uint16_t *src_bf16, uint8_t *wb) {
    float x[256];
    for (int i = 0; i < 256; i++) x[i] = gl_st_bf16_to_f32(src_bf16[i]);
    float min_v[8], d_sub[8];
    float max_d = 0.0f, max_m = 0.0f;
    for (int is = 0; is < 8; is++) {
        const float *xb = x + is * 32;
        float lo = xb[0], hi = xb[0];
        for (int l = 1; l < 32; l++) {
            if (xb[l] < lo) lo = xb[l];
            if (xb[l] > hi) hi = xb[l];
        }
        float mv = (lo < 0.0f) ? -lo : 0.0f;
        float span = (hi + mv) > 0.0f ? (hi + mv) : 0.0f;
        float ds = span * (1.0f / 15.0f);
        min_v[is] = mv;
        d_sub[is] = ds;
        if (ds > max_d) max_d = ds;
        if (mv > max_m) max_m = mv;
    }
    uint16_t d_h    = gl_st_f32_to_f16(max_d * (1.0f / 63.0f));
    uint16_t dmin_h = gl_st_f32_to_f16(max_m * (1.0f / 63.0f));
    memcpy(wb,     &d_h,    2);
    memcpy(wb + 2, &dmin_h, 2);
    float d    = gl_st_f16_to_f32(d_h);
    float dmin = gl_st_f16_to_f32(dmin_h);
    uint8_t sc[8], mn[8];
    for (int is = 0; is < 8; is++) {
        int si = (d    > 0.0f) ? (int)lroundf(d_sub[is] / d)    : 0;
        int mi = (dmin > 0.0f) ? (int)lroundf(min_v[is] / dmin) : 0;
        if (si < 0) si = 0; else if (si > 63) si = 63;
        if (mi < 0) mi = 0; else if (mi > 63) mi = 63;
        sc[is] = (uint8_t)si;
        mn[is] = (uint8_t)mi;
    }
    for (int j = 0; j < 4; j++) {
        wb[4  + j] = (uint8_t)((sc[j] & 63u) | ((sc[4 + j] >> 4u) << 6u));
        wb[8  + j] = (uint8_t)((mn[j] & 63u) | ((mn[4 + j] >> 4u) << 6u));
        wb[12 + j] = (uint8_t)((sc[4 + j] & 15u) | ((mn[4 + j] & 15u) << 4u));
    }
    for (int g = 0; g < 4; g++) {
        int i0 = g * 2, i1 = g * 2 + 1;
        float dl0 = d * (float)sc[i0], ml0 = dmin * (float)mn[i0];
        float dl1 = d * (float)sc[i1], ml1 = dmin * (float)mn[i1];
        float inv0 = (dl0 > 0.0f) ? (1.0f / dl0) : 0.0f;
        float inv1 = (dl1 > 0.0f) ? (1.0f / dl1) : 0.0f;
        for (int l = 0; l < 32; l++) {
            int q0 = (int)lroundf((x[i0 * 32 + l] + ml0) * inv0);
            int q1 = (int)lroundf((x[i1 * 32 + l] + ml1) * inv1);
            if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
            wb[16 + g * 32 + l] = (uint8_t)(q0 | (q1 << 4));
        }
    }
}

/* ---- Surgical LoRA (`PG15A`) PEFT Safetensors Loader ---- */
enum {
    GL_LORA_Q = 0,
    GL_LORA_K = 1,
    GL_LORA_V = 2,
    GL_LORA_O = 3,
    GL_LORA_GATE = 4,
    GL_LORA_UP   = 5,
    GL_LORA_DOWN = 6,
    GL_LORA_TARGETS = 7
};

typedef struct {
    int      present;
    int      rank;
    int      rows;
    int      cols;
    float    scale;
    uint64_t a_off; /* byte offset into packed BF16 LoRA buffer: `[rank, cols]` */
    uint64_t b_off; /* byte offset into packed BF16 LoRA buffer: `[rows, rank]` (Q/K unpermuted!) */
} GlLoraSlot;

typedef struct {
    int        ready;
    int        max_rank;
    float      default_scale;
    size_t     total_bytes;
    uint8_t   *host_bf16;
    int        layer_has_qkv[64];
    int        layer_has_o[64];
    int        layer_has_ffn13[64];
    int        layer_has_down[64];
    GlLoraSlot slots[64][GL_LORA_TARGETS];
} GlLoraHostPack;

static void gl_lora_host_free(GlLoraHostPack *lp) {
    if (!lp) return;
    free(lp->host_bf16);
    memset(lp, 0, sizeof(*lp));
}

static void gl_lora_parse_adapter_cfg(const char *dir_path, float *out_scale) {
    char p[1200];
    snprintf(p, sizeof(p), "%s/adapter_config.json", dir_path);
    size_t len = 0;
    uint8_t *map = NULL;
    size_t msz = 0;
    if (gl_map_file(p, &map, &len, &msz, NULL, 0) != 0) return;
    const char *s = (const char *)map;
    double r_val = 0.0, alpha_val = 0.0;
    const char *pr = strstr(s, "\"r\"");
    while (pr) {
        const char *col = strchr(pr + 3, ':');
        if (col && (size_t)(col - pr) < 12) { r_val = strtod(col + 1, NULL); break; }
        pr = strstr(pr + 3, "\"r\"");
    }
    const char *pa = strstr(s, "\"lora_alpha\"");
    if (pa) {
        const char *col = strchr(pa + 12, ':');
        if (col) alpha_val = strtod(col + 1, NULL);
    }
    munmap(map, msz);
    if (r_val > 0.0 && alpha_val > 0.0) {
        *out_scale = (float)(alpha_val / r_val);
    }
}

static void gl_st_to_bf16_elems(const GlStArchive *ar, const GlStEntry *e, uint16_t *dst, size_t n_elems) {
    const uint8_t *p = gl_st_ptr(ar, e, NULL);
    if (!p) { memset(dst, 0, n_elems * 2u); return; }
    if (e->dtype == GL_ST_BF16) {
        memcpy(dst, p, n_elems * 2u);
    } else if (e->dtype == GL_ST_F32) {
        const float *f = (const float *)p;
        for (size_t i = 0; i < n_elems; i++) dst[i] = gl_st_f32_to_bf16(f[i]);
    } else if (e->dtype == GL_ST_F16) {
        const uint16_t *h = (const uint16_t *)p;
        for (size_t i = 0; i < n_elems; i++) dst[i] = gl_st_f32_to_bf16(gl_st_f16_to_f32(h[i]));
    } else {
        memset(dst, 0, n_elems * 2u);
    }
}

static int gl_lora_load_host(GlLoraHostPack *lp, const char *lora_path,
                             int n_layers, int n_heads, int n_kv_heads,
                             char *err, size_t err_cap) {
    memset(lp, 0, sizeof(*lp));
    GlStArchive ar;
    if (gl_st_open_path(&ar, lora_path, err, err_cap) != 0) return -1;

    float scale = 1.0f;
    gl_lora_parse_adapter_cfg(ar.dir_path, &scale);
    (void)gl_st_read_scalar_f32(&ar, "lora_scale", &scale);
    lp->default_scale = scale;

    static const char *const k_tpaths[GL_LORA_TARGETS] = {
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"
    };
    static const char *const k_prefixes[4] = {
        "base_model.model.model.language_model.layers",
        "base_model.model.layers",
        "model.language_model.layers",
        "layers"
    };

    uint64_t cur_off = 0;
    int found = 0;
    for (int il = 0; il < n_layers && il < 64; il++) {
        for (int ti = 0; ti < GL_LORA_TARGETS; ti++) {
            const GlStEntry *ea = NULL, *eb = NULL;
            for (int pi = 0; pi < 4; pi++) {
                char ka[160], kb[160];
                snprintf(ka, sizeof(ka), "%s.%d.%s.lora_A.weight", k_prefixes[pi], il, k_tpaths[ti]);
                snprintf(kb, sizeof(kb), "%s.%d.%s.lora_B.weight", k_prefixes[pi], il, k_tpaths[ti]);
                ea = gl_st_find(&ar, ka);
                eb = gl_st_find(&ar, kb);
                if (ea && eb) break;
            }
            if (!ea || !eb) continue;
            if (ea->ndims != 2 || eb->ndims != 2 || ea->shape[0] != eb->shape[1] ||
                ea->shape[0] <= 0 || ea->shape[0] > 64 || (ea->shape[0] & 1) != 0) {
                gl_st_close(&ar);
                if (err) snprintf(err, err_cap, "invalid LoRA rank/shape at layer %d (%s)", il, k_tpaths[ti]);
                return -1;
            }
            int rank = (int)ea->shape[0];
            int cols = (int)ea->shape[1];
            int rows = (int)eb->shape[0];
            uint64_t pad_rank_rows = ((uint64_t)rank + 31ull) & ~31ull; /* pad `A` rows to 32 for BF16 MMA */
            cur_off = (cur_off + 63ull) & ~63ull;
            uint64_t a_off = cur_off;
            cur_off += pad_rank_rows * (uint64_t)cols * 2ull;
            cur_off = (cur_off + 63ull) & ~63ull;
            uint64_t b_off = cur_off;
            cur_off += (uint64_t)rows * (uint64_t)rank * 2ull;

            GlLoraSlot *sl = &lp->slots[il][ti];
            sl->present = 1;
            sl->rank = rank;
            sl->rows = rows;
            sl->cols = cols;
            sl->scale = scale;
            sl->a_off = a_off;
            sl->b_off = b_off;
            if (rank > lp->max_rank) lp->max_rank = rank;
            if (ti <= GL_LORA_V) lp->layer_has_qkv[il] = 1;
            else if (ti == GL_LORA_O) lp->layer_has_o[il] = 1;
            else if (ti == GL_LORA_GATE || ti == GL_LORA_UP) lp->layer_has_ffn13[il] = 1;
            else if (ti == GL_LORA_DOWN) lp->layer_has_down[il] = 1;
            found++;
        }
    }

    if (found == 0) {
        gl_st_close(&ar);
        if (err) snprintf(err, err_cap, "no matching Muse Glimmer LoRA tensors found in %s", lora_path);
        return -1;
    }

    size_t tot = (size_t)((cur_off + 4095ull) & ~4095ull);
    lp->host_bf16 = (uint8_t *)calloc(1, tot);
    if (!lp->host_bf16) {
        gl_st_close(&ar);
        return -1;
    }
    lp->total_bytes = tot;

    for (int il = 0; il < n_layers && il < 64; il++) {
        for (int ti = 0; ti < GL_LORA_TARGETS; ti++) {
            const GlLoraSlot *sl = &lp->slots[il][ti];
            if (!sl->present) continue;
            const GlStEntry *ea = NULL, *eb = NULL;
            for (int pi = 0; pi < 4; pi++) {
                char ka[160], kb[160];
                snprintf(ka, sizeof(ka), "%s.%d.%s.lora_A.weight", k_prefixes[pi], il, k_tpaths[ti]);
                snprintf(kb, sizeof(kb), "%s.%d.%s.lora_B.weight", k_prefixes[pi], il, k_tpaths[ti]);
                ea = gl_st_find(&ar, ka);
                eb = gl_st_find(&ar, kb);
                if (ea && eb) break;
            }
            gl_st_to_bf16_elems(&ar, ea, (uint16_t *)(lp->host_bf16 + sl->a_off), (size_t)sl->rank * (size_t)sl->cols);
            uint16_t *bdst = (uint16_t *)(lp->host_bf16 + sl->b_off);
            if (ti == GL_LORA_Q || ti == GL_LORA_K) {
                size_t nb = (size_t)sl->rows * (size_t)sl->rank;
                uint16_t *btmp = (uint16_t *)malloc(nb * 2u);
                gl_st_to_bf16_elems(&ar, eb, btmp, nb);
                int nh = (ti == GL_LORA_Q) ? n_heads : n_kv_heads;
                gl_unpermute_qk_rows(bdst, btmp, nh, 128, (size_t)sl->rank * 2u);
                free(btmp);
            } else {
                gl_st_to_bf16_elems(&ar, eb, bdst, (size_t)sl->rows * (size_t)sl->rank);
            }
        }
    }

    gl_st_close(&ar);
    lp->ready = 1;
    return 0;
}

#endif /* PSIONIC_GLIMMER_SAFETENSORS_H */
