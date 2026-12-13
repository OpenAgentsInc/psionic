/* Firm reason: 5 (modular multimodal request extractor, tile-cached Inkling2 ViT prompt token expander, and vision health state for psionic-inkling-serve). */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "inkling-vision-serve.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void vis_mu_init(InkServeVision *v) {
    if (v->mu_init) return;
#ifdef _WIN32
    InitializeCriticalSection(&v->mu);
#else
    pthread_mutex_init(&v->mu, NULL);
#endif
    v->mu_init = 1;
}

static void vis_mu_lock(InkServeVision *v) {
#ifdef _WIN32
    EnterCriticalSection(&v->mu);
#else
    pthread_mutex_lock(&v->mu);
#endif
}

static void vis_mu_unlock(InkServeVision *v) {
#ifdef _WIN32
    LeaveCriticalSection(&v->mu);
#else
    pthread_mutex_unlock(&v->mu);
#endif
}

static void vis_mu_destroy(InkServeVision *v) {
    if (!v->mu_init) return;
#ifdef _WIN32
    DeleteCriticalSection(&v->mu);
#else
    pthread_mutex_destroy(&v->mu);
#endif
    v->mu_init = 0;
}

static int file_exists_nonempty(const char *path) {
    if (!path || !path[0]) return 0;
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0;
    int ok = (fseek(fp, 0, SEEK_END) == 0 && ftell(fp) > 64);
    fclose(fp);
    return ok;
}

static int file_has_gguf_magic(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0;
    char m[4] = {0};
    size_t n = fread(m, 1, 4, fp);
    fclose(fp);
    return (n == 4 && memcmp(m, "GGUF", 4) == 0);
}

static int load_vision_from_path(InkServeVision *v, const char *path, int text_hidden_size,
                                 char *err, size_t err_cap) {
    if (file_has_gguf_magic(path)) {
        return ink_vision_init_from_mmproj_gguf(path, text_hidden_size, &v->enc, err, err_cap);
    }
    InkSafetensors st;
    if (ink_st_open(path, &st, err, err_cap) != 0) {
        return 1;
    }
    if (text_hidden_size > 0 && st.hp.n_embd <= 0) {
        st.hp.n_embd = text_hidden_size;
    }
    int rc = ink_vision_init_from_safetensors(&st, &v->enc, err, err_cap);
    ink_st_close(&st);
    return rc;
}

int ink_serve_vision_init(InkServeVision *v,
                          const char *explicit_path,
                          const char *model_path,
                          int text_hidden_size,
                          int zdr_mode,
                          int64_t ttl_ms,
                          char *err, size_t err_cap) {
    if (!v) return 1;
    memset(v, 0, sizeof *v);
    v->zdr_mode = zdr_mode;
    vis_mu_init(v);

    char chosen[512] = "";
    if (explicit_path && explicit_path[0]) {
        snprintf(chosen, sizeof chosen, "%s", explicit_path);
    } else if (model_path && model_path[0]) {
        const char *slash = strrchr(model_path, '/');
#ifdef _WIN32
        const char *bslash = strrchr(model_path, '\\');
        if (bslash && (!slash || bslash > slash)) slash = bslash;
#endif
        char dir[400] = ".";
        if (slash) {
            size_t dlen = (size_t)(slash - model_path);
            if (dlen >= sizeof dir) dlen = sizeof(dir) - 1;
            memcpy(dir, model_path, dlen);
            dir[dlen] = '\0';
        }
        static const char *const auto_names[] = {
            "mmproj-Inkling-2-Mini-BF16.gguf",
            "mmproj-Inkling-2-Mini-Q8_0.gguf",
            "mmproj.gguf",
            "vision.safetensors",
            "inkling-vision.safetensors"
        };
        for (size_t i = 0; i < sizeof(auto_names) / sizeof(auto_names[0]); i++) {
            char cand[512];
            snprintf(cand, sizeof cand, "%s/%s", dir, auto_names[i]);
            if (file_exists_nonempty(cand)) {
                snprintf(chosen, sizeof chosen, "%s", cand);
                break;
            }
        }
    }

    if (!chosen[0]) {
        return 0; /* No vision weights configured; server stays text-only (loaded = 0). */
    }

    if (load_vision_from_path(v, chosen, text_hidden_size, err, err_cap) != 0) {
        vis_mu_destroy(v);
        return 1;
    }
    int64_t eff_ttl = (ttl_ms > 0) ? ttl_ms : INK_VISION_TILE_DEFAULT_TTL;
    if (ink_vision_tile_cache_init(&v->tile_cache, 2048, 256ULL * 1024ULL * 1024ULL,
                                   zdr_mode, eff_ttl) != 0) {
        ink_vision_free(&v->enc);
        vis_mu_destroy(v);
        if (err && err_cap) snprintf(err, err_cap, "failed initializing InkVisionTileCache");
        return 1;
    }
    snprintf(v->source_path, sizeof v->source_path, "%s", chosen);
    v->loaded = 1;
    return 0;
}

void ink_serve_vision_free(InkServeVision *v) {
    if (!v) return;
    if (v->mu_init) vis_mu_lock(v);
    ink_vision_tile_cache_zero_and_free(&v->tile_cache);
    ink_vision_free(&v->enc);
    v->loaded = 0;
    v->source_path[0] = '\0';
    if (v->mu_init) {
        vis_mu_unlock(v);
        vis_mu_destroy(v);
    }
}

int ink_serve_vision_sweep_expired(InkServeVision *v, int64_t now_ms) {
    if (!v || !v->loaded || !v->mu_init) return 0;
    vis_mu_lock(v);
    int n = ink_vision_tile_cache_sweep_expired(&v->tile_cache, now_ms);
    vis_mu_unlock(v);
    return n;
}

/* Minimal RFC 8259 scanner strictly for extracting ordered image data URIs and detecting audio/video parts */
typedef struct {
    const char *s;
    size_t      len;
    size_t      pos;
} VisJScan;

static void vj_ws(VisJScan *j) {
    while (j->pos < j->len) {
        unsigned char c = (unsigned char)j->s[j->pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') j->pos++;
        else break;
    }
}

static int vj_str(VisJScan *j, char **out, size_t *out_len) {
    if (out) *out = NULL;
    if (out_len) *out_len = 0;
    vj_ws(j);
    if (j->pos >= j->len || j->s[j->pos] != '"') return 1;
    j->pos++;
    size_t cap = 128, n = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) return 1;
    while (j->pos < j->len) {
        char c = j->s[j->pos++];
        if (c == '"') {
            buf[n] = '\0';
            if (out) *out = buf; else free(buf);
            if (out_len) *out_len = n;
            return 0;
        }
        if (c == '\\') {
            if (j->pos >= j->len) { free(buf); return 1; }
            char e = j->s[j->pos++];
            switch (e) {
                case '"': case '\\': case '/': c = e; break;
                case 'b': c = '\b'; break;
                case 'f': c = '\f'; break;
                case 'n': c = '\n'; break;
                case 'r': c = '\r'; break;
                case 't': c = '\t'; break;
                case 'u':
                    if (j->pos + 4 > j->len) { free(buf); return 1; }
                    j->pos += 4;
                    c = '?';
                    break;
                default: c = e; break;
            }
        }
        if (n + 2 >= cap) {
            cap *= 2;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); return 1; }
            buf = nb;
        }
        buf[n++] = c;
    }
    free(buf);
    return 1;
}

static int vj_skip(VisJScan *j) {
    vj_ws(j);
    if (j->pos >= j->len) return 1;
    char c = j->s[j->pos];
    if (c == '"') return vj_str(j, NULL, NULL);
    if (c == '{') {
        j->pos++;
        vj_ws(j);
        if (j->pos < j->len && j->s[j->pos] == '}') { j->pos++; return 0; }
        while (j->pos < j->len) {
            if (vj_str(j, NULL, NULL) != 0) return 1;
            vj_ws(j);
            if (j->pos >= j->len || j->s[j->pos] != ':') return 1;
            j->pos++;
            if (vj_skip(j) != 0) return 1;
            vj_ws(j);
            if (j->pos < j->len && j->s[j->pos] == ',') { j->pos++; continue; }
            if (j->pos < j->len && j->s[j->pos] == '}') { j->pos++; return 0; }
            return 1;
        }
        return 1;
    }
    if (c == '[') {
        j->pos++;
        vj_ws(j);
        if (j->pos < j->len && j->s[j->pos] == ']') { j->pos++; return 0; }
        while (j->pos < j->len) {
            if (vj_skip(j) != 0) return 1;
            vj_ws(j);
            if (j->pos < j->len && j->s[j->pos] == ',') { j->pos++; continue; }
            if (j->pos < j->len && j->s[j->pos] == ']') { j->pos++; return 0; }
            return 1;
        }
        return 1;
    }
    while (j->pos < j->len) {
        unsigned char u = (unsigned char)j->s[j->pos];
        if (u == ',' || u == '}' || u == ']' || isspace(u)) break;
        j->pos++;
    }
    return 0;
}

typedef struct {
    char  *uris[INK_SERVE_MAX_IMAGES];
    size_t lens[INK_SERVE_MAX_IMAGES];
    int    n_uris;
    int    overflow;
    int    has_av;
} VisCollectedUris;

static void free_collected_uris(VisCollectedUris *cu) {
    for (int i = 0; i < cu->n_uris; i++) free(cu->uris[i]);
    memset(cu, 0, sizeof *cu);
}

static int parse_image_url_field(VisJScan *j, char **out_uri, size_t *out_len) {
    vj_ws(j);
    if (j->pos >= j->len) return 1;
    if (j->s[j->pos] == '"') {
        return vj_str(j, out_uri, out_len);
    }
    if (j->s[j->pos] == '{') {
        j->pos++;
        vj_ws(j);
        if (j->pos < j->len && j->s[j->pos] == '}') { j->pos++; return 0; }
        while (j->pos < j->len) {
            char *k = NULL;
            if (vj_str(j, &k, NULL) != 0) return 1;
            vj_ws(j);
            if (j->pos >= j->len || j->s[j->pos] != ':') { free(k); return 1; }
            j->pos++;
            if (k && (!strcmp(k, "url") || !strcmp(k, "data"))) {
                free(k);
                if (vj_str(j, out_uri, out_len) != 0) return 1;
            } else {
                free(k);
                if (vj_skip(j) != 0) return 1;
            }
            vj_ws(j);
            if (j->pos < j->len && j->s[j->pos] == ',') { j->pos++; continue; }
            if (j->pos < j->len && j->s[j->pos] == '}') { j->pos++; return 0; }
            return 1;
        }
        return 1;
    }
    return vj_skip(j);
}

static int scan_content_parts(VisJScan *j, VisCollectedUris *cu) {
    vj_ws(j);
    if (j->pos >= j->len) return 1;
    if (j->s[j->pos] != '[') return vj_skip(j);
    j->pos++;
    vj_ws(j);
    if (j->pos < j->len && j->s[j->pos] == ']') { j->pos++; return 0; }
    while (j->pos < j->len) {
        vj_ws(j);
        if (j->s[j->pos] == '{') {
            j->pos++;
            vj_ws(j);
            char *part_type = NULL;
            char *img_uri = NULL;
            size_t img_len = 0;
            if (j->pos < j->len && j->s[j->pos] == '}') {
                j->pos++;
            } else {
                while (j->pos < j->len) {
                    char *k = NULL;
                    if (vj_str(j, &k, NULL) != 0) { free(part_type); free(img_uri); return 1; }
                    vj_ws(j);
                    if (j->pos >= j->len || j->s[j->pos] != ':') { free(k); free(part_type); free(img_uri); return 1; }
                    j->pos++;
                    if (k && !strcmp(k, "type")) {
                        free(part_type); part_type = NULL;
                        if (vj_str(j, &part_type, NULL) != 0) { free(k); free(img_uri); return 1; }
                    } else if (k && (!strcmp(k, "image_url") || !strcmp(k, "image") || !strcmp(k, "source"))) {
                        free(img_uri); img_uri = NULL; img_len = 0;
                        if (parse_image_url_field(j, &img_uri, &img_len) != 0) { free(k); free(part_type); return 1; }
                    } else if (k && (!strcmp(k, "input_audio") || !strcmp(k, "audio_url") || !strcmp(k, "video_url") ||
                                     !strcmp(k, "audio") || !strcmp(k, "video"))) {
                        cu->has_av = 1;
                        if (vj_skip(j) != 0) { free(k); free(part_type); free(img_uri); return 1; }
                    } else {
                        if (vj_skip(j) != 0) { free(k); free(part_type); free(img_uri); return 1; }
                    }
                    free(k);
                    vj_ws(j);
                    if (j->pos < j->len && j->s[j->pos] == ',') { j->pos++; continue; }
                    if (j->pos < j->len && j->s[j->pos] == '}') { j->pos++; break; }
                    free(part_type); free(img_uri);
                    return 1;
                }
            }
            if (part_type) {
                if (!strcmp(part_type, "input_audio") || !strcmp(part_type, "audio_url") || !strcmp(part_type, "audio") ||
                    !strcmp(part_type, "input_video") || !strcmp(part_type, "video_url") || !strcmp(part_type, "video")) {
                    cu->has_av = 1;
                } else if ((!strcmp(part_type, "image_url") || !strcmp(part_type, "input_image") || !strcmp(part_type, "image")) && img_uri) {
                    if (cu->n_uris < INK_SERVE_MAX_IMAGES) {
                        cu->uris[cu->n_uris] = img_uri;
                        cu->lens[cu->n_uris] = img_len;
                        cu->n_uris++;
                        img_uri = NULL;
                    } else {
                        cu->overflow = 1;
                    }
                }
            } else if (img_uri) {
                if (cu->n_uris < INK_SERVE_MAX_IMAGES) {
                    cu->uris[cu->n_uris] = img_uri;
                    cu->lens[cu->n_uris] = img_len;
                    cu->n_uris++;
                    img_uri = NULL;
                } else {
                    cu->overflow = 1;
                }
            }
            free(part_type);
            free(img_uri);
        } else {
            if (vj_skip(j) != 0) return 1;
        }
        vj_ws(j);
        if (j->pos < j->len && j->s[j->pos] == ',') { j->pos++; continue; }
        if (j->pos < j->len && j->s[j->pos] == ']') { j->pos++; return 0; }
        return 1;
    }
    return 1;
}

static int scan_messages_array(VisJScan *j, VisCollectedUris *cu) {
    vj_ws(j);
    if (j->pos >= j->len) return 1;
    if (j->s[j->pos] != '[') return vj_skip(j);
    j->pos++;
    vj_ws(j);
    if (j->pos < j->len && j->s[j->pos] == ']') { j->pos++; return 0; }
    while (j->pos < j->len) {
        vj_ws(j);
        if (j->s[j->pos] == '{') {
            j->pos++;
            vj_ws(j);
            if (j->pos < j->len && j->s[j->pos] == '}') {
                j->pos++;
            } else {
                while (j->pos < j->len) {
                    char *k = NULL;
                    if (vj_str(j, &k, NULL) != 0) return 1;
                    vj_ws(j);
                    if (j->pos >= j->len || j->s[j->pos] != ':') { free(k); return 1; }
                    j->pos++;
                    if (k && !strcmp(k, "content")) {
                        free(k);
                        if (scan_content_parts(j, cu) != 0) return 1;
                    } else {
                        free(k);
                        if (vj_skip(j) != 0) return 1;
                    }
                    vj_ws(j);
                    if (j->pos < j->len && j->s[j->pos] == ',') { j->pos++; continue; }
                    if (j->pos < j->len && j->s[j->pos] == '}') { j->pos++; break; }
                    return 1;
                }
            }
        } else {
            if (vj_skip(j) != 0) return 1;
        }
        vj_ws(j);
        if (j->pos < j->len && j->s[j->pos] == ',') { j->pos++; continue; }
        if (j->pos < j->len && j->s[j->pos] == ']') { j->pos++; return 0; }
        return 1;
    }
    return 1;
}

void ink_serve_vision_plan_free(InkServeVisionPlan *plan) {
    if (!plan) return;
    for (int i = 0; i < plan->n_images; i++) {
        free(plan->embds[i]);
        plan->embds[i] = NULL;
    }
    memset(plan, 0, sizeof *plan);
}

int ink_serve_vision_prepare_json(InkServeVision *v,
                                  const char *json_body, size_t json_len,
                                  const uint8_t *tenant_salt, size_t salt_len,
                                  int64_t now_ms, int cache_prompt,
                                  InkServeVisionPlan *out_plan,
                                  char *err, size_t err_cap) {
    if (err && err_cap) err[0] = '\0';
    if (!out_plan) return -1;
    memset(out_plan, 0, sizeof *out_plan);
    if (!json_body || json_len == 0) return 0;

    VisCollectedUris cu;
    memset(&cu, 0, sizeof cu);
    VisJScan j = { json_body, json_len, 0 };
    vj_ws(&j);
    if (j.pos < j.len && j.s[j.pos] == '{') {
        j.pos++;
        vj_ws(&j);
        while (j.pos < j.len && j.s[j.pos] != '}') {
            char *k = NULL;
            if (vj_str(&j, &k, NULL) != 0) { free_collected_uris(&cu); return -1; }
            vj_ws(&j);
            if (j.pos >= j.len || j.s[j.pos] != ':') { free(k); free_collected_uris(&cu); return -1; }
            j.pos++;
            if (k && (!strcmp(k, "messages") || !strcmp(k, "input"))) {
                free(k);
                if (scan_messages_array(&j, &cu) != 0) { free_collected_uris(&cu); return -1; }
            } else {
                free(k);
                if (vj_skip(&j) != 0) { free_collected_uris(&cu); return -1; }
            }
            vj_ws(&j);
            if (j.pos < j.len && j.s[j.pos] == ',') j.pos++;
        }
    }

    if (cu.has_av) {
        free_collected_uris(&cu);
        if (err && err_cap) snprintf(err, err_cap, "Multimodal audio/video content is not supported by Inkling");
        return -3;
    }
    if (cu.overflow) {
        free_collected_uris(&cu);
        if (err && err_cap) snprintf(err, err_cap, "exceeded maximum %d images per request", INK_SERVE_MAX_IMAGES);
        return -1;
    }
    if (cu.n_uris == 0) {
        free_collected_uris(&cu);
        return 0;
    }
    if (!v || !v->loaded) {
        free_collected_uris(&cu);
        if (err && err_cap) snprintf(err, err_cap, "Multimodal image input requires --mmproj or --vision weights loaded on psionic-inkling-serve");
        return -2;
    }

    uint8_t def_salt[16] = { 'p','s','i','o','n','i','c','_','v','t','i','l','e','_','v','1' };
    const uint8_t *eff_salt = (tenant_salt && salt_len >= 8 && salt_len <= 64) ? tenant_salt : def_salt;
    size_t eff_salt_len     = (tenant_salt && salt_len >= 8 && salt_len <= 64) ? salt_len    : sizeof(def_salt);

    for (int i = 0; i < cu.n_uris; i++) {
        PsImageRGB img = {0};
        if (ps_image_decode_data_uri_rgb(cu.uris[i], cu.lens[i], PS_IMG_INKLING_MAX_DIM, &img, err, err_cap) != 0) {
            free_collected_uris(&cu);
            ink_serve_vision_plan_free(out_plan);
            return -1;
        }
        float *embd = NULL;
        int n_vis = 0;
        InkVisionCacheStats st;
        memset(&st, 0, sizeof st);

        vis_mu_lock(v);
        int erc = ink_vision_encode_rgb_cached(&v->enc, &v->tile_cache,
                                               eff_salt, eff_salt_len,
                                               now_ms, cache_prompt,
                                               img.rgb, img.width, img.height,
                                               &embd, &n_vis, &st, err, err_cap);
        vis_mu_unlock(v);
        ps_image_rgb_free(&img);

        if (erc != 0 || !embd || n_vis <= 0) {
            free(embd);
            free_collected_uris(&cu);
            ink_serve_vision_plan_free(out_plan);
            return -1;
        }
        out_plan->embds[i]    = embd;
        out_plan->n_tokens[i] = n_vis;
        out_plan->stats[i]    = st;
        out_plan->n_images    = i + 1;
        out_plan->total_vis_tokens  += n_vis;
        out_plan->total_hit_tiles   += st.hit_tiles;
        out_plan->total_dirty_tiles += st.dirty_tiles;
    }

    free_collected_uris(&cu);
    return 0;
}

int ink_serve_vision_expand_tokens(const InkServeVisionPlan *plan,
                                   int text_hidden_size,
                                   int32_t tok_image_placeholder,
                                   int max_ctx,
                                   const int32_t *in_toks, int in_n_prompt,
                                   int32_t **out_toks, int *out_n_prompt,
                                   float **out_embd_overrides,
                                   uint8_t **out_has_embd_mask,
                                   char *err, size_t err_cap) {
    if (out_toks) *out_toks = NULL;
    if (out_n_prompt) *out_n_prompt = 0;
    if (out_embd_overrides) *out_embd_overrides = NULL;
    if (out_has_embd_mask) *out_has_embd_mask = NULL;
    if (!plan || plan->n_images <= 0 || text_hidden_size <= 0 || !in_toks || in_n_prompt <= 0 ||
        !out_toks || !out_n_prompt || !out_embd_overrides || !out_has_embd_mask) {
        if (err && err_cap) snprintf(err, err_cap, "invalid arguments to ink_serve_vision_expand_tokens");
        return 1;
    }

    int extra = 0;
    int seen_placeholders = 0;
    for (int i = 0; i < in_n_prompt; i++) {
        if (in_toks[i] == tok_image_placeholder && seen_placeholders < plan->n_images) {
            extra += plan->n_tokens[seen_placeholders] - 1;
            seen_placeholders++;
        }
    }
    if (seen_placeholders != plan->n_images) {
        if (err && err_cap) {
            snprintf(err, err_cap, "vision placeholder mismatch: found %d <|unused_200054|> tokens for %d images",
                     seen_placeholders, plan->n_images);
        }
        return 1;
    }

    int total_n = in_n_prompt + extra;
    if (max_ctx > 0 && total_n >= max_ctx - 1) {
        if (err && err_cap) snprintf(err, err_cap, "multimodal prompt (%d tokens) exceeds context length %d", total_n, max_ctx);
        return 1;
    }

    int32_t *ntoks = (int32_t *)malloc((size_t)(total_n + 1) * sizeof(int32_t));
    float   *ov    = (float *)calloc((size_t)total_n * (size_t)text_hidden_size, sizeof(float));
    uint8_t *mask  = (uint8_t *)calloc((size_t)total_n, sizeof(uint8_t));
    if (!ntoks || !ov || !mask) {
        free(ntoks); free(ov); free(mask);
        if (err && err_cap) snprintf(err, err_cap, "oom expanding multimodal prompt tokens");
        return 1;
    }

    int out_p = 0;
    int img_idx = 0;
    for (int i = 0; i < in_n_prompt; i++) {
        if (in_toks[i] == tok_image_placeholder && img_idx < plan->n_images) {
            int nv = plan->n_tokens[img_idx];
            const float *ve = plan->embds[img_idx];
            for (int k = 0; k < nv; k++) {
                ntoks[out_p + k] = tok_image_placeholder;
                mask[out_p + k]  = 1u;
                memcpy(ov + (size_t)(out_p + k) * (size_t)text_hidden_size,
                       ve + (size_t)k * (size_t)text_hidden_size,
                       (size_t)text_hidden_size * sizeof(float));
            }
            out_p += nv;
            img_idx++;
        } else {
            ntoks[out_p++] = in_toks[i];
        }
    }

    *out_toks           = ntoks;
    *out_n_prompt       = out_p;
    *out_embd_overrides = ov;
    *out_has_embd_mask  = mask;
    return 0;
}
