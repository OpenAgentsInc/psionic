/* Firm reason: 5 (shared C11 OpenAI /v1/completions, /v1/lora, and health JSON helpers for qwen4-serve and inkling-serve). */
#include "psionic-http-serve.h"

#include <ctype.h>
#include <inttypes.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- Growable JSON Buffer ---------------- */

int ps_jbuf_reserve(PsJsonBuf *b, size_t extra) {
    if (!b) return -1;
    if (b->len + extra + 1u <= b->cap) return 0;
    size_t nc = b->cap ? b->cap * 2u : 512u;
    while (nc < b->len + extra + 1u) {
        if (nc > ((size_t)-1) / 2u) return -1;
        nc *= 2u;
    }
    char *p = (char *)realloc(b->data, nc);
    if (!p) return -1;
    b->data = p;
    b->cap = nc;
    return 0;
}

int ps_jbuf_append(PsJsonBuf *b, const char *s, size_t n) {
    if (!b) return -1;
    if (ps_jbuf_reserve(b, n) != 0) return -1;
    if (n > 0 && s) memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
    return 0;
}

int ps_jbuf_adds(PsJsonBuf *b, const char *s) {
    if (!s) return 0;
    return ps_jbuf_append(b, s, strlen(s));
}

int ps_jbuf_addc(PsJsonBuf *b, char c) {
    return ps_jbuf_append(b, &c, 1u);
}

int ps_jbuf_addf(PsJsonBuf *b, const char *fmt, ...) {
    if (!b || !fmt) return -1;
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    char stack[512];
    int n = vsnprintf(stack, sizeof(stack), fmt, ap);
    va_end(ap);
    if (n < 0) {
        va_end(ap2);
        return -1;
    }
    if ((size_t)n < sizeof(stack)) {
        va_end(ap2);
        return ps_jbuf_append(b, stack, (size_t)n);
    }
    if (ps_jbuf_reserve(b, (size_t)n) != 0) {
        va_end(ap2);
        return -1;
    }
    vsnprintf(b->data + b->len, (size_t)n + 1u, fmt, ap2);
    va_end(ap2);
    b->len += (size_t)n;
    return 0;
}

int ps_jbuf_add_json_str(PsJsonBuf *b, const char *s, size_t n) {
    if (ps_jbuf_addc(b, '"') != 0) return -1;
    size_t i = 0;
    while (i < n && s) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x80u) {
            if (c == '"') { if (ps_jbuf_adds(b, "\\\"") != 0) return -1; }
            else if (c == '\\') { if (ps_jbuf_adds(b, "\\\\") != 0) return -1; }
            else if (c == '\b') { if (ps_jbuf_adds(b, "\\b") != 0) return -1; }
            else if (c == '\f') { if (ps_jbuf_adds(b, "\\f") != 0) return -1; }
            else if (c == '\n') { if (ps_jbuf_adds(b, "\\n") != 0) return -1; }
            else if (c == '\r') { if (ps_jbuf_adds(b, "\\r") != 0) return -1; }
            else if (c == '\t') { if (ps_jbuf_adds(b, "\\t") != 0) return -1; }
            else if (c < 0x20u || c == 0x7fu) {
                char esc[8];
                snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)c);
                if (ps_jbuf_adds(b, esc) != 0) return -1;
            } else {
                if (ps_jbuf_addc(b, (char)c) != 0) return -1;
            }
            i++;
        } else {
            size_t seq = 0;
            if ((c & 0xE0u) == 0xC0u && c >= 0xC2u && i + 1u < n &&
                (((unsigned char)s[i + 1u]) & 0xC0u) == 0x80u) {
                seq = 2u;
            } else if ((c & 0xF0u) == 0xE0u && i + 2u < n &&
                       (((unsigned char)s[i + 1u]) & 0xC0u) == 0x80u &&
                       (((unsigned char)s[i + 2u]) & 0xC0u) == 0x80u) {
                unsigned char c1 = (unsigned char)s[i + 1u];
                if (!((c == 0xE0u && c1 < 0xA0u) || (c == 0xEDu && c1 >= 0xA0u))) seq = 3u;
            } else if ((c & 0xF8u) == 0xF0u && c <= 0xF4u && i + 3u < n &&
                       (((unsigned char)s[i + 1u]) & 0xC0u) == 0x80u &&
                       (((unsigned char)s[i + 2u]) & 0xC0u) == 0x80u &&
                       (((unsigned char)s[i + 3u]) & 0xC0u) == 0x80u) {
                unsigned char c1 = (unsigned char)s[i + 1u];
                if (!((c == 0xF0u && c1 < 0x90u) || (c == 0xF4u && c1 >= 0x90u))) seq = 4u;
            }
            if (seq > 0u) {
                if (ps_jbuf_append(b, s + i, seq) != 0) return -1;
                i += seq;
            } else {
                if (ps_jbuf_adds(b, "\\ufffd") != 0) return -1;
                i++;
            }
        }
    }
    return ps_jbuf_addc(b, '"');
}

void ps_jbuf_free(PsJsonBuf *b) {
    if (!b) return;
    free(b->data);
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
}

int ps_extract_ckpt_lora_id(const char *model, char *out_id, size_t out_cap) {
    if (!model) return 0;
    if (strncmp(model, "ckpt:", 5) != 0 || model[5] == '\0') return 0;
    const char *id = model + 5;
    if (out_id && out_cap > 0) {
        size_t n = strlen(id);
        if (n >= out_cap) n = out_cap - 1u;
        memcpy(out_id, id, n);
        out_id[n] = '\0';
    }
    return 1;
}

/* ---------------- Minimal Zero-Dependency JSON Scanner ---------------- */

typedef struct {
    const char *s;
    size_t      len;
    size_t      pos;
} PsJScan;

static void ps_j_ws(PsJScan *j) {
    while (j->pos < j->len) {
        char c = j->s[j->pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') j->pos++;
        else break;
    }
}

static int ps_hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static int ps_jbuf_add_utf8_cp(PsJsonBuf *b, uint32_t cp) {
    char u[4];
    if (cp <= 0x7Fu) {
        u[0] = (char)cp;
        return ps_jbuf_append(b, u, 1u);
    } else if (cp <= 0x7FFu) {
        u[0] = (char)(0xC0u | (cp >> 6));
        u[1] = (char)(0x80u | (cp & 0x3Fu));
        return ps_jbuf_append(b, u, 2u);
    } else if (cp <= 0xFFFFu) {
        u[0] = (char)(0xE0u | (cp >> 12));
        u[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        u[2] = (char)(0x80u | (cp & 0x3Fu));
        return ps_jbuf_append(b, u, 3u);
    } else if (cp <= 0x10FFFFu) {
        u[0] = (char)(0xF0u | (cp >> 18));
        u[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        u[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        u[3] = (char)(0x80u | (cp & 0x3Fu));
        return ps_jbuf_append(b, u, 4u);
    }
    return ps_jbuf_adds(b, "\xEF\xBF\xBD");
}

static int ps_j_string(PsJScan *j, PsJsonBuf *out) {
    ps_j_ws(j);
    if (j->pos >= j->len || j->s[j->pos] != '"') return -1;
    j->pos++;
    while (j->pos < j->len) {
        char c = j->s[j->pos++];
        if (c == '"') {
            if (out && !out->data) {
                if (ps_jbuf_append(out, "", 0u) != 0) return -1;
            }
            return 0;
        }
        if (c == '\\') {
            if (j->pos >= j->len) return -1;
            char e = j->s[j->pos++];
            switch (e) {
                case '"':  if (out && ps_jbuf_addc(out, '"') != 0) return -1; break;
                case '\\': if (out && ps_jbuf_addc(out, '\\') != 0) return -1; break;
                case '/':  if (out && ps_jbuf_addc(out, '/') != 0) return -1; break;
                case 'b':  if (out && ps_jbuf_addc(out, '\b') != 0) return -1; break;
                case 'f':  if (out && ps_jbuf_addc(out, '\f') != 0) return -1; break;
                case 'n':  if (out && ps_jbuf_addc(out, '\n') != 0) return -1; break;
                case 'r':  if (out && ps_jbuf_addc(out, '\r') != 0) return -1; break;
                case 't':  if (out && ps_jbuf_addc(out, '\t') != 0) return -1; break;
                case 'u': {
                    if (j->pos + 4u > j->len) return -1;
                    int h0 = ps_hex_val(j->s[j->pos]);
                    int h1 = ps_hex_val(j->s[j->pos + 1u]);
                    int h2 = ps_hex_val(j->s[j->pos + 2u]);
                    int h3 = ps_hex_val(j->s[j->pos + 3u]);
                    if (h0 < 0 || h1 < 0 || h2 < 0 || h3 < 0) return -1;
                    j->pos += 4u;
                    uint32_t cp = (uint32_t)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                    if (cp >= 0xD800u && cp <= 0xDBFFu &&
                        j->pos + 6u <= j->len && j->s[j->pos] == '\\' && j->s[j->pos + 1u] == 'u') {
                        int l0 = ps_hex_val(j->s[j->pos + 2u]);
                        int l1 = ps_hex_val(j->s[j->pos + 3u]);
                        int l2 = ps_hex_val(j->s[j->pos + 4u]);
                        int l3 = ps_hex_val(j->s[j->pos + 5u]);
                        if (l0 >= 0 && l1 >= 0 && l2 >= 0 && l3 >= 0) {
                            uint32_t lo = (uint32_t)((l0 << 12) | (l1 << 8) | (l2 << 4) | l3);
                            if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                                j->pos += 6u;
                            }
                        }
                    }
                    if (out && ps_jbuf_add_utf8_cp(out, cp) != 0) return -1;
                    break;
                }
                default:
                    return -1;
            }
        } else {
            if (out && ps_jbuf_addc(out, c) != 0) return -1;
        }
    }
    return -1;
}

static int ps_j_number(PsJScan *j, double *out) {
    ps_j_ws(j);
    if (j->pos >= j->len) return -1;
    size_t start = j->pos;
    if (j->s[j->pos] == '-') j->pos++;
    if (j->pos >= j->len || !isdigit((unsigned char)j->s[j->pos])) return -1;
    while (j->pos < j->len && isdigit((unsigned char)j->s[j->pos])) j->pos++;
    if (j->pos < j->len && j->s[j->pos] == '.') {
        j->pos++;
        while (j->pos < j->len && isdigit((unsigned char)j->s[j->pos])) j->pos++;
    }
    if (j->pos < j->len && (j->s[j->pos] == 'e' || j->s[j->pos] == 'E')) {
        j->pos++;
        if (j->pos < j->len && (j->s[j->pos] == '+' || j->s[j->pos] == '-')) j->pos++;
        if (j->pos >= j->len || !isdigit((unsigned char)j->s[j->pos])) return -1;
        while (j->pos < j->len && isdigit((unsigned char)j->s[j->pos])) j->pos++;
    }
    size_t n = j->pos - start;
    if (n == 0 || n >= 64u) return -1;
    char tmp[64];
    memcpy(tmp, j->s + start, n);
    tmp[n] = '\0';
    char *ep = NULL;
    double v = strtod(tmp, &ep);
    if (!ep || ep == tmp) return -1;
    if (out) *out = v;
    return 0;
}

static int ps_j_bool(PsJScan *j, int *out) {
    ps_j_ws(j);
    if (j->pos + 4u <= j->len && memcmp(j->s + j->pos, "true", 4u) == 0) {
        j->pos += 4u;
        if (out) *out = 1;
        return 0;
    }
    if (j->pos + 5u <= j->len && memcmp(j->s + j->pos, "false", 5u) == 0) {
        j->pos += 5u;
        if (out) *out = 0;
        return 0;
    }
    return -1;
}

static int ps_j_null(PsJScan *j) {
    ps_j_ws(j);
    if (j->pos + 4u <= j->len && memcmp(j->s + j->pos, "null", 4u) == 0) {
        j->pos += 4u;
        return 0;
    }
    return -1;
}

static int ps_j_skip(PsJScan *j, int depth) {
    if (depth > 64) return -1;
    ps_j_ws(j);
    if (j->pos >= j->len) return -1;
    char c = j->s[j->pos];
    if (c == '"') return ps_j_string(j, NULL);
    if (c == '{') {
        j->pos++;
        ps_j_ws(j);
        if (j->pos < j->len && j->s[j->pos] == '}') { j->pos++; return 0; }
        while (j->pos < j->len) {
            if (ps_j_string(j, NULL) != 0) return -1;
            ps_j_ws(j);
            if (j->pos >= j->len || j->s[j->pos] != ':') return -1;
            j->pos++;
            if (ps_j_skip(j, depth + 1) != 0) return -1;
            ps_j_ws(j);
            if (j->pos < j->len && j->s[j->pos] == ',') { j->pos++; continue; }
            if (j->pos < j->len && j->s[j->pos] == '}') { j->pos++; return 0; }
            return -1;
        }
        return -1;
    }
    if (c == '[') {
        j->pos++;
        ps_j_ws(j);
        if (j->pos < j->len && j->s[j->pos] == ']') { j->pos++; return 0; }
        while (j->pos < j->len) {
            if (ps_j_skip(j, depth + 1) != 0) return -1;
            ps_j_ws(j);
            if (j->pos < j->len && j->s[j->pos] == ',') { j->pos++; continue; }
            if (j->pos < j->len && j->s[j->pos] == ']') { j->pos++; return 0; }
            return -1;
        }
        return -1;
    }
    if (c == 't' || c == 'f') return ps_j_bool(j, NULL);
    if (c == 'n') return ps_j_null(j);
    if (c == '-' || isdigit((unsigned char)c)) return ps_j_number(j, NULL);
    return -1;
}

static char *ps_strdup_len(const char *s, size_t n) {
    char *p = (char *)malloc(n + 1u);
    if (!p) return NULL;
    if (n > 0 && s) memcpy(p, s, n);
    p[n] = '\0';
    return p;
}

static int ps_parse_int32_array(PsJScan *j, int32_t **out_ids, int *out_len) {
    ps_j_ws(j);
    if (j->pos >= j->len || j->s[j->pos] != '[') return -1;
    j->pos++;
    ps_j_ws(j);
    int32_t *arr = NULL;
    int len = 0, cap = 0;
    if (j->pos < j->len && j->s[j->pos] == ']') {
        j->pos++;
        *out_ids = NULL;
        *out_len = 0;
        return 0;
    }
    while (j->pos < j->len) {
        double v = 0.0;
        if (ps_j_number(j, &v) != 0) {
            free(arr);
            return -1;
        }
        if (len >= cap) {
            int nc = cap ? cap * 2 : 64;
            int32_t *p = (int32_t *)realloc(arr, (size_t)nc * sizeof(int32_t));
            if (!p) {
                free(arr);
                return -1;
            }
            arr = p;
            cap = nc;
        }
        arr[len++] = (int32_t)v;
        ps_j_ws(j);
        if (j->pos < j->len && j->s[j->pos] == ',') { j->pos++; continue; }
        if (j->pos < j->len && j->s[j->pos] == ']') {
            j->pos++;
            *out_ids = arr;
            *out_len = len;
            return 0;
        }
        break;
    }
    free(arr);
    return -1;
}

/* ---------------- POST /v1/completions Parser ---------------- */

void ps_completions_req_free(PsCompletionsReq *req) {
    if (!req) return;
    free(req->model);
    free(req->lora_id);
    free(req->prompt_text);
    free(req->prompt_ids);
    for (int i = 0; i < PS_COMP_MAX_STOPS; i++) {
        free(req->stops[i]);
    }
    if (req->cache_salt) {
        ps_prefix_pool_zero_buffer(req->cache_salt, strlen(req->cache_salt));
        free(req->cache_salt);
    }
    memset(req, 0, sizeof(*req));
}

int ps_parse_completions_req(const char *json, size_t json_len,
                             PsCompletionsReq *out, char *err, size_t err_cap) {
    if (err && err_cap > 0) err[0] = '\0';
    if (!out || !json || json_len == 0) {
        if (err && err_cap > 0) snprintf(err, err_cap, "empty JSON body");
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->max_tokens   = 256;
    out->temperature  = 0.0f;
    out->top_p        = 1.0f;
    out->top_k        = 0;
    out->cache_prompt = 1;

    PsJScan j = { json, json_len, 0 };
    ps_j_ws(&j);
    if (j.pos >= j.len || j.s[j.pos] != '{') {
        if (err && err_cap > 0) snprintf(err, err_cap, "expected JSON object");
        return -1;
    }
    j.pos++;
    ps_j_ws(&j);

    while (j.pos < j.len && j.s[j.pos] != '}') {
        PsJsonBuf key = {0};
        if (ps_j_string(&j, &key) != 0) {
            ps_jbuf_free(&key);
            ps_completions_req_free(out);
            if (err && err_cap > 0) snprintf(err, err_cap, "invalid JSON key");
            return -1;
        }
        ps_j_ws(&j);
        if (j.pos >= j.len || j.s[j.pos] != ':') {
            ps_jbuf_free(&key);
            ps_completions_req_free(out);
            if (err && err_cap > 0) snprintf(err, err_cap, "expected ':' after key");
            return -1;
        }
        j.pos++;
        ps_j_ws(&j);
        const char *ks = key.data ? key.data : "";

        if (strcmp(ks, "model") == 0) {
            if (ps_j_null(&j) != 0) {
                PsJsonBuf v = {0};
                if (ps_j_string(&j, &v) == 0) {
                    free(out->model);
                    out->model = ps_strdup_len(v.data ? v.data : "", v.len);
                } else {
                    ps_j_skip(&j, 0);
                }
                ps_jbuf_free(&v);
            }
        } else if (strcmp(ks, "lora_id") == 0) {
            if (ps_j_null(&j) != 0) {
                PsJsonBuf v = {0};
                if (ps_j_string(&j, &v) == 0 && v.len > 0) {
                    free(out->lora_id);
                    out->lora_id = ps_strdup_len(v.data, v.len);
                } else {
                    ps_j_skip(&j, 0);
                }
                ps_jbuf_free(&v);
            }
        } else if (strcmp(ks, "cache_salt") == 0) {
            if (ps_j_null(&j) != 0) {
                PsJsonBuf v = {0};
                if (ps_j_string(&j, &v) == 0 && v.len > 0) {
                    if (out->cache_salt) {
                        ps_prefix_pool_zero_buffer(out->cache_salt, strlen(out->cache_salt));
                        free(out->cache_salt);
                    }
                    out->cache_salt = ps_strdup_len(v.data, v.len);
                } else {
                    ps_j_skip(&j, 0);
                }
                ps_jbuf_free(&v);
            }
        } else if (strcmp(ks, "prompt") == 0) {
            if (j.pos < j.len && j.s[j.pos] == '"') {
                PsJsonBuf v = {0};
                if (ps_j_string(&j, &v) != 0) {
                    ps_jbuf_free(&v);
                    ps_jbuf_free(&key);
                    ps_completions_req_free(out);
                    if (err && err_cap > 0) snprintf(err, err_cap, "invalid string 'prompt'");
                    return -1;
                }
                free(out->prompt_text);
                out->prompt_text = ps_strdup_len(v.data ? v.data : "", v.len);
                out->prompt_text_len = v.len;
                out->has_prompt_text = 1;
                ps_jbuf_free(&v);
            } else if (j.pos < j.len && j.s[j.pos] == '[') {
                size_t saved_pos = j.pos;
                j.pos++;
                ps_j_ws(&j);
                if (j.pos < j.len && j.s[j.pos] == '"') {
                    /* Single-element string array ["prompt"] (OpenAI SDK convention). */
                    PsJsonBuf v = {0};
                    if (ps_j_string(&j, &v) == 0) {
                        free(out->prompt_text);
                        out->prompt_text = ps_strdup_len(v.data ? v.data : "", v.len);
                        out->prompt_text_len = v.len;
                        out->has_prompt_text = 1;
                        ps_j_ws(&j);
                        while (j.pos < j.len && j.s[j.pos] == ',') {
                            j.pos++;
                            if (ps_j_skip(&j, 0) != 0) break;
                            ps_j_ws(&j);
                        }
                        if (j.pos < j.len && j.s[j.pos] == ']') j.pos++;
                    }
                    ps_jbuf_free(&v);
                } else {
                    j.pos = saved_pos;
                    int32_t *ids = NULL;
                    int n_ids = 0;
                    if (ps_parse_int32_array(&j, &ids, &n_ids) != 0) {
                        ps_jbuf_free(&key);
                        ps_completions_req_free(out);
                        if (err && err_cap > 0) snprintf(err, err_cap, "invalid integer array 'prompt'");
                        return -1;
                    }
                    free(out->prompt_ids);
                    out->prompt_ids = ids;
                    out->prompt_ids_len = n_ids;
                    out->has_prompt_ids = 1;
                }
            } else if (ps_j_null(&j) != 0) {
                ps_j_skip(&j, 0);
            }
        } else if (strcmp(ks, "prompt_ids") == 0) {
            if (j.pos < j.len && j.s[j.pos] == '[') {
                int32_t *ids = NULL;
                int n_ids = 0;
                if (ps_parse_int32_array(&j, &ids, &n_ids) != 0) {
                    ps_jbuf_free(&key);
                    ps_completions_req_free(out);
                    if (err && err_cap > 0) snprintf(err, err_cap, "invalid 'prompt_ids' array");
                    return -1;
                }
                free(out->prompt_ids);
                out->prompt_ids = ids;
                out->prompt_ids_len = n_ids;
                out->has_prompt_ids = 1;
            } else {
                ps_j_skip(&j, 0);
            }
        } else if (strcmp(ks, "max_tokens") == 0 || strcmp(ks, "max_completion_tokens") == 0) {
            double v = 0.0;
            if (ps_j_null(&j) != 0) {
                if (ps_j_number(&j, &v) == 0 && v >= 1.0) out->max_tokens = (int)v;
                else ps_j_skip(&j, 0);
            }
        } else if (strcmp(ks, "temperature") == 0) {
            double v = 0.0;
            if (ps_j_null(&j) != 0) {
                if (ps_j_number(&j, &v) == 0 && v >= 0.0) out->temperature = (float)v;
                else ps_j_skip(&j, 0);
            }
        } else if (strcmp(ks, "top_p") == 0) {
            double v = 1.0;
            if (ps_j_null(&j) != 0) {
                if (ps_j_number(&j, &v) == 0 && v > 0.0) out->top_p = (float)v;
                else ps_j_skip(&j, 0);
            }
        } else if (strcmp(ks, "top_k") == 0) {
            double v = 0.0;
            if (ps_j_null(&j) != 0) {
                if (ps_j_number(&j, &v) == 0 && v >= 0.0) out->top_k = (int)v;
                else ps_j_skip(&j, 0);
            }
        } else if (strcmp(ks, "presence_penalty") == 0) {
            double v = 0.0;
            if (ps_j_null(&j) != 0) {
                if (ps_j_number(&j, &v) == 0) {
                    if (v < -2.0) v = -2.0;
                    if (v > 2.0) v = 2.0;
                    out->presence_penalty = (float)v;
                } else {
                    ps_j_skip(&j, 0);
                }
            }
        } else if (strcmp(ks, "frequency_penalty") == 0) {
            double v = 0.0;
            if (ps_j_null(&j) != 0) {
                if (ps_j_number(&j, &v) == 0) {
                    if (v < -2.0) v = -2.0;
                    if (v > 2.0) v = 2.0;
                    out->frequency_penalty = (float)v;
                } else {
                    ps_j_skip(&j, 0);
                }
            }
        } else if (strcmp(ks, "stream") == 0) {
            int bv = 0;
            if (ps_j_bool(&j, &bv) == 0) out->stream = bv;
            else ps_j_skip(&j, 0);
        } else if (strcmp(ks, "echo") == 0) {
            int bv = 0;
            if (ps_j_bool(&j, &bv) == 0) out->echo = bv;
            else ps_j_skip(&j, 0);
        } else if (strcmp(ks, "cache_prompt") == 0) {
            int bv = 1;
            if (ps_j_bool(&j, &bv) == 0) out->cache_prompt = bv;
            else ps_j_skip(&j, 0);
        } else if (strcmp(ks, "seed") == 0) {
            double v = 0.0;
            if (ps_j_null(&j) != 0) {
                if (ps_j_number(&j, &v) == 0) {
                    out->has_seed = 1;
                    out->seed = (uint64_t)(int64_t)v;
                } else {
                    ps_j_skip(&j, 0);
                }
            }
        } else if (strcmp(ks, "logprobs") == 0) {
            if (ps_j_null(&j) == 0) {
                out->has_logprobs = 0;
                out->logprobs = 0;
            } else if (j.pos < j.len && (j.s[j.pos] == 't' || j.s[j.pos] == 'f')) {
                int bv = 0;
                if (ps_j_bool(&j, &bv) == 0 && bv) {
                    out->has_logprobs = 1;
                    out->logprobs = 1;
                }
            } else {
                double v = 0.0;
                if (ps_j_number(&j, &v) == 0) {
                    int lp = (int)v;
                    if (lp < 0) lp = 0;
                    if (lp > PS_COMP_MAX_LOGPROBS) lp = PS_COMP_MAX_LOGPROBS;
                    out->has_logprobs = 1;
                    out->logprobs = lp;
                } else {
                    ps_j_skip(&j, 0);
                }
            }
        } else if (strcmp(ks, "stop") == 0) {
            if (j.pos < j.len && j.s[j.pos] == '"') {
                PsJsonBuf sv = {0};
                if (ps_j_string(&j, &sv) == 0 && sv.len > 0 && out->n_stops < PS_COMP_MAX_STOPS) {
                    out->stops[out->n_stops] = ps_strdup_len(sv.data, sv.len);
                    out->stop_lens[out->n_stops] = sv.len;
                    out->n_stops++;
                }
                ps_jbuf_free(&sv);
            } else if (j.pos < j.len && j.s[j.pos] == '[') {
                j.pos++;
                ps_j_ws(&j);
                while (j.pos < j.len && j.s[j.pos] != ']') {
                    if (j.s[j.pos] == '"') {
                        PsJsonBuf sv = {0};
                        if (ps_j_string(&j, &sv) == 0 && sv.len > 0 && out->n_stops < PS_COMP_MAX_STOPS) {
                            out->stops[out->n_stops] = ps_strdup_len(sv.data, sv.len);
                            out->stop_lens[out->n_stops] = sv.len;
                            out->n_stops++;
                        }
                        ps_jbuf_free(&sv);
                    } else {
                        if (ps_j_skip(&j, 0) != 0) break;
                    }
                    ps_j_ws(&j);
                    if (j.pos < j.len && j.s[j.pos] == ',') { j.pos++; ps_j_ws(&j); }
                }
                if (j.pos < j.len && j.s[j.pos] == ']') j.pos++;
            } else {
                ps_j_skip(&j, 0);
            }
        } else {
            if (ps_j_skip(&j, 0) != 0) {
                ps_jbuf_free(&key);
                ps_completions_req_free(out);
                if (err && err_cap > 0) snprintf(err, err_cap, "malformed JSON value");
                return -1;
            }
        }

        ps_jbuf_free(&key);
        ps_j_ws(&j);
        if (j.pos < j.len && j.s[j.pos] == ',') {
            j.pos++;
            ps_j_ws(&j);
        }
    }

    if (j.pos >= j.len || j.s[j.pos] != '}') {
        ps_completions_req_free(out);
        if (err && err_cap > 0) snprintf(err, err_cap, "unterminated JSON object");
        return -1;
    }

    /* Extract ckpt:<id> from model if explicit lora_id was not given. */
    if (!out->lora_id && out->model) {
        char extracted[256];
        if (ps_extract_ckpt_lora_id(out->model, extracted, sizeof(extracted))) {
            out->lora_id = ps_strdup_len(extracted, strlen(extracted));
        }
    }

    if (!out->has_prompt_text && !out->has_prompt_ids) {
        ps_completions_req_free(out);
        if (err && err_cap > 0) snprintf(err, err_cap, "missing 'prompt' or 'prompt_ids'");
        return -1;
    }

    return 0;
}

/* ---------------- Logprobs Computation ---------------- */

static void ps_decode_token_safe(PsDecodeTokenFn decode_fn, const void *decode_ctx,
                                 int32_t tok_id, char out[PS_LOGPROB_TEXT_CAP]) {
    out[0] = '\0';
    if (decode_fn) {
        int n = decode_fn(decode_ctx, tok_id, out, PS_LOGPROB_TEXT_CAP - 1);
        if (n < 0) n = 0;
        if (n >= PS_LOGPROB_TEXT_CAP) n = PS_LOGPROB_TEXT_CAP - 1;
        out[n] = '\0';
    } else {
        snprintf(out, PS_LOGPROB_TEXT_CAP, "token_%" PRId32, tok_id);
    }
}

int ps_compute_token_logprobs(const float *logits,
                              int vocab_size,
                              int32_t chosen_id,
                              int top_k,
                              int text_offset,
                              PsDecodeTokenFn decode_fn,
                              const void *decode_ctx,
                              PsTokenLogprob *out) {
    if (!logits || vocab_size <= 0 || !out) return -1;
    if (chosen_id < 0 || chosen_id >= vocab_size) return -1;
    if (top_k < 0) top_k = 0;
    if (top_k > PS_COMP_MAX_LOGPROBS) top_k = PS_COMP_MAX_LOGPROBS;

    memset(out, 0, sizeof(*out));
    out->chosen_id   = chosen_id;
    out->has_logprob = 1;
    out->text_offset = text_offset;
    ps_decode_token_safe(decode_fn, decode_ctx, chosen_id, out->chosen_text);

    float max_v = logits[0];
    for (int i = 1; i < vocab_size; i++) {
        if (logits[i] > max_v) max_v = logits[i];
    }

    double sum_exp = 0.0;
    int top_ids[PS_COMP_MAX_LOGPROBS];
    float top_vals[PS_COMP_MAX_LOGPROBS];
    int n_top = 0;

    for (int i = 0; i < vocab_size; i++) {
        float lv = logits[i];
        sum_exp += exp((double)(lv - max_v));
        if (top_k > 0) {
            if (n_top < top_k || lv > top_vals[n_top - 1]) {
                int pos = n_top < top_k ? n_top : (top_k - 1);
                while (pos > 0 && lv > top_vals[pos - 1]) {
                    if (pos < top_k) {
                        top_vals[pos] = top_vals[pos - 1];
                        top_ids[pos]  = top_ids[pos - 1];
                    }
                    pos--;
                }
                top_vals[pos] = lv;
                top_ids[pos]  = i;
                if (n_top < top_k) n_top++;
            }
        }
    }

    double log_z = (double)max_v + log(sum_exp > 0.0 ? sum_exp : 1.0);
    out->chosen_logprob = (float)((double)logits[chosen_id] - log_z);
    out->n_top = n_top;
    for (int k = 0; k < n_top; k++) {
        out->top[k].token_id = top_ids[k];
        out->top[k].logprob  = (float)((double)top_vals[k] - log_z);
        ps_decode_token_safe(decode_fn, decode_ctx, top_ids[k], out->top[k].text);
    }
    return 0;
}

/* ---------------- OpenAI /v1/completions Formatters ---------------- */

static int ps_append_logprobs_object(PsJsonBuf *out, const PsTokenLogprob *lps, int n_lps) {
    if (!lps || n_lps <= 0) return ps_jbuf_adds(out, "null");
    if (ps_jbuf_adds(out, "{\"tokens\":[") != 0) return -1;
    for (int i = 0; i < n_lps; i++) {
        if (i > 0 && ps_jbuf_addc(out, ',') != 0) return -1;
        if (ps_jbuf_add_json_str(out, lps[i].chosen_text, strlen(lps[i].chosen_text)) != 0) return -1;
    }
    if (ps_jbuf_adds(out, "],\"token_logprobs\":[") != 0) return -1;
    for (int i = 0; i < n_lps; i++) {
        if (i > 0 && ps_jbuf_addc(out, ',') != 0) return -1;
        if (!lps[i].has_logprob) {
            if (ps_jbuf_adds(out, "null") != 0) return -1;
        } else {
            if (ps_jbuf_addf(out, "%.6f", (double)lps[i].chosen_logprob) != 0) return -1;
        }
    }
    if (ps_jbuf_adds(out, "],\"top_logprobs\":[") != 0) return -1;
    for (int i = 0; i < n_lps; i++) {
        if (i > 0 && ps_jbuf_addc(out, ',') != 0) return -1;
        if (!lps[i].has_logprob) {
            if (ps_jbuf_adds(out, "null") != 0) return -1;
        } else {
            if (ps_jbuf_addc(out, '{') != 0) return -1;
            for (int k = 0; k < lps[i].n_top; k++) {
                if (k > 0 && ps_jbuf_addc(out, ',') != 0) return -1;
                if (ps_jbuf_add_json_str(out, lps[i].top[k].text, strlen(lps[i].top[k].text)) != 0) return -1;
                if (ps_jbuf_addf(out, ":%.6f", (double)lps[i].top[k].logprob) != 0) return -1;
            }
            if (ps_jbuf_addc(out, '}') != 0) return -1;
        }
    }
    if (ps_jbuf_adds(out, "],\"text_offset\":[") != 0) return -1;
    for (int i = 0; i < n_lps; i++) {
        if (i > 0 && ps_jbuf_addc(out, ',') != 0) return -1;
        if (ps_jbuf_addf(out, "%d", lps[i].text_offset) != 0) return -1;
    }
    return ps_jbuf_adds(out, "]}");
}

static int ps_append_usage_field(PsJsonBuf *out, const PsCompUsage *u) {
    if (!u) return 0;
    return ps_jbuf_addf(out,
                        ",\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,"
                        "\"total_tokens\":%d,\"prompt_tokens_details\":{\"cached_tokens\":%d}}",
                        u->prompt_tokens,
                        u->completion_tokens,
                        u->prompt_tokens + u->completion_tokens,
                        u->cached_tokens);
}

int ps_format_completions_sse_chunk(PsJsonBuf *out,
                                    const char *req_id,
                                    int64_t created,
                                    const char *model,
                                    const char *text,
                                    size_t text_len,
                                    const PsTokenLogprob *opt_lp,
                                    const char *finish_reason,
                                    const PsCompUsage *opt_usage) {
    if (!out) return -1;
    const char *rid = (req_id && req_id[0]) ? req_id : "cmpl-psionic";
    const char *mdl = (model && model[0]) ? model : "psionic";
    if (ps_jbuf_adds(out, "{\"id\":") != 0) return -1;
    if (ps_jbuf_add_json_str(out, rid, strlen(rid)) != 0) return -1;
    if (ps_jbuf_addf(out, ",\"object\":\"text_completion\",\"created\":%" PRId64 ",\"model\":", created) != 0) return -1;
    if (ps_jbuf_add_json_str(out, mdl, strlen(mdl)) != 0) return -1;
    if (ps_jbuf_adds(out, ",\"choices\":[{\"text\":") != 0) return -1;
    if (ps_jbuf_add_json_str(out, text ? text : "", text ? text_len : 0u) != 0) return -1;
    if (ps_jbuf_adds(out, ",\"index\":0,\"logprobs\":") != 0) return -1;
    if (opt_lp) {
        if (ps_append_logprobs_object(out, opt_lp, 1) != 0) return -1;
    } else {
        if (ps_jbuf_adds(out, "null") != 0) return -1;
    }
    if (ps_jbuf_adds(out, ",\"finish_reason\":") != 0) return -1;
    if (finish_reason && finish_reason[0]) {
        if (ps_jbuf_add_json_str(out, finish_reason, strlen(finish_reason)) != 0) return -1;
    } else {
        if (ps_jbuf_adds(out, "null") != 0) return -1;
    }
    if (ps_jbuf_adds(out, "}]") != 0) return -1;
    if (opt_usage && ps_append_usage_field(out, opt_usage) != 0) return -1;
    return ps_jbuf_addc(out, '}');
}

int ps_format_completions_json(PsJsonBuf *out,
                               const char *req_id,
                               int64_t created,
                               const char *model,
                               const char *text,
                               size_t text_len,
                               const PsTokenLogprob *lps,
                               int n_lps,
                               const char *finish_reason,
                               const PsCompUsage *usage) {
    if (!out) return -1;
    const char *rid = (req_id && req_id[0]) ? req_id : "cmpl-psionic";
    const char *mdl = (model && model[0]) ? model : "psionic";
    const char *fin = (finish_reason && finish_reason[0]) ? finish_reason : "stop";
    if (ps_jbuf_adds(out, "{\"id\":") != 0) return -1;
    if (ps_jbuf_add_json_str(out, rid, strlen(rid)) != 0) return -1;
    if (ps_jbuf_addf(out, ",\"object\":\"text_completion\",\"created\":%" PRId64 ",\"model\":", created) != 0) return -1;
    if (ps_jbuf_add_json_str(out, mdl, strlen(mdl)) != 0) return -1;
    if (ps_jbuf_adds(out, ",\"choices\":[{\"text\":") != 0) return -1;
    if (ps_jbuf_add_json_str(out, text ? text : "", text ? text_len : 0u) != 0) return -1;
    if (ps_jbuf_adds(out, ",\"index\":0,\"logprobs\":") != 0) return -1;
    if (lps && n_lps > 0) {
        if (ps_append_logprobs_object(out, lps, n_lps) != 0) return -1;
    } else {
        if (ps_jbuf_adds(out, "null") != 0) return -1;
    }
    if (ps_jbuf_adds(out, ",\"finish_reason\":") != 0) return -1;
    if (ps_jbuf_add_json_str(out, fin, strlen(fin)) != 0) return -1;
    if (ps_jbuf_adds(out, "}]") != 0) return -1;
    if (usage && ps_append_usage_field(out, usage) != 0) return -1;
    return ps_jbuf_addc(out, '}');
}

/* ---------------- Stop Sequence Helpers ---------------- */

int ps_find_stop_sequence(const char *text, size_t text_len,
                          const char *const *stops, const size_t *stop_lens, int n_stops,
                          size_t *out_match_pos) {
    if (!text || text_len == 0 || !stops || !stop_lens || n_stops <= 0) return 0;
    int found = 0;
    size_t earliest = text_len;
    for (int s = 0; s < n_stops; s++) {
        const char *needle = stops[s];
        size_t nlen = stop_lens[s];
        if (!needle || nlen == 0 || nlen > text_len) continue;
        size_t limit = text_len - nlen;
        if (found && earliest < limit) limit = earliest;
        for (size_t i = 0; i <= limit; i++) {
            if (text[i] == needle[0] && memcmp(text + i, needle, nlen) == 0) {
                if (!found || i < earliest) {
                    earliest = i;
                    found = 1;
                }
                break;
            }
        }
    }
    if (found && out_match_pos) *out_match_pos = earliest;
    return found;
}

size_t ps_max_stop_prefix_holdback(const char *text, size_t text_len,
                                   const char *const *stops, const size_t *stop_lens, int n_stops) {
    if (!text || text_len == 0 || !stops || !stop_lens || n_stops <= 0) return 0;
    size_t hold = 0;
    for (int s = 0; s < n_stops; s++) {
        const char *needle = stops[s];
        size_t nlen = stop_lens[s];
        if (!needle || nlen <= 1u) continue;
        size_t max_k = nlen - 1u;
        if (max_k > text_len) max_k = text_len;
        for (size_t k = max_k; k > hold; k--) {
            if (memcmp(text + (text_len - k), needle, k) == 0) {
                hold = k;
                break;
            }
        }
    }
    return hold;
}

/* ---------------- POST /v1/lora Admin Request Parser ---------------- */

void ps_lora_admin_req_free(PsLoraAdminReq *req) {
    if (!req) return;
    free(req->lora_id);
    free(req->path);
    free(req->manifest_path);
    memset(req, 0, sizeof(*req));
}

int ps_parse_lora_admin_req(const char *json, size_t json_len,
                            PsLoraAdminReq *out, char *err, size_t err_cap) {
    if (err && err_cap > 0) err[0] = '\0';
    if (!out || !json || json_len == 0) {
        if (err && err_cap > 0) snprintf(err, err_cap, "empty JSON body");
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->scale = 1.0f;

    PsJScan j = { json, json_len, 0 };
    ps_j_ws(&j);
    if (j.pos >= j.len || j.s[j.pos] != '{') {
        if (err && err_cap > 0) snprintf(err, err_cap, "expected JSON object");
        return -1;
    }
    j.pos++;
    ps_j_ws(&j);

    while (j.pos < j.len && j.s[j.pos] != '}') {
        PsJsonBuf key = {0};
        if (ps_j_string(&j, &key) != 0) {
            ps_jbuf_free(&key);
            ps_lora_admin_req_free(out);
            if (err && err_cap > 0) snprintf(err, err_cap, "invalid JSON key");
            return -1;
        }
        ps_j_ws(&j);
        if (j.pos >= j.len || j.s[j.pos] != ':') {
            ps_jbuf_free(&key);
            ps_lora_admin_req_free(out);
            if (err && err_cap > 0) snprintf(err, err_cap, "expected ':' after key");
            return -1;
        }
        j.pos++;
        ps_j_ws(&j);
        const char *ks = key.data ? key.data : "";

        if (strcmp(ks, "action") == 0) {
            PsJsonBuf v = {0};
            if (ps_j_string(&j, &v) == 0 && v.data) {
                if (strcmp(v.data, "load") == 0) out->action = PS_LORA_ACTION_LOAD;
                else if (strcmp(v.data, "unload") == 0) out->action = PS_LORA_ACTION_UNLOAD;
                else if (strcmp(v.data, "list") == 0) out->action = PS_LORA_ACTION_LIST;
                else if (strcmp(v.data, "prefetch") == 0) out->action = PS_LORA_ACTION_PREFETCH;
                else out->action = PS_LORA_ACTION_NONE;
            } else {
                ps_j_skip(&j, 0);
            }
            ps_jbuf_free(&v);
        } else if (strcmp(ks, "lora_id") == 0 || strcmp(ks, "id") == 0) {
            if (ps_j_null(&j) != 0) {
                PsJsonBuf v = {0};
                if (ps_j_string(&j, &v) == 0 && v.len > 0) {
                    if (strcmp(ks, "lora_id") == 0 || !out->lora_id) {
                        free(out->lora_id);
                        out->lora_id = ps_strdup_len(v.data, v.len);
                    }
                } else {
                    ps_j_skip(&j, 0);
                }
                ps_jbuf_free(&v);
            }
        } else if (strcmp(ks, "path") == 0) {
            if (ps_j_null(&j) != 0) {
                PsJsonBuf v = {0};
                if (ps_j_string(&j, &v) == 0 && v.len > 0) {
                    free(out->path);
                    out->path = ps_strdup_len(v.data, v.len);
                } else {
                    ps_j_skip(&j, 0);
                }
                ps_jbuf_free(&v);
            }
        } else if (strcmp(ks, "manifest_path") == 0 || strcmp(ks, "manifest") == 0) {
            if (ps_j_null(&j) != 0) {
                PsJsonBuf v = {0};
                if (ps_j_string(&j, &v) == 0 && v.len > 0) {
                    free(out->manifest_path);
                    out->manifest_path = ps_strdup_len(v.data, v.len);
                } else {
                    ps_j_skip(&j, 0);
                }
                ps_jbuf_free(&v);
            }
        } else if (strcmp(ks, "scale") == 0) {
            double v = 1.0;
            if (ps_j_null(&j) != 0) {
                if (ps_j_number(&j, &v) == 0) out->scale = (float)v;
                else ps_j_skip(&j, 0);
            }
        } else {
            if (ps_j_skip(&j, 0) != 0) {
                ps_jbuf_free(&key);
                ps_lora_admin_req_free(out);
                if (err && err_cap > 0) snprintf(err, err_cap, "malformed JSON value");
                return -1;
            }
        }

        ps_jbuf_free(&key);
        ps_j_ws(&j);
        if (j.pos < j.len && j.s[j.pos] == ',') {
            j.pos++;
            ps_j_ws(&j);
        }
    }

    if (j.pos >= j.len || j.s[j.pos] != '}') {
        ps_lora_admin_req_free(out);
        if (err && err_cap > 0) snprintf(err, err_cap, "unterminated JSON object");
        return -1;
    }

    if (out->action == PS_LORA_ACTION_NONE) {
        ps_lora_admin_req_free(out);
        if (err && err_cap > 0) {
            snprintf(err, err_cap, "missing or unsupported 'action' ('load', 'unload', 'list', or 'prefetch')");
        }
        return -1;
    }

    return 0;
}

/* ---------------- Shared GET /health Capability Extension ---------------- */

int ps_format_health_capabilities_fields(PsJsonBuf *out, const PsHealthCapabilities *cap) {
    if (!out || !cap) return -1;
    const char *mf = (cap->model_family && cap->model_family[0]) ? cap->model_family : "unknown";
    if (ps_jbuf_adds(out, ",\"model_family\":") != 0) return -1;
    if (ps_jbuf_add_json_str(out, mf, strlen(mf)) != 0) return -1;
    if (cap->base_model && cap->base_model[0]) {
        if (ps_jbuf_adds(out, ",\"base_model\":") != 0) return -1;
        if (ps_jbuf_add_json_str(out, cap->base_model, strlen(cap->base_model)) != 0) return -1;
    }
    if (ps_jbuf_addf(out,
                     ",\"supports_completions\":%s,\"supports_vision\":%s,\"supports_dynamic_lora\":%s,\"warm_loras\":[",
                     cap->supports_completions ? "true" : "false",
                     cap->supports_vision ? "true" : "false",
                     cap->supports_dynamic_lora ? "true" : "false") != 0) {
        return -1;
    }
    int emitted = 0;
    for (int i = 0; i < cap->n_warm_loras; i++) {
        const char *lid = cap->warm_loras ? cap->warm_loras[i] : NULL;
        if (!lid || !lid[0]) continue;
        if (emitted > 0 && ps_jbuf_addc(out, ',') != 0) return -1;
        if (ps_jbuf_add_json_str(out, lid, strlen(lid)) != 0) return -1;
        emitted++;
    }
    if (ps_jbuf_addc(out, ']') != 0) return -1;

    if (cap->prefix_pool_stats) {
        const PsPrefixPoolStats *ps = cap->prefix_pool_stats;
        if (ps_jbuf_addf(out,
                         ",\"prefix_pool_stats\":{"
                         "\"max_slots\":%d,\"max_tokens\":%d,\"active_slots\":%d,"
                         "\"g1_slots\":%d,\"g2_slots\":%d,"
                         "\"g1_budget_mb\":%" PRId64 ",\"g2_budget_mb\":%" PRId64 ","
                         "\"g1_used_mb\":%" PRId64 ",\"g2_used_mb\":%" PRId64 ","
                         "\"g1_hits\":%" PRIu64 ",\"g2_hits\":%" PRIu64 ",\"misses\":%" PRIu64 ","
                         "\"g1_demotions\":%" PRIu64 ",\"g2_promotions\":%" PRIu64 ","
                         "\"evictions\":%" PRIu64 ",\"ttl_sweeps\":%" PRIu64 ",\"zdr_zeroings\":%" PRIu64 ","
                         "\"last_g1_restore_ms\":%.3f,\"last_g2_restore_ms\":%.3f}",
                         ps->max_slots,
                         ps->max_tokens,
                         ps->active_slots,
                         ps->g1_slots,
                         ps->g2_slots,
                         ps->g1_budget_mb,
                         ps->g2_budget_mb,
                         ps->g1_used_bytes / (1024LL * 1024LL),
                         ps->g2_used_bytes / (1024LL * 1024LL),
                         ps->g1_hits,
                         ps->g2_hits,
                         ps->misses,
                         ps->g1_demotions,
                         ps->g2_promotions,
                         ps->evictions,
                         ps->ttl_sweeps,
                         ps->zdr_zeroings,
                         ps->last_g1_restore_ms,
                         ps->last_g2_restore_ms) != 0) {
            return -1;
        }
    }
    return 0;
}
