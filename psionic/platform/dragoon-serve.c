/* Firm reason: 5 (zero-Python C11 HTTP/1.1 server & CLI for psionic-dragoon-serve on port :8095:
   GET /health, POST /v1/dragoon/compact, POST /v1/dragoon/apply, and --self-test / --bench). */
#define _GNU_SOURCE 1
#define _DEFAULT_SOURCE 1
#define _DARWIN_C_SOURCE 1
#if !defined(__APPLE__)
#define _POSIX_C_SOURCE 200809L
#endif

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <sys/socket.h>
#include <time.h>

static double dg_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

#include "dragoon-model.h"
#include "dragoon-prompt.h"

#define DG_MAX_BODY (4 * 1024 * 1024)

static volatile sig_atomic_t g_stop = 0;
static void dg_on_sig(int sig) { (void)sig; g_stop = 1; }

typedef struct {
    DgBpe    bpe;
    DgModel  compact;
    DgModel  apply;
    DgModel  tassadar;
    DgModel  ui_cmd;
    DgEngine engine;
    int      default_ffn_width;
    int      last_model_kind; /* 0=none, 1=compact, 2=apply, 3=tassadar, 4=ui_cmd */
    int      evict_inactive;
    pthread_mutex_t mu;
} DgServer;

static void dg_evict_others_locked(DgServer *srv, int active_kind) {
    if (!srv->evict_inactive) {
        srv->last_model_kind = active_kind;
        return;
    }
    if (srv->last_model_kind == 1 && active_kind != 1 && srv->compact.loaded) {
        dg_model_evict_pages(&srv->compact);
    }
    if (srv->last_model_kind == 2 && active_kind != 2 && srv->apply.loaded) {
        dg_model_evict_pages(&srv->apply);
    }
    if (srv->last_model_kind == 3 && active_kind != 3 && srv->tassadar.loaded) {
        dg_model_evict_pages(&srv->tassadar);
    }
    if (srv->last_model_kind == 4 && active_kind != 4 && srv->ui_cmd.loaded) {
        dg_model_evict_pages(&srv->ui_cmd);
    }
    srv->last_model_kind = active_kind;
}

/* ============================================================================
   1. Minimal Strict JSON String/Int Extractor & Escaper
   ============================================================================ */

static int dg_hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static size_t dg_utf8_encode(uint32_t cp, char out[4]) {
    if (cp <= 0x7F) { out[0] = (char)cp; return 1; }
    if (cp <= 0x7FF) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp <= 0xFFFF) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = (char)(0xF0 | (cp >> 18));
    out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}

/* Locate top-level JSON key (skips string literals properly so nested values don't false-match). */
static const char *dg_json_find_top(const char *json, size_t len, const char *key) {
    size_t kl = strlen(key);
    int depth = 0;
    size_t i = 0;
    while (i < len) {
        char c = json[i];
        if (c == '{' || c == '[') { depth++; i++; continue; }
        if (c == '}' || c == ']') { depth--; i++; continue; }
        if (c == '"') {
            size_t start = i + 1;
            i++;
            while (i < len && json[i] != '"') {
                if (json[i] == '\\' && i + 1 < len) i += 2;
                else i++;
            }
            size_t slen = i - start;
            if (i < len) i++;
            if (depth == 1 && slen == kl && memcmp(json + start, key, kl) == 0) {
                size_t q = i;
                while (q < len && (json[q] == ' ' || json[q] == '\t' || json[q] == '\r' || json[q] == '\n')) q++;
                if (q < len && json[q] == ':') {
                    q++;
                    while (q < len && (json[q] == ' ' || json[q] == '\t' || json[q] == '\r' || json[q] == '\n')) q++;
                    return json + q;
                }
            }
            continue;
        }
        i++;
    }
    return NULL;
}

static char *dg_json_get_string(const char *json, size_t len, const char *key, size_t *out_len) {
    const char *p = dg_json_find_top(json, len, key);
    const char *end = json + len;
    if (!p || p >= end || *p != '"') return NULL;
    p++;
    size_t cap = 256;
    char *buf = (char *)malloc(cap);
    if (!buf) return NULL;
    size_t u = 0;
    while (p < end && *p != '"') {
        if (u + 8 >= cap) {
            cap *= 2;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); return NULL; }
            buf = nb;
        }
        if (*p == '\\' && p + 1 < end) {
            p++;
            switch (*p) {
                case '"':  buf[u++] = '"'; p++; break;
                case '\\': buf[u++] = '\\'; p++; break;
                case '/':  buf[u++] = '/'; p++; break;
                case 'b':  buf[u++] = '\b'; p++; break;
                case 'f':  buf[u++] = '\f'; p++; break;
                case 'n':  buf[u++] = '\n'; p++; break;
                case 'r':  buf[u++] = '\r'; p++; break;
                case 't':  buf[u++] = '\t'; p++; break;
                case 'u':
                    if (p + 4 < end) {
                        int h0 = dg_hex_val(p[1]), h1 = dg_hex_val(p[2]),
                            h2 = dg_hex_val(p[3]), h3 = dg_hex_val(p[4]);
                        if (h0 >= 0 && h1 >= 0 && h2 >= 0 && h3 >= 0) {
                            uint32_t cp = (uint32_t)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                            p += 5;
                            if (cp >= 0xD800 && cp <= 0xDBFF && p + 5 < end && p[0] == '\\' && p[1] == 'u') {
                                int l0 = dg_hex_val(p[2]), l1 = dg_hex_val(p[3]),
                                    l2 = dg_hex_val(p[4]), l3 = dg_hex_val(p[5]);
                                if (l0 >= 0 && l1 >= 0 && l2 >= 0 && l3 >= 0) {
                                    uint32_t lo = (uint32_t)((l0 << 12) | (l1 << 8) | (l2 << 4) | l3);
                                    if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                        cp = 0x10000U + (((cp - 0xD800U) << 10) | (lo - 0xDC00U));
                                        p += 6;
                                    }
                                }
                            }
                            char u8[4];
                            size_t ul = dg_utf8_encode(cp, u8);
                            memcpy(buf + u, u8, ul);
                            u += ul;
                            break;
                        }
                    }
                    buf[u++] = 'u'; p++; break;
                default: buf[u++] = *p; p++; break;
            }
        } else {
            buf[u++] = *p++;
        }
    }
    buf[u] = '\0';
    if (out_len) *out_len = u;
    return buf;
}

static int dg_json_get_int(const char *json, size_t len, const char *key, int fallback) {
    const char *p = dg_json_find_top(json, len, key);
    if (!p) return fallback;
    char *ep = NULL;
    long v = strtol(p, &ep, 10);
    return (ep != p) ? (int)v : fallback;
}

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} DgBuf;

static void dg_buf_init(DgBuf *b, size_t cap) {
    b->data = (char *)malloc(cap);
    b->len  = 0;
    b->cap  = b->data ? cap : 0;
    if (b->data) b->data[0] = '\0';
}

static void dg_buf_reserve(DgBuf *b, size_t add) {
    if (b->len + add + 1 <= b->cap) return;
    size_t ncap = (b->cap ? b->cap : 256) * 2;
    while (ncap < b->len + add + 1) ncap *= 2;
    char *nd = (char *)realloc(b->data, ncap);
    if (!nd) return;
    b->data = nd;
    b->cap  = ncap;
}

static void dg_buf_append(DgBuf *b, const char *s, size_t n) {
    dg_buf_reserve(b, n);
    if (b->len + n + 1 > b->cap) return;
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static void dg_buf_printf(DgBuf *b, const char *fmt, ...) {
    char tmp[1024];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n > 0) dg_buf_append(b, tmp, (size_t)n < sizeof(tmp) ? (size_t)n : sizeof(tmp) - 1);
}

static void dg_buf_json_str(DgBuf *b, const char *s, size_t n) {
    dg_buf_append(b, "\"", 1);
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"':  dg_buf_append(b, "\\\"", 2); break;
            case '\\': dg_buf_append(b, "\\\\", 2); break;
            case '\b': dg_buf_append(b, "\\b", 2); break;
            case '\f': dg_buf_append(b, "\\f", 2); break;
            case '\n': dg_buf_append(b, "\\n", 2); break;
            case '\r': dg_buf_append(b, "\\r", 2); break;
            case '\t': dg_buf_append(b, "\\t", 2); break;
            default:
                if (c < 0x20) {
                    char esc[8];
                    snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)c);
                    dg_buf_append(b, esc, 6);
                } else {
                    char ch = (char)c;
                    dg_buf_append(b, &ch, 1);
                }
                break;
        }
    }
    dg_buf_append(b, "\"", 1);
}

/* ============================================================================
   2. HTTP Handlers: /health, /v1/dragoon/compact, /v1/dragoon/apply
   ============================================================================ */

static void dg_send_http(int fd, int status, const char *status_text, const char *body, size_t blen) {
    char hdr[512];
    int hl = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n",
        status, status_text, blen);
    size_t sent = 0;
    while (sent < (size_t)hl) {
        ssize_t w = write(fd, hdr + sent, (size_t)hl - sent);
        if (w <= 0) return;
        sent += (size_t)w;
    }
    sent = 0;
    while (sent < blen) {
        ssize_t w = write(fd, body + sent, blen - sent);
        if (w <= 0) return;
        sent += (size_t)w;
    }
}

static void dg_handle_health(DgServer *srv, int fd) {
    DgBuf b;
    dg_buf_init(&b, 1280);
    dg_buf_printf(&b,
        "{\"ok\":true,\"status\":\"ok\",\"service\":\"psionic-dragoon-serve\","
        "\"backend\":\"%s\",\"ffnWidth\":%d,\"rssMb\":%.1f,\"zbpeSha256\":\"%s\","
        "\"tassadar\":%s,"
        "\"models\":{\"compact\":{\"loaded\":%s,\"sha256\":\"%s\"},"
        "\"apply\":{\"loaded\":%s,\"sha256\":\"%s\"},"
        "\"tassadar\":{\"loaded\":%s,\"sha256\":\"%s\"},"
        "\"uiCmd\":{\"loaded\":%s,\"sha256\":\"%s\"}}}",
        dg_backend_name(), srv->default_ffn_width, dg_rss_mb(), srv->bpe.sha256_hex,
        srv->tassadar.loaded ? "true" : "false",
        srv->compact.loaded ? "true" : "false", srv->compact.sha256_hex,
        srv->apply.loaded ? "true" : "false", srv->apply.sha256_hex,
        srv->tassadar.loaded ? "true" : "false", srv->tassadar.sha256_hex,
        srv->ui_cmd.loaded ? "true" : "false", srv->ui_cmd.sha256_hex);
    dg_send_http(fd, 200, "OK", b.data, b.len);
    free(b.data);
}

static void dg_handle_compact(DgServer *srv, int fd, const char *body, size_t blen) {
    if (!srv->compact.loaded) {
        const char *err = "{\"error\":\"compact_model_not_loaded\"}";
        dg_send_http(fd, 503, "Service Unavailable", err, strlen(err));
        return;
    }
    size_t goal_len = 0, raw_len = 0;
    char *goal = dg_json_get_string(body, blen, "goal", &goal_len);
    if (!goal) goal = dg_json_get_string(body, blen, "command", &goal_len);
    char *raw = dg_json_get_string(body, blen, "toolOutput", &raw_len);
    if (!raw) raw = dg_json_get_string(body, blen, "raw", &raw_len);
    if (!raw) {
        free(goal);
        const char *err = "{\"error\":\"missing_toolOutput\"}";
        dg_send_http(fd, 400, "Bad Request", err, strlen(err));
        return;
    }

    int req_w = dg_json_get_int(body, blen, "ffnWidth", 0);
    int64_t ffn_w = dq8_admit_ffn_width(req_w, srv->default_ffn_width);
    if (ffn_w < 0) {
        free(goal); free(raw);
        const char *err = "{\"error\":\"invalid_ffnWidth\"}";
        dg_send_http(fd, 400, "Bad Request", err, strlen(err));
        return;
    }
    int max_tokens = dg_json_get_int(body, blen, "maxTokens", 128);
    if (max_tokens < 8) max_tokens = 8;
    if (max_tokens > 256) max_tokens = 256;

    double t_start = dg_now_ms();
    int raw_toks = 0;
    char *window = dg_condense_log_window(&srv->bpe, raw, raw_len, 460, &raw_toks);

    int32_t prompt[640];
    int n = 0;
    prompt[n++] = DG_TOK_GOAL;
    char hdr[256];
    int hl = snprintf(hdr, sizeof(hdr), "COMPACT | %.180s\n", (goal && goal[0]) ? goal : "command");
    n += dg_bpe_encode(&srv->bpe, hdr, (size_t)hl, prompt + n, 48);
    prompt[n++] = DG_TOK_TOOL_OUT;
    if (window) n += dg_bpe_encode(&srv->bpe, window, strlen(window), prompt + n, 460);
    prompt[n++] = DG_TOK_SEP;

    int32_t out_toks[256];
    DgGenStats st;
    memset(&st, 0, sizeof(st));

    pthread_mutex_lock(&srv->mu);
    dg_evict_others_locked(srv, 1);
    int n_out = dg_generate(&srv->engine, &srv->compact, prompt, n, max_tokens, 640, (int)ffn_w, out_toks, &st);
    pthread_mutex_unlock(&srv->mu);

    size_t dcap = (size_t)n_out * 64 + 64;
    char *dec = (char *)malloc(dcap);
    size_t dlen = dec ? dg_bpe_decode(&srv->bpe, out_toks, n_out, dec, dcap) : 0;
    int verb_app = 0, hall_drop = 0;
    char *verified = dg_verify_verbatim_errors(raw, raw_len, dec ? dec : "", dlen, &verb_app, &hall_drop);
    double total_ms = dg_now_ms() - t_start;
    double tps = (st.decode_ms > 0.01 && n_out > 1) ? ((double)(n_out - 1) * 1000.0 / st.decode_ms) : 0.0;

    DgBuf out;
    dg_buf_init(&out, (verified ? strlen(verified) : 0) + 512);
    dg_buf_append(&out, "{\"compacted\":", 13);
    dg_buf_json_str(&out, verified ? verified : "", verified ? strlen(verified) : 0);
    dg_buf_printf(&out,
        ",\"inputTokens\":%d,\"rawInputTokens\":%d,\"outputTokens\":%d,"
        "\"ffnWidth\":%d,\"prefillMs\":%.2f,\"decodeMs\":%.2f,\"latencyMs\":%.2f,"
        "\"tokPerSec\":%.1f,\"verbatimAppended\":%d,\"hallucinatedDropped\":%d}",
        n, raw_toks, n_out, (int)ffn_w, st.prefill_ms, st.decode_ms, total_ms, tps, verb_app, hall_drop);

    dg_send_http(fd, 200, "OK", out.data, out.len);
    free(out.data); free(verified); free(dec); free(window); free(raw); free(goal);
}

static void dg_handle_apply(DgServer *srv, int fd, const char *body, size_t blen) {
    if (!srv->apply.loaded) {
        const char *err = "{\"error\":\"apply_model_not_loaded\"}";
        dg_send_http(fd, 503, "Service Unavailable", err, strlen(err));
        return;
    }
    size_t orig_len = 0, sk_len = 0, lang_len = 0, goal_len = 0;
    char *orig = dg_json_get_string(body, blen, "originalFile", &orig_len);
    char *sk   = dg_json_get_string(body, blen, "editSketch", &sk_len);
    char *lang = dg_json_get_string(body, blen, "language", &lang_len);
    if (!lang) lang = dg_json_get_string(body, blen, "file", &lang_len);
    char *goal = dg_json_get_string(body, blen, "goal", &goal_len);
    if (!orig || !sk) {
        free(orig); free(sk); free(lang); free(goal);
        const char *err = "{\"error\":\"missing_originalFile_or_editSketch\"}";
        dg_send_http(fd, 400, "Bad Request", err, strlen(err));
        return;
    }

    int req_w = dg_json_get_int(body, blen, "ffnWidth", 0);
    int64_t ffn_w = dq8_admit_ffn_width(req_w, srv->default_ffn_width);
    if (ffn_w < 0) {
        free(orig); free(sk); free(lang); free(goal);
        const char *err = "{\"error\":\"invalid_ffnWidth\"}";
        dg_send_http(fd, 400, "Bad Request", err, strlen(err));
        return;
    }
    int max_tokens = dg_json_get_int(body, blen, "maxTokens", 512);
    if (max_tokens < 16) max_tokens = 16;
    if (max_tokens > 640) max_tokens = 640;

    double t_start = dg_now_ms();
    char *merged = NULL;
    size_t mlen = 0;
    int windowed = 0, hunks = 0;
    DgGenStats st;
    memset(&st, 0, sizeof(st));

    pthread_mutex_lock(&srv->mu);
    dg_evict_others_locked(srv, 2);
    int rc = dg_apply_edit(&srv->engine, &srv->apply, &srv->bpe,
                           lang, goal, orig, orig_len, sk, sk_len,
                           max_tokens, (int)ffn_w, &merged, &mlen, &windowed, &hunks, &st);
    pthread_mutex_unlock(&srv->mu);

    if (rc == -2) {
        const char *err = "{\"error\":\"anchor_not_found\"}";
        dg_send_http(fd, 422, "Unprocessable Entity", err, strlen(err));
    } else if (rc != 0 || !merged) {
        const char *err = "{\"error\":\"apply_failed\"}";
        dg_send_http(fd, 500, "Internal Server Error", err, strlen(err));
    } else {
        double total_ms = dg_now_ms() - t_start;
        double tps = (st.decode_ms > 0.01 && st.output_tokens > 1)
            ? ((double)(st.output_tokens - 1) * 1000.0 / st.decode_ms) : 0.0;
        DgBuf out;
        dg_buf_init(&out, mlen + 512);
        dg_buf_append(&out, "{\"merged\":", 10);
        dg_buf_json_str(&out, merged, mlen);
        dg_buf_printf(&out,
            ",\"inputTokens\":%d,\"outputTokens\":%d,\"ffnWidth\":%d,"
            "\"prefillMs\":%.2f,\"decodeMs\":%.2f,\"latencyMs\":%.2f,"
            "\"tokPerSec\":%.1f,\"windowed\":%s,\"hunksApplied\":%d}",
            st.prompt_tokens, st.output_tokens, (int)ffn_w,
            st.prefill_ms, st.decode_ms, total_ms, tps,
            windowed ? "true" : "false", hunks);
        dg_send_http(fd, 200, "OK", out.data, out.len);
        free(out.data);
    }
    free(merged); free(orig); free(sk); free(lang); free(goal);
}

static size_t dg_extract_tassadar_asm_span(const char *raw, size_t rlen, const char **out_start) {
    const char *open_tag = strstr(raw, "<exec_call>");
    if (open_tag) {
        const char *s = open_tag + strlen("<exec_call>");
        const char *close_tag = strstr(s, "</exec_call>");
        const char *e = close_tag ? close_tag : (raw + rlen);
        while (s < e && (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n')) s++;
        while (e > s && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\n')) e--;
        *out_start = s;
        return (size_t)(e - s);
    }
    const char *s = raw;
    const char *e = raw + rlen;
    while (s < e && (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n')) s++;
    while (e > s && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\n')) e--;
    *out_start = s;
    return (size_t)(e - s);
}

static int dg_encode_tassadar_prompt(
    const DgBpe *bpe,
    const char *domain,
    const char *task_prompt,
    size_t task_len,
    const char *bind_summary,
    size_t bind_len,
    int32_t *out_ids,
    int max_ids
) {
    const char *dom = (domain && domain[0]) ? domain : "w4_general_vm";
    int n = 0;
    /* Canonical Dragoon-Tassadar v4 BPE framing:
       <GOAL> COMPACT | TASSADAR_ASM_V4 | <domain>\n <TOOL_OUT> <prompt> <SEP> */
    if (n < max_ids) out_ids[n++] = DG_TOK_GOAL;
    char hdr[256];
    int hl = snprintf(hdr, sizeof(hdr), "COMPACT | TASSADAR_ASM_V4 | %.180s\n", dom);
    n += dg_bpe_encode(bpe, hdr, (size_t)hl, out_ids + n, (max_ids - n > 64) ? 64 : (max_ids - n));
    if (n < max_ids) out_ids[n++] = DG_TOK_TOOL_OUT;
    if (bind_summary && bind_len > 0 && n < max_ids - 8) {
        n += dg_bpe_encode(bpe, bind_summary, bind_len, out_ids + n, (max_ids - n) / 3);
        const char *nl = "\n";
        n += dg_bpe_encode(bpe, nl, 1, out_ids + n, max_ids - n - 2);
    }
    if (n < max_ids - 2) {
        n += dg_bpe_encode(bpe, task_prompt, task_len, out_ids + n, max_ids - n - 2);
    }
    if (n < max_ids) out_ids[n++] = DG_TOK_SEP;
    return n;
}

static void dg_handle_tassadar(DgServer *srv, int fd, const char *body, size_t blen) {
    if (!srv->tassadar.loaded) {
        const char *err = "{\"error\":\"tassadar_model_not_loaded\"}";
        dg_send_http(fd, 503, "Service Unavailable", err, strlen(err));
        return;
    }
    size_t prompt_len = 0, domain_len = 0, bind_len = 0;
    char *prompt_txt = dg_json_get_string(body, blen, "prompt", &prompt_len);
    if (!prompt_txt) prompt_txt = dg_json_get_string(body, blen, "task", &prompt_len);
    if (!prompt_txt) prompt_txt = dg_json_get_string(body, blen, "raw", &prompt_len);
    if (!prompt_txt || prompt_len == 0) {
        free(prompt_txt);
        const char *err = "{\"error\":\"missing_prompt\"}";
        dg_send_http(fd, 400, "Bad Request", err, strlen(err));
        return;
    }
    char *domain = dg_json_get_string(body, blen, "domain", &domain_len);
    char *bind_summary = dg_json_get_string(body, blen, "bindSummary", &bind_len);

    int req_w = dg_json_get_int(body, blen, "ffnWidth", 0);
    if (req_w == 0) req_w = dg_json_get_int(body, blen, "width", 0);
    int64_t ffn_w = dq8_admit_ffn_width(req_w, srv->default_ffn_width);
    if (ffn_w < 0) {
        free(prompt_txt); free(domain); free(bind_summary);
        const char *err = "{\"error\":\"invalid_ffnWidth\"}";
        dg_send_http(fd, 400, "Bad Request", err, strlen(err));
        return;
    }
    int max_tokens = dg_json_get_int(body, blen, "maxTokens", 768);
    if (max_tokens < 16) max_tokens = 16;
    if (max_tokens > 1024) max_tokens = 1024;

    double t_start = dg_now_ms();
    int32_t prompt_ids[768];
    int n_in = dg_encode_tassadar_prompt(
        &srv->bpe, domain, prompt_txt, prompt_len, bind_summary, bind_len, prompt_ids, 768);

    int32_t out_toks[1024];
    DgGenStats st;
    memset(&st, 0, sizeof(st));

    pthread_mutex_lock(&srv->mu);
    dg_evict_others_locked(srv, 3);
    int n_out = dg_generate(
        &srv->engine, &srv->tassadar, prompt_ids, n_in, max_tokens, 1280, (int)ffn_w, out_toks, &st);
    pthread_mutex_unlock(&srv->mu);

    size_t dcap = (size_t)n_out * 64 + 128;
    char *dec = (char *)malloc(dcap);
    size_t dlen = dec ? dg_bpe_decode(&srv->bpe, out_toks, n_out, dec, dcap) : 0;
    if (dec) dec[dlen] = '\0';

    const char *asm_ptr = dec ? dec : "";
    size_t asm_len = dec ? dg_extract_tassadar_asm_span(dec, dlen, &asm_ptr) : 0;
    double total_ms = dg_now_ms() - t_start;
    double tps = (st.decode_ms > 0.01 && n_out > 1) ? ((double)(n_out - 1) * 1000.0 / st.decode_ms) : 0.0;

    DgBuf out;
    dg_buf_init(&out, dlen * 2 + asm_len * 2 + 512);
    dg_buf_append(&out, "{\"ok\":true,\"asm\":", 17);
    dg_buf_json_str(&out, asm_ptr, asm_len);
    dg_buf_append(&out, ",\"program\":", 11);
    dg_buf_json_str(&out, asm_ptr, asm_len);
    dg_buf_append(&out, ",\"execCallXml\":\"<exec_call>", 27);
    for (size_t i = 0; i < asm_len; i++) {
        unsigned char c = (unsigned char)asm_ptr[i];
        if (c == '"') dg_buf_append(&out, "\\\"", 2);
        else if (c == '\\') dg_buf_append(&out, "\\\\", 2);
        else if (c == '\n') dg_buf_append(&out, "\\n", 2);
        else if (c == '\r') dg_buf_append(&out, "\\r", 2);
        else if (c == '\t') dg_buf_append(&out, "\\t", 2);
        else { char ch = (char)c; dg_buf_append(&out, &ch, 1); }
    }
    dg_buf_append(&out, "</exec_call>\",\"raw\":", 20);
    dg_buf_json_str(&out, dec ? dec : "", dlen);
    dg_buf_printf(&out,
        ",\"width\":%d,\"ffnWidth\":%d,\"inputTokens\":%d,\"outputTokens\":%d,"
        "\"prefillMs\":%.2f,\"decodeMs\":%.2f,\"latencyMs\":%.2f,\"tokPerSec\":%.1f}",
        (int)ffn_w, (int)ffn_w, n_in, n_out, st.prefill_ms, st.decode_ms, total_ms, tps);

    dg_send_http(fd, 200, "OK", out.data, out.len);
    free(out.data); free(dec); free(prompt_txt); free(domain); free(bind_summary);
}

static void dg_handle_ui_cmd(DgServer *srv, int fd, const char *body, size_t blen) {
    if (!srv->ui_cmd.loaded) {
        const char *err = "{\"error\":\"ui_cmd_model_not_loaded\"}";
        dg_send_http(fd, 503, "Service Unavailable", err, strlen(err));
        return;
    }
    size_t raw_len = 0, goal_len = 0, surf_len = 0, utt_len = 0, scene_len = 0;
    char *raw_prompt = dg_json_get_string(body, blen, "rawPrompt", &raw_len);
    char *goal_txt = dg_json_get_string(body, blen, "goal", &goal_len);
    char *surface = dg_json_get_string(body, blen, "surface", &surf_len);
    char *utterance = dg_json_get_string(body, blen, "utterance", &utt_len);
    if (!utterance) utterance = dg_json_get_string(body, blen, "normalizedUtterance", &utt_len);
    char *scene_txt = dg_json_get_string(body, blen, "sceneText", &scene_len);
    if (!scene_txt) scene_txt = dg_json_get_string(body, blen, "before", &scene_len);

    if ((!raw_prompt || raw_len == 0) && (!goal_txt || goal_len == 0) && (!utterance || utt_len == 0)) {
        free(raw_prompt); free(goal_txt); free(surface); free(utterance); free(scene_txt);
        const char *err = "{\"error\":\"missing_utterance_or_goal\"}";
        dg_send_http(fd, 400, "Bad Request", err, strlen(err));
        return;
    }

    int req_w = dg_json_get_int(body, blen, "ffnWidth", 0);
    if (req_w == 0) req_w = dg_json_get_int(body, blen, "width", 0);
    int64_t ffn_w = dq8_admit_ffn_width(req_w, srv->default_ffn_width);
    if (ffn_w < 0) {
        free(raw_prompt); free(goal_txt); free(surface); free(utterance); free(scene_txt);
        const char *err = "{\"error\":\"invalid_ffnWidth\"}";
        dg_send_http(fd, 400, "Bad Request", err, strlen(err));
        return;
    }
    int max_tokens = dg_json_get_int(body, blen, "maxTokens", 200);
    if (max_tokens < 16) max_tokens = 16;
    if (max_tokens > 384) max_tokens = 384;
    int max_ctx = dg_json_get_int(body, blen, "maxCtx", (raw_prompt && raw_len > 0) ? 512 : 1024);
    if (max_ctx < 256) max_ctx = 256;
    if (max_ctx > 1024) max_ctx = 1024;

    double t_start = dg_now_ms();
    int32_t prompt_ids[804];
    int n_in = 0;
    if (raw_prompt && raw_len > 0) {
        int cap_in = max_ctx - 32;
        if (cap_in > 804) cap_in = 804;
        n_in = dg_bpe_encode(&srv->bpe, raw_prompt, raw_len, prompt_ids, cap_in);
    } else {
        char goal_buf[360];
        if (goal_txt && goal_len > 0) {
            size_t gl = goal_len > 320 ? 320 : goal_len;
            memcpy(goal_buf, goal_txt, gl);
            goal_buf[gl] = '\0';
        } else {
            const char *sf = (surface && surf_len > 0) ? surface : "desktop_3d";
            snprintf(goal_buf, sizeof(goal_buf), "UI_CMD | %.32s | %.280s", sf, utterance ? utterance : "");
        }
        size_t sl = (scene_txt && scene_len > 0) ? (scene_len > 1800 ? 1800 : scene_len) : 0;
        size_t pcap = strlen(goal_buf) + sl + 64;
        char *prompt = (char *)malloc(pcap);
        int plen = snprintf(prompt, pcap, "UI_JARVIS\nGOAL: %s\nSCENE:\n%.*s\nPLAN:\n",
                            goal_buf, (int)sl, scene_txt ? scene_txt : "");
        n_in = dg_bpe_encode(&srv->bpe, prompt, (size_t)(plen > 0 ? plen : 0), prompt_ids, 804);
        free(prompt);
    }

    int32_t out_toks[384];
    DgGenStats st;
    memset(&st, 0, sizeof(st));

    pthread_mutex_lock(&srv->mu);
    dg_evict_others_locked(srv, 4);
    int n_out = dg_generate(
        &srv->engine, &srv->ui_cmd, prompt_ids, n_in, max_tokens, max_ctx, (int)ffn_w, out_toks, &st);
    pthread_mutex_unlock(&srv->mu);

    size_t dcap = (size_t)n_out * 64 + 128;
    char *dec = (char *)malloc(dcap);
    size_t dlen = dec ? dg_bpe_decode(&srv->bpe, out_toks, n_out, dec, dcap) : 0;
    if (dec) dec[dlen] = '\0';

    double total_ms = dg_now_ms() - t_start;
    double tps = (st.decode_ms > 0.01 && n_out > 1) ? ((double)(n_out - 1) * 1000.0 / st.decode_ms) : 0.0;

    DgBuf out;
    dg_buf_init(&out, dlen * 2 + 384);
    dg_buf_append(&out, "{\"ok\":true,\"output\":", 20);
    dg_buf_json_str(&out, dec ? dec : "", dlen);
    dg_buf_printf(&out,
        ",\"width\":%d,\"ffnWidth\":%d,\"inputTokens\":%d,\"outputTokens\":%d,"
        "\"prefillMs\":%.2f,\"decodeMs\":%.2f,\"latencyMs\":%.2f,\"tokPerSec\":%.1f,\"rssMb\":%.1f}",
        (int)ffn_w, (int)ffn_w, n_in, n_out, st.prefill_ms, st.decode_ms, total_ms, tps, dg_rss_mb());

    dg_send_http(fd, 200, "OK", out.data, out.len);
    free(out.data); free(dec); free(raw_prompt); free(goal_txt); free(surface); free(utterance); free(scene_txt);
}

static void dg_handle_conn(DgServer *srv, int cfd) {
    struct timeval tv = {30, 0};
    setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    size_t cap = 65536, used = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) { close(cfd); return; }

    size_t hdr_end = 0;
    size_t content_len = 0;
    for (;;) {
        if (used + 4096 >= cap) {
            if (cap >= DG_MAX_BODY + 8192) { free(buf); close(cfd); return; }
            cap *= 2;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); close(cfd); return; }
            buf = nb;
        }
        ssize_t r = read(cfd, buf + used, cap - used - 1);
        if (r <= 0) break;
        used += (size_t)r;
        buf[used] = '\0';
        if (hdr_end == 0) {
            char *he = strstr(buf, "\r\n\r\n");
            if (he) {
                hdr_end = (size_t)(he - buf) + 4;
                for (char *p = buf; p < he; p++) {
                    if (strncasecmp(p, "Content-Length:", 15) == 0) {
                        content_len = (size_t)strtoull(p + 15, NULL, 10);
                        break;
                    }
                }
                if (content_len > DG_MAX_BODY) { free(buf); close(cfd); return; }
            }
        }
        if (hdr_end > 0 && used >= hdr_end + content_len) break;
    }

    if (hdr_end == 0) { free(buf); close(cfd); return; }

    char method[16] = {0}, path[256] = {0};
    sscanf(buf, "%15s %255s", method, path);
    char *q = strchr(path, '?');
    if (q) *q = '\0';

    const char *body = buf + hdr_end;
    size_t blen = (used >= hdr_end) ? (used - hdr_end) : 0;
    if (content_len > 0 && content_len < blen) blen = content_len;

    if (strcmp(method, "GET") == 0 && (strcmp(path, "/health") == 0 || strcmp(path, "/server_info") == 0)) {
        dg_handle_health(srv, cfd);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/dragoon/compact") == 0) {
        dg_handle_compact(srv, cfd, body, blen);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/dragoon/apply") == 0) {
        dg_handle_apply(srv, cfd, body, blen);
    } else if (strcmp(method, "POST") == 0 &&
               (strcmp(path, "/v1/tassadar") == 0 || strcmp(path, "/v1/dragoon/tassadar") == 0)) {
        dg_handle_tassadar(srv, cfd, body, blen);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/dragoon/ui-cmd") == 0) {
        dg_handle_ui_cmd(srv, cfd, body, blen);
    } else {
        const char *err = "{\"error\":\"not_found\"}";
        dg_send_http(cfd, 404, "Not Found", err, strlen(err));
    }

    free(buf);
    close(cfd);
}

/* ============================================================================
   3. Built-in Self-Test & CLI Entrypoint
   ============================================================================ */

static int dg_run_self_test(DgServer *srv) {
    /* 1. Verify lossless BPE round-trip */
    const char *probe = "FAILED tests/test_wal.py::test_x - AssertionError: 5 != 7\n\x1b[31merr\x1b[0m\n";
    int32_t ids[256];
    int nt = dg_bpe_encode(&srv->bpe, probe, strlen(probe), ids, 256);
    char dec[512];
    dg_bpe_decode(&srv->bpe, ids, nt, dec, sizeof(dec));
    if (strcmp(probe, dec) != 0) {
        fprintf(stderr, "[self-test] FAIL: BPE round-trip mismatch\n");
        return 1;
    }
    fprintf(stderr, "[self-test] PASS: BPE round-trip (%d tokens, sha=%.16s)\n", nt, srv->bpe.sha256_hex);

    if (srv->compact.loaded) {
        const char *raw = "collecting ... collected 12 items\n"
                          "tests/test_wal_recovery.py ..........F.\n"
                          "FAILED tests/test_wal_recovery.py::test_recover_committed_frames - AssertionError: assert 5 == 7\n"
                          "1 failed, 11 passed in 0.42s\n";
        int32_t p[640], o[128];
        int pn = 0;
        p[pn++] = DG_TOK_GOAL;
        const char *hd = "COMPACT | pytest tests/test_wal_recovery.py\n";
        pn += dg_bpe_encode(&srv->bpe, hd, strlen(hd), p + pn, 48);
        p[pn++] = DG_TOK_TOOL_OUT;
        pn += dg_bpe_encode(&srv->bpe, raw, strlen(raw), p + pn, 460);
        p[pn++] = DG_TOK_SEP;
        int widths[2] = {DG_D_FF_HALF, DG_D_FF_FULL};
        for (int wi = 0; wi < 2; wi++) {
            DgGenStats st = {0};
            int no = dg_generate(&srv->engine, &srv->compact, p, pn, 96, 640, widths[wi], o, &st);
            char out[2048];
            dg_bpe_decode(&srv->bpe, o, no, out, sizeof(out));
            int verb_app = 0, hall_drop = 0;
            char *verified = dg_verify_verbatim_errors(raw, strlen(raw), out, strlen(out), &verb_app, &hall_drop);
            double tps = (st.decode_ms > 0.01 && no > 1) ? ((double)(no - 1) * 1000.0 / st.decode_ms) : 0.0;
            fprintf(stderr, "[self-test] compact width=%d in=%d out=%d prefill=%.1fms decode=%.1fms (%.1f tok/s) rss=%.1fMB\n  -> %s\n",
                    widths[wi], pn, no, st.prefill_ms, st.decode_ms, tps, dg_rss_mb(), verified ? verified : out);
            int ok = (verified && strstr(verified, "test_recover_committed_frames") != NULL);
            free(verified);
            if (!ok) {
                fprintf(stderr, "[self-test] FAIL: compact dropped test_recover_committed_frames at width=%d\n", widths[wi]);
                return 1;
            }
        }
    }

    if (srv->apply.loaded) {
        if (srv->compact.loaded) dg_model_evict_pages(&srv->compact);
        const char *before =
            "  type VerifiedMemoryFact\n"
            "} from \"./verifiedMemory.ts\"\n"
            "export {\n"
            "  makeOpenAgentsOpenCodeLayer,\n"
            "  OpenAgentsEngine,\n"
            "  parseModelRef,\n"
            "  parseSessionContextToAutonomousWakeups,\n"
            "  parseSessionContextToSubagentTranscript,\n"
            "  type EngineAutonomousWakeupTurn,\n"
            "  type EngineDiagnosticsSnapshot,\n"
            "  type EngineImageAttachment,\n"
            "  type EngineRecallPair\n"
            "}\n";
        const char *sketch =
            "   parseSessionContextToSubagentTranscript,\n"
            "+  type EngineActiveToolTelemetry,\n"
            "   type EngineAutonomousWakeupTurn,\n"
            "// ... existing code ...\n"
            "   type EngineImageAttachment,\n"
            "+  type EnginePipelineTelemetrySnapshot,\n"
            "   type EngineRecallPair\n";
        int widths[2] = {DG_D_FF_HALF, DG_D_FF_FULL};
        for (int wi = 0; wi < 2; wi++) {
            char *merged = NULL;
            size_t mlen = 0;
            int wnd = 0, hk = 0;
            DgGenStats st = {0};
            int rc = dg_apply_edit(&srv->engine, &srv->apply, &srv->bpe,
                                   "web/src/opencode/index.ts", "add telemetry type exports", before, strlen(before),
                                   sketch, strlen(sketch), 160, widths[wi], &merged, &mlen, &wnd, &hk, &st);
            double tps = (st.decode_ms > 0.01 && st.output_tokens > 1)
                ? ((double)(st.output_tokens - 1) * 1000.0 / st.decode_ms) : 0.0;
            fprintf(stderr, "[self-test] apply width=%d rc=%d out=%d prefill=%.1fms decode=%.1fms (%.1f tok/s) rss=%.1fMB\n  -> %s\n",
                    widths[wi], rc, st.output_tokens, st.prefill_ms, st.decode_ms, tps, dg_rss_mb(), merged ? merged : "(null)");
            int ok = (rc == 0 && merged && strstr(merged, "EngineActiveToolTelemetry") && strstr(merged, "EnginePipelineTelemetrySnapshot"));
            free(merged);
            if (!ok) {
                fprintf(stderr, "[self-test] FAIL: apply output mismatch at width=%d\n", widths[wi]);
                return 1;
            }
        }
    }
    if (srv->tassadar.loaded) {
        if (srv->compact.loaded) dg_model_evict_pages(&srv->compact);
        if (srv->apply.loaded) dg_model_evict_pages(&srv->apply);
        const char *tprompt = "Compute exact 3D integer dot product [7,10,21] . [13,6,17] in exec-vm-v1";
        int32_t tp[768], to[512];
        int tpn = dg_encode_tassadar_prompt(&srv->bpe, "w4_general_vm", tprompt, strlen(tprompt), NULL, 0, tp, 768);
        DgGenStats st = {0};
        int tno = dg_generate(&srv->engine, &srv->tassadar, tp, tpn, 256, 1280, DG_D_FF_HALF, to, &st);
        char tout[4096];
        size_t tlen = dg_bpe_decode(&srv->bpe, to, tno, tout, sizeof(tout));
        tout[tlen] = '\0';
        double tps = (st.decode_ms > 0.01 && tno > 1) ? ((double)(tno - 1) * 1000.0 / st.decode_ms) : 0.0;
        fprintf(stderr, "[self-test] tassadar width=%d in=%d out=%d prefill=%.1fms decode=%.1fms (%.1f tok/s) rss=%.1fMB\n  -> %s\n",
                DG_D_FF_HALF, tpn, tno, st.prefill_ms, st.decode_ms, tps, dg_rss_mb(), tout);
        if (strstr(tout, "mul") == NULL || strstr(tout, "out") == NULL) {
            fprintf(stderr, "[self-test] FAIL: tassadar output missing expected exec-vm-v1 ops\n");
            return 1;
        }
    }
    fprintf(stderr, "[self-test] ALL CHECKS PASSED (backend=%s)\n", dg_backend_name());
    return 0;
}

int main(int argc, char **argv) {
    const char *compact_path  = NULL;
    const char *apply_path    = NULL;
    const char *tassadar_path = NULL;
    const char *ui_cmd_path   = NULL;
    const char *zbpe_path     = NULL;
    const char *host          = "127.0.0.1";
    int port                  = 8095;
    int ffn_width             = DG_D_FF_HALF;
    int threads               = 0;
    int self_test             = 0;
    int evict_inactive        = 1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--compact-model") == 0 && i + 1 < argc) compact_path = argv[++i];
        else if (strcmp(argv[i], "--apply-model") == 0 && i + 1 < argc) apply_path = argv[++i];
        else if (strcmp(argv[i], "--tassadar-model") == 0 && i + 1 < argc) tassadar_path = argv[++i];
        else if (strcmp(argv[i], "--ui-cmd-model") == 0 && i + 1 < argc) ui_cmd_path = argv[++i];
        else if (strcmp(argv[i], "--zbpe") == 0 && i + 1 < argc) zbpe_path = argv[++i];
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ffn-width") == 0 && i + 1 < argc) ffn_width = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--self-test") == 0) self_test = 1;
        else if (strcmp(argv[i], "--keep-both-resident") == 0) evict_inactive = 0;
    }

    if (dq8_admit_ffn_width(ffn_width, DG_D_FF_HALF) < 0) {
        fprintf(stderr, "[dragoon] invalid --ffn-width %d (must be 1408 or 2816)\n", ffn_width);
        return 2;
    }

#if defined(_OPENMP)
    if (threads > 0) omp_set_num_threads(threads);
#else
    (void)threads;
#endif

    const char *home = getenv("HOME");
    char def_zbpe[512], def_compact[512], def_apply[512], def_tassadar[512];
    if (!zbpe_path && home) {
        snprintf(def_zbpe, sizeof(def_zbpe), "%s/.openagents/models/zealot-gate-96m-q8-v1/zealot-bpe-32k.zbpe", home);
        zbpe_path = def_zbpe;
    }
    if (!compact_path && !apply_path && !tassadar_path && home) {
        snprintf(def_compact, sizeof(def_compact), "%s/.openagents/models/dragoon-300m/oa.dragoon.compact-300m.v4.q8.dq8", home);
        if (access(def_compact, R_OK) != 0) {
            snprintf(def_compact, sizeof(def_compact), "%s/.openagents/models/dragoon-compact-300m-q8-v4/oa.dragoon.compact-300m.v4.q8.dq8", home);
        }
        snprintf(def_apply, sizeof(def_apply), "%s/.openagents/models/dragoon-apply-300m-q8-v2/oa.dragoon.apply-300m.v2.q8.dq8", home);
        snprintf(def_tassadar, sizeof(def_tassadar), "%s/.openagents/models/dragoon-300m/oa.dragoon.tassadar-300m.v4.q8.dq8", home);
        if (access(def_compact, R_OK) == 0) compact_path = def_compact;
        if (access(def_apply, R_OK) == 0) apply_path = def_apply;
        if (access(def_tassadar, R_OK) == 0) tassadar_path = def_tassadar;
    }

    DgServer *srv = (DgServer *)calloc(1, sizeof(DgServer));
    if (!srv) return 1;
    pthread_mutex_init(&srv->mu, NULL);
    srv->default_ffn_width = ffn_width;
    srv->evict_inactive    = evict_inactive;

    if (!zbpe_path || dg_bpe_load(&srv->bpe, zbpe_path) != 0) {
        fprintf(stderr, "[dragoon] failed to load zbpe: %s\n", zbpe_path ? zbpe_path : "(null)");
        return 1;
    }
    if (dg_engine_init(&srv->engine) != 0) {
        fprintf(stderr, "[dragoon] failed to init engine scratch\n");
        return 1;
    }
    if (compact_path && compact_path[0]) {
        if (dg_model_load(&srv->compact, compact_path) != 0) return 1;
        fprintf(stderr, "[dragoon] loaded compact sha=%.16s (%s)\n", srv->compact.sha256_hex, compact_path);
    }
    if (apply_path && apply_path[0]) {
        if (dg_model_load(&srv->apply, apply_path) != 0) return 1;
        fprintf(stderr, "[dragoon] loaded apply   sha=%.16s (%s)\n", srv->apply.sha256_hex, apply_path);
    }
    if (tassadar_path && tassadar_path[0]) {
        if (dg_model_load(&srv->tassadar, tassadar_path) != 0) return 1;
        fprintf(stderr, "[dragoon] loaded tassadar sha=%.16s (%s)\n", srv->tassadar.sha256_hex, tassadar_path);
    }
    if (ui_cmd_path && ui_cmd_path[0]) {
        if (dg_model_load(&srv->ui_cmd, ui_cmd_path) != 0) return 1;
        fprintf(stderr, "[dragoon] loaded ui_cmd   sha=%.16s (%s)\n", srv->ui_cmd.sha256_hex, ui_cmd_path);
    }
    if (srv->evict_inactive) {
        if (srv->apply.loaded) dg_model_evict_pages(&srv->apply);
        if (srv->tassadar.loaded) dg_model_evict_pages(&srv->tassadar);
        if (srv->ui_cmd.loaded) dg_model_evict_pages(&srv->ui_cmd);
    }

    if (self_test) {
        int rc = dg_run_self_test(srv);
        dg_model_free(&srv->compact);
        dg_model_free(&srv->apply);
        dg_model_free(&srv->tassadar);
        dg_model_free(&srv->ui_cmd);
        dg_engine_free(&srv->engine);
        dg_bpe_free(&srv->bpe);
        free(srv);
        return rc;
    }

    signal(SIGINT, dg_on_sig);
    signal(SIGTERM, dg_on_sig);
    signal(SIGPIPE, SIG_IGN);

    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) { perror("socket"); return 1; }
    int one = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        fprintf(stderr, "[dragoon] invalid host: %s\n", host);
        close(lfd);
        return 1;
    }
    if (bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) { perror("bind"); close(lfd); return 1; }
    if (listen(lfd, 32) != 0) { perror("listen"); close(lfd); return 1; }

    fprintf(stderr, "[dragoon] listening on http://%s:%d (backend=%s, ffnWidth=%d, rss=%.1fMB)\n",
            host, port, dg_backend_name(), ffn_width, dg_rss_mb());

    while (!g_stop) {
        int cfd = accept(lfd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        int nd = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nd, sizeof(nd));
        dg_handle_conn(srv, cfd);
    }

    close(lfd);
    dg_model_free(&srv->compact);
    dg_model_free(&srv->apply);
    dg_model_free(&srv->tassadar);
    dg_engine_free(&srv->engine);
    dg_bpe_free(&srv->bpe);
    free(srv);
    return 0;
}
