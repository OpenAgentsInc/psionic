/* Firm reason: 5 (C11 Llama-3.2 ByteLevel BPE tokenizer from HuggingFace tokenizer.json for CSM-1B). */
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE 1
#endif
#define _POSIX_C_SOURCE 200809L

#include "csm-internal.h"

#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char *key;
    uint32_t len;
    int32_t val;
    uint64_t hash;
} TokEntry;

typedef struct {
    TokEntry *entries;
    size_t cap;
    size_t count;
} TokMap;

struct CsmTokenizer {
    TokMap vocab;
    TokMap merges;
    char *byte_str[256];      /* GPT-2 byte-to-UTF-8-char mapping */
    int byte_len[256];
    int32_t bos_id;
    int32_t eos_id;
};

static uint64_t fnv1a(const char *s, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static int tokmap_init(TokMap *m, size_t cap) {
    size_t p2 = 1024;
    while (p2 < cap) p2 <<= 1;
    m->entries = (TokEntry *)calloc(p2, sizeof(TokEntry));
    if (!m->entries) return -1;
    m->cap = p2;
    m->count = 0;
    return 0;
}

static void tokmap_free(TokMap *m) {
    if (!m->entries) return;
    for (size_t i = 0; i < m->cap; i++) free(m->entries[i].key);
    free(m->entries);
    m->entries = NULL;
    m->cap = 0;
    m->count = 0;
}

static int tokmap_put(TokMap *m, const char *key, size_t len, int32_t val) {
    if (m->count * 10 >= m->cap * 7) {
        size_t ncap = m->cap * 2;
        TokEntry *ne = (TokEntry *)calloc(ncap, sizeof(TokEntry));
        if (!ne) return -1;
        for (size_t i = 0; i < m->cap; i++) {
            if (m->entries[i].key) {
                size_t idx = (size_t)(m->entries[i].hash & (ncap - 1));
                while (ne[idx].key) idx = (idx + 1) & (ncap - 1);
                ne[idx] = m->entries[i];
            }
        }
        free(m->entries);
        m->entries = ne;
        m->cap = ncap;
    }
    uint64_t h = fnv1a(key, len);
    size_t idx = (size_t)(h & (m->cap - 1));
    while (m->entries[idx].key) {
        if (m->entries[idx].hash == h && m->entries[idx].len == len &&
            memcmp(m->entries[idx].key, key, len) == 0) {
            m->entries[idx].val = val;
            return 0;
        }
        idx = (idx + 1) & (m->cap - 1);
    }
    char *dup = (char *)malloc(len + 1);
    if (!dup) return -1;
    memcpy(dup, key, len);
    dup[len] = '\0';
    m->entries[idx].key = dup;
    m->entries[idx].len = (uint32_t)len;
    m->entries[idx].val = val;
    m->entries[idx].hash = h;
    m->count++;
    return 0;
}

static int tokmap_get(const TokMap *m, const char *key, size_t len, int32_t *out) {
    if (!m->entries || m->cap == 0) return 0;
    uint64_t h = fnv1a(key, len);
    size_t idx = (size_t)(h & (m->cap - 1));
    while (m->entries[idx].key) {
        if (m->entries[idx].hash == h && m->entries[idx].len == len &&
            memcmp(m->entries[idx].key, key, len) == 0) {
            *out = m->entries[idx].val;
            return 1;
        }
        idx = (idx + 1) & (m->cap - 1);
    }
    return 0;
}

static void init_gpt2_byte_map(CsmTokenizer *tok) {
    int mapped[256] = {0};
    int cp[256];
    for (int b = 33; b <= 126; b++) { mapped[b] = 1; cp[b] = b; }
    for (int b = 161; b <= 172; b++) { mapped[b] = 1; cp[b] = b; }
    for (int b = 174; b <= 255; b++) { mapped[b] = 1; cp[b] = b; }
    int n = 0;
    for (int b = 0; b < 256; b++) {
        if (!mapped[b]) { cp[b] = 256 + n++; }
        char buf[8];
        int len = 0;
        int c = cp[b];
        if (c < 0x80) {
            buf[len++] = (char)c;
        } else if (c < 0x800) {
            buf[len++] = (char)(0xC0 | (c >> 6));
            buf[len++] = (char)(0x80 | (c & 0x3F));
        } else {
            buf[len++] = (char)(0xE0 | (c >> 12));
            buf[len++] = (char)(0x80 | ((c >> 6) & 0x3F));
            buf[len++] = (char)(0x80 | (c & 0x3F));
        }
        buf[len] = '\0';
        tok->byte_str[b] = (char *)malloc((size_t)len + 1);
        memcpy(tok->byte_str[b], buf, (size_t)len + 1);
        tok->byte_len[b] = len;
    }
}

/* ---- Minimal streaming JSON parser for HuggingFace tokenizer.json ---- */
static const char *j_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static const char *j_str(const char *p, const char *end, char *out, size_t cap, size_t *out_len) {
    p = j_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    p++;
    size_t n = 0;
    while (p < end && *p != '"') {
        unsigned char c = (unsigned char)*p++;
        if (c == '\\' && p < end) {
            char e = *p++;
            if (e == 'n') c = '\n';
            else if (e == 'r') c = '\r';
            else if (e == 't') c = '\t';
            else if (e == 'b') c = '\b';
            else if (e == 'f') c = '\f';
            else if (e == '"' || e == '\\' || e == '/') c = (unsigned char)e;
            else if (e == 'u' && p + 4 <= end) {
                uint32_t cp = 0;
                for (int i = 0; i < 4; i++) {
                    int hv = hex_val(p[i]);
                    if (hv < 0) return NULL;
                    cp = (cp << 4) | (uint32_t)hv;
                }
                p += 4;
                /* UTF-16 surrogate pair */
                if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= end && p[0] == '\\' && p[1] == 'u') {
                    uint32_t lo = 0;
                    int ok = 1;
                    for (int i = 0; i < 4; i++) {
                        int hv = hex_val(p[2 + i]);
                        if (hv < 0) { ok = 0; break; }
                        lo = (lo << 4) | (uint32_t)hv;
                    }
                    if (ok && lo >= 0xDC00 && lo <= 0xDFFF) {
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        p += 6;
                    }
                }
                if (cp < 0x80) {
                    if (out && n + 1 < cap) out[n++] = (char)cp;
                } else if (cp < 0x800) {
                    if (out && n + 2 < cap) {
                        out[n++] = (char)(0xC0 | (cp >> 6));
                        out[n++] = (char)(0x80 | (cp & 0x3F));
                    }
                } else if (cp < 0x10000) {
                    if (out && n + 3 < cap) {
                        out[n++] = (char)(0xE0 | (cp >> 12));
                        out[n++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                        out[n++] = (char)(0x80 | (cp & 0x3F));
                    }
                } else {
                    if (out && n + 4 < cap) {
                        out[n++] = (char)(0xF0 | (cp >> 18));
                        out[n++] = (char)(0x80 | ((cp >> 12) & 0x3F));
                        out[n++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                        out[n++] = (char)(0x80 | (cp & 0x3F));
                    }
                }
                continue;
            } else {
                c = (unsigned char)e;
            }
        }
        if (out && n + 1 < cap) out[n++] = (char)c;
    }
    if (p >= end || *p != '"') return NULL;
    if (out && cap > 0) out[n] = '\0';
    if (out_len) *out_len = n;
    return p + 1;
}

static const char *j_int(const char *p, const char *end, int64_t *out) {
    p = j_ws(p, end);
    if (p >= end) return NULL;
    int neg = 0;
    if (*p == '-') { neg = 1; p++; }
    if (p >= end || *p < '0' || *p > '9') return NULL;
    int64_t v = 0;
    while (p < end && *p >= '0' && *p <= '9') { v = v * 10 + (*p - '0'); p++; }
    *out = neg ? -v : v;
    return p;
}

static const char *j_find_key_in_file(const char *buf, size_t sz, const char *needle) {
    size_t nlen = strlen(needle);
    const char *p = buf;
    const char *end = buf + sz;
    while (p + nlen < end) {
        const char *hit = (const char *)memmem(p, (size_t)(end - p), needle, nlen);
        if (!hit) return NULL;
        const char *after = j_ws(hit + nlen, end);
        if (after < end && *after == ':') return j_ws(after + 1, end);
        p = hit + 1;
    }
    return NULL;
}

CsmTokenizer *csm_tok_load(const char *path, char *err, size_t errcap) {
    FILE *fp = fopen(path, "rb");
    if (!fp) { csm_set_err(err, errcap, "open tokenizer %s: %s", path, strerror(errno)); return NULL; }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0 || sz > 64 * 1024 * 1024) {
        fclose(fp);
        csm_set_err(err, errcap, "invalid tokenizer.json size: %ld", sz);
        return NULL;
    }
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf || fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
        free(buf); fclose(fp);
        csm_set_err(err, errcap, "read tokenizer.json failed");
        return NULL;
    }
    fclose(fp);
    buf[sz] = '\0';
    const char *end = buf + sz;

    CsmTokenizer *tok = (CsmTokenizer *)calloc(1, sizeof(CsmTokenizer));
    if (!tok) { free(buf); return NULL; }
    tok->bos_id = 128000;
    tok->eos_id = 128001;
    init_gpt2_byte_map(tok);
    if (tokmap_init(&tok->vocab, 262144) != 0 || tokmap_init(&tok->merges, 524288) != 0) {
        free(buf); csm_tok_free(tok);
        csm_set_err(err, errcap, "OOM allocating tokenizer maps");
        return NULL;
    }

    /* Parse "vocab": { ... } */
    const char *vp = j_find_key_in_file(buf, (size_t)sz, "\"vocab\"");
    if (!vp || *vp != '{') {
        free(buf); csm_tok_free(tok);
        csm_set_err(err, errcap, "tokenizer.json missing vocab object");
        return NULL;
    }
    const char *p = j_ws(vp + 1, end);
    char kbuf[1024];
    while (p < end && *p != '}') {
        size_t klen = 0;
        p = j_str(p, end, kbuf, sizeof(kbuf), &klen);
        if (!p) break;
        p = j_ws(p, end);
        if (p >= end || *p != ':') break;
        int64_t id = 0;
        p = j_int(p + 1, end, &id);
        if (!p) break;
        tokmap_put(&tok->vocab, kbuf, klen, (int32_t)id);
        p = j_ws(p, end);
        if (p < end && *p == ',') p = j_ws(p + 1, end);
    }

    /* Parse "merges": [ ["a","b"] or "a b", ... ] */
    const char *mp = j_find_key_in_file(buf, (size_t)sz, "\"merges\"");
    if (!mp || *mp != '[') {
        free(buf); csm_tok_free(tok);
        csm_set_err(err, errcap, "tokenizer.json missing merges array");
        return NULL;
    }
    p = j_ws(mp + 1, end);
    int32_t rank = 0;
    char a[512], b[512], pair[1040];
    while (p < end && *p != ']') {
        if (*p == '[') {
            p = j_ws(p + 1, end);
            size_t al = 0, bl = 0;
            p = j_str(p, end, a, sizeof(a), &al);
            if (!p) break;
            p = j_ws(p, end);
            if (p < end && *p == ',') p++;
            p = j_str(p, end, b, sizeof(b), &bl);
            if (!p) break;
            p = j_ws(p, end);
            if (p < end && *p == ']') p++;
            if (al + bl + 2 < sizeof(pair)) {
                memcpy(pair, a, al);
                pair[al] = '\x01';
                memcpy(pair + al + 1, b, bl);
                tokmap_put(&tok->merges, pair, al + bl + 1, rank++);
            }
        } else if (*p == '"') {
            size_t pl = 0;
            p = j_str(p, end, pair, sizeof(pair), &pl);
            if (!p) break;
            char *sp = (char *)memchr(pair, ' ', pl);
            if (sp) {
                *sp = '\x01';
                tokmap_put(&tok->merges, pair, pl, rank++);
            }
        } else {
            break;
        }
        p = j_ws(p, end);
        if (p < end && *p == ',') p = j_ws(p + 1, end);
    }

    free(buf);
    if (tok->vocab.count < 100000) {
        csm_tok_free(tok);
        csm_set_err(err, errcap, "tokenizer.json vocab too small");
        return NULL;
    }
    return tok;
}

void csm_tok_free(CsmTokenizer *tok) {
    if (!tok) return;
    tokmap_free(&tok->vocab);
    tokmap_free(&tok->merges);
    for (int i = 0; i < 256; i++) free(tok->byte_str[i]);
    free(tok);
}

/* ---- Llama-3 regex pre-tokenizer (ASCII + UTF-8 letters/digits) ---- */
static int utf8_decode(const char *s, size_t len, uint32_t *cp) {
    unsigned char c = (unsigned char)s[0];
    if (c < 0x80) { *cp = c; return 1; }
    if ((c & 0xE0) == 0xC0 && len >= 2) {
        *cp = ((uint32_t)(c & 0x1F) << 6) | (uint32_t)(s[1] & 0x3F);
        return 2;
    }
    if ((c & 0xF0) == 0xE0 && len >= 3) {
        *cp = ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)(s[1] & 0x3F) << 6) | (uint32_t)(s[2] & 0x3F);
        return 3;
    }
    if ((c & 0xF8) == 0xF0 && len >= 4) {
        *cp = ((uint32_t)(c & 0x07) << 18) | ((uint32_t)(s[1] & 0x3F) << 12) |
              ((uint32_t)(s[2] & 0x3F) << 6) | (uint32_t)(s[3] & 0x3F);
        return 4;
    }
    *cp = c;
    return 1;
}

static int is_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return 1;
    if (cp >= 0xC0 && cp != 0xD7 && cp != 0xF7 && cp < 0x2000) return 1;
    return 0;
}
static int is_number(uint32_t cp) { return cp >= '0' && cp <= '9'; }
static int is_space_cp(uint32_t cp) { return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v'; }
static int is_newline(uint32_t cp) { return cp == '\n' || cp == '\r'; }

/* Matches next piece of Llama-3 pre-tokenizer:
   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+ */
static size_t next_llama3_piece(const char *s, size_t len) {
    if (len == 0) return 0;
    /* 1. Contractions */
    if (s[0] == '\'' && len >= 2) {
        char c1 = (char)tolower((unsigned char)s[1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        if (len >= 3) {
            char c2 = (char)tolower((unsigned char)s[2]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
        }
    }
    uint32_t cp0 = 0;
    int n0 = utf8_decode(s, len, &cp0);
    /* 2. [^\r\n\p{L}\p{N}]?\p{L}+ */
    if (is_letter(cp0)) {
        size_t pos = (size_t)n0;
        while (pos < len) {
            uint32_t cp = 0;
            int n = utf8_decode(s + pos, len - pos, &cp);
            if (!is_letter(cp)) break;
            pos += (size_t)n;
        }
        return pos;
    }
    if (!is_newline(cp0) && !is_number(cp0) && (size_t)n0 < len) {
        uint32_t cp1 = 0;
        int n1 = utf8_decode(s + n0, len - (size_t)n0, &cp1);
        if (is_letter(cp1)) {
            size_t pos = (size_t)(n0 + n1);
            while (pos < len) {
                uint32_t cp = 0;
                int n = utf8_decode(s + pos, len - pos, &cp);
                if (!is_letter(cp)) break;
                pos += (size_t)n;
            }
            return pos;
        }
    }
    /* 3. \p{N}{1,3} */
    if (is_number(cp0)) {
        size_t pos = (size_t)n0;
        int cnt = 1;
        while (pos < len && cnt < 3) {
            uint32_t cp = 0;
            int n = utf8_decode(s + pos, len - pos, &cp);
            if (!is_number(cp)) break;
            pos += (size_t)n;
            cnt++;
        }
        return pos;
    }
    /* 4. ' '?[^\s\p{L}\p{N}]+[\r\n]* */
    {
        size_t start = 0;
        if (s[0] == ' ' && len > 1) start = 1;
        uint32_t cpx = 0;
        int nx = utf8_decode(s + start, len - start, &cpx);
        if (!is_space_cp(cpx) && !is_letter(cpx) && !is_number(cpx)) {
            size_t pos = start + (size_t)nx;
            while (pos < len) {
                uint32_t cp = 0;
                int n = utf8_decode(s + pos, len - pos, &cp);
                if (is_space_cp(cp) || is_letter(cp) || is_number(cp)) break;
                pos += (size_t)n;
            }
            while (pos < len && (s[pos] == '\r' || s[pos] == '\n')) pos++;
            return pos;
        }
    }
    /* 5. \s*[\r\n]+ */
    {
        size_t pos = 0;
        size_t last_nl = 0;
        int seen_nl = 0;
        while (pos < len) {
            uint32_t cp = 0;
            int n = utf8_decode(s + pos, len - pos, &cp);
            if (!is_space_cp(cp)) break;
            pos += (size_t)n;
            if (is_newline(cp)) { seen_nl = 1; last_nl = pos; }
            else if (seen_nl) break;
        }
        if (seen_nl) return last_nl;
    }
    /* 6. \s+(?!\S) or \s+ */
    if (is_space_cp(cp0)) {
        size_t pos = (size_t)n0;
        size_t prev = 0;
        while (pos < len) {
            uint32_t cp = 0;
            int n = utf8_decode(s + pos, len - pos, &cp);
            if (!is_space_cp(cp)) {
                return (prev > 0) ? prev : pos;
            }
            prev = pos;
            pos += (size_t)n;
        }
        return pos;
    }
    return (size_t)n0;
}

static void bpe_encode_piece(
    const CsmTokenizer *tok,
    const char *piece,
    size_t plen,
    int32_t **ids,
    int *len,
    int *cap
) {
    /* Convert raw bytes to GPT-2 byte-level symbols */
    size_t n_sym = plen;
    if (n_sym == 0) return;
    char **syms = (char **)malloc(n_sym * sizeof(char *));
    size_t *slens = (size_t *)malloc(n_sym * sizeof(size_t));
    for (size_t i = 0; i < n_sym; i++) {
        uint8_t b = (uint8_t)piece[i];
        slens[i] = (size_t)tok->byte_len[b];
        syms[i] = (char *)malloc(slens[i] + 1);
        memcpy(syms[i], tok->byte_str[b], slens[i] + 1);
    }

    char pbuf[1040];
    while (n_sym > 1) {
        int32_t best_rank = 0x7fffffff;
        size_t best_idx = (size_t)-1;
        for (size_t i = 0; i + 1 < n_sym; i++) {
            size_t need = slens[i] + slens[i + 1] + 1;
            if (need >= sizeof(pbuf)) continue;
            memcpy(pbuf, syms[i], slens[i]);
            pbuf[slens[i]] = '\x01';
            memcpy(pbuf + slens[i] + 1, syms[i + 1], slens[i + 1]);
            int32_t r = 0;
            if (tokmap_get(&tok->merges, pbuf, need, &r) && r < best_rank) {
                best_rank = r;
                best_idx = i;
            }
        }
        if (best_idx == (size_t)-1) break;
        size_t nl = slens[best_idx] + slens[best_idx + 1];
        char *merged = (char *)malloc(nl + 1);
        memcpy(merged, syms[best_idx], slens[best_idx]);
        memcpy(merged + slens[best_idx], syms[best_idx + 1], slens[best_idx + 1]);
        merged[nl] = '\0';
        free(syms[best_idx]);
        free(syms[best_idx + 1]);
        syms[best_idx] = merged;
        slens[best_idx] = nl;
        for (size_t j = best_idx + 1; j + 1 < n_sym; j++) {
            syms[j] = syms[j + 1];
            slens[j] = slens[j + 1];
        }
        n_sym--;
    }

    for (size_t i = 0; i < n_sym; i++) {
        int32_t tid = 0;
        if (tokmap_get(&tok->vocab, syms[i], slens[i], &tid)) {
            if (*len >= *cap) {
                *cap = (*cap == 0) ? 128 : (*cap * 2);
                *ids = (int32_t *)realloc(*ids, (size_t)(*cap) * sizeof(int32_t));
            }
            (*ids)[(*len)++] = tid;
        }
        free(syms[i]);
    }
    free(syms);
    free(slens);
}

int csm_tok_encode_segment(
    const CsmTokenizer *tok,
    int speaker_id,
    const char *text,
    int32_t **out_ids,
    int *out_len
) {
    if (!tok || !text || !out_ids || !out_len) return -1;
    size_t tlen = strlen(text);
    char *fmt = (char *)malloc(tlen + 32);
    if (!fmt) return -1;
    int flen = snprintf(fmt, tlen + 32, "[%d]%s", speaker_id, text);
    if (flen < 0) { free(fmt); return -1; }

    int cap = 128;
    int len = 0;
    int32_t *ids = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    if (!ids) { free(fmt); return -1; }

    ids[len++] = tok->bos_id;
    size_t pos = 0;
    while (pos < (size_t)flen) {
        size_t adv = next_llama3_piece(fmt + pos, (size_t)flen - pos);
        if (adv == 0) adv = 1;
        bpe_encode_piece(tok, fmt + pos, adv, &ids, &len, &cap);
        pos += adv;
    }
    if (len >= cap) {
        cap += 8;
        ids = (int32_t *)realloc(ids, (size_t)cap * sizeof(int32_t));
    }
    ids[len++] = tok->eos_id;
    free(fmt);
    *out_ids = ids;
    *out_len = len;
    return 0;
}
