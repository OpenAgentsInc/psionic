/* Firm reason: 5 (zero-dependency C++17 Tekken v15 tokenizer, Mistral v15 chat/tool template,
   and OpenAI-compatible HTTP/SSE server for Mistral 5 NemoChonk on Apple Metal) */
#ifndef PSIONIC_NEMOCHONK_SERVE_H
#define PSIONIC_NEMOCHONK_SERVE_H

#include "nemochonk-metal.h"
#include "parent-watch.h"
#define PSIONIC_SERVE_RESIDENCY_ONLY 1
#include "psionic-serve-security.h"
#if defined(__has_include)
#if __has_include("nemochonk-config-gen.h")
#define NC_HAS_COAX_CONFIG 1
extern "C" {
#include "nemochonk-config-gen.h"
}
#endif
#endif

#include <arpa/inet.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

/* ---- Mistral Tekken v15 Special Token IDs -------------------------------- */
#define NC_TOK_UNK            0
#define NC_TOK_BOS            1   /* <s> */
#define NC_TOK_EOS            2   /* </s> */
#define NC_TOK_INST           3   /* [INST] */
#define NC_TOK_END_INST       4   /* [/INST] */
#define NC_TOK_AVAIL_TOOLS    5   /* [AVAILABLE_TOOLS] */
#define NC_TOK_END_TOOLS      6   /* [/AVAILABLE_TOOLS] */
#define NC_TOK_TOOL_RES       7   /* [TOOL_RESULTS] */
#define NC_TOK_END_TOOL_RES   8   /* [/TOOL_RESULTS] */
#define NC_TOK_TOOL_CALLS     9   /* [TOOL_CALLS] */
#define NC_TOK_IMG            10  /* [IMG] */
#define NC_TOK_PAD            11  /* <pad> */
#define NC_TOK_SYS            17  /* [SYSTEM_PROMPT] */
#define NC_TOK_END_SYS        18  /* [/SYSTEM_PROMPT] */
#define NC_TOK_ARGS           32  /* [ARGS] */
#define NC_TOK_CALL_ID        33  /* [CALL_ID] */
#define NC_TOK_THINK          34  /* [THINK] */
#define NC_TOK_END_THINK      35  /* [/THINK] */
#define NC_TOK_MODEL_SETTINGS 36  /* [MODEL_SETTINGS] */
#define NC_TOK_END_SETTINGS   37  /* [/MODEL_SETTINGS] */

static volatile sig_atomic_t g_nc_stop = 0;
static void nc_on_signal(int sig) { (void)sig; g_nc_stop = 1; }
static void nc_on_parent_exit(int64_t pid, void *ctx) { (void)pid; (void)ctx; g_nc_stop = 1; }

static double nc_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

/* ---- Minimal Zero-Dependency JSON Parser & Escaper ----------------------- */
enum NcJType { NCJ_NULL = 0, NCJ_BOOL, NCJ_NUM, NCJ_STR, NCJ_ARR, NCJ_OBJ };

struct NcJVal {
    NcJType type = NCJ_NULL;
    bool bval = false;
    double nval = 0.0;
    std::string sval;
    std::vector<NcJVal> arr;
    std::vector<std::pair<std::string, NcJVal>> obj;
    std::string raw_slice;

    const NcJVal *get(const char *key) const {
        if (type != NCJ_OBJ) return nullptr;
        for (const auto &kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
};

static void ncj_append_utf8(std::string &out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back((char)cp);
    } else if (cp <= 0x7FF) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

static int ncj_hex(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

struct NcJParser {
    const char *s;
    size_t n;
    size_t p;

    void skip_ws() {
        while (p < n && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) p++;
    }

    bool parse_string(std::string &out) {
        skip_ws();
        if (p >= n || s[p] != '"') return false;
        p++;
        out.clear();
        while (p < n) {
            char c = s[p++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= n) return false;
                char e = s[p++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (p + 4 > n) return false;
                        uint32_t cp = 0;
                        for (int i = 0; i < 4; i++) {
                            int h = ncj_hex(s[p++]);
                            if (h < 0) return false;
                            cp = (cp << 4) | (uint32_t)h;
                        }
                        if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= n && s[p] == '\\' && s[p + 1] == 'u') {
                            uint32_t lo = 0;
                            bool ok = true;
                            for (int i = 0; i < 4; i++) {
                                int h = ncj_hex(s[p + 2 + i]);
                                if (h < 0) { ok = false; break; }
                                lo = (lo << 4) | (uint32_t)h;
                            }
                            if (ok && lo >= 0xDC00 && lo <= 0xDFFF) {
                                p += 6;
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                        }
                        ncj_append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_value(NcJVal &v, int depth = 0) {
        if (depth > 64) return false;
        skip_ws();
        if (p >= n) return false;
        size_t start = p;
        char c = s[p];
        if (c == '"') {
            v.type = NCJ_STR;
            if (!parse_string(v.sval)) return false;
            v.raw_slice.assign(s + start, p - start);
            return true;
        }
        if (c == '{') {
            v.type = NCJ_OBJ;
            p++;
            skip_ws();
            if (p < n && s[p] == '}') {
                p++;
                v.raw_slice.assign(s + start, p - start);
                return true;
            }
            while (p < n) {
                std::string k;
                if (!parse_string(k)) return false;
                skip_ws();
                if (p >= n || s[p] != ':') return false;
                p++;
                NcJVal val;
                if (!parse_value(val, depth + 1)) return false;
                v.obj.emplace_back(std::move(k), std::move(val));
                skip_ws();
                if (p < n && s[p] == ',') { p++; continue; }
                if (p < n && s[p] == '}') {
                    p++;
                    v.raw_slice.assign(s + start, p - start);
                    return true;
                }
                return false;
            }
            return false;
        }
        if (c == '[') {
            v.type = NCJ_ARR;
            p++;
            skip_ws();
            if (p < n && s[p] == ']') {
                p++;
                v.raw_slice.assign(s + start, p - start);
                return true;
            }
            while (p < n) {
                NcJVal elem;
                if (!parse_value(elem, depth + 1)) return false;
                v.arr.push_back(std::move(elem));
                skip_ws();
                if (p < n && s[p] == ',') { p++; continue; }
                if (p < n && s[p] == ']') {
                    p++;
                    v.raw_slice.assign(s + start, p - start);
                    return true;
                }
                return false;
            }
            return false;
        }
        if (c == 't' && p + 4 <= n && memcmp(s + p, "true", 4) == 0) {
            v.type = NCJ_BOOL; v.bval = true; p += 4;
            v.raw_slice.assign(s + start, p - start);
            return true;
        }
        if (c == 'f' && p + 5 <= n && memcmp(s + p, "false", 5) == 0) {
            v.type = NCJ_BOOL; v.bval = false; p += 5;
            v.raw_slice.assign(s + start, p - start);
            return true;
        }
        if (c == 'n' && p + 4 <= n && memcmp(s + p, "null", 4) == 0) {
            v.type = NCJ_NULL; p += 4;
            v.raw_slice.assign(s + start, p - start);
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            char *ep = nullptr;
            v.type = NCJ_NUM;
            v.nval = strtod(s + p, &ep);
            if (!ep || ep == s + p) return false;
            p = (size_t)(ep - s);
            v.raw_slice.assign(s + start, p - start);
            return true;
        }
        return false;
    }
};

static void ncj_escape(std::string &out, const std::string &in) {
    for (unsigned char c : in) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
                break;
        }
    }
}

/* ---- Streaming UTF-8 Assembler ------------------------------------------- */
struct NcUtf8Stream {
    std::string pending;
    std::string push(const std::string &bytes) {
        pending += bytes;
        size_t valid = 0, i = 0, len = pending.size();
        while (i < len) {
            unsigned char c = (unsigned char)pending[i];
            size_t need = 1;
            if (c < 0x80) need = 1;
            else if ((c & 0xE0) == 0xC0) need = 2;
            else if ((c & 0xF0) == 0xE0) need = 3;
            else if ((c & 0xF8) == 0xF0) need = 4;
            else { i++; valid = i; continue; }
            if (i + need > len) break;
            i += need;
            valid = i;
        }
        std::string ready = pending.substr(0, valid);
        pending.erase(0, valid);
        return ready;
    }
    std::string flush() {
        std::string out = pending;
        pending.clear();
        return out;
    }
};

/* ---- Native Mistral Tekken v15 Tokenizer --------------------------------- */
struct NcTekkenTokenizer {
    int num_special = 1000;
    int vocab_size = 262144;
    std::vector<std::string> id_to_bytes;               /* length vocab_size */
    std::unordered_map<std::string, uint32_t> bytes_to_rank; /* raw bytes -> rank (0..261143) */
    std::unordered_map<std::string, uint32_t> special_to_id;

    static std::string b64_decode(const char *s, size_t len) {
        static const int8_t T[256] = {
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
            52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
            -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
            15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
            -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
            41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
        };
        std::string out;
        out.reserve((len * 3) / 4);
        int val = 0, valb = -8;
        for (size_t i = 0; i < len; i++) {
            unsigned char c = (unsigned char)s[i];
            if (c == '=') break;
            int d = T[c];
            if (d < 0) continue;
            val = (val << 6) + d;
            valb += 6;
            if (valb >= 0) {
                out.push_back((char)((val >> valb) & 0xFF));
                valb -= 8;
            }
        }
        return out;
    }

    bool load(const std::string &path, std::string &err) {
        std::ifstream f(path, std::ios::binary);
        if (!f) { err = "cannot open " + path; return false; }
        std::string buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (buf.empty()) { err = "empty tekken.json"; return false; }

        /* Fast targeted scan of tekken.json (avoids 32MB DOM tree allocation!) */
        const char *s = buf.data();
        size_t n = buf.size();

        auto find_int_after = [&](const char *key, int defv) -> int {
            const char *p = strstr(s, key);
            if (!p) return defv;
            p += strlen(key);
            while (*p && (*p == ' ' || *p == ':' || *p == '\t' || *p == '\n')) p++;
            return atoi(p);
        };
        num_special = find_int_after("\"default_num_special_tokens\"", 1000);
        vocab_size  = find_int_after("\"default_vocab_size\"", 262144);
        id_to_bytes.assign((size_t)vocab_size, std::string());
        bytes_to_rank.reserve((size_t)(vocab_size - num_special) + 1024);

        auto scan_str_field = [&](size_t &pos, std::string &out) -> bool {
            while (pos < n && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r' || s[pos] == ':')) pos++;
            if (pos >= n || s[pos] != '"') return false;
            pos++;
            out.clear();
            while (pos < n && s[pos] != '"') {
                char c = s[pos++];
                if (c == '\\' && pos < n) {
                    char e = s[pos++];
                    if (e == 'n') out.push_back('\n');
                    else if (e == 'r') out.push_back('\r');
                    else if (e == 't') out.push_back('\t');
                    else out.push_back(e);
                } else {
                    out.push_back(c);
                }
            }
            if (pos < n && s[pos] == '"') pos++;
            return true;
        };

        /* Parse "special_tokens": [ ... ] */
        size_t sp_pos = buf.find("\"special_tokens\"");
        if (sp_pos != std::string::npos) {
            size_t arr = buf.find('[', sp_pos);
            if (arr != std::string::npos) {
                size_t p = arr + 1;
                while (p < n && s[p] != ']') {
                    if (s[p] == '{') {
                        int rank = -1;
                        std::string tstr;
                        p++;
                        while (p < n && s[p] != '}') {
                            if (s[p] == '"') {
                                std::string fk;
                                scan_str_field(p, fk);
                                while (p < n && (s[p] == ' ' || s[p] == ':' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) p++;
                                if (fk == "rank") {
                                    rank = atoi(s + p);
                                    while (p < n && (isdigit((unsigned char)s[p]) || s[p] == '-')) p++;
                                } else if (fk == "token_str") {
                                    scan_str_field(p, tstr);
                                } else {
                                    if (p < n && s[p] == '"') { std::string dummy; scan_str_field(p, dummy); }
                                    else { while (p < n && s[p] != ',' && s[p] != '}') p++; }
                                }
                            } else {
                                p++;
                            }
                        }
                        if (rank >= 0 && rank < num_special && rank < vocab_size) {
                            id_to_bytes[(size_t)rank] = tstr;
                            special_to_id[tstr] = (uint32_t)rank;
                        }
                    }
                    p++;
                }
            }
        }

        /* Parse "vocab": [ { "rank": ..., "token_bytes": "...", ... }, ... ] */
        size_t v_pos = buf.find("\"vocab\"");
        if (v_pos == std::string::npos) { err = "missing vocab in tekken.json"; return false; }
        size_t arr = buf.find('[', v_pos);
        if (arr == std::string::npos) { err = "malformed vocab array"; return false; }
        size_t p = arr + 1;
        int loaded = 0;
        std::string b64, fk, dummy;
        while (p < n && s[p] != ']') {
            if (s[p] == '{') {
                int rank = -1;
                b64.clear();
                p++;
                while (p < n && s[p] != '}') {
                    if (s[p] == '"') {
                        scan_str_field(p, fk);
                        while (p < n && (s[p] == ' ' || s[p] == ':' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) p++;
                        if (fk == "rank") {
                            rank = atoi(s + p);
                            while (p < n && (isdigit((unsigned char)s[p]) || s[p] == '-')) p++;
                        } else if (fk == "token_bytes") {
                            scan_str_field(p, b64);
                        } else {
                            if (p < n && s[p] == '"') scan_str_field(p, dummy);
                            else { while (p < n && s[p] != ',' && s[p] != '}') p++; }
                        }
                    } else {
                        p++;
                    }
                }
                int tid = rank + num_special;
                if (rank >= 0 && tid < vocab_size) {
                    std::string raw = b64_decode(b64.data(), b64.size());
                    id_to_bytes[(size_t)tid] = raw;
                    if (bytes_to_rank.find(raw) == bytes_to_rank.end()) {
                        bytes_to_rank.emplace(std::move(raw), (uint32_t)rank);
                    }
                    loaded++;
                }
            }
            p++;
        }
        if (loaded < 256) {
            err = "tekken.json loaded too few vocab tokens (" + std::to_string(loaded) + ")";
            return false;
        }
        return true;
    }

    /* Fast UTF-8 character class helpers for Tekken v15 pre-tokenization */
    static uint32_t next_utf8(const std::string &s, size_t &i) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x80) { i++; return c; }
        if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            uint32_t cp = ((uint32_t)(c & 0x1F) << 6) | ((uint32_t)((unsigned char)s[i + 1] & 0x3F));
            i += 2; return cp;
        }
        if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            uint32_t cp = ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 6) | ((uint32_t)((unsigned char)s[i + 2] & 0x3F));
            i += 3; return cp;
        }
        if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
            uint32_t cp = ((uint32_t)(c & 0x07) << 18) | ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 12) | ((uint32_t)((unsigned char)s[i + 2] & 0x3F) << 6) | ((uint32_t)((unsigned char)s[i + 3] & 0x3F));
            i += 4; return cp;
        }
        i++; return c;
    }

    static bool is_letter(uint32_t cp) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
        if (cp >= 0xC0 && cp != 0xD7 && cp != 0xF7) return true; /* non-ASCII letters/CJK */
        return false;
    }
    static bool is_digit_cp(uint32_t cp) { return cp >= '0' && cp <= '9'; }
    static bool is_ws_cp(uint32_t cp)    { return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v'; }

    void bpe_encode_chunk(const char *data, size_t len, std::vector<uint32_t> &out) const {
        if (len == 0) return;
        /* Direct single-token hit fast path */
        std::string full(data, len);
        auto it = bytes_to_rank.find(full);
        if (it != bytes_to_rank.end()) {
            out.push_back(it->second + (uint32_t)num_special);
            return;
        }
        if (len == 1) {
            out.push_back((uint32_t)(unsigned char)data[0] + (uint32_t)num_special);
            return;
        }
        /* Tiktoken greedy lowest-rank adjacent pair merge */
        std::vector<std::pair<size_t, size_t>> parts;
        parts.reserve(len);
        for (size_t i = 0; i < len; i++) parts.emplace_back(i, 1);

        std::string merged;
        while (parts.size() > 1) {
            uint32_t best_rank = UINT32_MAX;
            size_t best_i = SIZE_MAX;
            for (size_t i = 0; i + 1 < parts.size(); i++) {
                merged.assign(data + parts[i].first, parts[i].second + parts[i + 1].second);
                auto mit = bytes_to_rank.find(merged);
                if (mit != bytes_to_rank.end() && mit->second < best_rank) {
                    best_rank = mit->second;
                    best_i = i;
                }
            }
            if (best_i == SIZE_MAX) break;
            parts[best_i].second += parts[best_i + 1].second;
            parts.erase(parts.begin() + (ptrdiff_t)(best_i + 1));
        }
        for (const auto &pr : parts) {
            merged.assign(data + pr.first, pr.second);
            auto mit = bytes_to_rank.find(merged);
            if (mit != bytes_to_rank.end()) {
                out.push_back(mit->second + (uint32_t)num_special);
            } else {
                for (size_t j = 0; j < pr.second; j++) {
                    out.push_back((uint32_t)(unsigned char)data[pr.first + j] + (uint32_t)num_special);
                }
            }
        }
    }

    void encode_text(const std::string &text, std::vector<uint32_t> &out) const {
        size_t i = 0, n = text.size();
        while (i < n) {
            size_t start = i;
            size_t peek = i;
            uint32_t cp = next_utf8(text, peek);

            /* 1. Optional non-letter/non-digit/non-newline prefix + letters */
            if (is_letter(cp)) {
                i = peek;
                while (i < n) {
                    size_t p2 = i;
                    uint32_t c2 = next_utf8(text, p2);
                    if (!is_letter(c2)) break;
                    i = p2;
                }
                bpe_encode_chunk(text.data() + start, i - start, out);
                continue;
            }
            if (cp != '\r' && cp != '\n' && !is_digit_cp(cp) && peek < n) {
                size_t p2 = peek;
                uint32_t c2 = next_utf8(text, p2);
                if (is_letter(c2)) {
                    i = p2;
                    while (i < n) {
                        size_t p3 = i;
                        uint32_t c3 = next_utf8(text, p3);
                        if (!is_letter(c3)) break;
                        i = p3;
                    }
                    bpe_encode_chunk(text.data() + start, i - start, out);
                    continue;
                }
            }
            /* 2. Digits (right-aligned 1-3 digit groups like Tekken v15) */
            if (is_digit_cp(cp)) {
                size_t d_end = peek;
                while (d_end < n && text[d_end] >= '0' && text[d_end] <= '9') d_end++;
                size_t dlen = d_end - start;
                size_t rem = dlen % 3;
                size_t pos = start;
                if (rem > 0) { bpe_encode_chunk(text.data() + pos, rem, out); pos += rem; }
                while (pos < d_end) { bpe_encode_chunk(text.data() + pos, 3, out); pos += 3; }
                i = d_end;
                continue;
            }
            /* 3. Newlines (with optional leading spaces) */
            if (cp == '\n' || cp == '\r') {
                i = peek;
                while (i < n && (text[i] == '\n' || text[i] == '\r')) i++;
                bpe_encode_chunk(text.data() + start, i - start, out);
                continue;
            }
            /* 4. Whitespace runs */
            if (is_ws_cp(cp)) {
                /* Space before punctuation? Tekken allows " ?[^\s\p{L}\p{N}]+" */
                if (cp == ' ' && peek < n) {
                    size_t p2 = peek;
                    uint32_t c2 = next_utf8(text, p2);
                    if (!is_ws_cp(c2) && !is_letter(c2) && !is_digit_cp(c2)) {
                        i = p2;
                        while (i < n) {
                            size_t p3 = i;
                            uint32_t c3 = next_utf8(text, p3);
                            if (is_ws_cp(c3) || is_letter(c3) || is_digit_cp(c3)) break;
                            i = p3;
                        }
                        while (i < n && (text[i] == '\r' || text[i] == '\n' || text[i] == '/')) i++;
                        bpe_encode_chunk(text.data() + start, i - start, out);
                        continue;
                    }
                }
                i = peek;
                while (i < n && (text[i] == ' ' || text[i] == '\t')) i++;
                if (i < n && (text[i] == '\n' || text[i] == '\r')) {
                    while (i < n && (text[i] == '\n' || text[i] == '\r')) i++;
                } else if (i - start > 1 && i < n && !is_ws_cp((unsigned char)text[i])) {
                    /* Leave trailing space to attach to next word! */
                    i--;
                }
                bpe_encode_chunk(text.data() + start, i - start, out);
                continue;
            }
            /* 5. Punctuation / symbol runs */
            i = peek;
            while (i < n) {
                size_t p2 = i;
                uint32_t c2 = next_utf8(text, p2);
                if (is_ws_cp(c2) || is_letter(c2) || is_digit_cp(c2)) break;
                i = p2;
            }
            while (i < n && (text[i] == '\r' || text[i] == '\n' || text[i] == '/')) i++;
            bpe_encode_chunk(text.data() + start, i - start, out);
        }
    }

    const std::string &decode_piece(uint32_t tid) const {
        static const std::string empty;
        if ((size_t)tid >= id_to_bytes.size()) return empty;
        return id_to_bytes[tid];
    }
};

/* ---- Mistral v15 Chat Template Builder ----------------------------------- */
static std::string nc_extract_text_content(const NcJVal *content) {
    if (!content) return "";
    if (content->type == NCJ_STR) return content->sval;
    if (content->type == NCJ_ARR) {
        std::string out;
        for (const auto &part : content->arr) {
            const NcJVal *pt = part.get("type");
            if (pt && pt->type == NCJ_STR && pt->sval == "text") {
                const NcJVal *tx = part.get("text");
                if (tx && tx->type == NCJ_STR) out += tx->sval;
            }
        }
        return out;
    }
    return "";
}

static size_t nc_build_mistral_v15_prompt(
    const NcTekkenTokenizer &tok,
    const NcJVal *messages,
    const NcJVal *tools,
    const std::string &reasoning_effort,
    std::vector<uint32_t> &out
) {
    out.clear();
    out.push_back(NC_TOK_BOS);

    /* Collect system prompt(s) */
    std::string sys_prompt;
    if (messages && messages->type == NCJ_ARR) {
        for (const auto &m : messages->arr) {
            const NcJVal *role = m.get("role");
            if (role && role->type == NCJ_STR && (role->sval == "system" || role->sval == "developer")) {
                std::string t = nc_extract_text_content(m.get("content"));
                if (!t.empty()) {
                    if (!sys_prompt.empty()) sys_prompt += "\n\n";
                    sys_prompt += t;
                }
            }
        }
    }
    if (!sys_prompt.empty()) {
        out.push_back(NC_TOK_SYS);
        tok.encode_text(sys_prompt, out);
        out.push_back(NC_TOK_END_SYS);
    }

    /* Tools */
    if (tools && tools->type == NCJ_ARR && !tools->arr.empty() && !tools->raw_slice.empty()) {
        out.push_back(NC_TOK_AVAIL_TOOLS);
        tok.encode_text(tools->raw_slice, out);
        out.push_back(NC_TOK_END_TOOLS);
    }

    /* Model settings (Mistral 5 v15 valid values: "low" | "high" | "max"; omitting defaults to "high",
       so map OpenAI "none"/"off"/"minimal" to "low" for fast low-effort reasoning). */
    if (!reasoning_effort.empty()) {
        std::string eff = reasoning_effort;
        if (eff == "none" || eff == "off" || eff == "minimal") eff = "low";
        else if (eff == "medium") eff = "high";
        else if (eff == "xhigh") eff = "max";
        if (eff != "low" && eff != "high" && eff != "max") eff = "high";
        out.push_back(NC_TOK_MODEL_SETTINGS);
        tok.encode_text("{\"reasoning_effort\": \"" + eff + "\"}", out);
        out.push_back(NC_TOK_END_SETTINGS);
    }

    /* Static system+tools+settings prefix boundary (reused across all turns & sessions!) */
    size_t static_prefix_len = out.size();

    /* Messages */
    if (messages && messages->type == NCJ_ARR) {
        for (const auto &m : messages->arr) {
            const NcJVal *role_v = m.get("role");
            if (!role_v || role_v->type != NCJ_STR) continue;
            const std::string &role = role_v->sval;
            if (role == "system" || role == "developer") continue;

            if (role == "user") {
                out.push_back(NC_TOK_INST);
                std::string txt = nc_extract_text_content(m.get("content"));
                if (!txt.empty()) tok.encode_text(txt, out);
                out.push_back(NC_TOK_END_INST);
            } else if (role == "assistant") {
                const NcJVal *rc = m.get("reasoning_content");
                if (!rc) rc = m.get("thinking");
                if (rc && rc->type == NCJ_STR && !rc->sval.empty()) {
                    out.push_back(NC_TOK_THINK);
                    tok.encode_text(rc->sval, out);
                    out.push_back(NC_TOK_END_THINK);
                }
                std::string txt = nc_extract_text_content(m.get("content"));
                if (!txt.empty()) tok.encode_text(txt, out);
                const NcJVal *tcs = m.get("tool_calls");
                if (tcs && tcs->type == NCJ_ARR) {
                    for (const auto &tc : tcs->arr) {
                        const NcJVal *fn = tc.get("function");
                        if (!fn) fn = &tc;
                        const NcJVal *nm = fn->get("name");
                        const NcJVal *ag = fn->get("arguments");
                        if (nm && nm->type == NCJ_STR) {
                            out.push_back(NC_TOK_TOOL_CALLS);
                            tok.encode_text(nm->sval, out);
                            out.push_back(NC_TOK_ARGS);
                            if (ag) {
                                if (ag->type == NCJ_STR) tok.encode_text(ag->sval, out);
                                else tok.encode_text(ag->raw_slice, out);
                            } else {
                                tok.encode_text("{}", out);
                            }
                        }
                    }
                }
                out.push_back(NC_TOK_EOS);
            } else if (role == "tool") {
                out.push_back(NC_TOK_TOOL_RES);
                const NcJVal *c = m.get("content");
                if (c) {
                    if (c->type == NCJ_STR) tok.encode_text(c->sval, out);
                    else tok.encode_text(c->raw_slice, out);
                }
                out.push_back(NC_TOK_END_TOOL_RES);
            }
        }
    }
    return static_prefix_len;
}

/* ---- HTTP Transport Helpers ---------------------------------------------- */
static bool nc_http_send_all(int fd, const char *data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t r = send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        sent += (size_t)r;
    }
    return true;
}

static bool nc_http_send_str(int fd, const std::string &s) {
    return nc_http_send_all(fd, s.data(), s.size());
}

static void nc_http_send_json_ex(int fd, int code, const char *status, const std::string &body, bool wire_v2) {
    char hdr[640];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization, X-Psionic-Wire\r\n"
        "Access-Control-Expose-Headers: X-Psionic-Wire\r\n"
        "%s"
        "Connection: close\r\n\r\n",
        code, status, body.size(),
        wire_v2 ? "X-Psionic-Wire: v2\r\n" : "");
    nc_http_send_all(fd, hdr, (size_t)n);
    nc_http_send_str(fd, body);
}

static void nc_http_send_json(int fd, int code, const char *status, const std::string &body) {
    nc_http_send_json_ex(fd, code, status, body, false);
}

static bool nc_http_extract_header(const std::string &hdrs, const char *name, std::string &out) {
    out.clear();
    if (!name || !*name) return false;
    size_t nlen = strlen(name);
    size_t pos = 0;
    while (pos < hdrs.size()) {
        size_t eol = hdrs.find("\r\n", pos);
        if (eol == std::string::npos) eol = hdrs.size();
        if (eol > pos + nlen && hdrs[pos + nlen] == ':' &&
            strncasecmp(hdrs.c_str() + pos, name, nlen) == 0) {
            size_t v0 = pos + nlen + 1;
            while (v0 < eol && (hdrs[v0] == ' ' || hdrs[v0] == '\t')) v0++;
            size_t v1 = eol;
            while (v1 > v0 && (hdrs[v1 - 1] == ' ' || hdrs[v1 - 1] == '\t')) v1--;
            out = hdrs.substr(v0, v1 - v0);
            return true;
        }
        if (eol == hdrs.size()) break;
        pos = eol + 2;
    }
    return false;
}

static bool nc_request_wants_wire_v2(const std::string &raw_hdrs) {
    std::string val;
    if (!nc_http_extract_header(raw_hdrs, "X-Psionic-Wire", val)) return false;
    return val.size() == 2 && (val[0] == 'v' || val[0] == 'V') && val[1] == '2';
}

static bool nc_http_read_request(int fd, std::string &method, std::string &path,
                                 std::string &query, std::string &raw_hdrs, std::string &body) {
    std::string raw;
    raw.reserve(8192);
    char buf[4096];
    size_t hdr_end = std::string::npos;
    size_t content_len = 0;
    while (true) {
        ssize_t r = recv(fd, buf, sizeof(buf), 0);
        if (r < 0) { if (errno == EINTR) continue; return false; }
        if (r == 0) break;
        raw.append(buf, (size_t)r);
        if (hdr_end == std::string::npos) {
            hdr_end = raw.find("\r\n\r\n");
            if (hdr_end != std::string::npos) {
                std::string hdrs = raw.substr(0, hdr_end);
                std::string lower = hdrs;
                for (char &ch : lower) ch = (char)tolower((unsigned char)ch);
                size_t cl = lower.find("content-length:");
                if (cl != std::string::npos) {
                    content_len = (size_t)strtoull(lower.c_str() + cl + 15, nullptr, 10);
                }
            }
        }
        if (hdr_end != std::string::npos && raw.size() >= hdr_end + 4 + content_len) break;
        if (raw.size() > 32 * 1024 * 1024) return false;
    }
    if (hdr_end == std::string::npos) return false;
    size_t sp1 = raw.find(' ');
    if (sp1 == std::string::npos || sp1 > hdr_end) return false;
    size_t sp2 = raw.find(' ', sp1 + 1);
    if (sp2 == std::string::npos || sp2 > hdr_end) return false;
    method = raw.substr(0, sp1);
    path = raw.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qm = path.find('?');
    if (qm != std::string::npos) {
        query = path.substr(qm + 1);
        path.resize(qm);
    } else {
        query.clear();
    }
    raw_hdrs = raw.substr(0, hdr_end);
    body = raw.substr(hdr_end + 4, content_len);
    return true;
}

static int nc_parse_query_int(const std::string &query, const char *key, int def_val) {
    if (query.empty() || !key || !key[0]) return def_val;
    size_t klen = strlen(key);
    size_t p = 0;
    while (p < query.size()) {
        size_t amp = query.find('&', p);
        size_t end = (amp == std::string::npos) ? query.size() : amp;
        if (end - p > klen + 1u && query.compare(p, klen, key) == 0 && query[p + klen] == '=') {
            std::string vs = query.substr(p + klen + 1u, end - (p + klen + 1u));
            char *ep = nullptr;
            long v = strtol(vs.c_str(), &ep, 10);
            if (ep && ep != vs.c_str()) return (int)v;
        }
        if (amp == std::string::npos) break;
        p = amp + 1u;
    }
    return def_val;
}

/* ---- Streaming Mistral v15 Output State Machine -------------------------- */
static bool nc_skip_json_value(const std::string &s, size_t &i, int depth);

static bool nc_skip_json_string(const std::string &s, size_t &i) {
    if (i >= s.size() || s[i] != '"') return false;
    i++;
    while (i < s.size()) {
        unsigned char c = (unsigned char)s[i++];
        if (c == '"') return true;
        if (c < 0x20u) return false;
        if (c == '\\') {
            if (i >= s.size()) return false;
            char esc = s[i++];
            if (esc == 'u') {
                if (i + 4 > s.size()) return false;
                for (int k = 0; k < 4; k++) {
                    if (!isxdigit((unsigned char)s[i + (size_t)k])) return false;
                }
                i += 4;
            } else if (esc != '"' && esc != '\\' && esc != '/' &&
                       esc != 'b' && esc != 'f' && esc != 'n' && esc != 'r' && esc != 't') {
                return false;
            }
        }
    }
    return false;
}

static void nc_skip_json_ws(const std::string &s, size_t &i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) i++;
}

static bool nc_skip_json_value(const std::string &s, size_t &i, int depth) {
    if (depth > 64) return false;
    nc_skip_json_ws(s, i);
    if (i >= s.size()) return false;
    char c = s[i];
    if (c == '"') return nc_skip_json_string(s, i);
    if (c == '{') {
        i++;
        nc_skip_json_ws(s, i);
        if (i < s.size() && s[i] == '}') { i++; return true; }
        while (true) {
            nc_skip_json_ws(s, i);
            if (!nc_skip_json_string(s, i)) return false;
            nc_skip_json_ws(s, i);
            if (i >= s.size() || s[i] != ':') return false;
            i++;
            if (!nc_skip_json_value(s, i, depth + 1)) return false;
            nc_skip_json_ws(s, i);
            if (i >= s.size()) return false;
            if (s[i] == '}') { i++; return true; }
            if (s[i] != ',') return false;
            i++;
        }
    }
    if (c == '[') {
        i++;
        nc_skip_json_ws(s, i);
        if (i < s.size() && s[i] == ']') { i++; return true; }
        while (true) {
            if (!nc_skip_json_value(s, i, depth + 1)) return false;
            nc_skip_json_ws(s, i);
            if (i >= s.size()) return false;
            if (s[i] == ']') { i++; return true; }
            if (s[i] != ',') return false;
            i++;
        }
    }
    if (c == 't') {
        if (s.compare(i, 4, "true") != 0) return false;
        i += 4;
        return true;
    }
    if (c == 'f') {
        if (s.compare(i, 5, "false") != 0) return false;
        i += 5;
        return true;
    }
    if (c == 'n') {
        if (s.compare(i, 4, "null") != 0) return false;
        i += 4;
        return true;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        if (c == '-') { i++; if (i >= s.size()) return false; }
        if (s[i] == '0') {
            i++;
        } else if (s[i] >= '1' && s[i] <= '9') {
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') i++;
        } else {
            return false;
        }
        if (i < s.size() && s[i] == '.') {
            i++;
            if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') i++;
        }
        if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
            i++;
            if (i < s.size() && (s[i] == '+' || s[i] == '-')) i++;
            if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') i++;
        }
        return true;
    }
    return false;
}

static bool nc_is_valid_json_object(const std::string &s) {
    size_t i = 0;
    nc_skip_json_ws(s, i);
    if (i >= s.size() || s[i] != '{') return false;
    if (!nc_skip_json_value(s, i, 0)) return false;
    nc_skip_json_ws(s, i);
    return i == s.size();
}

struct NcToolCall {
    std::string id;
    std::string name;
    std::string arguments;
};

struct NcChatEmitter {
    int client_fd = -1;
    bool stream = false;
    bool wire_v2 = false;
    bool client_alive = true;
    std::string req_id;
    std::string model_name;
    long created = 0;
    const char *wire_phase = "content";
    int64_t wire_seq = 0;

    enum Mode { MODE_CONTENT = 0, MODE_THINK, MODE_TOOL_NAME, MODE_TOOL_CALLID, MODE_TOOL_ARGS };
    Mode mode = MODE_CONTENT;
    NcUtf8Stream utf8;

    std::string all_content;
    std::string all_reasoning;
    std::string cur_tool_name;
    std::string cur_tool_id;
    std::string cur_tool_args;
    std::vector<NcToolCall> all_tools;
    std::vector<std::string> stop_seqs;
    bool hit_stop_seq = false;
    int completion_tokens = 0;
    int reasoning_tokens = 0;

    void begin_sse() {
        if (!stream) return;
        const char *hdr = wire_v2
            ? "HTTP/1.1 200 OK\r\n"
              "Content-Type: text/event-stream\r\n"
              "Cache-Control: no-cache\r\n"
              "Access-Control-Allow-Origin: *\r\n"
              "Access-Control-Allow-Headers: Content-Type, Authorization, X-Psionic-Wire\r\n"
              "Access-Control-Expose-Headers: X-Psionic-Wire\r\n"
              "X-Psionic-Wire: v2\r\n"
              "Connection: close\r\n\r\n"
            : "HTTP/1.1 200 OK\r\n"
              "Content-Type: text/event-stream\r\n"
              "Cache-Control: no-cache\r\n"
              "Access-Control-Allow-Origin: *\r\n"
              "Access-Control-Allow-Headers: Content-Type, Authorization, X-Psionic-Wire\r\n"
              "Access-Control-Expose-Headers: X-Psionic-Wire\r\n"
              "Connection: close\r\n\r\n";
        if (!nc_http_send_all(client_fd, hdr, strlen(hdr))) client_alive = false;
        std::string ev = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":"
            + std::to_string(created) + ",\"model\":\"" + model_name
            + "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
        if (client_alive && !nc_http_send_str(client_fd, ev)) client_alive = false;
    }

    void emit_oa_phase(const char *to_phase, uint32_t token_id) {
        if (strcmp(wire_phase, to_phase) == 0) return;
        const char *from_p = wire_phase;
        wire_phase = to_phase;
        wire_seq++;
        if (!stream || !client_alive || !wire_v2) return;
        char note[224];
        int n = snprintf(note, sizeof(note),
            ": oa-decoder {\"type\":\"phase\",\"from\":\"%s\",\"to\":\"%s\",\"token_id\":%u,\"seq\":%lld}\n\n",
            from_p, to_phase, token_id, (long long)wire_seq);
        if (n > 0 && !nc_http_send_all(client_fd, note, (size_t)n)) client_alive = false;
    }

    void emit_sse_delta(const char *field, const std::string &text) {
        if (!stream || !client_alive || text.empty()) return;
        std::string ev;
        ev.reserve(text.size() + 256);
        ev += "data: {\"id\":\""; ev += req_id;
        ev += "\",\"object\":\"chat.completion.chunk\",\"created\":";
        ev += std::to_string(created);
        ev += ",\"model\":\""; ev += model_name;
        ev += "\",\"choices\":[{\"index\":0,\"delta\":{\"";
        ev += field; ev += "\":\"";
        ncj_escape(ev, text);
        ev += "\"},\"finish_reason\":null}]}\n\n";
        if (!nc_http_send_str(client_fd, ev)) client_alive = false;
    }

    void flush_pending_tool(bool authenticated_close = false, uint32_t close_tid = NC_TOK_EOS) {
        /* Trim trailing whitespace from tool name */
        while (!cur_tool_name.empty() && isspace((unsigned char)cur_tool_name.back())) cur_tool_name.pop_back();
        if (cur_tool_name.empty()) {
            cur_tool_id.clear();
            cur_tool_args.clear();
            return;
        }
        size_t idx = all_tools.size();
        std::string tid = cur_tool_id.empty() ? ("call_nc_" + std::to_string(idx)) : cur_tool_id;
        std::string args = cur_tool_args.empty() ? "{}" : cur_tool_args;
        if (!nc_is_valid_json_object(args)) {
            cur_tool_name.clear();
            cur_tool_id.clear();
            cur_tool_args.clear();
            return;
        }
        all_tools.push_back({tid, cur_tool_name, args});
        if (stream && client_alive) {
            if (wire_v2 && authenticated_close) {
                std::string dc;
                dc.reserve(cur_tool_name.size() + args.size() + 192);
                dc += ": oa-decoder {\"type\":\"tool_call\",\"index\":";
                dc += std::to_string(idx);
                dc += ",\"id\":\""; ncj_escape(dc, tid);
                dc += "\",\"name\":\""; ncj_escape(dc, cur_tool_name);
                dc += "\",\"arguments_json\":\""; ncj_escape(dc, args);
                dc += "\",\"complete\":true,\"open_token_id\":";
                dc += std::to_string((unsigned)NC_TOK_TOOL_CALLS);
                dc += ",\"close_token_id\":";
                dc += std::to_string((unsigned)close_tid);
                dc += "}\n\n";
                if (!nc_http_send_str(client_fd, dc)) client_alive = false;
            }
            if (client_alive) {
                std::string ev;
                ev.reserve(cur_tool_name.size() + args.size() + 300);
                ev += "data: {\"id\":\""; ev += req_id;
                ev += "\",\"object\":\"chat.completion.chunk\",\"created\":";
                ev += std::to_string(created);
                ev += ",\"model\":\""; ev += model_name;
                ev += "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":";
                ev += std::to_string(idx);
                ev += ",\"id\":\""; ncj_escape(ev, tid);
                ev += "\",\"type\":\"function\",\"function\":{\"name\":\"";
                ncj_escape(ev, cur_tool_name);
                ev += "\",\"arguments\":\"";
                ncj_escape(ev, args);
                ev += "\"}}]},\"finish_reason\":null}]}\n\n";
                if (!nc_http_send_str(client_fd, ev)) client_alive = false;
            }
        }
        cur_tool_name.clear();
        cur_tool_id.clear();
        cur_tool_args.clear();
    }

    void flush_utf8_for_mode() {
        std::string tail = utf8.flush();
        if (tail.empty()) return;
        if (mode == MODE_THINK) { all_reasoning += tail; emit_sse_delta("reasoning_content", tail); }
        else if (mode == MODE_CONTENT) { all_content += tail; emit_sse_delta("content", tail); }
        else if (mode == MODE_TOOL_NAME) cur_tool_name += tail;
        else if (mode == MODE_TOOL_CALLID) cur_tool_id += tail;
        else if (mode == MODE_TOOL_ARGS) cur_tool_args += tail;
    }

    bool on_token(uint32_t tid, const NcTekkenTokenizer &tok) {
        if (tid == NC_TOK_EOS) {
            flush_utf8_for_mode();
            if (mode == MODE_TOOL_ARGS || mode == MODE_TOOL_NAME || mode == MODE_TOOL_CALLID) {
                flush_pending_tool(true, tid);
            }
            emit_oa_phase("stop", tid);
            return true;
        }
        completion_tokens++;
        if (tid == NC_TOK_THINK) {
            flush_utf8_for_mode();
            mode = MODE_THINK;
            emit_oa_phase("think", tid);
            return false;
        }
        if (tid == NC_TOK_END_THINK) {
            flush_utf8_for_mode();
            mode = MODE_CONTENT;
            emit_oa_phase("content", tid);
            return false;
        }
        if (tid == NC_TOK_TOOL_CALLS) {
            flush_utf8_for_mode();
            if (mode == MODE_TOOL_ARGS || mode == MODE_TOOL_NAME || mode == MODE_TOOL_CALLID) {
                flush_pending_tool(true, tid);
            }
            mode = MODE_TOOL_NAME;
            cur_tool_name.clear();
            cur_tool_id.clear();
            cur_tool_args.clear();
            emit_oa_phase("tool_call", tid);
            return false;
        }
        if (tid == NC_TOK_CALL_ID && mode == MODE_TOOL_NAME) {
            flush_utf8_for_mode();
            mode = MODE_TOOL_CALLID;
            return false;
        }
        if (tid == NC_TOK_ARGS && (mode == MODE_TOOL_NAME || mode == MODE_TOOL_CALLID)) {
            flush_utf8_for_mode();
            mode = MODE_TOOL_ARGS;
            return false;
        }
        /* Ignore stray control tokens (< 1000) */
        if (tid < (uint32_t)tok.num_special) return false;

        std::string ready = utf8.push(tok.decode_piece(tid));
        if (mode == MODE_THINK) {
            reasoning_tokens++;
            if (!ready.empty()) {
                all_reasoning += ready;
                emit_sse_delta("reasoning_content", ready);
            }
        } else if (mode == MODE_TOOL_NAME) {
            cur_tool_name += ready;
        } else if (mode == MODE_TOOL_CALLID) {
            cur_tool_id += ready;
        } else if (mode == MODE_TOOL_ARGS) {
            cur_tool_args += ready;
        } else {
            if (!ready.empty()) {
                all_content += ready;
                for (const auto &ss : stop_seqs) {
                    if (!ss.empty() && all_content.size() >= ss.size() &&
                        all_content.compare(all_content.size() - ss.size(), ss.size(), ss) == 0) {
                        hit_stop_seq = true;
                        break;
                    }
                }
                emit_sse_delta("content", ready);
            }
        }
        return hit_stop_seq || !client_alive;
    }

    void finish(const char *finish_reason, int prompt_tokens, int cached_tokens,
                double ttft_ms, double decode_ms, double decode_tok_s,
                int num_retractions = 0) {
        if (cached_tokens < 0) cached_tokens = 0;
        if (num_retractions < 0) num_retractions = 0;
        flush_utf8_for_mode();
        /* Unclosed tool call at generation end (e.g. max_tokens "length" without NC_TOK_EOS):
           never flush truncated arguments as an executable OpenAI tool_call! */
        cur_tool_name.clear();
        cur_tool_id.clear();
        cur_tool_args.clear();
        const char *fr = (!all_tools.empty() && strcmp(finish_reason, "length") != 0) ? "tool_calls" : finish_reason;
        if (stream) {
            if (!client_alive) return;
            char tail[1536];
            snprintf(tail, sizeof(tail),
                "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}]}\n\n"
                "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
                "\"choices\":[],"
                "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
                "\"prompt_tokens_details\":{\"cached_tokens\":%d,\"cached_tokens_details\":{\"device\":%d,\"host\":0,\"l3\":0}},"
                "\"completion_tokens_details\":{\"reasoning_tokens\":%d}},"
                "\"meta_info\":{\"num_retractions\":%d,\"cached_tokens\":%d,\"cached_tokens_details\":{\"device\":%d,\"host\":0,\"l3\":0}},"
                "\"psionic_metrics\":{\"ttft_ms\":%.2f,\"prefill_ms\":%.2f,\"decode_ms\":%.2f,\"decode_tok_s\":%.2f}}\n\n"
                "data: [DONE]\n\n",
                req_id.c_str(), created, model_name.c_str(), fr,
                req_id.c_str(), created, model_name.c_str(),
                prompt_tokens, completion_tokens, prompt_tokens + completion_tokens,
                cached_tokens, cached_tokens, reasoning_tokens,
                num_retractions, cached_tokens, cached_tokens,
                ttft_ms, ttft_ms, decode_ms, decode_tok_s);
            nc_http_send_all(client_fd, tail, strlen(tail));
        } else {
            std::string out;
            out.reserve(all_content.size() + all_reasoning.size() + 1280);
            out += "{\"id\":\""; out += req_id;
            out += "\",\"object\":\"chat.completion\",\"created\":";
            out += std::to_string(created);
            out += ",\"model\":\""; out += model_name;
            out += "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"";
            ncj_escape(out, all_content);
            out.push_back('"');
            if (!all_reasoning.empty()) {
                out += ",\"reasoning_content\":\"";
                ncj_escape(out, all_reasoning);
                out.push_back('"');
            }
            if (!all_tools.empty()) {
                out += ",\"tool_calls\":[";
                for (size_t i = 0; i < all_tools.size(); i++) {
                    if (i) out.push_back(',');
                    out += "{\"id\":\""; ncj_escape(out, all_tools[i].id);
                    out += "\",\"type\":\"function\",\"function\":{\"name\":\"";
                    ncj_escape(out, all_tools[i].name);
                    out += "\",\"arguments\":\"";
                    ncj_escape(out, all_tools[i].arguments);
                    out += "\"}}";
                }
                out.push_back(']');
            }
            char ubuf[1024];
            snprintf(ubuf, sizeof(ubuf),
                "},\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,"
                "\"total_tokens\":%d,\"prompt_tokens_details\":{\"cached_tokens\":%d,\"cached_tokens_details\":{\"device\":%d,\"host\":0,\"l3\":0}},"
                "\"completion_tokens_details\":{\"reasoning_tokens\":%d}},"
                "\"meta_info\":{\"num_retractions\":%d,\"cached_tokens\":%d,\"cached_tokens_details\":{\"device\":%d,\"host\":0,\"l3\":0}},"
                "\"psionic_metrics\":{\"ttft_ms\":%.2f,\"prefill_ms\":%.2f,\"decode_ms\":%.2f,\"decode_tok_s\":%.2f}}",
                fr, prompt_tokens, completion_tokens, prompt_tokens + completion_tokens,
                cached_tokens, cached_tokens, reasoning_tokens,
                num_retractions, cached_tokens, cached_tokens,
                ttft_ms, ttft_ms, decode_ms, decode_tok_s);
            out += ubuf;
            nc_http_send_json_ex(client_fd, 200, "OK", out, wire_v2);
        }
    }
};

static bool nc_resolve_model_defaults(
    bool enabled,
    const char *explicit_dir,
    const char *argv0,
    const std::string &cli_flags_nl,
    std::string &out_json,
    std::string &out_tsv,
    std::string &err_out
) {
    out_json.clear();
    out_tsv.clear();
    err_out.clear();
    if (!enabled) {
        out_json = "{\"enabled\":false,\"matched_id\":null,\"file\":null,\"reason\":null,\"applied\":[]}";
        return true;
    }

    auto is_dir = [](const std::string &p) -> bool {
        struct stat st;
        return !p.empty() && stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
    };
    std::string dir_path;
    if (explicit_dir && explicit_dir[0]) {
        if (!is_dir(explicit_dir)) {
            err_out = std::string("cannot open --model-defaults-dir '") + explicit_dir + "'";
            return false;
        }
        dir_path = explicit_dir;
    } else if (is_dir("psionic/configs/model_defaults")) {
        dir_path = "psionic/configs/model_defaults";
    } else if (is_dir("configs/model_defaults")) {
        dir_path = "configs/model_defaults";
    } else if (argv0 && argv0[0]) {
        std::string a0(argv0);
        size_t sl = a0.find_last_of("/\\");
        if (sl != std::string::npos) {
            std::string base = a0.substr(0, sl);
            const char *rels[3] = {
                "/../configs/model_defaults",
                "/../../psionic/configs/model_defaults",
                "/../../configs/model_defaults"
            };
            for (int r = 0; r < 3; r++) {
                if (is_dir(base + rels[r])) { dir_path = base + rels[r]; break; }
            }
        }
    }

    std::vector<std::string> fnames, fjsons;
    if (!dir_path.empty()) {
        DIR *dp = opendir(dir_path.c_str());
        if (!dp) {
            if (explicit_dir && explicit_dir[0]) {
                err_out = "cannot read --model-defaults-dir '" + dir_path + "'";
                return false;
            }
        } else {
            std::vector<std::string> names;
            struct dirent *de;
            while ((de = readdir(dp)) != nullptr) {
                std::string nm(de->d_name);
                if (nm.size() <= 5 || nm[0] == '.' || nm.compare(nm.size() - 5, 5, ".json") != 0) continue;
                names.push_back(nm);
            }
            closedir(dp);
            std::sort(names.begin(), names.end());
            if (names.size() > 4u) {
                err_out = "model_defaults catalog exceeds 4 files in '" + dir_path + "'";
                return false;
            }
            for (size_t i = 0; i < names.size(); i++) {
                std::string full = dir_path + "/" + names[i];
                FILE *fp = fopen(full.c_str(), "rb");
                if (!fp || fseek(fp, 0, SEEK_END) != 0) {
                    if (fp) fclose(fp);
                    err_out = "failed opening model_defaults '" + full + "'";
                    return false;
                }
                long sz = ftell(fp);
                if (sz <= 0 || sz > (1L << 20) || fseek(fp, 0, SEEK_SET) != 0) {
                    fclose(fp);
                    err_out = "invalid model_defaults size '" + full + "'";
                    return false;
                }
                std::string jb((size_t)sz, '\0');
                if (fread(&jb[0], 1, (size_t)sz, fp) != (size_t)sz) {
                    fclose(fp);
                    err_out = "failed reading model_defaults '" + full + "'";
                    return false;
                }
                fclose(fp);
                fnames.push_back(names[i]);
                fjsons.push_back(jb);
            }
        }
    }

#ifdef NC_HAS_COAX_CONFIG
    uint64_t mem_bytes = 68719476736ULL;
    int apple_fam = 0;
    std::string dev_name = "GPU";
#if defined(__APPLE__)
    const char *act_bk = "metal";
    {
        size_t sz = sizeof(mem_bytes);
        (void)sysctlbyname("hw.memsize", &mem_bytes, &sz, nullptr, 0);
        char brand[128] = {0};
        size_t bsz = sizeof(brand) - 1u;
        if (sysctlbyname("machdep.cpu.brand_string", brand, &bsz, nullptr, 0) == 0 && brand[0]) dev_name = brand;
        else dev_name = "Apple M5";
        if (dev_name.find("M5") != std::string::npos) apple_fam = 10;
        else apple_fam = 9;
    }
#else
    const char *act_bk = "cuda";
#endif
    coax_string cs_fn[4], cs_fj[4];
    for (int i = 0; i < 4; i++) {
        cs_fn[i].data  = (i < (int)fnames.size()) ? fnames[(size_t)i].c_str() : "";
        cs_fn[i].count = (i < (int)fnames.size()) ? (int64_t)fnames[(size_t)i].size() : 0;
        cs_fj[i].data  = (i < (int)fjsons.size()) ? fjsons[(size_t)i].c_str() : "";
        cs_fj[i].count = (i < (int)fjsons.size()) ? (int64_t)fjsons[(size_t)i].size() : 0;
    }
    coax_string cs_arch = { "nemochonk", 9 };
    coax_string cs_mtyp = { "nemochonk", 9 };
    coax_string cs_qmet = { "", 0 };
    coax_string cs_qkv  = { "", 0 };
    coax_string cs_bknd = { act_bk, (int64_t)strlen(act_bk) };
    coax_string cs_tpuv = { "", 0 };
    coax_string cs_devn = { dev_name.c_str(), (int64_t)dev_name.size() };
    coax_string cs_clif = { cli_flags_nl.c_str(), (int64_t)cli_flags_nl.size() };
    char jbuf[8192] = {0}, tbuf[4096] = {0}, ebuf[512] = {0};
    int32_t cnts[5] = {0, 0, 0, 0, 0};
    int64_t rc = md_resolve_catalog_c(
        true, (int64_t)fnames.size(),
        cs_fn[0], cs_fj[0], cs_fn[1], cs_fj[1], cs_fn[2], cs_fj[2], cs_fn[3], cs_fj[3],
        cs_arch, cs_mtyp, cs_qmet, cs_qkv, 1,
        cs_bknd, 0, 0, apple_fam, cs_tpuv, cs_devn, (int64_t)mem_bytes, cs_clif,
        (coax_v_u8){ (uint8_t *)jbuf, sizeof(jbuf) - 1u },
        (coax_v_u8){ (uint8_t *)tbuf, sizeof(tbuf) - 1u },
        (coax_v_u8){ (uint8_t *)ebuf, sizeof(ebuf) - 1u },
        (coax_v_s32){ cnts, 5 }
    );
    if (rc != 0) {
        int el = (cnts[2] > 0 && (size_t)cnts[2] < sizeof(ebuf)) ? (int)cnts[2] : 0;
        ebuf[el] = '\0';
        err_out = el > 0 ? ebuf : "model_defaults resolution failed";
        return false;
    }
    out_json.assign(jbuf, (cnts[0] > 0 && (size_t)cnts[0] < sizeof(jbuf)) ? (size_t)cnts[0] : 0u);
    out_tsv.assign(tbuf, (cnts[1] > 0 && (size_t)cnts[1] < sizeof(tbuf)) ? (size_t)cnts[1] : 0u);
    return true;
#else
    (void)cli_flags_nl;
    out_json = "{\"enabled\":true,\"matched_id\":null,\"file\":null,\"reason\":null,\"applied\":[]}";
    return true;
#endif
}

#ifndef NEMOCHONK_SERVE_NO_MAIN
/* ---- Main Entry Point (CLI --prompt OR OpenAI HTTP Server) --------------- */
int main(int argc, char **argv) {
#if defined(PSIONIC_SANDBOX_HEADER) && !defined(_WIN32)
    if (psionic_sandbox_has_trap_flag(argc, argv)) {
        return psionic_sandbox_run_trap_selftest("psionic-nemochonk-serve");
    }
#endif
    NcMetalConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.max_seq = 32768;
    cfg.prefill_chunk = 512;
    cfg.mtp_depth = -1;
    cfg.verbose = 1;

    std::string host = "127.0.0.1";
    int port = 8095;
    int64_t parent_pid = 0;
    std::string model_id = "local/mistral-5-nano";
    std::string cli_prompt;
    std::string default_effort = "high";
    int cli_max_tokens = 256;
    float cli_temp = 0.0f;
    const char *model_defaults_dir = getenv("PSIONIC_MODEL_DEFAULTS_DIR");
    bool enable_model_defaults = true;
    std::string cli_flags_nl;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (strncmp(a, "--", 2) == 0) {
            const char *eq = strchr(a, '=');
            size_t fl = eq ? (size_t)(eq - a) : strlen(a);
            cli_flags_nl.append(a, fl);
            cli_flags_nl.push_back('\n');
            if (strcmp(a, "--max-ctx") == 0) cli_flags_nl += "--max-seq\n";
            if (strcmp(a, "--no-mtp") == 0) cli_flags_nl += "--mtp-depth\n";
        }
        if ((strcmp(a, "--model") == 0 || strcmp(a, "-m") == 0) && i + 1 < argc) cfg.model_dir = argv[++i];
        else if (strcmp(a, "--kernels") == 0 && i + 1 < argc) cfg.kernels_path = argv[++i];
        else if (strcmp(a, "--host") == 0 && i + 1 < argc) host = argv[++i];
        else if ((strcmp(a, "--port") == 0 || strcmp(a, "-p") == 0) && i + 1 < argc) port = atoi(argv[++i]);
        else if (strcmp(a, "--max-seq") == 0 && i + 1 < argc) cfg.max_seq = atoi(argv[++i]);
        else if (strcmp(a, "--max-ctx") == 0 && i + 1 < argc) cfg.max_seq = atoi(argv[++i]);
        else if (strcmp(a, "--prefill-chunk") == 0 && i + 1 < argc) cfg.prefill_chunk = atoi(argv[++i]);
        else if (strcmp(a, "--mtp-depth") == 0 && i + 1 < argc) cfg.mtp_depth = atoi(argv[++i]);
        else if (strcmp(a, "--no-mtp") == 0) cfg.mtp_depth = 0;
        else if (strcmp(a, "--model-id") == 0 && i + 1 < argc) model_id = argv[++i];
        else if (strcmp(a, "--prompt") == 0 && i + 1 < argc) cli_prompt = argv[++i];
        else if (strcmp(a, "--max-tokens") == 0 && i + 1 < argc) cli_max_tokens = atoi(argv[++i]);
        else if (strcmp(a, "--temp") == 0 && i + 1 < argc) cli_temp = (float)atof(argv[++i]);
        else if (strcmp(a, "--effort") == 0 && i + 1 < argc) default_effort = argv[++i];
        else if (strcmp(a, "--model-defaults-dir") == 0 && i + 1 < argc) model_defaults_dir = argv[++i];
        else if (strcmp(a, "--disable-model-defaults") == 0) enable_model_defaults = false;
        else if (strcmp(a, "--quiet") == 0) cfg.verbose = 0;
        else if (strcmp(a, "--parent-pid") == 0 && i + 1 < argc) {
            if (psionic_parent_watch_parse_pid(argv[++i], &parent_pid) != 0) {
                fprintf(stderr, "error: invalid --parent-pid %s\n", argv[i]);
                return 2;
            }
        }
        else if (strncmp(a, "--parent-pid=", 13) == 0) {
            if (psionic_parent_watch_parse_pid(a + 13, &parent_pid) != 0) {
                fprintf(stderr, "error: invalid --parent-pid %s\n", a + 13);
                return 2;
            }
        }
        else if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) {
            fprintf(stderr,
                "Usage: psionic-nemochonk-serve --model DIR [options]\n"
                "  --model DIR         Directory with params.json, tekken.json, consolidated-*.safetensors\n"
                "  --kernels PATH      Path to nemochonk-kernels.metal\n"
                "  --host ADDR         Bind host (default 127.0.0.1)\n"
                "  --port PORT         Bind port (default 8095)\n"
                "  --parent-pid PID    Exit cleanly when parent process PID exits\n"
                "  --max-seq N         Max KV context length (default 32768)\n"
                "  --prefill-chunk N   Prefill batch size (default 512)\n"
                "  --mtp-depth N       Speculative MTP draft depth 0..7 (default auto=3)\n"
                "  --no-mtp            Disable MTP speculative decoding\n"
                "  --model-id ID       Served model ID (default local/mistral-5-nano)\n"
                "  --prompt TEXT       Run one-shot CLI generation and exit\n"
                "  --max-tokens N      Max tokens for --prompt (default 256)\n"
                "  --temp F            Temperature for --prompt (default 0.0 greedy)\n"
                "  --effort LEVEL      Default reasoning effort: low|high|max|none (default high)\n"
                "  --test-confinement-trap  Run post-init OS confinement red-team self-test and exit\n");
            return 0;
        }
    }
    std::string md_json, md_tsv, md_err;
    if (!nc_resolve_model_defaults(enable_model_defaults, model_defaults_dir,
                                   argc > 0 ? argv[0] : nullptr, cli_flags_nl,
                                   md_json, md_tsv, md_err)) {
        fprintf(stderr, "error: %s\n", md_err.c_str());
        return 1;
    }
    {
        size_t lp = 0;
        while (lp < md_tsv.size()) {
            size_t nl = md_tsv.find('\n', lp);
            std::string line = (nl == std::string::npos) ? md_tsv.substr(lp) : md_tsv.substr(lp, nl - lp);
            size_t t1 = line.find('\t');
            if (t1 != std::string::npos) {
                std::string f = line.substr(0, t1);
                size_t t2 = line.find('\t', t1 + 1);
                std::string v = (t2 == std::string::npos) ? line.substr(t1 + 1) : line.substr(t1 + 1, t2 - t1 - 1);
                if (f == "--max-seq" || f == "--max-ctx") cfg.max_seq = atoi(v.c_str());
                else if (f == "--prefill-chunk") cfg.prefill_chunk = atoi(v.c_str());
                else if (f == "--mtp-depth") cfg.mtp_depth = atoi(v.c_str());
            }
            if (nl == std::string::npos) break;
            lp = nl + 1;
        }
    }

    if (!cfg.model_dir || !cfg.model_dir[0]) {
        const char *home = getenv("HOME");
        static char def_dir[512];
        if (home && home[0]) {
            snprintf(def_dir, sizeof(def_dir), "%s/.openagents/models/mistral-5-nano", home);
            cfg.model_dir = def_dir;
        } else {
            fprintf(stderr, "error: --model DIR is required\n");
            return 2;
        }
    }

    PsionicParentWatch parent_watch;
    memset(&parent_watch, 0, sizeof(parent_watch));
    if (parent_pid > 0) {
        if (psionic_parent_watch_start(&parent_watch, parent_pid, nc_on_parent_exit, nullptr) != 0) {
            fprintf(stderr, "error: invalid or unwatchable --parent-pid %lld\n", (long long)parent_pid);
            return 2;
        }
        if (g_nc_stop || psionic_parent_watch_triggered(&parent_watch)) {
            psionic_parent_watch_stop(&parent_watch);
            return 0;
        }
    }

    /* Load Tekken v15 tokenizer */
    double t0 = nc_now_ms();
    NcTekkenTokenizer tok;
    std::string tok_err;
    std::string tekken_path = std::string(cfg.model_dir) + "/tekken.json";
    if (!tok.load(tekken_path, tok_err)) {
        fprintf(stderr, "error: Tekken load failed: %s\n", tok_err.c_str());
        return 1;
    }
    if (cfg.verbose) {
        fprintf(stderr, "[nemochonk] loaded Tekken v15 (%d vocab, %d special) in %.0f ms\n",
                tok.vocab_size, tok.num_special, nc_now_ms() - t0);
    }

    /* Open Metal engine */
    char err[512] = {0};
    NcMetalEngine *eng = nc_metal_open(&cfg, err, sizeof(err));
    if (!eng) {
        fprintf(stderr, "error: nc_metal_open failed: %s\n", err);
        return 1;
    }

    /* One-shot CLI mode */
    if (!cli_prompt.empty()) {
        std::vector<uint32_t> prompt_toks;
        prompt_toks.push_back(NC_TOK_BOS);
        if (!default_effort.empty()) {
            std::string eff = default_effort;
            if (eff == "none" || eff == "off" || eff == "minimal") eff = "low";
            else if (eff == "medium") eff = "high";
            else if (eff == "xhigh") eff = "max";
            if (eff != "low" && eff != "high" && eff != "max") eff = "high";
            prompt_toks.push_back(NC_TOK_MODEL_SETTINGS);
            tok.encode_text("{\"reasoning_effort\": \"" + eff + "\"}", prompt_toks);
            prompt_toks.push_back(NC_TOK_END_SETTINGS);
        }
        prompt_toks.push_back(NC_TOK_INST);
        tok.encode_text(cli_prompt, prompt_toks);
        prompt_toks.push_back(NC_TOK_END_INST);

        double pf0 = nc_now_ms(), gsec = 0.0;
        if (nc_metal_forward(eng, prompt_toks.data(), (int)prompt_toks.size(), 1, &gsec, err, sizeof(err)) != 0) {
            fprintf(stderr, "error: prefill failed: %s\n", err);
            nc_metal_close(eng);
            return 1;
        }
        double pf_ms = nc_now_ms() - pf0;
        fprintf(stderr, "[nemochonk] prefill %zu tok in %.1f ms (%.1f tok/s)\n",
                prompt_toks.size(), pf_ms, (double)prompt_toks.size() * 1000.0 / (pf_ms > 0.01 ? pf_ms : 0.01));

        uint64_t rng = (uint64_t)time(NULL) ^ 0x55aa1234ULL;
        NcUtf8Stream u8;
        auto emit_cli_tok = [&](uint32_t tid) {
            if (tid == NC_TOK_THINK) { fwrite("<think>\n", 1, 8, stdout); fflush(stdout); }
            else if (tid == NC_TOK_END_THINK) { fwrite("\n</think>\n", 1, 10, stdout); fflush(stdout); }
            else if (tid >= (uint32_t)tok.num_special) {
                std::string s = u8.push(tok.decode_piece(tid));
                if (!s.empty()) { fwrite(s.data(), 1, s.size(), stdout); fflush(stdout); }
            }
        };

        double d0 = nc_now_ms();
        int gen = 0, spec_steps = 0, spec_acc = 0;
        if (cli_max_tokens > 0) {
            uint32_t cur_tok = nc_metal_sample(eng, cli_temp, 1.0f, 0.005f, &rng);
            if (cur_tok != NC_TOK_EOS) {
                gen++;
                emit_cli_tok(cur_tok);
                while (gen < cli_max_tokens) {
                    int rem = cli_max_tokens - gen;
                    uint32_t out_toks[8] = {0};
                    int acc = 0;
                    double step_gs = 0.0;
                    int n_new = nc_metal_step_spec(eng, cur_tok, rem, cli_temp, 1.0f, 0.005f, &rng,
                                                   out_toks, &acc, &step_gs, err, sizeof(err));
                    if (n_new <= 0) {
                        fprintf(stderr, "\nerror: decode failed: %s\n", err);
                        break;
                    }
                    gsec += step_gs;
                    spec_steps++;
                    spec_acc += acc;
                    bool hit_eos = false;
                    for (int k = 0; k < n_new; k++) {
                        if (out_toks[k] == NC_TOK_EOS) {
                            if (k < acc) nc_metal_trim_spec(eng, k);
                            hit_eos = true;
                            break;
                        }
                        gen++;
                        emit_cli_tok(out_toks[k]);
                        if (gen >= cli_max_tokens) break;
                    }
                    if (hit_eos || gen >= cli_max_tokens) break;
                    cur_tok = out_toks[n_new - 1];
                }
            }
        }
        std::string tail = u8.flush();
        if (!tail.empty()) fwrite(tail.data(), 1, tail.size(), stdout);
        fputc('\n', stdout);
        double d_ms = nc_now_ms() - d0;
        NcMetalInfo minfo;
        nc_metal_info(eng, &minfo);
        fprintf(stderr, "[nemochonk] decode %d tok in %.1f ms (%.2f tok/s, steps=%d, mtp_depth=%d, acc=%.2f tok/step)\n",
                gen, d_ms, gen > 0 ? (double)gen * 1000.0 / (d_ms > 0.01 ? d_ms : 0.01) : 0.0,
                spec_steps, minfo.mtp_depth, spec_steps > 0 ? 1.0 + (double)spec_acc / (double)spec_steps : 1.0);
        nc_metal_close(eng);
        return 0;
    }

    /* HTTP Server mode (use sigaction without SA_RESTART so SIGTERM wakes accept() immediately) */
    {
        struct sigaction sa_stop;
        memset(&sa_stop, 0, sizeof(sa_stop));
        sa_stop.sa_handler = nc_on_signal;
        sigemptyset(&sa_stop.sa_mask);
        sa_stop.sa_flags = 0;
        sigaction(SIGINT, &sa_stop, nullptr);
        sigaction(SIGTERM, &sa_stop, nullptr);
    }
    signal(SIGPIPE, SIG_IGN);

    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) { perror("socket"); nc_metal_close(eng); return 1; }
    int opt = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host.c_str(), &sa.sin_addr) != 1) {
        fprintf(stderr, "error: invalid bind host %s\n", host.c_str());
        close(lfd); nc_metal_close(eng); return 1;
    }
    if (bind(lfd, (struct sockaddr *)&sa, sizeof(sa)) != 0) {
        perror("bind"); close(lfd); nc_metal_close(eng); return 1;
    }
    if (listen(lfd, 16) != 0) {
        perror("listen"); psionic_parent_watch_stop(&parent_watch); close(lfd); nc_metal_close(eng); return 1;
    }
    int bound_port = port;
    {
        struct sockaddr_in bound;
        socklen_t blen = sizeof(bound);
        if (getsockname(lfd, (struct sockaddr *)&bound, &blen) == 0) {
            bound_port = (int)ntohs(bound.sin_port);
        }
    }
    psionic_parent_watch_set_listener(&parent_watch, lfd, host.c_str(), bound_port);
#if defined(PSIONIC_SANDBOX_HEADER) && !defined(_WIN32)
    {
        char sb_err[256] = {0};
        if (psionic_sandbox_enter_sidecar(cfg.model_dir, cfg.kernels_path, nullptr, sb_err, sizeof(sb_err)) != 0) {
            fprintf(stderr, "error: post-init confinement failed: %s\n", sb_err);
            psionic_parent_watch_stop(&parent_watch);
            close(lfd);
            nc_metal_close(eng);
            return 1;
        }
    }
#endif
    fprintf(stderr, "[nemochonk] listening on http://%s:%d/v1 (model=%s, max_seq=%d)\n",
            host.c_str(), bound_port, model_id.c_str(), cfg.max_seq);

    std::mutex infer_mu;
    std::vector<uint32_t> cached_tokens;
    std::vector<uint32_t> sys_snap_tokens;
    NcStateSnap *sys_snap = nullptr;
    std::atomic<uint64_t> req_seq{1};
    std::atomic<uint64_t> gpu_step_heartbeat{0};
    std::atomic<uint64_t> cache_dev_hits{0};
    std::atomic<uint64_t> cache_dev_toks{0};
    std::atomic<uint64_t> cache_evictions{0};

    struct PrefillPingCtx {
        int fd;
        bool stream;
        bool alive;
    };
    PsionicAbortRegistry abort_reg;
    psionic_abort_reg_init(&abort_reg);
    struct NcAbortGuard {
        PsionicAbortRegistry *reg;
        int tok;
        NcAbortGuard(PsionicAbortRegistry *r, const char *crid) : reg(r), tok(psionic_abort_reg_enter(r, nullptr, crid, nullptr)) {}
        ~NcAbortGuard() { psionic_abort_reg_leave(reg, tok); }
    };
    auto prefill_ping = [](int done, int total, void *vctx) -> int {
        if (g_nc_stop || psionic_abort_tls_should_abort()) return 1;
        PrefillPingCtx *ctx = (PrefillPingCtx *)vctx;
        if (!ctx->stream) return 0;
        char note[128];
        int n = snprintf(note, sizeof(note), ": oa-status {\"phase\":\"prefill\",\"done\":%d,\"total\":%d}\n\n", done, total);
        if (!nc_http_send_all(ctx->fd, note, (size_t)n)) {
            ctx->alive = false;
            return 1;
        }
        return 0;
    };

    while (!g_nc_stop) {
        int cfd = accept(lfd, nullptr, nullptr);
        if (cfd < 0) {
            if (!g_nc_stop && errno == EINTR) continue;
            break;
        }
        if (g_nc_stop) {
            close(cfd);
            break;
        }
        int nodelay = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        std::thread([&, cfd]() {
            std::string method, path, query, raw_hdrs, body;
            if (!nc_http_read_request(cfd, method, path, query, raw_hdrs, body)) {
                close(cfd);
                return;
            }

            if (method == "OPTIONS") {
                const char *cors =
                    "HTTP/1.1 204 No Content\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                    "Access-Control-Allow-Headers: Content-Type, Authorization, X-Psionic-Wire\r\n"
                    "Access-Control-Expose-Headers: X-Psionic-Wire\r\n"
                    "Connection: close\r\n\r\n";
                nc_http_send_all(cfd, cors, strlen(cors));
                close(cfd);
                return;
            }

            if (method == "GET" && (path == "/health" || path == "/v1/health")) {
                NcMetalInfo info;
                nc_metal_info(eng, &info);
                int live_inf = psionic_abort_reg_in_flight(&abort_reg);
                int draining = psionic_abort_reg_draining(&abort_reg);
                int64_t fb_gpu = (int64_t)(info.weights_bytes + info.state_bytes);
                PsionicResidencySnapshot rsnap;
                psionic_sample_residency_with_peak(&abort_reg.peak_footprint_bytes, fb_gpu, &rsnap);
                char rfields[320];
                (void)psionic_format_residency_fields_json(rfields, sizeof(rfields), live_inf, draining, &rsnap);
                std::string esc_model;
                ncj_escape(esc_model, model_id);
                nc_http_send_json(cfd, 200, "OK",
                    "{\"ok\":true,\"status\":\"ok\",\"model\":\"" + esc_model + "\"" + std::string(rfields) + "}");
                close(cfd);
                return;
            }

            if (method == "POST" && path == "/v1/abort") {
                if (!psionic_peer_is_loopback(cfd)) {
                    nc_http_send_json(cfd, 403, "Forbidden",
                        "{\"error\":{\"message\":\"POST /v1/abort requires loopback client\",\"type\":\"permission_error\"}}");
                    close(cfd);
                    return;
                }
                int abort_all = 0;
                char target_id[PSIONIC_ABORT_REQ_ID_MAX];
                if (psionic_parse_abort_json(body.data(), body.size(), &abort_all, target_id, sizeof(target_id)) != 0) {
                    nc_http_send_json(cfd, 400, "Bad Request",
                        "{\"error\":{\"message\":\"invalid JSON body for /v1/abort\",\"type\":\"invalid_request_error\"}}");
                    close(cfd);
                    return;
                }
                int pre_inf = psionic_abort_reg_in_flight(&abort_reg);
                int aborted = psionic_abort_reg_trigger(&abort_reg, abort_all, target_id);
                if (abort_all && aborted == 0 && pre_inf > 0) aborted = pre_inf;
                int post_inf = psionic_abort_reg_in_flight(&abort_reg);
                int draining = psionic_abort_reg_draining(&abort_reg);
                NcMetalInfo info;
                nc_metal_info(eng, &info);
                int64_t fb_gpu = (int64_t)(info.weights_bytes + info.state_bytes);
                PsionicResidencySnapshot rsnap;
                psionic_sample_residency_with_peak(&abort_reg.peak_footprint_bytes, fb_gpu, &rsnap);
                char abuf[512];
                int an = psionic_format_abort_response_json(abuf, sizeof(abuf), aborted, post_inf, draining, &rsnap);
                nc_http_send_json(cfd, 200, "OK", std::string(abuf, an > 0 ? (size_t)an : 0u));
                close(cfd);
                return;
            }

            if (method == "GET" && (path == "/props" || path == "/server_info" || path == "/get_server_info")) {
                NcMetalInfo info;
                nc_metal_info(eng, &info);
#if defined(__APPLE__)
                const char *bk_str = "psionic-metal";
                const char *act_bk = "metal";
                int kc_hit = pm_last_kernel_cache_hit() ? 1 : 0;
                double kc_ms = pm_last_compile_ms();
#else
                const char *bk_str = "psionic-cuda";
                const char *act_bk = "cuda";
                int kc_hit = pc_last_kernel_cache_hit() ? 1 : 0;
                double kc_ms = pc_last_compile_ms();
#endif
                int live_inf = psionic_abort_reg_in_flight(&abort_reg);
                int draining = psionic_abort_reg_draining(&abort_reg);
                int64_t fb_gpu = (int64_t)(info.weights_bytes + info.state_bytes);
                PsionicResidencySnapshot rsnap;
                psionic_sample_residency_with_peak(&abort_reg.peak_footprint_bytes, fb_gpu, &rsnap);
                char syb_fields[1536];
                (void)psionic_format_server_info_syb_fields_json(
                    syb_fields, sizeof(syb_fields), live_inf, draining, &rsnap, kc_hit, kc_ms);
                int64_t alloc_mb = fb_gpu / (1024LL * 1024LL);
                const char *mdj = !md_json.empty()
                    ? md_json.c_str()
                    : "{\"enabled\":false,\"matched_id\":null,\"file\":null,\"reason\":null,\"applied\":[]}";
                std::string esc_model;
                ncj_escape(esc_model, model_id);
                char pbuf[12800];
                snprintf(pbuf, sizeof(pbuf),
                    "{\"ok\":true,\"status\":\"ok\",\"engine_build\":\"psionic-nemochonk-v1\","
                    "\"psionic_wire_versions\":[1,2],"
                    "\"backend\":\"%s\",\"active_backend\":\"%s\","
                    "\"model\":\"%s\",\"model_id\":\"%s\",\"model_family\":\"nemochonk\",\"architecture\":\"nemochonk\","
                    "\"weights_sha256\":\"0000000000000000000000000000000000000000000000000000000000000000\","
                    "\"manifest_root\":null,\"lora_manifest_root\":null,\"active_lora_id\":null,\"active_lora_path\":null,"
                    "\"max_ctx\":%d,\"kv_dtype\":\"bf16\",\"mtp_ready\":%s,\"dflash_ready\":false,\"draft_k\":%d,"
                    "\"vision_ready\":false,\"template_sha256\":null,\"chat_template_override\":null,"
                    "\"thinking_control\":\"reasoning_effort\",\"max_slots\":1,\"supports_tools\":true,"
                    "\"decoder_harness\":true,\"zdr\":false,\"cache_ttl_sec\":0,\"disk_cache_encrypted\":false,"
                    "\"gpu_allocated_mb\":%lld,\"ple_mmap_mb\":0,\"estimated_device_inf_mb\":%lld,\"estimated_host_inf_mb\":0,"
                    "\"default_generation_settings\":{\"n_ctx\":%d,\"max_ctx\":%d},"
                    "\"capacities\":{\"max_ctx\":%d,\"max_slots\":1,\"kv_cache_tokens\":%d,"
                    "\"qsa_slots\":0,\"gdn_slots\":1,\"swa_slots\":0,\"prefix_slots\":1},"
                    "\"capabilities\":{\"strict_tools\":false,\"structural_tag\":false,\"external_corpus\":false,"
                    "\"max_new_tokens_zero\":true,\"responses_api\":false,\"health_generate\":true,"
                    "\"tiered_cache_telemetry\":true,\"vision\":false,\"speculative_decoding\":%s},"
                    "\"model_defaults\":%s,"
                    "\"cache_stats\":{\"device_hits\":%llu,\"host_hits\":0,\"l3_hits\":0,"
                    "\"device_tokens\":%llu,\"host_tokens\":0,\"l3_tokens\":0,"
                    "\"evictions\":%llu,\"num_retractions_total\":0}%s}",
                    bk_str, act_bk, esc_model.c_str(), esc_model.c_str(),
                    info.max_seq, info.mtp_ready ? "true" : "false", info.mtp_depth,
                    (long long)alloc_mb, (long long)alloc_mb,
                    info.max_seq, info.max_seq,
                    info.max_seq, info.max_seq,
                    info.mtp_ready ? "true" : "false",
                    mdj,
                    (unsigned long long)cache_dev_hits.load(std::memory_order_relaxed),
                    (unsigned long long)cache_dev_toks.load(std::memory_order_relaxed),
                    (unsigned long long)cache_evictions.load(std::memory_order_relaxed),
                    syb_fields);
                nc_http_send_json(cfd, 200, "OK", pbuf);
                close(cfd);
                return;
            }

            if (method == "GET" && path == "/health_generate") {
                double t_hg0 = nc_now_ms();
                int timeout_ms = nc_parse_query_int(query, "timeout_ms", 5000);
                if (timeout_ms < 100) timeout_ms = 100;
                if (timeout_ms > 30000) timeout_ms = 30000;
                int require_step = nc_parse_query_int(query, "require_step", 0);
#if defined(__APPLE__)
                const char *act_bk = "metal";
#else
                const char *act_bk = "cuda";
#endif
                if (g_nc_stop || !eng) {
                    char hb[256];
                    snprintf(hb, sizeof(hb),
                             "{\"ok\":false,\"status\":\"unhealthy\",\"error\":\"server_unavailable\",\"elapsed_ms\":%.1f}",
                             nc_now_ms() - t_hg0);
                    nc_http_send_json(cfd, 503, "Service Unavailable", hb);
                    close(cfd);
                    return;
                }
                uint64_t hb0 = gpu_step_heartbeat.load(std::memory_order_relaxed);
                double deadline = t_hg0 + (double)timeout_ms;
                for (;;) {
                    if (g_nc_stop) {
                        char hb[256];
                        snprintf(hb, sizeof(hb),
                                 "{\"ok\":false,\"status\":\"unhealthy\",\"error\":\"server_stopping\",\"elapsed_ms\":%.1f}",
                                 nc_now_ms() - t_hg0);
                        nc_http_send_json(cfd, 503, "Service Unavailable", hb);
                        close(cfd);
                        return;
                    }
                    if (!require_step && gpu_step_heartbeat.load(std::memory_order_relaxed) > hb0) {
                        char hb[256];
                        snprintf(hb, sizeof(hb),
                                 "{\"ok\":true,\"status\":\"healthy\",\"active_backend\":\"%s\",\"elapsed_ms\":%.1f,\"generated_tokens\":0,\"queue_state\":\"active\"}",
                                 act_bk, nc_now_ms() - t_hg0);
                        nc_http_send_json(cfd, 200, "OK", hb);
                        close(cfd);
                        return;
                    }
                    if (infer_mu.try_lock()) {
                        /* Preserve live KV/GDP state via temporary snapshot so cached_tokens & sys_snap stay 100% untouched. */
                        NcStateSnap *saved = !cached_tokens.empty() ? nc_metal_snap_save(eng) : nullptr;
                        uint32_t ptok = NC_TOK_BOS;
                        double psec = 0.0;
                        char perr[256] = {0};
                        nc_metal_reset(eng);
                        int prc = nc_metal_forward(eng, &ptok, 1, 1, &psec, perr, sizeof(perr));
                        if (saved) {
                            (void)nc_metal_snap_restore(eng, saved);
                            nc_metal_snap_free(saved);
                        } else {
                            nc_metal_reset(eng);
                        }
                        if (prc == 0) gpu_step_heartbeat.fetch_add(1, std::memory_order_relaxed);
                        infer_mu.unlock();
                        char hb[256];
                        if (prc == 0) {
                            snprintf(hb, sizeof(hb),
                                     "{\"ok\":true,\"status\":\"healthy\",\"active_backend\":\"%s\",\"elapsed_ms\":%.1f,\"generated_tokens\":1,\"queue_state\":\"idle\"}",
                                     act_bk, nc_now_ms() - t_hg0);
                            nc_http_send_json(cfd, 200, "OK", hb);
                        } else {
                            snprintf(hb, sizeof(hb),
                                     "{\"ok\":false,\"status\":\"unhealthy\",\"error\":\"probe_forward_failed\",\"elapsed_ms\":%.1f}",
                                     nc_now_ms() - t_hg0);
                            nc_http_send_json(cfd, 503, "Service Unavailable", hb);
                        }
                        close(cfd);
                        return;
                    }
                    if (nc_now_ms() >= deadline) {
                        char hb[256];
                        snprintf(hb, sizeof(hb),
                                 "{\"ok\":false,\"status\":\"wedged\",\"error\":\"gpu_queue_timeout\",\"elapsed_ms\":%.1f}",
                                 nc_now_ms() - t_hg0);
                        nc_http_send_json(cfd, 504, "Gateway Timeout", hb);
                        close(cfd);
                        return;
                    }
                    usleep(5000);
                }
            }

            if (method == "GET" && (path == "/v1/models" || path == "/models")) {
                NcMetalInfo info;
                nc_metal_info(eng, &info);
                char mbuf[512];
                snprintf(mbuf, sizeof(mbuf),
                    "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\","
                    "\"owned_by\":\"mistralai\",\"context_window\":%d}]}",
                    model_id.c_str(), info.max_seq);
                nc_http_send_json(cfd, 200, "OK", mbuf);
                close(cfd);
                return;
            }

            if (method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")) {
                NcJVal root;
                NcJParser jp{body.data(), body.size(), 0};
                if (!jp.parse_value(root) || root.type != NCJ_OBJ) {
                    nc_http_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"invalid JSON body\"}}");
                    close(cfd);
                    return;
                }

                const NcJVal *msgs = root.get("messages");
                const NcJVal *tools = root.get("tools");
                bool stream = false;
                if (const NcJVal *sv = root.get("stream")) stream = (sv->type == NCJ_BOOL && sv->bval);
                int max_tokens = 4096;
                {
                    const char *mt_keys[4] = { "max_tokens", "max_completion_tokens", "max_output_tokens", "max_new_tokens" };
                    for (int mk = 0; mk < 4; mk++) {
                        if (const NcJVal *mv = root.get(mt_keys[mk])) {
                            if (mv->type == NCJ_NULL) continue;
                            if (mv->type != NCJ_NUM || mv->nval < 0.0) {
                                nc_http_send_json(cfd, 400, "Bad Request",
                                                  "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"max_tokens must be >= 0\"}}");
                                close(cfd);
                                return;
                            }
                            max_tokens = (int)mv->nval;
                        }
                    }
                }
                if (max_tokens > 32768) max_tokens = 32768;
                bool cache_prompt = true;
                if (const NcJVal *cpv = root.get("cache_prompt")) {
                    if (cpv->type == NCJ_BOOL) cache_prompt = cpv->bval;
                }

                float temperature = 0.7f, top_p = 0.95f, min_p = 0.005f;
                if (const NcJVal *tv = root.get("temperature")) { if (tv->type == NCJ_NUM) temperature = (float)tv->nval; }
                if (const NcJVal *pv = root.get("top_p"))       { if (pv->type == NCJ_NUM) top_p = (float)pv->nval; }
                if (const NcJVal *mv = root.get("min_p"))       { if (mv->type == NCJ_NUM) min_p = (float)mv->nval; }

                std::string effort = default_effort;
                if (const NcJVal *ev = root.get("reasoning_effort")) { if (ev->type == NCJ_STR) effort = ev->sval; }

                std::string req_model = model_id;
                if (const NcJVal *rm = root.get("model")) { if (rm->type == NCJ_STR && !rm->sval.empty()) req_model = rm->sval; }

                std::vector<uint32_t> prompt_toks;
                size_t static_prefix_len = nc_build_mistral_v15_prompt(tok, msgs, tools, effort, prompt_toks);

                if ((int)prompt_toks.size() + 1 >= cfg.max_seq) {
                    nc_http_send_json(cfd, 400, "Bad Request",
                        "{\"error\":{\"message\":\"prompt exceeds max_seq (" + std::to_string(cfg.max_seq) + ")\"}}");
                    close(cfd);
                    return;
                }

                char crid[PSIONIC_ABORT_REQ_ID_MAX];
                psionic_extract_client_req_id(nullptr, 0, body.data(), body.size(), crid, sizeof(crid));
                NcAbortGuard chat_guard(&abort_reg, crid);
                std::lock_guard<std::mutex> lock(infer_mu);
                if (psionic_abort_tls_should_abort()) {
                    close(cfd);
                    return;
                }

                int cached_hit = 0;
                if (cache_prompt && !cached_tokens.empty() && prompt_toks.size() > cached_tokens.size() &&
                    memcmp(prompt_toks.data(), cached_tokens.data(), cached_tokens.size() * sizeof(uint32_t)) == 0) {
                    cached_hit = (int)cached_tokens.size();
                    cache_dev_hits.fetch_add(1, std::memory_order_relaxed);
                    cache_dev_toks.fetch_add((uint64_t)cached_hit, std::memory_order_relaxed);
                } else if (cache_prompt && sys_snap && !sys_snap_tokens.empty() && prompt_toks.size() > sys_snap_tokens.size() &&
                           memcmp(prompt_toks.data(), sys_snap_tokens.data(), sys_snap_tokens.size() * sizeof(uint32_t)) == 0 &&
                           nc_metal_snap_restore(eng, sys_snap) == 0) {
                    cached_hit = (int)sys_snap_tokens.size();
                    cached_tokens = sys_snap_tokens;
                    cache_dev_hits.fetch_add(1, std::memory_order_relaxed);
                    cache_dev_toks.fetch_add((uint64_t)cached_hit, std::memory_order_relaxed);
                } else {
                    if (!cached_tokens.empty()) cache_evictions.fetch_add(1, std::memory_order_relaxed);
                    nc_metal_reset(eng);
                    cached_tokens.clear();
                }

                uint64_t rnum = req_seq.fetch_add(1);
                NcChatEmitter em;
                em.client_fd = cfd;
                em.stream = stream;
                em.wire_v2 = nc_request_wants_wire_v2(raw_hdrs);
                em.req_id = "chatcmpl-nc-" + std::to_string(rnum);
                psionic_abort_tls_set_req_id(em.req_id.c_str());
                em.model_name = req_model;
                em.created = (long)time(NULL);
                if (const NcJVal *st = root.get("stop")) {
                    if (st->type == NCJ_STR && !st->sval.empty()) em.stop_seqs.push_back(st->sval);
                    else if (st->type == NCJ_ARR) {
                        for (const auto &se : st->arr) if (se.type == NCJ_STR && !se.sval.empty()) em.stop_seqs.push_back(se.sval);
                    }
                }
                if (stream) em.begin_sse();

                char req_err[512] = {0};
                double pf0 = nc_now_ms(), gsec = 0.0;
                PrefillPingCtx pctx{cfd, stream, true};
                int frc = 0;

                /* When we have a substantial static system+tools prefix (> 256 tok) not yet snapshotted,
                   prefill up to static_prefix_len first and save a 30 MiB GDP+conv snapshot so every
                   subsequent turn and session skips the entire system+tools prefill in <5 ms! */
                if (cache_prompt && cached_hit == 0 && static_prefix_len >= 256 && static_prefix_len < prompt_toks.size()) {
                    frc = nc_metal_forward_cb(eng, prompt_toks.data(), (int)static_prefix_len, 0,
                                              prefill_ping, &pctx, &gsec, req_err, sizeof(req_err));
                    if (frc == 0) {
                        NcStateSnap *ns = nc_metal_snap_save(eng);
                        if (ns) {
                            if (sys_snap) nc_metal_snap_free(sys_snap);
                            sys_snap = ns;
                            sys_snap_tokens.assign(prompt_toks.begin(), prompt_toks.begin() + (ptrdiff_t)static_prefix_len);
                        }
                        frc = nc_metal_forward_cb(eng, prompt_toks.data() + static_prefix_len,
                                                  (int)(prompt_toks.size() - static_prefix_len), 1,
                                                  prefill_ping, &pctx, &gsec, req_err, sizeof(req_err));
                    }
                } else {
                    int to_prefill = (int)prompt_toks.size() - cached_hit;
                    frc = nc_metal_forward_cb(eng, prompt_toks.data() + cached_hit, to_prefill, 1,
                                              prefill_ping, &pctx, &gsec, req_err, sizeof(req_err));
                }
                if (frc != 0) {
                    if (!stream && frc == -1) {
                        nc_http_send_json(cfd, 500, "Internal Server Error",
                            std::string("{\"error\":{\"message\":\"") + req_err + "\"}}");
                    }
                    nc_metal_reset(eng);
                    cached_tokens.clear();
                    close(cfd);
                    return;
                }
                gpu_step_heartbeat.fetch_add(1, std::memory_order_relaxed);
                if (cache_prompt) {
                    cached_tokens = prompt_toks;
                } else {
                    cached_tokens.clear();
                }
                double ttft_ms = nc_now_ms() - pf0;

                uint64_t rng = (uint64_t)time(NULL) ^ (rnum * 0x9e3779b97f4a7c15ULL);
                double dec0 = nc_now_ms();
                const char *finish_reason = "length";
                int spec_steps = 0, spec_acc = 0;
                if (max_tokens > 0 && !g_nc_stop && nc_metal_pos(eng) + 1 < cfg.max_seq) {
                    uint32_t cur_tok = nc_metal_sample(eng, temperature, top_p, min_p, &rng);
                    if (em.on_token(cur_tok, tok)) {
                        finish_reason = "stop";
                    } else {
                        while (em.completion_tokens < max_tokens && !g_nc_stop && !psionic_abort_tls_should_abort() && nc_metal_pos(eng) + 1 < cfg.max_seq) {
                            int rem = max_tokens - em.completion_tokens;
                            uint32_t out_toks[8] = {0};
                            int acc = 0;
                            double step_gs = 0.0;
                            int n_new = nc_metal_step_spec(eng, cur_tok, rem, temperature, top_p, min_p, &rng,
                                                           out_toks, &acc, &step_gs, req_err, sizeof(req_err));
                            if (n_new <= 0) {
                                nc_metal_reset(eng);
                                cached_tokens.clear();
                                break;
                            }
                            gsec += step_gs;
                            gpu_step_heartbeat.fetch_add(1, std::memory_order_relaxed);
                            spec_steps++;
                            spec_acc += acc;
                            bool stopped = false;
                            int committed_from_out = n_new - 1;
                            for (int k = 0; k < n_new; k++) {
                                bool done = em.on_token(out_toks[k], tok);
                                if (done) {
                                    finish_reason = "stop";
                                    if (k < acc) {
                                        nc_metal_trim_spec(eng, k);
                                        committed_from_out = k;
                                    }
                                    stopped = true;
                                    break;
                                }
                                if (em.completion_tokens >= max_tokens) break;
                            }
                            if (!cached_tokens.empty()) {
                                cached_tokens.push_back(cur_tok);
                                for (int j = 0; j < committed_from_out; j++) {
                                    cached_tokens.push_back(out_toks[j]);
                                }
                            }
                            if (stopped || em.completion_tokens >= max_tokens) break;
                            cur_tok = out_toks[n_new - 1];
                        }
                    }
                }
                double dec_ms = nc_now_ms() - dec0;
                double tok_s = em.completion_tokens > 0 ? (double)em.completion_tokens * 1000.0 / (dec_ms > 0.01 ? dec_ms : 0.01) : 0.0;
                em.finish(finish_reason, (int)prompt_toks.size(), cached_hit, ttft_ms, dec_ms, tok_s);
                if (cfg.verbose) {
                    fprintf(stderr, "[nemochonk] req=%s prompt=%zu(cached=%d) gen=%d ttft=%.0fms decode=%.1f tok/s (acc=%.2f) tools=%zu\n",
                            em.req_id.c_str(), prompt_toks.size(), cached_hit, em.completion_tokens,
                            ttft_ms, tok_s, spec_steps > 0 ? 1.0 + (double)spec_acc / (double)spec_steps : 1.0,
                            em.all_tools.size());
                }
                close(cfd);
                return;
            }

            nc_http_send_json(cfd, 404, "Not Found", "{\"error\":{\"message\":\"not found\"}}");
            close(cfd);
        }).detach();
    }

    psionic_parent_watch_stop(&parent_watch);
    if (sys_snap) nc_metal_snap_free(sys_snap);
    close(lfd);
    nc_metal_close(eng);
    return 0;
}
#endif /* NEMOCHONK_SERVE_NO_MAIN */

#endif /* PSIONIC_NEMOCHONK_SERVE_H */
