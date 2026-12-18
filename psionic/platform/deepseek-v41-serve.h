/* Firm reason: 5 (zero-dependency C++14 header implementing exact DeepSeek-V4.1-Flash-1214
   (and 1017) prompt encoding with control-token special_spans, incremental streaming and
   non-streaming <think> + DSML tool-call parsing, HuggingFace BPE tokenizer, and OpenAI HTTP SSE helpers). */
#ifndef PSIONIC_DEEPSEEK_V41_SERVE_H
#define PSIONIC_DEEPSEEK_V41_SERVE_H

#include <arpa/inet.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <queue>
#include <string>
#include <utility>
#include <vector>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

/* ---- DeepSeek-V4.1-Flash-1214 Special Token IDs & Exact UTF-8 Strings ---- */
#define DS_V41_TOK_BOS        0
#define DS_V41_TOK_EOS        1
#define DS_V41_TOK_PAD        2
#define DS_V41_TOK_SYSTEM     128799
#define DS_V41_TOK_USER       128803
#define DS_V41_TOK_ASSISTANT  128804
#define DS_V41_TOK_THINK      128821
#define DS_V41_TOK_END_THINK  128822
#define DS_V41_TOK_DSML       128825
#define DS_V41_TOK_IMAGE      129264

/* Note: U+FF5C FULLWIDTH VERTICAL LINE = \xEF\xBD\x9C;
         U+2581 LOWER ONE EIGHTH BLOCK  = \xE2\x96\x81.
   Adjacent string literals prevent C++ hex-escape continuation into [0-9a-fA-F]. */
#define DS_V41_SP_BOS             "<\xEF\xBD\x9C" "begin\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>"
#define DS_V41_SP_EOS             "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>"
#define DS_V41_SP_SYSTEM          "<\xEF\xBD\x9C" "System\xEF\xBD\x9C>"
#define DS_V41_SP_USER            "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>"
#define DS_V41_SP_ASSISTANT       "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>"
#define DS_V41_SP_LATEST_REMINDER "<\xEF\xBD\x9C" "latest_reminder\xEF\xBD\x9C>"
#define DS_V41_SP_IMAGE           "<\xEF\xBD\x9C" "deepseek_image\xEF\xBD\x9C>"
#define DS_V41_SP_THINK_START     "<think>"
#define DS_V41_SP_THINK_END       "</think>"
#define DS_V41_SP_DSML            "\xEF\xBD\x9C" "DSML\xEF\xBD\x9C"

#define DS_V41_TASK_ACTION        "<\xEF\xBD\x9C" "action\xEF\xBD\x9C>"
#define DS_V41_TASK_QUERY         "<\xEF\xBD\x9C" "query\xEF\xBD\x9C>"
#define DS_V41_TASK_AUTHORITY     "<\xEF\xBD\x9C" "authority\xEF\xBD\x9C>"
#define DS_V41_TASK_DOMAIN        "<\xEF\xBD\x9C" "domain\xEF\xBD\x9C>"
#define DS_V41_TASK_TITLE         "<\xEF\xBD\x9C" "title\xEF\xBD\x9C>"
#define DS_V41_TASK_READ_URL      "<\xEF\xBD\x9C" "read_url\xEF\xBD\x9C>"

#define DS_V41_DSML_CALLS_OPEN    "<" DS_V41_SP_DSML " calls>"
#define DS_V41_DSML_CALLS_CLOSE   "</" DS_V41_SP_DSML " calls>"
#define DS_V41_DSML_INVOKE_PREFIX "<" DS_V41_SP_DSML " invoke"
#define DS_V41_DSML_INVOKE_CLOSE  "</" DS_V41_SP_DSML " invoke>"
#define DS_V41_DSML_PARAM_PREFIX  "<" DS_V41_SP_DSML " parameter"
#define DS_V41_DSML_PARAM_CLOSE   "</" DS_V41_SP_DSML " parameter>"

/* ---- Minimal Zero-Dependency JSON DOM, Parser & Serializers -------------- */
enum DsJsonType {
    DSJ_NULL = 0,
    DSJ_BOOL,
    DSJ_NUM,
    DSJ_STR,
    DSJ_ARR,
    DSJ_OBJ
};

struct DsJsonVal {
    DsJsonType type = DSJ_NULL;
    bool bval = false;
    bool is_int = false;
    int64_t ival = 0;
    double nval = 0.0;
    std::string sval;
    std::vector<DsJsonVal> arr;
    std::vector<std::pair<std::string, DsJsonVal> > obj;
    std::string raw_slice;

    static DsJsonVal make_null() {
        return DsJsonVal();
    }
    static DsJsonVal make_bool(bool b) {
        DsJsonVal v;
        v.type = DSJ_BOOL;
        v.bval = b;
        v.raw_slice = b ? "true" : "false";
        return v;
    }
    static DsJsonVal make_int(int64_t x) {
        DsJsonVal v;
        v.type = DSJ_NUM;
        v.is_int = true;
        v.ival = x;
        v.nval = (double)x;
        v.raw_slice = std::to_string((long long)x);
        return v;
    }
    static DsJsonVal make_str(const std::string &s) {
        DsJsonVal v;
        v.type = DSJ_STR;
        v.sval = s;
        return v;
    }
    static DsJsonVal make_arr() {
        DsJsonVal v;
        v.type = DSJ_ARR;
        return v;
    }
    static DsJsonVal make_obj() {
        DsJsonVal v;
        v.type = DSJ_OBJ;
        return v;
    }

    const DsJsonVal *get(const char *key) const {
        if (type != DSJ_OBJ) return nullptr;
        for (size_t i = 0; i < obj.size(); i++) {
            if (obj[i].first == key) return &obj[i].second;
        }
        return nullptr;
    }

    DsJsonVal *get_mut(const char *key) {
        if (type != DSJ_OBJ) return nullptr;
        for (size_t i = 0; i < obj.size(); i++) {
            if (obj[i].first == key) return &obj[i].second;
        }
        return nullptr;
    }

    void set_key(const std::string &key, const DsJsonVal &val) {
        if (type != DSJ_OBJ) {
            type = DSJ_OBJ;
            obj.clear();
        }
        for (size_t i = 0; i < obj.size(); i++) {
            if (obj[i].first == key) {
                obj[i].second = val;
                return;
            }
        }
        obj.push_back(std::make_pair(key, val));
    }

    bool erase_key(const char *key, DsJsonVal *removed = nullptr) {
        if (type != DSJ_OBJ) return false;
        for (size_t i = 0; i < obj.size(); i++) {
            if (obj[i].first == key) {
                if (removed) *removed = obj[i].second;
                obj.erase(obj.begin() + (ptrdiff_t)i);
                return true;
            }
        }
        return false;
    }
};

static inline void ds_append_utf8(std::string &out, uint32_t cp) {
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

static inline int ds_hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

struct DsJsonParser {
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
            if ((unsigned char)c < 0x20) return false;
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
                            int h = ds_hex_digit(s[p++]);
                            if (h < 0) return false;
                            cp = (cp << 4) | (uint32_t)h;
                        }
                        if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= n && s[p] == '\\' && s[p + 1] == 'u') {
                            uint32_t lo = 0;
                            bool ok = true;
                            for (int i = 0; i < 4; i++) {
                                int h = ds_hex_digit(s[p + 2 + i]);
                                if (h < 0) { ok = false; break; }
                                lo = (lo << 4) | (uint32_t)h;
                            }
                            if (ok && lo >= 0xDC00 && lo <= 0xDFFF) {
                                p += 6;
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            }
                        }
                        ds_append_utf8(out, cp);
                        break;
                    }
                    default:
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool skip_any(int depth = 0) {
        if (depth > 64) return false;
        skip_ws();
        if (p >= n) return false;
        char c = s[p];
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{') {
            p++;
            skip_ws();
            if (p < n && s[p] == '}') { p++; return true; }
            while (p < n) {
                std::string k;
                if (!parse_string(k)) return false;
                skip_ws();
                if (p >= n || s[p] != ':') return false;
                p++;
                if (!skip_any(depth + 1)) return false;
                skip_ws();
                if (p < n && s[p] == ',') { p++; continue; }
                if (p < n && s[p] == '}') { p++; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            p++;
            skip_ws();
            if (p < n && s[p] == ']') { p++; return true; }
            while (p < n) {
                if (!skip_any(depth + 1)) return false;
                skip_ws();
                if (p < n && s[p] == ',') { p++; continue; }
                if (p < n && s[p] == ']') { p++; return true; }
                return false;
            }
            return false;
        }
        DsJsonVal dummy;
        return parse_value(dummy, depth + 1);
    }

    bool parse_value(DsJsonVal &v, int depth = 0) {
        if (depth > 64) return false;
        v = DsJsonVal();
        skip_ws();
        if (p >= n) return false;
        size_t start = p;
        char c = s[p];
        if (c == '"') {
            v.type = DSJ_STR;
            if (!parse_string(v.sval)) return false;
            v.raw_slice.assign(s + start, p - start);
            return true;
        }
        if (c == '{') {
            v.type = DSJ_OBJ;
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
                DsJsonVal cv;
                if (!parse_value(cv, depth + 1)) return false;
                v.obj.push_back(std::make_pair(k, cv));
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
            v.type = DSJ_ARR;
            p++;
            skip_ws();
            if (p < n && s[p] == ']') {
                p++;
                v.raw_slice.assign(s + start, p - start);
                return true;
            }
            while (p < n) {
                DsJsonVal cv;
                if (!parse_value(cv, depth + 1)) return false;
                v.arr.push_back(cv);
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
            v.type = DSJ_BOOL;
            v.bval = true;
            p += 4;
            v.raw_slice.assign(s + start, p - start);
            return true;
        }
        if (c == 'f' && p + 5 <= n && memcmp(s + p, "false", 5) == 0) {
            v.type = DSJ_BOOL;
            v.bval = false;
            p += 5;
            v.raw_slice.assign(s + start, p - start);
            return true;
        }
        if (c == 'n' && p + 4 <= n && memcmp(s + p, "null", 4) == 0) {
            v.type = DSJ_NULL;
            p += 4;
            v.raw_slice.assign(s + start, p - start);
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            size_t q = p;
            if (s[q] == '-') {
                q++;
                if (q >= n || s[q] < '0' || s[q] > '9') return false;
            }
            if (s[q] == '0') {
                q++;
            } else {
                while (q < n && s[q] >= '0' && s[q] <= '9') q++;
            }
            bool has_frac_or_exp = false;
            if (q < n && s[q] == '.') {
                has_frac_or_exp = true;
                q++;
                if (q >= n || s[q] < '0' || s[q] > '9') return false;
                while (q < n && s[q] >= '0' && s[q] <= '9') q++;
            }
            if (q < n && (s[q] == 'e' || s[q] == 'E')) {
                has_frac_or_exp = true;
                q++;
                if (q < n && (s[q] == '+' || s[q] == '-')) q++;
                if (q >= n || s[q] < '0' || s[q] > '9') return false;
                while (q < n && s[q] >= '0' && s[q] <= '9') q++;
            }
            std::string num_str(s + p, q - p);
            char *endp = nullptr;
            v.type = DSJ_NUM;
            v.nval = strtod(num_str.c_str(), &endp);
            if (!endp || *endp != '\0') return false;
            if (!has_frac_or_exp) {
                errno = 0;
                char *iend = nullptr;
                long long iv = strtoll(num_str.c_str(), &iend, 10);
                if (errno == 0 && iend && *iend == '\0') {
                    v.is_int = true;
                    v.ival = (int64_t)iv;
                }
            }
            p = q;
            v.raw_slice = num_str;
            return true;
        }
        return false;
    }
};

static inline bool ds_parse_json_strict(const std::string &src, DsJsonVal &out) {
    DsJsonParser jp{src.data(), src.size(), 0};
    if (!jp.parse_value(out)) return false;
    jp.skip_ws();
    return jp.p == jp.n;
}

static inline void ds_escape_json_str(std::string &out, const char *s, size_t len) {
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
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
                    snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
                break;
        }
    }
}

static inline void ds_escape_json_str(std::string &out, const std::string &s) {
    ds_escape_json_str(out, s.data(), s.size());
}

static inline std::string ds_quote_json_str(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    ds_escape_json_str(out, s);
    out.push_back('"');
    return out;
}

/* Python json.dumps(..., ensure_ascii=False) serializer (": " and ", " separators)
   required for byte-for-byte parity with DeepSeek-V4.1 encoding.py to_json(). */
static inline void ds_serialize_py_json(std::string &out, const DsJsonVal &v) {
    switch (v.type) {
        case DSJ_NULL: out += "null"; break;
        case DSJ_BOOL: out += (v.bval ? "true" : "false"); break;
        case DSJ_NUM:
            if (!v.raw_slice.empty()) out += v.raw_slice;
            else if (v.is_int) out += std::to_string((long long)v.ival);
            else {
                char buf[64];
                snprintf(buf, sizeof(buf), "%.17g", v.nval);
                out += buf;
            }
            break;
        case DSJ_STR:
            out.push_back('"');
            ds_escape_json_str(out, v.sval);
            out.push_back('"');
            break;
        case DSJ_ARR:
            out.push_back('[');
            for (size_t i = 0; i < v.arr.size(); i++) {
                if (i) out += ", ";
                ds_serialize_py_json(out, v.arr[i]);
            }
            out.push_back(']');
            break;
        case DSJ_OBJ:
            out.push_back('{');
            for (size_t i = 0; i < v.obj.size(); i++) {
                if (i) out += ", ";
                out.push_back('"');
                ds_escape_json_str(out, v.obj[i].first);
                out += "\": ";
                ds_serialize_py_json(out, v.obj[i].second);
            }
            out.push_back('}');
            break;
    }
}

static inline std::string ds_to_py_json(const DsJsonVal &v) {
    std::string out;
    ds_serialize_py_json(out, v);
    return out;
}

static inline void ds_serialize_compact_json(std::string &out, const DsJsonVal &v) {
    switch (v.type) {
        case DSJ_NULL: out += "null"; break;
        case DSJ_BOOL: out += (v.bval ? "true" : "false"); break;
        case DSJ_NUM:
            if (!v.raw_slice.empty()) out += v.raw_slice;
            else if (v.is_int) out += std::to_string((long long)v.ival);
            else {
                char buf[64];
                snprintf(buf, sizeof(buf), "%.17g", v.nval);
                out += buf;
            }
            break;
        case DSJ_STR:
            out.push_back('"');
            ds_escape_json_str(out, v.sval);
            out.push_back('"');
            break;
        case DSJ_ARR:
            out.push_back('[');
            for (size_t i = 0; i < v.arr.size(); i++) {
                if (i) out.push_back(',');
                ds_serialize_compact_json(out, v.arr[i]);
            }
            out.push_back(']');
            break;
        case DSJ_OBJ:
            out.push_back('{');
            for (size_t i = 0; i < v.obj.size(); i++) {
                if (i) out.push_back(',');
                out.push_back('"');
                ds_escape_json_str(out, v.obj[i].first);
                out += "\":";
                ds_serialize_compact_json(out, v.obj[i].second);
            }
            out.push_back('}');
            break;
    }
}

/* ---- Exact DeepSeek-V4.1-Flash-1214 Prompt Encoding (`encoding.py`) ------ */

/* Tracks control-token byte spans [start, end) matching 1214 encoding.py `_Prompt`. */
struct DsV41PromptBuf {
    std::string text;
    std::vector<std::pair<size_t, size_t> > spans;

    void clear() {
        text.clear();
        spans.clear();
    }

    void append_plain(const std::string &s) { text += s; }
    void append_plain_c(const char *s) { if (s) text += s; }

    void append_special(const std::string &sp) {
        if (sp.empty()) return;
        size_t s = text.size();
        text += sp;
        spans.push_back(std::make_pair(s, text.size()));
    }

    void append_buf(const DsV41PromptBuf &o) {
        size_t off = text.size();
        text += o.text;
        for (size_t i = 0; i < o.spans.size(); i++) {
            spans.push_back(std::make_pair(o.spans[i].first + off, o.spans[i].second + off));
        }
    }

    void append_assistant_content(const std::string &s) {
        static const char *const kGrounding[8] = {
            "<\xEF\xBD\x9C" "/polygon\xEF\xBD\x9C>",
            "<\xEF\xBD\x9C" "polygon\xEF\xBD\x9C>",
            "<\xEF\xBD\x9C" "/point\xEF\xBD\x9C>",
            "<\xEF\xBD\x9C" "point\xEF\xBD\x9C>",
            "<\xEF\xBD\x9C" "/box\xEF\xBD\x9C>",
            "<\xEF\xBD\x9C" "box\xEF\xBD\x9C>",
            "<\xEF\xBD\x9C" "/ref\xEF\xBD\x9C>",
            "<\xEF\xBD\x9C" "ref\xEF\xBD\x9C>"
        };
        size_t pos = 0;
        while (pos < s.size()) {
            size_t best_at = std::string::npos;
            size_t best_len = 0;
            for (int gi = 0; gi < 8; gi++) {
                size_t len = strlen(kGrounding[gi]);
                size_t at = s.find(kGrounding[gi], pos);
                if (at != std::string::npos && (at < best_at || (at == best_at && len > best_len))) {
                    best_at = at;
                    best_len = len;
                }
            }
            if (best_at == std::string::npos) {
                text.append(s, pos, s.size() - pos);
                break;
            }
            if (best_at > pos) text.append(s, pos, best_at - pos);
            append_special(s.substr(best_at, best_len));
            pos = best_at + best_len;
        }
    }
};

struct DsV41ImageRecord {
    std::string url;
    std::string source;
    std::string data;
};

static inline void ds_set_err(std::string *err, const std::string &msg) {
    if (err) *err = msg;
}

static inline bool ds_v41_task_token(const std::string &task, std::string &out_tok) {
    if (task == "action")    { out_tok = DS_V41_TASK_ACTION;    return true; }
    if (task == "query")     { out_tok = DS_V41_TASK_QUERY;     return true; }
    if (task == "authority") { out_tok = DS_V41_TASK_AUTHORITY; return true; }
    if (task == "domain")    { out_tok = DS_V41_TASK_DOMAIN;    return true; }
    if (task == "title")     { out_tok = DS_V41_TASK_TITLE;     return true; }
    if (task == "read_url")  { out_tok = DS_V41_TASK_READ_URL;  return true; }
    return false;
}

static inline bool ds_v41_resolve_reasoning_effort(
    const DsJsonVal *effort, int &out_budget, std::string *err = nullptr
) {
    if (!effort || effort->type == DSJ_NULL) {
        out_budget = 75; /* DEFAULT_REASONING_EFFORT = "high" -> 75 */
        return true;
    }
    if (effort->type == DSJ_STR) {
        if (effort->sval == "none")    { out_budget = 0;   return true; }
        if (effort->sval == "minimal") { out_budget = 25;  return true; }
        if (effort->sval == "low")     { out_budget = 50;  return true; }
        if (effort->sval == "medium")  { out_budget = 60;  return true; }
        if (effort->sval == "high")    { out_budget = 75;  return true; }
        if (effort->sval == "max" || effort->sval == "xhigh") { out_budget = 100; return true; }
        ds_set_err(err, "Invalid reasoning effort string for deepseek_v41: " + effort->sval);
        return false;
    }
    if (effort->type == DSJ_NUM && effort->is_int && effort->ival >= 1 && effort->ival <= 100) {
        out_budget = (int)effort->ival;
        return true;
    }
    ds_set_err(err, "Invalid reasoning effort for deepseek_v41: expected int in [1, 100] or none/minimal/low/medium/high/max");
    return false;
}

static inline bool ds_v41_render_reasoning_effort(
    size_t index, const std::string &thinking_mode, const DsJsonVal *effort,
    std::string &out_prefix, std::string *err = nullptr
) {
    int budget = 75;
    if (!ds_v41_resolve_reasoning_effort(effort, budget, err)) return false;
    out_prefix.clear();
    if (index == 0 && thinking_mode == "thinking" && budget > 0) {
        out_prefix = "Reasoning Effort: " + std::to_string(budget) +
                     " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
    }
    return true;
}

static inline bool ds_v41_split_tool_name(
    const std::string &raw_name,
    const std::string *explicit_ns,
    std::string &out_ns,
    bool &out_has_ns,
    std::string &out_bare_name,
    std::string *err = nullptr
) {
    out_ns.clear();
    out_has_ns = (explicit_ns != nullptr);
    if (explicit_ns) out_ns = *explicit_ns;
    out_bare_name = raw_name;

    size_t sep = raw_name.find("::");
    if (sep != std::string::npos) {
        std::string prefix = raw_name.substr(0, sep);
        std::string bare = raw_name.substr(sep + 2);
        if (out_has_ns && out_ns != prefix) {
            ds_set_err(err, "Conflicting tool namespaces: " + out_ns + " != " + prefix);
            return false;
        }
        out_has_ns = true;
        out_ns = prefix;
        out_bare_name = bare;
    }
    if (out_bare_name.find("::") != std::string::npos) {
        ds_set_err(err, "Tool name must not contain '::': " + out_bare_name);
        return false;
    }
    if (out_has_ns && out_ns.find("::") != std::string::npos) {
        ds_set_err(err, "Tool namespace must not contain '::': " + out_ns);
        return false;
    }
    return true;
}

static inline bool ds_v41_tool_name_for_encoding(
    const DsJsonVal &tool_obj, std::string &out_encoded_name, std::string *err = nullptr
) {
    const DsJsonVal *nm = tool_obj.get("name");
    if (!nm || nm->type != DSJ_STR) {
        ds_set_err(err, "Tool missing string 'name'");
        return false;
    }
    const DsJsonVal *ns_val = tool_obj.get("namespace");
    std::string ns_str;
    const std::string *ns_ptr = nullptr;
    if (ns_val && ns_val->type != DSJ_NULL) {
        if (ns_val->type == DSJ_STR) {
            ns_str = ns_val->sval;
            ns_ptr = &ns_str;
        } else if (ns_val->type == DSJ_OBJ) {
            const DsJsonVal *ns_nm = ns_val->get("name");
            if (!ns_nm || ns_nm->type != DSJ_STR) {
                ds_set_err(err, "Tool namespace object missing string 'name'");
                return false;
            }
            ns_str = ns_nm->sval;
            ns_ptr = &ns_str;
        } else {
            ds_set_err(err, "Invalid tool namespace type");
            return false;
        }
    }
    std::string resolved_ns, bare;
    bool has_ns = false;
    if (!ds_v41_split_tool_name(nm->sval, ns_ptr, resolved_ns, has_ns, bare, err)) return false;
    out_encoded_name = has_ns ? (resolved_ns + "::" + bare) : bare;
    return true;
}

static inline bool ds_v41_tools_from_openai(
    const DsJsonVal &tools, std::vector<DsJsonVal> &out_funcs, std::string *err = nullptr
) {
    out_funcs.clear();
    if (tools.type != DSJ_ARR) {
        ds_set_err(err, "'tools' must be an array");
        return false;
    }
    for (size_t i = 0; i < tools.arr.size(); i++) {
        const DsJsonVal &tool = tools.arr[i];
        const DsJsonVal *fn_ptr = tool.get("function");
        if (!fn_ptr || fn_ptr->type != DSJ_OBJ) {
            ds_set_err(err, "Tool item missing 'function' object");
            return false;
        }
        DsJsonVal fn = *fn_ptr;
        const DsJsonVal *top_ns = tool.get("namespace");
        if (top_ns && top_ns->type != DSJ_NULL) {
            fn.set_key("namespace", *top_ns);
        }
        std::string enc_name;
        if (!ds_v41_tool_name_for_encoding(fn, enc_name, err)) return false;
        fn.set_key("name", DsJsonVal::make_str(enc_name));
        DsJsonVal popped_ns;
        bool had_ns = fn.erase_key("namespace", &popped_ns);
        if (had_ns && popped_ns.type == DSJ_OBJ) {
            const DsJsonVal *ns_desc = popped_ns.get("description");
            if (ns_desc && ns_desc->type == DSJ_STR && !ns_desc->sval.empty()) {
                const DsJsonVal *f_desc = fn.get("description");
                std::string old_desc = (f_desc && f_desc->type == DSJ_STR) ? f_desc->sval : "";
                fn.set_key("description", DsJsonVal::make_str(ns_desc->sval + "\n" + old_desc));
            }
        }
        out_funcs.push_back(fn);
    }
    return true;
}

static inline void ds_v41_render_tools_buf(const std::vector<DsJsonVal> &funcs, DsV41PromptBuf &out) {
    std::string schemas;
    for (size_t i = 0; i < funcs.size(); i++) {
        if (i) schemas.push_back('\n');
        ds_serialize_py_json(schemas, funcs[i]);
    }
    out.append_plain(
        "## Tools\n\n"
        "You have access to a set of tools to help answer the user's question. "
        "You can invoke tools by writing a \"<");
    out.append_special(DS_V41_SP_DSML);
    out.append_plain(" calls>\" block like the following:\n\n<");
    out.append_special(DS_V41_SP_DSML);
    out.append_plain(" calls>\n<");
    out.append_special(DS_V41_SP_DSML);
    out.append_plain(" invoke name=\"$TOOL_NAME\">\n<");
    out.append_special(DS_V41_SP_DSML);
    out.append_plain(" parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</");
    out.append_special(DS_V41_SP_DSML);
    out.append_plain(" parameter>\n...\n</");
    out.append_special(DS_V41_SP_DSML);
    out.append_plain(" invoke>\n<");
    out.append_special(DS_V41_SP_DSML);
    out.append_plain(" invoke name=\"$TOOL_NAME2\">\n...\n</");
    out.append_special(DS_V41_SP_DSML);
    out.append_plain(" invoke>\n</");
    out.append_special(DS_V41_SP_DSML);
    out.append_plain(
        " calls>\n\n"
        "String parameters should be specified as is and set `string=\"true\"`. "
        "For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
        "If thinking_mode is enabled (triggered by ");
    out.append_special(DS_V41_SP_THINK_START);
    out.append_plain("), you MUST output your complete reasoning inside ");
    out.append_special(DS_V41_SP_THINK_START);
    out.append_plain("...");
    out.append_special(DS_V41_SP_THINK_END);
    out.append_plain(" BEFORE any tool calls or final response.\n\nOtherwise, output directly after ");
    out.append_special(DS_V41_SP_THINK_END);
    out.append_plain(" with tool calls or final response.\n\n### Available Tool Schemas\n\n");
    out.append_plain(schemas);
    out.append_plain("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
}

static inline std::string ds_v41_render_tools(const std::vector<DsJsonVal> &funcs) {
    DsV41PromptBuf b;
    ds_v41_render_tools_buf(funcs, b);
    return b.text;
}

static inline void ds_v41_encode_arguments_to_dsml_buf(const DsJsonVal *args_ptr, DsV41PromptBuf &out) {
    DsJsonVal parsed;
    if (args_ptr) parsed = *args_ptr;
    if (parsed.type != DSJ_OBJ) {
        for (int round = 0; round < 2; round++) {
            if (parsed.type == DSJ_STR) {
                DsJsonVal tmp;
                if (ds_parse_json_strict(parsed.sval, tmp)) {
                    parsed = tmp;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        if (parsed.type != DSJ_OBJ) {
            DsJsonVal wrap = DsJsonVal::make_obj();
            wrap.set_key("arguments", args_ptr ? *args_ptr : DsJsonVal::make_null());
            parsed = wrap;
        }
    }

    for (size_t i = 0; i < parsed.obj.size(); i++) {
        if (i) out.append_plain("\n");
        const std::string &k = parsed.obj[i].first;
        const DsJsonVal &v = parsed.obj[i].second;
        bool is_str = (v.type == DSJ_STR);
        out.append_plain("<");
        out.append_special(DS_V41_SP_DSML);
        out.append_plain(" parameter name=\"");
        out.append_assistant_content(k);
        out.append_plain("\" string=\"");
        out.append_plain(is_str ? "true" : "false");
        out.append_plain("\">");
        if (is_str) {
            out.append_assistant_content(v.sval);
        } else {
            std::string jv;
            ds_serialize_py_json(jv, v);
            out.append_assistant_content(jv);
        }
        out.append_plain("</");
        out.append_special(DS_V41_SP_DSML);
        out.append_plain(" parameter>");
    }
}

static inline std::string ds_v41_encode_arguments_to_dsml(const DsJsonVal *args_ptr) {
    DsV41PromptBuf b;
    ds_v41_encode_arguments_to_dsml_buf(args_ptr, b);
    return b.text;
}

/* Convert compact `<image>path</image>` tagged text into standard content blocks (`encoding.py`). */
static inline bool ds_v41_parse_tagged_text(
    const std::string &text, DsJsonVal &out_val, std::string *err = nullptr
) {
    std::vector<std::pair<size_t, size_t> > spans;
    std::vector<std::string> paths;
    size_t scan = 0;
    while (scan < text.size()) {
        size_t open = text.find("<image>", scan);
        if (open == std::string::npos) break;
        size_t close = text.find("</image>", open + 7);
        if (close == std::string::npos) {
            ds_set_err(err, "Malformed <image>path</image> tag");
            return false;
        }
        spans.push_back(std::make_pair(open, close + 8));
        paths.push_back(text.substr(open + 7, close - (open + 7)));
        scan = close + 8;
    }

    /* Check remaining text outside matched tags for stray <image> or </image> */
    std::string rem;
    size_t cur = 0;
    for (size_t i = 0; i < spans.size(); i++) {
        rem += text.substr(cur, spans[i].first - cur);
        cur = spans[i].second;
    }
    rem += text.substr(cur);
    if (rem.find("<image>") != std::string::npos || rem.find("</image>") != std::string::npos) {
        ds_set_err(err, "Malformed <image>path</image> tag");
        return false;
    }
    if (spans.empty()) {
        out_val = DsJsonVal::make_str(text);
        return true;
    }

    out_val = DsJsonVal::make_arr();
    cur = 0;
    for (size_t i = 0; i < spans.size(); i++) {
        if (spans[i].first > cur) {
            DsJsonVal tb = DsJsonVal::make_obj();
            tb.set_key("type", DsJsonVal::make_str("text"));
            tb.set_key("text", DsJsonVal::make_str(text.substr(cur, spans[i].first - cur)));
            out_val.arr.push_back(tb);
        }
        if (paths[i].empty()) {
            ds_set_err(err, "Image path must not be empty");
            return false;
        }
        DsJsonVal uobj = DsJsonVal::make_obj();
        uobj.set_key("url", DsJsonVal::make_str(paths[i]));
        DsJsonVal ib = DsJsonVal::make_obj();
        ib.set_key("type", DsJsonVal::make_str("image_url"));
        ib.set_key("image_url", uobj);
        out_val.arr.push_back(ib);
        cur = spans[i].second;
    }
    if (cur < text.size()) {
        DsJsonVal tb = DsJsonVal::make_obj();
        tb.set_key("type", DsJsonVal::make_str("text"));
        tb.set_key("text", DsJsonVal::make_str(text.substr(cur)));
        out_val.arr.push_back(tb);
    }
    return true;
}

static inline bool ds_v41_validate_no_image_sp_tokens(const DsJsonVal &msg, std::string *err) {
    const DsJsonVal *c = msg.get("content");
    if (c && c->type == DSJ_STR && c->sval.find(DS_V41_SP_IMAGE) != std::string::npos) {
        ds_set_err(err, "Message content contains image special token '<｜deepseek_image｜>'");
        return false;
    }
    const DsJsonVal *rc = msg.get("reasoning_content");
    if (rc && rc->type == DSJ_STR && rc->sval.find(DS_V41_SP_IMAGE) != std::string::npos) {
        ds_set_err(err, "reasoning_content contains image special token '<｜deepseek_image｜>'");
        return false;
    }
    return true;
}

static inline std::vector<DsJsonVal> ds_v41_merge_tool_messages(const std::vector<DsJsonVal> &messages) {
    std::vector<DsJsonVal> merged;
    for (size_t i = 0; i < messages.size(); i++) {
        DsJsonVal msg = messages[i];
        const DsJsonVal *rv = msg.get("role");
        std::string role = (rv && rv->type == DSJ_STR) ? rv->sval : "";

        if (role == "tool") {
            DsJsonVal content = DsJsonVal::make_str("");
            if (const DsJsonVal *cv = msg.get("content")) content = *cv;
            const DsJsonVal *cb = msg.get("content_blocks");
            if (cb && cb->type == DSJ_ARR && !cb->arr.empty() &&
                (!msg.get("content") || msg.get("content")->type != DSJ_STR)) {
                content = *cb;
            }
            const DsJsonVal *tcid = msg.get("tool_call_id");
            DsJsonVal tool_block = DsJsonVal::make_obj();
            tool_block.set_key("type", DsJsonVal::make_str("tool_result"));
            tool_block.set_key("tool_use_id", DsJsonVal::make_str((tcid && tcid->type == DSJ_STR) ? tcid->sval : ""));
            tool_block.set_key("content", content);

            if (!merged.empty()) {
                const DsJsonVal *prv = merged.back().get("role");
                DsJsonVal *pcb = merged.back().get_mut("content_blocks");
                if (prv && prv->type == DSJ_STR && prv->sval == "user" && pcb && pcb->type == DSJ_ARR) {
                    pcb->arr.push_back(tool_block);
                    continue;
                }
            }
            DsJsonVal umsg = DsJsonVal::make_obj();
            umsg.set_key("role", DsJsonVal::make_str("user"));
            DsJsonVal arr = DsJsonVal::make_arr();
            arr.arr.push_back(tool_block);
            umsg.set_key("content_blocks", arr);
            merged.push_back(umsg);
        } else if (role == "user") {
            DsJsonVal blocks;
            const DsJsonVal *cb = msg.get("content_blocks");
            if (cb && cb->type == DSJ_ARR) {
                blocks = *cb;
            } else {
                const DsJsonVal *cv = msg.get("content");
                if (cv && cv->type == DSJ_ARR) {
                    blocks = *cv;
                } else {
                    blocks = DsJsonVal::make_arr();
                    DsJsonVal tb = DsJsonVal::make_obj();
                    tb.set_key("type", DsJsonVal::make_str("text"));
                    tb.set_key("text", DsJsonVal::make_str((cv && cv->type == DSJ_STR) ? cv->sval : ""));
                    blocks.arr.push_back(tb);
                }
            }
            if (!merged.empty()) {
                const DsJsonVal *prv = merged.back().get("role");
                const DsJsonVal *ptask = merged.back().get("task");
                DsJsonVal *pcb = merged.back().get_mut("content_blocks");
                bool no_prev_task = (!ptask || ptask->type == DSJ_NULL);
                if (prv && prv->type == DSJ_STR && prv->sval == "user" && pcb && pcb->type == DSJ_ARR && no_prev_task) {
                    for (size_t bi = 0; bi < blocks.arr.size(); bi++) pcb->arr.push_back(blocks.arr[bi]);
                    continue;
                }
            }
            msg.set_key("content_blocks", blocks);
            merged.push_back(msg);
        } else {
            merged.push_back(msg);
        }
    }
    return merged;
}

static inline void ds_v41_sort_tool_results(std::vector<DsJsonVal> &messages) {
    std::vector<std::pair<std::string, int> > order;
    for (size_t i = 0; i < messages.size(); i++) {
        DsJsonVal &msg = messages[i];
        const DsJsonVal *rv = msg.get("role");
        std::string role = (rv && rv->type == DSJ_STR) ? rv->sval : "";
        const DsJsonVal *tcs = msg.get("tool_calls");
        if (role == "assistant" && tcs && tcs->type == DSJ_ARR && !tcs->arr.empty()) {
            order.clear();
            for (size_t ti = 0; ti < tcs->arr.size(); ti++) {
                const DsJsonVal &tc = tcs->arr[ti];
                std::string tcid;
                if (const DsJsonVal *idv = tc.get("id")) {
                    if (idv->type == DSJ_STR) tcid = idv->sval;
                }
                if (tcid.empty()) {
                    if (const DsJsonVal *fn = tc.get("function")) {
                        if (const DsJsonVal *fid = fn->get("id")) {
                            if (fid->type == DSJ_STR) tcid = fid->sval;
                        }
                    }
                }
                if (!tcid.empty()) {
                    bool seen = false;
                    for (size_t oi = 0; oi < order.size(); oi++) {
                        if (order[oi].first == tcid) { order[oi].second = (int)ti; seen = true; break; }
                    }
                    if (!seen) order.push_back(std::make_pair(tcid, (int)ti));
                }
            }
        } else if (role == "user") {
            DsJsonVal *cb = msg.get_mut("content_blocks");
            if (!cb || cb->type != DSJ_ARR) continue;
            std::vector<DsJsonVal> tool_blocks;
            for (size_t bi = 0; bi < cb->arr.size(); bi++) {
                const DsJsonVal *bt = cb->arr[bi].get("type");
                if (bt && bt->type == DSJ_STR && bt->sval == "tool_result") {
                    tool_blocks.push_back(cb->arr[bi]);
                }
            }
            if (tool_blocks.size() > 1 && !order.empty()) {
                auto lookup_ord = [&](const DsJsonVal &b) -> int {
                    const DsJsonVal *uid = b.get("tool_use_id");
                    if (!uid || uid->type != DSJ_STR) return 0;
                    for (size_t oi = 0; oi < order.size(); oi++) {
                        if (order[oi].first == uid->sval) return order[oi].second;
                    }
                    return 0;
                };
                std::stable_sort(tool_blocks.begin(), tool_blocks.end(),
                                 [&](const DsJsonVal &a, const DsJsonVal &b) {
                                     return lookup_ord(a) < lookup_ord(b);
                                 });
                size_t si = 0;
                for (size_t bi = 0; bi < cb->arr.size(); bi++) {
                    const DsJsonVal *bt = cb->arr[bi].get("type");
                    if (bt && bt->type == DSJ_STR && bt->sval == "tool_result") {
                        cb->arr[bi] = tool_blocks[si++];
                    }
                }
            }
        }
    }
}

static inline bool ds_v41_process_image_blocks(
    const std::vector<DsJsonVal> &blocks,
    std::vector<DsJsonVal> &out_blocks,
    std::vector<DsV41ImageRecord> &out_images,
    std::string *err
) {
    out_blocks.clear();
    for (size_t i = 0; i < blocks.size(); i++) {
        const DsJsonVal &b = blocks[i];
        if (b.type != DSJ_OBJ) {
            out_blocks.push_back(b);
            continue;
        }
        const DsJsonVal *bt = b.get("type");
        std::string btype = (bt && bt->type == DSJ_STR) ? bt->sval : "";
        if (btype == "image" || btype == "image_url") {
            DsV41ImageRecord rec;
            if (btype == "image_url") {
                const DsJsonVal *iu = b.get("image_url");
                if (iu && iu->type == DSJ_STR) rec.url = iu->sval;
                else if (iu && iu->type == DSJ_OBJ) {
                    const DsJsonVal *u = iu->get("url");
                    if (u && u->type == DSJ_STR) rec.url = u->sval;
                }
            } else {
                if (const DsJsonVal *u = b.get("url"))    { if (u->type == DSJ_STR) rec.url = u->sval; }
                if (const DsJsonVal *s = b.get("source")) { if (s->type == DSJ_STR) rec.source = s->sval; }
                if (const DsJsonVal *d = b.get("data"))   { if (d->type == DSJ_STR) rec.data = d->sval; }
            }
            if (rec.url.empty() && rec.source.empty() && rec.data.empty()) {
                ds_set_err(err, "Image block does not contain a valid source");
                return false;
            }
            DsJsonVal ph = DsJsonVal::make_obj();
            ph.set_key("type", DsJsonVal::make_str("text"));
            ph.set_key("text", DsJsonVal::make_str(DS_V41_SP_IMAGE));
            ph.set_key("_sp_img", DsJsonVal::make_bool(true));
            out_blocks.push_back(ph);
            out_images.push_back(rec);
        } else if (btype == "tool_result") {
            const DsJsonVal *tc = b.get("content");
            if (tc && tc->type == DSJ_ARR) {
                std::vector<DsJsonVal> nested;
                if (!ds_v41_process_image_blocks(tc->arr, nested, out_images, err)) return false;
                DsJsonVal nb = b;
                DsJsonVal narr = DsJsonVal::make_arr();
                narr.arr = nested;
                nb.set_key("content", narr);
                out_blocks.push_back(nb);
            } else {
                out_blocks.push_back(b);
            }
        } else if (btype == "text") {
            const DsJsonVal *tv = b.get("text");
            std::string txt = (tv && tv->type == DSJ_STR) ? tv->sval : "";
            if (txt.find(DS_V41_SP_IMAGE) != std::string::npos) {
                ds_set_err(err, "Text block contains image placeholder '<｜deepseek_image｜>'");
                return false;
            }
            DsJsonVal nb = b;
            nb.erase_key("_sp_img");
            out_blocks.push_back(nb);
        } else {
            out_blocks.push_back(b);
        }
    }
    return true;
}

static inline bool ds_v41_process_image_messages(
    const std::vector<DsJsonVal> &messages,
    std::vector<DsJsonVal> &out_messages,
    std::vector<DsV41ImageRecord> &out_images,
    std::string *err
) {
    out_messages.clear();
    out_images.clear();
    for (size_t i = 0; i < messages.size(); i++) {
        DsJsonVal msg = messages[i];
        if (!ds_v41_validate_no_image_sp_tokens(msg, err)) return false;
        const DsJsonVal *cv = msg.get("content");
        if (cv && cv->type == DSJ_ARR && !msg.get("content_blocks")) {
            DsJsonVal moved = *cv;
            msg.erase_key("content");
            msg.set_key("content_blocks", moved);
        }
        const DsJsonVal *cb = msg.get("content_blocks");
        if (cb && cb->type == DSJ_ARR && !cb->arr.empty()) {
            std::vector<DsJsonVal> new_blocks;
            if (!ds_v41_process_image_blocks(cb->arr, new_blocks, out_images, err)) return false;
            DsJsonVal narr = DsJsonVal::make_arr();
            narr.arr = new_blocks;
            msg.set_key("content_blocks", narr);
            const DsJsonVal *cur_c = msg.get("content");
            if (!cur_c || cur_c->type != DSJ_STR) {
                std::string joined;
                bool first = true;
                for (size_t bi = 0; bi < new_blocks.size(); bi++) {
                    const DsJsonVal *bt = new_blocks[bi].get("type");
                    if (bt && bt->type == DSJ_STR && bt->sval == "text") {
                        if (!first) joined += "\n\n";
                        first = false;
                        const DsJsonVal *tv = new_blocks[bi].get("text");
                        if (tv && tv->type == DSJ_STR) joined += tv->sval;
                    }
                }
                msg.set_key("content", DsJsonVal::make_str(joined));
            }
        }
        out_messages.push_back(msg);
    }
    return true;
}

static inline int ds_v41_find_last_user_index(const std::vector<DsJsonVal> &messages) {
    for (int idx = (int)messages.size() - 1; idx >= 0; idx--) {
        const DsJsonVal &m = messages[(size_t)idx];
        const DsJsonVal *rv = m.get("role");
        std::string role = (rv && rv->type == DSJ_STR) ? rv->sval : "";
        if (role == "user" || (role == "system" && idx > 0)) {
            const DsJsonVal *cb = m.get("content_blocks");
            if (cb && cb->type == DSJ_ARR && !cb->arr.empty()) {
                bool has_user_block = false;
                for (size_t bi = 0; bi < cb->arr.size(); bi++) {
                    const DsJsonVal *bt = cb->arr[bi].get("type");
                    std::string t = (bt && bt->type == DSJ_STR) ? bt->sval : "";
                    if (t == "text" || t == "image" || t == "image_url") {
                        has_user_block = true;
                        break;
                    }
                }
                if (!has_user_block) continue;
            }
            return idx;
        }
    }
    return -1;
}

static inline std::vector<DsJsonVal> ds_v41_drop_thinking_messages(const std::vector<DsJsonVal> &messages) {
    int last_user_idx = ds_v41_find_last_user_index(messages);
    std::vector<DsJsonVal> out;
    for (size_t idx = 0; idx < messages.size(); idx++) {
        const DsJsonVal &m = messages[idx];
        const DsJsonVal *rv = m.get("role");
        std::string role = (rv && rv->type == DSJ_STR) ? rv->sval : "";
        bool keep_role = (role == "user" || role == "system" || role == "tool" ||
                          role == "latest_reminder" || role == "direct_search_results");
        if (keep_role || (int)idx >= last_user_idx) {
            out.push_back(m);
        } else if (role == "assistant") {
            DsJsonVal copy = m;
            copy.erase_key("reasoning_content");
            out.push_back(copy);
        }
    }
    return out;
}

static inline bool ds_v41_render_message_buf(
    size_t index,
    const std::vector<DsJsonVal> &messages,
    const std::string &thinking_mode,
    bool drop_thinking,
    const DsJsonVal *reasoning_effort,
    DsV41PromptBuf &prompt,
    std::string *err = nullptr
) {
    prompt.clear();
    if (index >= messages.size()) {
        ds_set_err(err, "Message index out of range");
        return false;
    }
    if (thinking_mode != "chat" && thinking_mode != "thinking") {
        ds_set_err(err, "Invalid thinking_mode: " + thinking_mode);
        return false;
    }

    const DsJsonVal &msg = messages[index];
    int last_user_idx = ds_v41_find_last_user_index(messages);
    const DsJsonVal *rv = msg.get("role");
    std::string role = (rv && rv->type == DSJ_STR) ? rv->sval : "";
    const DsJsonVal *cv = msg.get("content");
    std::string content_str = (cv && cv->type == DSJ_STR) ? cv->sval : "";
    const DsJsonVal *tools_val = msg.get("tools");
    const DsJsonVal *resp_fmt = msg.get("response_format");
    const DsJsonVal *tcs_val = msg.get("tool_calls");
    const DsJsonVal *rc_val = msg.get("reasoning_content");
    const DsJsonVal *wo_eos_val = msg.get("wo_eos");
    bool wo_eos = (wo_eos_val && wo_eos_val->type == DSJ_BOOL && wo_eos_val->bval);

    std::vector<DsJsonVal> rendered_tools;
    if (tools_val && tools_val->type == DSJ_ARR && !tools_val->arr.empty()) {
        if (!ds_v41_tools_from_openai(*tools_val, rendered_tools, err)) return false;
    }

    std::string effort_prefix;
    if (!ds_v41_render_reasoning_effort(index, thinking_mode, reasoning_effort, effort_prefix, err)) {
        return false;
    }

    if (index == 0 && (!effort_prefix.empty() || role == "system")) {
        prompt.append_special(DS_V41_SP_SYSTEM);
    }
    prompt.append_plain(effort_prefix);

    if (role == "system") {
        if (index > 0) prompt.append_special(DS_V41_SP_SYSTEM);
        prompt.append_plain(content_str);
        if (!rendered_tools.empty()) {
            prompt.append_plain("\n\n");
            ds_v41_render_tools_buf(rendered_tools, prompt);
        }
        if (resp_fmt && resp_fmt->type != DSJ_NULL) {
            prompt.append_plain("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n");
            std::string rjson;
            ds_serialize_py_json(rjson, *resp_fmt);
            prompt.append_plain(rjson);
        }
    } else if (role == "user") {
        prompt.append_special(DS_V41_SP_USER);
        const DsJsonVal *cb = msg.get("content_blocks");
        if (cb && cb->type == DSJ_ARR && !cb->arr.empty()) {
            for (size_t bi = 0; bi < cb->arr.size(); bi++) {
                if (bi) prompt.append_plain("\n\n");
                const DsJsonVal &block = cb->arr[bi];
                const DsJsonVal *bt = block.get("type");
                std::string btype = (bt && bt->type == DSJ_STR) ? bt->sval : "";
                if (btype == "text") {
                    const DsJsonVal *tv = block.get("text");
                    const DsJsonVal *spi = block.get("_sp_img");
                    if (spi && spi->type == DSJ_BOOL && spi->bval && tv && tv->type == DSJ_STR) {
                        prompt.append_special(tv->sval);
                    } else if (tv && tv->type == DSJ_STR) {
                        prompt.append_plain(tv->sval);
                    }
                } else if (btype == "tool_result") {
                    prompt.append_plain("<tool_result>");
                    const DsJsonVal *tc = block.get("content");
                    if (tc && tc->type == DSJ_STR) {
                        prompt.append_plain(tc->sval);
                    } else if (tc && tc->type == DSJ_ARR) {
                        for (size_t nb = 0; nb < tc->arr.size(); nb++) {
                            if (nb) prompt.append_plain("\n\n");
                            const DsJsonVal *nbt = tc->arr[nb].get("type");
                            std::string nbtype = (nbt && nbt->type == DSJ_STR) ? nbt->sval : "";
                            if (nbtype == "text") {
                                const DsJsonVal *ntv = tc->arr[nb].get("text");
                                const DsJsonVal *nspi = tc->arr[nb].get("_sp_img");
                                if (nspi && nspi->type == DSJ_BOOL && nspi->bval && ntv && ntv->type == DSJ_STR) {
                                    prompt.append_special(ntv->sval);
                                } else if (ntv && ntv->type == DSJ_STR) {
                                    prompt.append_plain(ntv->sval);
                                }
                            } else {
                                prompt.append_plain("[Unsupported " + nbtype + "]");
                            }
                        }
                    }
                    prompt.append_plain("</tool_result>");
                } else {
                    prompt.append_plain("[Unsupported " + btype + "]");
                }
            }
        } else {
            prompt.append_plain(content_str);
        }
    } else if (role == "latest_reminder") {
        prompt.append_special(DS_V41_SP_LATEST_REMINDER);
        prompt.append_plain(content_str);
    } else if (role == "tool") {
        ds_set_err(err, "deepseek_v41 merges tool messages into user via merge_tool_messages()");
        return false;
    } else if (role == "assistant") {
        DsV41PromptBuf tc_buf;
        if (tcs_val && tcs_val->type == DSJ_ARR && !tcs_val->arr.empty()) {
            tc_buf.append_plain("\n\n<");
            tc_buf.append_special(DS_V41_SP_DSML);
            tc_buf.append_plain(" calls>\n");
            for (size_t ti = 0; ti < tcs_val->arr.size(); ti++) {
                if (ti) tc_buf.append_plain("\n");
                const DsJsonVal &tc = tcs_val->arr[ti];
                const DsJsonVal *fn = tc.get("function");
                if (!fn || fn->type != DSJ_OBJ) {
                    ds_set_err(err, "Assistant tool_call missing 'function' object");
                    return false;
                }
                const DsJsonVal *nm = fn->get("name");
                if (!nm || nm->type != DSJ_STR) {
                    ds_set_err(err, "Assistant tool_call function missing string 'name'");
                    return false;
                }
                const DsJsonVal *ns_top = tc.get("namespace");
                const DsJsonVal *ns_fn = fn->get("namespace");
                const std::string *ns_ptr = nullptr;
                if (ns_top && ns_top->type == DSJ_STR && !ns_top->sval.empty()) ns_ptr = &ns_top->sval;
                else if (ns_fn && ns_fn->type == DSJ_STR && !ns_fn->sval.empty()) ns_ptr = &ns_fn->sval;

                std::string resolved_ns, bare;
                bool has_ns = false;
                if (!ds_v41_split_tool_name(nm->sval, ns_ptr, resolved_ns, has_ns, bare, err)) return false;
                std::string enc_name = has_ns ? (resolved_ns + "::" + bare) : bare;

                tc_buf.append_plain("<");
                tc_buf.append_special(DS_V41_SP_DSML);
                tc_buf.append_plain(" invoke name=\"");
                tc_buf.append_plain(enc_name);
                tc_buf.append_plain("\">\n");
                ds_v41_encode_arguments_to_dsml_buf(fn->get("arguments"), tc_buf);
                tc_buf.append_plain("\n</");
                tc_buf.append_special(DS_V41_SP_DSML);
                tc_buf.append_plain(" invoke>");
            }
            tc_buf.append_plain("\n</");
            tc_buf.append_special(DS_V41_SP_DSML);
            tc_buf.append_plain(" calls>");
        }

        std::string rc = (rc_val && rc_val->type == DSJ_STR) ? rc_val->sval : "";
        bool prev_has_task = false;
        if (index > 0) {
            const DsJsonVal *pt = messages[index - 1].get("task");
            prev_has_task = (pt && pt->type != DSJ_NULL);
        }

        if (thinking_mode == "thinking" && !prev_has_task) {
            if (!drop_thinking || (int)index > last_user_idx) {
                prompt.append_assistant_content(rc);
                prompt.append_special(DS_V41_SP_THINK_END);
            }
        }
        prompt.append_assistant_content(content_str);
        prompt.append_buf(tc_buf);
        if (!wo_eos) prompt.append_special(DS_V41_SP_EOS);
    } else {
        ds_set_err(err, "Unknown role: " + role);
        return false;
    }

    if (index + 1 < messages.size()) {
        const DsJsonVal *nrv = messages[index + 1].get("role");
        std::string next_role = (nrv && nrv->type == DSJ_STR) ? nrv->sval : "";
        if (next_role != "assistant" && next_role != "latest_reminder") {
            return true;
        }
    }

    const DsJsonVal *task_val = msg.get("task");
    if (task_val && task_val->type != DSJ_NULL) {
        if (task_val->type != DSJ_STR) {
            ds_set_err(err, "Task must be a string");
            return false;
        }
        std::string task_sp;
        if (!ds_v41_task_token(task_val->sval, task_sp)) {
            ds_set_err(err, "Invalid task: " + task_val->sval);
            return false;
        }
        if (task_val->sval != "action") {
            prompt.append_special(task_sp);
        } else {
            prompt.append_special(DS_V41_SP_ASSISTANT);
            prompt.append_special((thinking_mode != "thinking") ? DS_V41_SP_THINK_END : DS_V41_SP_THINK_START);
            prompt.append_special(task_sp);
        }
    } else if (role == "user" || (role == "system" && index > 0)) {
        prompt.append_special(DS_V41_SP_ASSISTANT);
        if (!drop_thinking && thinking_mode == "thinking") {
            prompt.append_special(DS_V41_SP_THINK_START);
        } else if (drop_thinking && thinking_mode == "thinking" && (int)index >= last_user_idx) {
            prompt.append_special(DS_V41_SP_THINK_START);
        } else {
            prompt.append_special(DS_V41_SP_THINK_END);
        }
    }
    return true;
}

static inline bool ds_v41_render_message(
    size_t index,
    const std::vector<DsJsonVal> &messages,
    const std::string &thinking_mode,
    bool drop_thinking,
    const DsJsonVal *reasoning_effort,
    std::string &out_rendered,
    std::string *err = nullptr
) {
    DsV41PromptBuf b;
    if (!ds_v41_render_message_buf(index, messages, thinking_mode, drop_thinking, reasoning_effort, b, err)) {
        out_rendered.clear();
        return false;
    }
    out_rendered = b.text;
    return true;
}

static inline bool ds_v41_encode_messages(
    const std::vector<DsJsonVal> &messages,
    const std::string &thinking_mode,
    std::string &out_prompt,
    const std::vector<DsJsonVal> *context = nullptr,
    bool drop_thinking = true,
    bool add_default_bos_token = true,
    const DsJsonVal *reasoning_effort = nullptr,
    const DsJsonVal *top_level_tools = nullptr,
    std::vector<DsV41ImageRecord> *out_images = nullptr,
    std::string *err = nullptr,
    std::vector<std::pair<size_t, size_t> > *out_special_spans = nullptr
) {
    out_prompt.clear();
    if (out_images) out_images->clear();
    if (out_special_spans) out_special_spans->clear();

    std::vector<DsJsonVal> msgs_in = messages;
    if (top_level_tools && top_level_tools->type == DSJ_ARR && !top_level_tools->arr.empty()) {
        if (msgs_in.empty()) {
            ds_set_err(err, "A case with tools must contain at least one message");
            return false;
        }
        msgs_in[0].set_key("tools", *top_level_tools);
    }

    std::vector<DsJsonVal> ctx_in = context ? *context : std::vector<DsJsonVal>();
    for (size_t i = 0; i < ctx_in.size(); i++) {
        if (!ds_v41_validate_no_image_sp_tokens(ctx_in[i], err)) return false;
    }
    for (size_t i = 0; i < msgs_in.size(); i++) {
        if (!ds_v41_validate_no_image_sp_tokens(msgs_in[i], err)) return false;
    }

    std::vector<DsJsonVal> merged_ctx = ds_v41_merge_tool_messages(ctx_in);
    std::vector<DsJsonVal> merged_msgs = ds_v41_merge_tool_messages(msgs_in);

    std::vector<DsJsonVal> combined = merged_ctx;
    combined.insert(combined.end(), merged_msgs.begin(), merged_msgs.end());
    ds_v41_sort_tool_results(combined);
    merged_msgs.assign(combined.begin() + (ptrdiff_t)merged_ctx.size(), combined.end());

    std::vector<DsJsonVal> proc_ctx, proc_msgs;
    std::vector<DsV41ImageRecord> ctx_imgs, msg_imgs;
    if (!merged_ctx.empty()) {
        if (!ds_v41_process_image_messages(merged_ctx, proc_ctx, ctx_imgs, err)) return false;
    }
    if (!ds_v41_process_image_messages(merged_msgs, proc_msgs, msg_imgs, err)) return false;
    if (out_images) *out_images = msg_imgs;

    std::vector<DsJsonVal> full_messages = proc_ctx;
    full_messages.insert(full_messages.end(), proc_msgs.begin(), proc_msgs.end());

    DsV41PromptBuf prompt_buf;
    if (add_default_bos_token && proc_ctx.empty()) {
        prompt_buf.append_special(DS_V41_SP_BOS);
    }

    bool effective_drop = drop_thinking;
    for (size_t i = 0; i < full_messages.size(); i++) {
        const DsJsonVal *tv = full_messages[i].get("tools");
        if (tv && tv->type == DSJ_ARR && !tv->arr.empty()) {
            effective_drop = false;
            break;
        }
    }

    size_t num_to_render = 0;
    size_t context_len = 0;
    if (thinking_mode == "thinking" && effective_drop) {
        std::vector<DsJsonVal> dropped_full = ds_v41_drop_thinking_messages(full_messages);
        std::vector<DsJsonVal> dropped_ctx = ds_v41_drop_thinking_messages(proc_ctx);
        num_to_render = dropped_full.size() - dropped_ctx.size();
        context_len = dropped_full.size() - num_to_render;
        full_messages = dropped_full;
    } else {
        num_to_render = proc_msgs.size();
        context_len = proc_ctx.size();
    }

    /* Validate reasoning_effort upfront even when messages list is empty */
    int effort_budget = 75;
    if (!ds_v41_resolve_reasoning_effort(reasoning_effort, effort_budget, err)) return false;
    const std::string eff_thinking_mode = (effort_budget == 0) ? std::string("chat") : thinking_mode;

    for (size_t i = 0; i < num_to_render; i++) {
        DsV41PromptBuf piece;
        if (!ds_v41_render_message_buf(i + context_len, full_messages, eff_thinking_mode,
                                       effective_drop, reasoning_effort, piece, err)) {
            return false;
        }
        prompt_buf.append_buf(piece);
    }

    out_prompt = prompt_buf.text;
    if (out_special_spans) *out_special_spans = prompt_buf.spans;
    return true;
}

/* Convenience wrapper matching encoding.py load_cases() + encode_case() on raw JSON text. */
static inline bool ds_v41_encode_case_json(
    const std::string &json_text,
    const std::string &default_thinking_mode,
    std::string &out_prompt,
    std::vector<DsV41ImageRecord> *out_images = nullptr,
    std::string *err = nullptr,
    std::vector<std::pair<size_t, size_t> > *out_special_spans = nullptr
) {
    DsJsonVal root;
    if (!ds_parse_json_strict(json_text, root)) {
        ds_set_err(err, "Failed to parse case JSON");
        return false;
    }

    DsJsonVal case_obj;
    if (root.type == DSJ_OBJ) {
        case_obj = root;
    } else if (root.type == DSJ_ARR) {
        if (!root.arr.empty() && root.arr[0].type == DSJ_OBJ && root.arr[0].get("role") != nullptr) {
            case_obj = DsJsonVal::make_obj();
            case_obj.set_key("messages", root);
        } else if (!root.arr.empty() && root.arr[0].type == DSJ_OBJ) {
            case_obj = root.arr[0];
        } else {
            ds_set_err(err, "Empty or invalid case JSON array");
            return false;
        }
    } else {
        ds_set_err(err, "Root JSON must be object or array");
        return false;
    }

    const DsJsonVal *msgs_v = case_obj.get("messages");
    if (!msgs_v || msgs_v->type != DSJ_ARR) {
        ds_set_err(err, "Case missing 'messages' array");
        return false;
    }
    const DsJsonVal *tm_v = case_obj.get("thinking_mode");
    std::string tm = (tm_v && tm_v->type == DSJ_STR && !tm_v->sval.empty())
                         ? tm_v->sval
                         : default_thinking_mode;
    const DsJsonVal *ctx_v = case_obj.get("context");
    const std::vector<DsJsonVal> *ctx_ptr = (ctx_v && ctx_v->type == DSJ_ARR) ? &ctx_v->arr : nullptr;

    return ds_v41_encode_messages(
        msgs_v->arr, tm, out_prompt, ctx_ptr,
        /*drop_thinking=*/true, /*add_default_bos_token=*/true,
        case_obj.get("reasoning_effort"), case_obj.get("tools"),
        out_images, err, out_special_spans
    );
}

/* ---- Non-Streaming & Streaming DSML + `<think>` Completion Parser -------- */

struct DsV41ToolCall {
    std::string id;
    std::string name;
    std::string ns;
    bool has_namespace = false;
    std::string arguments; /* JSON object string: e.g. "{\"query\": \"value\", \"limit\": 2}" */

    std::string qualified_name() const {
        return has_namespace ? (ns + "::" + name) : name;
    }

    DsJsonVal to_openai_json_val() const {
        DsJsonVal fn = DsJsonVal::make_obj();
        fn.set_key("name", DsJsonVal::make_str(name));
        fn.set_key("arguments", DsJsonVal::make_str(arguments));
        DsJsonVal tc = DsJsonVal::make_obj();
        if (!id.empty()) tc.set_key("id", DsJsonVal::make_str(id));
        tc.set_key("type", DsJsonVal::make_str("function"));
        tc.set_key("function", fn);
        if (has_namespace) tc.set_key("namespace", DsJsonVal::make_str(ns));
        return tc;
    }
};

struct DsV41ParsedMessage {
    std::string role = "assistant";
    std::string content;
    std::string reasoning_content;
    std::vector<DsV41ToolCall> tool_calls;

    DsJsonVal to_json_val() const {
        DsJsonVal m = DsJsonVal::make_obj();
        m.set_key("role", DsJsonVal::make_str(role));
        m.set_key("content", DsJsonVal::make_str(content));
        m.set_key("reasoning_content", DsJsonVal::make_str(reasoning_content));
        DsJsonVal tcs = DsJsonVal::make_arr();
        for (size_t i = 0; i < tool_calls.size(); i++) {
            tcs.arr.push_back(tool_calls[i].to_openai_json_val());
        }
        m.set_key("tool_calls", tcs);
        return m;
    }
};

/* Parse a single `<｜DSML｜ invoke name="...">\n...\n</｜DSML｜ invoke>` body
   (where `body` is everything strictly between `<｜DSML｜ invoke` and `</｜DSML｜ invoke>`). */
static inline bool ds_v41_parse_single_invoke_body(
    const std::string &body, DsV41ToolCall &out_call, std::string *err = nullptr
) {
    out_call = DsV41ToolCall();
    const std::string param_open = DS_V41_DSML_PARAM_PREFIX;
    const std::string param_close = DS_V41_DSML_PARAM_CLOSE;

    size_t first_param = body.find(param_open);
    std::string header_part = (first_param == std::string::npos) ? body : body.substr(0, first_param);

    /* Match `^\s*name="(.*?)">\n\n?$` (allowing `\n\n` when 0 parameters precede `</｜DSML｜ invoke>`). */
    size_t p = 0;
    while (p < header_part.size() && (header_part[p] == ' ' || header_part[p] == '\t' ||
                                      header_part[p] == '\n' || header_part[p] == '\r')) p++;
    if (header_part.compare(p, 6, "name=\"") != 0) {
        ds_set_err(err, "Tool name format error in DSML invoke: " + header_part);
        return false;
    }
    p += 6;
    std::string tail_match;
    if (first_param == std::string::npos && header_part.size() >= p + 3 &&
        header_part.compare(header_part.size() - 3, 3, "\">\n") != 0 &&
        header_part.size() >= p + 4 &&
        header_part.compare(header_part.size() - 4, 4, "\">\n\n") == 0) {
        tail_match = "\">\n\n";
    } else if (header_part.size() >= p + 3 &&
               header_part.compare(header_part.size() - 3, 3, "\">\n") == 0) {
        tail_match = "\">\n";
    } else {
        ds_set_err(err, "Tool name missing closing '\">\\n': " + header_part);
        return false;
    }
    std::string raw_tool_name = header_part.substr(p, header_part.size() - p - tail_match.size());
    if (raw_tool_name.empty()) {
        ds_set_err(err, "Empty DSML tool name");
        return false;
    }

    std::string resolved_ns, bare_name;
    bool has_ns = false;
    if (!ds_v41_split_tool_name(raw_tool_name, nullptr, resolved_ns, has_ns, bare_name, err)) {
        return false;
    }

    std::vector<std::pair<std::string, std::pair<std::string, bool> > > params;
    size_t cur = first_param;
    while (cur != std::string::npos && cur < body.size()) {
        if (body.compare(cur, param_open.size(), param_open) != 0) {
            ds_set_err(err, "Expected DSML parameter tag");
            return false;
        }
        cur += param_open.size();
        size_t close_pos = body.find(param_close, cur);
        if (close_pos == std::string::npos) {
            ds_set_err(err, "Unterminated DSML parameter tag");
            return false;
        }
        std::string pchunk = body.substr(cur, close_pos - cur);
        /* Match `^ name="(.*?)" string="(true|false)">(.*)$` */
        if (pchunk.compare(0, 7, " name=\"") != 0) {
            ds_set_err(err, "Malformed DSML parameter attribute prefix");
            return false;
        }
        size_t s_true = pchunk.find("\" string=\"true\">", 7);
        size_t s_false = pchunk.find("\" string=\"false\">", 7);
        size_t attr_sep = std::string::npos;
        size_t attr_len = 0;
        bool is_str = false;
        if (s_true != std::string::npos && (s_false == std::string::npos || s_true < s_false)) {
            attr_sep = s_true;
            attr_len = 16;
            is_str = true;
        } else if (s_false != std::string::npos) {
            attr_sep = s_false;
            attr_len = 17;
            is_str = false;
        } else {
            ds_set_err(err, "Malformed DSML parameter string=\"true|false\" attribute");
            return false;
        }

        std::string pname = pchunk.substr(7, attr_sep - 7);
        std::string pval = pchunk.substr(attr_sep + attr_len);
        for (size_t pi = 0; pi < params.size(); pi++) {
            if (params[pi].first == pname) {
                ds_set_err(err, "Duplicate DSML parameter name: " + pname);
                return false;
            }
        }
        if (!is_str) {
            DsJsonVal check_json;
            if (!ds_parse_json_strict(pval, check_json)) {
                ds_set_err(err, "Invalid JSON value for string=\"false\" parameter '" + pname + "': " + pval);
                return false;
            }
        }
        params.push_back(std::make_pair(pname, std::make_pair(pval, is_str)));

        cur = close_pos + param_close.size();
        if (cur == body.size()) {
            ds_set_err(err, "Missing newline after </｜DSML｜ parameter>");
            return false;
        }
        if (body[cur] != '\n') {
            ds_set_err(err, "Expected '\\n' after </｜DSML｜ parameter>");
            return false;
        }
        cur++;
        if (cur == body.size()) break;
    }

    std::string args_json = "{";
    for (size_t pi = 0; pi < params.size(); pi++) {
        if (pi) args_json += ", ";
        args_json += ds_quote_json_str(params[pi].first);
        args_json += ": ";
        if (params[pi].second.second) {
            args_json += ds_quote_json_str(params[pi].second.first);
        } else {
            args_json += params[pi].second.first;
        }
    }
    args_json.push_back('}');

    out_call.name = bare_name;
    out_call.ns = resolved_ns;
    out_call.has_namespace = has_ns;
    out_call.arguments = args_json;
    return true;
}

static inline size_t ds_v41_count_occurrences(const std::vector<std::string> &haystacks, const std::string &needle) {
    if (needle.empty()) return 0;
    size_t total = 0;
    for (size_t i = 0; i < haystacks.size(); i++) {
        size_t pos = 0;
        while ((pos = haystacks[i].find(needle, pos)) != std::string::npos) {
            total++;
            pos += needle.size();
            if (total > 2) return total;
        }
    }
    return total;
}

/* Reconcile DSML `<｜DSML｜ parameter>` tag-boundary whitespace drift (e.g. a stray
   leading/trailing newline or 1-space/indentation mismatch right after `string="true">`)
   against prior user / tool_result context texts. Never mutates an already-exact match. */
static inline bool ds_v41_reconcile_dsml_tool_call(
    DsV41ToolCall &tc, const std::vector<std::string> &context_texts
) {
    if (context_texts.empty() || tc.arguments.empty()) return false;
    DsJsonVal args;
    if (!ds_parse_json_strict(tc.arguments, args) || args.type != DSJ_OBJ) return false;

    static const char *k_search_keys[] = { "old_string", "old_str", "search", "target", "target_content" };
    static const char *k_replace_keys[] = { "new_string", "new_str", "replacement", "replace", "replacement_content" };

    bool changed = false;
    for (size_t ki = 0; ki < sizeof(k_search_keys) / sizeof(k_search_keys[0]); ki++) {
        DsJsonVal *sv = args.get_mut(k_search_keys[ki]);
        if (!sv || sv->type != DSJ_STR || sv->sval.empty()) continue;
        const std::string orig = sv->sval;
        if (ds_v41_count_occurrences(context_texts, orig) > 0) continue;

        struct Cand {
            std::string text;
            bool strip_lead_nl;
            bool strip_trail_nl;
            std::string add_lead_ws;
            bool strip_lead_sp;
        };
        std::vector<Cand> cands;
        if (!orig.empty() && orig[0] == '\n') {
            cands.push_back({orig.substr(1), true, false, "", false});
            if (orig.size() > 2 && orig.back() == '\n') {
                cands.push_back({orig.substr(1, orig.size() - 2), true, true, "", false});
            }
        }
        if (!orig.empty() && orig.back() == '\n') {
            cands.push_back({orig.substr(0, orig.size() - 1), false, true, "", false});
        }
        if (!orig.empty() && orig[0] == ' ') {
            cands.push_back({orig.substr(1), false, false, "", true});
        }
        if (!orig.empty() && orig.back() == ' ') {
            cands.push_back({orig.substr(0, orig.size() - 1), false, false, "", false});
        }
        /* Try adding common leading indentation (1..8 spaces or 1 tab) when first line lost
           indentation right after `<｜DSML｜ parameter ... string="true">`. */
        static const char *k_indents[] = { " ", "  ", "    ", "      ", "        ", "\t" };
        for (size_t ii = 0; ii < sizeof(k_indents) / sizeof(k_indents[0]); ii++) {
            std::string ind = k_indents[ii];
            cands.push_back({ind + orig, false, false, ind, false});
            if (!orig.empty() && orig[0] == '\n') {
                cands.push_back({ind + orig.substr(1), true, false, ind, false});
            }
        }

        int best_idx = -1;
        size_t best_cnt = 0;
        for (size_t ci = 0; ci < cands.size(); ci++) {
            if (cands[ci].text.empty()) continue;
            size_t cnt = ds_v41_count_occurrences(context_texts, cands[ci].text);
            if (cnt == 1) {
                best_idx = (int)ci;
                best_cnt = 1;
                break;
            }
            if (cnt > 0 && best_idx < 0) {
                best_idx = (int)ci;
                best_cnt = cnt;
            }
        }
        if (best_idx >= 0 && best_cnt > 0) {
            const Cand &win = cands[(size_t)best_idx];
            sv->sval = win.text;
            changed = true;
            /* Mirror symmetric DSML boundary adjustments onto paired replacement key if present. */
            DsJsonVal *rv = args.get_mut(k_replace_keys[ki]);
            if (rv && rv->type == DSJ_STR && !rv->sval.empty()) {
                if (win.strip_lead_nl && !rv->sval.empty() && rv->sval[0] == '\n') {
                    rv->sval.erase(0, 1);
                }
                if (win.strip_trail_nl && !rv->sval.empty() && rv->sval.back() == '\n') {
                    rv->sval.pop_back();
                }
                if (!win.add_lead_ws.empty() &&
                    rv->sval.compare(0, win.add_lead_ws.size(), win.add_lead_ws) != 0) {
                    rv->sval = win.add_lead_ws + rv->sval;
                }
                if (win.strip_lead_sp && !rv->sval.empty() && rv->sval[0] == ' ') {
                    rv->sval.erase(0, 1);
                }
            }
        }
    }

    if (changed) {
        tc.arguments = ds_to_py_json(args);
    }
    return changed;
}

static inline bool ds_v41_contains_forbidden_sp(const std::string &s) {
    return s.find(DS_V41_SP_BOS) != std::string::npos ||
           s.find(DS_V41_SP_EOS) != std::string::npos ||
           s.find(DS_V41_SP_THINK_START) != std::string::npos ||
           s.find(DS_V41_SP_THINK_END) != std::string::npos ||
           s.find(DS_V41_SP_DSML) != std::string::npos;
}

/* Exact non-streaming parser matching encoding.py parse_message_from_completion_text(). */
static inline bool ds_v41_parse_completion_text(
    const std::string &text,
    const std::string &thinking_mode,
    DsV41ParsedMessage &out_msg,
    std::string *err = nullptr
) {
    out_msg = DsV41ParsedMessage();
    if (thinking_mode != "chat" && thinking_mode != "thinking") {
        ds_set_err(err, "Invalid thinking_mode: " + thinking_mode);
        return false;
    }

    const std::string tc_start = std::string("\n\n") + DS_V41_DSML_CALLS_OPEN;
    const std::string tc_end   = DS_V41_DSML_CALLS_CLOSE;
    const std::string inv_open = DS_V41_DSML_INVOKE_PREFIX;
    const std::string inv_end  = DS_V41_DSML_INVOKE_CLOSE;
    const std::string eos      = DS_V41_SP_EOS;
    const std::string th_end   = DS_V41_SP_THINK_END;

    size_t idx = 0;
    if (thinking_mode == "thinking") {
        size_t pos_th = text.find(th_end, idx);
        size_t pos_tc = text.find("\n\n<" DS_V41_SP_DSML " calls", idx);
        if (pos_th == std::string::npos || (pos_tc != std::string::npos && pos_tc < pos_th)) {
            ds_set_err(err, "Invalid thinking format: missing </think>");
            return false;
        }
        out_msg.reasoning_content = text.substr(idx, pos_th - idx);
        idx = pos_th + th_end.size();
    }

    size_t pos_eos = text.find(eos, idx);
    size_t pos_tc  = text.find(tc_start, idx);
    bool is_tool_calling = false;
    if (pos_tc != std::string::npos && (pos_eos == std::string::npos || pos_tc < pos_eos)) {
        out_msg.content = text.substr(idx, pos_tc - idx);
        idx = pos_tc + tc_start.size();
        is_tool_calling = true;
    } else if (pos_eos != std::string::npos) {
        out_msg.content = text.substr(idx, pos_eos - idx);
        idx = pos_eos + eos.size();
    } else {
        ds_set_err(err, "Invalid format: missing EOS token");
        return false;
    }

    if (is_tool_calling) {
        if (idx >= text.size() || text[idx] != '\n') {
            ds_set_err(err, "Tool call format error: expected '\\n' after <｜DSML｜ calls>");
            return false;
        }
        idx++;
        while (idx < text.size()) {
            if (text.compare(idx, tc_end.size(), tc_end) == 0) {
                idx += tc_end.size();
                break;
            }
            if (text.compare(idx, inv_open.size(), inv_open) != 0) {
                ds_set_err(err, "Tool call format error: expected <｜DSML｜ invoke or </｜DSML｜ calls>");
                return false;
            }
            idx += inv_open.size();
            size_t close_inv = text.find(inv_end, idx);
            if (close_inv == std::string::npos) {
                ds_set_err(err, "Missing </｜DSML｜ invoke>");
                return false;
            }
            std::string body = text.substr(idx, close_inv - idx);
            DsV41ToolCall tc;
            if (!ds_v41_parse_single_invoke_body(body, tc, err)) return false;
            out_msg.tool_calls.push_back(tc);
            idx = close_inv + inv_end.size();
            if (idx >= text.size() || text[idx] != '\n') {
                ds_set_err(err, "Expected '\\n' after </｜DSML｜ invoke>");
                return false;
            }
            idx++;
        }
        if (text.compare(idx, eos.size(), eos) != 0) {
            ds_set_err(err, "Expected EOS immediately after </｜DSML｜ calls>");
            return false;
        }
        idx += eos.size();
    }

    if (idx != text.size()) {
        ds_set_err(err, "Unexpected trailing content after EOS");
        return false;
    }
    if (ds_v41_contains_forbidden_sp(out_msg.content) ||
        ds_v41_contains_forbidden_sp(out_msg.reasoning_content)) {
        ds_set_err(err, "Unexpected special token leaked into content or reasoning_content");
        return false;
    }
    return true;
}

/* ---- HuggingFace BPE Tokenizer & HTTP/SSE Helpers ------------------------ */

struct DsV41TrieNode {
    int token_id = -1;
    std::vector<std::pair<uint8_t, int> > edges;
};

struct DsV41Trie {
    std::vector<DsV41TrieNode> nodes;
    DsV41Trie() { nodes.push_back(DsV41TrieNode()); }

    void insert(const std::string &s, int id) {
        int cur = 0;
        for (size_t i = 0; i < s.size(); i++) {
            uint8_t ch = (uint8_t)s[i];
            int nxt = -1;
            for (size_t ei = 0; ei < nodes[(size_t)cur].edges.size(); ei++) {
                if (nodes[(size_t)cur].edges[ei].first == ch) {
                    nxt = nodes[(size_t)cur].edges[ei].second;
                    break;
                }
            }
            if (nxt < 0) {
                nxt = (int)nodes.size();
                nodes[(size_t)cur].edges.push_back(std::make_pair(ch, nxt));
                nodes.push_back(DsV41TrieNode());
            }
            cur = nxt;
        }
        nodes[(size_t)cur].token_id = id;
    }

    size_t match_longest(const char *s, size_t len, int &out_id) const {
        int cur = 0;
        size_t best_len = 0;
        int best_id = -1;
        for (size_t i = 0; i < len; i++) {
            uint8_t ch = (uint8_t)s[i];
            int nxt = -1;
            for (size_t ei = 0; ei < nodes[(size_t)cur].edges.size(); ei++) {
                if (nodes[(size_t)cur].edges[ei].first == ch) {
                    nxt = nodes[(size_t)cur].edges[ei].second;
                    break;
                }
            }
            if (nxt < 0) break;
            cur = nxt;
            if (nodes[(size_t)cur].token_id >= 0) {
                best_len = i + 1;
                best_id = nodes[(size_t)cur].token_id;
            }
        }
        out_id = best_id;
        return best_len;
    }
};

/* Streaming UTF-8 assembler holding incomplete trailing multi-byte sequences. */
struct DsV41Utf8Buf {
    std::string pending;

    std::string push(const char *bytes, size_t len) {
        pending.append(bytes, len);
        std::string ready;
        size_t pos = 0, n = pending.size();
        while (pos < n) {
            unsigned char b = (unsigned char)pending[pos];
            size_t need = 1;
            if ((b & 0x80) == 0) need = 1;
            else if (b >= 0xC2 && b <= 0xDF) need = 2;
            else if ((b & 0xF0) == 0xE0) need = 3;
            else if (b >= 0xF0 && b <= 0xF4) need = 4;
            else { ready.append("\xEF\xBF\xBD", 3); pos++; continue; }
            if (pos + need > n) break;
            bool ok = true;
            for (size_t k = 1; k < need; k++) {
                if (((unsigned char)pending[pos + k] & 0xC0) != 0x80) { ok = false; break; }
            }
            if (!ok) { ready.append("\xEF\xBF\xBD", 3); pos++; continue; }
            ready.append(pending, pos, need);
            pos += need;
        }
        pending.erase(0, pos);
        return ready;
    }

    std::string flush() {
        if (pending.empty()) return "";
        pending.clear();
        return "\xEF\xBF\xBD";
    }
};

static inline bool ds_http_send_all(int fd, const char *buf, size_t len) {
    if (fd < 0) return true;
    size_t sent = 0;
    while (sent < len) {
        ssize_t w = send(fd, buf + sent, len - sent, MSG_NOSIGNAL);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return false;
        }
        sent += (size_t)w;
    }
    return true;
}

static inline bool ds_http_send_str(int fd, const std::string &s) {
    return ds_http_send_all(fd, s.data(), s.size());
}

struct DsHttpRequest {
    std::string method;
    std::string path;
    std::string query;
    std::string body;
    std::string raw_headers;
};

static inline std::string &ds_tls_cors_origin() {
    static thread_local std::string c;
    return c;
}

static inline void ds_set_cors_origin(const char *orig) {
    ds_tls_cors_origin() = orig ? orig : "";
}

static inline bool ds_http_read_request(int fd, DsHttpRequest &req) {
    req.method.clear();
    req.path.clear();
    req.query.clear();
    req.body.clear();
    req.raw_headers.clear();
    std::string raw;
    char tmp[8192];
    size_t hdr_end = std::string::npos;
    size_t content_len = 0;

    while (hdr_end == std::string::npos) {
        ssize_t r = recv(fd, tmp, sizeof(tmp), 0);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        raw.append(tmp, (size_t)r);
        hdr_end = raw.find("\r\n\r\n");
        if (raw.size() > 64u * 1024u * 1024u) return false;
    }

    size_t line_end = raw.find("\r\n");
    if (line_end == std::string::npos) return false;
    std::string line = raw.substr(0, line_end);
    size_t sp1 = line.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = line.find(' ', sp1 + 1);
    req.method = line.substr(0, sp1);
    req.path = (sp2 == std::string::npos) ? line.substr(sp1 + 1) : line.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qm = req.path.find('?');
    if (qm != std::string::npos) {
        req.query = req.path.substr(qm + 1);
        req.path.resize(qm);
    }

    bool expect_100 = false;
    size_t pos = line_end + 2;
    while (pos < hdr_end) {
        size_t next = raw.find("\r\n", pos);
        if (next == std::string::npos || next > hdr_end) break;
        if (next - pos > 15 && strncasecmp(raw.data() + pos, "Content-Length:", 15) == 0) {
            content_len = (size_t)strtoull(raw.data() + pos + 15, nullptr, 10);
        } else if (next - pos > 7 && strncasecmp(raw.data() + pos, "Expect:", 7) == 0) {
            std::string ev(raw.data() + pos + 7, next - (pos + 7));
            if (ev.find("100-continue") != std::string::npos || ev.find("100-Continue") != std::string::npos) {
                expect_100 = true;
            }
        }
        pos = next + 2;
    }

    size_t body_start = hdr_end + 4;
    req.raw_headers = raw.substr(0, body_start);
    if (content_len > 64u * 1024u * 1024u) return false;
    if (expect_100 && raw.size() <= body_start && content_len > 0) {
        static const char cont[] = "HTTP/1.1 100 Continue\r\n\r\n";
        ds_http_send_all(fd, cont, sizeof(cont) - 1);
    }
    req.body.reserve(content_len);
    if (raw.size() > body_start) {
        size_t avail = raw.size() - body_start;
        req.body.append(raw.data() + body_start, avail < content_len ? avail : content_len);
    }
    while (req.body.size() < content_len) {
        ssize_t r = recv(fd, tmp, sizeof(tmp), 0);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        size_t need = content_len - req.body.size();
        req.body.append(tmp, (size_t)r < need ? (size_t)r : need);
    }
    return true;
}

static inline void ds_http_send_json(int fd, int status, const char *status_text, const std::string &body) {
    const std::string &orig = ds_tls_cors_origin();
    char cors_hdr[384];
    if (!orig.empty()) {
        snprintf(cors_hdr, sizeof(cors_hdr), "Access-Control-Allow-Origin: %s\r\nVary: Origin\r\n", orig.c_str());
    } else {
        snprintf(cors_hdr, sizeof(cors_hdr), "Vary: Origin\r\n");
    }
    char hdr[768];
    int n = snprintf(hdr, sizeof(hdr),
                     "HTTP/1.1 %d %s\r\n"
                     "Content-Type: application/json\r\n"
                     "Content-Length: %zu\r\n"
                     "%s"
                     "Connection: close\r\n\r\n",
                     status, status_text, body.size(), cors_hdr);
    if (n > 0) ds_http_send_all(fd, hdr, (size_t)n);
    ds_http_send_str(fd, body);
}

static inline bool ds_http_begin_sse(int fd) {
    const std::string &orig = ds_tls_cors_origin();
    char cors_hdr[384];
    if (!orig.empty()) {
        snprintf(cors_hdr, sizeof(cors_hdr), "Access-Control-Allow-Origin: %s\r\nVary: Origin\r\n", orig.c_str());
    } else {
        snprintf(cors_hdr, sizeof(cors_hdr), "Vary: Origin\r\n");
    }
    char hdr[768];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "X-Accel-Buffering: no\r\n"
        "%s"
        "Connection: close\r\n\r\n",
        cors_hdr);
    return (n > 0) ? ds_http_send_all(fd, hdr, (size_t)n) : false;
}

/* Exact HuggingFace ByteLevel BPE Tokenizer for DeepSeek-V4.1-Flash-1017 (`tokenizer.json`). */
struct DsV41StrSlot {
    uint64_t hash;
    int id; /* -1 = empty */
};

struct DsV41MergeSlot {
    uint64_t key; /* (id_a << 32) | id_b, UINT64_MAX = empty */
    int rank;
    int merged_id;
};

struct DsV41Tokenizer {
    std::vector<std::string> id_to_str;
    std::vector<std::string> id_to_dec;
    std::vector<uint8_t> is_added;
    std::vector<uint8_t> is_special;
    std::vector<DsV41StrSlot> str_tab;
    uint32_t str_mask = 0;
    std::vector<DsV41MergeSlot> merge_tab;
    uint32_t merge_mask = 0;
    DsV41Trie trie_raw;
    std::string byte_to_unicode[256];
    int unicode_to_byte[512];
    int vocab_size = 0;
    bool loaded = false;

    DsV41Tokenizer() { init_byte_level_tables(); }

    void init_byte_level_tables() {
        for (int i = 0; i < 512; i++) unicode_to_byte[i] = -1;
        int extra = 0;
        for (int b = 0; b < 256; b++) {
            bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            int cp = direct ? b : (256 + extra++);
            std::string u;
            ds_append_utf8(u, (uint32_t)cp);
            byte_to_unicode[b] = u;
            if (cp >= 0 && cp < 512) unicode_to_byte[cp] = b;
        }
    }

    static inline uint64_t fnv1a(const char *s, size_t n) {
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = 0; i < n; i++) {
            h ^= (uint8_t)s[i];
            h *= 1099511628211ULL;
        }
        return h ? h : 1ULL;
    }

    static inline uint64_t mix64(uint64_t x) {
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27; x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return x;
    }

    int lookup_vocab(const char *s, size_t len) const {
        if (str_tab.empty()) return -1;
        uint64_t h = fnv1a(s, len);
        uint32_t idx = (uint32_t)h & str_mask;
        for (;;) {
            int id = str_tab[idx].id;
            if (id < 0) return -1;
            if (str_tab[idx].hash == h && id_to_str[(size_t)id].size() == len &&
                memcmp(id_to_str[(size_t)id].data(), s, len) == 0) {
                return id;
            }
            idx = (idx + 1) & str_mask;
        }
    }

    bool lookup_merge(int a, int b, int &out_rank, int &out_merged) const {
        if (merge_tab.empty()) return false;
        uint64_t k = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
        uint32_t idx = (uint32_t)mix64(k) & merge_mask;
        for (;;) {
            uint64_t sk = merge_tab[idx].key;
            if (sk == UINT64_MAX) return false;
            if (sk == k) {
                out_rank = merge_tab[idx].rank;
                out_merged = merge_tab[idx].merged_id;
                return true;
            }
            idx = (idx + 1) & merge_mask;
        }
    }

    std::string decode_bytelevel_token(const std::string &tok_str) const {
        std::string out;
        out.reserve(tok_str.size());
        size_t i = 0;
        while (i < tok_str.size()) {
            uint8_t b0 = (uint8_t)tok_str[i];
            uint32_t cp = b0;
            size_t step = 1;
            if ((b0 & 0xE0u) == 0xC0u && i + 2 <= tok_str.size()) {
                cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)((uint8_t)tok_str[i + 1] & 0x3Fu);
                step = 2;
            } else if ((b0 & 0xF0u) == 0xE0u && i + 3 <= tok_str.size()) {
                cp = ((uint32_t)(b0 & 0x0Fu) << 12) |
                     ((uint32_t)((uint8_t)tok_str[i + 1] & 0x3Fu) << 6) |
                     (uint32_t)((uint8_t)tok_str[i + 2] & 0x3Fu);
                step = 3;
            } else if ((b0 & 0xF8u) == 0xF0u && i + 4 <= tok_str.size()) {
                cp = ((uint32_t)(b0 & 0x07u) << 18) |
                     ((uint32_t)((uint8_t)tok_str[i + 1] & 0x3Fu) << 12) |
                     ((uint32_t)((uint8_t)tok_str[i + 2] & 0x3Fu) << 6) |
                     (uint32_t)((uint8_t)tok_str[i + 3] & 0x3Fu);
                step = 4;
            }
            if (cp < 512u && unicode_to_byte[cp] >= 0) {
                out.push_back((char)(uint8_t)unicode_to_byte[cp]);
            } else {
                out.append(tok_str.data() + i, step);
            }
            i += step;
        }
        return out;
    }

    bool load_from_json_str(const std::string &buf) {
        init_byte_level_tables();
        trie_raw = DsV41Trie();
        DsJsonParser jp{buf.data(), buf.size(), 0};
        jp.skip_ws();
        if (jp.p >= jp.n || jp.s[jp.p] != '{') return false;
        jp.p++;

        struct AddedItem { int id; std::string content; bool special; };
        std::vector<AddedItem> added;
        std::vector<std::pair<std::string, int> > vocab_items;
        std::vector<std::pair<std::string, std::string> > merge_items;

        while (jp.p < jp.n) {
            jp.skip_ws();
            if (jp.p < jp.n && jp.s[jp.p] == '}') { jp.p++; break; }
            std::string key;
            if (!jp.parse_string(key)) return false;
            jp.skip_ws();
            if (jp.p >= jp.n || jp.s[jp.p] != ':') return false;
            jp.p++;
            jp.skip_ws();

            if (key == "added_tokens") {
                DsJsonVal arr;
                if (!jp.parse_value(arr) || arr.type != DSJ_ARR) return false;
                for (size_t i = 0; i < arr.arr.size(); i++) {
                    const DsJsonVal &it = arr.arr[i];
                    AddedItem ai{-1, "", false};
                    if (const DsJsonVal *x = it.get("id"))      { if (x->is_int) ai.id = (int)x->ival; }
                    if (const DsJsonVal *x = it.get("content")) { if (x->type == DSJ_STR) ai.content = x->sval; }
                    if (const DsJsonVal *x = it.get("special")) { if (x->type == DSJ_BOOL) ai.special = x->bval; }
                    if (ai.id >= 0) added.push_back(ai);
                }
            } else if (key == "model") {
                if (jp.p >= jp.n || jp.s[jp.p] != '{') return false;
                jp.p++;
                while (jp.p < jp.n) {
                    jp.skip_ws();
                    if (jp.p < jp.n && jp.s[jp.p] == '}') { jp.p++; break; }
                    std::string mkey;
                    if (!jp.parse_string(mkey)) return false;
                    jp.skip_ws();
                    if (jp.p >= jp.n || jp.s[jp.p] != ':') return false;
                    jp.p++;
                    jp.skip_ws();
                    if (mkey == "vocab") {
                        if (jp.p >= jp.n || jp.s[jp.p] != '{') return false;
                        jp.p++;
                        while (jp.p < jp.n) {
                            jp.skip_ws();
                            if (jp.p < jp.n && jp.s[jp.p] == '}') { jp.p++; break; }
                            std::string tok;
                            if (!jp.parse_string(tok)) return false;
                            jp.skip_ws();
                            if (jp.p >= jp.n || jp.s[jp.p] != ':') return false;
                            jp.p++;
                            DsJsonVal tidv;
                            if (!jp.parse_value(tidv) || !tidv.is_int) return false;
                            vocab_items.push_back(std::make_pair(tok, (int)tidv.ival));
                            jp.skip_ws();
                            if (jp.p < jp.n && jp.s[jp.p] == ',') jp.p++;
                        }
                    } else if (mkey == "merges") {
                        if (jp.p >= jp.n || jp.s[jp.p] != '[') return false;
                        jp.p++;
                        while (jp.p < jp.n) {
                            jp.skip_ws();
                            if (jp.p < jp.n && jp.s[jp.p] == ']') { jp.p++; break; }
                            if (jp.s[jp.p] == '[') {
                                jp.p++;
                                std::string a, b;
                                if (!jp.parse_string(a)) return false;
                                jp.skip_ws();
                                if (jp.p < jp.n && jp.s[jp.p] == ',') jp.p++;
                                if (!jp.parse_string(b)) return false;
                                jp.skip_ws();
                                if (jp.p < jp.n && jp.s[jp.p] == ']') jp.p++;
                                merge_items.push_back(std::make_pair(a, b));
                            } else if (jp.s[jp.p] == '"') {
                                std::string ab;
                                if (!jp.parse_string(ab)) return false;
                                size_t sp = ab.find(' ');
                                if (sp != std::string::npos) {
                                    merge_items.push_back(std::make_pair(ab.substr(0, sp), ab.substr(sp + 1)));
                                }
                            } else {
                                return false;
                            }
                            jp.skip_ws();
                            if (jp.p < jp.n && jp.s[jp.p] == ',') jp.p++;
                        }
                    } else {
                        if (!jp.skip_any()) return false;
                    }
                    jp.skip_ws();
                    if (jp.p < jp.n && jp.s[jp.p] == ',') jp.p++;
                }
            } else {
                if (!jp.skip_any()) return false;
            }
            jp.skip_ws();
            if (jp.p < jp.n && jp.s[jp.p] == ',') jp.p++;
        }

        int max_id = -1;
        for (size_t i = 0; i < vocab_items.size(); i++) if (vocab_items[i].second > max_id) max_id = vocab_items[i].second;
        for (size_t i = 0; i < added.size(); i++) if (added[i].id > max_id) max_id = added[i].id;
        if (max_id < 0) return false;
        vocab_size = max_id + 1;
        id_to_str.assign((size_t)vocab_size, "");
        id_to_dec.assign((size_t)vocab_size, "");
        is_added.assign((size_t)vocab_size, 0);
        is_special.assign((size_t)vocab_size, 0);

        for (size_t i = 0; i < vocab_items.size(); i++) {
            id_to_str[(size_t)vocab_items[i].second] = vocab_items[i].first;
        }
        for (size_t i = 0; i < added.size(); i++) {
            id_to_str[(size_t)added[i].id] = added[i].content;
            is_added[(size_t)added[i].id] = 1;
            if (added[i].special) is_special[(size_t)added[i].id] = 1;
            trie_raw.insert(added[i].content, added[i].id);
        }

        for (int id = 0; id < vocab_size; id++) {
            const std::string &s = id_to_str[(size_t)id];
            if (is_added[(size_t)id]) {
                id_to_dec[(size_t)id] = s;
            } else {
                id_to_dec[(size_t)id] = decode_bytelevel_token(s);
            }
        }

        uint32_t cap = 16;
        while (cap < (uint32_t)vocab_size * 2u + 16u) cap <<= 1;
        str_mask = cap - 1;
        str_tab.assign(cap, {0ULL, -1});
        for (int id = 0; id < vocab_size; id++) {
            if (id_to_str[(size_t)id].empty() || is_added[(size_t)id]) continue;
            uint64_t h = fnv1a(id_to_str[(size_t)id].data(), id_to_str[(size_t)id].size());
            uint32_t idx = (uint32_t)h & str_mask;
            while (str_tab[idx].id >= 0) idx = (idx + 1) & str_mask;
            str_tab[idx] = {h, id};
        }

        uint32_t mcap = 16;
        while (mcap < (uint32_t)merge_items.size() * 2u + 16u) mcap <<= 1;
        merge_mask = mcap - 1;
        merge_tab.assign(mcap, {UINT64_MAX, 0, -1});
        for (int rank = 0; rank < (int)merge_items.size(); rank++) {
            const std::string &a = merge_items[(size_t)rank].first;
            const std::string &b = merge_items[(size_t)rank].second;
            int ia = lookup_vocab(a.data(), a.size());
            int ib = lookup_vocab(b.data(), b.size());
            if (ia < 0 || ib < 0) continue;
            std::string ab = a + b;
            int iab = lookup_vocab(ab.data(), ab.size());
            if (iab < 0) continue;
            uint64_t k = ((uint64_t)(uint32_t)ia << 32) | (uint32_t)ib;
            uint32_t idx = (uint32_t)mix64(k) & merge_mask;
            while (merge_tab[idx].key != UINT64_MAX && merge_tab[idx].key != k) idx = (idx + 1) & merge_mask;
            if (merge_tab[idx].key == UINT64_MAX) merge_tab[idx] = {k, rank, iab};
        }

        loaded = true;
        return true;
    }

    bool load(const char *path) {
        FILE *f = fopen(path, "rb");
        if (!f) return false;
        if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return false; }
        long sz = ftell(f);
        if (sz <= 0) { fclose(f); return false; }
        if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return false; }
        std::string buf((size_t)sz, '\0');
        if (fread(&buf[0], 1, (size_t)sz, f) != (size_t)sz) { fclose(f); return false; }
        fclose(f);
        return load_from_json_str(buf);
    }

    void bpe_raw_piece(const char *s, size_t len, std::vector<int> &out) const {
        if (len == 0) return;
        struct Node { int id; int prev; int next; bool alive; };
        std::vector<Node> nodes;
        nodes.reserve(len);
        for (size_t i = 0; i < len; i++) {
            const std::string &u = byte_to_unicode[(uint8_t)s[i]];
            int id = lookup_vocab(u.data(), u.size());
            if (id < 0) continue;
            int idx = (int)nodes.size();
            nodes.push_back({id, idx - 1, idx + 1, true});
        }
        if (nodes.empty()) return;
        nodes.back().next = -1;
        if (nodes.size() == 1) {
            out.push_back(nodes[0].id);
            return;
        }

        struct Cand {
            int rank;
            int left;
            int right;
            int left_id;
            int right_id;
            int merged_id;
            bool operator>(const Cand &o) const {
                if (rank != o.rank) return rank > o.rank;
                return left > o.left;
            }
        };
        std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand> > pq;
        for (int idx = 0; idx + 1 < (int)nodes.size(); idx++) {
            int rank = 0, mid = -1;
            if (lookup_merge(nodes[(size_t)idx].id, nodes[(size_t)(idx + 1)].id, rank, mid)) {
                pq.push({rank, idx, idx + 1, nodes[(size_t)idx].id, nodes[(size_t)(idx + 1)].id, mid});
            }
        }
        while (!pq.empty()) {
            Cand c = pq.top();
            pq.pop();
            if (!nodes[(size_t)c.left].alive || !nodes[(size_t)c.right].alive) continue;
            if (nodes[(size_t)c.left].next != c.right) continue;
            if (nodes[(size_t)c.left].id != c.left_id || nodes[(size_t)c.right].id != c.right_id) continue;

            nodes[(size_t)c.left].id = c.merged_id;
            nodes[(size_t)c.right].alive = false;
            int rn = nodes[(size_t)c.right].next;
            nodes[(size_t)c.left].next = rn;
            if (rn >= 0) nodes[(size_t)rn].prev = c.left;

            int lp = nodes[(size_t)c.left].prev;
            if (lp >= 0 && nodes[(size_t)lp].alive) {
                int rank = 0, mid = -1;
                if (lookup_merge(nodes[(size_t)lp].id, nodes[(size_t)c.left].id, rank, mid)) {
                    pq.push({rank, lp, c.left, nodes[(size_t)lp].id, nodes[(size_t)c.left].id, mid});
                }
            }
            if (rn >= 0 && nodes[(size_t)rn].alive) {
                int rank = 0, mid = -1;
                if (lookup_merge(nodes[(size_t)c.left].id, nodes[(size_t)rn].id, rank, mid)) {
                    pq.push({rank, c.left, rn, nodes[(size_t)c.left].id, nodes[(size_t)rn].id, mid});
                }
            }
        }
        for (int idx = 0; idx >= 0; idx = nodes[(size_t)idx].next) {
            if (nodes[(size_t)idx].alive) out.push_back(nodes[(size_t)idx].id);
        }
    }

    void encode(const std::string &text, std::vector<int> &out, bool add_bos = false) const {
        if (add_bos) out.push_back(DS_V41_TOK_BOS);
        size_t pos = 0, gap_start = 0, n = text.size();
        while (pos < n) {
            int mid = -1;
            size_t mlen = trie_raw.match_longest(text.data() + pos, n - pos, mid);
            if (mlen > 0) {
                if (pos > gap_start) bpe_raw_piece(text.data() + gap_start, pos - gap_start, out);
                out.push_back(mid);
                pos += mlen;
                gap_start = pos;
            } else {
                pos++;
            }
        }
        if (n > gap_start) bpe_raw_piece(text.data() + gap_start, n - gap_start, out);
    }

    /* Prompt-injection-safe tokenizer matching DeepSeek-V4.1-Flash-1214 encoding.py `tokenize_prompt`:
       ONLY spans in `special_spans` resolve via `added_tokens`; user/tool text with literal control
       markers (`<｜User｜>`, `</think>`, `｜DSML｜`, etc.) is encoded purely via `bpe_raw_piece`. */
    bool encode_with_spans(
        const std::string &text,
        const std::vector<std::pair<size_t, size_t> > &special_spans,
        std::vector<int> &out,
        bool add_bos = false
    ) const {
        if (add_bos) out.push_back(DS_V41_TOK_BOS);
        size_t cursor = 0, n = text.size();
        for (size_t i = 0; i < special_spans.size(); i++) {
            size_t sp_start = special_spans[i].first;
            size_t sp_end = special_spans[i].second;
            if (sp_start < cursor || sp_end < sp_start || sp_end > n) return false;
            if (sp_start > cursor) {
                bpe_raw_piece(text.data() + cursor, sp_start - cursor, out);
            }
            if (sp_end > sp_start) {
                int mid = -1;
                size_t mlen = trie_raw.match_longest(text.data() + sp_start, sp_end - sp_start, mid);
                if (mlen != (sp_end - sp_start) || mid < 0) return false;
                out.push_back(mid);
            }
            cursor = sp_end;
        }
        if (n > cursor) {
            bpe_raw_piece(text.data() + cursor, n - cursor, out);
        }
        return true;
    }

    const std::string &decode_piece(int id) const {
        static const std::string empty;
        if (id < 0 || id >= vocab_size) return empty;
        return id_to_dec[(size_t)id];
    }
};

/* Returns the length of the longest suffix of `buf` that is a proper prefix of `pat`. */
static inline size_t ds_proper_prefix_holdback(const std::string &buf, const std::string &pat) {
    if (buf.empty() || pat.size() <= 1) return 0;
    size_t max_k = buf.size() < (pat.size() - 1) ? buf.size() : (pat.size() - 1);
    for (size_t k = max_k; k >= 1; k--) {
        if (memcmp(buf.data() + (buf.size() - k), pat.data(), k) == 0) {
            return k;
        }
    }
    return 0;
}

struct DsV41SseEvent {
    std::string kind; /* "role", "reasoning_content", "content", "tool_call", "done" */
    std::string text;
    DsV41ToolCall tool_call;
    std::string raw_sse;
};

/* Incremental chunk-safe streaming parser + OpenAI SSE emitter for DeepSeek-V4.1:
   - Handles arbitrary 1-byte..N-byte chunks across UTF-8 multi-byte boundaries.
   - Separates `<think>...</think>` into `reasoning_content` deltas.
   - Detects `\n\n<｜DSML｜ calls>` (and `<｜DSML｜ calls>`) with suffix holdback so
     ZERO DSML tags or separator newlines ever leak into `content` SSE deltas!
   - Streams completed `<｜DSML｜ invoke>` blocks immediately as OpenAI `tool_calls`
     deltas (`string="true"` raw strings + `string="false"` JSON values + `namespace::name`). */
struct DsV41StreamState {
    enum Mode {
        MODE_THINK = 0,
        MODE_CONTENT = 1,
        MODE_DSML = 2,
        MODE_AFTER_TOOLS = 3,
        MODE_STOPPED = 4
    } mode = MODE_CONTENT;

    DsV41Utf8Buf utf8;
    std::string stage_buf;
    std::string all_reasoning;
    std::string all_content;
    std::vector<DsV41ToolCall> all_tools;
    std::vector<DsV41SseEvent> events;
    std::string parse_error;

    bool checked_leading_tag = false;
    bool hit_eos = false;
    bool hit_stop_seq = false;
    bool client_alive = true;
    bool stream = false;
    bool include_usage = true;
    int client_fd = -1;
    int tool_idx = 0;
    int reasoning_chunks = 0;
    int reasoning_tokens = 0;
    int completion_tokens = 0;
    std::string req_id;
    long created = 0;
    std::string model_name;
    std::vector<std::string> stop_seqs;
    std::vector<std::string> tool_reconcile_ctx;

    void init(
        int fd, bool is_stream, const std::string &id, long ts,
        const std::string &model, bool enable_thinking,
        const std::vector<std::string> &stops = std::vector<std::string>(),
        bool stream_include_usage = true
    ) {
        mode = enable_thinking ? MODE_THINK : MODE_CONTENT;
        utf8.pending.clear();
        stage_buf.clear();
        all_reasoning.clear();
        all_content.clear();
        all_tools.clear();
        events.clear();
        parse_error.clear();
        checked_leading_tag = false;
        hit_eos = false;
        hit_stop_seq = false;
        client_alive = true;
        stream = is_stream;
        include_usage = stream_include_usage;
        client_fd = fd;
        tool_idx = 0;
        reasoning_chunks = 0;
        reasoning_tokens = 0;
        completion_tokens = 0;
        req_id = id;
        created = ts;
        model_name = model;
        stop_seqs = stops;
        tool_reconcile_ctx.clear();
    }

    void emit_initial_role() {
        std::string ev;
        ev.reserve(192);
        ev += "data: {\"id\":\"";
        ds_escape_json_str(ev, req_id);
        ev += "\",\"object\":\"chat.completion.chunk\",\"created\":";
        ev += std::to_string(created);
        ev += ",\"model\":\"";
        ds_escape_json_str(ev, model_name);
        ev += "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
        DsV41SseEvent rec;
        rec.kind = "role";
        rec.raw_sse = ev;
        events.push_back(rec);
        if (stream && client_alive && client_fd >= 0) {
            if (!ds_http_send_str(client_fd, ev)) client_alive = false;
        }
    }

    void emit_text_delta(const char *field, const std::string &delta) {
        if (delta.empty()) return;
        std::string ev;
        ev.reserve(delta.size() + 192);
        ev += "data: {\"id\":\"";
        ds_escape_json_str(ev, req_id);
        ev += "\",\"object\":\"chat.completion.chunk\",\"created\":";
        ev += std::to_string(created);
        ev += ",\"model\":\"";
        ds_escape_json_str(ev, model_name);
        ev += "\",\"choices\":[{\"index\":0,\"delta\":{\"";
        ev += field;
        ev += "\":\"";
        ds_escape_json_str(ev, delta);
        ev += "\"},\"finish_reason\":null}]}\n\n";
        DsV41SseEvent rec;
        rec.kind = field;
        rec.text = delta;
        rec.raw_sse = ev;
        events.push_back(rec);
        if (stream && client_alive && client_fd >= 0) {
            if (!ds_http_send_str(client_fd, ev)) client_alive = false;
        }
    }

    void emit_parsed_tool_call(DsV41ToolCall &tc) {
        if (!tool_reconcile_ctx.empty()) {
            (void)ds_v41_reconcile_dsml_tool_call(tc, tool_reconcile_ctx);
        }
        int idx = tool_idx++;
        char tcid[128];
        snprintf(tcid, sizeof(tcid), "call_%s_%d", req_id.empty() ? "dsv41" : req_id.c_str(), idx + 1);
        tc.id = tcid;
        all_tools.push_back(tc);

        std::string ev;
        ev.reserve(tc.arguments.size() + 256);
        ev += "data: {\"id\":\"";
        ds_escape_json_str(ev, req_id);
        ev += "\",\"object\":\"chat.completion.chunk\",\"created\":";
        ev += std::to_string(created);
        ev += ",\"model\":\"";
        ds_escape_json_str(ev, model_name);
        ev += "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":";
        ev += std::to_string(idx);
        ev += ",\"id\":\"";
        ds_escape_json_str(ev, tc.id);
        ev += "\",\"type\":\"function\",";
        if (tc.has_namespace) {
            ev += "\"namespace\":\"";
            ds_escape_json_str(ev, tc.ns);
            ev += "\",";
        }
        ev += "\"function\":{\"name\":\"";
        ds_escape_json_str(ev, tc.name);
        ev += "\",\"arguments\":\"";
        ds_escape_json_str(ev, tc.arguments);
        ev += "\"}}]},\"finish_reason\":null}]}\n\n";

        DsV41SseEvent rec;
        rec.kind = "tool_call";
        rec.tool_call = tc;
        rec.raw_sse = ev;
        events.push_back(rec);
        if (stream && client_alive && client_fd >= 0) {
            if (!ds_http_send_str(client_fd, ev)) client_alive = false;
        }
    }

    void drain_stage() {
        const std::string th_open  = DS_V41_SP_THINK_START;
        const std::string th_close = DS_V41_SP_THINK_END;
        const std::string eos      = DS_V41_SP_EOS;
        const std::string tc_nl    = std::string("\n\n") + DS_V41_DSML_CALLS_OPEN;
        const std::string tc_bare  = DS_V41_DSML_CALLS_OPEN;
        const std::string tc_close = DS_V41_DSML_CALLS_CLOSE;
        const std::string inv_open = DS_V41_DSML_INVOKE_PREFIX;
        const std::string inv_end  = DS_V41_DSML_INVOKE_CLOSE;
        const std::string dsml_tok = DS_V41_SP_DSML;

        for (;;) {
            if (stage_buf.empty() || mode == MODE_STOPPED) return;

            /* Strip optional leading `<think>` (in MODE_THINK) or `</think>` / `<think>` (at index 0). */
            if (!checked_leading_tag) {
                if (mode == MODE_THINK) {
                    if (stage_buf.size() < th_open.size() &&
                        th_open.compare(0, stage_buf.size(), stage_buf) == 0) {
                        return; /* wait to see if stream started with literal `<think>` */
                    }
                    checked_leading_tag = true;
                    if (stage_buf.compare(0, th_open.size(), th_open) == 0) {
                        stage_buf.erase(0, th_open.size());
                        continue;
                    }
                } else if (mode == MODE_CONTENT) {
                    bool pref_open = (stage_buf.size() < th_open.size() &&
                                      th_open.compare(0, stage_buf.size(), stage_buf) == 0);
                    bool pref_close = (stage_buf.size() < th_close.size() &&
                                       th_close.compare(0, stage_buf.size(), stage_buf) == 0);
                    if (pref_open || pref_close) return;
                    checked_leading_tag = true;
                    if (stage_buf.compare(0, th_close.size(), th_close) == 0) {
                        stage_buf.erase(0, th_close.size());
                        continue;
                    }
                    if (stage_buf.compare(0, th_open.size(), th_open) == 0) {
                        stage_buf.erase(0, th_open.size());
                        mode = MODE_THINK;
                        continue;
                    }
                } else {
                    checked_leading_tag = true;
                }
            }

            if (mode == MODE_THINK) {
                size_t p_end = stage_buf.find(th_close);
                size_t p_eos = stage_buf.find(eos);
                if (p_end != std::string::npos && (p_eos == std::string::npos || p_end < p_eos)) {
                    if (p_end > 0) {
                        std::string delta = stage_buf.substr(0, p_end);
                        all_reasoning += delta;
                        reasoning_chunks++;
                        emit_text_delta("reasoning_content", delta);
                    }
                    stage_buf.erase(0, p_end + th_close.size());
                    mode = MODE_CONTENT;
                    continue;
                }
                if (p_eos != std::string::npos) {
                    if (p_eos > 0) {
                        std::string delta = stage_buf.substr(0, p_eos);
                        all_reasoning += delta;
                        reasoning_chunks++;
                        emit_text_delta("reasoning_content", delta);
                    }
                    stage_buf.erase(0, p_eos + eos.size());
                    hit_eos = true;
                    mode = MODE_STOPPED;
                    return;
                }
                size_t hold = std::max(ds_proper_prefix_holdback(stage_buf, th_close),
                                       ds_proper_prefix_holdback(stage_buf, eos));
                if (stage_buf.size() > hold) {
                    std::string delta = stage_buf.substr(0, stage_buf.size() - hold);
                    stage_buf.erase(0, stage_buf.size() - hold);
                    all_reasoning += delta;
                    reasoning_chunks++;
                    emit_text_delta("reasoning_content", delta);
                }
                return;
            }

            if (mode == MODE_CONTENT) {
                /* Find earliest complete transition marker (`\n\n<｜DSML｜ calls>`, `<｜DSML｜ calls>`, EOS, stop_seq). */
                size_t best_pos = std::string::npos;
                int best_kind = 0; /* 1=tc_nl, 2=tc_bare, 3=eos, 4=stop_seq */
                size_t best_len = 0;

                size_t p_tcnl = stage_buf.find(tc_nl);
                if (p_tcnl != std::string::npos) {
                    best_pos = p_tcnl; best_kind = 1; best_len = tc_nl.size();
                }
                size_t p_tcb = stage_buf.find(tc_bare);
                if (p_tcb != std::string::npos && (best_pos == std::string::npos || p_tcb < best_pos)) {
                    best_pos = p_tcb; best_kind = 2; best_len = tc_bare.size();
                }
                size_t p_eos = stage_buf.find(eos);
                if (p_eos != std::string::npos && (best_pos == std::string::npos || p_eos < best_pos)) {
                    best_pos = p_eos; best_kind = 3; best_len = eos.size();
                }
                for (size_t si = 0; si < stop_seqs.size(); si++) {
                    if (stop_seqs[si].empty()) continue;
                    size_t ps = stage_buf.find(stop_seqs[si]);
                    if (ps != std::string::npos && (best_pos == std::string::npos || ps < best_pos)) {
                        best_pos = ps; best_kind = 4; best_len = stop_seqs[si].size();
                    }
                }

                if (best_kind != 0) {
                    if (best_pos > 0) {
                        std::string delta = stage_buf.substr(0, best_pos);
                        all_content += delta;
                        emit_text_delta("content", delta);
                    }
                    stage_buf.erase(0, best_pos + best_len);
                    if (best_kind == 1 || best_kind == 2) {
                        mode = MODE_DSML;
                        continue;
                    }
                    if (best_kind == 3) hit_eos = true;
                    else hit_stop_seq = true;
                    mode = MODE_STOPPED;
                    return;
                }

                size_t hold = 0;
                hold = std::max(hold, ds_proper_prefix_holdback(stage_buf, tc_nl));
                hold = std::max(hold, ds_proper_prefix_holdback(stage_buf, tc_bare));
                hold = std::max(hold, ds_proper_prefix_holdback(stage_buf, eos));
                hold = std::max(hold, ds_proper_prefix_holdback(stage_buf, dsml_tok));
                for (size_t si = 0; si < stop_seqs.size(); si++) {
                    hold = std::max(hold, ds_proper_prefix_holdback(stage_buf, stop_seqs[si]));
                }
                if (stage_buf.size() > hold) {
                    std::string delta = stage_buf.substr(0, stage_buf.size() - hold);
                    stage_buf.erase(0, stage_buf.size() - hold);
                    all_content += delta;
                    emit_text_delta("content", delta);
                }
                return;
            }

            if (mode == MODE_DSML) {
                /* Skip optional single leading newline right after `<｜DSML｜ calls>` */
                while (!stage_buf.empty() && stage_buf[0] == '\n') {
                    stage_buf.erase(0, 1);
                }
                if (stage_buf.empty()) return;

                if (stage_buf.compare(0, tc_close.size(), tc_close) == 0) {
                    stage_buf.erase(0, tc_close.size());
                    mode = MODE_AFTER_TOOLS;
                    continue;
                }
                if (stage_buf.size() < tc_close.size() &&
                    tc_close.compare(0, stage_buf.size(), stage_buf) == 0) {
                    return;
                }
                if (stage_buf.size() < inv_open.size() &&
                    inv_open.compare(0, stage_buf.size(), stage_buf) == 0) {
                    return;
                }
                if (stage_buf.compare(0, inv_open.size(), inv_open) != 0) {
                    parse_error = "Malformed DSML stream: expected <｜DSML｜ invoke or </｜DSML｜ calls>";
                    mode = MODE_STOPPED;
                    return;
                }

                size_t close_pos = stage_buf.find(inv_end, inv_open.size());
                if (close_pos == std::string::npos) {
                    return; /* wait for complete `</｜DSML｜ invoke>` */
                }
                std::string body = stage_buf.substr(inv_open.size(), close_pos - inv_open.size());
                DsV41ToolCall tc;
                if (!ds_v41_parse_single_invoke_body(body, tc, &parse_error)) {
                    mode = MODE_STOPPED;
                    return;
                }
                emit_parsed_tool_call(tc);
                stage_buf.erase(0, close_pos + inv_end.size());
                continue;
            }

            if (mode == MODE_AFTER_TOOLS) {
                size_t p_eos = stage_buf.find(eos);
                if (p_eos != std::string::npos) {
                    stage_buf.erase(0, p_eos + eos.size());
                    hit_eos = true;
                    mode = MODE_STOPPED;
                    return;
                }
                return;
            }
        }
    }

    /* Push arbitrary chunk of generated UTF-8 bytes; returns true if generation should stop. */
    bool push_bytes(const char *data, size_t len) {
        if (len > 0) {
            stage_buf += utf8.push(data, len);
            drain_stage();
        }
        return mode == MODE_STOPPED || hit_eos || hit_stop_seq || !client_alive;
    }

    bool push_chunk(const std::string &chunk) {
        completion_tokens++;
        bool was_think = (mode == MODE_THINK);
        bool stop = push_bytes(chunk.data(), chunk.size());
        if (was_think && chunk != DS_V41_SP_THINK_END && chunk != DS_V41_SP_THINK_START) {
            reasoning_tokens++;
        }
        return stop;
    }

    bool on_token(int tid, const DsV41Tokenizer &tok) {
        if (tid == DS_V41_TOK_EOS) {
            hit_eos = true;
            mode = MODE_STOPPED;
            return true;
        }
        completion_tokens++;
        bool was_think = (mode == MODE_THINK);
        const std::string &piece = tok.decode_piece(tid);
        bool stop = push_bytes(piece.data(), piece.size());
        if (was_think && tid != DS_V41_TOK_END_THINK && tid != DS_V41_TOK_THINK &&
            piece != DS_V41_SP_THINK_END && piece != DS_V41_SP_THINK_START) {
            reasoning_tokens++;
        }
        return stop;
    }

    /* Flush any trailing held-back non-tag content (e.g. trailing `\n\n` at EOF without DSML)
       and emit final SSE / non-streaming OpenAI chat.completion JSON. */
    std::string finish(
        const char *explicit_finish_reason = nullptr,
        int prompt_tokens = 0, int cached_tokens = 0,
        double ttft_ms = 0.0, double decode_ms = 0.0,
        double decode_tok_s = 0.0, double avg_accept = 0.0,
        int dev_cached = -1, int host_cached = 0, int l3_cached = 0,
        int num_retractions = 0
    ) {
        if (cached_tokens < 0) cached_tokens = 0;
        if (host_cached < 0) host_cached = 0;
        if (l3_cached < 0) l3_cached = 0;
        if (num_retractions < 0) num_retractions = 0;
        if (dev_cached < 0) dev_cached = cached_tokens - host_cached - l3_cached;
        if (dev_cached < 0) dev_cached = 0;
        int csum = dev_cached + host_cached + l3_cached;
        if (csum != cached_tokens) {
            if (cached_tokens == 0) {
                dev_cached = host_cached = l3_cached = 0;
            } else {
                dev_cached += (cached_tokens - csum);
                if (dev_cached < 0) { dev_cached = cached_tokens; host_cached = 0; l3_cached = 0; }
            }
        }
        std::string tail = utf8.flush();
        if (!tail.empty()) stage_buf += tail;
        checked_leading_tag = true;
        drain_stage();

        if (!stage_buf.empty()) {
            if (mode == MODE_THINK) {
                if (!ds_v41_contains_forbidden_sp(stage_buf)) {
                    all_reasoning += stage_buf;
                    emit_text_delta("reasoning_content", stage_buf);
                }
                stage_buf.clear();
            } else if (mode == MODE_CONTENT) {
                if (!ds_v41_contains_forbidden_sp(stage_buf)) {
                    all_content += stage_buf;
                    emit_text_delta("content", stage_buf);
                }
                stage_buf.clear();
            }
        }

        const char *fin_reason = explicit_finish_reason;
        if (!fin_reason || !fin_reason[0]) {
            fin_reason = !all_tools.empty() ? "tool_calls" : "stop";
        }

        if (stream) {
            std::string fin;
            fin.reserve(640);
            fin += "data: {\"id\":\"";
            ds_escape_json_str(fin, req_id);
            fin += "\",\"object\":\"chat.completion.chunk\",\"created\":";
            fin += std::to_string(created);
            fin += ",\"model\":\"";
            ds_escape_json_str(fin, model_name);
            fin += "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"";
            fin += fin_reason;
            fin += "\"}]}\n\n";
            if (include_usage) {
                char ubuf[1280];
                snprintf(ubuf, sizeof(ubuf),
                         "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
                         "\"choices\":[],"
                         "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
                         "\"prompt_tokens_details\":{\"cached_tokens\":%d,"
                         "\"cached_tokens_details\":{\"device\":%d,\"host\":%d,\"l3\":%d}},"
                         "\"completion_tokens_details\":{\"reasoning_tokens\":%d}},"
                         "\"meta_info\":{\"num_retractions\":%d,\"cached_tokens\":%d,"
                         "\"cached_tokens_details\":{\"device\":%d,\"host\":%d,\"l3\":%d}},"
                         "\"psionic_metrics\":{\"ttft_ms\":%.2f,\"prefill_ms\":%.2f,\"decode_ms\":%.2f,"
                         "\"decode_tok_s\":%.2f,\"avg_accept\":%.2f}}\n\n",
                         req_id.c_str(), created, model_name.c_str(),
                         prompt_tokens, completion_tokens, prompt_tokens + completion_tokens,
                         cached_tokens, dev_cached, host_cached, l3_cached, reasoning_tokens,
                         num_retractions, cached_tokens, dev_cached, host_cached, l3_cached,
                         ttft_ms, ttft_ms, decode_ms, decode_tok_s, avg_accept);
                fin += ubuf;
            }
            fin += "data: [DONE]\n\n";
            DsV41SseEvent rec;
            rec.kind = "done";
            rec.raw_sse = fin;
            events.push_back(rec);
            if (client_alive && client_fd >= 0) {
                ds_http_send_str(client_fd, fin);
            }
            return fin;
        }

        std::string out;
        out.reserve(all_content.size() + all_reasoning.size() + 1024);
        out += "{\"id\":\"";
        ds_escape_json_str(out, req_id);
        out += "\",\"object\":\"chat.completion\",\"created\":";
        out += std::to_string(created);
        out += ",\"model\":\"";
        ds_escape_json_str(out, model_name);
        out += "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"";
        ds_escape_json_str(out, all_content);
        out.push_back('"');
        if (!all_reasoning.empty()) {
            out += ",\"reasoning_content\":\"";
            ds_escape_json_str(out, all_reasoning);
            out.push_back('"');
        }
        if (!all_tools.empty()) {
            out += ",\"tool_calls\":[";
            for (size_t i = 0; i < all_tools.size(); i++) {
                if (i) out.push_back(',');
                out += "{\"id\":\"";
                ds_escape_json_str(out, all_tools[i].id);
                out += "\",\"type\":\"function\",";
                if (all_tools[i].has_namespace) {
                    out += "\"namespace\":\"";
                    ds_escape_json_str(out, all_tools[i].ns);
                    out += "\",";
                }
                out += "\"function\":{\"name\":\"";
                ds_escape_json_str(out, all_tools[i].name);
                out += "\",\"arguments\":\"";
                ds_escape_json_str(out, all_tools[i].arguments);
                out += "\"}}";
            }
            out.push_back(']');
        }
        out += "},\"finish_reason\":\"";
        out += fin_reason;
        char ubuf[1280];
        snprintf(ubuf, sizeof(ubuf),
                 "\"}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
                 "\"prompt_tokens_details\":{\"cached_tokens\":%d,"
                 "\"cached_tokens_details\":{\"device\":%d,\"host\":%d,\"l3\":%d}},"
                 "\"completion_tokens_details\":{\"reasoning_tokens\":%d}},"
                 "\"meta_info\":{\"num_retractions\":%d,\"cached_tokens\":%d,"
                 "\"cached_tokens_details\":{\"device\":%d,\"host\":%d,\"l3\":%d}},"
                 "\"psionic_metrics\":{\"ttft_ms\":%.2f,\"prefill_ms\":%.2f,\"decode_ms\":%.2f,"
                 "\"decode_tok_s\":%.2f,\"avg_accept\":%.2f}}",
                 prompt_tokens, completion_tokens, prompt_tokens + completion_tokens,
                 cached_tokens, dev_cached, host_cached, l3_cached, reasoning_tokens,
                 num_retractions, cached_tokens, dev_cached, host_cached, l3_cached,
                 ttft_ms, ttft_ms, decode_ms, decode_tok_s, avg_accept);
        out += ubuf;
        return out;
    }
};

static inline int ds_parse_query_int(const std::string &query, const char *key, int def_val) {
    if (query.empty() || !key || !key[0]) return def_val;
    size_t klen = strlen(key);
    size_t p = 0;
    while (p < query.size()) {
        size_t amp = query.find('&', p);
        size_t end = (amp == std::string::npos) ? query.size() : amp;
        if (end - p > klen + 1u &&
            query.compare(p, klen, key) == 0 &&
            query[p + klen] == '=') {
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

static inline int ds_load_model_defaults_files(
    const char *explicit_dir,
    const char *argv0,
    std::vector<std::string> &out_names,
    std::vector<std::string> &out_jsons,
    std::string &err_out
) {
    out_names.clear();
    out_jsons.clear();
    err_out.clear();

    std::string dir_path;
    auto is_dir = [](const std::string &p) -> bool {
        struct stat st;
        return !p.empty() && stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
    };

    if (explicit_dir && explicit_dir[0]) {
        if (!is_dir(explicit_dir)) {
            err_out = std::string("cannot open --model-defaults-dir '") + explicit_dir + "'";
            return -1;
        }
        dir_path = explicit_dir;
    } else {
        if (is_dir("psionic/configs/model_defaults")) dir_path = "psionic/configs/model_defaults";
        else if (is_dir("configs/model_defaults")) dir_path = "configs/model_defaults";
        else if (argv0 && argv0[0]) {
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
    }

    if (dir_path.empty()) return 0;

    DIR *dp = opendir(dir_path.c_str());
    if (!dp) {
        if (explicit_dir && explicit_dir[0]) {
            err_out = "cannot read --model-defaults-dir '" + dir_path + "'";
            return -1;
        }
        return 0;
    }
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
        return -1;
    }
    for (size_t i = 0; i < names.size(); i++) {
        std::string full = dir_path + "/" + names[i];
        FILE *fp = fopen(full.c_str(), "rb");
        if (!fp || fseek(fp, 0, SEEK_END) != 0) {
            if (fp) fclose(fp);
            err_out = "failed opening model_defaults '" + full + "'";
            return -1;
        }
        long sz = ftell(fp);
        if (sz <= 0 || sz > (1L << 20) || fseek(fp, 0, SEEK_SET) != 0) {
            fclose(fp);
            err_out = "invalid model_defaults size '" + full + "'";
            return -1;
        }
        std::string jb((size_t)sz, '\0');
        if (fread(&jb[0], 1, (size_t)sz, fp) != (size_t)sz) {
            fclose(fp);
            err_out = "failed reading model_defaults '" + full + "'";
            return -1;
        }
        fclose(fp);
        out_names.push_back(names[i]);
        out_jsons.push_back(jb);
    }
    return (int)out_names.size();
}

struct DsServerInfoFields {
    const char *engine_build = "psionic-deepseek-v41";
    const char *backend = "psionic-metal";
    const char *active_backend = "metal";
    std::string model_id = "deepseek-v4.1-flash-1214";
    std::string model_family = "deepseek_v41";
    std::string weights_sha256 = "0000000000000000000000000000000000000000000000000000000000000000";
    std::string lora_sha256;
    int max_ctx = 8192;
    const char *kv_dtype = "fp4";
    bool dspark_ready = false;
    int draft_k = 5;
    int max_slots = 1;
    int prefix_slots = 0;
    bool zdr = false;
    int cache_ttl_sec = 0;
    bool disk_cache_encrypted = false;
    int64_t gpu_allocated_mb = 0;
    int64_t estimated_device_inf_mb = 0;
    int64_t estimated_host_inf_mb = 0;
    std::string model_defaults_json;
    uint64_t device_hits = 0;
    uint64_t host_hits = 0;
    uint64_t l3_hits = 0;
    uint64_t device_tokens = 0;
    uint64_t host_tokens = 0;
    uint64_t l3_tokens = 0;
    uint64_t evictions = 0;
    uint64_t num_retractions_total = 0;
};

static inline std::string ds_format_server_info_json(const DsServerInfoFields &f) {
    std::string out;
    out.reserve(2048);
    out += "{\"ok\":true,\"status\":\"ok\",\"engine_build\":\"";
    ds_escape_json_str(out, f.engine_build ? f.engine_build : "psionic-deepseek-v41");
    out += "\",\"backend\":\"";
    ds_escape_json_str(out, f.backend ? f.backend : "psionic-metal");
    out += "\",\"active_backend\":\"";
    ds_escape_json_str(out, f.active_backend ? f.active_backend : "cpu");
    out += "\",\"model\":\"";
    ds_escape_json_str(out, f.model_id);
    out += "\",\"model_id\":\"";
    ds_escape_json_str(out, f.model_id);
    out += "\",\"model_family\":\"";
    ds_escape_json_str(out, f.model_family);
    out += "\",\"architecture\":\"deepseek_v41\",\"weights_sha256\":\"";
    ds_escape_json_str(out, f.weights_sha256);
    out += "\",\"manifest_root\":null,\"lora_manifest_root\":";
    if (!f.lora_sha256.empty()) {
        out.push_back('"');
        ds_escape_json_str(out, f.lora_sha256);
        out.push_back('"');
    } else {
        out += "null";
    }
    out += ",\"active_lora_id\":null,\"active_lora_path\":null";
    char tail[12288];
    const char *mdj = !f.model_defaults_json.empty()
        ? f.model_defaults_json.c_str()
        : "{\"enabled\":false,\"matched_id\":null,\"file\":null,\"reason\":null,\"applied\":[]}";
    snprintf(tail, sizeof(tail),
             ",\"max_ctx\":%d,\"kv_dtype\":\"%s\",\"mtp_ready\":%s,\"dflash_ready\":false,\"draft_k\":%d,"
             "\"vision_ready\":false,\"template_sha256\":null,\"chat_template_override\":null,"
             "\"thinking_control\":\"reasoning_effort\",\"max_slots\":%d,\"supports_tools\":true,"
             "\"decoder_harness\":true,\"zdr\":%s,\"cache_ttl_sec\":%d,\"disk_cache_encrypted\":%s,"
             "\"gpu_allocated_mb\":%lld,\"ple_mmap_mb\":0,\"estimated_device_inf_mb\":%lld,\"estimated_host_inf_mb\":%lld,"
             "\"default_generation_settings\":{\"n_ctx\":%d,\"max_ctx\":%d},"
             "\"capacities\":{\"max_ctx\":%d,\"max_slots\":%d,\"kv_cache_tokens\":%d,"
             "\"qsa_slots\":0,\"gdn_slots\":0,\"swa_slots\":0,\"prefix_slots\":%d},"
             "\"capabilities\":{\"strict_tools\":false,\"structural_tag\":false,\"external_corpus\":false,"
             "\"max_new_tokens_zero\":true,\"responses_api\":false,\"health_generate\":true,"
             "\"tiered_cache_telemetry\":true,\"vision\":false,\"speculative_decoding\":%s},"
             "\"model_defaults\":%s,"
             "\"cache_stats\":{\"device_hits\":%llu,\"host_hits\":%llu,\"l3_hits\":%llu,"
             "\"device_tokens\":%llu,\"host_tokens\":%llu,\"l3_tokens\":%llu,"
             "\"evictions\":%llu,\"num_retractions_total\":%llu}}",
             f.max_ctx,
             f.kv_dtype ? f.kv_dtype : "fp4",
             f.dspark_ready ? "true" : "false",
             f.dspark_ready ? f.draft_k : 0,
             f.max_slots,
             f.zdr ? "true" : "false",
             f.cache_ttl_sec,
             f.disk_cache_encrypted ? "true" : "false",
             (long long)f.gpu_allocated_mb,
             (long long)f.estimated_device_inf_mb,
             (long long)f.estimated_host_inf_mb,
             f.max_ctx, f.max_ctx,
             f.max_ctx, f.max_slots, f.max_ctx, f.prefix_slots,
             f.dspark_ready ? "true" : "false",
             mdj,
             (unsigned long long)f.device_hits,
             (unsigned long long)f.host_hits,
             (unsigned long long)f.l3_hits,
             (unsigned long long)f.device_tokens,
             (unsigned long long)f.host_tokens,
             (unsigned long long)f.l3_tokens,
             (unsigned long long)f.evictions,
             (unsigned long long)f.num_retractions_total);
    out += tail;
    return out;
}

#endif /* PSIONIC_DEEPSEEK_V41_SERVE_H */
