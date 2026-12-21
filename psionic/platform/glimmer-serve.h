/* Firm reason: 5 (zero-dependency C++17 ATEM Jinja prompt renderer, streaming ATEM tool/channel
   parser, and OpenAI-compatible HTTP/SSE server for Meta Muse Glimmer 1.5 + DFlash-2 on Apple Metal) */
#ifndef PSIONIC_GLIMMER_SERVE_H
#define PSIONIC_GLIMMER_SERVE_H

#include "glimmer-metal.h"
#include "glimmer-qz-pg15a.h"
#include "parent-watch.h"
#define PSIONIC_SERVE_RESIDENCY_ONLY 1
#include "psionic-serve-security.h"
#if defined(__has_include)
#if __has_include("glimmer-config-gen.h")
#define GL_HAS_COAX_CONFIG 1
extern "C" {
#include "glimmer-config-gen.h"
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
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

/* ---- Muse Glimmer 1.5 (`inkling2` / `o200k`) Special Token IDs ------------ */
#define GL_TOK_BOS       200000u /* <|begin_of_text|> */
#define GL_TOK_EOS       200001u /* <|end_of_text|> */
#define GL_TOK_EOM       200007u /* <|eom|> */
#define GL_TOK_EOT       200008u /* <|eot|> */
#define GL_TOK_PAD       200018u /* <|finetune_right_pad|> */
#define GL_TOK_START     200022u /* <|start|> */
#define GL_TOK_MESSAGE   200023u /* <|message|> */
#define GL_TOK_IMG_START 200080u /* <|image_start|> */
#define GL_TOK_IMG_END   200081u /* <|image_end|> */
#define GL_TOK_VID_START 200082u /* <|vid_start|> */
#define GL_TOK_VID_END   200083u /* <|vid_end|> */
#define GL_TOK_VID_SEP   200087u /* <|vid_frame_separator|> */
#define GL_TOK_IMAGE     200090u /* <|image|> */
#define GL_TOK_VIDEO     200091u /* <|video|> */
#define GL_TOK_PATCH     200092u /* <|patch|> */
#define GL_TOK_MASK      201818u /* DFlash-2 mask token */

static volatile sig_atomic_t g_gl_stop = 0;
static void gl_on_signal(int sig) { (void)sig; g_gl_stop = 1; }
static void gl_on_parent_exit(int64_t pid, void *ctx) { (void)pid; (void)ctx; g_gl_stop = 1; }

static double gl_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

/* ---- Minimal Zero-Dependency JSON Parser & Escaper ----------------------- */
enum GlJType { GLJ_NULL = 0, GLJ_BOOL, GLJ_NUM, GLJ_STR, GLJ_ARR, GLJ_OBJ };

struct GlJVal {
    GlJType type = GLJ_NULL;
    bool bval = false;
    double nval = 0.0;
    std::string sval;
    std::vector<GlJVal> arr;
    std::vector<std::pair<std::string, GlJVal>> obj;
    std::string raw_slice;

    const GlJVal *get(const char *key) const {
        if (type != GLJ_OBJ) return nullptr;
        for (const auto &kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    std::string str_or(const char *key, const std::string &def_val) const {
        const GlJVal *v = get(key);
        return (v && v->type == GLJ_STR) ? v->sval : def_val;
    }

    int64_t int_or(const char *key, int64_t def_val) const {
        const GlJVal *v = get(key);
        return (v && v->type == GLJ_NUM) ? (int64_t)v->nval : def_val;
    }
};

static void glj_append_utf8(std::string &out, uint32_t cp) {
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

static int glj_hex(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

struct GlJParser {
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
                            int h = glj_hex(s[p++]);
                            if (h < 0) return false;
                            cp = (cp << 4) | (uint32_t)h;
                        }
                        if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= n && s[p] == '\\' && s[p + 1] == 'u') {
                            uint32_t lo = 0;
                            bool ok = true;
                            for (int i = 0; i < 4; i++) {
                                int h = glj_hex(s[p + 2 + i]);
                                if (h < 0) { ok = false; break; }
                                lo = (lo << 4) | (uint32_t)h;
                            }
                            if (ok && lo >= 0xDC00 && lo <= 0xDFFF) {
                                p += 6;
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                        }
                        glj_append_utf8(out, cp);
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

    bool parse_value(GlJVal &v, int depth = 0) {
        if (depth > 64) return false;
        skip_ws();
        if (p >= n) return false;
        size_t start = p;
        char c = s[p];
        if (c == '"') {
            v.type = GLJ_STR;
            if (!parse_string(v.sval)) return false;
            v.raw_slice.assign(s + start, p - start);
            return true;
        }
        if (c == '{') {
            v.type = GLJ_OBJ;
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
                GlJVal val;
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
            v.type = GLJ_ARR;
            p++;
            skip_ws();
            if (p < n && s[p] == ']') {
                p++;
                v.raw_slice.assign(s + start, p - start);
                return true;
            }
            while (p < n) {
                GlJVal elem;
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
            v.type = GLJ_BOOL; v.bval = true; p += 4;
            v.raw_slice.assign(s + start, p - start);
            return true;
        }
        if (c == 'f' && p + 5 <= n && memcmp(s + p, "false", 5) == 0) {
            v.type = GLJ_BOOL; v.bval = false; p += 5;
            v.raw_slice.assign(s + start, p - start);
            return true;
        }
        if (c == 'n' && p + 4 <= n && memcmp(s + p, "null", 4) == 0) {
            v.type = GLJ_NULL; p += 4;
            v.raw_slice.assign(s + start, p - start);
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            char *ep = nullptr;
            v.type = GLJ_NUM;
            v.nval = strtod(s + p, &ep);
            if (!ep || ep == s + p) return false;
            p = (size_t)(ep - s);
            v.raw_slice.assign(s + start, p - start);
            return true;
        }
        return false;
    }
};

static void glj_escape(std::string &out, const std::string &in) {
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

static std::string glj_quote(const std::string &in) {
    std::string out;
    out.reserve(in.size() + 4);
    out.push_back('"');
    glj_escape(out, in);
    out.push_back('"');
    return out;
}

/* ---- Streaming UTF-8 Assembler ------------------------------------------- */
struct GlUtf8Stream {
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

/* ---- Tokenizer C++ Wrappers ---------------------------------------------- */
static void gl_append_tokens(const GlMetalEngine *eng, const std::string &text, std::vector<uint32_t> &out) {
    if (text.empty()) return;
    size_t cap = text.size() + 64;
    std::vector<uint32_t> tmp(cap);
    int64_t n = gl_metal_tokenize(eng, text.data(), text.size(), tmp.data(), (int64_t)cap);
    if (n > 0) {
        out.insert(out.end(), tmp.begin(), tmp.begin() + (ptrdiff_t)n);
    }
}

static std::string gl_decode_piece(const GlMetalEngine *eng, uint32_t tid) {
    char buf[512];
    size_t n = gl_metal_decode_token(eng, tid, buf, sizeof(buf));
    return std::string(buf, n);
}

/* ---- Muse Glimmer 1.5 ATEM Jinja Prompt Renderer & Schema Map ------------ */
enum GlParamTypeBits : uint32_t {
    GL_PT_UNKNOWN = 0,
    GL_PT_STR     = 1u << 0,
    GL_PT_BOOL    = 1u << 1,
    GL_PT_INT     = 1u << 2,
    GL_PT_NUM     = 1u << 3,
    GL_PT_ARR     = 1u << 4,
    GL_PT_OBJ     = 1u << 5,
    GL_PT_NULL    = 1u << 6
};

using GlToolSchemaMap = std::unordered_map<std::string, std::unordered_map<std::string, uint32_t>>;

static uint32_t gl_schema_type_bits(const GlJVal *prop) {
    if (!prop || prop->type != GLJ_OBJ) return GL_PT_UNKNOWN;
    uint32_t bits = 0;
    auto add_name = [&](const std::string &tn) {
        if (tn == "string") bits |= GL_PT_STR;
        else if (tn == "boolean") bits |= GL_PT_BOOL;
        else if (tn == "integer") bits |= GL_PT_INT;
        else if (tn == "number") bits |= GL_PT_NUM;
        else if (tn == "array") bits |= GL_PT_ARR;
        else if (tn == "object") bits |= GL_PT_OBJ;
        else if (tn == "null") bits |= GL_PT_NULL;
    };
    if (const GlJVal *tv = prop->get("type")) {
        if (tv->type == GLJ_STR) add_name(tv->sval);
        else if (tv->type == GLJ_ARR) {
            for (const auto &el : tv->arr) if (el.type == GLJ_STR) add_name(el.sval);
        }
    }
    for (const char *uk : {"anyOf", "oneOf"}) {
        if (const GlJVal *uv = prop->get(uk)) {
            if (uv->type == GLJ_ARR) {
                for (const auto &sub : uv->arr) bits |= gl_schema_type_bits(&sub);
            }
        }
    }
    if (bits == 0 && prop->get("properties")) bits |= GL_PT_OBJ;
    if (bits == 0 && prop->get("items")) bits |= GL_PT_ARR;
    return bits;
}

static void gl_replace_all(std::string &s, const char *from, const char *to) {
    size_t fl = strlen(from), tl = strlen(to);
    if (fl == 0) return;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, fl, to);
        pos += tl;
    }
}

/* Exact `esc(value)` from `chat_template.jinja` */
static std::string gl_esc(std::string s) {
    gl_replace_all(s, "<|", "< |");
    gl_replace_all(s, "<image>", "< image>");
    gl_replace_all(s, "<video>", "< video>");
    return s;
}

static std::string gl_esc_header(std::string s) {
    s = gl_esc(std::move(s));
    for (char &c : s) {
        if (c == '\r' || c == '\n') c = ' ';
    }
    return s;
}

static std::string gl_esc_attr(std::string s) {
    s = gl_esc_header(std::move(s));
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '&':  out += "&amp;"; break;
            case '"':  out += "&quot;"; break;
            case '\'': out += "&#39;"; break;
            case '<':  out += "&lt;"; break;
            case '>':  out += "&gt;"; break;
            default:   out.push_back(c); break;
        }
    }
    return out;
}

static std::string gl_unesc_attr(const std::string &s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        if (s[i] == '&') {
            if (s.compare(i, 6, "&quot;") == 0) { out.push_back('"'); i += 6; continue; }
            if (s.compare(i, 5, "&#39;") == 0)  { out.push_back('\''); i += 5; continue; }
            if (s.compare(i, 4, "&lt;") == 0)   { out.push_back('<'); i += 4; continue; }
            if (s.compare(i, 4, "&gt;") == 0)   { out.push_back('>'); i += 4; continue; }
            if (s.compare(i, 5, "&amp;") == 0)  { out.push_back('&'); i += 5; continue; }
        }
        out.push_back(s[i++]);
    }
    return out;
}

static std::string gl_trim(const std::string &s) {
    size_t a = 0, b = s.size();
    while (a < b && (unsigned char)s[a] <= ' ') a++;
    while (b > a && (unsigned char)s[b - 1] <= ' ') b--;
    return s.substr(a, b - a);
}

static std::string gl_render_content(const GlJVal *content) {
    if (!content || content->type == GLJ_NULL) return "";
    if (content->type == GLJ_STR) return gl_esc(content->sval);
    if (content->type == GLJ_ARR) {
        std::string out;
        for (const auto &part : content->arr) {
            const GlJVal *pt = part.get("type");
            if (!pt || pt->type != GLJ_STR) continue;
            if (pt->sval == "text" || pt->sval == "input_text" || pt->sval == "output_text") {
                const GlJVal *tx = part.get("text");
                if (tx && tx->type == GLJ_STR) out += gl_esc(tx->sval);
            }
        }
        return out;
    }
    return gl_esc(content->raw_slice);
}

static int gl_map_effort_strength(const std::string &effort) {
    int code = 2; /* high -> 256 */
    if (effort == "low" || effort == "none" || effort == "off" || effort == "minimal") code = 0;
    else if (effort == "medium") code = 1;
    else if (effort == "high") code = 2;
    else if (effort == "xhigh" || effort == "max") code = 3;
#ifdef GL_HAS_COAX_CONFIG
    int64_t s = gl_reasoning_strength((int64_t)code);
    if (s > 0) return (int)s;
#endif
    static const int kStrengths[4] = { 8, 32, 256, 512 };
    return kStrengths[code];
}

static void gl_record_tool_schema(const std::string &name, const GlJVal *params, GlToolSchemaMap &schemas) {
    if (!params || params->type != GLJ_OBJ) return;
    const GlJVal *props = params->get("properties");
    if (!props || props->type != GLJ_OBJ) return;
    auto &pmap = schemas[name];
    for (const auto &kv : props->obj) {
        pmap[kv.first] = gl_schema_type_bits(&kv.second);
    }
}

static std::string gl_fn_line(const std::string &name, const GlJVal &fn, bool deferred, GlToolSchemaMap &schemas) {
    std::string desc;
    if (const GlJVal *dv = fn.get("description")) {
        if (dv->type == GLJ_STR) desc = dv->sval;
    }
    const GlJVal *pv = fn.get("parameters");
    gl_record_tool_schema(name, pv, schemas);
    if (deferred) {
        std::string ddesc = (desc.empty() ? std::string() : (desc + " ")) + "[deferred: use tool_search to load full schema]";
        return "\n{\"name\": " + gl_esc(glj_quote(name)) + ", \"description\": " + gl_esc(glj_quote(ddesc)) + ", \"defer_loading\": true}";
    }
    std::string p_json;
    if (!pv || pv->type != GLJ_OBJ || pv->obj.empty()) {
        p_json = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    } else if (pv->get("additionalProperties") == nullptr && !pv->raw_slice.empty() && pv->raw_slice.back() == '}') {
        p_json = pv->raw_slice.substr(0, pv->raw_slice.size() - 1) + ", \"additionalProperties\": false}";
    } else {
        p_json = pv->raw_slice.empty() ? "{}" : pv->raw_slice;
    }
    return "\n{\"name\": " + gl_esc(glj_quote(name)) + ", \"description\": " + gl_esc(glj_quote(desc)) + ", \"parameters\": " + gl_esc(p_json) + "}";
}

static std::string gl_render_tool_defs(const GlJVal *tools, GlToolSchemaMap &schemas) {
    std::string out;
    out += "In this environment you have access to a set of tools you can use to answer the user's question.\n\n";
    out += "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n";
    out += "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n";
    out += "Here are the functions available in JSONSchema format:\n";

    std::string meta, fns;
    bool loose = false;
    if (tools && tools->type == GLJ_ARR) {
        for (const auto &tool : tools->arr) {
            const GlJVal *tt = tool.get("type");
            if (tt && tt->type == GLJ_STR && tt->sval == "namespace") {
                const GlJVal *tnm = tool.get("name");
                std::string ns_name = (tnm && tnm->type == GLJ_STR) ? tnm->sval : "";
                std::string ns_desc;
                if (const GlJVal *nd = tool.get("description")) {
                    if (nd->type == GLJ_STR) ns_desc = nd->sval;
                }
                bool ns_def = false;
                if (const GlJVal *df = tool.get("defer_loading")) ns_def = (df->type == GLJ_BOOL && df->bval);
                if (ns_def) {
                    ns_desc = (ns_desc.empty() ? std::string() : (ns_desc + " ")) + "[deferred: use tool_search to discover functions]";
                }
                meta += "\n{\"name\": " + gl_esc(glj_quote(ns_name)) + ", \"description\": " + gl_esc(glj_quote(ns_desc))
                      + (ns_def ? ", \"has_deferred_functions\": true}" : "}");
                if (const GlJVal *members = tool.get("tools")) {
                    if (members->type == GLJ_ARR && !ns_def) {
                        for (const auto &m : members->arr) {
                            const GlJVal *mfn = m.get("function");
                            if (!mfn) mfn = &m;
                            const GlJVal *mnm = mfn->get("name");
                            if (!mnm || mnm->type != GLJ_STR) continue;
                            bool mdef = false;
                            if (const GlJVal *mdf = mfn->get("defer_loading")) mdef = (mdf->type == GLJ_BOOL && mdf->bval);
                            fns += gl_fn_line(ns_name + "." + mnm->sval, *mfn, mdef, schemas);
                        }
                    }
                }
            } else {
                const GlJVal *fn = tool.get("function");
                if (!fn) fn = &tool;
                const GlJVal *nm = fn->get("name");
                if (!nm || nm->type != GLJ_STR) continue;
                if (!loose) {
                    meta += "\n{\"name\": \"\", \"description\": \"\"}";
                    loose = true;
                }
                bool def_load = false;
                if (const GlJVal *df = fn->get("defer_loading")) def_load = (df->type == GLJ_BOOL && df->bval);
                fns += gl_fn_line(nm->sval, *fn, def_load, schemas);
            }
        }
    }
    out += "// Tool metadata" + meta + "\n// Function schemas" + fns + "\n\n";
    out += "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n";
    out += "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n";
    out += "to=example_tool_name_1.example_function_name_1\n\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n";
    out += "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n";
    out += "</atem:invoke>\n</atem:function_calls>\n\n";
    out += "to=example_tool_name_2.example_function_name_2\n\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n";
    out += "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n";
    out += "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n";
    out += "</atem:invoke>\n</atem:function_calls>\n\n";
    out += "Tool Use Constraints:\n";
    out += "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
    return out;
}

static std::string gl_render_valid_recipients(const GlJVal *tools) {
    bool has_tools = (tools && tools->type == GLJ_ARR && !tools->arr.empty());
    std::vector<std::string> recipients = { "\"self\"", "\"commentary\"" };
    std::string out = "Use the appropriate recipient for each message:\n\n";
    out += "- \"self\": private reasoning and tool planning.\n";
    out += "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";
    if (has_tools) {
        std::vector<std::string> names;
        std::string first_fn;
        bool has_first = false;
        for (const auto &tool : tools->arr) {
            const GlJVal *tt = tool.get("type");
            if (tt && tt->type == GLJ_STR && tt->sval == "namespace") {
                const GlJVal *tnm = tool.get("name");
                if (tnm && tnm->type == GLJ_STR) names.push_back(tnm->sval + ".*");
            } else if (!has_first) {
                const GlJVal *fn = tool.get("function");
                if (!fn) fn = &tool;
                const GlJVal *nm = fn->get("name");
                if (nm && nm->type == GLJ_STR) {
                    first_fn = nm->sval;
                    has_first = true;
                    names.push_back("[func_name] (e.g., " + first_fn + ")");
                }
            }
        }
        std::sort(names.begin(), names.end());
        names.erase(std::unique(names.begin(), names.end()), names.end());
        for (const auto &nm : names) {
            recipients.push_back("\"" + gl_esc_header(nm) + "\"");
        }
        out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    recipients.push_back("\"user\"");
    out += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n";
    out += "# Valid recipients: ";
    for (size_t i = 0; i < recipients.size(); i++) {
        if (i) out += ", ";
        out += recipients[i];
    }
    out += ".";
    return out;
}

static std::string gl_format_scalar_num(double v, const std::string &raw) {
    if (!raw.empty()) return raw;
    char buf[64];
    snprintf(buf, sizeof(buf), "%.15g", v);
    return buf;
}

static std::string gl_render_atem_call(const std::string &name, const GlJVal *args_val) {
    GlJVal parsed_obj;
    const GlJVal *obj_ptr = nullptr;
    if (args_val) {
        if (args_val->type == GLJ_OBJ) {
            obj_ptr = args_val;
        } else if (args_val->type == GLJ_STR && !args_val->sval.empty()) {
            GlJParser p{args_val->sval.data(), args_val->sval.size(), 0};
            if (p.parse_value(parsed_obj) && parsed_obj.type == GLJ_OBJ) {
                obj_ptr = &parsed_obj;
            }
        }
    }
    std::string out = "<atem:function_calls>\n<atem:invoke name=\"" + gl_esc_attr(name) + "\">\n";
    if (obj_ptr) {
        for (const auto &kv : obj_ptr->obj) {
            out += "<atem:parameter name=\"" + gl_esc_attr(kv.first) + "\">";
            const GlJVal &v = kv.second;
            if (v.type == GLJ_BOOL) out += (v.bval ? "true" : "false");
            else if (v.type == GLJ_NULL) out += "null";
            else if (v.type == GLJ_OBJ || v.type == GLJ_ARR) out += gl_esc(v.raw_slice);
            else if (v.type == GLJ_NUM) out += gl_esc(gl_format_scalar_num(v.nval, v.raw_slice));
            else out += gl_esc(v.sval);
            out += "</atem:parameter>\n";
        }
    }
    out += "</atem:invoke>\n</atem:function_calls>";
    return out;
}

static std::string gl_current_date_ymd(void) {
    time_t now = time(nullptr);
    struct tm lt;
    localtime_r(&now, &lt);
    char buf[32];
    snprintf(buf, sizeof(buf), "%04d-%02d-%02d", lt.tm_year + 1900, lt.tm_mon + 1, lt.tm_mday);
    return buf;
}

/* ---- Multimodal Vision Embedding LRU & Collision-Proof Prefix Spans ------ */
struct GlVisSpan {
    uint32_t start_pos = 0;
    uint32_t end_pos   = 0;
    uint64_t uri_hash  = 0;
};

struct GlPromptVision {
    std::vector<int32_t>   pos_map;
    std::vector<float>     embeds_f32;
    int                    n_vis_toks = 0;
    std::vector<GlVisSpan> spans;
    std::string            err_msg;
    bool                   failed = false;
};

struct GlVisionCacheEntry {
    uint64_t            hash = 0;
    size_t              uri_len = 0;
    std::string         uri_sig;
    bool                is_video = false;
    int                 n_tokens = 0;
    int                 n_groups = 0;
    int                 toks_per_group = 0;
    std::vector<double> group_times;
    std::vector<float>  embeds_f32;
    uint64_t            last_used = 0;
};

struct GlVisionCache {
    std::mutex                      mu;
    std::vector<GlVisionCacheEntry> entries;
    uint64_t                        clock = 1;
};

static uint64_t gl_fnv1a64(const char *s, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)(unsigned char)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static std::string gl_uri_sig(const std::string &u) {
    if (u.size() <= 256) return u;
    return u.substr(0, 128) + "|" + u.substr(u.size() - 128);
}

static std::string gl_base64_encode(const uint8_t *src, size_t len) {
    static const char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = (uint32_t)src[i] << 16;
        if (i + 1 < len) v |= (uint32_t)src[i + 1] << 8;
        if (i + 2 < len) v |= (uint32_t)src[i + 2];
        out.push_back(kB64[(v >> 18) & 63]);
        out.push_back(kB64[(v >> 12) & 63]);
        out.push_back((i + 1 < len) ? kB64[(v >> 6) & 63] : '=');
        out.push_back((i + 2 < len) ? kB64[v & 63] : '=');
    }
    return out;
}

static bool gl_file_to_data_uri(const std::string &path_or_uri, bool is_video, std::string &out_uri, std::string &err_out) {
    if (path_or_uri.compare(0, 5, "data:") == 0) {
        out_uri = path_or_uri;
        return true;
    }
    std::string path = path_or_uri;
    if (path.compare(0, 7, "file://") == 0) path = path.substr(7);
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) {
        err_out = "cannot open media file: " + path;
        return false;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz > 48 * 1024 * 1024) {
        fclose(f);
        err_out = "media file empty or exceeds 48 MiB: " + path;
        return false;
    }
    std::vector<uint8_t> buf((size_t)sz);
    size_t nr = fread(buf.data(), 1, (size_t)sz, f);
    fclose(f);
    if (nr != (size_t)sz) {
        err_out = "short read on media file: " + path;
        return false;
    }
    const char *mime = is_video ? "application/octet-stream" : "image/png";
    if (!is_video && nr >= 3 && buf[0] == 0xFF && buf[1] == 0xD8 && buf[2] == 0xFF) mime = "image/jpeg";
    else if (is_video && nr >= 10 && memcmp(buf.data(), "YUV4MPEG2 ", 10) == 0) mime = "video/yuv4mpeg2";
    else if (is_video && nr >= 3 && buf[0] == 0xFF && buf[1] == 0xD8 && buf[2] == 0xFF) mime = "video/x-mjpeg";
    out_uri = std::string("data:") + mime + ";base64," + gl_base64_encode(buf.data(), nr);
    return true;
}

static bool gl_extract_media_part(const GlJVal &part, bool &is_video_out, std::string &uri_out) {
    const GlJVal *pt = part.get("type");
    if (!pt || pt->type != GLJ_STR) return false;
    const std::string &t = pt->sval;
    if (t == "image_url" || t == "input_image" || t == "image") {
        is_video_out = false;
        if (const GlJVal *iv = part.get("image_url")) {
            if (iv->type == GLJ_STR) uri_out = iv->sval;
            else if (iv->type == GLJ_OBJ) uri_out = iv->str_or("url", iv->str_or("uri", ""));
        }
        if (uri_out.empty()) {
            if (const GlJVal *uv = part.get("url")) { if (uv->type == GLJ_STR) uri_out = uv->sval; }
        }
        if (uri_out.empty()) {
            if (const GlJVal *sv = part.get("source")) {
                if (sv->type == GLJ_OBJ) {
                    std::string d = sv->str_or("data", "");
                    std::string mt = sv->str_or("media_type", "image/png");
                    if (!d.empty()) uri_out = (d.compare(0, 5, "data:") == 0) ? d : ("data:" + mt + ";base64," + d);
                }
            }
        }
        if (uri_out.empty()) {
            std::string d = part.str_or("data", "");
            if (!d.empty()) uri_out = (d.compare(0, 5, "data:") == 0) ? d : ("data:image/png;base64," + d);
        }
        return true;
    }
    if (t == "video_url" || t == "input_video" || t == "video") {
        is_video_out = true;
        if (const GlJVal *vv = part.get("video_url")) {
            if (vv->type == GLJ_STR) uri_out = vv->sval;
            else if (vv->type == GLJ_OBJ) uri_out = vv->str_or("url", vv->str_or("uri", ""));
        }
        if (uri_out.empty()) {
            if (const GlJVal *uv = part.get("url")) { if (uv->type == GLJ_STR) uri_out = uv->sval; }
        }
        if (uri_out.empty()) {
            std::string d = part.str_or("data", "");
            if (!d.empty()) uri_out = (d.compare(0, 5, "data:") == 0) ? d : ("data:application/octet-stream;base64," + d);
        }
        return true;
    }
    return false;
}

static bool gl_messages_have_media(const GlJVal *messages) {
    if (!messages || messages->type != GLJ_ARR) return false;
    for (const auto &m : messages->arr) {
        const GlJVal *c = m.get("content");
        if (!c || c->type != GLJ_ARR) continue;
        for (const auto &part : c->arr) {
            bool is_vid = false;
            std::string u;
            if (gl_extract_media_part(part, is_vid, u)) return true;
        }
    }
    return false;
}

/* Clamp token LCP `lcp` so two distinct images/videos with identical `<|patch|>`/`<|video|>`
   counts never collide in KV cache, and `lcp` never splits inside a media token block. */
static size_t gl_vis_clamp_lcp(const std::vector<GlVisSpan> &cached_spans,
                               const std::vector<GlVisSpan> &req_spans,
                               size_t lcp) {
    if (cached_spans.empty() && req_spans.empty()) return lcp;
    size_t ci = 0, ri = 0;
    while (ci < cached_spans.size() || ri < req_spans.size()) {
        uint32_t cs = (ci < cached_spans.size()) ? cached_spans[ci].start_pos : 0xFFFFFFFFu;
        uint32_t rs = (ri < req_spans.size())    ? req_spans[ri].start_pos    : 0xFFFFFFFFu;
        uint32_t mn = std::min(cs, rs);
        if (mn >= lcp) break;
        if (ci >= cached_spans.size() || ri >= req_spans.size() ||
            cached_spans[ci].start_pos != req_spans[ri].start_pos ||
            cached_spans[ci].end_pos   != req_spans[ri].end_pos ||
            cached_spans[ci].uri_hash  != req_spans[ri].uri_hash) {
            return (size_t)mn;
        }
        if (lcp < cached_spans[ci].end_pos) {
            return (size_t)cached_spans[ci].start_pos;
        }
        ci++;
        ri++;
    }
    return lcp;
}

static bool gl_encode_media_cached(
    GlMetalEngine *eng,
    GlVisionCache *vcache,
    bool is_video,
    const std::string &uri,
    GlVisionCacheEntry &out_entry,
    std::string &err_out
) {
    if (uri.empty()) {
        err_out = "empty image/video URI in content part";
        return false;
    }
    uint64_t h = gl_fnv1a64(uri.data(), uri.size());
    std::string sig = gl_uri_sig(uri);
    if (vcache) {
        std::lock_guard<std::mutex> lk(vcache->mu);
        for (auto &e : vcache->entries) {
            if (e.is_video == is_video && e.hash == h && e.uri_len == uri.size() && e.uri_sig == sig) {
                e.last_used = ++vcache->clock;
                out_entry = e;
                return true;
            }
        }
    }
    GlMetalInfo minfo;
    gl_metal_info(eng, &minfo);
    int dim = (minfo.dim > 0) ? minfo.dim : 6656;
    char verr[512] = {0};
    float *raw_emb = nullptr;
    GlVisionCacheEntry fresh;
    fresh.hash = h;
    fresh.uri_len = uri.size();
    fresh.uri_sig = std::move(sig);
    fresh.is_video = is_video;
    if (!is_video) {
        int n_tok = 0;
        if (gl_metal_encode_image_uri(eng, uri.data(), uri.size(), &raw_emb, &n_tok, verr, sizeof(verr)) != 0 || !raw_emb || n_tok <= 0) {
            if (raw_emb) free(raw_emb);
            err_out = verr[0] ? std::string(verr) : "ViT-G/14 image encode failed";
            return false;
        }
        fresh.n_tokens = n_tok;
        fresh.embeds_f32.assign(raw_emb, raw_emb + (size_t)n_tok * (size_t)dim);
        free(raw_emb);
    } else {
        int n_grp = 0, tpg = 0;
        double gtimes[64] = {0};
        if (gl_metal_encode_video_uri(eng, uri.data(), uri.size(), &raw_emb, &n_grp, &tpg, gtimes, 64, verr, sizeof(verr)) != 0 || !raw_emb || n_grp <= 0 || tpg <= 0) {
            if (raw_emb) free(raw_emb);
            err_out = verr[0] ? std::string(verr) : "ViT-G/14 video encode failed";
            return false;
        }
        fresh.n_groups = n_grp;
        fresh.toks_per_group = tpg;
        fresh.n_tokens = n_grp * tpg;
        fresh.group_times.assign(gtimes, gtimes + n_grp);
        fresh.embeds_f32.assign(raw_emb, raw_emb + (size_t)fresh.n_tokens * (size_t)dim);
        free(raw_emb);
    }
    out_entry = fresh;
    if (vcache) {
        std::lock_guard<std::mutex> lk(vcache->mu);
        while (vcache->entries.size() >= 4) {
            size_t vic = 0;
            for (size_t i = 1; i < vcache->entries.size(); i++) {
                if (vcache->entries[i].last_used < vcache->entries[vic].last_used) vic = i;
            }
            vcache->entries.erase(vcache->entries.begin() + (ptrdiff_t)vic);
        }
        fresh.last_used = ++vcache->clock;
        vcache->entries.push_back(std::move(fresh));
    }
    return true;
}

static size_t gl_build_atem_prompt(
    GlMetalEngine *eng,
    const GlJVal *messages,
    const GlJVal *tools,
    const GlJVal *response_format,
    const std::string &reasoning_effort,
    std::vector<uint32_t> &out,
    GlToolSchemaMap &schemas_out,
    bool system_only = false,
    GlVisionCache *vcache = nullptr,
    GlPromptVision *vis_out = nullptr
) {
    out.clear();
    schemas_out.clear();
    if (vis_out) {
        vis_out->pos_map.clear();
        vis_out->embeds_f32.clear();
        vis_out->n_vis_toks = 0;
        vis_out->spans.clear();
        vis_out->err_msg.clear();
        vis_out->failed = false;
    }

    size_t rest_start = 0;
    std::string instructions;
    bool has_instructions = false;
    if (messages && messages->type == GLJ_ARR && !messages->arr.empty()) {
        const GlJVal *r0 = messages->arr[0].get("role");
        if (r0 && r0->type == GLJ_STR && (r0->sval == "system" || r0->sval == "developer")) {
            instructions = gl_render_content(messages->arr[0].get("content"));
            gl_replace_all(instructions, "Reasoning effort", "Reasoning strength");
            gl_replace_all(instructions, "Reasoning Effort", "Reasoning Strength");
            gl_replace_all(instructions, "reasoning effort", "reasoning strength");
            gl_replace_all(instructions, "REASONING EFFORT", "REASONING STRENGTH");
            has_instructions = !instructions.empty();
            rest_start = 1;
        }
    }

    std::vector<std::string> sys_parts;
    sys_parts.push_back("You are an open source large language model trained by Meta Superintelligence Labs");
    sys_parts.push_back("Knowledge cutoff: 2026-02-28.");
    sys_parts.push_back("Current date: " + gl_current_date_ymd() + ".");
    if (has_instructions) sys_parts.push_back(instructions);

    bool has_tools = (tools && tools->type == GLJ_ARR && !tools->arr.empty());
    if (has_tools) {
        sys_parts.push_back(gl_render_tool_defs(tools, schemas_out));
    }
    if (response_format && response_format->type == GLJ_OBJ) {
        const GlJVal *rft = response_format->get("type");
        const GlJVal *js = response_format->get("json_schema");
        if (rft && rft->type == GLJ_STR && rft->sval == "json_schema" && js && js->type == GLJ_OBJ) {
            const GlJVal *sch = js->get("schema");
            if (sch && sch->type == GLJ_OBJ && !sch->raw_slice.empty()) {
                sys_parts.push_back("In your final response to the user's latest message the output must adhere to the following json schema: " + gl_esc(sch->raw_slice));
            }
        }
    }

    std::string lower_inst = instructions;
    for (char &c : lower_inst) c = (char)tolower((unsigned char)c);
    if (lower_inst.find("reasoning strength:") == std::string::npos) {
        int strength = gl_map_effort_strength(reasoning_effort);
        sys_parts.push_back("Reasoning strength: " + std::to_string(strength) + ".");
    }
    sys_parts.push_back(gl_render_valid_recipients(has_tools ? tools : nullptr));

    std::string sys_block = "<|begin_of_text|><|start|>system<|message|>";
    for (size_t i = 0; i < sys_parts.size(); i++) {
        if (i) sys_block += "\n\n";
        sys_block += sys_parts[i];
    }
    sys_block += "<|eot|>";
    gl_append_tokens(eng, sys_block, out);
    size_t static_prefix_len = out.size();
    if (system_only) return static_prefix_len;

    std::string conv;
    auto flush_conv = [&]() {
        if (!conv.empty()) {
            gl_append_tokens(eng, conv, out);
            conv.clear();
        }
    };
    auto append_content_mm = [&](const GlJVal *content) {
        if (!content || content->type == GLJ_NULL) return;
        if (content->type != GLJ_ARR) {
            conv += gl_render_content(content);
            return;
        }
        for (const auto &part : content->arr) {
            bool is_vid = false;
            std::string media_uri;
            if (gl_extract_media_part(part, is_vid, media_uri)) {
                if (!vis_out) continue;
                GlVisionCacheEntry ve;
                std::string verr;
                if (!gl_encode_media_cached(eng, vcache, is_vid, media_uri, ve, verr)) {
                    vis_out->failed = true;
                    vis_out->err_msg = verr;
                    return;
                }
                flush_conv();
                if (vis_out->pos_map.size() < out.size()) vis_out->pos_map.resize(out.size(), -1);
                uint32_t span_start = (uint32_t)out.size();
                int base_vi = vis_out->n_vis_toks;
                if (!is_vid) {
                    out.push_back(GL_TOK_IMG_START);
                    vis_out->pos_map.push_back(-1);
                    for (int k = 0; k < ve.n_tokens; k++) {
                        out.push_back(GL_TOK_PATCH);
                        vis_out->pos_map.push_back(base_vi + k);
                    }
                    out.push_back(GL_TOK_IMG_END);
                    vis_out->pos_map.push_back(-1);
                } else {
                    out.push_back(GL_TOK_VID_START);
                    vis_out->pos_map.push_back(-1);
                    for (int g = 0; g < ve.n_groups; g++) {
                        char tlabel[48];
                        snprintf(tlabel, sizeof(tlabel), "Time: %.1fs", ve.group_times[(size_t)g]);
                        gl_append_tokens(eng, tlabel, out);
                        vis_out->pos_map.resize(out.size(), -1);
                        for (int k = 0; k < ve.toks_per_group; k++) {
                            out.push_back(GL_TOK_VIDEO);
                            vis_out->pos_map.push_back(base_vi + g * ve.toks_per_group + k);
                        }
                        out.push_back((g + 1 < ve.n_groups) ? GL_TOK_VID_SEP : GL_TOK_VID_END);
                        vis_out->pos_map.push_back(-1);
                    }
                }
                vis_out->embeds_f32.insert(vis_out->embeds_f32.end(), ve.embeds_f32.begin(), ve.embeds_f32.end());
                vis_out->n_vis_toks += ve.n_tokens;
                vis_out->spans.push_back({span_start, (uint32_t)out.size(), ve.hash});
                continue;
            }
            const GlJVal *pt = part.get("type");
            if (pt && pt->type == GLJ_STR &&
                (pt->sval == "text" || pt->sval == "input_text" || pt->sval == "output_text")) {
                const GlJVal *tx = part.get("text");
                if (tx && tx->type == GLJ_STR) conv += gl_esc(tx->sval);
            }
        }
    };

    if (messages && messages->type == GLJ_ARR) {
        const auto &arr = messages->arr;
        for (size_t i = rest_start; i < arr.size(); i++) {
            const GlJVal &m = arr[i];
            const GlJVal *rv = m.get("role");
            if (!rv || rv->type != GLJ_STR) continue;
            const std::string &role = rv->sval;
            bool next_same_role = false;
            if (i + 1 < arr.size()) {
                const GlJVal *nr = arr[i + 1].get("role");
                if (nr && nr->type == GLJ_STR && nr->sval == role) next_same_role = true;
            }
            const char *end_tok = next_same_role ? "<|eom|>" : "<|eot|>";

            if (role == "system" || role == "developer") {
                conv += "<|start|>" + role + "<|message|>" + gl_render_content(m.get("content")) + "<|eot|>";
            } else if (role == "user") {
                conv += "<|start|>user<|message|>";
                const GlJVal *rt = m.get("render_timestamp");
                const GlJVal *ts = m.get("timestamp");
                if (rt && rt->type == GLJ_BOOL && rt->bval && ts && ts->type == GLJ_STR && !ts->sval.empty()) {
                    conv += "[" + gl_esc_header(ts->sval) + "] ";
                }
                append_content_mm(m.get("content"));
                if (vis_out && vis_out->failed) return static_prefix_len;
                conv += "<|eot|>";
            } else if (role == "tool") {
                std::string tname;
                if (const GlJVal *nv = m.get("name")) {
                    if (nv->type == GLJ_STR) tname = nv->sval;
                }
                if (tname.empty()) {
                    std::string tcid;
                    if (const GlJVal *idv = m.get("tool_call_id")) {
                        if (idv->type == GLJ_STR) tcid = idv->sval;
                    }
                    if (!tcid.empty()) {
                        for (const auto &pm : arr) {
                            const GlJVal *tcs = pm.get("tool_calls");
                            if (!tcs || tcs->type != GLJ_ARR) continue;
                            for (const auto &tc : tcs->arr) {
                                const GlJVal *cid = tc.get("id");
                                if (cid && cid->type == GLJ_STR && cid->sval == tcid) {
                                    const GlJVal *fn = tc.get("function");
                                    if (!fn) fn = &tc;
                                    const GlJVal *fnm = fn->get("name");
                                    if (fnm && fnm->type == GLJ_STR) tname = fnm->sval;
                                }
                            }
                        }
                        if (tname.empty()) tname = tcid;
                    }
                }
                if (tname.empty()) tname = "tool";
                conv += "<|start|>tool " + gl_esc_header(tname) + "<|message|><tool_output name=\"" + gl_esc_attr(tname) + "\">\n";
                append_content_mm(m.get("content"));
                if (vis_out && vis_out->failed) return static_prefix_len;
                conv += "\n</tool_output><|eot|>";
            } else if (role == "assistant") {
                const GlJVal *rc = m.get("reasoning_content");
                if (!rc || rc->type != GLJ_STR || rc->sval.empty()) rc = m.get("reasoning");
                if (!rc || rc->type != GLJ_STR || rc->sval.empty()) rc = m.get("thinking");
                bool has_reasoning = (rc && rc->type == GLJ_STR && !rc->sval.empty());
                if (has_reasoning) {
                    conv += "<|start|>assistant to=self<|message|>" + gl_esc(rc->sval) + "<|eom|>";
                }
                std::string body = gl_render_content(m.get("content"));
                const GlJVal *tcs = m.get("tool_calls");
                if (tcs && tcs->type == GLJ_ARR && !tcs->arr.empty()) {
                    if (!body.empty()) {
                        conv += "<|start|>assistant to=commentary<|message|>" + body + "<|eom|>";
                    }
                    for (size_t ti = 0; ti < tcs->arr.size(); ti++) {
                        const GlJVal &tc = tcs->arr[ti];
                        const GlJVal *fn = tc.get("function");
                        if (!fn) fn = &tc;
                        const GlJVal *nm = fn->get("name");
                        std::string fn_name = (nm && nm->type == GLJ_STR) ? nm->sval : "tool";
                        conv += "<|start|>assistant to=" + gl_esc_header(fn_name) + "<|message|>"
                              + gl_render_atem_call(fn_name, fn->get("arguments"))
                              + ((ti + 1 == tcs->arr.size()) ? end_tok : "<|eom|>");
                    }
                } else if (!body.empty() || !has_reasoning) {
                    std::string recipient = "user";
                    if (const GlJVal *rp = m.get("recipient")) {
                        if (rp->type == GLJ_STR && !rp->sval.empty()) recipient = rp->sval;
                    }
                    bool end_turn = (recipient == "user");
                    if (recipient != "user" && recipient != "self" && recipient != "commentary") {
                        if (const GlJVal *et = m.get("end_turn")) {
                            if (et->type == GLJ_BOOL) end_turn = et->bval;
                        }
                    }
                    conv += "<|start|>assistant to=" + gl_esc_header(recipient) + "<|message|>" + body
                          + (end_turn ? "<|eot|>" : "<|eom|>");
                }
            }
        }
    }
    conv += "<|start|>assistant";
    gl_append_tokens(eng, conv, out);
    if (vis_out && vis_out->n_vis_toks > 0) {
        vis_out->pos_map.resize(out.size(), -1);
    }
    return static_prefix_len;
}

/* ---- ATEM `<atem:function_calls>` Output Parser with Schema Coercion ----- */
static std::string gl_coerce_param_json(const std::string &raw_val, uint32_t type_bits) {
    /* Pure string parameter: preserve whitespace verbatim! */
    if (type_bits == GL_PT_STR) {
        return glj_quote(raw_val);
    }
    std::string trimmed = gl_trim(raw_val);
    if ((type_bits & GL_PT_NULL) && trimmed == "null") {
        return "null";
    }
    if ((type_bits & GL_PT_BOOL) || type_bits == GL_PT_UNKNOWN) {
        if (trimmed == "true" || (type_bits & GL_PT_BOOL && trimmed == "True")) return "true";
        if (trimmed == "false" || (type_bits & GL_PT_BOOL && trimmed == "False")) return "false";
    }
    if (type_bits == GL_PT_UNKNOWN && trimmed == "null") {
        return "null";
    }
    if ((type_bits & (GL_PT_INT | GL_PT_NUM)) && !trimmed.empty()) {
        char *ep = nullptr;
        double dv = strtod(trimmed.c_str(), &ep);
        if (ep && *ep == '\0' && std::isfinite(dv)) {
            if ((type_bits & GL_PT_INT) && !(type_bits & GL_PT_NUM)) {
                char *iep = nullptr;
                long long iv = strtoll(trimmed.c_str(), &iep, 10);
                if (iep && *iep == '\0') return std::to_string(iv);
            }
            return trimmed;
        }
    }
    if (((type_bits & (GL_PT_ARR | GL_PT_OBJ)) || type_bits == GL_PT_UNKNOWN) &&
        !trimmed.empty() && (trimmed[0] == '{' || trimmed[0] == '[')) {
        GlJVal parsed;
        GlJParser jp{trimmed.data(), trimmed.size(), 0};
        if (jp.parse_value(parsed)) {
            jp.skip_ws();
            if (jp.p == jp.n) {
                if ((parsed.type == GLJ_OBJ && ((type_bits & GL_PT_OBJ) || type_bits == GL_PT_UNKNOWN)) ||
                    (parsed.type == GLJ_ARR && ((type_bits & GL_PT_ARR) || type_bits == GL_PT_UNKNOWN))) {
                    return parsed.raw_slice;
                }
            }
        }
    }
    if (type_bits == GL_PT_UNKNOWN && !trimmed.empty() && (trimmed[0] == '-' || (trimmed[0] >= '0' && trimmed[0] <= '9'))) {
        char *ep = nullptr;
        double dv = strtod(trimmed.c_str(), &ep);
        if (ep && *ep == '\0' && std::isfinite(dv)) return trimmed;
    }
    return glj_quote(raw_val);
}

static bool gl_parse_atem_xml(
    const std::string &xml,
    const std::string &fallback_recipient,
    const GlToolSchemaMap &schemas,
    std::string &out_name,
    std::string &out_args_json
) {
    out_name.clear();
    out_args_json = "{}";

    size_t inv = xml.find("<atem:invoke");
    size_t scan_pos = 0;
    size_t scan_end = xml.size();
    if (inv != std::string::npos) {
        size_t gt = xml.find('>', inv);
        if (gt == std::string::npos) return false;
        size_t ie = xml.find("</atem:invoke>", gt + 1);
        if (ie == std::string::npos) return false;
        std::string tag = xml.substr(inv, gt - inv);
        size_t np = tag.find("name=");
        if (np != std::string::npos && np + 5 < tag.size()) {
            char q = tag[np + 5];
            if (q == '"' || q == '\'') {
                size_t eq = tag.find(q, np + 6);
                if (eq != std::string::npos) {
                    out_name = gl_unesc_attr(tag.substr(np + 6, eq - (np + 6)));
                }
            }
        }
        scan_pos = gt + 1;
        scan_end = ie;
    } else if (xml.find('<') != std::string::npos &&
               xml.find("</atem:function_calls>") == std::string::npos &&
               xml.find("</atem:parameter>") == std::string::npos) {
        return false;
    }
    if (out_name.empty()) {
        if (!fallback_recipient.empty() && fallback_recipient != "tool" &&
            fallback_recipient != "self" && fallback_recipient != "commentary" && fallback_recipient != "user") {
            out_name = fallback_recipient;
        } else {
            return false;
        }
    }

    const std::unordered_map<std::string, uint32_t> *param_types = nullptr;
    auto sit = schemas.find(out_name);
    if (sit == schemas.end() && !schemas.empty()) {
        size_t dot = out_name.rfind('.');
        if (dot != std::string::npos && dot + 1 < out_name.size()) {
            std::string lhs = out_name.substr(0, dot);
            std::string rhs = out_name.substr(dot + 1);
            if (lhs == rhs || lhs == "functions" || lhs == "tool" || lhs == "tools" || lhs == "default") {
                auto sit2 = schemas.find(rhs);
                if (sit2 != schemas.end()) {
                    out_name = rhs;
                    sit = sit2;
                }
            }
        }
    }
    if (sit != schemas.end()) param_types = &sit->second;

    std::string args = "{";
    bool first = true;
    const std::string open_pfx = "<atem:parameter";
    const std::string close_tag = "</atem:parameter>";
    while (scan_pos < scan_end) {
        size_t ps = xml.find(open_pfx, scan_pos);
        if (ps == std::string::npos || ps >= scan_end) break;
        size_t pgt = xml.find('>', ps + open_pfx.size());
        if (pgt == std::string::npos || pgt >= scan_end) return false;
        std::string ptag = xml.substr(ps, pgt - ps);
        std::string pname;
        size_t np = ptag.find("name=");
        if (np != std::string::npos && np + 5 < ptag.size()) {
            char q = ptag[np + 5];
            if (q == '"' || q == '\'') {
                size_t eq = ptag.find(q, np + 6);
                if (eq != std::string::npos) {
                    pname = gl_unesc_attr(ptag.substr(np + 6, eq - (np + 6)));
                }
            }
        }
        size_t val_start = pgt + 1;
        size_t pe = xml.find(close_tag, val_start);
        if (pe == std::string::npos || pe > scan_end) return false;
        std::string pval = xml.substr(val_start, pe - val_start);
        if (!pname.empty()) {
            uint32_t tbits = GL_PT_UNKNOWN;
            if (param_types) {
                auto pit = param_types->find(pname);
                if (pit != param_types->end()) tbits = pit->second;
            }
            if (!first) args.push_back(',');
            first = false;
            args += glj_quote(pname) + ":" + gl_coerce_param_json(pval, tbits);
        }
        scan_pos = pe + close_tag.size();
    }
    args.push_back('}');
    out_args_json = std::move(args);
    return true;
}

/* ---- HTTP Transport Helpers ---------------------------------------------- */
static bool gl_http_send_all(int fd, const char *data, size_t len) {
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

static bool gl_http_send_str(int fd, const std::string &s) {
    return gl_http_send_all(fd, s.data(), s.size());
}

static void gl_http_send_json_ex(int fd, int code, const char *status, const std::string &body, bool wire_v2) {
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
    gl_http_send_all(fd, hdr, (size_t)n);
    gl_http_send_str(fd, body);
}

static void gl_http_send_json(int fd, int code, const char *status, const std::string &body) {
    gl_http_send_json_ex(fd, code, status, body, false);
}

static bool gl_http_extract_header(const std::string &hdrs, const char *name, std::string &out) {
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

static bool gl_request_wants_wire_v2(const std::string &raw_hdrs) {
    std::string val;
    if (!gl_http_extract_header(raw_hdrs, "X-Psionic-Wire", val)) return false;
    return val.size() == 2 && (val[0] == 'v' || val[0] == 'V') && val[1] == '2';
}

static bool gl_http_read_request(int fd, std::string &method, std::string &path,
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
                std::string lower = raw.substr(0, hdr_end);
                for (char &ch : lower) ch = (char)tolower((unsigned char)ch);
                size_t cl = lower.find("content-length:");
                if (cl != std::string::npos) {
                    content_len = (size_t)strtoull(lower.c_str() + cl + 15, nullptr, 10);
                }
            }
        }
        if (hdr_end != std::string::npos && raw.size() >= hdr_end + 4 + content_len) break;
        if (raw.size() > 64 * 1024 * 1024) return false;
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

static int gl_parse_query_int(const std::string &query, const char *key, int def_val) {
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

/* ---- Streaming ATEM Multi-Channel Output State Machine ------------------- */
struct GlToolCall {
    std::string id;
    std::string name;
    std::string arguments;
};

struct GlAtemEmitter {
    int client_fd = -1;
    bool stream = false;
    bool wire_v2 = false;
    bool client_alive = true;
    std::string req_id;
    std::string model_name;
    long created = 0;
    const GlToolSchemaMap *schemas = nullptr;
    const char *wire_phase = "raw_start";
    int64_t wire_seq = 0;

    enum State {
        ST_HEADER = 0,     /* right after `<|start|>assistant` or `<|start|>` */
        ST_BODY_SELF,      /* `to=self` -> reasoning_content */
        ST_BODY_CONTENT,   /* `to=commentary` or `to=user` -> content */
        ST_BODY_TOOL,      /* `to=<tool>` -> `<atem:function_calls>` */
        ST_WAIT_START      /* right after `<|eom|>`, waiting for `<|start|>` or `<|eot|>` */
    };
    State state = ST_HEADER;
    GlUtf8Stream utf8;

    std::string hdr_buf;
    std::string cur_recipient;
    std::string cur_tool_xml;
    bool need_content_sep = false;

    std::string all_content;
    std::string all_reasoning;
    std::vector<GlToolCall> all_tools;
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
        if (!gl_http_send_all(client_fd, hdr, strlen(hdr))) client_alive = false;
        std::string ev = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":"
            + std::to_string(created) + ",\"model\":\"" + model_name
            + "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
        if (client_alive && !gl_http_send_str(client_fd, ev)) client_alive = false;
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
        if (n > 0 && !gl_http_send_all(client_fd, note, (size_t)n)) client_alive = false;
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
        glj_escape(ev, text);
        ev += "\"},\"finish_reason\":null}]}\n\n";
        if (!gl_http_send_str(client_fd, ev)) client_alive = false;
    }

    void flush_tool_xml(bool authenticated_close = false, uint32_t close_tid = GL_TOK_EOM) {
        if (cur_tool_xml.empty() && cur_recipient.empty()) return;
        std::string fn_name, args_json;
        static const GlToolSchemaMap empty_map;
        if (gl_parse_atem_xml(cur_tool_xml, cur_recipient, schemas ? *schemas : empty_map, fn_name, args_json)) {
            size_t idx = all_tools.size();
            std::string tid = "call_gl_" + std::to_string(idx);
            all_tools.push_back({tid, fn_name, args_json});
            if (stream && client_alive) {
                if (wire_v2 && authenticated_close) {
                    std::string dc;
                    dc.reserve(fn_name.size() + args_json.size() + 192);
                    dc += ": oa-decoder {\"type\":\"tool_call\",\"index\":";
                    dc += std::to_string(idx);
                    dc += ",\"id\":\""; glj_escape(dc, tid);
                    dc += "\",\"name\":\""; glj_escape(dc, fn_name);
                    dc += "\",\"arguments_json\":\""; glj_escape(dc, args_json);
                    dc += "\",\"complete\":true,\"open_token_id\":";
                    dc += std::to_string((unsigned)GL_TOK_MESSAGE);
                    dc += ",\"close_token_id\":";
                    dc += std::to_string((unsigned)close_tid);
                    dc += "}\n\n";
                    if (!gl_http_send_str(client_fd, dc)) client_alive = false;
                }
                if (client_alive) {
                    std::string ev;
                    ev.reserve(fn_name.size() + args_json.size() + 300);
                    ev += "data: {\"id\":\""; ev += req_id;
                    ev += "\",\"object\":\"chat.completion.chunk\",\"created\":";
                    ev += std::to_string(created);
                    ev += ",\"model\":\""; ev += model_name;
                    ev += "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":";
                    ev += std::to_string(idx);
                    ev += ",\"id\":\""; glj_escape(ev, tid);
                    ev += "\",\"type\":\"function\",\"function\":{\"name\":\"";
                    glj_escape(ev, fn_name);
                    ev += "\",\"arguments\":\"";
                    glj_escape(ev, args_json);
                    ev += "\"}}]},\"finish_reason\":null}]}\n\n";
                    if (!gl_http_send_str(client_fd, ev)) client_alive = false;
                }
            }
        }
        cur_tool_xml.clear();
        cur_recipient.clear();
    }

    void append_content_chunk(const std::string &chunk) {
        if (chunk.empty()) return;
        std::string to_emit;
        if (need_content_sep) {
            need_content_sep = false;
            if (!all_content.empty() && all_content.back() != '\n' && chunk[0] != '\n') {
                to_emit = "\n\n";
            }
        }
        to_emit += chunk;
        all_content += to_emit;
        for (const auto &ss : stop_seqs) {
            if (!ss.empty() && all_content.size() >= ss.size() &&
                all_content.compare(all_content.size() - ss.size(), ss.size(), ss) == 0) {
                hit_stop_seq = true;
                break;
            }
        }
        emit_sse_delta("content", to_emit);
    }

    void flush_utf8_for_state() {
        std::string tail = utf8.flush();
        if (tail.empty()) return;
        if (state == ST_HEADER) hdr_buf += tail;
        else if (state == ST_BODY_SELF) { all_reasoning += tail; emit_sse_delta("reasoning_content", tail); }
        else if (state == ST_BODY_CONTENT) append_content_chunk(tail);
        else if (state == ST_BODY_TOOL) cur_tool_xml += tail;
    }

    bool enter_body_from_header(uint32_t msg_tid) {
        std::string h = gl_trim(hdr_buf);
        hdr_buf.clear();
        /* Guard against model attempting to step into non-assistant turn after EOM */
        if ((h.rfind("tool", 0) == 0 && (h.size() == 4 || h[4] == ' ')) ||
            h == "user" || h == "system" || h == "developer") {
            emit_oa_phase("stop", msg_tid);
            return true;
        }
        std::string recip = "user";
        size_t tp = h.find("to=");
        if (tp != std::string::npos) {
            recip = gl_trim(h.substr(tp + 3));
        } else if (!h.empty() && h != "assistant") {
            recip = h;
        }
        cur_recipient = recip;
        if (recip == "self") {
            state = ST_BODY_SELF;
            emit_oa_phase("think", msg_tid);
        } else if (recip == "commentary" || recip == "user") {
            if (!all_content.empty()) need_content_sep = true;
            state = ST_BODY_CONTENT;
            emit_oa_phase("content", msg_tid);
        } else {
            cur_tool_xml.clear();
            state = ST_BODY_TOOL;
            emit_oa_phase("tool_call", msg_tid);
        }
        return false;
    }

    bool on_token(uint32_t tid, const GlMetalEngine *eng) {
        if (tid == GL_TOK_EOT || tid == GL_TOK_EOS) {
            flush_utf8_for_state();
            if (state == ST_BODY_TOOL) flush_tool_xml(true, tid);
            emit_oa_phase("stop", tid);
            return true;
        }
        completion_tokens++;
        if (tid == GL_TOK_EOM) {
            flush_utf8_for_state();
            if (state == ST_BODY_TOOL) flush_tool_xml(true, tid);
            state = ST_WAIT_START;
            return false;
        }
        if (tid == GL_TOK_START) {
            flush_utf8_for_state();
            if (state == ST_BODY_TOOL) flush_tool_xml(true, tid);
            hdr_buf.clear();
            state = ST_HEADER;
            return false;
        }
        if (tid == GL_TOK_MESSAGE) {
            flush_utf8_for_state();
            if (state == ST_HEADER) {
                if (enter_body_from_header(tid)) return true;
            }
            return false;
        }
        if (gl_metal_is_special_token(eng, tid)) {
            return false;
        }
        if (state == ST_WAIT_START) {
            return false;
        }

        std::string ready = utf8.push(gl_decode_piece(eng, tid));
        if (state == ST_HEADER) {
            hdr_buf += ready;
            /* Fallback if model omitted `<|start|>`/`<|message|>` and wrote plain text */
            if (hdr_buf.size() > 96 && hdr_buf.find("to=") == std::string::npos && hdr_buf.find("assistant") == std::string::npos) {
                std::string saved = std::move(hdr_buf);
                hdr_buf.clear();
                state = ST_BODY_CONTENT;
                wire_phase = "content";
                append_content_chunk(saved);
            }
        } else if (state == ST_BODY_SELF) {
            reasoning_tokens++;
            if (!ready.empty()) {
                all_reasoning += ready;
                emit_sse_delta("reasoning_content", ready);
            }
        } else if (state == ST_BODY_TOOL) {
            cur_tool_xml += ready;
        } else if (state == ST_BODY_CONTENT) {
            append_content_chunk(ready);
        }
        return hit_stop_seq || !client_alive;
    }

    void finish(const char *finish_reason, int prompt_tokens, int cached_tokens,
                double ttft_ms, double decode_ms, double decode_tok_s, double avg_accept,
                int num_retractions = 0) {
        if (cached_tokens < 0) cached_tokens = 0;
        if (num_retractions < 0) num_retractions = 0;
        flush_utf8_for_state();
        if (state == ST_BODY_TOOL) {
            /* Unclosed tool block at generation end (e.g. max_tokens "length"): never emit
               truncated tool XML as an executable OpenAI tool_call! */
            cur_tool_xml.clear();
            cur_recipient.clear();
        }
        const char *fr = (!all_tools.empty() && strcmp(finish_reason, "length") != 0) ? "tool_calls" : finish_reason;
        double prefill_tps = (prompt_tokens - cached_tokens) > 0
            ? (double)(prompt_tokens - cached_tokens) * 1000.0 / (ttft_ms > 0.01 ? ttft_ms : 0.01)
            : 0.0;
        if (stream) {
            if (!client_alive) return;
            char tail[2048];
            snprintf(tail, sizeof(tail),
                "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}]}\n\n"
                "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
                "\"choices\":[],"
                "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
                "\"prompt_tokens_details\":{\"cached_tokens\":%d,\"cached_tokens_details\":{\"device\":%d,\"host\":0,\"l3\":0}},"
                "\"completion_tokens_details\":{\"reasoning_tokens\":%d}},"
                "\"meta_info\":{\"num_retractions\":%d,\"cached_tokens\":%d,\"cached_tokens_details\":{\"device\":%d,\"host\":0,\"l3\":0}},"
                "\"psionic_metrics\":{\"ttftMs\":%.2f,\"ttft_ms\":%.2f,\"prefillMs\":%.2f,\"prefill_ms\":%.2f,"
                "\"prefill_tps\":%.2f,\"decodeMs\":%.2f,\"decode_ms\":%.2f,"
                "\"decodeTokPerSec\":%.2f,\"decode_tok_s\":%.2f,\"decode_tps\":%.2f,\"avgAccept\":%.2f}}\n\n"
                "data: [DONE]\n\n",
                req_id.c_str(), created, model_name.c_str(), fr,
                req_id.c_str(), created, model_name.c_str(),
                prompt_tokens, completion_tokens, prompt_tokens + completion_tokens,
                cached_tokens, cached_tokens, reasoning_tokens,
                num_retractions, cached_tokens, cached_tokens,
                ttft_ms, ttft_ms, ttft_ms, ttft_ms,
                prefill_tps, decode_ms, decode_ms,
                decode_tok_s, decode_tok_s, decode_tok_s, avg_accept);
            gl_http_send_all(client_fd, tail, strlen(tail));
        } else {
            std::string out;
            out.reserve(all_content.size() + all_reasoning.size() + 1536);
            out += "{\"id\":\""; out += req_id;
            out += "\",\"object\":\"chat.completion\",\"created\":";
            out += std::to_string(created);
            out += ",\"model\":\""; out += model_name;
            out += "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"";
            glj_escape(out, all_content);
            out.push_back('"');
            if (!all_reasoning.empty()) {
                out += ",\"reasoning_content\":\"";
                glj_escape(out, all_reasoning);
                out.push_back('"');
            }
            if (!all_tools.empty()) {
                out += ",\"tool_calls\":[";
                for (size_t i = 0; i < all_tools.size(); i++) {
                    if (i) out.push_back(',');
                    out += "{\"id\":\""; glj_escape(out, all_tools[i].id);
                    out += "\",\"type\":\"function\",\"function\":{\"name\":\"";
                    glj_escape(out, all_tools[i].name);
                    out += "\",\"arguments\":\"";
                    glj_escape(out, all_tools[i].arguments);
                    out += "\"}}";
                }
                out.push_back(']');
            }
            char ubuf[1280];
            snprintf(ubuf, sizeof(ubuf),
                "},\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,"
                "\"total_tokens\":%d,\"prompt_tokens_details\":{\"cached_tokens\":%d,\"cached_tokens_details\":{\"device\":%d,\"host\":0,\"l3\":0}},"
                "\"completion_tokens_details\":{\"reasoning_tokens\":%d}},"
                "\"meta_info\":{\"num_retractions\":%d,\"cached_tokens\":%d,\"cached_tokens_details\":{\"device\":%d,\"host\":0,\"l3\":0}},"
                "\"psionic_metrics\":{\"ttftMs\":%.2f,\"ttft_ms\":%.2f,\"prefillMs\":%.2f,\"prefill_ms\":%.2f,"
                "\"prefill_tps\":%.2f,\"decodeMs\":%.2f,\"decode_ms\":%.2f,"
                "\"decodeTokPerSec\":%.2f,\"decode_tok_s\":%.2f,\"decode_tps\":%.2f,\"avgAccept\":%.2f}}",
                fr, prompt_tokens, completion_tokens, prompt_tokens + completion_tokens,
                cached_tokens, cached_tokens, reasoning_tokens,
                num_retractions, cached_tokens, cached_tokens,
                ttft_ms, ttft_ms, ttft_ms, ttft_ms,
                prefill_tps, decode_ms, decode_ms,
                decode_tok_s, decode_tok_s, decode_tok_s, avg_accept);
            out += ubuf;
            gl_http_send_json_ex(client_fd, 200, "OK", out, wire_v2);
        }
    }
};

#ifndef GLIMMER_SERVE_NO_MAIN
/* ---- Main Entry Point (CLI --prompt OR OpenAI HTTP Server) --------------- */
int main(int argc, char **argv) {
#if defined(PSIONIC_SANDBOX_HEADER) && !defined(_WIN32)
    if (psionic_sandbox_has_trap_flag(argc, argv)) {
        return psionic_sandbox_run_trap_selftest("psionic-glimmer-serve");
    }
#endif
    GlMetalConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.max_seq = 0;
    cfg.prefill_chunk = 0;
    cfg.draft_k = -1;
    cfg.verbose = 1;

    std::string host = "127.0.0.1";
    int port = 8096;
    std::string model_id = "local/muse-glimmer-1.5";
    std::string cli_prompt;
    std::vector<std::string> cli_images;
    std::vector<std::string> cli_videos;
    std::string default_effort = "high";
    int cli_max_tokens = 256;
    float cli_temp = 0.0f;
    bool no_dflash = false;
    bool no_mmproj = false;
    bool zdr_mode = false;
    int64_t parent_pid = 0;
    std::string qz_dump_path;
    std::string build_pg15a_dir;
    double pg15a_scale = 0.72;

    auto parse_global_kv_str = [](const char *s) -> int {
        if (!s || !s[0] || strcmp(s, "auto") == 0) return 0;
        if (strcmp(s, "bf16") == 0 || strcmp(s, "f16") == 0 || strcmp(s, "fp16") == 0) return 1;
        if (strcmp(s, "nvfp4") == 0) return 2;
        if (strcmp(s, "fq4") == 0 || strcmp(s, "fractional_q4") == 0 || strcmp(s, "int4") == 0) return 3;
        return -1;
    };

    if (const char *em = getenv("PSIONIC_GLIMMER_MODEL"))     { if (em[0]) cfg.model_path  = em; }
    if (const char *ed = getenv("PSIONIC_GLIMMER_DFLASH"))    { if (ed[0]) cfg.dflash_path = ed; }
    if (const char *ev = getenv("PSIONIC_GLIMMER_MMPROJ"))    { if (ev[0]) cfg.mmproj_path = ev; }
    if (const char *el = getenv("PSIONIC_GLIMMER_LORA"))      { if (el[0]) cfg.lora_path   = el; }
    if (const char *ek = getenv("PSIONIC_GLIMMER_GLOBAL_KV")) {
        int kv_m = parse_global_kv_str(ek);
        if (kv_m >= 0) cfg.global_kv_mode = kv_m;
    }

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if ((strcmp(a, "--model") == 0 || strcmp(a, "-m") == 0) && i + 1 < argc) cfg.model_path = argv[++i];
        else if ((strcmp(a, "--dflash2") == 0 || strcmp(a, "--dflash") == 0) && i + 1 < argc) cfg.dflash_path = argv[++i];
        else if (strcmp(a, "--mmproj") == 0 && i + 1 < argc) cfg.mmproj_path = argv[++i];
        else if (strcmp(a, "--no-mmproj") == 0) no_mmproj = true;
        else if (strcmp(a, "--lora") == 0 && i + 1 < argc) cfg.lora_path = argv[++i];
        else if (strcmp(a, "--global-kv") == 0 && i + 1 < argc) {
            int kv_m = parse_global_kv_str(argv[++i]);
            if (kv_m < 0) {
                fprintf(stderr, "error: invalid --global-kv '%s' (expected auto|bf16|nvfp4|fq4)\n", argv[i]);
                return 2;
            }
            cfg.global_kv_mode = kv_m;
        }
        else if (strcmp(a, "--kernels") == 0 && i + 1 < argc) cfg.kernels_path = argv[++i];
        else if (strcmp(a, "--host") == 0 && i + 1 < argc) host = argv[++i];
        else if ((strcmp(a, "--port") == 0 || strcmp(a, "-p") == 0) && i + 1 < argc) port = atoi(argv[++i]);
        else if ((strcmp(a, "--max-seq") == 0 || strcmp(a, "--max-ctx") == 0 || strcmp(a, "--ctx-size") == 0) && i + 1 < argc) cfg.max_seq = atoi(argv[++i]);
        else if (strcmp(a, "--max-slots") == 0 && i + 1 < argc) { (void)argv[++i]; /* single-slot engine */ }
        else if (strcmp(a, "--auto-prefix-cache") == 0) { /* enabled by default */ }
        else if (strcmp(a, "--zdr") == 0 || strcmp(a, "--confidential") == 0) { zdr_mode = true; }
        else if (strcmp(a, "--prefill-chunk") == 0 && i + 1 < argc) cfg.prefill_chunk = atoi(argv[++i]);
        else if (strcmp(a, "--draft-k") == 0 && i + 1 < argc) cfg.draft_k = atoi(argv[++i]);
        else if (strcmp(a, "--no-dflash") == 0) { no_dflash = true; cfg.draft_k = 0; }
        else if (strcmp(a, "--model-id") == 0 && i + 1 < argc) model_id = argv[++i];
        else if (strcmp(a, "--prompt") == 0 && i + 1 < argc) cli_prompt = argv[++i];
        else if (strcmp(a, "--image") == 0 && i + 1 < argc) cli_images.push_back(argv[++i]);
        else if (strcmp(a, "--video") == 0 && i + 1 < argc) cli_videos.push_back(argv[++i]);
        else if (strcmp(a, "--max-tokens") == 0 && i + 1 < argc) cli_max_tokens = atoi(argv[++i]);
        else if (strcmp(a, "--temp") == 0 && i + 1 < argc) cli_temp = (float)atof(argv[++i]);
        else if (strcmp(a, "--effort") == 0 && i + 1 < argc) default_effort = argv[++i];
        else if (strcmp(a, "--qz-dump") == 0 && i + 1 < argc) qz_dump_path = argv[++i];
        else if (strcmp(a, "--build-pg15a") == 0 && i + 1 < argc) build_pg15a_dir = argv[++i];
        else if (strcmp(a, "--pg15a-scale") == 0 && i + 1 < argc) pg15a_scale = atof(argv[++i]);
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
                "Usage: psionic-glimmer-serve --model PATH [options]\n"
                "  --model PATH        Muse-Glimmer-1.5 GGUF file or Safetensors directory (Q4_K / NVFP4 / INT4 / BF16)\n"
                "  --dflash2 PATH      DFlash-2 assistant GGUF file or Safetensors directory\n"
                "  --mmproj PATH       Optional mmproj-Muse-Glimmer-1.5-30B-INT4.gguf (auto-discovered if adjacent)\n"
                "  --no-mmproj         Disable automatic adjacent mmproj discovery\n"
                "  --lora PATH         Optional PG15A surgical LoRA safetensors file/directory\n"
                "  --global-kv MODE    Global KV cache format: auto|bf16|nvfp4|fq4 (default auto)\n"
                "  --kernels PATH      Path to glimmer-kernels.metal / glimmer-kernels-cuda.ptxb\n"
                "  --host ADDR         Bind host (default 127.0.0.1)\n"
                "  --port PORT         Bind port (default 8096)\n"
                "  --parent-pid PID    Exit cleanly when parent process PID exits\n"
                "  --max-seq N         Max Global KV context length (default 32768)\n"
                "  --max-ctx N         Alias for --max-seq\n"
                "  --max-slots N       Slot cap (single-slot engine; accepts 1)\n"
                "  --auto-prefix-cache Enable automatic system+turn KV prefix cache\n"
                "  --zdr               Zero-data-retention confidential serving mode\n"
                "  --prefill-chunk N   Prefill batch size (default 256/512)\n"
                "  --draft-k N         DFlash-2 draft tokens per step 0..15 (default auto=15)\n"
                "  --no-dflash         Disable DFlash-2 speculative decoding\n"
                "  --model-id ID       Served model ID (default local/muse-glimmer-1.5)\n"
                "  --prompt TEXT       Run one-shot CLI generation and exit\n"
                "  --image PATH|URI    Attach image file or data: URI for --prompt (repeatable)\n"
                "  --video PATH|URI    Attach YUV4MPEG2/MJPEG video file or data: URI for --prompt (repeatable)\n"
                "  --max-tokens N      Max tokens for --prompt (default 256)\n"
                "  --temp F            Temperature for --prompt (default 0.0 greedy)\n"
                "  --effort LEVEL      Default reasoning effort: low|medium|high|xhigh (default high)\n"
                "  --qz-dump PATH      Write 64-position full-202K-vocab GLQZ v1 golden logit dump and exit\n"
                "  --build-pg15a DIR   Harvest 5-domain Null(U_0.88) + build PG15A L14..L38 LoRA in DIR and exit\n"
                "  --pg15a-scale F     Gain multiplier for --build-pg15a (default 1.0)\n"
                "  --test-confinement-trap  Run post-init OS confinement red-team self-test and exit\n");
            return 0;
        } else {
            fprintf(stderr, "error: unknown option '%s' (use --help)\n", a);
            return 2;
        }
    }

    static char resolved_model[1024];
    static char resolved_mmproj[1024];
    if (!cfg.model_path || !cfg.model_path[0]) {
        const char *home = getenv("HOME");
        if (home && home[0]) {
            snprintf(resolved_model, sizeof(resolved_model),
                     "%s/.openagents/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", home);
            cfg.model_path = resolved_model;
        } else {
            fprintf(stderr, "error: --model PATH is required\n");
            return 2;
        }
    } else {
        struct stat st;
        if (stat(cfg.model_path, &st) == 0 && S_ISDIR(st.st_mode)) {
            char st_idx[1024], st_one[1024], gguf_cand[1024];
            snprintf(st_idx, sizeof(st_idx), "%s/model.safetensors.index.json", cfg.model_path);
            snprintf(st_one, sizeof(st_one), "%s/model.safetensors", cfg.model_path);
            snprintf(gguf_cand, sizeof(gguf_cand), "%s/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", cfg.model_path);
            struct stat st2;
            if (stat(st_idx, &st2) != 0 && stat(st_one, &st2) != 0 && stat(gguf_cand, &st2) == 0) {
                snprintf(resolved_model, sizeof(resolved_model), "%s", gguf_cand);
                cfg.model_path = resolved_model;
            }
        }
    }
    if (no_dflash) cfg.dflash_path = nullptr;
    if (no_mmproj) {
        cfg.mmproj_path = nullptr;
    } else if (!cfg.mmproj_path || !cfg.mmproj_path[0]) {
        /* Auto-discover adjacent mmproj-Muse-Glimmer-1.5-30B-INT4.gguf when loading GGUF */
        struct stat st_m;
        if (stat(cfg.model_path, &st_m) == 0 && !S_ISDIR(st_m.st_mode)) {
            const char *slash = strrchr(cfg.model_path, '/');
            if (slash) {
                size_t dlen = (size_t)(slash - cfg.model_path);
                if (dlen + 48 < sizeof(resolved_mmproj)) {
                    memcpy(resolved_mmproj, cfg.model_path, dlen);
                    snprintf(resolved_mmproj + dlen, sizeof(resolved_mmproj) - dlen,
                             "/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf");
                    struct stat st_mm;
                    if (stat(resolved_mmproj, &st_mm) == 0 && S_ISREG(st_mm.st_mode)) {
                        cfg.mmproj_path = resolved_mmproj;
                    }
                }
            }
        }
    }

    PsionicParentWatch parent_watch;
    memset(&parent_watch, 0, sizeof(parent_watch));
    if (parent_pid > 0) {
        if (psionic_parent_watch_start(&parent_watch, parent_pid, gl_on_parent_exit, nullptr) != 0) {
            fprintf(stderr, "error: invalid or unwatchable --parent-pid %lld\n", (long long)parent_pid);
            return 2;
        }
        if (g_gl_stop || psionic_parent_watch_triggered(&parent_watch)) {
            psionic_parent_watch_stop(&parent_watch);
            return 0;
        }
    }

    /* Pre-read any CLI --image / --video files into base64 data: URIs before entering sandbox */
    std::vector<std::string> cli_image_uris;
    std::vector<std::string> cli_video_uris;
    for (const auto &ip : cli_images) {
        std::string u, e;
        if (!gl_file_to_data_uri(ip, false, u, e)) {
            psionic_parent_watch_stop(&parent_watch);
            fprintf(stderr, "error: %s\n", e.c_str());
            return 2;
        }
        cli_image_uris.push_back(std::move(u));
    }
    for (const auto &vp : cli_videos) {
        std::string u, e;
        if (!gl_file_to_data_uri(vp, true, u, e)) {
            psionic_parent_watch_stop(&parent_watch);
            fprintf(stderr, "error: %s\n", e.c_str());
            return 2;
        }
        cli_video_uris.push_back(std::move(u));
    }

    char err[512] = {0};
    GlMetalEngine *eng = gl_metal_open(&cfg, err, sizeof(err));
    if (!eng) {
        psionic_parent_watch_stop(&parent_watch);
        fprintf(stderr, "error: gl_metal_open failed: %s\n", err);
        return 1;
    }
    {
        GlMetalInfo open_info;
        gl_metal_info(eng, &open_info);
        if (open_info.max_seq > 0) cfg.max_seq = open_info.max_seq;
    }

    if (!qz_dump_path.empty()) {
        int rc = gl_run_qz_dump(eng, qz_dump_path.c_str());
        gl_metal_close(eng);
        psionic_parent_watch_stop(&parent_watch);
        return rc;
    }
    if (!build_pg15a_dir.empty()) {
        int rc = gl_run_build_pg15a(eng, build_pg15a_dir.c_str(), pg15a_scale);
        gl_metal_close(eng);
        psionic_parent_watch_stop(&parent_watch);
        return rc;
    }

    GlVisionCache vision_cache;

    /* One-shot CLI mode */
    if (!cli_prompt.empty()) {
        GlJVal msgs_arr;
        msgs_arr.type = GLJ_ARR;
        GlJVal umsg;
        umsg.type = GLJ_OBJ;
        GlJVal r_val; r_val.type = GLJ_STR; r_val.sval = "user";
        GlJVal c_val;
        if (cli_image_uris.empty() && cli_video_uris.empty()) {
            c_val.type = GLJ_STR;
            c_val.sval = cli_prompt;
        } else {
            c_val.type = GLJ_ARR;
            for (const auto &iu : cli_image_uris) {
                GlJVal p; p.type = GLJ_OBJ;
                GlJVal t; t.type = GLJ_STR; t.sval = "image_url";
                GlJVal uo; uo.type = GLJ_OBJ;
                GlJVal us; us.type = GLJ_STR; us.sval = iu;
                uo.obj.emplace_back("url", std::move(us));
                p.obj.emplace_back("type", std::move(t));
                p.obj.emplace_back("image_url", std::move(uo));
                c_val.arr.push_back(std::move(p));
            }
            for (const auto &vu : cli_video_uris) {
                GlJVal p; p.type = GLJ_OBJ;
                GlJVal t; t.type = GLJ_STR; t.sval = "video_url";
                GlJVal uo; uo.type = GLJ_OBJ;
                GlJVal us; us.type = GLJ_STR; us.sval = vu;
                uo.obj.emplace_back("url", std::move(us));
                p.obj.emplace_back("type", std::move(t));
                p.obj.emplace_back("video_url", std::move(uo));
                c_val.arr.push_back(std::move(p));
            }
            GlJVal tp; tp.type = GLJ_OBJ;
            GlJVal tt; tt.type = GLJ_STR; tt.sval = "text";
            GlJVal tx; tx.type = GLJ_STR; tx.sval = cli_prompt;
            tp.obj.emplace_back("type", std::move(tt));
            tp.obj.emplace_back("text", std::move(tx));
            c_val.arr.push_back(std::move(tp));
        }
        umsg.obj.emplace_back("role", std::move(r_val));
        umsg.obj.emplace_back("content", std::move(c_val));
        msgs_arr.arr.push_back(std::move(umsg));

        std::vector<uint32_t> prompt_toks;
        GlToolSchemaMap schemas;
        GlPromptVision cli_vis;
        gl_build_atem_prompt(eng, &msgs_arr, nullptr, nullptr, default_effort, prompt_toks, schemas,
                             false, &vision_cache, &cli_vis);
        if (cli_vis.failed) {
            fprintf(stderr, "error: vision encode failed: %s\n", cli_vis.err_msg.c_str());
            gl_metal_close(eng);
            return 1;
        }

        double pf0 = gl_now_ms(), gsec = 0.0;
        const int32_t *vpm = (cli_vis.n_vis_toks > 0) ? cli_vis.pos_map.data() : nullptr;
        const float *veb = (cli_vis.n_vis_toks > 0) ? cli_vis.embeds_f32.data() : nullptr;
        if (gl_metal_forward_vision_cb(eng, prompt_toks.data(), (int)prompt_toks.size(),
                                       vpm, veb, cli_vis.n_vis_toks,
                                       1, nullptr, nullptr, &gsec, err, sizeof(err)) != 0) {
            fprintf(stderr, "error: prefill failed: %s\n", err);
            gl_metal_close(eng);
            return 1;
        }
        double pf_ms = gl_now_ms() - pf0;
        fprintf(stderr, "[glimmer] prefill %zu tok in %.1f ms (%.1f tok/s)\n",
                prompt_toks.size(), pf_ms, (double)prompt_toks.size() * 1000.0 / (pf_ms > 0.01 ? pf_ms : 0.01));

        uint64_t rng = (uint64_t)time(nullptr) ^ 0x676c696d6d6572ULL;
        GlAtemEmitter em;
        em.stream = false;
        em.schemas = &schemas;
        size_t printed_reason = 0, printed_content = 0;
        bool in_think_print = false;

        auto flush_cli = [&]() {
            if (em.all_reasoning.size() > printed_reason) {
                if (!in_think_print) { fwrite("<think>\n", 1, 8, stdout); in_think_print = true; }
                fwrite(em.all_reasoning.data() + printed_reason, 1, em.all_reasoning.size() - printed_reason, stdout);
                printed_reason = em.all_reasoning.size();
                fflush(stdout);
            }
            if (em.all_content.size() > printed_content) {
                if (in_think_print) { fwrite("\n</think>\n", 1, 10, stdout); in_think_print = false; }
                fwrite(em.all_content.data() + printed_content, 1, em.all_content.size() - printed_content, stdout);
                printed_content = em.all_content.size();
                fflush(stdout);
            }
        };

    double d0 = gl_now_ms();
        int spec_steps = 0, spec_acc = 0;
        if (cli_max_tokens > 0) {
            GlMetalInfo cinfo;
            gl_metal_info(eng, &cinfo);
            const bool use_spec_cli = (cinfo.draft_k > 0);
#if defined(GL_HAS_COAX_CONFIG)
            const int ng_cap = 16384;
            std::vector<uint64_t> ng_keys(use_spec_cli ? 3 * ng_cap : 0, 0);
            std::vector<uint32_t> ng_refs(use_spec_cli ? 3 * ng_cap : 0, 0);
            std::vector<int32_t>  ctx_s32;
            size_t idx_cur = 0;
            int ng_cooldown = 0;
            if (use_spec_cli) {
                ctx_s32.reserve(prompt_toks.size() + (size_t)cli_max_tokens + 16);
                for (uint32_t pt : prompt_toks) {
                    ctx_s32.push_back((pt == GL_TOK_EOT || pt == GL_TOK_EOM || pt >= 200000u) ? -1 : (int32_t)pt);
                }
                int32_t dummy = 0;
                coax_rv_s32 vtok = { ctx_s32.data(), (int64_t)ctx_s32.size() };
                coax_rv_s32 voth = { &dummy, 0 };
                coax_v_u64  vk   = { ng_keys.data(), (int64_t)ng_keys.size() };
                coax_v_u32  vr   = { ng_refs.data(), (int64_t)ng_refs.size() };
                (void)q4_ngram_index_span(vtok, voth, 0, (int64_t)ctx_s32.size(), false, vk, vr, ng_cap);
                idx_cur = ctx_s32.size() > 5 ? ctx_s32.size() - 5 : 0;
            }
#endif
            uint32_t cur_tok = gl_metal_sample(eng, cli_temp, 0, 1.0f, 0.005f, &rng);
            bool stopped = em.on_token(cur_tok, eng);
            flush_cli();
            while (!stopped && em.completion_tokens < cli_max_tokens) {
                int rem = cli_max_tokens - em.completion_tokens;
                uint32_t out_toks[128] = {0};
                int acc = 0;
                double step_gs = 0.0;
                int n_new = 0;
#if defined(GL_HAS_COAX_CONFIG)
                uint32_t ext_drafts[127] = {0};
                int n_ext = 0;
                if (use_spec_cli && rem > 1) {
                    ctx_s32.push_back((cur_tok == GL_TOK_EOT || cur_tok == GL_TOK_EOM || cur_tok >= 200000u) ? -1 : (int32_t)cur_tok);
                    int32_t dummy = 0, out8[8] = {0};
                    coax_rv_s32 vctx = { ctx_s32.data(), (int64_t)ctx_s32.size() };
                    coax_rv_s32 vws  = { &dummy, 0 };
                    coax_rv_u64 vk   = { ng_keys.data(), (int64_t)ng_keys.size() };
                    coax_rv_u32 vr   = { ng_refs.data(), (int64_t)ng_refs.size() };
                    coax_v_s32  vo   = { out8, 8 };
                    coax_t_Q4NgramProposal pr = q4_ngram_propose(vctx, vws, vk, vr, ng_cap, 8, true, vo);
                    if (pr.count == 0) {
                        coax_t_Q4NgramProposal pr2 = q4_ngram_propose(vctx, vws, vk, vr, ng_cap, 8, false, vo);
                        if (pr2.count > 0 && pr2.matched_n >= 4) pr = pr2;
                    }
                    int exact_m = 0;
                    if (pr.count > 0) {
                        int64_t ci = (int64_t)ctx_s32.size() - 1;
                        int64_t si = pr.match_pos;
                        int64_t slim = (int64_t)ctx_s32.size() - 1;
                        while (exact_m < 64 && ci >= 0 && si >= 0 && si < slim) {
                            int32_t cv = ctx_s32[(size_t)ci];
                            int32_t sv = ctx_s32[(size_t)si];
                            if (cv < 0 || sv < 0 || cv != sv) break;
                            exact_m++;
                            ci--;
                            si--;
                        }
                    }
                    bool allow_ng = (pr.count > 0) &&
                        (cinfo.dflash_ready ? (ng_cooldown == 0 && exact_m >= 16 && pr.unique)
                                            : (ng_cooldown == 0));
                    if (allow_ng) {
                        int cap_ext = (exact_m >= 16) ? 63 : 15;
                        int max_ext = std::min(cap_ext, rem - 1);
                        int64_t mpos = pr.match_pos;
                        int64_t lim = (int64_t)ctx_s32.size() - 1;
                        while (n_ext < max_ext && mpos + 1 + n_ext < lim) {
                            int32_t tk = ctx_s32[(size_t)(mpos + 1 + n_ext)];
                            if (tk < 0 || tk == (int32_t)GL_TOK_EOT || tk == (int32_t)GL_TOK_EOM || tk >= 200000) break;
                            ext_drafts[n_ext++] = (uint32_t)tk;
                        }
                        if (n_ext > 15 && n_ext < 36) n_ext = 15;
                        int min_need = cinfo.dflash_ready ? 12 : 4;
                        if (n_ext < min_need && n_ext < rem - 1) n_ext = 0;
                    }
                    ctx_s32.pop_back();
                }
                if (n_ext > 0) {
                    n_new = gl_metal_step_ext_drafts(eng, cur_tok, ext_drafts, n_ext, cli_temp, 0, 1.0f, 0.005f,
                                                     &rng, out_toks, &acc, &step_gs, err, sizeof(err));
                    if (acc <= 4) ng_cooldown = cinfo.dflash_ready ? 8 : 2;
                    else ng_cooldown = 0;
                } else
#endif
                {
#if defined(GL_HAS_COAX_CONFIG)
                    if (ng_cooldown > 0) ng_cooldown--;
#endif
                    n_new = gl_metal_step_spec(eng, cur_tok, rem, cli_temp, 0, 1.0f, 0.005f, &rng,
                                               out_toks, &acc, &step_gs, err, sizeof(err));
                }
                if (n_new <= 0) {
                    fprintf(stderr, "\nerror: decode failed: %s\n", err);
                    break;
                }
                gsec += step_gs;
                spec_steps++;
                spec_acc += acc;
                int committed_from_out = n_new - 1;
                for (int k = 0; k < n_new; k++) {
                    bool done = em.on_token(out_toks[k], eng);
                    flush_cli();
                    if (done) {
                        if (k < acc) { gl_metal_trim_spec(eng, k); committed_from_out = k; }
                        stopped = true;
                        break;
                    }
                    if (em.completion_tokens >= cli_max_tokens) {
                        if (k + 1 < acc) { gl_metal_trim_spec(eng, k + 1); committed_from_out = k + 1; }
                        stopped = true;
                        break;
                    }
                }
#if defined(GL_HAS_COAX_CONFIG)
                if (use_spec_cli) {
                    ctx_s32.push_back((cur_tok == GL_TOK_EOT || cur_tok == GL_TOK_EOM || cur_tok >= 200000u) ? -1 : (int32_t)cur_tok);
                    for (int j = 0; j < committed_from_out; j++) {
                        uint32_t ot = out_toks[j];
                        ctx_s32.push_back((ot == GL_TOK_EOT || ot == GL_TOK_EOM || ot >= 200000u) ? -1 : (int32_t)ot);
                    }
                    int32_t dummy = 0;
                    coax_rv_s32 vtok = { ctx_s32.data(), (int64_t)ctx_s32.size() };
                    coax_rv_s32 voth = { &dummy, 0 };
                    coax_v_u64  vk   = { ng_keys.data(), (int64_t)ng_keys.size() };
                    coax_v_u32  vr   = { ng_refs.data(), (int64_t)ng_refs.size() };
                    (void)q4_ngram_index_span(vtok, voth, (int64_t)idx_cur, (int64_t)ctx_s32.size(), false, vk, vr, ng_cap);
                    idx_cur = ctx_s32.size() > 5 ? ctx_s32.size() - 5 : 0;
                }
#endif
                if (stopped) break;
                cur_tok = out_toks[n_new - 1];
            }
        }
        em.flush_utf8_for_state();
        flush_cli();
        if (in_think_print) fwrite("\n</think>", 1, 9, stdout);
        fputc('\n', stdout);
        double d_ms = gl_now_ms() - d0;
        GlMetalInfo minfo;
        gl_metal_info(eng, &minfo);
        fprintf(stderr, "[glimmer] decode %d tok in %.1f ms (%.2f tok/s, steps=%d, draft_k=%d, avg_accept=%.2f tok/step)\n",
                em.completion_tokens, d_ms,
                em.completion_tokens > 0 ? (double)em.completion_tokens * 1000.0 / (d_ms > 0.01 ? d_ms : 0.01) : 0.0,
                spec_steps, minfo.draft_k,
                spec_steps > 0 ? 1.0 + (double)spec_acc / (double)spec_steps : 1.0);
        gl_metal_close(eng);
        return 0;
    }

    /* HTTP Server mode (use sigaction without SA_RESTART so SIGTERM wakes accept() immediately) */
    {
        struct sigaction sa_stop;
        memset(&sa_stop, 0, sizeof(sa_stop));
        sa_stop.sa_handler = gl_on_signal;
        sigemptyset(&sa_stop.sa_mask);
        sa_stop.sa_flags = 0;
        sigaction(SIGINT, &sa_stop, nullptr);
        sigaction(SIGTERM, &sa_stop, nullptr);
    }
    signal(SIGPIPE, SIG_IGN);

    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) { perror("socket"); gl_metal_close(eng); return 1; }
    int opt = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host.c_str(), &sa.sin_addr) != 1) {
        fprintf(stderr, "error: invalid bind host %s\n", host.c_str());
        close(lfd); gl_metal_close(eng); return 1;
    }
    if (bind(lfd, (struct sockaddr *)&sa, sizeof(sa)) != 0) {
        perror("bind"); close(lfd); gl_metal_close(eng); return 1;
    }
    if (listen(lfd, 16) != 0) {
        perror("listen"); psionic_parent_watch_stop(&parent_watch); close(lfd); gl_metal_close(eng); return 1;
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
        const char *aux_ro = (cfg.dflash_path && cfg.dflash_path[0]) ? cfg.dflash_path : cfg.mmproj_path;
        char sb_err[256] = {0};
        if (psionic_sandbox_enter_sidecar(cfg.model_path, aux_ro, nullptr, sb_err, sizeof(sb_err)) != 0) {
            fprintf(stderr, "error: post-init confinement failed: %s\n", sb_err);
            psionic_parent_watch_stop(&parent_watch);
            close(lfd);
            gl_metal_close(eng);
            return 1;
        }
    }
#endif
    {
        GlMetalInfo boot_info;
        gl_metal_info(eng, &boot_info);
        const char *wm_s = (boot_info.weight_mode == 1) ? "nvfp4"
                         : (boot_info.weight_mode == 2) ? "fq4"
                         : (boot_info.weight_mode == 3) ? "bf16" : "q4_k";
        const char *kv_s = (boot_info.global_kv_mode == 1) ? "nvfp4"
                         : (boot_info.global_kv_mode == 2) ? "fq4_gs32" : "bf16";
        fprintf(stderr,
                "[glimmer] listening on http://%s:%d/v1 (model=%s, weights=%s, glb_kv=%s, max_seq=%d, dflash=%s, draft_k=%d, vision=%s, lora=%s, zdr=%s)\n",
                host.c_str(), bound_port, model_id.c_str(), wm_s, kv_s, boot_info.max_seq,
                boot_info.dflash_ready ? "ready" : "off", boot_info.draft_k,
                boot_info.vision_ready ? "ready" : "off",
                boot_info.lora_ready ? "ready" : "off",
                zdr_mode ? "true" : "false");
    }

    struct GlSnapLruEntry {
        GlStateSnap           *snap;
        std::vector<uint32_t>  tokens;
        std::vector<GlVisSpan> vis_spans;
        uint64_t               last_used;
        size_t                 approx_bytes;
    };
    std::mutex infer_mu;
    std::vector<uint32_t>  cached_tokens;
    std::vector<GlVisSpan> cached_vis_spans;
    std::vector<GlSnapLruEntry> snap_lru;
    uint64_t snap_lru_clock = 1;
    std::atomic<uint64_t> req_seq{1};
    std::atomic<uint64_t> gpu_step_heartbeat{0};
    gl_metal_set_vision_progress_cb(
        eng,
        [](void *ctx) {
            if (ctx) static_cast<std::atomic<uint64_t> *>(ctx)->fetch_add(1, std::memory_order_relaxed);
        },
        &gpu_step_heartbeat
    );
    std::atomic<uint64_t> cache_dev_hits{0};
    std::atomic<uint64_t> cache_dev_toks{0};
    std::atomic<uint64_t> cache_evictions{0};

    auto slice_vis_spans = [](const std::vector<GlVisSpan> &src, size_t n_toks) {
        std::vector<GlVisSpan> out;
        for (const auto &sp : src) {
            if (sp.end_pos <= n_toks) out.push_back(sp);
        }
        return out;
    };

    struct GlCorpusEntry {
        std::string          corpus_id;
        std::vector<int32_t> packed_tokens;
        int                  token_count = 0;
        int                  documents = 0;
    };
    std::mutex corpus_mu;
    std::vector<GlCorpusEntry> ext_corpora;
    std::vector<int32_t>       ext_flat_tokens;

    auto rebuild_ext_flat_locked = [&]() {
        size_t tot = 0;
        for (const auto &c : ext_corpora) tot += c.packed_tokens.size();
        ext_flat_tokens.clear();
        ext_flat_tokens.reserve(tot);
        for (const auto &c : ext_corpora) {
            ext_flat_tokens.insert(ext_flat_tokens.end(), c.packed_tokens.begin(), c.packed_tokens.end());
        }
    };

    auto snap_lru_put = [&](const uint32_t *toks_ptr, size_t n_toks, const std::vector<GlVisSpan> &req_spans) {
        if (!toks_ptr || n_toks == 0 || gl_metal_pos(eng) != (int)n_toks) return;
        std::vector<GlVisSpan> p_spans = slice_vis_spans(req_spans, n_toks);
        for (auto &ent : snap_lru) {
            if (ent.tokens.size() == n_toks &&
                memcmp(ent.tokens.data(), toks_ptr, n_toks * sizeof(uint32_t)) == 0 &&
                gl_vis_clamp_lcp(ent.vis_spans, p_spans, n_toks) == n_toks) {
                ent.last_used = ++snap_lru_clock;
                return;
            }
        }
        GlStateSnap *ns = gl_metal_snap_save(eng);
        if (!ns) return;
        GlMetalInfo mi;
        gl_metal_info(eng, &mi);
        size_t per_glb_tok = (size_t)mi.n_global_layers * (size_t)mi.n_kv_heads * 128u * 4u;
        size_t approx = 220ull * 1024ull * 1024ull + n_toks * per_glb_tok;
        const size_t max_host_bytes = 512ull * 1024ull * 1024ull;
        auto total_bytes = [&]() {
            size_t s = 0;
            for (const auto &e : snap_lru) s += e.approx_bytes;
            return s;
        };
        while (!snap_lru.empty() && (snap_lru.size() >= 4 || total_bytes() + approx > max_host_bytes)) {
            size_t victim = 0;
            for (size_t i = 1; i < snap_lru.size(); i++) {
                if (snap_lru[i].last_used < snap_lru[victim].last_used) victim = i;
            }
            gl_metal_snap_free(snap_lru[victim].snap);
            snap_lru.erase(snap_lru.begin() + (ptrdiff_t)victim);
            cache_evictions.fetch_add(1, std::memory_order_relaxed);
        }
        GlSnapLruEntry ne;
        ne.snap = ns;
        ne.tokens.assign(toks_ptr, toks_ptr + n_toks);
        ne.vis_spans = std::move(p_spans);
        ne.last_used = ++snap_lru_clock;
        ne.approx_bytes = approx;
        snap_lru.push_back(std::move(ne));
    };

    auto snap_lru_best = [&](const std::vector<uint32_t> &ptoks,
                             const std::vector<GlVisSpan> &req_spans,
                             size_t max_len) -> GlSnapLruEntry * {
        GlSnapLruEntry *best = nullptr;
        for (auto &ent : snap_lru) {
            size_t elen = ent.tokens.size();
            if (elen == 0 || elen > max_len || elen > ptoks.size()) continue;
            if (best && elen <= best->tokens.size()) continue;
            if (memcmp(ptoks.data(), ent.tokens.data(), elen * sizeof(uint32_t)) == 0 &&
                gl_vis_clamp_lcp(ent.vis_spans, req_spans, elen) == elen) {
                best = &ent;
            }
        }
        return best;
    };

    struct PrefillPingCtx {
        int fd;
        bool stream;
        bool alive;
        int base_done = 0;
        int grand_total = 0;
        int cached_hit = 0;
        std::atomic<uint64_t> *hb = nullptr;
    };
    PsionicAbortRegistry abort_reg;
    psionic_abort_reg_init(&abort_reg);
    struct GlAbortGuard {
        PsionicAbortRegistry *reg;
        int tok;
        GlAbortGuard(PsionicAbortRegistry *r, const char *crid) : reg(r), tok(psionic_abort_reg_enter(r, nullptr, crid, nullptr)) {}
        ~GlAbortGuard() { psionic_abort_reg_leave(reg, tok); }
    };
    auto prefill_ping = [](int done, int total, void *vctx) -> int {
        if (g_gl_stop || psionic_abort_tls_should_abort()) return 1;
        PrefillPingCtx *ctx = (PrefillPingCtx *)vctx;
        if (done > 0 && ctx->hb) {
            ctx->hb->fetch_add(1, std::memory_order_relaxed);
        }
        if (!ctx->stream) return 0;
        int rep_done = ctx->base_done + done;
        int rep_tot = (ctx->grand_total > 0) ? ctx->grand_total : total;
        char note[160];
        int n = snprintf(note, sizeof(note),
                         ": oa-status {\"phase\":\"prefill\",\"done\":%d,\"total\":%d,\"cached\":%d}\n\n",
                         rep_done, rep_tot, ctx->cached_hit);
        if (!gl_http_send_all(ctx->fd, note, (size_t)n)) {
            ctx->alive = false;
            return 1;
        }
        return 0;
    };

    while (!g_gl_stop) {
        int cfd = accept(lfd, nullptr, nullptr);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        int nodelay = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        std::thread([&, cfd]() {
            std::string method, path, query, raw_hdrs, body;
            if (!gl_http_read_request(cfd, method, path, query, raw_hdrs, body)) {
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
                gl_http_send_all(cfd, cors, strlen(cors));
                close(cfd);
                return;
            }

            if (method == "GET" && (path == "/health" || path == "/v1/health" || path == "/healthz")) {
                GlMetalInfo info;
                gl_metal_info(eng, &info);
                const char *wm_s = (info.weight_mode == 1) ? "nvfp4"
                                 : (info.weight_mode == 2) ? "fq4"
                                 : (info.weight_mode == 3) ? "bf16" : "q4_k";
                const char *kv_s = (info.global_kv_mode == 1) ? "nvfp4"
                                 : (info.global_kv_mode == 2) ? "fq4_gs32" : "bf16";
                int live_inf = psionic_abort_reg_in_flight(&abort_reg);
                int draining = psionic_abort_reg_draining(&abort_reg);
                int act_slots = live_inf > 0 ? 1 : 0;
                int queued_reqs = live_inf > 1 ? (live_inf - 1) : 0;
                int64_t fb_gpu = (int64_t)(info.weights_bytes + info.state_bytes);
                PsionicResidencySnapshot rsnap;
                psionic_sample_residency_with_peak(&abort_reg.peak_footprint_bytes, fb_gpu, &rsnap);
                char rfields[320];
                (void)psionic_format_residency_fields_json(rfields, sizeof(rfields), live_inf, draining, &rsnap);
                std::string esc_model;
                glj_escape(esc_model, model_id);
                char hbuf[1280];
                snprintf(hbuf, sizeof(hbuf),
                    "{\"ok\":true,\"status\":\"ok\",\"model\":\"%s\",\"model_id\":\"%s\","
                    "\"weight_mode\":\"%s\",\"global_kv_mode\":\"%s\","
                    "\"dflash_ready\":%s,\"draft_k\":%d,\"vision_ready\":%s,\"lora_ready\":%s,"
                    "\"zdr\":%s,\"active_slots\":%d,\"queued_requests\":%d,"
                    "\"max_ctx\":%d,\"max_slots\":1%s}",
                    esc_model.c_str(), esc_model.c_str(),
                    wm_s, kv_s,
                    info.dflash_ready ? "true" : "false", info.draft_k,
                    info.vision_ready ? "true" : "false", info.lora_ready ? "true" : "false",
                    zdr_mode ? "true" : "false", act_slots, queued_reqs,
                    info.max_seq, rfields);
                gl_http_send_json(cfd, 200, "OK", hbuf);
                close(cfd);
                return;
            }

            if (method == "POST" && path == "/v1/abort") {
                if (!psionic_peer_is_loopback(cfd)) {
                    gl_http_send_json(cfd, 403, "Forbidden",
                        "{\"error\":{\"message\":\"POST /v1/abort requires loopback client\",\"type\":\"permission_error\"}}");
                    close(cfd);
                    return;
                }
                int abort_all = 0;
                char target_id[PSIONIC_ABORT_REQ_ID_MAX];
                if (psionic_parse_abort_json(body.data(), body.size(), &abort_all, target_id, sizeof(target_id)) != 0) {
                    gl_http_send_json(cfd, 400, "Bad Request",
                        "{\"error\":{\"message\":\"invalid JSON body for /v1/abort\",\"type\":\"invalid_request_error\"}}");
                    close(cfd);
                    return;
                }
                int pre_inf = psionic_abort_reg_in_flight(&abort_reg);
                int aborted = psionic_abort_reg_trigger(&abort_reg, abort_all, target_id);
                if (abort_all && aborted == 0 && pre_inf > 0) aborted = pre_inf;
                int post_inf = psionic_abort_reg_in_flight(&abort_reg);
                int draining = psionic_abort_reg_draining(&abort_reg);
                GlMetalInfo info;
                gl_metal_info(eng, &info);
                int64_t fb_gpu = (int64_t)(info.weights_bytes + info.state_bytes);
                PsionicResidencySnapshot rsnap;
                psionic_sample_residency_with_peak(&abort_reg.peak_footprint_bytes, fb_gpu, &rsnap);
                char abuf[512];
                int an = psionic_format_abort_response_json(abuf, sizeof(abuf), aborted, post_inf, draining, &rsnap);
                gl_http_send_json(cfd, 200, "OK", std::string(abuf, an > 0 ? (size_t)an : 0u));
                close(cfd);
                return;
            }

            if (method == "GET" && (path == "/props" || path == "/server_info" || path == "/get_server_info")) {
                GlMetalInfo info;
                gl_metal_info(eng, &info);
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
                const char *wm_s = (info.weight_mode == 1) ? "nvfp4"
                                 : (info.weight_mode == 2) ? "fq4"
                                 : (info.weight_mode == 3) ? "bf16" : "q4_k";
                const char *kv_s = (info.global_kv_mode == 1) ? "nvfp4"
                                 : (info.global_kv_mode == 2) ? "fq4_gs32" : "bf16";
                std::string lora_path_json = "null";
                std::string lora_id_json = "null";
                if (info.lora_ready && cfg.lora_path && cfg.lora_path[0]) {
                    lora_path_json = glj_quote(cfg.lora_path);
                    lora_id_json = "\"pg15a-surgical\"";
                }
                int64_t alloc_mb = fb_gpu / (1024LL * 1024LL);
                std::string esc_model;
                glj_escape(esc_model, model_id);
                char pbuf[6656];
                snprintf(pbuf, sizeof(pbuf),
                    "{\"ok\":true,\"status\":\"ok\",\"engine_build\":\"psionic-glimmer-v2\","
                    "\"psionic_wire_versions\":[1,2],"
                    "\"backend\":\"%s\",\"active_backend\":\"%s\","
                    "\"model\":\"%s\",\"model_id\":\"%s\",\"model_family\":\"muse-glimmer-1.5\",\"architecture\":\"muse-glimmer\","
                    "\"weight_mode\":\"%s\",\"global_kv_mode\":\"%s\","
                    "\"weights_sha256\":\"ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91\","
                    "\"manifest_root\":null,\"lora_manifest_root\":null,\"lora_ready\":%s,\"active_lora_id\":%s,\"active_lora_path\":%s,"
                    "\"max_ctx\":%d,\"kv_dtype\":\"%s\",\"mtp_ready\":false,\"dflash_ready\":%s,\"draft_k\":%d,"
                    "\"vision_ready\":%s,\"template_sha256\":null,\"chat_template_override\":null,"
                    "\"thinking_control\":\"reasoning_effort\",\"max_slots\":1,\"supports_tools\":true,"
                    "\"decoder_harness\":true,\"zdr\":%s,\"cache_ttl_sec\":0,\"disk_cache_encrypted\":false,"
                    "\"gpu_allocated_mb\":%lld,\"ple_mmap_mb\":0,\"estimated_device_inf_mb\":%lld,\"estimated_host_inf_mb\":0,"
                    "\"default_generation_settings\":{\"n_ctx\":%d,\"max_ctx\":%d},"
                    "\"capacities\":{\"max_ctx\":%d,\"max_slots\":1,\"kv_cache_tokens\":%d,"
                    "\"qsa_slots\":0,\"gdn_slots\":0,\"swa_slots\":1,\"prefix_slots\":4},"
                    "\"capabilities\":{\"strict_tools\":false,\"structural_tag\":false,\"external_corpus\":true,"
                    "\"prefix_prewarm\":true,\"max_new_tokens_zero\":true,\"responses_api\":false,\"health_generate\":true,"
                    "\"tiered_cache_telemetry\":true,\"vision\":%s,\"video\":%s,\"lora\":%s,\"speculative_decoding\":%s},"
                    "\"cache_stats\":{\"device_hits\":%llu,\"host_hits\":0,\"l3_hits\":0,"
                    "\"device_tokens\":%llu,\"host_tokens\":0,\"l3_tokens\":0,"
                    "\"evictions\":%llu,\"num_retractions_total\":0}%s}",
                    bk_str, act_bk, esc_model.c_str(), esc_model.c_str(),
                    wm_s, kv_s,
                    info.lora_ready ? "true" : "false", lora_id_json.c_str(), lora_path_json.c_str(),
                    info.max_seq, kv_s, info.dflash_ready ? "true" : "false", info.draft_k,
                    info.vision_ready ? "true" : "false",
                    zdr_mode ? "true" : "false",
                    (long long)alloc_mb, (long long)alloc_mb,
                    info.max_seq, info.max_seq,
                    info.max_seq, info.max_seq,
                    info.vision_ready ? "true" : "false",
                    info.vision_ready ? "true" : "false",
                    info.lora_ready ? "true" : "false",
                    info.dflash_ready ? "true" : "false",
                    (unsigned long long)cache_dev_hits.load(std::memory_order_relaxed),
                    (unsigned long long)cache_dev_toks.load(std::memory_order_relaxed),
                    (unsigned long long)cache_evictions.load(std::memory_order_relaxed),
                    syb_fields);
                gl_http_send_json(cfd, 200, "OK", pbuf);
                close(cfd);
                return;
            }

            if (method == "GET" && path == "/health_generate") {
                double t_hg0 = gl_now_ms();
                int timeout_ms = gl_parse_query_int(query, "timeout_ms", 5000);
                if (timeout_ms < 100) timeout_ms = 100;
                if (timeout_ms > 30000) timeout_ms = 30000;
                int require_step = gl_parse_query_int(query, "require_step", 0);
#if defined(__APPLE__)
                const char *act_bk = "metal";
#else
                const char *act_bk = "cuda";
#endif
                if (g_gl_stop || !eng) {
                    char hb[256];
                    snprintf(hb, sizeof(hb),
                             "{\"ok\":false,\"status\":\"unhealthy\",\"error\":\"server_unavailable\",\"elapsed_ms\":%.1f}",
                             gl_now_ms() - t_hg0);
                    gl_http_send_json(cfd, 503, "Service Unavailable", hb);
                    close(cfd);
                    return;
                }
                uint64_t hb0 = gpu_step_heartbeat.load(std::memory_order_relaxed);
                double deadline = t_hg0 + (double)timeout_ms;
                for (;;) {
                    if (g_gl_stop) {
                        char hb[256];
                        snprintf(hb, sizeof(hb),
                                 "{\"ok\":false,\"status\":\"unhealthy\",\"error\":\"server_stopping\",\"elapsed_ms\":%.1f}",
                                 gl_now_ms() - t_hg0);
                        gl_http_send_json(cfd, 503, "Service Unavailable", hb);
                        close(cfd);
                        return;
                    }
                    if (!require_step && gpu_step_heartbeat.load(std::memory_order_relaxed) > hb0) {
                        char hb[256];
                        snprintf(hb, sizeof(hb),
                                 "{\"ok\":true,\"status\":\"healthy\",\"active_backend\":\"%s\",\"elapsed_ms\":%.1f,\"generated_tokens\":0,\"queue_state\":\"active\"}",
                                 act_bk, gl_now_ms() - t_hg0);
                        gl_http_send_json(cfd, 200, "OK", hb);
                        close(cfd);
                        return;
                    }
                    if (infer_mu.try_lock()) {
                        GlStateSnap *saved = !cached_tokens.empty() ? gl_metal_snap_save(eng) : nullptr;
                        uint32_t ptok = GL_TOK_BOS;
                        double psec = 0.0;
                        char perr[256] = {0};
                        gl_metal_reset(eng);
                        int prc = gl_metal_forward(eng, &ptok, 1, 1, &psec, perr, sizeof(perr));
                        if (saved) {
                            (void)gl_metal_snap_restore(eng, saved);
                            gl_metal_snap_free(saved);
                        } else {
                            gl_metal_reset(eng);
                            cached_tokens.clear();
                            cached_vis_spans.clear();
                        }
                        if (prc == 0) gpu_step_heartbeat.fetch_add(1, std::memory_order_relaxed);
                        infer_mu.unlock();
                        char hb[256];
                        if (prc == 0) {
                            snprintf(hb, sizeof(hb),
                                     "{\"ok\":true,\"status\":\"healthy\",\"active_backend\":\"%s\",\"elapsed_ms\":%.1f,\"generated_tokens\":1,\"queue_state\":\"idle\"}",
                                     act_bk, gl_now_ms() - t_hg0);
                            gl_http_send_json(cfd, 200, "OK", hb);
                        } else {
                            snprintf(hb, sizeof(hb),
                                     "{\"ok\":false,\"status\":\"unhealthy\",\"error\":\"probe_forward_failed\",\"elapsed_ms\":%.1f}",
                                     gl_now_ms() - t_hg0);
                            gl_http_send_json(cfd, 503, "Service Unavailable", hb);
                        }
                        close(cfd);
                        return;
                    }
                    if (gl_now_ms() >= deadline) {
                        char hb[256];
                        snprintf(hb, sizeof(hb),
                                 "{\"ok\":false,\"status\":\"wedged\",\"error\":\"gpu_queue_timeout\",\"elapsed_ms\":%.1f}",
                                 gl_now_ms() - t_hg0);
                        gl_http_send_json(cfd, 504, "Gateway Timeout", hb);
                        close(cfd);
                        return;
                    }
                    usleep(5000);
                }
            }

            if (method == "GET" && (path == "/v1/models" || path == "/models")) {
                GlMetalInfo info;
                gl_metal_info(eng, &info);
                const char *wm_s = (info.weight_mode == 1) ? "nvfp4"
                                 : (info.weight_mode == 2) ? "fq4"
                                 : (info.weight_mode == 3) ? "bf16" : "q4_k";
                const char *kv_s = (info.global_kv_mode == 1) ? "nvfp4"
                                 : (info.global_kv_mode == 2) ? "fq4_gs32" : "bf16";
                const char *mods = info.vision_ready ? "[\"text\",\"image\",\"video\"]" : "[\"text\"]";
                std::string esc_model;
                glj_escape(esc_model, model_id);
                char mbuf[768];
                snprintf(mbuf, sizeof(mbuf),
                    "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\","
                    "\"owned_by\":\"meta-models\",\"context_window\":%d,"
                    "\"weight_mode\":\"%s\",\"global_kv_mode\":\"%s\","
                    "\"vision_ready\":%s,\"lora_ready\":%s,\"modalities\":%s}]}",
                    esc_model.c_str(), info.max_seq, wm_s, kv_s,
                    info.vision_ready ? "true" : "false",
                    info.lora_ready ? "true" : "false",
                    mods);
                gl_http_send_json(cfd, 200, "OK", mbuf);
                close(cfd);
                return;
            }

            if (method == "POST" && (path == "/v1/prefix-prewarm" || path == "/v1/prefix/prewarm" || path == "/prefix-prewarm")) {
                GlJVal root;
                GlJParser jp{body.data(), body.size(), 0};
                if (!jp.parse_value(root) || root.type != GLJ_OBJ) {
                    gl_http_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"invalid JSON body\"}}");
                    close(cfd);
                    return;
                }
                const GlJVal *msgs = root.get("messages");
                const GlJVal *tools = root.get("tools");
                const GlJVal *resp_fmt = root.get("response_format");
                bool sys_only = true;
                if (const GlJVal *so = root.get("system_only")) {
                    if (so->type == GLJ_BOOL) sys_only = so->bval;
                }
                /* If caller sent only system/developer messages (e.g. Psionic Code prewarmPrefix),
                   force sys_only = true so we do not append <|start|>assistant prematurely! */
                if (!sys_only && msgs && msgs->type == GLJ_ARR) {
                    bool has_non_sys = false;
                    for (const auto &m : msgs->arr) {
                        const GlJVal *rv = m.get("role");
                        std::string role = (rv && rv->type == GLJ_STR) ? rv->sval : "";
                        if (role != "system" && role != "developer") {
                            has_non_sys = true;
                            break;
                        }
                    }
                    if (!has_non_sys) sys_only = true;
                }
                std::string effort = default_effort;
                if (const GlJVal *ev = root.get("reasoning_effort")) {
                    if (ev->type == GLJ_STR && !ev->sval.empty()) effort = ev->sval;
                }
                bool pw_has_media = !sys_only && gl_messages_have_media(msgs);
                std::vector<uint32_t> prompt_toks;
                GlToolSchemaMap req_schemas;
                GlPromptVision pw_vis;
                if (!pw_has_media) {
                    (void)gl_build_atem_prompt(eng, msgs, tools, resp_fmt, effort, prompt_toks, req_schemas, sys_only);
                    if (prompt_toks.empty() || (int)prompt_toks.size() + 1 >= cfg.max_seq) {
                        gl_http_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"invalid prewarm prefix\"}}");
                        close(cfd);
                        return;
                    }
                }
                double t0 = gl_now_ms();
                int cached_hit = 0;
                char perr[256] = {0};
                int frc = 0;
                char crid_pw[PSIONIC_ABORT_REQ_ID_MAX];
                psionic_extract_client_req_id(nullptr, 0, body.data(), body.size(), crid_pw, sizeof(crid_pw));
                GlAbortGuard pw_guard(&abort_reg, crid_pw);
                {
                    std::lock_guard<std::mutex> lock(infer_mu);
                    if (psionic_abort_tls_should_abort()) {
                        gl_http_send_json(cfd, 499, "Client Closed Request", "{\"ok\":false,\"error\":\"aborted\"}");
                        close(cfd);
                        return;
                    }
                    if (pw_has_media) {
                        (void)gl_build_atem_prompt(eng, msgs, tools, resp_fmt, effort, prompt_toks, req_schemas,
                                                   sys_only, &vision_cache, &pw_vis);
                        if (pw_vis.failed || prompt_toks.empty() || (int)prompt_toks.size() + 1 >= cfg.max_seq) {
                            std::string emsg;
                            glj_escape(emsg, pw_vis.failed ? pw_vis.err_msg : "invalid prewarm prefix");
                            gl_http_send_json(cfd, 400, "Bad Request",
                                              "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"" + emsg + "\"}}");
                            close(cfd);
                            return;
                        }
                    }
                    if (!cached_tokens.empty()) {
                        size_t max_lcp = std::min(cached_tokens.size(), prompt_toks.size());
                        size_t lcp = 0;
                        while (lcp < max_lcp && cached_tokens[lcp] == prompt_toks[lcp]) lcp++;
                        lcp = gl_vis_clamp_lcp(cached_vis_spans, pw_vis.spans, lcp);
                        int cur_pos = gl_metal_pos(eng);
                        if (lcp > 0 && cur_pos == (int)cached_tokens.size() && (cur_pos - (int)lcp) <= 2048) {
                            if ((int)lcp < cur_pos) {
                                gl_metal_rewind_within_swa(eng, (int)lcp);
                                cached_tokens.resize(lcp);
                                cached_vis_spans = slice_vis_spans(cached_vis_spans, lcp);
                            }
                            if (gl_metal_pos(eng) == (int)lcp) cached_hit = (int)lcp;
                        }
                    }
                    if (GlSnapLruEntry *best = snap_lru_best(prompt_toks, pw_vis.spans, prompt_toks.size())) {
                        if ((int)best->tokens.size() > cached_hit && gl_metal_snap_restore(eng, best->snap) == 0) {
                            best->last_used = ++snap_lru_clock;
                            cached_hit = (int)best->tokens.size();
                            cached_tokens = best->tokens;
                            cached_vis_spans = best->vis_spans;
                        }
                    }
                    if (cached_hit == 0) {
                        gl_metal_reset(eng);
                        cached_tokens.clear();
                        cached_vis_spans.clear();
                    }
                    if (cached_hit > 0) {
                        cache_dev_hits.fetch_add(1, std::memory_order_relaxed);
                        cache_dev_toks.fetch_add((uint64_t)cached_hit, std::memory_order_relaxed);
                    }
                    int to_prefill = (int)prompt_toks.size() - cached_hit;
                    if (to_prefill > 0) {
                        PrefillPingCtx pctx{cfd, false, true, 0, to_prefill, cached_hit, &gpu_step_heartbeat};
                        double gsec = 0.0;
                        const int32_t *vpm = (pw_vis.n_vis_toks > 0) ? (pw_vis.pos_map.data() + cached_hit) : nullptr;
                        const float *veb = (pw_vis.n_vis_toks > 0) ? pw_vis.embeds_f32.data() : nullptr;
                        frc = gl_metal_forward_vision_cb(eng, prompt_toks.data() + cached_hit, to_prefill,
                                                         vpm, veb, pw_vis.n_vis_toks, 0,
                                                         prefill_ping, &pctx, &gsec, perr, sizeof(perr));
                        if (frc == 0) {
                            gpu_step_heartbeat.fetch_add(1, std::memory_order_relaxed);
                            cached_tokens = prompt_toks;
                            cached_vis_spans = pw_vis.spans;
                            snap_lru_put(prompt_toks.data(), prompt_toks.size(), pw_vis.spans);
                        } else {
                            gl_metal_reset(eng);
                            cached_tokens.clear();
                            cached_vis_spans.clear();
                        }
                    } else {
                        snap_lru_put(prompt_toks.data(), prompt_toks.size(), pw_vis.spans);
                    }
                }
                if (frc != 0) {
                    gl_http_send_json(cfd, 500, "Internal Server Error",
                        std::string("{\"ok\":false,\"error\":\"") + perr + "\"}");
                    close(cfd);
                    return;
                }
                char rbuf[512];
                snprintf(rbuf, sizeof(rbuf),
                    "{\"ok\":true,\"warmed\":true,\"prompt_tokens\":%zu,\"cached_tokens\":%d,\"elapsed_ms\":%.2f,\"prefix_slots\":%zu}",
                    prompt_toks.size(), cached_hit, gl_now_ms() - t0, snap_lru.size());
                gl_http_send_json(cfd, 200, "OK", rbuf);
                close(cfd);
                return;
            }

            if (method == "POST" && (path == "/v1/cache/flush" || path == "/flush_cache")) {
                {
                    std::lock_guard<std::mutex> lock(infer_mu);
                    gl_metal_reset(eng);
                    cached_tokens.clear();
                    cached_vis_spans.clear();
                    for (auto &ent : snap_lru) gl_metal_snap_free(ent.snap);
                    snap_lru.clear();
                }
                {
                    std::lock_guard<std::mutex> vlk(vision_cache.mu);
                    vision_cache.entries.clear();
                }
                gl_http_send_json(cfd, 200, "OK", "{\"ok\":true,\"flushed\":true}");
                close(cfd);
                return;
            }

            if (method == "GET" && (path == "/v1/corpus/list" || path == "/list_external_corpora")) {
                std::string j = "{\"ok\":true,\"corpora\":[";
                int tot_toks = 0;
                {
                    std::lock_guard<std::mutex> lk(corpus_mu);
                    for (size_t i = 0; i < ext_corpora.size(); i++) {
                        if (i > 0) j += ",";
                        std::string eid;
                        glj_escape(eid, ext_corpora[i].corpus_id);
                        char eb[256];
                        snprintf(eb, sizeof(eb), "{\"corpus_id\":\"%s\",\"token_count\":%d,\"documents\":%d}",
                                 eid.c_str(), ext_corpora[i].token_count, ext_corpora[i].documents);
                        j += eb;
                        tot_toks += ext_corpora[i].token_count;
                    }
                }
                char tb[64];
                snprintf(tb, sizeof(tb), "],\"total_tokens\":%d}", tot_toks);
                j += tb;
                gl_http_send_json(cfd, 200, "OK", j);
                close(cfd);
                return;
            }

            if (method == "POST" && (path == "/v1/corpus/remove" || path == "/remove_external_corpus")) {
                GlJVal root;
                GlJParser jp{body.data(), body.size(), 0};
                if (!jp.parse_value(root) || root.type != GLJ_OBJ) {
                    gl_http_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"invalid JSON body\"}}");
                    close(cfd);
                    return;
                }
                std::string cid = root.str_or("corpus_id", root.str_or("id", ""));
                if (cid.empty()) {
                    gl_http_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"corpus_id is required\"}}");
                    close(cfd);
                    return;
                }
                bool removed = false;
                {
                    std::lock_guard<std::mutex> lk(corpus_mu);
                    for (auto it = ext_corpora.begin(); it != ext_corpora.end(); ++it) {
                        if (it->corpus_id == cid) {
                            ext_corpora.erase(it);
                            removed = true;
                            break;
                        }
                    }
                    if (removed) rebuild_ext_flat_locked();
                }
                std::string eid;
                glj_escape(eid, cid);
                char rb[512];
                snprintf(rb, sizeof(rb), "{\"ok\":true,\"status\":\"ok\",\"corpus_id\":\"%s\",\"removed\":%s}",
                         eid.c_str(), removed ? "true" : "false");
                gl_http_send_json(cfd, 200, "OK", rb);
                close(cfd);
                return;
            }

            if ((method == "POST" || method == "GET") &&
                (path == "/v1/corpus/add" || path == "/add_external_corpus" || path == "/v1/workspace-context")) {
                if (method == "GET") {
                    int tot_toks = 0, tot_docs = 0;
                    {
                        std::lock_guard<std::mutex> lk(corpus_mu);
                        for (const auto &c : ext_corpora) { tot_toks += c.token_count; tot_docs += c.documents; }
                    }
                    char wb[256];
                    snprintf(wb, sizeof(wb), "{\"ok\":true,\"snippets\":%d,\"tokens\":%d}", tot_docs, tot_toks);
                    gl_http_send_json(cfd, 200, "OK", wb);
                    close(cfd);
                    return;
                }
                GlJVal root;
                GlJParser jp{body.data(), body.size(), 0};
                if (!jp.parse_value(root) || root.type != GLJ_OBJ) {
                    gl_http_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"invalid JSON body\"}}");
                    close(cfd);
                    return;
                }
                bool is_ws_legacy = (path == "/v1/workspace-context");
                std::string cid = root.str_or("corpus_id", root.str_or("id", is_ws_legacy ? "workspace" : "default"));
                if (cid.empty()) cid = "default";
                int req_budget = (int)root.int_or("max_tokens", 262144);
                if (req_budget <= 0) req_budget = 262144;
                if (req_budget > 524288) req_budget = 524288;

                std::vector<std::string> docs;
                bool is_file_path = false;
                if (const GlJVal *fp = root.get("file_path")) {
                    if (fp->type == GLJ_STR && !fp->sval.empty()) {
                        if (zdr_mode) {
                            gl_http_send_json(cfd, 403, "Forbidden", "{\"error\":{\"message\":\"file_path forbidden in --zdr mode\"}}");
                            close(cfd);
                            return;
                        }
                        FILE *f = fopen(fp->sval.c_str(), "rb");
                        if (!f) {
                            gl_http_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"cannot read file_path\"}}");
                            close(cfd);
                            return;
                        }
                        fseek(f, 0, SEEK_END);
                        long fsz = ftell(f);
                        fseek(f, 0, SEEK_SET);
                        if (fsz > 0 && fsz <= 8 * 1024 * 1024) {
                            std::string s((size_t)fsz, '\0');
                            size_t nr = fread(&s[0], 1, (size_t)fsz, f);
                            s.resize(nr);
                            docs.push_back(std::move(s));
                        } else {
                            docs.emplace_back();
                        }
                        fclose(f);
                        is_file_path = true;
                    }
                }
                if (docs.empty()) {
                    if (const GlJVal *da = root.get("documents")) {
                        if (da->type == GLJ_ARR) {
                            for (const auto &d : da->arr) {
                                if (d.type == GLJ_STR) docs.push_back(d.sval);
                                else if (d.type == GLJ_OBJ) docs.push_back(d.str_or("text", d.str_or("content", "")));
                            }
                        }
                    }
                }
                if (docs.empty()) {
                    if (const GlJVal *sn = root.get("snippets")) {
                        if (sn->type == GLJ_ARR) {
                            for (const auto &d : sn->arr) {
                                if (d.type == GLJ_STR) docs.push_back(d.sval);
                                else if (d.type == GLJ_OBJ) docs.push_back(d.str_or("content", d.str_or("text", "")));
                            }
                        }
                    }
                }
                if (docs.empty()) {
                    std::string single = root.str_or("text", root.str_or("content", ""));
                    if (!single.empty()) docs.push_back(std::move(single));
                }
                if (docs.empty()) {
                    std::string eid;
                    glj_escape(eid, cid);
                    char zb[512];
                    snprintf(zb, sizeof(zb),
                        "{\"ok\":true,\"status\":\"loaded\",\"corpus_id\":\"%s\",\"loaded_token_count\":0,\"documents_loaded\":0,\"documents_total\":0,\"truncated\":false}",
                        eid.c_str());
                    gl_http_send_json(cfd, 200, "OK", zb);
                    close(cfd);
                    return;
                }

                /* Tokenize documents outside `infer_mu` (`tok` tables are immutable after `gl_metal_open`!). */
                std::vector<std::vector<int32_t>> doc_toks(docs.size());
                std::vector<int32_t> doc_cnts(docs.size(), 0);
                for (size_t i = 0; i < docs.size(); i++) {
                    if (docs[i].empty()) continue;
                    int64_t cap_ids = (int64_t)docs[i].size() + 16;
                    std::vector<uint32_t> raw((size_t)cap_ids);
                    int64_t nt = gl_metal_tokenize(eng, docs[i].data(), docs[i].size(), raw.data(), cap_ids);
                    if (nt > 0) {
                        doc_toks[i].reserve((size_t)nt);
                        for (int64_t t = 0; t < nt; t++) {
                            uint32_t tid = raw[(size_t)t];
                            if (tid != GL_TOK_EOT && tid != GL_TOK_EOM && tid < 202048u) {
                                doc_toks[i].push_back((int32_t)tid);
                            }
                        }
                        doc_cnts[i] = (int32_t)doc_toks[i].size();
                    }
                }

                int docs_loaded = 0, loaded_tokens = 0;
                bool truncated = false;
                std::vector<int32_t> packed;
#if defined(GL_HAS_COAX_CONFIG)
                coax_rv_s32 vcnts = { doc_cnts.data(), (int64_t)doc_cnts.size() };
                coax_t_Q4CorpusBudgetPlan plan = q4_corpus_plan_documents(vcnts, req_budget, 2097152, is_file_path);
                if (plan.status == COAX_Q4NgramStatus_capacity) {
                    gl_http_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"corpus exceeds token budget\"}}");
                    close(cfd);
                    return;
                }
                if (plan.status != COAX_Q4NgramStatus_ok) {
                    gl_http_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"invalid corpus payload\"}}");
                    close(cfd);
                    return;
                }
                docs_loaded = (int)plan.docs_loaded;
                loaded_tokens = (int)plan.loaded_tokens;
                truncated = plan.truncated ? true : false;
                packed.resize((size_t)plan.packed_len, -1);
                int64_t wp = 0;
                for (int i = 0; i < docs_loaded; i++) {
                    if (doc_toks[(size_t)i].empty()) continue;
                    coax_v_s32 vdst = { packed.data(), (int64_t)packed.size() };
                    coax_rv_s32 vsrc = { doc_toks[(size_t)i].data(), (int64_t)doc_toks[(size_t)i].size() };
                    wp = q4_corpus_pack_append(vdst, wp, vsrc);
                    if (wp < 0) break;
                }
#else
                for (size_t i = 0; i < doc_toks.size(); i++) {
                    if (loaded_tokens + doc_cnts[i] > req_budget) { truncated = true; break; }
                    loaded_tokens += doc_cnts[i];
                    docs_loaded++;
                    if (!doc_toks[i].empty()) {
                        packed.insert(packed.end(), doc_toks[i].begin(), doc_toks[i].end());
                        packed.push_back(-1);
                    }
                }
#endif
                {
                    std::lock_guard<std::mutex> lk(corpus_mu);
                    bool replaced = false;
                    for (auto &c : ext_corpora) {
                        if (c.corpus_id == cid) {
                            c.packed_tokens = std::move(packed);
                            c.token_count = loaded_tokens;
                            c.documents = docs_loaded;
                            replaced = true;
                            break;
                        }
                    }
                    if (!replaced) {
                        if (ext_corpora.size() >= 16) ext_corpora.erase(ext_corpora.begin());
                        GlCorpusEntry ne;
                        ne.corpus_id = cid;
                        ne.packed_tokens = std::move(packed);
                        ne.token_count = loaded_tokens;
                        ne.documents = docs_loaded;
                        ext_corpora.push_back(std::move(ne));
                    }
                    rebuild_ext_flat_locked();
                }

                std::string eid;
                glj_escape(eid, cid);
                char cb[512];
                snprintf(cb, sizeof(cb),
                    "{\"ok\":true,\"status\":\"loaded\",\"corpus_id\":\"%s\",\"loaded_token_count\":%d,\"documents_loaded\":%d,\"documents_total\":%zu,\"truncated\":%s}",
                    eid.c_str(), loaded_tokens, docs_loaded, docs.size(), truncated ? "true" : "false");
                gl_http_send_json(cfd, 200, "OK", cb);
                close(cfd);
                return;
            }

            if (method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")) {
                GlJVal root;
                GlJParser jp{body.data(), body.size(), 0};
                if (!jp.parse_value(root) || root.type != GLJ_OBJ) {
                    gl_http_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"invalid JSON body\"}}");
                    close(cfd);
                    return;
                }

                const GlJVal *msgs = root.get("messages");
                const GlJVal *tools = root.get("tools");
                const GlJVal *resp_fmt = root.get("response_format");
                bool stream = false;
                if (const GlJVal *sv = root.get("stream")) stream = (sv->type == GLJ_BOOL && sv->bval);
                int max_tokens = 4096;
                {
                    const char *mt_keys[4] = { "max_tokens", "max_completion_tokens", "max_output_tokens", "max_new_tokens" };
                    for (int mk = 0; mk < 4; mk++) {
                        if (const GlJVal *mv = root.get(mt_keys[mk])) {
                            if (mv->type == GLJ_NULL) continue;
                            if (mv->type != GLJ_NUM || mv->nval < 0.0) {
                                gl_http_send_json(cfd, 400, "Bad Request",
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
                if (const GlJVal *cpv = root.get("cache_prompt")) {
                    if (cpv->type == GLJ_BOOL) cache_prompt = cpv->bval;
                }

                float temperature = 0.6f, top_p = 0.95f, min_p = 0.005f;
                int top_k = 0;
                if (const GlJVal *tv = root.get("temperature")) { if (tv->type == GLJ_NUM) temperature = (float)tv->nval; }
                if (const GlJVal *pv = root.get("top_p"))       { if (pv->type == GLJ_NUM) top_p = (float)pv->nval; }
                if (const GlJVal *mv = root.get("min_p"))       { if (mv->type == GLJ_NUM) min_p = (float)mv->nval; }
                if (const GlJVal *kv = root.get("top_k"))       { if (kv->type == GLJ_NUM && kv->nval > 0) top_k = (int)kv->nval; }

                std::string effort = default_effort;
                if (const GlJVal *ev = root.get("reasoning_effort")) { if (ev->type == GLJ_STR && !ev->sval.empty()) effort = ev->sval; }

                std::string req_model = model_id;
                if (const GlJVal *rm = root.get("model")) { if (rm->type == GLJ_STR && !rm->sval.empty()) req_model = rm->sval; }

                bool sys_only_zero = (max_tokens == 0);
                if (sys_only_zero && msgs && msgs->type == GLJ_ARR) {
                    for (const auto &m : msgs->arr) {
                        const GlJVal *rv = m.get("role");
                        if (rv && rv->type == GLJ_STR && rv->sval != "system" && rv->sval != "developer") {
                            sys_only_zero = false;
                            break;
                        }
                    }
                }
                bool req_has_media = !sys_only_zero && gl_messages_have_media(msgs);
                std::vector<uint32_t> prompt_toks;
                GlToolSchemaMap req_schemas;
                GlPromptVision req_vis;
                size_t static_prefix_len = 0;
                if (!req_has_media) {
                    static_prefix_len = gl_build_atem_prompt(eng, msgs, tools, resp_fmt, effort, prompt_toks, req_schemas, sys_only_zero);
                    if (prompt_toks.empty() || (int)prompt_toks.size() + 1 >= cfg.max_seq) {
                        gl_http_send_json(cfd, 400, "Bad Request",
                            "{\"error\":{\"message\":\"prompt empty or exceeds max_seq (" + std::to_string(cfg.max_seq) + ")\"}}");
                        close(cfd);
                        return;
                    }
                }

                char crid[PSIONIC_ABORT_REQ_ID_MAX];
                psionic_extract_client_req_id(nullptr, 0, body.data(), body.size(), crid, sizeof(crid));
                GlAbortGuard chat_guard(&abort_reg, crid);
                std::lock_guard<std::mutex> lock(infer_mu);
                if (psionic_abort_tls_should_abort()) {
                    close(cfd);
                    return;
                }
                if (req_has_media) {
                    static_prefix_len = gl_build_atem_prompt(eng, msgs, tools, resp_fmt, effort, prompt_toks, req_schemas,
                                                             sys_only_zero, &vision_cache, &req_vis);
                    if (req_vis.failed) {
                        std::string emsg;
                        glj_escape(emsg, req_vis.err_msg);
                        gl_http_send_json(cfd, 400, "Bad Request",
                            "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"" + emsg + "\"}}");
                        close(cfd);
                        return;
                    }
                    if (prompt_toks.empty() || (int)prompt_toks.size() + 1 >= cfg.max_seq) {
                        gl_http_send_json(cfd, 400, "Bad Request",
                            "{\"error\":{\"message\":\"prompt empty or exceeds max_seq (" + std::to_string(cfg.max_seq) + ")\"}}");
                        close(cfd);
                        return;
                    }
                }

                size_t max_match = (max_tokens == 0) ? prompt_toks.size() : (prompt_toks.size() - 1);
                int cached_hit = 0;
                if (cache_prompt && !cached_tokens.empty()) {
                    size_t max_lcp = std::min(cached_tokens.size(), max_match);
                    size_t lcp = 0;
                    while (lcp < max_lcp && cached_tokens[lcp] == prompt_toks[lcp]) lcp++;
                    lcp = gl_vis_clamp_lcp(cached_vis_spans, req_vis.spans, lcp);
                    int cur_pos = gl_metal_pos(eng);
                    if (lcp > 0 && cur_pos == (int)cached_tokens.size() && (cur_pos - (int)lcp) <= 2048) {
                        if ((int)lcp < cur_pos) {
                            gl_metal_rewind_within_swa(eng, (int)lcp);
                            cached_tokens.resize(lcp);
                            cached_vis_spans = slice_vis_spans(cached_vis_spans, lcp);
                        }
                        if (gl_metal_pos(eng) == (int)lcp) {
                            cached_hit = (int)lcp;
                        }
                    }
                }
                if (cache_prompt) {
                    if (GlSnapLruEntry *best = snap_lru_best(prompt_toks, req_vis.spans, max_match)) {
                        if ((int)best->tokens.size() > cached_hit && gl_metal_snap_restore(eng, best->snap) == 0) {
                            best->last_used = ++snap_lru_clock;
                            cached_hit = (int)best->tokens.size();
                            cached_tokens = best->tokens;
                            cached_vis_spans = best->vis_spans;
                        }
                    }
                }
                if (cached_hit > 0) {
                    cache_dev_hits.fetch_add(1, std::memory_order_relaxed);
                    cache_dev_toks.fetch_add((uint64_t)cached_hit, std::memory_order_relaxed);
                } else {
                    if (!cached_tokens.empty()) cache_evictions.fetch_add(1, std::memory_order_relaxed);
                    gl_metal_reset(eng);
                    cached_tokens.clear();
                    cached_vis_spans.clear();
                }

                uint64_t rnum = req_seq.fetch_add(1);
                GlAtemEmitter em;
                em.client_fd = cfd;
                em.stream = stream;
                em.wire_v2 = gl_request_wants_wire_v2(raw_hdrs);
                em.req_id = "chatcmpl-gl-" + std::to_string(rnum);
                psionic_abort_tls_set_req_id(em.req_id.c_str());
                em.model_name = req_model;
                em.created = (long)time(nullptr);
                em.schemas = &req_schemas;
                if (const GlJVal *st = root.get("stop")) {
                    if (st->type == GLJ_STR && !st->sval.empty()) em.stop_seqs.push_back(st->sval);
                    else if (st->type == GLJ_ARR) {
                        for (const auto &se : st->arr) if (se.type == GLJ_STR && !se.sval.empty()) em.stop_seqs.push_back(se.sval);
                    }
                }
                if (stream) em.begin_sse();

                char req_err[512] = {0};
                double pf0 = gl_now_ms(), gsec = 0.0;
                int grand_to_prefill = (int)prompt_toks.size() - cached_hit;
                PrefillPingCtx pctx{cfd, stream, true, 0, grand_to_prefill, cached_hit, &gpu_step_heartbeat};
                int frc = 0;
                int want_logits = (max_tokens > 0) ? 1 : 0;
                const float *veb = (req_vis.n_vis_toks > 0) ? req_vis.embeds_f32.data() : nullptr;

                if (cache_prompt && cached_hit < (int)static_prefix_len &&
                    static_prefix_len >= 128 && static_prefix_len < prompt_toks.size()) {
                    prefill_ping(0, grand_to_prefill, &pctx);
                    int pre_n = (int)static_prefix_len - cached_hit;
                    const int32_t *vpm0 = (req_vis.n_vis_toks > 0) ? (req_vis.pos_map.data() + cached_hit) : nullptr;
                    frc = gl_metal_forward_vision_cb(eng, prompt_toks.data() + cached_hit, pre_n,
                                                     vpm0, veb, req_vis.n_vis_toks, 0,
                                                     prefill_ping, &pctx, &gsec, req_err, sizeof(req_err));
                    if (frc == 0) {
                        snap_lru_put(prompt_toks.data(), static_prefix_len, req_vis.spans);
                        pctx.base_done = pre_n;
                        const int32_t *vpm1 = (req_vis.n_vis_toks > 0) ? (req_vis.pos_map.data() + static_prefix_len) : nullptr;
                        frc = gl_metal_forward_vision_cb(eng, prompt_toks.data() + static_prefix_len,
                                                         (int)(prompt_toks.size() - static_prefix_len),
                                                         vpm1, veb, req_vis.n_vis_toks, want_logits,
                                                         prefill_ping, &pctx, &gsec, req_err, sizeof(req_err));
                    }
                } else {
                    int to_prefill = (int)prompt_toks.size() - cached_hit;
                    if (to_prefill > 0) {
                        prefill_ping(0, to_prefill, &pctx);
                        const int32_t *vpm = (req_vis.n_vis_toks > 0) ? (req_vis.pos_map.data() + cached_hit) : nullptr;
                        frc = gl_metal_forward_vision_cb(eng, prompt_toks.data() + cached_hit, to_prefill,
                                                         vpm, veb, req_vis.n_vis_toks, want_logits,
                                                         prefill_ping, &pctx, &gsec, req_err, sizeof(req_err));
                    }
                }
                if (frc == 0 && cache_prompt && max_tokens == 0) {
                    snap_lru_put(prompt_toks.data(), prompt_toks.size(), req_vis.spans);
                }
                if (frc != 0) {
                    if (frc == -1) {
                        fprintf(stderr, "[glimmer] prefill failed: %s\n", req_err);
                    }
                    if (!stream && frc == -1) {
                        gl_http_send_json(cfd, 500, "Internal Server Error",
                            std::string("{\"error\":{\"message\":\"") + req_err + "\"}}");
                    }
                    gl_metal_reset(eng);
                    cached_tokens.clear();
                    cached_vis_spans.clear();
                    close(cfd);
                    return;
                }
                gpu_step_heartbeat.fetch_add(1, std::memory_order_relaxed);
                if (cache_prompt) {
                    cached_tokens = prompt_toks;
                    cached_vis_spans = req_vis.spans;
                } else {
                    cached_tokens.clear();
                    cached_vis_spans.clear();
                }
                double ttft_ms = gl_now_ms() - pf0;

                uint64_t rng = (uint64_t)time(nullptr) ^ (rnum * 0x9e3779b97f4a7c15ULL);
                double dec0 = gl_now_ms();
                const char *finish_reason = "length";
                int spec_steps = 0, spec_acc = 0;
                if (max_tokens > 0 && !g_gl_stop && gl_metal_pos(eng) + 1 < cfg.max_seq) {
                    GlMetalInfo rinfo;
                    gl_metal_info(eng, &rinfo);
                    const bool use_spec_req = (rinfo.draft_k > 0);
#if defined(GL_HAS_COAX_CONFIG)
                    const int ng_cap = 65536;
                    std::vector<uint64_t> ng_keys;
                    std::vector<uint32_t> ng_refs;
                    std::vector<int32_t>  ws_snap;
                    std::vector<int32_t>  ctx_s32;
                    size_t idx_cur = 0;
                    int ng_cooldown = 0;
                    int ng_streak = 0;
                    if (use_spec_req) {
                        {
                            std::lock_guard<std::mutex> lk(corpus_mu);
                            ws_snap = ext_flat_tokens;
                        }
                        ng_keys.assign(3 * ng_cap, 0);
                        ng_refs.assign(3 * ng_cap, 0);
                        ctx_s32.reserve(prompt_toks.size() + (size_t)std::min(max_tokens, 4096) + 16);
                        for (uint32_t pt : prompt_toks) {
                            ctx_s32.push_back((pt == GL_TOK_EOT || pt == GL_TOK_EOM || pt == GL_TOK_START || pt == GL_TOK_MESSAGE || pt >= 200000u) ? -1 : (int32_t)pt);
                        }
                        int32_t dummy = 0;
                        coax_rv_s32 vws  = { ws_snap.empty() ? &dummy : ws_snap.data(), (int64_t)ws_snap.size() };
                        coax_rv_s32 vctx = { ctx_s32.empty() ? &dummy : ctx_s32.data(), (int64_t)ctx_s32.size() };
                        coax_v_u64  vk   = { ng_keys.data(), (int64_t)ng_keys.size() };
                        coax_v_u32  vr   = { ng_refs.data(), (int64_t)ng_refs.size() };
                        if (!ctx_s32.empty()) {
                            (void)q4_ngram_index_span(vctx, vws, 0, (int64_t)ctx_s32.size(), false, vk, vr, ng_cap);
                        }
                        if (!ws_snap.empty()) {
                            (void)q4_ngram_index_span(vws, vctx, 0, (int64_t)ws_snap.size(), true, vk, vr, ng_cap);
                        }
                        idx_cur = ctx_s32.size() > 5 ? ctx_s32.size() - 5 : 0;
                    }
#endif
                    uint32_t cur_tok = gl_metal_sample(eng, temperature, top_k, top_p, min_p, &rng);
                    if (em.on_token(cur_tok, eng)) {
                        finish_reason = "stop";
                    } else {
                        while (em.completion_tokens < max_tokens && !g_gl_stop && !psionic_abort_tls_should_abort() && gl_metal_pos(eng) + 1 < cfg.max_seq) {
                            int rem = max_tokens - em.completion_tokens;
                            uint32_t out_toks[128] = {0};
                            int acc = 0;
                            double step_gs = 0.0;
                            int n_new = 0;
#if defined(GL_HAS_COAX_CONFIG)
                            uint32_t ext_drafts[127] = {0};
                            int n_ext = 0;
                            if (use_spec_req && rem > 1) {
                                ctx_s32.push_back((cur_tok == GL_TOK_EOT || cur_tok == GL_TOK_EOM || cur_tok >= 200000u) ? -1 : (int32_t)cur_tok);
                                int32_t dummy = 0, out8[8] = {0};
                                coax_rv_s32 vctx = { ctx_s32.data(), (int64_t)ctx_s32.size() };
                                coax_rv_s32 vws  = { ws_snap.empty() ? &dummy : ws_snap.data(), (int64_t)ws_snap.size() };
                                coax_rv_u64 vk   = { ng_keys.data(), (int64_t)ng_keys.size() };
                                coax_rv_u32 vr   = { ng_refs.data(), (int64_t)ng_refs.size() };
                                coax_v_s32  vo   = { out8, 8 };
                                coax_t_Q4NgramProposal pr = q4_ngram_propose(vctx, vws, vk, vr, ng_cap, 8, true, vo);
                                if (pr.count == 0) {
                                    coax_t_Q4NgramProposal pr2 = q4_ngram_propose(vctx, vws, vk, vr, ng_cap, 8, false, vo);
                                    if (pr2.count > 0 && pr2.matched_n >= 4) pr = pr2;
                                }
                                bool allow_ng = false;
                                if (pr.count > 0) {
                                    const int32_t *chk_p = pr.from_workspace ? ws_snap.data() : ctx_s32.data();
                                    int64_t chk_lim = pr.from_workspace ? (int64_t)ws_snap.size() : ((int64_t)ctx_s32.size() - 1);
                                    int exact_m = 0;
                                    int64_t ci = (int64_t)ctx_s32.size() - 1;
                                    int64_t si = pr.match_pos;
                                    while (exact_m < 64 && ci >= 0 && si >= 0 && si < chk_lim) {
                                        int32_t cv = ctx_s32[(size_t)ci];
                                        int32_t sv = chk_p[(size_t)si];
                                        if (cv < 0 || sv < 0 || cv != sv) break;
                                        exact_m++;
                                        ci--;
                                        si--;
                                    }
                                    if (!rinfo.dflash_ready) {
                                        allow_ng = (ng_cooldown == 0 || ng_streak > 0);
                                    } else if (ng_streak > 0) {
                                        allow_ng = (exact_m >= 8 && pr.unique);
                                    } else if (ng_cooldown == 0) {
                                        allow_ng = (exact_m >= 16 && pr.unique);
                                    }
                                }
                                if (allow_ng) {
                                    int cap_ext = (ng_streak >= 2) ? 127 : ((ng_streak == 1) ? 63 : 15);
                                    int max_ext = std::min(cap_ext, rem - 1);
                                    const int32_t *src_p = pr.from_workspace ? ws_snap.data() : ctx_s32.data();
                                    int64_t src_lim = pr.from_workspace ? (int64_t)ws_snap.size() : ((int64_t)ctx_s32.size() - 1);
                                    int64_t mpos = pr.match_pos;
                                    while (n_ext < max_ext && mpos + 1 + n_ext < src_lim) {
                                        int32_t tk = src_p[mpos + 1 + n_ext];
                                        if (tk < 0 || tk == (int32_t)GL_TOK_EOT || tk == (int32_t)GL_TOK_EOM || tk >= 200000) break;
                                        ext_drafts[n_ext++] = (uint32_t)tk;
                                    }
                                    if (ng_streak == 0 && n_ext > 15) n_ext = 15;
                                    int min_need = rinfo.dflash_ready ? 12 : 2;
                                    if (n_ext < min_need && n_ext < rem - 1) n_ext = 0;
                                }
                                ctx_s32.pop_back();
                            }
                            if (n_ext > 0) {
                                n_new = gl_metal_step_ext_drafts(eng, cur_tok, ext_drafts, n_ext,
                                                                 temperature, top_k, top_p, min_p, &rng,
                                                                 out_toks, &acc, &step_gs, req_err, sizeof(req_err));
                                if (acc == n_ext && n_ext >= 12) {
                                    ng_streak++;
                                    ng_cooldown = 0;
                                } else if (acc >= 8) {
                                    ng_streak = 0;
                                    ng_cooldown = 0;
                                } else if (acc <= 4) {
                                    ng_streak = 0;
                                    ng_cooldown = rinfo.dflash_ready ? 8 : 2;
                                } else {
                                    ng_streak = 0;
                                    ng_cooldown = rinfo.dflash_ready ? 2 : 0;
                                }
                            } else
#endif
                            {
#if defined(GL_HAS_COAX_CONFIG)
                                ng_streak = 0;
                                if (ng_cooldown > 0) ng_cooldown--;
#endif
                                n_new = gl_metal_step_spec(eng, cur_tok, rem, temperature, top_k, top_p, min_p, &rng,
                                                           out_toks, &acc, &step_gs, req_err, sizeof(req_err));
                            }
                            if (n_new <= 0) {
                                gl_metal_reset(eng);
                                cached_tokens.clear();
                                cached_vis_spans.clear();
                                break;
                            }
                            gsec += step_gs;
                            gpu_step_heartbeat.fetch_add(1, std::memory_order_relaxed);
                            spec_steps++;
                            spec_acc += acc;
                            bool stopped = false;
                            int committed_from_out = n_new - 1;
                            for (int k = 0; k < n_new; k++) {
                                bool done = em.on_token(out_toks[k], eng);
                                if (done) {
                                    finish_reason = "stop";
                                    if (k < acc) {
                                        gl_metal_trim_spec(eng, k);
                                        committed_from_out = k;
                                    }
                                    stopped = true;
                                    break;
                                }
                                if (em.completion_tokens >= max_tokens) {
                                    if (k + 1 < acc) {
                                        gl_metal_trim_spec(eng, k + 1);
                                        committed_from_out = k + 1;
                                    }
                                    stopped = true;
                                    break;
                                }
                            }
                            if (!cached_tokens.empty()) {
                                cached_tokens.push_back(cur_tok);
                                for (int j = 0; j < committed_from_out; j++) {
                                    cached_tokens.push_back(out_toks[j]);
                                }
                            }
#if defined(GL_HAS_COAX_CONFIG)
                            if (use_spec_req) {
                                ctx_s32.push_back((cur_tok == GL_TOK_EOT || cur_tok == GL_TOK_EOM || cur_tok >= 200000u) ? -1 : (int32_t)cur_tok);
                                for (int j = 0; j < committed_from_out; j++) {
                                    uint32_t ot = out_toks[j];
                                    ctx_s32.push_back((ot == GL_TOK_EOT || ot == GL_TOK_EOM || ot >= 200000u) ? -1 : (int32_t)ot);
                                }
                                int32_t dummy = 0;
                                coax_rv_s32 vctx = { ctx_s32.data(), (int64_t)ctx_s32.size() };
                                coax_rv_s32 vws  = { ws_snap.empty() ? &dummy : ws_snap.data(), (int64_t)ws_snap.size() };
                                coax_v_u64  vk   = { ng_keys.data(), (int64_t)ng_keys.size() };
                                coax_v_u32  vr   = { ng_refs.data(), (int64_t)ng_refs.size() };
                                (void)q4_ngram_index_span(vctx, vws, (int64_t)idx_cur, (int64_t)ctx_s32.size(), false, vk, vr, ng_cap);
                                idx_cur = ctx_s32.size() > 5 ? ctx_s32.size() - 5 : 0;
                            }
#endif
                            if (stopped) break;
                            cur_tok = out_toks[n_new - 1];
                        }
                    }
                }
                if (!cached_tokens.empty() && (int)cached_tokens.size() != gl_metal_pos(eng)) {
                    gl_metal_reset(eng);
                    cached_tokens.clear();
                    cached_vis_spans.clear();
                }
                double dec_ms = gl_now_ms() - dec0;
                double tok_s = em.completion_tokens > 0 ? (double)em.completion_tokens * 1000.0 / (dec_ms > 0.01 ? dec_ms : 0.01) : 0.0;
                double avg_acc = spec_steps > 0 ? 1.0 + (double)spec_acc / (double)spec_steps : 1.0;
                em.finish(finish_reason, (int)prompt_toks.size(), cached_hit, ttft_ms, dec_ms, tok_s, avg_acc);
                if (cfg.verbose) {
                    fprintf(stderr, "[glimmer] req=%s prompt=%zu(cached=%d) gen=%d ttft=%.0fms decode=%.1f tok/s (avg_accept=%.2f) tools=%zu\n",
                            em.req_id.c_str(), prompt_toks.size(), cached_hit, em.completion_tokens,
                            ttft_ms, tok_s, avg_acc, em.all_tools.size());
                }
                close(cfd);
                return;
            }

            gl_http_send_json(cfd, 404, "Not Found", "{\"error\":{\"message\":\"not found\"}}");
            close(cfd);
        }).detach();
    }

    psionic_parent_watch_stop(&parent_watch);
    for (auto &ent : snap_lru) gl_metal_snap_free(ent.snap);
    close(lfd);
    gl_metal_close(eng);
    return 0;
}
#endif /* GLIMMER_SERVE_NO_MAIN */

#endif /* PSIONIC_GLIMMER_SERVE_H */
