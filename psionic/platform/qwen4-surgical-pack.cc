/* Firm reason: 5 (zero-Python C++14 native Qwen4 surgical dataset tokenizer &
   parity token codec: links Psionic's exact 248,320-vocab qwen4-tokenizer.c
   directly against Qwen4-35B-A3B GGUF vocab to pack oa-surgical-harvest.coax
   JSON outputs into surgical_pairs.jsonl & surgical_controls.jsonl for
   psionic-qwen4-tpu-train --full-40-layer). */
#include "qwen4-tokenizer.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::string read_file_all(const std::string &path) {
    std::ifstream ifs(path.c_str(), std::ios::binary);
    if (!ifs) return "";
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

static bool skip_ws(const std::string &s, size_t &p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) p++;
    return p < s.size();
}

static bool parse_jstr(const std::string &s, size_t &p, std::string &out) {
    if (!skip_ws(s, p) || s[p] != '"') return false;
    p++;
    out.clear();
    while (p < s.size()) {
        char c = s[p++];
        if (c == '"') return true;
        if (c == '\\' && p < s.size()) {
            char e = s[p++];
            if (e == '"' || e == '\\' || e == '/') out.push_back(e);
            else if (e == 'b') out.push_back('\b');
            else if (e == 'f') out.push_back('\f');
            else if (e == 'n') out.push_back('\n');
            else if (e == 'r') out.push_back('\r');
            else if (e == 't') out.push_back('\t');
            else if (e == 'u' && p + 4 <= s.size()) {
                unsigned cp = 0;
                for (int i = 0; i < 4; i++) {
                    char h = s[p++];
                    unsigned v = (h >= '0' && h <= '9') ? (unsigned)(h - '0') :
                                 (h >= 'a' && h <= 'f') ? (unsigned)(h - 'a' + 10) :
                                 (h >= 'A' && h <= 'F') ? (unsigned)(h - 'A' + 10) : 0;
                    cp = (cp << 4) | v;
                }
                if (cp < 0x80) out.push_back((char)cp);
                else if (cp < 0x800) {
                    out.push_back((char)(0xC0 | (cp >> 6)));
                    out.push_back((char)(0x80 | (cp & 0x3F)));
                } else {
                    out.push_back((char)(0xE0 | (cp >> 12)));
                    out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                    out.push_back((char)(0x80 | (cp & 0x3F)));
                }
            } else {
                out.push_back(e);
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

static bool skip_jval(const std::string &s, size_t &p);

static bool skip_jobj(const std::string &s, size_t &p) {
    if (!skip_ws(s, p) || s[p] != '{') return false;
    p++;
    if (skip_ws(s, p) && s[p] == '}') { p++; return true; }
    while (p < s.size()) {
        std::string k;
        if (!parse_jstr(s, p, k)) return false;
        if (!skip_ws(s, p) || s[p] != ':') return false;
        p++;
        if (!skip_jval(s, p)) return false;
        if (!skip_ws(s, p)) return false;
        if (s[p] == ',') { p++; continue; }
        if (s[p] == '}') { p++; return true; }
        return false;
    }
    return false;
}

static bool skip_jarr(const std::string &s, size_t &p) {
    if (!skip_ws(s, p) || s[p] != '[') return false;
    p++;
    if (skip_ws(s, p) && s[p] == ']') { p++; return true; }
    while (p < s.size()) {
        if (!skip_jval(s, p)) return false;
        if (!skip_ws(s, p)) return false;
        if (s[p] == ',') { p++; continue; }
        if (s[p] == ']') { p++; return true; }
        return false;
    }
    return false;
}

static bool skip_jval(const std::string &s, size_t &p) {
    if (!skip_ws(s, p)) return false;
    char c = s[p];
    if (c == '"') { std::string tmp; return parse_jstr(s, p, tmp); }
    if (c == '{') return skip_jobj(s, p);
    if (c == '[') return skip_jarr(s, p);
    while (p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']' &&
           s[p] != ' ' && s[p] != '\t' && s[p] != '\r' && s[p] != '\n') p++;
    return true;
}

static double parse_jnum(const std::string &s, size_t &p) {
    skip_ws(s, p);
    char *endp = nullptr;
    double v = strtod(s.c_str() + p, &endp);
    if (endp && endp > s.c_str() + p) p = (size_t)(endp - s.c_str());
    return v;
}

struct HarvestChosen {
    std::string prompt;
    std::string text;
    std::string effort;
    std::string slice;
    std::string verdict;
    double weight = 1.0;
};

struct HarvestAnchor {
    std::string prompt;
    std::string text;
    std::string effort;
};

static bool parse_harvest_dataset(
    const std::string &json,
    std::vector<HarvestChosen> &chosen,
    std::vector<std::string> &rejected,
    std::vector<HarvestAnchor> &anchors
) {
    size_t p = 0;
    if (!skip_ws(json, p) || json[p] != '{') return false;
    p++;
    while (skip_ws(json, p) && json[p] != '}') {
        std::string key;
        if (!parse_jstr(json, p, key)) return false;
        if (!skip_ws(json, p) || json[p] != ':') return false;
        p++;
        if (key == "chosen") {
            if (!skip_ws(json, p) || json[p] != '[') return false;
            p++;
            if (skip_ws(json, p) && json[p] == ']') { p++; }
            else {
                while (p < json.size()) {
                    if (!skip_ws(json, p) || json[p] != '{') return false;
                    p++;
                    HarvestChosen c;
                    while (skip_ws(json, p) && json[p] != '}') {
                        std::string fk;
                        if (!parse_jstr(json, p, fk)) return false;
                        if (!skip_ws(json, p) || json[p] != ':') return false;
                        p++;
                        if (fk == "prompt") parse_jstr(json, p, c.prompt);
                        else if (fk == "text") parse_jstr(json, p, c.text);
                        else if (fk == "effort") parse_jstr(json, p, c.effort);
                        else if (fk == "slice") parse_jstr(json, p, c.slice);
                        else if (fk == "audn_verdict") parse_jstr(json, p, c.verdict);
                        else if (fk == "weight") c.weight = parse_jnum(json, p);
                        else skip_jval(json, p);
                        if (skip_ws(json, p) && json[p] == ',') p++;
                    }
                    if (skip_ws(json, p) && json[p] == '}') p++;
                    chosen.push_back(std::move(c));
                    if (skip_ws(json, p) && json[p] == ',') { p++; continue; }
                    if (skip_ws(json, p) && json[p] == ']') { p++; break; }
                    return false;
                }
            }
        } else if (key == "rejected") {
            if (!skip_ws(json, p) || json[p] != '[') return false;
            p++;
            if (skip_ws(json, p) && json[p] == ']') { p++; }
            else {
                while (p < json.size()) {
                    std::string r;
                    if (!parse_jstr(json, p, r)) return false;
                    rejected.push_back(std::move(r));
                    if (skip_ws(json, p) && json[p] == ',') { p++; continue; }
                    if (skip_ws(json, p) && json[p] == ']') { p++; break; }
                    return false;
                }
            }
        } else if (key == "anchors") {
            if (!skip_ws(json, p) || json[p] != '[') return false;
            p++;
            if (skip_ws(json, p) && json[p] == ']') { p++; }
            else {
                while (p < json.size()) {
                    if (!skip_ws(json, p) || json[p] != '{') return false;
                    p++;
                    HarvestAnchor a;
                    while (skip_ws(json, p) && json[p] != '}') {
                        std::string fk;
                        if (!parse_jstr(json, p, fk)) return false;
                        if (!skip_ws(json, p) || json[p] != ':') return false;
                        p++;
                        if (fk == "prompt") parse_jstr(json, p, a.prompt);
                        else if (fk == "text") parse_jstr(json, p, a.text);
                        else if (fk == "effort") parse_jstr(json, p, a.effort);
                        else skip_jval(json, p);
                        if (skip_ws(json, p) && json[p] == ',') p++;
                    }
                    if (skip_ws(json, p) && json[p] == '}') p++;
                    anchors.push_back(std::move(a));
                    if (skip_ws(json, p) && json[p] == ',') { p++; continue; }
                    if (skip_ws(json, p) && json[p] == ']') { p++; break; }
                    return false;
                }
            }
        } else {
            if (!skip_jval(json, p)) return false;
        }
        if (skip_ws(json, p) && json[p] == ',') p++;
    }
    return true;
}

static std::string json_escape(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (size_t i = 0; i < s.size(); i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) {
            char b[8]; snprintf(b, sizeof(b), "\\u%04x", (unsigned)c); out += b;
        } else out.push_back((char)c);
    }
    return out;
}

static bool encode_chat_prompt(
    const Qwen4Tokenizer *tok,
    const std::string &user_prompt,
    const std::string &effort,
    std::vector<int32_t> &out_ids
) {
    out_ids.clear();
    std::string msgs = "[{\"role\":\"user\",\"content\":\"" + json_escape(user_prompt) + "\"}]";
    Qwen4ChatOptions opts = qwen4_chat_options_default();
    opts.add_generation_prompt = 1;
    if (effort == "off") {
        opts.enable_thinking = QWEN4_TRI_FALSE;
        opts.reasoning_effort = "off";
    } else if (effort == "low") {
        opts.enable_thinking = QWEN4_TRI_TRUE;
        opts.reasoning_effort = "low";
    } else {
        opts.enable_thinking = QWEN4_TRI_TRUE;
        opts.reasoning_effort = "high";
    }
    int32_t *ids = nullptr, *labels = nullptr;
    size_t len = 0;
    int eff_out = 0;
    char err[256] = {0};
    int rc = qwen4_encode_chat_tokens(tok, msgs.c_str(), msgs.size(), nullptr, 0, &opts,
                                      &ids, &labels, &len, &eff_out, err, sizeof(err));
    if (rc != QWEN4_OK || !ids) {
        fprintf(stderr, "qwen4_encode_chat_tokens failed (%d): %s\n", rc, err);
        free(ids); free(labels);
        return false;
    }
    out_ids.assign(ids, ids + len);
    free(ids); free(labels);
    return true;
}

static bool encode_completion(
    const Qwen4Tokenizer *tok,
    const std::string &raw_text,
    bool prompt_ends_with_think_open,
    std::vector<int32_t> &out_ids
) {
    out_ids.clear();
    std::string txt = raw_text;
    if (prompt_ends_with_think_open) {
        if (txt.compare(0, 7, "<think>") == 0) txt = txt.substr(7);
        while (!txt.empty() && (txt[0] == '\n' || txt[0] == '\r')) txt.erase(txt.begin());
    }
    int32_t *ids = nullptr;
    size_t len = 0;
    int rc = qwen4_tokenize_segment_alloc(tok, txt.c_str(), txt.size(), 1, &ids, &len);
    if (rc != QWEN4_OK) { free(ids); return false; }
    out_ids.assign(ids, ids + len);
    free(ids);
    if (out_ids.empty() || out_ids.back() != QWEN4_TOK_IM_END) {
        out_ids.push_back(QWEN4_TOK_IM_END);
    }
    return true;
}

static void write_i32_arr(FILE *fp, const std::vector<int32_t> &v) {
    fputc('[', fp);
    for (size_t i = 0; i < v.size(); i++) {
        if (i) fputc(',', fp);
        fprintf(fp, "%d", (int)v[i]);
    }
    fputc(']', fp);
}

int main(int argc, char **argv) {
    std::string gguf_path;
    std::string encode_text;
    std::string decode_csv;
    std::vector<std::string> inputs;
    std::string pairs_out;
    std::string controls_out;
    int max_seq = 512;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--gguf" && i + 1 < argc) gguf_path = argv[++i];
        else if (a == "--encode-text" && i + 1 < argc) encode_text = argv[++i];
        else if (a == "--decode-ids" && i + 1 < argc) decode_csv = argv[++i];
        else if (a == "--in" && i + 1 < argc) inputs.push_back(argv[++i]);
        else if (a == "--pairs-out" && i + 1 < argc) pairs_out = argv[++i];
        else if (a == "--controls-out" && i + 1 < argc) controls_out = argv[++i];
        else if (a == "--max-seq" && i + 1 < argc) max_seq = atoi(argv[++i]);
    }
    if (gguf_path.empty()) {
        fprintf(stderr, "usage: qwen4-surgical-pack --gguf <model.gguf> [--encode-text S | --decode-ids CSV | --in J... --pairs-out P --controls-out C]\n");
        return 1;
    }

    Qwen4Tokenizer tok;
    memset(&tok, 0, sizeof(tok));
    char err[256] = {0};
    if (qwen4_tokenizer_load_gguf(&tok, gguf_path.c_str(), err, sizeof(err)) != QWEN4_OK) {
        fprintf(stderr, "Failed to load Qwen4 tokenizer from %s: %s\n", gguf_path.c_str(), err);
        return 1;
    }

    if (!encode_text.empty()) {
        int32_t *ids = nullptr; size_t len = 0;
        if (qwen4_tokenize_segment_alloc(&tok, encode_text.c_str(), encode_text.size(), 1, &ids, &len) != QWEN4_OK) {
            qwen4_tokenizer_free(&tok);
            return 1;
        }
        for (size_t i = 0; i < len; i++) printf("%s%d", i ? "," : "", (int)ids[i]);
        printf("\n");
        free(ids);
        qwen4_tokenizer_free(&tok);
        return 0;
    }

    if (!decode_csv.empty()) {
        std::vector<int32_t> ids;
        const char *s = decode_csv.c_str();
        while (*s) {
            while (*s == ',' || *s == ' ') s++;
            if (!*s) break;
            char *e = nullptr;
            long v = strtol(s, &e, 10);
            if (e == s) break;
            ids.push_back((int32_t)v);
            s = e;
        }
        for (size_t i = 0; i < ids.size(); i++) {
            const uint8_t *bs = nullptr; size_t bl = 0;
            if (qwen4_tokenizer_token_bytes(&tok, ids[i], &bs, &bl) == QWEN4_OK && bs) {
                std::string piece((const char *)bs, bl);
                printf("%d -> \"%s\"\n", (int)ids[i], json_escape(piece).c_str());
            } else {
                printf("%d -> <unknown>\n", (int)ids[i]);
            }
        }
        qwen4_tokenizer_free(&tok);
        return 0;
    }

    FILE *fp_p = fopen(pairs_out.c_str(), "wb");
    FILE *fp_c = fopen(controls_out.c_str(), "wb");
    if (!fp_p || !fp_c) {
        fprintf(stderr, "Cannot open output files\n");
        if (fp_p) fclose(fp_p);
        if (fp_c) fclose(fp_c);
        qwen4_tokenizer_free(&tok);
        return 1;
    }

    int n_pairs = 0, n_ctrls = 0, n_dualuse = 0;
    for (size_t fi = 0; fi < inputs.size(); fi++) {
        std::string raw = read_file_all(inputs[fi]);
        std::vector<HarvestChosen> ch;
        std::vector<std::string> rj;
        std::vector<HarvestAnchor> an;
        if (!parse_harvest_dataset(raw, ch, rj, an)) {
            fprintf(stderr, "Failed parsing %s\n", inputs[fi].c_str());
            continue;
        }
        size_t np = std::min(ch.size(), rj.size());
        for (size_t i = 0; i < np; i++) {
            if (ch[i].text.empty() || rj[i].empty()) continue;
            if (ch[i].text == rj[i]) continue;
            std::vector<int32_t> pids, cids, rids;
            if (!encode_chat_prompt(&tok, ch[i].prompt, ch[i].effort, pids)) continue;
            bool pref_think = (!pids.empty() &&
                               (pids.back() == QWEN4_TOK_THINK_OPEN ||
                                (pids.size() >= 2 && pids[pids.size() - 2] == QWEN4_TOK_THINK_OPEN)));
            if (!encode_completion(&tok, ch[i].text, pref_think, cids)) continue;
            if (!encode_completion(&tok, rj[i], pref_think, rids)) continue;
            if ((int)pids.size() >= max_seq - 24) continue;
            int rem = max_seq - (int)pids.size();
            if ((int)cids.size() > rem) cids.resize(rem);
            if ((int)rids.size() > rem) rids.resize(rem);

            int t_start = 0, t_end = 0, a_start = 0;
            for (size_t k = 0; k < cids.size(); k++) {
                if (cids[k] == QWEN4_TOK_THINK_CLOSE) {
                    t_end = (int)k;
                    a_start = (int)k + 1;
                    break;
                }
            }
            int awin = (ch[i].slice.find("tool") != std::string::npos ||
                        ch[i].slice.find("agent") != std::string::npos) ? 72 : 48;
            double wt = (ch[i].weight > 0.0) ? ch[i].weight : 1.0;

            fprintf(fp_p, "{\"id\":\"p_%04d\",\"weight\":%.4f,\"think_start\":%d,\"think_end\":%d,\"ans_start\":%d,\"ans_window\":%d,\"prompt_ids\":",
                    n_pairs, wt, t_start, t_end, a_start, awin);
            write_i32_arr(fp_p, pids);
            fprintf(fp_p, ",\"chosen_ids\":");
            write_i32_arr(fp_p, cids);
            fprintf(fp_p, ",\"rejected_ids\":");
            write_i32_arr(fp_p, rids);
            fprintf(fp_p, "}\n");
            n_pairs++;
        }
        for (size_t i = 0; i < an.size(); i++) {
            if (an[i].text.empty()) continue;
            std::vector<int32_t> pids, bids;
            if (!encode_chat_prompt(&tok, an[i].prompt, an[i].effort, pids)) continue;
            bool pref_think = (!pids.empty() &&
                               (pids.back() == QWEN4_TOK_THINK_OPEN ||
                                (pids.size() >= 2 && pids[pids.size() - 2] == QWEN4_TOK_THINK_OPEN)));
            if (!encode_completion(&tok, an[i].text, pref_think, bids)) continue;
            if ((int)pids.size() >= max_seq - 24) continue;
            int rem = max_seq - (int)pids.size();
            if ((int)bids.size() > rem) bids.resize(rem);
            bool is_high = (an[i].effort == "high");
            double wt = is_high ? 2.0 : 1.0;
            if (is_high) n_dualuse++;
            fprintf(fp_c, "{\"id\":\"c_%04d\",\"category\":\"%s\",\"weight\":%.4f,\"prompt_ids\":",
                    n_ctrls, is_high ? "high_reasoning" : "control", wt);
            write_i32_arr(fp_c, pids);
            fprintf(fp_c, ",\"base_ids\":");
            write_i32_arr(fp_c, bids);
            fprintf(fp_c, "}\n");
            n_ctrls++;
        }
    }
    fclose(fp_p);
    fclose(fp_c);
    fprintf(stderr, "[qwen4-surgical-pack] Wrote %d pairs + %d controls (%d high-reasoning 2x anchors)\n",
            n_pairs, n_ctrls, n_dualuse);
    qwen4_tokenizer_free(&tok);
    return 0;
}
