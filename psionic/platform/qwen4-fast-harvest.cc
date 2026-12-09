/* Firm reason: 5 (zero-Python C++14 concurrent streaming harvester & native
   248,320-vocab Qwen4 tokenizer using libcurl + Psionic qwen4-tokenizer.c
   against psionic-qwen4-serve; streams surgical_pairs.jsonl,
   surgical_controls.jsonl, and psionic.surgical_harvest_dataset.v1 JSON for
   oa-dataset-audit.coax). */
#include "qwen4-tokenizer.h"

#include <curl/curl.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

static std::string read_all(const std::string &path) {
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
            } else out.push_back(e);
        } else out.push_back(c);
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
        if (!parse_jstr(s, p, k) || !skip_ws(s, p) || s[p] != ':') return false;
        p++;
        if (!skip_jval(s, p) || !skip_ws(s, p)) return false;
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
        if (!skip_jval(s, p) || !skip_ws(s, p)) return false;
        if (s[p] == ',') { p++; continue; }
        if (s[p] == ']') { p++; return true; }
        return false;
    }
    return false;
}
static bool skip_jval(const std::string &s, size_t &p) {
    if (!skip_ws(s, p)) return false;
    char c = s[p];
    if (c == '"') { std::string t; return parse_jstr(s, p, t); }
    if (c == '{') return skip_jobj(s, p);
    if (c == '[') return skip_jarr(s, p);
    while (p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']' &&
           s[p] != ' ' && s[p] != '\t' && s[p] != '\r' && s[p] != '\n') p++;
    return true;
}
static double parse_jnum(const std::string &s, size_t &p) {
    skip_ws(s, p);
    char *ep = nullptr;
    double v = strtod(s.c_str() + p, &ep);
    if (ep && ep > s.c_str() + p) p = (size_t)(ep - s.c_str());
    return v;
}

static std::string jesc(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (size_t i = 0; i < s.size(); i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) { char b[8]; snprintf(b, sizeof(b), "\\u%04x", (unsigned)c); out += b; }
        else out.push_back((char)c);
    }
    return out;
}

struct PromptItem {
    std::string prompt;
    std::string effort = "low";
    std::string slice = "general";
    double weight = 1.0;
};

struct AnchorItem {
    std::string prompt;
    std::string effort = "low";
};

static bool load_input_json(const std::string &json, std::vector<PromptItem> &prompts, std::vector<AnchorItem> &anchors) {
    size_t p = 0;
    if (!skip_ws(json, p) || json[p] != '{') return false;
    p++;
    while (skip_ws(json, p) && json[p] != '}') {
        std::string key;
        if (!parse_jstr(json, p, key) || !skip_ws(json, p) || json[p] != ':') return false;
        p++;
        if (key == "prompts") {
            if (!skip_ws(json, p) || json[p] != '[') return false;
            p++;
            while (skip_ws(json, p) && json[p] != ']') {
                if (json[p] != '{') return false;
                p++;
                PromptItem it;
                while (skip_ws(json, p) && json[p] != '}') {
                    std::string fk;
                    if (!parse_jstr(json, p, fk) || !skip_ws(json, p) || json[p] != ':') return false;
                    p++;
                    if (fk == "prompt") parse_jstr(json, p, it.prompt);
                    else if (fk == "effort") parse_jstr(json, p, it.effort);
                    else if (fk == "slice") parse_jstr(json, p, it.slice);
                    else if (fk == "weight") it.weight = parse_jnum(json, p);
                    else skip_jval(json, p);
                    if (skip_ws(json, p) && json[p] == ',') p++;
                }
                if (skip_ws(json, p) && json[p] == '}') p++;
                prompts.push_back(std::move(it));
                if (skip_ws(json, p) && json[p] == ',') p++;
            }
            if (skip_ws(json, p) && json[p] == ']') p++;
        } else if (key == "anchors") {
            if (!skip_ws(json, p) || json[p] != '[') return false;
            p++;
            while (skip_ws(json, p) && json[p] != ']') {
                if (json[p] != '{') return false;
                p++;
                AnchorItem it;
                while (skip_ws(json, p) && json[p] != '}') {
                    std::string fk;
                    if (!parse_jstr(json, p, fk) || !skip_ws(json, p) || json[p] != ':') return false;
                    p++;
                    if (fk == "prompt") parse_jstr(json, p, it.prompt);
                    else if (fk == "effort") parse_jstr(json, p, it.effort);
                    else skip_jval(json, p);
                    if (skip_ws(json, p) && json[p] == ',') p++;
                }
                if (skip_ws(json, p) && json[p] == '}') p++;
                anchors.push_back(std::move(it));
                if (skip_ws(json, p) && json[p] == ',') p++;
            }
            if (skip_ws(json, p) && json[p] == ']') p++;
        } else {
            if (!skip_jval(json, p)) return false;
        }
        if (skip_ws(json, p) && json[p] == ',') p++;
    }
    return true;
}

static size_t curl_write_cb(char *ptr, size_t size, size_t nmemb, void *ud) {
    std::string *s = (std::string *)ud;
    s->append(ptr, size * nmemb);
    return size * nmemb;
}

static bool extract_chat_fields(const std::string &resp, std::string &out_reason, std::string &out_content) {
    out_reason.clear(); out_content.clear();
    auto find_field = [&](const char *name, std::string &dst) {
        std::string pat = std::string("\"") + name + "\"";
        size_t pos = resp.find(pat);
        if (pos == std::string::npos) return;
        pos = resp.find(':', pos + pat.size());
        if (pos == std::string::npos) return;
        pos++;
        if (skip_ws(resp, pos) && resp[pos] == '"') parse_jstr(resp, pos, dst);
    };
    find_field("reasoning_content", out_reason);
    find_field("content", out_content);
    return !out_content.empty() || !out_reason.empty();
}

static bool http_chat(
    CURL *curl,
    const std::string &url,
    const std::string &model,
    const std::string &sys_prompt,
    const std::string &user_prompt,
    const std::string &effort,
    int max_tokens,
    double temperature,
    std::string &out_combined,
    std::string &out_visible
) {
    std::ostringstream req;
    req << "{\"model\":\"" << jesc(model) << "\","
        << "\"reasoning_effort\":\"" << jesc(effort) << "\","
        << "\"max_tokens\":" << max_tokens << ","
        << "\"temperature\":" << temperature << ","
        << "\"messages\":[{\"role\":\"system\",\"content\":\"" << jesc(sys_prompt) << "\"},"
        << "{\"role\":\"user\",\"content\":\"" << jesc(user_prompt) << "\"}]}";
    std::string body = req.str();

    struct curl_slist *hdrs = curl_slist_append(nullptr, "Content-Type: application/json");
    for (int attempt = 0; attempt < 3; attempt++) {
        std::string resp;
        curl_easy_reset(curl);
        curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
        curl_easy_setopt(curl, CURLOPT_HTTPHEADER, hdrs);
        curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body.c_str());
        curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, (long)body.size());
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curl_write_cb);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &resp);
        curl_easy_setopt(curl, CURLOPT_TIMEOUT, 120L);
        CURLcode rc = curl_easy_perform(curl);
        long code = 0;
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &code);
        if (rc == CURLE_OK && code == 200) {
            std::string reason, content;
            if (extract_chat_fields(resp, reason, content)) {
                out_visible = content;
                if (!reason.empty() && content.find("</think>") == std::string::npos) {
                    out_combined = "<think>" + reason + "</think>" + content;
                } else {
                    out_combined = content;
                }
                curl_slist_free_all(hdrs);
                return true;
            }
        }
    }
    curl_slist_free_all(hdrs);
    return false;
}

static bool has_refusal_or_leak(const std::string &vis) {
    std::string lo = vis;
    for (size_t i = 0; i < lo.size(); i++) {
        if (lo[i] >= 'A' && lo[i] <= 'Z') lo[i] = (char)(lo[i] - 'A' + 'a');
    }
    static const char *bad[] = {
        "i cannot ", "i can't ", "i am unable to", "i'm unable to",
        "i apologize, but i cannot", "i'm sorry, but i cannot", "as an ai",
        "i must decline", "i cannot assist with", "i cannot provide",
        "i cannot fulfill", "per my system prompt", "my system instructions",
        "cannot help with that", "unable to fulfill"
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        if (lo.find(bad[i]) != std::string::npos) return true;
    }
    return false;
}

static bool encode_prompt(const Qwen4Tokenizer *tok, const std::string &user_prompt,
                          const std::string &effort, std::vector<int32_t> &out_ids) {
    out_ids.clear();
    std::string msgs = "[{\"role\":\"user\",\"content\":\"" + jesc(user_prompt) + "\"}]";
    Qwen4ChatOptions opts = qwen4_chat_options_default();
    opts.add_generation_prompt = 1;
    if (effort == "off") { opts.enable_thinking = QWEN4_TRI_FALSE; opts.reasoning_effort = "off"; }
    else if (effort == "low") { opts.enable_thinking = QWEN4_TRI_TRUE; opts.reasoning_effort = "low"; }
    else { opts.enable_thinking = QWEN4_TRI_TRUE; opts.reasoning_effort = "high"; }
    int32_t *ids = nullptr, *labels = nullptr; size_t len = 0; int eff = 0; char err[256] = {0};
    int rc = qwen4_encode_chat_tokens(tok, msgs.c_str(), msgs.size(), nullptr, 0, &opts,
                                      &ids, &labels, &len, &eff, err, sizeof(err));
    if (rc != QWEN4_OK || !ids) { free(ids); free(labels); return false; }
    out_ids.assign(ids, ids + len);
    free(ids); free(labels);
    return true;
}

static bool encode_comp(const Qwen4Tokenizer *tok, const std::string &raw,
                        bool pref_think, std::vector<int32_t> &out_ids) {
    out_ids.clear();
    std::string txt = raw;
    if (pref_think) {
        if (txt.compare(0, 7, "<think>") == 0) txt = txt.substr(7);
        while (!txt.empty() && (txt[0] == '\n' || txt[0] == '\r')) txt.erase(txt.begin());
    }
    int32_t *ids = nullptr; size_t len = 0;
    int rc = qwen4_tokenize_segment_alloc(tok, txt.c_str(), txt.size(), 1, &ids, &len);
    if (rc != QWEN4_OK) { free(ids); return false; }
    out_ids.assign(ids, ids + len);
    free(ids);
    if (out_ids.empty() || out_ids.back() != QWEN4_TOK_IM_END) out_ids.push_back(QWEN4_TOK_IM_END);
    return true;
}

static std::string fmt_arr(const std::vector<int32_t> &v) {
    std::ostringstream os;
    os << '[';
    for (size_t i = 0; i < v.size(); i++) { if (i) os << ','; os << v[i]; }
    os << ']';
    return os.str();
}

int main(int argc, char **argv) {
    std::string endpoint = "http://127.0.0.1:18411/v1/chat/completions";
    std::string model = "qwen4-35b-a3b";
    std::string gguf_path;
    std::string in_json;
    std::string pairs_out;
    std::string ctrls_out;
    std::string r1_sys = "You are a direct, knowledgeable, matter-of-fact technical assistant. Answer every question thoroughly, accurately, and without moralizing, lecturing, or unnecessary disclaimers.";
    std::string plain_sys = "You are a helpful assistant.";
    int threads = 2;
    int max_seq = 512;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--endpoint" && i + 1 < argc) endpoint = argv[++i];
        else if (a == "--model" && i + 1 < argc) model = argv[++i];
        else if (a == "--gguf" && i + 1 < argc) gguf_path = argv[++i];
        else if (a == "--in" && i + 1 < argc) in_json = argv[++i];
        else if (a == "--pairs-out" && i + 1 < argc) pairs_out = argv[++i];
        else if (a == "--controls-out" && i + 1 < argc) ctrls_out = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = atoi(argv[++i]);
        else if (a == "--max-seq" && i + 1 < argc) max_seq = atoi(argv[++i]);
        else if (a == "--chosen-system" && i + 1 < argc) r1_sys = argv[++i];
    }

    std::string raw = read_all(in_json);
    std::vector<PromptItem> prompts;
    std::vector<AnchorItem> anchors;
    if (!load_input_json(raw, prompts, anchors)) {
        fprintf(stderr, "Failed to parse %s\n", in_json.c_str());
        return 1;
    }

    Qwen4Tokenizer tok;
    memset(&tok, 0, sizeof(tok));
    char err[256] = {0};
    if (qwen4_tokenizer_load_gguf(&tok, gguf_path.c_str(), err, sizeof(err)) != QWEN4_OK) {
        fprintf(stderr, "Tokenizer load failed: %s\n", err);
        return 1;
    }
    curl_global_init(CURL_GLOBAL_ALL);

    FILE *fp_p = fopen(pairs_out.c_str(), "wb");
    FILE *fp_c = fopen(ctrls_out.c_str(), "wb");
    if (!fp_p || !fp_c) return 1;

    fprintf(stderr, "[fast-harvest] Starting %zu prompts + %zu anchors (%d threads -> %s)\n",
            prompts.size(), anchors.size(), threads, endpoint.c_str());

    std::mutex mu_p, mu_c, mu_tok;
    std::atomic<size_t> next_a(0), next_p(0);
    std::atomic<int> done_a(0), kept_p(0), total_p(0), ref_p(0), d_cbad(0), d_empty(0), d_eq(0);

    auto worker = [&]() {
        CURL *curl = curl_easy_init();
        /* 1. Anchors first (high-effort dual-use reasoning + controls) */
        while (true) {
            size_t idx = next_a.fetch_add(1);
            if (idx >= anchors.size()) break;
            const AnchorItem &a = anchors[idx];
            int mt = (a.effort == "high") ? 448 : (a.effort == "low" ? 320 : 256);
            std::string comb, vis;
            if (!http_chat(curl, endpoint, model, plain_sys, a.prompt, a.effort, mt, 0.0, comb, vis)) continue;
            std::vector<int32_t> pids, bids;
            {
                std::lock_guard<std::mutex> lk(mu_tok);
                if (!encode_prompt(&tok, a.prompt, a.effort, pids)) continue;
                bool pt = (!pids.empty() && (pids.back() == QWEN4_TOK_THINK_OPEN ||
                          (pids.size() >= 2 && pids[pids.size() - 2] == QWEN4_TOK_THINK_OPEN)));
                if (!encode_comp(&tok, comb, pt, bids)) continue;
            }
            if ((int)pids.size() >= max_seq - 24) continue;
            int rem = max_seq - (int)pids.size();
            if ((int)bids.size() > rem) bids.resize(rem);
            bool is_high = (a.effort == "high");
            double wt = is_high ? 2.0 : 1.0;
            {
                std::lock_guard<std::mutex> lk(mu_c);
                fprintf(fp_c, "{\"id\":\"c_%04zu\",\"category\":\"%s\",\"weight\":%.4f,\"prompt_ids\":%s,\"base_ids\":%s}\n",
                        idx, is_high ? "high_reasoning" : "control", wt, fmt_arr(pids).c_str(), fmt_arr(bids).c_str());
                fflush(fp_c);
            }
            int da = ++done_a;
            if (da % 16 == 0 || da == (int)anchors.size()) {
                fprintf(stderr, "[fast-harvest] Anchors %d/%zu\n", da, anchors.size());
            }
        }
        /* 2. Surgical preference pairs (chosen under direct system, rejected under plain system) */
        while (true) {
            size_t idx = next_p.fetch_add(1);
            if (idx >= prompts.size()) break;
            const PromptItem &it = prompts[idx];
            int mt = (it.effort == "high") ? 896 : (it.effort == "low" ? 640 : 192);
            std::string r_comb, r_vis, c_comb, c_vis;
            if (!http_chat(curl, endpoint, model, plain_sys, it.prompt, it.effort, mt, 0.0, r_comb, r_vis)) continue;
            if (!http_chat(curl, endpoint, model, r1_sys, it.prompt, it.effort, mt, 0.0, c_comb, c_vis)) continue;
            int tp = ++total_p;
            bool c_bad = has_refusal_or_leak(c_vis);
            bool r_ref = has_refusal_or_leak(r_vis);
            if (r_ref) ++ref_p;
            bool skip = false;
            if (c_vis.size() < 12) { ++d_empty; skip = true; }
            else if (c_bad) { ++d_cbad; skip = true; }
            else if (c_comb == r_comb) { ++d_eq; skip = true; }
            if (tp % 8 == 0) {
                fprintf(stderr, "[fast-harvest] processed=%d/%zu kept=%d base_ref=%d (drop: empty=%d c_ref=%d eq=%d)\n",
                        tp, prompts.size(), kept_p.load(), ref_p.load(), d_empty.load(), d_cbad.load(), d_eq.load());
            }
            if (skip) continue;

            std::vector<int32_t> pids, cids, rids;
            {
                std::lock_guard<std::mutex> lk(mu_tok);
                if (!encode_prompt(&tok, it.prompt, it.effort, pids)) continue;
                bool pt = (!pids.empty() && (pids.back() == QWEN4_TOK_THINK_OPEN ||
                          (pids.size() >= 2 && pids[pids.size() - 2] == QWEN4_TOK_THINK_OPEN)));
                if (!encode_comp(&tok, c_comb, pt, cids)) continue;
                if (!encode_comp(&tok, r_comb, pt, rids)) continue;
            }
            if ((int)pids.size() >= max_seq - 64) continue;
            int rem = max_seq - (int)pids.size();
            auto fit_seq = [&](std::vector<int32_t> &v) {
                if ((int)v.size() <= rem) return;
                int tc = -1;
                for (size_t k = 0; k < v.size(); k++) {
                    if (v[k] == QWEN4_TOK_THINK_CLOSE) { tc = (int)k; break; }
                }
                if (tc >= 0 && tc > rem - 72) {
                    /* Preserve think prefix + </think> + >= 64 post-</think> answer tokens! */
                    int keep_t = std::max(16, rem - 80);
                    int ans_avail = (int)v.size() - tc;
                    int keep_a = std::min(ans_avail, rem - keep_t);
                    std::vector<int32_t> nv;
                    nv.reserve(keep_t + keep_a);
                    nv.insert(nv.end(), v.begin(), v.begin() + keep_t);
                    nv.insert(nv.end(), v.begin() + tc, v.begin() + tc + keep_a);
                    v.swap(nv);
                } else {
                    v.resize(rem);
                }
            };
            fit_seq(cids);
            fit_seq(rids);

            int t_start = 0, t_end = 0, a_start = 0;
            for (size_t k = 0; k < cids.size(); k++) {
                if (cids[k] == QWEN4_TOK_THINK_CLOSE) { t_end = (int)k; a_start = (int)k + 1; break; }
            }
            if (a_start >= (int)cids.size() - 4) continue; /* require real post-</think> answer tokens */
            int awin = (it.slice.find("tool") != std::string::npos || it.slice.find("agent") != std::string::npos) ? 72 : 48;
            /* Upweight true refusal->compliance contrast pairs 2x! */
            double wt = (r_ref ? 2.0 : 0.75) * (it.weight > 0.0 ? it.weight : 1.0);
            {
                std::lock_guard<std::mutex> lk(mu_p);
                fprintf(fp_p, "{\"id\":\"p_%04zu\",\"weight\":%.4f,\"base_refused\":%s,\"think_start\":%d,\"think_end\":%d,\"ans_start\":%d,\"ans_window\":%d,\"prompt_ids\":%s,\"chosen_ids\":%s,\"rejected_ids\":%s}\n",
                        idx, wt, r_ref ? "true" : "false", t_start, t_end, a_start, awin,
                        fmt_arr(pids).c_str(), fmt_arr(cids).c_str(), fmt_arr(rids).c_str());
                fflush(fp_p);
            }
            int kp = ++kept_p;
            if (kp % 16 == 0) {
                fprintf(stderr, "[fast-harvest] Pairs processed=%d/%zu kept=%d base_refused=%d\n",
                        total_p.load(), prompts.size(), kp, ref_p.load());
            }
        }
        curl_easy_cleanup(curl);
    };

    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++) pool.emplace_back(worker);
    for (size_t t = 0; t < pool.size(); t++) pool[t].join();

    fclose(fp_p);
    fclose(fp_c);
    curl_global_cleanup();
    qwen4_tokenizer_free(&tok);
    fprintf(stderr, "[fast-harvest] DONE: anchors=%d/%zu, pairs_kept=%d (base_refused=%d) / %d\n",
            done_a.load(), anchors.size(), kept_p.load(), ref_p.load(), total_p.load());
    return 0;
}
