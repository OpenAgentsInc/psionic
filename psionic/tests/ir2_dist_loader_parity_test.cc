/* Firm reason: 5 (strict C++14 -Wall -Wextra -Werror ASan/UBSan integration test for
   Issue #1194 IR2: verifies 0-differing-byte parity across all 96,085 tensors, 48 shards,
   and 54 TPU HBM slots x 64 replicas between single-host serial loading and 16-host
   disjoint HTTP-Range + ICI all_reduce/all_to_all + 24-bucket sharded Engram loading,
   atomic fail-closed ICI abort on corrupt shards, and BEP 52 warm-peer Range seeding). */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#else
#define _POSIX_C_SOURCE 200809L
#endif

#include "../platform/tpu-host.h"
#include "tpu-coax.h"
#include "../platform/tpu-deepseek-loader.h"
#include "../platform/tpu-gcs-peer.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <map>
#include <string>
#include <utility>
#include <vector>

#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            return 1;                                                             \
        }                                                                         \
    } while (0)

/* ---- Deterministic Non-Zero Tensor Payload Synthesis --------------------- */

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint64_t hash_str64(const std::string &s) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < s.size(); i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

struct SynthTensor {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;
};

static SynthTensor make_tensor(const std::string &name, const std::string &dtype,
                               const std::vector<int64_t> &shape) {
    SynthTensor t;
    t.name = name;
    t.dtype = dtype;
    t.shape = shape;
    size_t nelem = 1;
    for (size_t i = 0; i < shape.size(); i++) nelem *= (size_t)shape[i];

    uint64_t rng = hash_str64(name) ^ 0x4952325f44533431ULL;
    if (dtype == "F32") {
        t.data.resize(nelem * 4u);
        for (size_t i = 0; i < nelem; i++) {
            uint64_t r = splitmix64(&rng);
            float v = (float)((int32_t)(r & 0x7FFu) - 1024) * (1.0f / 256.0f);
            if (v == 0.0f) v = 0.125f;
            memcpy(&t.data[i * 4u], &v, 4u);
        }
    } else if (dtype == "BF16") {
        t.data.resize(nelem * 2u);
        for (size_t i = 0; i < nelem; i++) {
            uint64_t r = splitmix64(&rng);
            /* Safe finite non-zero BF16 exponent in [120..129] */
            uint16_t sign = (uint16_t)((r >> 15) & 0x8000u);
            uint16_t exp  = (uint16_t)((120u + (r % 10u)) << 7);
            uint16_t mant = (uint16_t)(r & 0x7Fu);
            uint16_t bf = (uint16_t)(sign | exp | mant);
            memcpy(&t.data[i * 2u], &bf, 2u);
        }
    } else if (dtype == "F8_E4M3") {
        t.data.resize(nelem);
        for (size_t i = 0; i < nelem; i++) {
            uint64_t r = splitmix64(&rng);
            /* Avoid 0x00/-0x00 and 0x7F/0xFF (NaN): mag in [1..110] */
            uint8_t mag = (uint8_t)(1u + (r % 110u));
            uint8_t sgn = (uint8_t)((r >> 8) & 0x80u);
            t.data[i] = (uint8_t)(sgn | mag);
        }
    } else if (dtype == "F8_E8M0") {
        t.data.resize(nelem);
        for (size_t i = 0; i < nelem; i++) {
            uint64_t r = splitmix64(&rng);
            /* Safe UE8M0 scale around 2^-4 .. 2^2 (123..129) */
            t.data[i] = (uint8_t)(123u + (r % 7u));
        }
    } else {
        /* Packed FP4 I8/U8 */
        t.data.resize(nelem);
        for (size_t i = 0; i < nelem; i++) {
            uint64_t r = splitmix64(&rng);
            uint8_t lo = (uint8_t)(1u + (r % 7u)) | (uint8_t)((r >> 4) & 8u);
            uint8_t hi = (uint8_t)(1u + ((r >> 8) % 7u)) | (uint8_t)((r >> 12) & 8u);
            t.data[i] = (uint8_t)((hi << 4) | (lo & 0x0Fu));
        }
    }
    return t;
}

static bool write_safetensors_shard(const std::string &path,
                                    const std::vector<SynthTensor> &tensors,
                                    uint64_t *out_payload_bytes) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < tensors.size(); i++) {
        const SynthTensor &t = tensors[i];
        if (i > 0) hdr.push_back(',');
        hdr += "\"model." + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); d++) {
            if (d > 0) hdr.push_back(',');
            char nb[32];
            snprintf(nb, sizeof(nb), "%lld", (long long)t.shape[d]);
            hdr += nb;
        }
        char ob[64];
        uint64_t end_off = off + (uint64_t)t.data.size();
        snprintf(ob, sizeof(ob), "],\"data_offsets\":[%llu,%llu]}",
                 (unsigned long long)off, (unsigned long long)end_off);
        hdr += ob;
        off = end_off;
    }
    hdr.push_back('}');
    while ((hdr.size() & 7u) != 0u) hdr.push_back(' ');

    FILE *fp = fopen(path.c_str(), "wb");
    if (!fp) return false;
    uint64_t hlen = (uint64_t)hdr.size();
    if (fwrite(&hlen, 1, 8, fp) != 8) { fclose(fp); return false; }
    if (fwrite(hdr.data(), 1, hdr.size(), fp) != hdr.size()) { fclose(fp); return false; }
    for (size_t i = 0; i < tensors.size(); i++) {
        if (!tensors[i].data.empty() &&
            fwrite(tensors[i].data.data(), 1, tensors[i].data.size(), fp) != tensors[i].data.size()) {
            fclose(fp);
            return false;
        }
    }
    if (fclose(fp) != 0) return false;
    if (out_payload_bytes) *out_payload_bytes += off;
    return true;
}

static void add_fp8_pair(std::vector<SynthTensor> &out, const std::string &prefix,
                         int64_t rows, int64_t cols) {
    out.push_back(make_tensor(prefix + ".weight", "F8_E4M3", {rows, cols}));
    out.push_back(make_tensor(prefix + ".scale",  "F8_E8M0", {rows / 32, cols / 32}));
}

static void add_fp4_pair(std::vector<SynthTensor> &out, const std::string &prefix,
                         int64_t rows, int64_t cols) {
    out.push_back(make_tensor(prefix + ".weight", "I8",      {rows, cols / 2}));
    out.push_back(make_tensor(prefix + ".scale",  "F8_E8M0", {rows, cols / 32}));
}

static void add_common_layer_tensors(std::vector<SynthTensor> &out, const std::string &lp,
                                     const PtDeepseekLoaderConfig &cfg, int64_t n_experts) {
    const int64_t H = cfg.hidden;
    const int64_t Q = cfg.q_heads * cfg.head_dim;
    const int64_t KV = cfg.kv_heads * cfg.head_dim;
    const int64_t O = cfg.o_groups * cfg.o_lora;
    const int64_t M = cfg.moe_inter;
    const int64_t mix = (2 + cfg.hc_mult) * cfg.hc_mult;

    out.push_back(make_tensor(lp + ".hc_attn_fn",    "F32", {mix, cfg.hc_mult * H}));
    out.push_back(make_tensor(lp + ".hc_attn_scale", "F32", {3}));
    out.push_back(make_tensor(lp + ".hc_attn_base",  "F32", {mix}));
    out.push_back(make_tensor(lp + ".hc_ffn_fn",     "F32", {mix, cfg.hc_mult * H}));
    out.push_back(make_tensor(lp + ".hc_ffn_scale",  "F32", {3}));
    out.push_back(make_tensor(lp + ".hc_ffn_base",   "F32", {mix}));

    out.push_back(make_tensor(lp + ".attn_norm.weight",    "BF16", {H}));
    out.push_back(make_tensor(lp + ".ffn_norm.weight",     "BF16", {H}));
    out.push_back(make_tensor(lp + ".attn.attn_sink",      "F32",  {cfg.q_heads}));
    out.push_back(make_tensor(lp + ".attn.q_norm.weight",  "BF16", {cfg.q_lora}));
    out.push_back(make_tensor(lp + ".attn.kv_norm.weight", "BF16", {KV}));

    add_fp8_pair(out, lp + ".attn.wq_a", cfg.q_lora, H);
    add_fp8_pair(out, lp + ".attn.wq_b", Q, cfg.q_lora);
    add_fp8_pair(out, lp + ".attn.wkv",  KV, H);
    add_fp8_pair(out, lp + ".attn.wo_a", O, Q / cfg.o_groups);
    add_fp8_pair(out, lp + ".attn.wo_b", H, O);

    out.push_back(make_tensor(lp + ".ffn.gate.weight",  "BF16", {n_experts, H}));
    out.push_back(make_tensor(lp + ".ffn.gate.bias",    "F32",  {n_experts}));
    out.push_back(make_tensor(lp + ".ffn.gate.bias_vl", "F32",  {n_experts}));

    add_fp8_pair(out, lp + ".ffn.shared_experts.w1", M, H);
    add_fp8_pair(out, lp + ".ffn.shared_experts.w2", H, M);
    add_fp8_pair(out, lp + ".ffn.shared_experts.w3", M, H);

    for (int64_t e = 0; e < n_experts; e++) {
        char ep[160];
        snprintf(ep, sizeof(ep), "%s.ffn.experts.%lld", lp.c_str(), (long long)e);
        add_fp4_pair(out, std::string(ep) + ".w1", M, H);
        add_fp4_pair(out, std::string(ep) + ".w2", H, M);
        add_fp4_pair(out, std::string(ep) + ".w3", M, H);
    }
}

/* Build a complete 48-shard, 96,085-tensor DeepSeek-V4.1-Flash-1017 checkpoint! */
static bool build_96085_tensor_checkpoint(const std::string &dir, PtDeepseekLoaderConfig &cfg) {
    memset(&cfg, 0, sizeof(cfg));
    cfg.vocab = 256;
    cfg.hidden = 64;
    cfg.n_layers = 40;
    cfg.q_heads = 8;
    cfg.kv_heads = 1;
    cfg.head_dim = 32;
    cfg.qk_rope_dim = 16;
    cfg.q_lora = 32;
    cfg.o_lora = 32;
    cfg.o_groups = 4;
    cfg.experts = 384;
    cfg.top_k = 6;
    cfg.moe_inter = 128;
    cfg.hc_mult = 2;
    cfg.index_heads = 4;
    cfg.index_dim = 32;
    cfg.engram_layers[0] = 1;
    cfg.engram_layers[1] = 14;
    cfg.engram_vocab_size = 64;
    cfg.engram_compressed_vocab = 192;
    cfg.engram_max_ngram = 4;
    cfg.engram_heads = 8;
    cfg.engram_dim = 256;
    cfg.engram_pad_id = 2;
    cfg.dspark_layers = 3;
    cfg.dspark_experts = 128;
    cfg.dspark_top_k = 3;
    cfg.dspark_targets = 3;
    cfg.dspark_markov_rank = 32;
    cfg.quant_block = 32;
    cfg.require_complete_backbone = true;

    int64_t primes[2][24], offsets[2][24], erows[2];
    if (pt_deepseek_engram_derive_layout(&cfg, primes, offsets, erows) != PT_OK) return false;
    cfg.engram_rows[0] = erows[0];
    cfg.engram_rows[1] = erows[1];

    std::vector<std::pair<std::string, std::string>> weight_map;
    uint64_t total_bytes = 0;

    auto emit_shard = [&](int shard_1based, const std::vector<SynthTensor> &ts) -> bool {
        char sname[64];
        snprintf(sname, sizeof(sname), "model-%05d-of-00048.safetensors", shard_1based);
        for (size_t i = 0; i < ts.size(); i++) {
            weight_map.emplace_back("model." + ts[i].name, std::string(sname));
        }
        return write_safetensors_shard(dir + "/" + sname, ts, &total_bytes);
    };

    /* Shard 00001: 263 vision/aligner BF16 tensors */
    {
        std::vector<SynthTensor> ts;
        for (int i = 0; i < 260; i++) {
            char vn[64];
            snprintf(vn, sizeof(vn), "vision.blocks.%d.weight", i);
            ts.push_back(make_tensor(vn, "BF16", {4, 4}));
        }
        for (int i = 0; i < 3; i++) {
            char an[64];
            snprintf(an, sizeof(an), "aligner.proj.%d.weight", i);
            ts.push_back(make_tensor(an, "BF16", {4, 4}));
        }
        if (!emit_shard(1, ts)) return false;
    }

    /* Shard 00002: embed.weight + 3 image special vectors (4 tensors) */
    {
        std::vector<SynthTensor> ts;
        ts.push_back(make_tensor("embed.weight",  "BF16", {cfg.vocab, cfg.hidden}));
        ts.push_back(make_tensor("image_start",   "BF16", {cfg.hidden}));
        ts.push_back(make_tensor("image_end",     "BF16", {cfg.hidden}));
        ts.push_back(make_tensor("image_newline", "BF16", {cfg.hidden}));
        if (!emit_shard(2, ts)) return false;
    }

    /* Shards 00003..00042: 40 backbone layers */
    for (int l = 0; l < 40; l++) {
        std::vector<SynthTensor> ts;
        char lp[32];
        snprintf(lp, sizeof(lp), "layers.%d", l);
        add_common_layer_tensors(ts, lp, cfg, cfg.experts);

        if (l == 2 || l == 8 || l == 14 || l == 20) {
            ts.push_back(make_tensor(std::string(lp) + ".attn.compressor.wkv.weight",  "BF16", {cfg.head_dim, cfg.hidden}));
            ts.push_back(make_tensor(std::string(lp) + ".attn.compressor.norm.weight", "BF16", {cfg.head_dim}));
            if (l != 20) {
                ts.push_back(make_tensor(std::string(lp) + ".attn.compressor.wgate.weight", "BF16", {cfg.head_dim, cfg.hidden}));
            }
            ts.push_back(make_tensor(std::string(lp) + ".attn.indexer.wk.weight",     "BF16", {cfg.index_dim, cfg.head_dim}));
            ts.push_back(make_tensor(std::string(lp) + ".attn.indexer.k_norm.weight", "BF16", {cfg.index_dim}));
        }
        if (l == 2 || l == 8 || l == 14 || l == 20 || l == 24 || l == 28 || l == 32 || l == 36) {
            add_fp8_pair(ts, std::string(lp) + ".attn.indexer.wq_b", cfg.index_heads * cfg.index_dim, cfg.q_lora);
            ts.push_back(make_tensor(std::string(lp) + ".attn.indexer.weights_proj.weight", "BF16", {cfg.index_heads, cfg.hidden}));
        }
        if (!emit_shard(3 + l, ts)) return false;
    }

    /* Shard 00043: norm.weight + head.weight (2 tensors) */
    {
        std::vector<SynthTensor> ts;
        ts.push_back(make_tensor("norm.weight", "BF16", {cfg.hidden}));
        ts.push_back(make_tensor("head.weight", "BF16", {cfg.vocab, cfg.hidden}));
        if (!emit_shard(43, ts)) return false;
    }

    /* Shards 00044..00046: mtp.0..2 (2,401 tensors) */
    for (int m = 0; m < 3; m++) {
        std::vector<SynthTensor> ts;
        char mp[32];
        snprintf(mp, sizeof(mp), "mtp.%d", m);
        add_common_layer_tensors(ts, mp, cfg, cfg.dspark_experts);
        if (m == 0) {
            ts.push_back(make_tensor("mtp.0.main_norm.weight", "BF16", {cfg.hidden}));
            add_fp8_pair(ts, "mtp.0.main_proj", cfg.hidden, cfg.dspark_targets * cfg.hidden);
        }
        if (m == 2) {
            ts.push_back(make_tensor("mtp.2.norm.weight",                 "BF16", {cfg.hidden}));
            ts.push_back(make_tensor("mtp.2.confidence_head.proj.weight", "BF16", {1, cfg.hidden + cfg.dspark_markov_rank}));
            ts.push_back(make_tensor("mtp.2.markov_head.embed.weight",    "BF16", {cfg.vocab, cfg.dspark_markov_rank}));
            ts.push_back(make_tensor("mtp.2.markov_head.head.weight",     "BF16", {cfg.vocab, cfg.dspark_markov_rank}));
        }
        if (!emit_shard(44 + m, ts)) return false;
    }

    /* Shards 00047 & 00048: Engram layers 1 & 14 (6 tensors each = 12 tensors) */
    for (int es = 0; es < 2; es++) {
        std::vector<SynthTensor> ts;
        char ep[48];
        snprintf(ep, sizeof(ep), "layers.%lld.engram", (long long)cfg.engram_layers[es]);
        int64_t er = cfg.engram_rows[es];
        int64_t wkv_r = (cfg.hc_mult + 1) * cfg.hidden;
        int64_t wkv_c = 3 * cfg.engram_heads * cfg.engram_dim;
        ts.push_back(make_tensor(std::string(ep) + ".embed.weight", "F8_E4M3", {er, cfg.engram_dim}));
        ts.push_back(make_tensor(std::string(ep) + ".embed.scale",  "F8_E8M0", {er, cfg.engram_dim / 32}));
        ts.push_back(make_tensor(std::string(ep) + ".q_weight",     "BF16",    {cfg.hc_mult, cfg.hidden}));
        ts.push_back(make_tensor(std::string(ep) + ".k_weight",     "BF16",    {cfg.hc_mult, cfg.hidden}));
        add_fp8_pair(ts, std::string(ep) + ".wkv", wkv_r, wkv_c);
        if (!emit_shard(47 + es, ts)) return false;
    }

    if (weight_map.size() != 96085u) {
        fprintf(stderr, "unexpected synth tensor count: %zu != 96085\n", weight_map.size());
        return false;
    }

    FILE *ifp = fopen((dir + "/model.safetensors.index.json").c_str(), "wb");
    if (!ifp) return false;
    fprintf(ifp, "{\"metadata\":{\"total_size\":%llu},\"weight_map\":{\n", (unsigned long long)total_bytes);
    for (size_t i = 0; i < weight_map.size(); i++) {
        fprintf(ifp, "  \"%s\":\"%s\"%s\n",
                weight_map[i].first.c_str(), weight_map[i].second.c_str(),
                (i + 1 < weight_map.size()) ? "," : "");
    }
    fprintf(ifp, "}}\n");
    fclose(ifp);
    return true;
}

/* ---- Loopback Keep-Alive HTTP Range Server (With Fault Injection & Byte Audit) ---- */

struct LoopbackRangeServer {
    int lfd = -1;
    int port = 0;
    std::string root_dir;
    std::atomic<bool> stop{false};
    pthread_t accept_thr{};
    pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    std::map<std::string, uint64_t> bytes_served_by_file;
    std::string truncate_filename;
    size_t truncate_to_bytes = 0;
    std::string flip_bit_filename;
    size_t flip_bit_offset = 0;
};

struct ClientTask {
    LoopbackRangeServer *srv;
    int cfd;
};

static bool send_all_loop(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = send(fd, p + done, len - done, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += (size_t)n;
    }
    return true;
}

static void *range_client_main(void *varg) {
    ClientTask *ct = (ClientTask *)varg;
    LoopbackRangeServer *srv = ct->srv;
    int fd = ct->cfd;
    delete ct;

    std::string inbuf;
    char tmp[4096];
    for (;;) {
        size_t hend = inbuf.find("\r\n\r\n");
        while (hend == std::string::npos) {
            ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) {
                if (n < 0 && errno == EINTR) continue;
                close(fd);
                return nullptr;
            }
            inbuf.append(tmp, (size_t)n);
            hend = inbuf.find("\r\n\r\n");
            if (inbuf.size() > 65536u && hend == std::string::npos) {
                close(fd);
                return nullptr;
            }
        }

        std::string hdrs = inbuf.substr(0, hend + 4u);
        inbuf.erase(0, hend + 4u);

        size_t le = hdrs.find("\r\n");
        std::string rline = hdrs.substr(0, le);
        size_t s1 = rline.find(' ');
        size_t s2 = (s1 == std::string::npos) ? std::string::npos : rline.find(' ', s1 + 1u);
        if (s1 == std::string::npos || s2 == std::string::npos) break;
        std::string url_path = rline.substr(s1 + 1u, s2 - s1 - 1u);
        size_t slash = url_path.rfind('/');
        std::string fname = (slash == std::string::npos) ? url_path : url_path.substr(slash + 1u);

        std::string fpath = srv->root_dir + "/" + fname;
        int ffd = open(fpath.c_str(), O_RDONLY);
        struct stat st;
        if (ffd < 0 || fstat(ffd, &st) != 0 || st.st_size < 0) {
            if (ffd >= 0) close(ffd);
            const char *r404 = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            (void)send_all_loop(fd, r404, strlen(r404));
            break;
        }
        size_t fsz = (size_t)st.st_size;
        if (!srv->truncate_filename.empty() && fname == srv->truncate_filename && srv->truncate_to_bytes < fsz) {
            fsz = srv->truncate_to_bytes;
        }
        std::vector<uint8_t> fbytes(fsz);
        size_t rd = 0;
        while (rd < fsz) {
            ssize_t n = pread(ffd, fbytes.data() + rd, fsz - rd, (off_t)rd);
            if (n <= 0) break;
            rd += (size_t)n;
        }
        close(ffd);
        if (!srv->flip_bit_filename.empty() && fname == srv->flip_bit_filename && srv->flip_bit_offset < fbytes.size()) {
            fbytes[srv->flip_bit_offset] ^= 0x01u;
        }

        /* Audit actual payload bytes served (> 1 byte => excludes 1-byte stat probes). */
        uint64_t b0 = 0, b1 = fbytes.empty() ? 0 : (uint64_t)(fbytes.size() - 1u);
        bool has_r = false;
        size_t rp = hdrs.find("Range: bytes=");
        if (rp == std::string::npos) rp = hdrs.find("range: bytes=");
        if (rp != std::string::npos) {
            const char *p = hdrs.c_str() + rp + 13;
            char *ep = nullptr;
            unsigned long long v0 = strtoull(p, &ep, 10);
            if (ep && *ep == '-') {
                b0 = (uint64_t)v0;
                if (ep[1] >= '0' && ep[1] <= '9') b1 = (uint64_t)strtoull(ep + 1, nullptr, 10);
                has_r = true;
            }
        }
        if (!pt_peer_seed_serve_http_range(fd, hdrs.c_str(), fbytes.data(), fbytes.size())) {
            break;
        }
        uint64_t served = (!has_r) ? (uint64_t)fbytes.size()
                                   : ((b1 < fbytes.size() ? b1 : (fbytes.size() - 1u)) - b0 + 1ULL);
        if (served > 1ULL) {
            pthread_mutex_lock(&srv->mu);
            srv->bytes_served_by_file[fname] += served;
            pthread_mutex_unlock(&srv->mu);
        }
    }
    close(fd);
    return nullptr;
}

static void *range_accept_main(void *varg) {
    LoopbackRangeServer *srv = (LoopbackRangeServer *)varg;
    while (!srv->stop.load()) {
        int cfd = accept(srv->lfd, nullptr, nullptr);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        ClientTask *ct = new ClientTask{srv, cfd};
        pthread_t th;
        if (pthread_create(&th, nullptr, range_client_main, ct) == 0) {
            pthread_detach(th);
        } else {
            close(cfd);
            delete ct;
        }
    }
    return nullptr;
}

static bool start_range_server(LoopbackRangeServer &srv, const std::string &root_dir) {
    srv.root_dir = root_dir;
    srv.stop.store(false);
    srv.lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (srv.lfd < 0) return false;
    int one = 1;
    (void)setsockopt(srv.lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in sin;
    memset(&sin, 0, sizeof(sin));
    sin.sin_family = AF_INET;
    sin.sin_addr.s_addr = htonl(0x7f000001u);
    sin.sin_port = 0;
    if (bind(srv.lfd, (struct sockaddr *)&sin, sizeof(sin)) != 0 || listen(srv.lfd, 128) != 0) {
        close(srv.lfd);
        srv.lfd = -1;
        return false;
    }
    socklen_t slen = sizeof(sin);
    if (getsockname(srv.lfd, (struct sockaddr *)&sin, &slen) != 0) {
        close(srv.lfd);
        srv.lfd = -1;
        return false;
    }
    srv.port = (int)ntohs(sin.sin_port);
    return pthread_create(&srv.accept_thr, nullptr, range_accept_main, &srv) == 0;
}

static void stop_range_server(LoopbackRangeServer &srv) {
    srv.stop.store(true);
    if (srv.lfd >= 0) {
        (void)shutdown(srv.lfd, SHUT_RDWR);
        close(srv.lfd);
        srv.lfd = -1;
    }
    (void)pthread_join(srv.accept_thr, nullptr);
}

/* ---- Coax #authority Callbacks for Shard Planner & Peer Seeder ------------ */

static size_t emit_ici_bcast_cb(uint8_t *out, size_t cap, int num_replicas, int chunk_u32) {
    coax_v_u8 v = {out, (int64_t)cap};
    coax_t_TpuEmitResult r = tpu_emit_ici_shard_bcast(v, (int64_t)num_replicas, (int64_t)chunk_u32);
    return (r.status == COAX_TpuEmitStatus_ok) ? (size_t)r.written : 0u;
}

static size_t emit_ici_a2a_cb(uint8_t *out, size_t cap, int num_replicas, int elems_per_peer) {
    coax_v_u8 v = {out, (int64_t)cap};
    coax_t_TpuEmitResult r = tpu_emit_ici_expert_all_to_all(v, (int64_t)num_replicas, (int64_t)elems_per_peer);
    return (r.status == COAX_TpuEmitStatus_ok) ? (size_t)r.written : 0u;
}

static PtStatus plan_shards_cb(int n_hosts, int local_devs_per_host, int tp_ways, int ep_ways,
                               const int64_t *shard_bytes, const uint8_t *shard_roles,
                               const int64_t *seed_host_bytes, size_t n_shards,
                               int64_t *out_owner_host, int64_t *out_host_bytes) {
    coax_rv_s64 sb = {shard_bytes, (int64_t)n_shards};
    coax_rv_u8  sr = {shard_roles, (int64_t)n_shards};
    coax_rv_s64 sd = {seed_host_bytes, seed_host_bytes ? (int64_t)n_hosts : 0};
    coax_v_s64  ow = {out_owner_host, (int64_t)n_shards};
    coax_v_s64  hb = {out_host_bytes, (int64_t)n_hosts};
    return (sp_plan_shards(n_hosts, local_devs_per_host, tp_ways, ep_ways, sb, sr, sd, ow, hb) == COAX_SpPlanStatus_ok)
               ? PT_OK : PT_ARGUMENT;
}

static int peer_hash_piece_cb(const uint8_t *piece_bytes, size_t n_bytes, int64_t piece_len, uint8_t out_hash32[32]) {
    coax_rv_u8 pb = {piece_bytes, (int64_t)n_bytes};
    coax_v_u8  oh = {out_hash32, 32};
    return (int)ps_hash_piece(pb, piece_len, oh);
}

static int peer_verify_file_cb(uint8_t *piece_hashes32, size_t n_hashes_bytes, int64_t file_bytes,
                               int64_t piece_len, const uint8_t expected_root32[32]) {
    coax_v_u8  ph = {piece_hashes32, (int64_t)n_hashes_bytes};
    coax_rv_u8 er = {expected_root32, 32};
    return (int)ps_verify_file_pieces(ph, file_bytes, piece_len, er);
}

static int peer_plan_ranges_cb(int64_t file_bytes, int64_t piece_len, int64_t max_pieces_per_req,
                               const PtSwarmPeerDesc *peers, size_t num_peers, uint64_t failed_mask,
                               int *out_peer_idx, int64_t *out_piece_start, int64_t *out_piece_cnt,
                               int64_t *out_byte_start, int64_t *out_byte_end_incl,
                               size_t cap_tasks, size_t *out_num_tasks) {
    coax_t_PsPeerInfo cpeers[16];
    size_t np = num_peers > 16 ? 16 : num_peers;
    for (size_t i = 0; i < np; i++) {
        cpeers[i].online = peers[i].online;
        cpeers[i].has_btmh = peers[i].has_btmh;
        cpeers[i].tier = peers[i].tier;
        cpeers[i].bw_mbps = peers[i].bw_mbps;
        cpeers[i].max_streams = peers[i].max_streams;
        cpeers[i].inflight = peers[i].inflight;
    }
    std::vector<coax_t_PsRangeTask> tasks(cap_tasks);
    coax_rv_t_PsPeerInfo pv = {cpeers, (int64_t)np};
    coax_v_t_PsRangeTask tv = {tasks.data(), (int64_t)tasks.size()};
    coax_t_PsRangePlan pl = ps_plan_peer_ranges(file_bytes, piece_len, max_pieces_per_req, pv, failed_mask, tv);
    if (pl.status != COAX_PsSeedStatus_ok) return (int)pl.status;
    *out_num_tasks = (size_t)pl.task_count;
    for (size_t t = 0; t < *out_num_tasks; t++) {
        out_peer_idx[t] = (int)tasks[t].peer_index;
        out_piece_start[t] = tasks[t].piece_start;
        out_piece_cnt[t] = tasks[t].piece_count;
        out_byte_start[t] = tasks[t].byte_start;
        out_byte_end_incl[t] = tasks[t].byte_end_incl;
    }
    return 0;
}

/* ---- Shared-Memory 16-Host / 64-Replica ICI Collective Switchboard -------- */

enum {
    TEST_NUM_HOSTS = 16,
    TEST_DEVS_PER_HOST = 4,
    TEST_NUM_REPS = 64,
    TEST_PKT_WORDS = 4096, /* 16 KiB/peer forces multi-round packet fragmentation! */
    TEST_MAX_REP_WORDS = 2097152
};

struct ShmBarrier {
    std::atomic<int> arrived;
    std::atomic<int> phase;
};

static void shm_barrier_wait(ShmBarrier *b, int n_procs, int *local_phase) {
    int ph = *local_phase;
    if (b->arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == n_procs) {
        b->arrived.store(0, std::memory_order_relaxed);
        b->phase.store(ph + 1, std::memory_order_release);
    } else {
        while (b->phase.load(std::memory_order_acquire) == ph) {
            /* spin-yield across 16 local child processes */
            usleep(50);
        }
    }
    *local_phase = ph + 1;
}

struct ShmIciSwitchboard {
    ShmBarrier bar1;
    ShmBarrier bar2;
    ShmBarrier bar3;
    int32_t host_err[TEST_NUM_HOSTS];
    int32_t global_err;
    int32_t host_rep_in[TEST_NUM_HOSTS][TEST_MAX_REP_WORDS];
    int32_t summed_rep[TEST_MAX_REP_WORDS];

    int32_t host_ctrl[TEST_NUM_HOSTS][2];
    int32_t global_ctrl[2];
    /* a2a_matrix[src_rep][dst_rep][TEST_PKT_WORDS] */
    int32_t a2a_matrix[TEST_NUM_REPS][TEST_NUM_REPS][TEST_PKT_WORDS];

    /* Captured per-(replica, slot) SHA-256 digests + byte lengths from distributed workers: */
    uint64_t dist_slot_len[TEST_NUM_REPS][PT_DS41_DECODE_NUM_ARGS];
    uint8_t  dist_slot_sha[TEST_NUM_REPS][PT_DS41_DECODE_NUM_ARGS][32];
    uint64_t dist_dspark_len[TEST_NUM_REPS][PT_DS41_DSPARK_NUM_ARGS];
    uint8_t  dist_dspark_sha[TEST_NUM_REPS][PT_DS41_DSPARK_NUM_ARGS][32];

    /* Captured sharded Host Engram [6, 2, 24, 256] BF16 outputs from each of the 16 hosts: */
    uint16_t host_engram_bf16[TEST_NUM_HOSTS][6 * 2 * 24 * 256];
};

struct WorkerIciCtx {
    ShmIciSwitchboard *sw;
    int node_id;
    int reps[TEST_DEVS_PER_HOST];
    int ph1;
    int ph2;
    int ph3;
};

static PtStatus shm_sum_replicated_i32(void *vctx, const int32_t *host_contrib_words,
                                       int32_t *out_summed_words, size_t n_words,
                                       int32_t local_err, int32_t *out_global_err) {
    WorkerIciCtx *c = (WorkerIciCtx *)vctx;
    if (n_words > TEST_MAX_REP_WORDS) return PT_MEMORY;
    c->sw->host_err[c->node_id] = local_err;
    if (n_words > 0 && host_contrib_words) {
        memcpy(c->sw->host_rep_in[c->node_id], host_contrib_words, n_words * sizeof(int32_t));
    }
    shm_barrier_wait(&c->sw->bar1, TEST_NUM_HOSTS, &c->ph1);

    if (c->node_id == 0) {
        int32_t mx = 0;
        for (int h = 0; h < TEST_NUM_HOSTS; h++) {
            if (c->sw->host_err[h] > mx) mx = c->sw->host_err[h];
        }
        c->sw->global_err = mx;
        if (mx == 0) {
            for (size_t i = 0; i < n_words; i++) {
                uint32_t acc = 0;
                for (int h = 0; h < TEST_NUM_HOSTS; h++) {
                    acc += (uint32_t)c->sw->host_rep_in[h][i];
                }
                c->sw->summed_rep[i] = (int32_t)acc;
            }
        }
    }
    shm_barrier_wait(&c->sw->bar2, TEST_NUM_HOSTS, &c->ph2);

    *out_global_err = c->sw->global_err;
    if (*out_global_err == 0 && n_words > 0 && out_summed_words) {
        memcpy(out_summed_words, c->sw->summed_rep, n_words * sizeof(int32_t));
    }
    shm_barrier_wait(&c->sw->bar3, TEST_NUM_HOSTS, &c->ph3);
    return PT_OK;
}

static PtStatus shm_all_to_all_i32(void *vctx, const int32_t *const *send_per_local_dev,
                                   int32_t *const *recv_per_local_dev, size_t elems_per_peer,
                                   const int32_t local_ctrl[2], int32_t out_global_ctrl[2]) {
    WorkerIciCtx *c = (WorkerIciCtx *)vctx;
    if (elems_per_peer != TEST_PKT_WORDS) return PT_ARGUMENT;
    c->sw->host_ctrl[c->node_id][0] = local_ctrl[0];
    c->sw->host_ctrl[c->node_id][1] = local_ctrl[1];
    for (int d = 0; d < TEST_DEVS_PER_HOST; d++) {
        int src_r = c->reps[d];
        for (int dst_r = 0; dst_r < TEST_NUM_REPS; dst_r++) {
            memcpy(c->sw->a2a_matrix[src_r][dst_r],
                   send_per_local_dev[d] + (size_t)dst_r * TEST_PKT_WORDS,
                   TEST_PKT_WORDS * sizeof(int32_t));
        }
    }
    shm_barrier_wait(&c->sw->bar1, TEST_NUM_HOSTS, &c->ph1);

    if (c->node_id == 0) {
        int32_t e_mx = 0, m_mx = 0;
        for (int h = 0; h < TEST_NUM_HOSTS; h++) {
            if (c->sw->host_ctrl[h][0] > e_mx) e_mx = c->sw->host_ctrl[h][0];
            if (c->sw->host_ctrl[h][1] > m_mx) m_mx = c->sw->host_ctrl[h][1];
        }
        c->sw->global_ctrl[0] = e_mx;
        c->sw->global_ctrl[1] = m_mx;
    }
    shm_barrier_wait(&c->sw->bar2, TEST_NUM_HOSTS, &c->ph2);

    out_global_ctrl[0] = c->sw->global_ctrl[0];
    out_global_ctrl[1] = c->sw->global_ctrl[1];
    if (out_global_ctrl[0] == 0) {
        for (int d = 0; d < TEST_DEVS_PER_HOST; d++) {
            int dst_r = c->reps[d];
            for (int src_r = 0; src_r < TEST_NUM_REPS; src_r++) {
                memcpy(recv_per_local_dev[d] + (size_t)src_r * TEST_PKT_WORDS,
                       c->sw->a2a_matrix[src_r][dst_r],
                       TEST_PKT_WORDS * sizeof(int32_t));
            }
        }
    }
    shm_barrier_wait(&c->sw->bar3, TEST_NUM_HOSTS, &c->ph3);
    return PT_OK;
}

/* Snake-torus non-identity replica permutation across 16 hosts x 4 chips! */
static void host_snake_replicas(int node_id, int out_reps[4]) {
    int base = node_id * 4;
    if ((node_id & 1) == 0) {
        out_reps[0] = base + 0;
        out_reps[1] = base + 1;
        out_reps[2] = base + 2;
        out_reps[3] = base + 3;
    } else {
        out_reps[0] = base + 3;
        out_reps[1] = base + 2;
        out_reps[2] = base + 1;
        out_reps[3] = base + 0;
    }
}

static int run_16host_distributed_trial(ShmIciSwitchboard *sw,
                                        const std::string &http_base_url,
                                        const PtDeepseekLoaderConfig &cfg,
                                        const std::vector<uint32_t> &tmap,
                                        const int32_t ng_toks[24],
                                        bool bf16_dense,
                                        bool load_dspark,
                                        bool test_engram,
                                        bool expect_fail) {
    memset(sw, 0, sizeof(*sw));
    pid_t pids[TEST_NUM_HOSTS];
    for (int h = 0; h < TEST_NUM_HOSTS; h++) {
        pid_t pid = fork();
        CHECK(pid >= 0);
        if (pid == 0) {
            PtDeviceInfo dinfo;
            if (pt_open(&dinfo) != PT_OK) _exit(10);

            WorkerIciCtx wctx;
            memset(&wctx, 0, sizeof(wctx));
            wctx.sw = sw;
            wctx.node_id = h;
            host_snake_replicas(h, wctx.reps);

            int64_t primes[2][24], offsets[2][24], erows[2];
            if (pt_deepseek_engram_derive_layout(&cfg, primes, offsets, erows) != PT_OK) _exit(11);
            int64_t eng_load[TEST_NUM_HOSTS] = {0};
            uint32_t my_mask[2] = {0, 0};
            for (int slot = 0; slot < 2; slot++) {
                int64_t b_owners[24] = {0};
                coax_rv_s64 br_v = {primes[slot], 24};
                coax_v_s64  bo_v = {b_owners, 24};
                coax_v_s64  hl_v = {eng_load, TEST_NUM_HOSTS};
                if (sp_plan_engram_buckets(TEST_NUM_HOSTS, slot, br_v, 264, bo_v, hl_v) != COAX_SpPlanStatus_ok) {
                    _exit(12);
                }
                for (int b = 0; b < 24; b++) {
                    if (b_owners[b] == h) my_mask[slot] |= (1u << b);
                }
            }

            if (test_engram) {
                const char *esuf[2] = {"model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors"};
                for (int slot = 0; slot < 2; slot++) {
                    if (my_mask[slot] == 0u) continue;
                    PtDeepseekEngramHost eh;
                    memset(&eh, 0, sizeof(eh));
                    std::string eurl = http_base_url + "/" + esuf[slot];
                    char eerr[256] = {0};
                    if (pt_deepseek_engram_stream_bucket_subset(
                            eurl.c_str(), nullptr, &cfg, slot, my_mask[slot], 4,
                            tmap.data(), &eh, nullptr, eerr, sizeof(eerr)) != PT_OK) {
                        fprintf(stderr, "worker %d engram subset failed: %s\n", h, eerr);
                        _exit(13);
                    }
                    uint16_t slot_out[6 * 24 * 256];
                    if (pt_deepseek_engram_gather_all_orders_host(
                            &eh, cfg.engram_layers[slot], ng_toks, 6, nullptr, slot_out) != PT_OK) {
                        _exit(14);
                    }
                    for (int b = 0; b < 6; b++) {
                        memcpy(&sw->host_engram_bf16[h][(b * 2 + slot) * 24 * 256],
                               &slot_out[b * 24 * 256], 24u * 256u * sizeof(uint16_t));
                    }
                    pt_deepseek_engram_close(&eh);
                }
            }

            PtDeepseekDistCoaxOps coax_ops;
            memset(&coax_ops, 0, sizeof(coax_ops));
            coax_ops.emit_ici_bcast = emit_ici_bcast_cb;
            coax_ops.emit_ici_all_to_all = emit_ici_a2a_cb;
            coax_ops.plan_shards = plan_shards_cb;

            PtDeepseekIciOps ici_ops;
            ici_ops.ctx = &wctx;
            ici_ops.sum_replicated_i32 = shm_sum_replicated_i32;
            ici_ops.all_to_all_i32 = shm_all_to_all_i32;

            PtDeepseekTpuLoadOptions lopts;
            memset(&lopts, 0, sizeof(lopts));
            lopts.tp_ways = 4;
            lopts.ep_ways = 64;
            lopts.kv_batch = 1;
            lopts.sliding_window = 128;
            lopts.max_comp_seq = 256;
            lopts.max_seq = 512;
            lopts.replica_map = wctx.reps;
            lopts.num_replica_map = 4;
            lopts.bf16_dense = bf16_dense;
            lopts.load_dspark = load_dspark;
            lopts.node_id = h;
            lopts.num_nodes = TEST_NUM_HOSTS;
            lopts.io_threads = 4;
            lopts.ici_pkt_words = TEST_PKT_WORDS;
            lopts.seed_host_bytes = eng_load;
            lopts.coax_ops = &coax_ops;
            lopts.ici_ops = &ici_ops;

            PtDeepseekTpuWeights weights;
            char err[512] = {0};
            PtStatus lst = pt_deepseek_tpu_stream_load(http_base_url.c_str(), &cfg, &lopts, &weights, err, sizeof(err));
            if (expect_fail) {
                /* Verify fail-closed: load MUST fail and leave 0 allocated slot buffers! */
                bool clean = (lst != PT_OK);
                for (int s = 0; s < PT_DS41_DECODE_NUM_ARGS; s++) {
                    if (weights.slots[s].dev != nullptr) clean = false;
                }
                (void)pt_close();
                _exit(clean ? 0 : 20);
            }
            if (lst != PT_OK) {
                fprintf(stderr, "worker %d stream_load failed: %s\n", h, err);
                (void)pt_close();
                _exit(21);
            }

            std::vector<uint8_t> dl;
            for (int d = 0; d < TEST_DEVS_PER_HOST; d++) {
                int r = wctx.reps[d];
                for (int s = 3; s < PT_DS41_DECODE_NUM_ARGS; s++) {
                    size_t bsz = 0;
                    if (pt_buffer_size_bytes(weights.slots[s].dev[d], &bsz) != PT_OK || bsz == 0) _exit(22);
                    dl.resize(bsz);
                    if (pt_download_buffer(weights.slots[s].dev[d], dl.data(), bsz) != PT_OK) _exit(23);
                    sw->dist_slot_len[r][s] = (uint64_t)bsz;
                    pt_sha256_bytes(dl.data(), bsz, sw->dist_slot_sha[r][s]);
                }
                if (load_dspark) {
                    if (!weights.has_dspark) _exit(24);
                    for (int s = 3; s < PT_DS41_DSPARK_NUM_ARGS; s++) {
                        size_t bsz = 0;
                        if (pt_buffer_size_bytes(weights.dspark_slots[s].dev[d], &bsz) != PT_OK || bsz == 0) _exit(25);
                        dl.resize(bsz);
                        if (pt_download_buffer(weights.dspark_slots[s].dev[d], dl.data(), bsz) != PT_OK) _exit(26);
                        sw->dist_dspark_len[r][s] = (uint64_t)bsz;
                        pt_sha256_bytes(dl.data(), bsz, sw->dist_dspark_sha[r][s]);
                    }
                }
            }
            (void)pt_deepseek_tpu_weights_destroy(&weights);
            (void)pt_close();
            _exit(0);
        }
        pids[h] = pid;
    }

    int any_bad = 0;
    for (int h = 0; h < TEST_NUM_HOSTS; h++) {
        int status = 0;
        CHECK(waitpid(pids[h], &status, 0) == pids[h]);
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            fprintf(stderr, "worker %d exited with status=%d (code=%d)\n",
                    h, status, WIFEXITED(status) ? WEXITSTATUS(status) : -1);
            any_bad = 1;
        }
    }
    return any_bad;
}

static float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f = 0.0f;
    memcpy(&f, &u, 4u);
    return f;
}

static uint16_t f32_to_bf16_rne(float x) {
    uint32_t bits = 0;
    memcpy(&bits, &x, 4u);
    uint64_t rounded = ((uint64_t)bits + 32767ULL + (uint64_t)((bits >> 16) & 1u)) >> 16;
    return (uint16_t)rounded;
}

struct TmpDirGuard {
    std::string dir;
    ~TmpDirGuard() {
        if (dir.empty()) return;
        for (int si = 1; si <= 48; si++) {
            char sname[64];
            snprintf(sname, sizeof(sname), "/model-%05d-of-00048.safetensors", si);
            (void)unlink((dir + sname).c_str());
        }
        (void)unlink((dir + "/model.safetensors.index.json").c_str());
        (void)rmdir(dir.c_str());
    }
};

int main(void) {
    signal(SIGPIPE, SIG_IGN);

    char tmp_tmpl[] = "/tmp/psionic_ir2_parity_XXXXXX";
    char *tmp_dir = mkdtemp(tmp_tmpl);
    CHECK(tmp_dir != nullptr);
    std::string dir(tmp_dir);
    TmpDirGuard dir_guard{dir};

    /* 1. Synthesize full 48-shard, 96,085-tensor checkpoint and validate index! */
    PtDeepseekLoaderConfig cfg;
    CHECK(build_96085_tensor_checkpoint(dir, cfg));

    std::vector<uint32_t> tmap((size_t)cfg.vocab);
    for (size_t i = 0; i < tmap.size(); i++) tmap[i] = (uint32_t)((i * 7u + 3u) % (size_t)cfg.engram_compressed_vocab);
    tmap[2] = 2u;

    const int32_t ng_toks[24] = {
        5, -1, -1, -1,
        37, 5, -1, -1,
        91, 37, 5, -1,
        114, 91, 37, 5,
        17, 114, 91, 37,
        203, 17, 114, 91
    };
    std::vector<uint16_t> ref_engram(6 * 2 * 24 * 256, 0);
    std::map<std::string, uint64_t> shard_file_sizes;

    {
        PtDeepseekIndex idx;
        char err[512] = {0};
        PtStatus ist = pt_deepseek_index_open(dir.c_str(), &cfg, &idx, err, sizeof(err));
        if (ist != PT_OK) fprintf(stderr, "pt_deepseek_index_open failed: %s\n", err);
        CHECK(ist == PT_OK);
        CHECK(idx.num_shards == 48u);
        CHECK(idx.num_tensors == 96085u);
        for (size_t si = 0; si < idx.num_shards; si++) {
            shard_file_sizes[idx.shards[si].filename] = (uint64_t)idx.shards[si].file_size;
        }

        PtDeepseekEngramHost ref_eh;
        CHECK(pt_deepseek_engram_bind_index(&idx, tmap.data(), &ref_eh, err, sizeof(err)) == PT_OK);
        uint16_t s0[6 * 24 * 256], s1[6 * 24 * 256];
        CHECK(pt_deepseek_engram_gather_all_orders_host(&ref_eh, 1,  ng_toks, 6, nullptr, s0) == PT_OK);
        CHECK(pt_deepseek_engram_gather_all_orders_host(&ref_eh, 14, ng_toks, 6, nullptr, s1) == PT_OK);
        for (int b = 0; b < 6; b++) {
            memcpy(&ref_engram[(size_t)(b * 2 + 0) * 24 * 256], &s0[(size_t)b * 24 * 256], 24u * 256u * 2u);
            memcpy(&ref_engram[(size_t)(b * 2 + 1) * 24 * 256], &s1[(size_t)b * 24 * 256], 24u * 256u * 2u);
        }
        pt_deepseek_engram_close(&ref_eh);
        pt_deepseek_index_close(&idx);
    }
    printf("[ir2-test] validated 48-shard / 96,085-tensor DeepSeek-V4.1 checkpoint\n");

    /* 2. Start loopback HTTP Range server + allocate shared-memory ICI switchboard */
    LoopbackRangeServer srv;
    CHECK(start_range_server(srv, dir));
    std::string base_url = "http://127.0.0.1:" + std::to_string(srv.port) + "/ds41";

    void *shm_mem = mmap(nullptr, sizeof(ShmIciSwitchboard), PROT_READ | PROT_WRITE,
                         MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    CHECK(shm_mem != MAP_FAILED);
    ShmIciSwitchboard *sw = (ShmIciSwitchboard *)shm_mem;

    /* 3. Verify 0-differing-byte parity across ALL 54 backbone slots (+ 45 DSpark slots when load_dspark=true)
          x 64 replicas for BOTH bf16_dense=false AND bf16_dense=true! */
    for (int mode = 0; mode < 4; mode++) {
        const bool bf16_dense = ((mode & 1) != 0);
        const bool load_dspark = (mode >= 2);
        srv.bytes_served_by_file.clear();

        /* Compute single-host serial reference across all 64 replicas (8 passes x 8 mock devices) */
        uint64_t ref_len[TEST_NUM_REPS][PT_DS41_DECODE_NUM_ARGS] = {{0}};
        uint8_t  ref_sha[TEST_NUM_REPS][PT_DS41_DECODE_NUM_ARGS][32] = {{{0}}};
        uint64_t ref_dlen[TEST_NUM_REPS][PT_DS41_DSPARK_NUM_ARGS] = {{0}};
        uint8_t  ref_dsha[TEST_NUM_REPS][PT_DS41_DSPARK_NUM_ARGS][32] = {{{0}}};
        {
            PtDeviceInfo dinfo;
            CHECK(pt_open(&dinfo) == PT_OK);
            CHECK(dinfo.num_addressable_devices == 8);
            std::vector<uint8_t> dl;
            for (int grp = 0; grp < 8; grp++) {
                int rmap[8];
                for (int d = 0; d < 8; d++) rmap[d] = grp * 8 + d;
                PtDeepseekTpuLoadOptions lopts;
                memset(&lopts, 0, sizeof(lopts));
                lopts.tp_ways = 4;
                lopts.ep_ways = 64;
                lopts.kv_batch = 1;
                lopts.sliding_window = 128;
                lopts.max_comp_seq = 256;
                lopts.max_seq = 512;
                lopts.replica_map = rmap;
                lopts.num_replica_map = 8;
                lopts.bf16_dense = bf16_dense;
                lopts.load_dspark = load_dspark;

                PtDeepseekTpuWeights w;
                char err[512] = {0};
                CHECK(pt_deepseek_tpu_stream_load(dir.c_str(), &cfg, &lopts, &w, err, sizeof(err)) == PT_OK);
                for (int d = 0; d < 8; d++) {
                    int r = rmap[d];
                    for (int s = 3; s < PT_DS41_DECODE_NUM_ARGS; s++) {
                        size_t bsz = 0;
                        CHECK(pt_buffer_size_bytes(w.slots[s].dev[d], &bsz) == PT_OK && bsz > 0);
                        dl.resize(bsz);
                        CHECK(pt_download_buffer(w.slots[s].dev[d], dl.data(), bsz) == PT_OK);
                        ref_len[r][s] = (uint64_t)bsz;
                        pt_sha256_bytes(dl.data(), bsz, ref_sha[r][s]);
                    }
                    if (load_dspark) {
                        CHECK(w.has_dspark);
                        for (int s = 3; s < PT_DS41_DSPARK_NUM_ARGS; s++) {
                            size_t bsz = 0;
                            CHECK(pt_buffer_size_bytes(w.dspark_slots[s].dev[d], &bsz) == PT_OK && bsz > 0);
                            dl.resize(bsz);
                            CHECK(pt_download_buffer(w.dspark_slots[s].dev[d], dl.data(), bsz) == PT_OK);
                            ref_dlen[r][s] = (uint64_t)bsz;
                            pt_sha256_bytes(dl.data(), bsz, ref_dsha[r][s]);
                        }
                    }
                }
                CHECK(pt_deepseek_tpu_weights_destroy(&w) == PT_OK);
            }
            CHECK(pt_close() == PT_OK);
        }

        /* Run 16 concurrent host workers over HTTP Range + multi-round ICI collectives! */
        CHECK(run_16host_distributed_trial(sw, base_url, cfg, tmap, ng_toks,
                                           bf16_dense, load_dspark, mode == 0, false) == 0);

        for (int r = 0; r < TEST_NUM_REPS; r++) {
            for (int s = 3; s < PT_DS41_DECODE_NUM_ARGS; s++) {
                if (sw->dist_slot_len[r][s] != ref_len[r][s] ||
                    memcmp(sw->dist_slot_sha[r][s], ref_sha[r][s], 32) != 0) {
                    fprintf(stderr, "MISMATCH mode=%d replica=%d slot=%d (dist_len=%llu ref_len=%llu)\n",
                            mode, r, s,
                            (unsigned long long)sw->dist_slot_len[r][s],
                            (unsigned long long)ref_len[r][s]);
                }
                CHECK(sw->dist_slot_len[r][s] == ref_len[r][s]);
                CHECK(memcmp(sw->dist_slot_sha[r][s], ref_sha[r][s], 32) == 0);
            }
            if (load_dspark) {
                for (int s = 3; s < PT_DS41_DSPARK_NUM_ARGS; s++) {
                    if (sw->dist_dspark_len[r][s] != ref_dlen[r][s] ||
                        memcmp(sw->dist_dspark_sha[r][s], ref_dsha[r][s], 32) != 0) {
                        fprintf(stderr, "DSPARK MISMATCH mode=%d replica=%d dspark_slot=%d (dist_len=%llu ref_len=%llu)\n",
                                mode, r, s,
                                (unsigned long long)sw->dist_dspark_len[r][s],
                                (unsigned long long)ref_dlen[r][s]);
                    }
                    CHECK(sw->dist_dspark_len[r][s] == ref_dlen[r][s]);
                    CHECK(memcmp(sw->dist_dspark_sha[r][s], ref_dsha[r][s], 32) == 0);
                }
            }
        }

        if (mode == 0) {
            /* Verify sharded Host Engram sum across all 16 hosts equals single-host Engram bit-identically! */
            for (size_t i = 0; i < ref_engram.size(); i++) {
                float sum_f = 0.0f;
                int nonzero_hosts = 0;
                for (int h = 0; h < TEST_NUM_HOSTS; h++) {
                    uint16_t hb = sw->host_engram_bf16[h][i];
                    if (hb != 0u) {
                        nonzero_hosts++;
                        sum_f += bf16_bits_to_f32(hb);
                    }
                }
                CHECK(nonzero_hosts == 1);
                CHECK(f32_to_bf16_rne(sum_f) == ref_engram[i]);
            }

            /* Verify single-host-per-shard HTTP byte audit:
               - Vision (00001) & MTP (00044..00046) served 0 payload bytes!
               - Every backbone shard (00002..00043) was read from HTTP by EXACTLY 1 host! */
            CHECK(srv.bytes_served_by_file["model-00001-of-00048.safetensors"] == 0ULL);
            CHECK(srv.bytes_served_by_file["model-00044-of-00048.safetensors"] == 0ULL);
            CHECK(srv.bytes_served_by_file["model-00045-of-00048.safetensors"] == 0ULL);
            CHECK(srv.bytes_served_by_file["model-00046-of-00048.safetensors"] == 0ULL);
            for (int si = 2; si <= 43; si++) {
                char sname[64];
                snprintf(sname, sizeof(sname), "model-%05d-of-00048.safetensors", si);
                CHECK(srv.bytes_served_by_file[sname] == shard_file_sizes[sname]);
            }
        } else if (mode == 2) {
            /* With load_dspark=true: Vision (00001) still 0 bytes; backbone + MTP (00002..00046) read ONCE each! */
            CHECK(srv.bytes_served_by_file["model-00001-of-00048.safetensors"] == 0ULL);
            for (int si = 2; si <= 46; si++) {
                char sname[64];
                snprintf(sname, sizeof(sname), "model-%05d-of-00048.safetensors", si);
                CHECK(srv.bytes_served_by_file[sname] == shard_file_sizes[sname]);
            }
        }
        printf("[ir2-test] 16-host x 4-chip (64-replica) parity PASS (bf16_dense=%d, dspark=%d, %d/%d buffers bit-exact)\n",
               bf16_dense ? 1 : 0, load_dspark ? 1 : 0,
               load_dspark ? 6336 : 3456, load_dspark ? 6336 : 3456);
    }

    /* 4. Verify atomic fail-closed ICI abort across ALL 16 hosts when 1 shard is truncated! */
    srv.truncate_filename = "model-00020-of-00048.safetensors";
    srv.truncate_to_bytes = 512;
    CHECK(run_16host_distributed_trial(sw, base_url, cfg, tmap, ng_toks, false, false, false, true) == 0);
    srv.truncate_filename.clear();
    srv.truncate_to_bytes = 0;
    printf("[ir2-test] 16-host atomic fail-closed ICI abort on truncated shard PASS\n");

    /* 5. Verify BEP 52 pieces_root warm-peer HTTP Range seeding + corrupt-peer quarantine & fallback! */
    {
        std::string target_name = "model-00003-of-00048.safetensors";
        std::string target_path = dir + "/" + target_name;
        int tfd = open(target_path.c_str(), O_RDONLY);
        CHECK(tfd >= 0);
        struct stat tst;
        CHECK(fstat(tfd, &tst) == 0 && tst.st_size > 65536);
        std::vector<uint8_t> golden((size_t)tst.st_size);
        CHECK(pread(tfd, golden.data(), golden.size(), 0) == (ssize_t)golden.size());
        close(tfd);

        const int64_t piece_len = 32768;
        /* Independently compute BEP 52 pieces_root from 16 KiB block leaves (padded with 0x00*32 to pow2): */
        const size_t blk_sz = 16384u;
        const size_t n_blks = (golden.size() + blk_sz - 1u) / blk_sz;
        size_t pow2_blks = 1u;
        while (pow2_blks < n_blks || pow2_blks < (size_t)(piece_len / 16384)) pow2_blks <<= 1;
        std::vector<uint8_t> tree(pow2_blks * 32u, 0u);
        for (size_t b = 0; b < n_blks; b++) {
            size_t off = b * blk_sz;
            size_t take = (golden.size() - off > blk_sz) ? blk_sz : (golden.size() - off);
            if (take == blk_sz) {
                pt_sha256_bytes(golden.data() + off, blk_sz, &tree[b * 32u]);
            } else {
                /* Partial final block in BEP 52 hashes ONLY the actual tail bytes (not zero-padded to 16 KiB)! */
                pt_sha256_bytes(golden.data() + off, take, &tree[b * 32u]);
            }
        }
        for (size_t width = pow2_blks; width > 1u; width >>= 1) {
            std::vector<uint8_t> next((width / 2u) * 32u);
            for (size_t i = 0; i < width / 2u; i++) {
                pt_sha256_bytes(&tree[i * 64u], 64u, &next[i * 32u]);
            }
            tree.swap(next);
        }
        uint8_t pieces_root[32];
        memcpy(pieces_root, tree.data(), 32u);

        LoopbackRangeServer bad_peer_srv, good_peer_srv;
        CHECK(start_range_server(bad_peer_srv, dir));
        CHECK(start_range_server(good_peer_srv, dir));
        bad_peer_srv.flip_bit_filename = target_name;
        bad_peer_srv.flip_bit_offset = 40000; /* 1-bit tamper inside piece #1! */

        std::string bad_url  = "http://127.0.0.1:" + std::to_string(bad_peer_srv.port)  + "/v1/swarm/shard/" + target_name;
        std::string good_url = "http://127.0.0.1:" + std::to_string(good_peer_srv.port) + "/v1/swarm/shard/" + target_name;
        std::string orig_url = base_url + "/" + target_name;

        PtSwarmPeerDesc peers[2] = {
            {bad_url.c_str(),  true, true, 0, 25000, 8, 0}, /* LAN peer (corrupt!) */
            {good_url.c_str(), true, true, 1, 10000, 8, 0}  /* VPC peer (honest!) */
        };
        PtPeerSeedAuthorityOps aops = {
            peer_hash_piece_cb,
            peer_verify_file_cb,
            peer_plan_ranges_cb
        };

        std::vector<uint8_t> out_shard(golden.size(), 0);
        uint64_t peer_b = 0, orig_b = 0, qmask = 0;
        char perr[512] = {0};
        PtStatus pst = pt_peer_seed_fetch_verified(
            orig_url.c_str(), nullptr, (uint64_t)golden.size(), piece_len,
            pieces_root, peers, 2, &aops, 4, out_shard.data(),
            &peer_b, &orig_b, &qmask, perr, sizeof(perr));
        if (pst != PT_OK) fprintf(stderr, "pt_peer_seed_fetch_verified failed: %s\n", perr);
        CHECK(pst == PT_OK);
        CHECK((qmask & 1ULL) == 1ULL); /* Corrupt LAN peer #0 quarantined! */
        CHECK((qmask & 2ULL) == 0ULL); /* Honest VPC peer #1 NOT quarantined! */
        CHECK(peer_b > 0ULL);
        CHECK(memcmp(out_shard.data(), golden.data(), golden.size()) == 0);

        /* Also verify fail-closed zeroing when BOTH peers AND origin are tampered! */
        good_peer_srv.flip_bit_filename = target_name;
        good_peer_srv.flip_bit_offset = 10000;
        srv.flip_bit_filename = target_name;
        srv.flip_bit_offset = 10000;
        memset(out_shard.data(), 0xA5, out_shard.size());
        CHECK(pt_peer_seed_fetch_verified(
                  orig_url.c_str(), nullptr, (uint64_t)golden.size(), piece_len,
                  pieces_root, peers, 2, &aops, 4, out_shard.data(),
                  &peer_b, &orig_b, &qmask, perr, sizeof(perr)) != PT_OK);
        bool all_zeroed = true;
        for (size_t i = 0; i < out_shard.size(); i++) {
            if (out_shard[i] != 0u) { all_zeroed = false; break; }
        }
        CHECK(all_zeroed);

        srv.flip_bit_filename.clear();
        stop_range_server(bad_peer_srv);
        stop_range_server(good_peer_srv);
        printf("[ir2-test] BEP 52 warm-peer Range seeding + corrupt-peer quarantine + atomic fail-closed PASS\n");
    }

    munmap(shm_mem, sizeof(ShmIciSwitchboard));
    stop_range_server(srv);

    /* Clean up temporary 48-shard directory */
    for (int si = 1; si <= 48; si++) {
        char sname[64];
        snprintf(sname, sizeof(sname), "/model-%05d-of-00048.safetensors", si);
        (void)unlink((dir + sname).c_str());
    }
    (void)unlink((dir + "/model.safetensors.index.json").c_str());
    (void)rmdir(dir.c_str());

    printf("ir2_dist_loader_parity_test ALL CHECKS PASSED!\n");
    return 0;
}
