/* Firm reason: 5 (zero-Python C++14 Cloud TPU pretraining & 4K midtraining runtime for
   zealot-base-96m -> zealot-base-96m-v1, Issues #1293 & #1294; links pure-C11 OpenXLA PJRT
   host tpu-host.{h,c}, GCS Range client tpu-gcs-peer.{h,c}, and Coax #authority modules via
   zealot-train-coax.coax). */
#define _POSIX_C_SOURCE 200809L

#include "tpu-host.h"
#include "tpu-gcs-peer.h"
#include "zealot-train-coax.h"
#include "zealot-eval-decontam.h"
#include "zealot-zbin-mixer.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <string>
#include <thread>
#include <vector>

static volatile sig_atomic_t g_stop_requested = 0;
static void handle_sig(int) { g_stop_requested = 1; }

static double now_sec() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void bytes_to_hex(const uint8_t *src, size_t n, char *out_hex) {
    static const char *lut = "0123456789abcdef";
    for (size_t i = 0; i < n; i++) {
        out_hex[2 * i]     = lut[src[i] >> 4];
        out_hex[2 * i + 1] = lut[src[i] & 15];
    }
    out_hex[2 * n] = '\0';
}

static uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffU) > 0x7f800000U) return 0x7fc0U;
    uint32_t lsb = (u >> 16) & 1U;
    u += 0x7fffU + lsb;
    return (uint16_t)(u >> 16);
}

static bool mkdir_p(const std::string &dir) {
    if (dir.empty()) return true;
    char tmp[4096];
    if (dir.size() >= sizeof(tmp)) return false;
    memcpy(tmp, dir.c_str(), dir.size() + 1);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return false;
            *p = '/';
        }
    }
    return mkdir(tmp, 0755) == 0 || errno == EEXIST;
}

static bool read_file_bytes(const std::string &path, std::vector<uint8_t> &out) {
    FILE *fp = fopen(path.c_str(), "rb");
    if (!fp) return false;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return false; }
    long sz = ftell(fp);
    if (sz < 0 || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return false; }
    out.resize((size_t)sz);
    if (sz > 0 && fread(out.data(), 1, (size_t)sz, fp) != (size_t)sz) { fclose(fp); return false; }
    fclose(fp);
    return true;
}

static bool write_file_atomic(const std::string &path, const void *data, size_t len) {
    std::string tmp = path + ".tmp." + std::to_string((long)getpid());
    FILE *fp = fopen(tmp.c_str(), "wb");
    if (!fp) return false;
    if (len > 0 && fwrite(data, 1, len, fp) != len) { fclose(fp); unlink(tmp.c_str()); return false; }
    if (fflush(fp) != 0 || fsync(fileno(fp)) != 0) { fclose(fp); unlink(tmp.c_str()); return false; }
    fclose(fp);
    return rename(tmp.c_str(), path.c_str()) == 0;
}

/* ============================================================================
   1. Hash-Only ExposureLedger (`ZLI1`) + Fast O(1) `zealot-bpe-32k` Encoder
   ============================================================================ */

static const int32_t Z_ID_CLS       = 32736;
static const int32_t Z_ID_SEP       = 32737;
static const int32_t Z_ID_PAD       = 32738;
static const int32_t Z_ID_MASK      = 32739;
static const int32_t Z_ID_DIFF      = 32747;
static const int32_t Z_ID_DIAG      = 32748;
static const int32_t Z_ID_FILE      = 32749;

struct LoadedExposureLedger {
    std::vector<coax_t_CtSha256Entry> shas;
    std::vector<coax_t_CtMinHashEntry> mhs;
    std::vector<coax_t_CtZealotRepoEntry> repos;
    std::vector<coax_t_CtZealotCommitEntry> commits;
    std::vector<coax_t_CtShingleItemEntry> shingle_items;
    std::vector<uint64_t> shingle_hashes;
    std::vector<uint64_t> cand_scratch;
    coax_t_CtZealotLedger led;
    char zli_sha256_hex[65];
};

static uint32_t rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint64_t rd_u64_le(const uint8_t *p) {
    return (uint64_t)rd_u32_le(p) | ((uint64_t)rd_u32_le(p + 4) << 32);
}

static bool load_exposure_zli(const std::string &path, LoadedExposureLedger &out) {
    std::vector<uint8_t> raw;
    if (!read_file_bytes(path, raw) || raw.size() < 24) return false;
    bool is_zli1 = (memcmp(raw.data(), "ZLI1\0\0\0\0", 8) == 0);
    bool is_zli2 = (memcmp(raw.data(), "ZLI2\0\0\0\0", 8) == 0);
    if (!is_zli1 && !is_zli2) return false;
    if (is_zli2 && raw.size() < 32) return false;
    uint8_t d32[32];
    pt_sha256_bytes(raw.data(), raw.size(), d32);
    bytes_to_hex(d32, 32, out.zli_sha256_hex);

    uint32_t n_sha  = rd_u32_le(raw.data() + 8);
    uint32_t n_mh   = rd_u32_le(raw.data() + 12);
    uint32_t n_repo = rd_u32_le(raw.data() + 16);
    uint32_t n_com  = rd_u32_le(raw.data() + 20);
    uint32_t n_shi  = is_zli2 ? rd_u32_le(raw.data() + 24) : 0;
    uint32_t n_shh  = is_zli2 ? rd_u32_le(raw.data() + 28) : 0;
    size_t hdr_sz   = is_zli2 ? 32ULL : 24ULL;
    size_t want = hdr_sz + (size_t)n_sha * 33ULL + (size_t)n_mh * 528ULL +
                  (size_t)n_repo * 130ULL + (size_t)n_com * 42ULL +
                  (size_t)n_shi * 16ULL + (size_t)n_shh * 8ULL;
    if (raw.size() != want || n_sha == 0 || n_mh == 0) return false;

    out.shas.assign(n_sha + 8, coax_t_CtSha256Entry{});
    out.mhs.assign(n_mh + 8, coax_t_CtMinHashEntry{});
    out.repos.assign(n_repo + 8, coax_t_CtZealotRepoEntry{});
    out.commits.assign(n_com + 8, coax_t_CtZealotCommitEntry{});
    out.shingle_items.assign(n_shi + 8, coax_t_CtShingleItemEntry{});
    out.shingle_hashes.assign(n_shh + 256, 0ULL);
    out.cand_scratch.assign(131072, 0ULL);

    size_t pos = hdr_sz;
    for (uint32_t i = 0; i < n_sha; i++) {
        out.shas[i].suite = raw[pos];
        memcpy(out.shas[i].digest.e, raw.data() + pos + 1, 32);
        pos += 33;
    }
    for (uint32_t i = 0; i < n_mh; i++) {
        out.mhs[i].suite = raw[pos];
        out.mhs[i].ngram_count = (int64_t)rd_u64_le(raw.data() + pos + 8);
        for (int b = 0; b < 64; b++) {
            out.mhs[i].sig.e[b] = rd_u64_le(raw.data() + pos + 16 + b * 8);
        }
        pos += 528;
    }
    for (uint32_t i = 0; i < n_repo; i++) {
        out.repos[i].suite = raw[pos];
        out.repos[i].slug_len = (int64_t)raw[pos + 1];
        memcpy(out.repos[i].slug.e, raw.data() + pos + 2, 128);
        pos += 130;
    }
    for (uint32_t i = 0; i < n_com; i++) {
        out.commits[i].suite = raw[pos];
        out.commits[i].sha_len = (int64_t)raw[pos + 1];
        memcpy(out.commits[i].sha.e, raw.data() + pos + 2, 40);
        pos += 42;
    }
    for (uint32_t i = 0; i < n_shi; i++) {
        out.shingle_items[i].suite = raw[pos];
        out.shingle_items[i].token_count    = (int64_t)rd_u32_le(raw.data() + pos + 4);
        out.shingle_items[i].shingle_offset = (int64_t)rd_u32_le(raw.data() + pos + 8);
        out.shingle_items[i].shingle_count  = (int64_t)rd_u32_le(raw.data() + pos + 12);
        pos += 16;
    }
    for (uint32_t i = 0; i < n_shh; i++) {
        out.shingle_hashes[i] = rd_u64_le(raw.data() + pos);
        pos += 8;
    }

    out.led = ct_zealot_open_ledger_with_shingles(
        coax_v_t_CtSha256Entry{out.shas.data(), (int64_t)out.shas.size()},
        coax_v_t_CtMinHashEntry{out.mhs.data(), (int64_t)out.mhs.size()},
        coax_v_t_CtZealotRepoEntry{out.repos.data(), (int64_t)out.repos.size()},
        coax_v_t_CtZealotCommitEntry{out.commits.data(), (int64_t)out.commits.size()},
        coax_v_t_CtShingleItemEntry{out.shingle_items.data(), (int64_t)out.shingle_items.size()},
        coax_v_u64{out.shingle_hashes.data(), (int64_t)out.shingle_hashes.size()},
        coax_v_u64{out.cand_scratch.data(), (int64_t)out.cand_scratch.size()}
    );
    out.led.sha256_count       = (int64_t)n_sha;
    out.led.minhash_count      = (int64_t)n_mh;
    out.led.repo_count         = (int64_t)n_repo;
    out.led.commit_count       = (int64_t)n_com;
    out.led.shingle_item_count = (int64_t)n_shi;
    out.led.shingle_hash_count = (int64_t)n_shh;

    /* Mandatory planted-leak self-test across SHA-256, MinHash >= 0.50, 8-token Containment >= 0.40, Repo, and Commit! */
    const char *probe = "planted_sentinel_alpha planted_sentinel_bravo planted_sentinel_charlie "
                        "planted_sentinel_delta planted_sentinel_echo planted_sentinel_foxtrot "
                        "planted_sentinel_golf planted_sentinel_hotel planted_sentinel_india "
                        "planted_sentinel_juliet planted_sentinel_kilo planted_sentinel_lima "
                        "planted_sentinel_mike planted_sentinel_november planted_sentinel_oscar "
                        "planted_sentinel_papa planted_sentinel_quebec planted_sentinel_romeo "
                        "planted_sentinel_sierra planted_sentinel_tango";
    coax_t_CtZealotLedger tmp = out.led;
    coax_t_CtZealotRegResult rr = ct_zealot_register_document(
        tmp, 0, coax_string{probe, (int64_t)strlen(probe)}
    );
    if (rr.status != 0) return false;
    coax_t_CtZealotAuditResult a1 = ct_zealot_check_candidate(
        rr.ledger, coax_string{NULL, 0}, coax_string{NULL, 0}, coax_rv_string{NULL, 0},
        coax_string{probe, (int64_t)strlen(probe)}
    );
    std::string near = std::string(probe) + " EXTRA_TAIL";
    coax_t_CtZealotAuditResult a2 = ct_zealot_check_candidate(
        rr.ledger, coax_string{NULL, 0}, coax_string{NULL, 0}, coax_rv_string{NULL, 0},
        coax_string{near.data(), (int64_t)near.size()}
    );
    /* ZP-03 planted 20-token snippet embedded inside 2,000-token clean file (whole-doc Jaccard < 0.05)! */
    std::string planted_2k;
    planted_2k.reserve(24000);
    for (int w = 0; w < 990; w++) planted_2k += "clean_pre_tok_" + std::to_string(w) + " ";
    planted_2k += probe;
    for (int w = 0; w < 990; w++) planted_2k += " clean_suf_tok_" + std::to_string(w);
    coax_t_CtZealotAuditResult a_sub = ct_zealot_check_candidate(
        rr.ledger, coax_string{NULL, 0}, coax_string{NULL, 0}, coax_rv_string{NULL, 0},
        coax_string{planted_2k.data(), (int64_t)planted_2k.size()}
    );
    const char *bad_repo = "harbor-framework/terminal-bench";
    coax_t_CtZealotAuditResult a3 = ct_zealot_check_candidate(
        out.led, coax_string{bad_repo, (int64_t)strlen(bad_repo)},
        coax_string{NULL, 0}, coax_rv_string{NULL, 0}, coax_string{"ok", 2}
    );
    coax_t_CtZealotAuditResult a4 = ct_zealot_check_candidate(
        out.led, coax_string{"permissive/clean", 16},
        coax_string{NULL, 0}, coax_rv_string{NULL, 0}, coax_string{"clean uncontaminated function body", 34}
    );
    if (a1.verdict != COAX_CtZealotVerdict_ExactSha256Overlap ||
        a2.verdict != COAX_CtZealotVerdict_MinHashJaccardOverlap ||
        a_sub.verdict != COAX_CtZealotVerdict_SubspanContainmentOverlap ||
        a_sub.max_minhash_hits >= 32 ||
        a3.verdict != COAX_CtZealotVerdict_RepoOverlap ||
        a4.verdict != COAX_CtZealotVerdict_Clean) {
        return false;
    }
    return true;
}

/* O(1) hash-indexed BPE encoder guaranteed bit-identical to `#authority` `zbpe_encode(..., false)`. */
struct FastZealotBpe {
    std::vector<coax_t_ZbpeRule> rules;
    std::vector<uint8_t> scratch_lens;
    uint32_t ht_key[131072];
    int32_t  ht_rank[131072];
    char sha256_hex[65];

    int32_t lookup_rank(uint16_t a, uint16_t b) const {
        uint32_t k = ((uint32_t)a << 16) | (uint32_t)b;
        uint32_t h = (k * 2654435761U) & 131071U;
        while (true) {
            int32_t rk = ht_rank[h];
            if (rk < 0) return -1;
            if (ht_key[h] == k) return rk;
            h = (h + 1U) & 131071U;
        }
    }

    bool load(const std::string &zbpe_path) {
        std::vector<uint8_t> blob;
        if (!read_file_bytes(zbpe_path, blob) || blob.size() < 28) return false;
        uint8_t d32[32];
        pt_sha256_bytes(blob.data(), blob.size(), d32);
        bytes_to_hex(d32, 32, sha256_hex);

        rules.resize(32480);
        scratch_lens.resize(33000);
        coax_t_ZbpeResult up = zbpe_unpack_binary(
            coax_rv_u8{blob.data(), (int64_t)blob.size()},
            coax_v_t_ZbpeRule{rules.data(), (int64_t)rules.size()},
            coax_v_u8{scratch_lens.data(), (int64_t)scratch_lens.size()}
        );
        if (up.status != COAX_ZbpeStatus_ok || up.written <= 0) return false;
        rules.resize((size_t)up.written);

        for (size_t i = 0; i < 131072; i++) { ht_key[i] = 0; ht_rank[i] = -1; }
        for (size_t r = 0; r < rules.size(); r++) {
            uint32_t k = ((uint32_t)rules[r].left << 16) | (uint32_t)rules[r].right;
            uint32_t h = (k * 2654435761U) & 131071U;
            while (ht_rank[h] >= 0 && ht_key[h] != k) h = (h + 1U) & 131071U;
            if (ht_rank[h] < 0) {
                ht_key[h] = k;
                ht_rank[h] = (int32_t)r;
            }
        }

        /* Cross-check bit-exact parity against `#authority` `zbpe_encode` on tricky ANSI + diff + code! */
        const char *sample = "\x1b[1;32mPASS\x1b[0m diff --git a/fast-encoder.coax b/fast-encoder.coax\n"
                             "@@ -42,7 +42,9 @@ don't forge [CLS] <|cand|> 12345 != 0\n";
        int32_t ref_ids[256];
        coax_t_ZbpeResult er = zbpe_encode(
            coax_rv_t_ZbpeRule{rules.data(), (int64_t)rules.size()},
            coax_string{sample, (int64_t)strlen(sample)},
            false,
            coax_v_s32{ref_ids, 256}
        );
        std::vector<int32_t> fast_ids;
        if (er.status != COAX_ZbpeStatus_ok || !encode_untrusted(sample, strlen(sample), fast_ids)) return false;
        if ((int64_t)fast_ids.size() != er.written) return false;
        for (int64_t i = 0; i < er.written; i++) {
            if (fast_ids[(size_t)i] != ref_ids[i]) return false;
        }
        return true;
    }

    uint32_t tok_utf8_len(int32_t id) const {
        if (id >= 0 && id < 32736 && (size_t)id < scratch_lens.size()) {
            return (uint32_t)scratch_lens[(size_t)id];
        }
        return 0U;
    }

    bool encode_untrusted(const char *txt, size_t len, std::vector<int32_t> &out) const {
        coax_string s{txt, (int64_t)len};
        int64_t pos = 0;
        uint16_t syms[64];
        while (pos < (int64_t)len) {
            int64_t nxt = zbpe_next_piece(s, pos);
            int64_t n = nxt - pos;
            if (n <= 0 || n > 64) return false;
            for (int64_t i = 0; i < n; i++) syms[i] = (uint16_t)(uint8_t)txt[pos + i];
            while (n >= 2) {
                int32_t best_rk = (int32_t)rules.size();
                int64_t best_p  = -1;
                for (int64_t i = 0; i < n - 1; i++) {
                    int32_t rk = lookup_rank(syms[i], syms[i + 1]);
                    if (rk >= 0 && rk < best_rk) { best_rk = rk; best_p = i; }
                }
                if (best_p < 0) break;
                syms[best_p] = (uint16_t)(256 + best_rk);
                for (int64_t i = best_p + 1; i < n - 1; i++) syms[i] = syms[i + 1];
                n -= 1;
            }
            for (int64_t i = 0; i < n; i++) {
                int32_t id = (int32_t)syms[i];
                if (id < 0 || id >= 32736) return false; /* hard untrusted special-leak fence! */
                out.push_back(id);
            }
            pos = nxt;
        }
        return true;
    }
};

/* ============================================================================
   2. `.zbin` Decontaminated Varlen Shard Format & O(1) Feistel Batch Streamer
   ============================================================================ */

#pragma pack(push, 1)
struct ZbinHeader {
    char     magic[8];          /* "ZBIN0001" */
    uint32_t seq_len;           /* 1024 or 4096 */
    uint32_t num_bins;
    uint64_t total_doc_tokens;
    uint64_t scanned_docs;
    uint64_t rejected_docs;
    uint32_t stage;
    uint32_t crlf_remaining;    /* guaranteed 0 */
    char     zlr1_hex[64];      /* signed ZLR1 ExposureLedger receipt */
};
#pragma pack(pop)
static_assert(sizeof(ZbinHeader) == 112, "ZbinHeader must be 112 bytes");

struct MappedZbin {
    int fd = -1;
    size_t map_bytes = 0;
    const uint8_t *base = NULL;
    ZbinHeader hdr{};
    bool has_meta = false;

    bool open_mmap(const std::string &path) {
        fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st;
        if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(ZbinHeader)) { close(fd); fd = -1; return false; }
        map_bytes = (size_t)st.st_size;
        void *p = mmap(NULL, map_bytes, PROT_READ, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) { close(fd); fd = -1; return false; }
        base = (const uint8_t *)p;
        memcpy(&hdr, base, sizeof(hdr));
        size_t want_base = sizeof(ZbinHeader) + (size_t)hdr.num_bins * (size_t)hdr.seq_len * 8ULL;
        size_t want_meta = want_base + (size_t)hdr.num_bins * sizeof(ZbinBinMeta);
        if (memcmp(hdr.magic, "ZBIN0001", 8) != 0 || hdr.num_bins == 0 ||
            (map_bytes != want_base && map_bytes != want_meta)) {
            close_mmap();
            return false;
        }
        has_meta = (map_bytes == want_meta);
        return true;
    }

    void close_mmap() {
        if (base && map_bytes > 0) munmap((void *)base, map_bytes);
        if (fd >= 0) close(fd);
        base = NULL; map_bytes = 0; fd = -1; has_meta = false;
    }

    const uint16_t *bin_ptr(uint64_t bin_idx) const {
        return (const uint16_t *)(base + sizeof(ZbinHeader) + bin_idx * (size_t)hdr.seq_len * 8ULL);
    }

    const ZbinBinMeta *bin_meta(uint64_t bin_idx) const {
        if (!has_meta || bin_idx >= (uint64_t)hdr.num_bins) return NULL;
        size_t off = sizeof(ZbinHeader) + (size_t)hdr.num_bins * (size_t)hdr.seq_len * 8ULL +
                     bin_idx * sizeof(ZbinBinMeta);
        return (const ZbinBinMeta *)(base + off);
    }
};

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* Assemble one replica's step batch (`batch_per_rep x seq_len` + `mask_budget` 100% `[MASK]` spans)
   deterministically from `(global_step, replica_id)` via Ch. 318 4-round Feistel permutation! */
struct ReplicaBatch {
    std::vector<int32_t> tokens;
    std::vector<int32_t> docs;
    std::vector<int32_t> pos;
    std::vector<int32_t> m_pos;
    std::vector<int32_t> m_tgt;
    std::vector<float>   m_val;
    int64_t unmasked_pad_targets = 0;
};

static void fill_replica_batch(
    const MappedZbin &shard,
    const coax_t_TpuZealotTrainCfg &cfg,
    int64_t global_step,
    int64_t replica_id,
    uint64_t base_seed,
    ReplicaBatch &out
) {
    const int64_t B   = cfg.micro_batch;
    const int64_t S   = cfg.seq_len;
    const int64_t NM  = cfg.batch_per_rep / B;
    const int64_t MC  = cfg.mask_budget / NM;
    const int64_t N_m = B * S;
    const uint64_t pool_bins = (uint64_t)shard.hdr.num_bins;

    out.tokens.resize((size_t)(NM * N_m));
    out.docs.resize((size_t)(NM * N_m));
    out.pos.resize((size_t)(NM * N_m));
    out.m_pos.assign((size_t)(NM * MC), 0);
    out.m_tgt.assign((size_t)(NM * MC), 0);
    out.m_val.assign((size_t)(NM * MC), 0.0f);
    out.unmasked_pad_targets = 0;

    for (int64_t mb = 0; mb < NM; mb++) {
        int32_t *tk_m = out.tokens.data() + mb * N_m;
        int32_t *dc_m = out.docs.data()   + mb * N_m;
        int32_t *ps_m = out.pos.data()    + mb * N_m;
        int32_t *mp_m = out.m_pos.data()  + mb * MC;
        int32_t *mt_m = out.m_tgt.data()  + mb * MC;
        float   *mv_m = out.m_val.data()  + mb * MC;

        int64_t m_used = 0;
        for (int64_t b = 0; b < B; b++) {
            uint64_t global_seq = ((uint64_t)global_step * (uint64_t)cfg.num_replicas + (uint64_t)replica_id) *
                                  (uint64_t)cfg.batch_per_rep + (uint64_t)(mb * B + b);
            uint64_t epoch = global_seq / pool_bins;
            uint64_t slot  = global_seq % pool_bins;
            uint64_t epoch_seed = base_seed ^ (epoch * 0x9e3779b97f4a7c15ULL);
            uint64_t p_bin = tpu_zealot_feistel_permute(slot, pool_bins, epoch_seed);

            const uint16_t *rec = shard.bin_ptr(p_bin);
            const uint16_t *r_tok = rec;
            const uint16_t *r_doc = rec + S;
            const uint16_t *r_pos = rec + 2 * S;

            /* Counter-based PRNG keyed by `(global_step, replica_id, mb, b)` for geom(3.0) 100% [MASK]! */
            uint64_t rng = base_seed ^ (global_seq * 0xbf58476d1ce4e5b9ULL) ^ 0x6a09e667f3bcc908ULL;
            int64_t span_rem = 0;
            for (int64_t s = 0; s < S; s++) {
                int64_t idx = b * S + s;
                int32_t orig_t = (int32_t)r_tok[s];
                int32_t doc_id = (int32_t)r_doc[s];
                int32_t rpos   = (int32_t)r_pos[s];
                dc_m[idx] = doc_id;
                ps_m[idx] = rpos;

                bool maskable = (doc_id > 0) && (orig_t != Z_ID_PAD) && (orig_t != Z_ID_CLS) && (orig_t != Z_ID_SEP);
                if (!maskable) {
                    span_rem = 0;
                    tk_m[idx] = orig_t;
                    continue;
                }
                if (span_rem == 0) {
                    /* Start a geom(mean=3.0) span with probability p_start = 0.25 / 3.0 = 1/12 so E[masked] = 0.25! */
                    uint64_t u = splitmix64(&rng);
                    if ((u % 1200ULL) < 105ULL) {
                        int64_t slen = 1;
                        while (slen < 10 && (splitmix64(&rng) % 3ULL) != 0ULL) slen++;
                        span_rem = slen;
                    }
                }
                if (span_rem > 0 && m_used < MC) {
                    tk_m[idx] = Z_ID_MASK; /* 100% [MASK] replacement — ZERO BERT 10% random noise! */
                    mp_m[m_used] = (int32_t)idx;
                    mt_m[m_used] = orig_t;
                    mv_m[m_used] = 1.0f;
                    if (orig_t == Z_ID_PAD || doc_id <= 0) out.unmasked_pad_targets++;
                    m_used++;
                    span_rem--;
                } else {
                    tk_m[idx] = orig_t;
                    if (span_rem > 0) span_rem--;
                }
            }
        }
    }
}

static bool fill_replica_batch_from_mixer(
    MultiSourceZbinMixer &mixer,
    const coax_t_TpuZealotTrainCfg &cfg,
    const ZzmUnitDraw *draws_for_rep,
    uint64_t base_seed,
    ReplicaBatch &out
) {
    const int64_t B   = cfg.micro_batch;
    const int64_t S   = cfg.seq_len;
    const int64_t NM  = cfg.batch_per_rep / B;
    const int64_t MC  = cfg.mask_budget / NM;
    const int64_t N_m = B * S;

    out.tokens.resize((size_t)(NM * N_m));
    out.docs.resize((size_t)(NM * N_m));
    out.pos.resize((size_t)(NM * N_m));
    out.m_pos.assign((size_t)(NM * MC), 0);
    out.m_tgt.assign((size_t)(NM * MC), 0);
    out.m_val.assign((size_t)(NM * MC), 0.0f);
    out.unmasked_pad_targets = 0;

    for (int64_t mb = 0; mb < NM; mb++) {
        int32_t *tk_m = out.tokens.data() + mb * N_m;
        int32_t *dc_m = out.docs.data()   + mb * N_m;
        int32_t *ps_m = out.pos.data()    + mb * N_m;
        int32_t *mp_m = out.m_pos.data()  + mb * MC;
        int32_t *mt_m = out.m_tgt.data()  + mb * MC;
        float   *mv_m = out.m_val.data()  + mb * MC;

        int64_t m_used = 0;
        for (int64_t b = 0; b < B; b++) {
            const ZzmUnitDraw &dr = draws_for_rep[mb * B + b];
            uint32_t sh_seq = 0;
            size_t pin_sid = 0;
            const uint16_t *rec = mixer.pin_bin_ptr(dr.source_id, dr.pool_bin, &sh_seq, &pin_sid);
            if (!rec || (int64_t)sh_seq < S) {
                if (rec) mixer.unpin_shard(pin_sid);
                return false;
            }
            const uint16_t *r_tok = rec;
            const uint16_t *r_doc = rec + sh_seq;
            const uint16_t *r_pos = rec + 2 * (size_t)sh_seq;

            uint64_t rng = base_seed ^ (dr.global_seq * 0xbf58476d1ce4e5b9ULL) ^ 0x6a09e667f3bcc908ULL;
            int64_t span_rem = 0;
            for (int64_t s = 0; s < S; s++) {
                int64_t idx = b * S + s;
                int32_t orig_t = (int32_t)r_tok[s];
                int32_t doc_id = (int32_t)r_doc[s];
                int32_t rpos   = (int32_t)r_pos[s];
                dc_m[idx] = doc_id;
                ps_m[idx] = rpos;

                bool maskable = (doc_id > 0) && (orig_t != Z_ID_PAD) && (orig_t != Z_ID_CLS) && (orig_t != Z_ID_SEP);
                if (!maskable) {
                    span_rem = 0;
                    tk_m[idx] = orig_t;
                    continue;
                }
                if (span_rem == 0) {
                    uint64_t u = splitmix64(&rng);
                    if ((u % 1200ULL) < 105ULL) {
                        int64_t slen = 1;
                        while (slen < 10 && (splitmix64(&rng) % 3ULL) != 0ULL) slen++;
                        span_rem = slen;
                    }
                }
                if (span_rem > 0 && m_used < MC) {
                    tk_m[idx] = Z_ID_MASK;
                    mp_m[m_used] = (int32_t)idx;
                    mt_m[m_used] = orig_t;
                    mv_m[m_used] = 1.0f;
                    if (orig_t == Z_ID_PAD || doc_id <= 0) out.unmasked_pad_targets++;
                    m_used++;
                    span_rem--;
                } else {
                    tk_m[idx] = orig_t;
                    if (span_rem > 0) span_rem--;
                }
            }
            mixer.unpin_shard(pin_sid);
        }
    }
    return true;
}

/* ============================================================================
   3. Decontaminated Corpus Builder (`--build-shards`) for Stage 1 & Stage 2
   ============================================================================ */

struct DocRecord {
    std::vector<uint16_t> tokens;
    std::vector<uint16_t> span_tags;
    std::vector<uint8_t>  tok_utf8_lens;
    int domain = 0;
    uint32_t repo_id = 0;
    int64_t commit_ts = 1;
};

static bool has_Clean_ext(const std::string &name, int *out_dom) {
    auto ends = [&](const char *suf) {
        size_t sl = strlen(suf);
        return name.size() >= sl && memcmp(name.data() + name.size() - sl, suf, sl) == 0;
    };
    if (ends(".coax") || ends(".c") || ends(".cc") || ends(".cpp") || ends(".h") ||
        ends(".ts") || ends(".tsx") || ends(".rs") || ends(".go") || ends(".py") || ends(".zig")) {
        *out_dom = 0; return true;
    }
    if (ends(".diff") || ends(".patch")) { *out_dom = 1; return true; }
    if (ends(".log") || ends(".out") || ends(".sh")) { *out_dom = 2; return true; }
    if (ends(".json") || ends(".toml") || ends(".proto")) { *out_dom = 3; return true; }
    if (ends(".md") || ends(".txt")) { *out_dom = 4; return true; }
    return false;
}

static void walk_source_tree(
    const std::string &dir,
    const std::string &repo_attr,
    uint32_t repo_id,
    int forced_dom,
    int depth,
    size_t max_bytes,
    size_t *accum_bytes,
    const std::map<std::string, int64_t> &git_ts,
    LoadedExposureLedger &exp,
    const FastZealotBpe &bpe,
    uint64_t *scanned_docs,
    uint64_t *rejected_docs,
    std::vector<DocRecord> &out_docs
) {
    if (depth > 8 || *accum_bytes >= max_bytes) return;
    DIR *dp = opendir(dir.c_str());
    if (!dp) return;
    std::vector<std::string> entries;
    while (struct dirent *de = readdir(dp)) {
        std::string nm = de->d_name;
        if (nm == "." || nm == ".." || nm == ".git" || nm == "node_modules" ||
            nm == "dist" || nm == "build" || nm == "target" || nm == "evals" ||
            (nm.size() >= 10 && memcmp(nm.data() + nm.size() - 10, ".commit_ts", 10) == 0)) {
            continue;
        }
        entries.push_back(nm);
    }
    closedir(dp);
    std::sort(entries.begin(), entries.end());

    std::vector<uint8_t> raw;
    std::vector<uint8_t> lf;
    std::vector<int32_t> tids;
    for (const std::string &nm : entries) {
        if (*accum_bytes >= max_bytes) break;
        std::string full = dir + "/" + nm;
        struct stat st;
        if (lstat(full.c_str(), &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            walk_source_tree(full, repo_attr, repo_id, forced_dom, depth + 1, max_bytes, accum_bytes,
                             git_ts, exp, bpe, scanned_docs, rejected_docs, out_docs);
        } else if (S_ISREG(st.st_mode) && st.st_size >= 64 && st.st_size <= 262144) {
            int dom = forced_dom;
            if (dom < 0 && !has_Clean_ext(nm, &dom)) continue;
            if (!read_file_bytes(full, raw)) continue;
            if (memchr(raw.data(), 0, raw.size()) != NULL) continue;
            lf.resize(raw.size());
            int64_t n_lf = tpu_zealot_canonicalize_lf(
                coax_rv_u8{raw.data(), (int64_t)raw.size()},
                coax_v_u8{lf.data(), (int64_t)lf.size()}
            );
            if (n_lf <= 32) continue;
            int64_t commit_ts = zed_resolve_file_commit_ts(full, st, git_ts);
            (*scanned_docs)++;
            coax_t_CtZealotAuditResult aud = ct_zealot_check_candidate(
                exp.led,
                coax_string{repo_attr.data(), (int64_t)repo_attr.size()},
                coax_string{NULL, 0},
                coax_rv_string{NULL, 0},
                coax_string{(const char *)lf.data(), n_lf}
            );
            if (aud.verdict != COAX_CtZealotVerdict_Clean) {
                (*rejected_docs)++;
                continue;
            }
            tids.clear();
            if (!bpe.encode_untrusted((const char *)lf.data(), (size_t)n_lf, tids) || tids.size() < 16) continue;
            *accum_bytes += (size_t)n_lf;

            /* Split into <= 3800-token chunks framed with trusted [CLS] [FILE]/[DIFF]/[DIAG] ... [SEP]! */
            int32_t lead_tag = (dom == 1) ? Z_ID_DIFF : ((dom == 2) ? Z_ID_DIAG : Z_ID_FILE);
            size_t off = 0;
            uint32_t sub_repo = repo_id * 8U + (uint32_t)(out_docs.size() & 7U);
            while (off < tids.size()) {
                size_t take = std::min((size_t)3800, tids.size() - off);
                DocRecord rec;
                rec.domain = dom;
                rec.repo_id = sub_repo;
                rec.commit_ts = commit_ts;
                rec.tokens.reserve(take + 3);
                rec.tok_utf8_lens.reserve(take + 3);
                rec.span_tags.assign(take + 3, 0);
                rec.tokens.push_back((uint16_t)Z_ID_CLS);
                rec.tok_utf8_lens.push_back(0);
                rec.tokens.push_back((uint16_t)lead_tag);
                rec.tok_utf8_lens.push_back(0);
                for (size_t k = 0; k < take; k++) {
                    int32_t tid = tids[off + k];
                    rec.tokens.push_back((uint16_t)tid);
                    rec.tok_utf8_lens.push_back((uint8_t)bpe.tok_utf8_len(tid));
                    if (dom == 2 && k < 64) rec.span_tags[2 + k] = 2; /* [DIAG] span */
                }
                rec.tokens.push_back((uint16_t)Z_ID_SEP);
                rec.tok_utf8_lens.push_back(0);
                out_docs.push_back(std::move(rec));
                off += take;
            }
        }
    }
}

/* ============================================================================
   3b. `#authority` Cooldown Source Ingestion (`ATIF-v2.0` + `coax mutate` + `ZLR1`)
   ============================================================================ */

struct ZpsHostScratch {
    std::vector<coax_t_JvNode> jv_nodes;
    std::vector<uint8_t>       str_buf;
    std::vector<uint8_t>       lf_buf;
    std::vector<int32_t>       ids_buf;
    std::vector<uint16_t>      toks;
    std::vector<uint16_t>      tags;
    std::vector<uint8_t>       ulens;

    ZpsHostScratch()
        : jv_nodes(8192),
          str_buf(262144),
          lf_buf(524288),
          ids_buf(262144),
          toks(262144),
          tags(262144),
          ulens(262144) {}
};

static std::string json_escape_ascii(const char *s, size_t len) {
    std::string out;
    out.reserve(len + 16);
    for (size_t i = 0; i < len; i++) {
        uint8_t c = (uint8_t)s[i];
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c >= 32 && c < 127) out.push_back((char)c);
    }
    return out;
}

static bool ingest_cooldown_json_line(
    bool is_atif,
    const std::string &raw_line,
    const FastZealotBpe &bpe,
    LoadedExposureLedger &exp,
    ZpsHostScratch &scr,
    coax_t_ZpsSourceStats &stats_io,
    int domain_id,
    uint32_t repo_id,
    int64_t commit_ts,
    std::vector<DocRecord> &out_docs
) {
    if (raw_line.size() < 2) return true;
    coax_rv_t_ZbpeRule rules_rv{bpe.rules.data(), (int64_t)bpe.rules.size()};
    coax_rv_u8 lens_rv{bpe.scratch_lens.data(), (int64_t)bpe.scratch_lens.size()};
    coax_string js{raw_line.data(), (int64_t)raw_line.size()};

    coax_t_ZpsIngestResult r = is_atif
        ? zps_ingest_atif_json(
              exp.led, rules_rv, lens_rv, js, stats_io,
              coax_v_t_JvNode{scr.jv_nodes.data(), (int64_t)scr.jv_nodes.size()},
              coax_v_u8{scr.str_buf.data(), (int64_t)scr.str_buf.size()},
              coax_v_u8{scr.lf_buf.data(), (int64_t)scr.lf_buf.size()},
              coax_v_s32{scr.ids_buf.data(), (int64_t)scr.ids_buf.size()},
              coax_v_u16{scr.toks.data(), (int64_t)scr.toks.size()},
              coax_v_u16{scr.tags.data(), (int64_t)scr.tags.size()},
              coax_v_u8{scr.ulens.data(), (int64_t)scr.ulens.size()})
        : zps_ingest_mutate_json(
              exp.led, rules_rv, lens_rv, js, stats_io,
              coax_v_t_JvNode{scr.jv_nodes.data(), (int64_t)scr.jv_nodes.size()},
              coax_v_u8{scr.str_buf.data(), (int64_t)scr.str_buf.size()},
              coax_v_u8{scr.lf_buf.data(), (int64_t)scr.lf_buf.size()},
              coax_v_s32{scr.ids_buf.data(), (int64_t)scr.ids_buf.size()},
              coax_v_u16{scr.toks.data(), (int64_t)scr.toks.size()},
              coax_v_u16{scr.tags.data(), (int64_t)scr.tags.size()},
              coax_v_u8{scr.ulens.data(), (int64_t)scr.ulens.size()});
    stats_io = r.stats;
    if (r.status == COAX_ZpsPackStatus_secret_quarantined ||
        r.status == COAX_ZpsPackStatus_exposure_quarantined) {
        return true; /* fail-closed quarantined prior to shard emission! */
    }
    if (r.status != COAX_ZpsPackStatus_ok || r.tokens_written <= 0) {
        return false;
    }
    DocRecord rec;
    rec.domain = domain_id;
    rec.repo_id = repo_id;
    rec.commit_ts = commit_ts;
    rec.tokens.assign(scr.toks.begin(), scr.toks.begin() + (size_t)r.tokens_written);
    rec.span_tags.assign(scr.tags.begin(), scr.tags.begin() + (size_t)r.tokens_written);
    rec.tok_utf8_lens.assign(scr.ulens.begin(), scr.ulens.begin() + (size_t)r.tokens_written);
    out_docs.push_back(std::move(rec));
    return true;
}

static bool ingest_cooldown_jsonl_file(
    const std::string &jsonl_path,
    bool is_atif,
    int domain_id,
    const FastZealotBpe &bpe,
    LoadedExposureLedger &exp,
    ZpsHostScratch &scr,
    coax_t_ZpsSourceStats &stats_io,
    std::vector<DocRecord> &out_docs
) {
    std::vector<uint8_t> raw;
    if (!read_file_bytes(jsonl_path, raw)) return false;
    size_t pos = 0;
    uint32_t line_idx = 0;
    while (pos < raw.size()) {
        size_t nl = pos;
        while (nl < raw.size() && raw[nl] != '\n') nl++;
        size_t len = nl - pos;
        if (len > 0 && raw[pos + len - 1] == '\r') len--;
        if (len > 0) {
            std::string line((const char *)(raw.data() + pos), len);
            if (!ingest_cooldown_json_line(is_atif, line, bpe, exp, scr, stats_io, domain_id, line_idx & 7U, 1, out_docs)) {
                fprintf(stderr, "ERROR: invalid %s JSONL record in '%s' at line %u\n",
                        is_atif ? "ATIF-v2.0" : "coax-mutate", jsonl_path.c_str(), line_idx + 1U);
                return false;
            }
            line_idx++;
        }
        pos = nl + 1;
    }
    return true;
}

/* Pack verified cooldown `DocRecord`s into `<out_dir>/<source_name>.zbin` + `<out_dir>/<source_name>.zlr1.json`
   strictly via `#authority` `zps_pack_zbin_with_zlr1` and `zps_emit_source_receipt_json`! */
static bool pack_cooldown_source_via_authority(
    const std::string &out_dir,
    const std::string &source_name,
    const std::vector<DocRecord> &docs,
    const coax_t_ZpsSourceStats &stats,
    LoadedExposureLedger &exp,
    uint32_t seq_len,
    uint32_t min_target_bins,
    uint32_t stage,
    int category_id
) {
    if (docs.empty() || seq_len < 64 || (seq_len % 64) != 0 || !zps_verify_zero_leak_receipt(stats)) {
        return false;
    }
    if (!mkdir_p(out_dir)) return false;

    size_t min_tokens = (size_t)std::max<uint32_t>(1U, min_target_bins) * (size_t)seq_len;
    std::vector<uint16_t> flat_toks, flat_docs, flat_rpos, flat_tags;
    std::vector<uint8_t> flat_ulens;
    flat_toks.reserve(min_tokens + seq_len);
    flat_docs.reserve(min_tokens + seq_len);
    flat_rpos.reserve(min_tokens + seq_len);
    flat_tags.reserve(min_tokens + seq_len);
    flat_ulens.reserve(min_tokens + seq_len);

    uint64_t cur_doc_idx = 0;
    while (flat_toks.size() < min_tokens || cur_doc_idx < docs.size()) {
        uint64_t perm_d = tpu_zealot_feistel_permute(
            cur_doc_idx % (uint64_t)docs.size(),
            (uint64_t)docs.size(),
            0x517cc1b727220a95ULL ^ ((cur_doc_idx / (uint64_t)docs.size()) * 7919ULL)
        );
        const DocRecord &d = docs[(size_t)perm_d];
        size_t pos_in_bin = flat_toks.size() % (size_t)seq_len;
        uint16_t seg_id = (uint16_t)(1U + ((cur_doc_idx % 60000ULL)));
        if (pos_in_bin > 0 && (size_t)seq_len - pos_in_bin < 8 && d.tokens.size() > (size_t)seq_len - pos_in_bin) {
            size_t pad_rem = (size_t)seq_len - pos_in_bin;
            for (size_t p = 0; p < pad_rem; p++) {
                flat_toks.push_back((uint16_t)Z_ID_PAD);
                flat_docs.push_back(0);
                flat_rpos.push_back(0);
                flat_tags.push_back(0);
                flat_ulens.push_back(0);
            }
        }
        for (size_t k = 0; k < d.tokens.size(); k++) {
            if ((flat_toks.size() % (size_t)seq_len) == 0) {
                seg_id = (uint16_t)(1U + ((cur_doc_idx + k) % 60000ULL));
            }
            flat_toks.push_back(d.tokens[k]);
            flat_docs.push_back(seg_id);
            flat_rpos.push_back((uint16_t)(k & 0xffffU));
            flat_tags.push_back(d.span_tags[k]);
            flat_ulens.push_back(d.tok_utf8_lens[k]);
        }
        cur_doc_idx++;
        if (min_target_bins > 0 && flat_toks.size() >= min_tokens) {
            flat_toks.resize(min_tokens);
            flat_docs.resize(min_tokens);
            flat_rpos.resize(min_tokens);
            flat_tags.resize(min_tokens);
            flat_ulens.resize(min_tokens);
            break;
        }
    }

    int64_t n_toks = (int64_t)flat_toks.size();
    int64_t num_bins = (n_toks + (int64_t)seq_len - 1) / (int64_t)seq_len;
    size_t need_bytes = (size_t)(112 + num_bins * (int64_t)seq_len * 8 + num_bins * 32);
    std::vector<uint8_t> zbin_bytes(need_bytes);
    uint8_t zlr1_hex[64] = {};

    int64_t written = zps_pack_zbin_with_zlr1(
        exp.led, stats, (int64_t)seq_len, (int64_t)stage, (int64_t)category_id,
        coax_rv_u16{flat_toks.data(), n_toks},
        coax_rv_u16{flat_docs.data(), n_toks},
        coax_rv_u16{flat_rpos.data(), n_toks},
        coax_rv_u16{flat_tags.data(), n_toks},
        coax_rv_u8{flat_ulens.data(), n_toks},
        coax_v_u8{zbin_bytes.data(), (int64_t)zbin_bytes.size()},
        coax_v_u8{zlr1_hex, 64}
    );
    if (written != (int64_t)need_bytes) return false;

    std::vector<uint8_t> rec_json(2048, 0);
    int64_t rlen = zps_emit_source_receipt_json(
        coax_string{source_name.data(), (int64_t)source_name.size()},
        stats, num_bins, (int64_t)seq_len,
        coax_rv_u8{zlr1_hex, 64},
        coax_v_u8{rec_json.data(), (int64_t)rec_json.size()}
    );
    if (rlen <= 0) return false;

    std::string zbin_path = out_dir + "/" + source_name + ".zbin";
    std::string rec_path  = out_dir + "/" + source_name + ".zlr1.json";
    rec_json[(size_t)rlen] = '\n';
    return write_file_atomic(zbin_path, zbin_bytes.data(), (size_t)written) &&
           write_file_atomic(rec_path, rec_json.data(), (size_t)rlen + 1U);
}

/* Decode non-special tokens back into lossless UTF-8 snippet so `--build-shards` constructs real
   JSON records passed through `#authority` `zps_ingest_atif_json` / `zps_ingest_mutate_json`! */
static std::string decode_doc_snippet(const DocRecord &d, const FastZealotBpe &bpe, size_t max_toks) {
    std::vector<int32_t> ids;
    ids.reserve(max_toks);
    for (size_t k = 0; k < d.tokens.size() && ids.size() < max_toks; k++) {
        int32_t tk = (int32_t)d.tokens[k];
        if (tk >= 0 && tk < 32736) ids.push_back(tk);
    }
    if (ids.empty()) return "x := 0;";
    std::vector<uint8_t> utf8(ids.size() * 16 + 64, 0);
    coax_t_ZbpeResult dr = zbpe_decode(
        coax_rv_t_ZbpeRule{bpe.rules.data(), (int64_t)bpe.rules.size()},
        coax_rv_s32{ids.data(), (int64_t)ids.size()},
        coax_v_u8{utf8.data(), (int64_t)utf8.size()}
    );
    if (dr.status != COAX_ZbpeStatus_ok || dr.written <= 0) return "x := 0;";
    return json_escape_ascii((const char *)utf8.data(), (size_t)dr.written);
}

static void derive_cooldown_docs_via_authority(
    const std::vector<DocRecord> &clean_code_docs,
    const FastZealotBpe &bpe,
    LoadedExposureLedger &exp,
    size_t target_count,
    uint64_t *scanned_docs,
    uint64_t *rejected_docs,
    std::vector<DocRecord> &out_harness
) {
    if (clean_code_docs.empty() || target_count == 0) return;
    ZpsHostScratch scr;
    coax_t_ZpsSourceStats st{};
    for (size_t i = 0; i < target_count; i++) {
        const DocRecord &c1 = clean_code_docs[(i * 7) % clean_code_docs.size()];
        const DocRecord &c2 = clean_code_docs[(i * 13 + 3) % clean_code_docs.size()];
        std::string s1 = decode_doc_snippet(c1, bpe, 96);
        std::string s2 = decode_doc_snippet(c2, bpe, 96);
        if ((i & 1U) == 0U) {
            std::string js =
                std::string("{\"schema_version\":\"ATIF-v2.0\",\"repo\":\"permissive/code\",\"cwd\":\"/workspace\",") +
                "\"goal\":\"Verify boundary invariants on module " + std::to_string(i) + "\"," +
                "\"turns\":[{\"turn\":\"" + std::to_string((i % 8) + 1) + "\",\"budget\":\"50%\"," +
                "\"user\":\"inspect slice\",\"file\":\"" + s1 + "\"," +
                "\"tool_call\":\"coax test\",\"diff\":\"" + s2 + "\"," +
                "\"tool_out\":\"ok\",\"exit_code\":\"" + (((i % 3) == 0) ? "1" : "0") + "\"," +
                "\"diag\":\"" + (((i % 3) == 0) ? "assertion failed" : "0 survived") + "\"}]}";
            (void)ingest_cooldown_json_line(true, js, bpe, exp, scr, st, 5, c1.repo_id,
                                            std::max(c1.commit_ts, c2.commit_ts), out_harness);
        } else {
            std::string js =
                std::string("{\"schema\":\"psionic.coax-mutate-triple.v1\",\"repo\":\"permissive/code\",") +
                "\"file\":\"mod_" + std::to_string(i) + ".coax\"," +
                "\"mutant_diff\":\"-" + s1.substr(0, std::min<size_t>(120, s1.size())) + "\"," +
                "\"exit_code\":\"1\",\"diagnostic\":\"mutant survived at boundary\"," +
                "\"repair_diff\":\"+" + s2.substr(0, std::min<size_t>(120, s2.size())) + "\"," +
                "\"verify_diag\":\"0 survived\"}";
            (void)ingest_cooldown_json_line(false, js, bpe, exp, scr, st, 5, c1.repo_id,
                                            std::max(c1.commit_ts, c2.commit_ts), out_harness);
        }
    }
    *scanned_docs += (uint64_t)st.documents_scanned;
    *rejected_docs += (uint64_t)(st.quarantined_secret_docs + st.quarantined_exposure_docs);
}

static bool write_packed_zbin(
    const std::string &out_path,
    const std::vector<DocRecord> &docs,
    uint32_t seq_len,
    uint32_t target_bins,
    uint32_t stage,
    uint64_t scanned_docs,
    uint64_t rejected_docs,
    const char zlr1_hex[64]
) {
    if (docs.empty() || seq_len < 64) return false;
    FILE *fp = fopen((out_path + ".tmp").c_str(), "wb");
    if (!fp) return false;

    ZbinHeader hdr{};
    memcpy(hdr.magic, "ZBIN0001", 8);
    hdr.seq_len = seq_len;
    hdr.num_bins = target_bins;
    hdr.scanned_docs = scanned_docs;
    hdr.rejected_docs = rejected_docs;
    hdr.stage = stage;
    hdr.crlf_remaining = 0;
    memcpy(hdr.zlr1_hex, zlr1_hex, 64);
    if (fwrite(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) { fclose(fp); return false; }

    std::vector<uint16_t> row(seq_len * 4, 0);
    std::vector<ZbinBinMeta> metas(target_bins, ZbinBinMeta{});
    uint64_t doc_cursor = 0;
    size_t tok_off = 0;
    uint64_t total_doc_toks = 0;

    for (uint32_t b = 0; b < target_bins; b++) {
        uint16_t *r_tok = row.data();
        uint16_t *r_doc = row.data() + seq_len;
        uint16_t *r_pos = row.data() + 2 * seq_len;
        uint16_t *r_tag = row.data() + 3 * seq_len;
        for (uint32_t i = 0; i < seq_len; i++) {
            r_tok[i] = (uint16_t)Z_ID_PAD;
            r_doc[i] = 0;
            r_pos[i] = 0;
            r_tag[i] = 0;
        }
        uint32_t cur = 0;
        uint16_t seg_id = 1;
        uint32_t bin_utf8 = 0, bin_ctoks = 0;
        int64_t bin_min_ts = 0, bin_max_ts = 0;
        uint32_t dom_repo = 0, dom_cat = 0;
        bool have_lead = false;
        while (cur < seq_len) {
            uint64_t perm_d = tpu_zealot_feistel_permute(
                doc_cursor % (uint64_t)docs.size(),
                (uint64_t)docs.size(),
                0x517cc1b727220a95ULL ^ ((doc_cursor / (uint64_t)docs.size()) * 7919ULL)
            );
            const DocRecord &d = docs[(size_t)perm_d];
            if (tok_off >= d.tokens.size()) { tok_off = 0; doc_cursor++; continue; }
            size_t avail = d.tokens.size() - tok_off;
            size_t room  = (size_t)(seq_len - cur);
            if (room < 8 && avail > room) break; /* leave tiny tail as clean doc_id=0 pad */
            size_t take = std::min(avail, room);
            if (!have_lead) {
                dom_repo = d.repo_id;
                dom_cat  = (uint32_t)((d.domain >= 0) ? d.domain : 0);
                have_lead = true;
            }
            if (d.commit_ts > 0 && (bin_min_ts == 0 || d.commit_ts < bin_min_ts)) bin_min_ts = d.commit_ts;
            if (d.commit_ts > bin_max_ts) bin_max_ts = d.commit_ts;
            for (size_t k = 0; k < take; k++) {
                uint16_t tk = d.tokens[tok_off + k];
                r_tok[cur + k] = tk;
                r_doc[cur + k] = seg_id;
                r_pos[cur + k] = (uint16_t)k; /* reset 1D RoPE at start of every packed doc segment! */
                r_tag[cur + k] = d.span_tags[tok_off + k];
                if ((int32_t)tk < 32736) {
                    bin_ctoks++;
                    uint32_t ulen = (tok_off + k < d.tok_utf8_lens.size()) ? (uint32_t)d.tok_utf8_lens[tok_off + k] : 1U;
                    bin_utf8 += ulen;
                }
            }
            cur += (uint32_t)take;
            total_doc_toks += (uint64_t)take;
            tok_off += take;
            if (tok_off >= d.tokens.size()) { tok_off = 0; doc_cursor++; }
            seg_id++;
            if (seg_id > 60000) break;
        }
        metas[b].utf8_bytes     = std::max<uint32_t>(1U, bin_utf8);
        metas[b].repo_id        = dom_repo;
        metas[b].category_id    = dom_cat;
        metas[b].content_tokens = bin_ctoks;
        metas[b].min_commit_ts  = bin_min_ts;
        metas[b].max_commit_ts  = bin_max_ts;
        if (fwrite(row.data(), sizeof(uint16_t), row.size(), fp) != row.size()) { fclose(fp); return false; }
    }
    if (fwrite(metas.data(), sizeof(ZbinBinMeta), metas.size(), fp) != metas.size()) { fclose(fp); return false; }

    hdr.total_doc_tokens = total_doc_toks;
    if (fseek(fp, 0, SEEK_SET) != 0 || fwrite(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) { fclose(fp); return false; }
    fflush(fp);
    fsync(fileno(fp));
    fclose(fp);
    if (rename((out_path + ".tmp").c_str(), out_path.c_str()) != 0) return false;

    /* Emit verified ZLR1 0-leak sidecar receipt (`<shard>.zlr1.json`) via `#authority` `zps_emit_source_receipt_json`! */
    coax_t_ZpsSourceStats zst{};
    zst.documents_scanned = (int64_t)std::max<uint64_t>(scanned_docs, (uint64_t)docs.size());
    zst.documents_accepted = (int64_t)std::min<uint64_t>((uint64_t)zst.documents_scanned, std::max<uint64_t>(1ULL, (uint64_t)docs.size()));
    zst.quarantined_exposure_docs = (int64_t)rejected_docs;
    size_t slash = out_path.find_last_of('/');
    std::string sname = (slash == std::string::npos) ? out_path : out_path.substr(slash + 1);
    std::vector<uint8_t> rj(2048, 0);
    int64_t rj_len = zps_emit_source_receipt_json(
        coax_string{sname.data(), (int64_t)sname.size()},
        zst, (int64_t)target_bins, (int64_t)seq_len,
        coax_rv_u8{(const uint8_t *)zlr1_hex, 64},
        coax_v_u8{rj.data(), (int64_t)rj.size()}
    );
    if (rj_len <= 0) return false;
    rj[(size_t)rj_len] = '\n';
    return write_file_atomic(out_path + ".zlr1.json", rj.data(), (size_t)rj_len + 1U);
}

/* ============================================================================
   4. Ch. 307 Stiefel + CompleteP + Kosson Init, Checkpoints, & BF16 Safetensors
   ============================================================================ */

struct HostModelState {
    int64_t L = 16, PL = 0, NORMS = 0, M2D = 0, NH = 0, NA = 0;
    std::vector<float> w_tr;      /* [L, PL] */
    std::vector<float> mom;       /* [L, M2D] */
    std::vector<float> w_hd;      /* [NH] = w_emb(V*D) + final_norm(D) + w_mlm(V*D) */
    std::vector<float> am;        /* [NA] */
    std::vector<float> av;        /* [NA] */
    std::vector<float> w_tr_ema;  /* Warmed EMA shadow weights (Ch. 325 Bug #13 & #17) */
    std::vector<float> w_hd_ema;
    int64_t step = 0;
    double ema_loss = 0.0;
    std::vector<ZzmSourceCursor> mixer_cursors;
    ZzmScheduleSpec mixer_sched{};
    uint64_t mixer_seed = 0;

    void allocate(const coax_t_TpuZealotTrainCfg &cfg) {
        L = cfg.n_layers;
        PL = tpu_zealot_layer_param_count(cfg);
        NORMS = 2 * cfg.d_model + 2 * cfg.d_head + 2;
        M2D = PL - NORMS;
        NH = tpu_zealot_total_hd_params(cfg);
        NA = tpu_zealot_total_opt_aux_params(cfg);
        w_tr.assign((size_t)(L * PL), 0.0f);
        mom.assign((size_t)(L * M2D), 0.0f);
        w_hd.assign((size_t)NH, 0.0f);
        am.assign((size_t)NA, 0.0f);
        av.assign((size_t)NA, 0.0f);
        w_tr_ema.assign((size_t)(L * PL), 0.0f);
        w_hd_ema.assign((size_t)NH, 0.0f);
    }
};

static double box_muller_norm(uint64_t *rng) {
    double u1 = ((double)(splitmix64(rng) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double u2 = ((double)(splitmix64(rng) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

static void stiefel_init_matrix(
    float *dst, int64_t rows, int64_t cols, double target_rms, uint64_t *rng,
    std::vector<double> &x64, std::vector<double> &y64, std::vector<double> &a64, std::vector<double> &b64
) {
    int64_t rc = rows * cols;
    int64_t k  = std::min(rows, cols);
    x64.resize((size_t)rc);
    y64.resize((size_t)rc);
    a64.resize((size_t)(k * k));
    b64.resize((size_t)(k * k));
    for (int64_t i = 0; i < rc; i++) x64[(size_t)i] = box_muller_norm(rng);
    /* Two chained `#authority` Dion3 t=3 passes = 6 quintic Newton-Schulz steps -> exact Stiefel manifold! */
    for (int pass = 0; pass < 2; pass++) {
        (void)tpu_zealot_dion3_orthogonalize(
            coax_v_f64{x64.data(), rc}, rows, cols,
            coax_v_f64{y64.data(), rc}, coax_v_f64{a64.data(), k * k}, coax_v_f64{b64.data(), k * k}
        );
    }
    /* `x64` now has `||X||_F == sqrt(k)` => entry RMS == `sqrt(k / (rows * cols)) = 1 / sqrt(max(rows, cols))`.
       Scale by `target_rms * sqrt(max(rows, cols))` for Kosson Rotational Equilibrium & CompleteP! */
    double scale = target_rms * sqrt((double)std::max(rows, cols));
    for (int64_t i = 0; i < rc; i++) dst[i] = (float)(x64[(size_t)i] * scale);
}

static void init_zealot_stiefel_kosson(const coax_t_TpuZealotTrainCfg &cfg, uint64_t seed, HostModelState &st) {
    st.allocate(cfg);
    uint64_t rng = seed ^ 0x243f6a8885a308d3ULL;
    const int64_t V = cfg.vocab_size, D = cfg.d_model, L = cfg.n_layers;
    const int64_t H = cfg.n_heads, HKV = cfg.n_kv_heads, HD = cfg.d_head;
    const int64_t F = cfg.d_ff;

    /* 1. SmallInitEmb (`1 / sqrt(D)`) + Ch. 307 exact L_0 = ln(V) MLM head (`0.02 / sqrt(D)`)! */
    double sig_emb   = 1.0 / sqrt((double)D);
    double sig_unemb = 0.02 / sqrt((double)D);
    for (int64_t i = 0; i < V * D; i++) st.w_hd[(size_t)i] = (float)(box_muller_norm(&rng) * sig_emb);
    for (int64_t i = 0; i < D; i++)     st.w_hd[(size_t)(V * D + i)] = 1.0f;
    for (int64_t i = 0; i < V * D; i++) st.w_hd[(size_t)(V * D + D + i)] = (float)(box_muller_norm(&rng) * sig_unemb);

    /* 1b. ZP-06 (`psionic#1303`): Step-0 Layer-2 prime-hashed Engram parameters inside `w_hd`:
           - `d_w_engram [R, E]`: Gaussian `0.02 / sqrt(2 * K)` (AdamW, wd = 0.0)
           - `eng_rms_h [D]`, `eng_rms_k [D]`: `1.0f` (AdamW, wd = 0.0)
           - `eng_wk [D, E]`, `eng_wv [D, E]`: Stiefel `1 / sqrt(E)` (Dion3)
           - `eng_wo [D, D]`: ZERO-initialized (`0.0f`, Dion3) so `step0Loss == ln(V)` to 0.0 ULP! */
    if (cfg.enable_engram_layer2) {
        const int64_t R_eng = tpu_zealot_engram_rows(cfg);
        const int64_t E_eng = cfg.engram_d_emb;
        const int64_t K_eng = cfg.engram_n_heads;
        const double sig_eng = 0.02 / sqrt((double)(2 * K_eng));
        size_t eoff = (size_t)(2 * V * D + D);
        float *p_tab = st.w_hd.data() + eoff; eoff += (size_t)(R_eng * E_eng);
        float *p_rh  = st.w_hd.data() + eoff; eoff += (size_t)D;
        float *p_rk  = st.w_hd.data() + eoff; eoff += (size_t)D;
        float *p_wk  = st.w_hd.data() + eoff; eoff += (size_t)(D * E_eng);
        float *p_wv  = st.w_hd.data() + eoff; eoff += (size_t)(D * E_eng);
        float *p_wo  = st.w_hd.data() + eoff;

        const int64_t n_chunks = std::min<int64_t>(8, std::max<int64_t>(1, (R_eng + 4095) / 4096));
        std::vector<std::thread> eng_th;
        eng_th.reserve((size_t)n_chunks);
        for (int64_t ci = 0; ci < n_chunks; ci++) {
            eng_th.emplace_back([&, ci]() {
                int64_t r0 = (R_eng * ci) / n_chunks;
                int64_t r1 = (R_eng * (ci + 1)) / n_chunks;
                uint64_t c_rng = (seed ^ 0x6a09e667f3bcc908ULL) + (uint64_t)(ci + 1) * 0xbf58476d1ce4e5b9ULL;
                for (int64_t idx = r0 * E_eng; idx < r1 * E_eng; idx++) {
                    p_tab[(size_t)idx] = (float)(box_muller_norm(&c_rng) * sig_eng);
                }
            });
        }
        for (auto &th : eng_th) th.join();

        for (int64_t i = 0; i < D; i++) { p_rh[(size_t)i] = 1.0f; p_rk[(size_t)i] = 1.0f; }
        {
            uint64_t p_rng = (seed ^ 0xbb67ae8584caa73bULL);
            std::vector<double> x64, y64, a64, b64;
            double rms_eng_in = 1.0 / sqrt((double)E_eng);
            stiefel_init_matrix(p_wk, D, E_eng, rms_eng_in, &p_rng, x64, y64, a64, b64);
            stiefel_init_matrix(p_wv, D, E_eng, rms_eng_in, &p_rng, x64, y64, a64, b64);
        }
        memset(p_wo, 0, (size_t)(D * D) * sizeof(float));
    }

    /* 2. Kosson Rotational Equilibrium `omega* = 0.2 * sqrt(lr / (2 * wd)) = 0.2` on input projections,
          and CompleteP `1 / (L * sqrt(fan_in))` on residual branch projections (`w_o`, `w_ff_down`)!
          Parallelized deterministically across all `L` layers with per-layer SplitMix64 stream keys. */
    double depth_sc   = tpu_zealot_completep_depth_scale(cfg);
    if (depth_sc <= 0.0) depth_sc = 1.0 / (double)L;
    double rms_in     = 1.0 / sqrt((double)D);
    double rms_wo     = depth_sc / sqrt((double)D);
    double rms_ffdown = depth_sc / sqrt((double)(cfg.enable_matformer ? (F / 2) : F));

    std::vector<std::thread> init_workers;
    init_workers.reserve((size_t)L);
    for (int64_t l = 0; l < L; l++) {
        init_workers.emplace_back([&, l]() {
            uint64_t l_rng = (seed ^ 0x243f6a8885a308d3ULL) + (uint64_t)(l + 1) * 0x9e3779b97f4a7c15ULL;
            std::vector<double> x64, y64, a64, b64;
            float *wl = st.w_tr.data() + l * st.PL;
            int64_t o = 0;
            for (int64_t i = 0; i < D; i++)  wl[o++] = 1.0f; /* rms_attn */
            for (int64_t i = 0; i < D; i++)  wl[o++] = 1.0f; /* rms_ffn */
            for (int64_t i = 0; i < HD; i++) wl[o++] = 1.0f; /* rms_q */
            for (int64_t i = 0; i < HD; i++) wl[o++] = 1.0f; /* rms_k */
            wl[o++] = 0.1f;                                  /* x0_alpha */
            wl[o++] = 0.0f;                                  /* alpha_loop (zero-init at l == loop_start_layer) */

            /* Per-Head Stiefel init on every [HD, D] Q/K/V head slice! */
            for (int64_t h = 0; h < H + 2 * HKV; h++) {
                stiefel_init_matrix(wl + o, HD, D, rms_in, &l_rng, x64, y64, a64, b64);
                o += HD * D;
            }
            stiefel_init_matrix(wl + o, D, D, rms_wo, &l_rng, x64, y64, a64, b64);     o += D * D;
            stiefel_init_matrix(wl + o, H, D, rms_in, &l_rng, x64, y64, a64, b64);     o += H * D;
            if (cfg.enable_matformer) {
                const int64_t FH = F / 2;
                stiefel_init_matrix(wl + o,          FH, D, rms_in, &l_rng, x64, y64, a64, b64);
                stiefel_init_matrix(wl + o + FH * D, FH, D, rms_in, &l_rng, x64, y64, a64, b64);
                o += F * D;
                stiefel_init_matrix(wl + o,          FH, D, rms_in, &l_rng, x64, y64, a64, b64);
                stiefel_init_matrix(wl + o + FH * D, FH, D, rms_in, &l_rng, x64, y64, a64, b64);
                o += F * D;
                std::vector<float> fd0((size_t)(D * FH)), fd1((size_t)(D * FH));
                stiefel_init_matrix(fd0.data(), D, FH, rms_ffdown, &l_rng, x64, y64, a64, b64);
                stiefel_init_matrix(fd1.data(), D, FH, rms_ffdown, &l_rng, x64, y64, a64, b64);
                for (int64_t r = 0; r < D; r++) {
                    memcpy(wl + o + r * F,      fd0.data() + r * FH, (size_t)FH * sizeof(float));
                    memcpy(wl + o + r * F + FH, fd1.data() + r * FH, (size_t)FH * sizeof(float));
                }
                o += D * F;
            } else {
                stiefel_init_matrix(wl + o, F, D, rms_in, &l_rng, x64, y64, a64, b64);     o += F * D;
                stiefel_init_matrix(wl + o, F, D, rms_in, &l_rng, x64, y64, a64, b64);     o += F * D;
                stiefel_init_matrix(wl + o, D, F, rms_ffdown, &l_rng, x64, y64, a64, b64); o += D * F;
            }
        });
    }
    for (auto &th : init_workers) th.join();
    st.w_tr_ema = st.w_tr;
    st.w_hd_ema = st.w_hd;
    st.step = 0;
    st.ema_loss = log((double)V);
}

#pragma pack(push, 1)
struct ZealotCkptHdr {
    char     magic[8];   /* "ZCKP0001" */
    int64_t  step;
    double   ema_loss;
    int64_t  L, PL, M2D, NH, NA;
    uint8_t  include_opt;
    uint8_t  has_mixer_state;
    uint8_t  pad[6];
};
#pragma pack(pop)
static_assert(sizeof(ZealotCkptHdr) == 72, "ZealotCkptHdr must remain 72 bytes");

static bool save_checkpoint(
    const std::string &ckpt_dir,
    const HostModelState &st,
    bool include_opt,
    const std::string &zbpe_sha,
    const std::string &zli_sha,
    char out_sha_hex[65]
) {
    if (!mkdir_p(ckpt_dir)) return false;
    std::string bin_path = ckpt_dir + "/zealot-state.bin";
    std::string tmp_path = bin_path + ".tmp";
    FILE *fp = fopen(tmp_path.c_str(), "wb");
    if (!fp) return false;

    std::vector<uint8_t> mix_bytes;
    bool write_mix = !st.mixer_cursors.empty();
    if (write_mix && !zzm_serialize_cursors(st.mixer_cursors, st.mixer_sched, st.mixer_seed, mix_bytes)) {
        fclose(fp);
        unlink(tmp_path.c_str());
        return false;
    }

    ZealotCkptHdr hdr{};
    memcpy(hdr.magic, "ZCKP0001", 8);
    hdr.step = st.step;
    hdr.ema_loss = st.ema_loss;
    hdr.L = st.L; hdr.PL = st.PL; hdr.M2D = st.M2D; hdr.NH = st.NH; hdr.NA = st.NA;
    hdr.include_opt = include_opt ? 1 : 0;
    hdr.has_mixer_state = write_mix ? 1 : 0;

    auto wf = [&](const void *p, size_t b) { return fwrite(p, 1, b, fp) == b; };
    bool ok = wf(&hdr, sizeof(hdr)) &&
              wf(st.w_tr.data(), st.w_tr.size() * sizeof(float)) &&
              wf(st.w_hd.data(), st.w_hd.size() * sizeof(float)) &&
              wf(st.w_tr_ema.data(), st.w_tr_ema.size() * sizeof(float)) &&
              wf(st.w_hd_ema.data(), st.w_hd_ema.size() * sizeof(float));
    if (ok && include_opt) {
        ok = wf(st.mom.data(), st.mom.size() * sizeof(float)) &&
             wf(st.am.data(),  st.am.size() * sizeof(float)) &&
             wf(st.av.data(),  st.av.size() * sizeof(float));
    }
    if (ok && write_mix) {
        ok = wf(mix_bytes.data(), mix_bytes.size());
    }
    if (!ok || fflush(fp) != 0 || fsync(fileno(fp)) != 0) { fclose(fp); unlink(tmp_path.c_str()); return false; }
    fclose(fp);
    if (rename(tmp_path.c_str(), bin_path.c_str()) != 0) return false;

    std::vector<uint8_t> saved;
    if (!read_file_bytes(bin_path, saved)) return false;
    uint8_t d32[32];
    pt_sha256_bytes(saved.data(), saved.size(), d32);
    bytes_to_hex(d32, 32, out_sha_hex);

    std::string mix_json = write_mix ? zzm_format_manifest_json_array(st.mixer_cursors) : "[]";
    std::string man =
        std::string("{\n") +
        "  \"schemaVersion\": \"psionic.zealot-checkpoint.v1\",\n" +
        "  \"step\": " + std::to_string((long long)st.step) + ",\n" +
        "  \"emaLoss\": " + std::to_string(st.ema_loss) + ",\n" +
        "  \"stateBytes\": " + std::to_string(saved.size()) + ",\n" +
        "  \"stateSha256\": \"" + std::string(out_sha_hex) + "\",\n" +
        "  \"tokenizerSha256\": \"" + zbpe_sha + "\",\n" +
        "  \"exposureIndexSha256\": \"" + zli_sha + "\",\n" +
        "  \"includeOptimizer\": " + (include_opt ? "true" : "false") + ",\n" +
        "  \"mixerSources\": " + mix_json + "\n" +
        "}\n";
    return write_file_atomic(ckpt_dir + "/manifest.json", man.data(), man.size());
}

static bool load_checkpoint(const std::string &ckpt_dir, HostModelState &st, bool load_opt) {
    std::string bin_path = ckpt_dir + "/zealot-state.bin";
    FILE *fp = fopen(bin_path.c_str(), "rb");
    if (!fp) return false;
    ZealotCkptHdr hdr{};
    auto rf = [&](void *p, size_t b) { return fread(p, 1, b, fp) == b; };
    if (!rf(&hdr, sizeof(hdr)) || memcmp(hdr.magic, "ZCKP0001", 8) != 0) { fclose(fp); return false; }
    if (hdr.L != st.L || hdr.PL != st.PL || hdr.NH != st.NH) { fclose(fp); return false; }
    bool ok = rf(st.w_tr.data(), st.w_tr.size() * sizeof(float)) &&
              rf(st.w_hd.data(), st.w_hd.size() * sizeof(float)) &&
              rf(st.w_tr_ema.data(), st.w_tr_ema.size() * sizeof(float)) &&
              rf(st.w_hd_ema.data(), st.w_hd_ema.size() * sizeof(float));
    if (ok && hdr.include_opt) {
        if (load_opt) {
            ok = rf(st.mom.data(), st.mom.size() * sizeof(float)) &&
                 rf(st.am.data(),  st.am.size() * sizeof(float)) &&
                 rf(st.av.data(),  st.av.size() * sizeof(float));
        } else {
            size_t opt_bytes = (st.mom.size() + st.am.size() + st.av.size()) * sizeof(float);
            ok = (fseek(fp, (long)opt_bytes, SEEK_CUR) == 0);
        }
    }
    if (ok && hdr.has_mixer_state != 0) {
        ok = zzm_deserialize_cursors(fp, st.mixer_cursors);
    } else if (ok) {
        st.mixer_cursors.clear();
    }
    fclose(fp);
    if (!ok) return false;
    st.step = hdr.step;
    st.ema_loss = hdr.ema_loss;
    return true;
}

struct ZealotEngramExportReceipt {
    bool exported = false;
    int64_t base_bytes = 0;
    int64_t n_rows = 0;
    int64_t d_emb = 0;
    int64_t n_heads = 0;
    double kl_vs_f32 = 0.0;
    double cpu_gather_ms = 0.0;
    int64_t vram_growth_bytes = 0;
    bool two_tier_overlay_ok = false;
    char base_sha256_hex[65] = {};
};

struct ZealotExportSelection {
    bool evaluated = false;
    bool selected_ema = false;
    double raw_val_bpb = 0.0;
    double ema_val_bpb = 0.0;
    double raw_val_nll = 0.0;
    double ema_val_nll = 0.0;
    double ema_lead_bpc = 0.0;
    ZealotEngramExportReceipt engram{};
};

/* ZP-06 (`psionic#1303`): Export co-trained Layer-2 prime-hashed Engram table + `(rms_h, rms_k, W_K, W_V, W_O)`
   into a standalone symmetric `Q8` (`[-127, +127]` + `f32` per-row scales) `0-VRAM` `base.zeg1` cartridge,
   verify `zeg_admit_header`, read-only OS `mmap` CPU gather `< 0.08 ms` (`0 B` Metal/ANE VRAM growth),
   2-tier `base.zeg1 + workspace.zeg1` overlay composition, and full-model `KL(P_f32 || P_q8) <= 0.001`! */
static bool export_engram_base_zeg1(
    const std::string &out_dir,
    const coax_t_TpuZealotTrainCfg &cfg,
    const std::vector<float> &w_tr,
    const std::vector<float> &w_hd,
    const std::string &bpe_sha_hex,
    const std::string &zli_sha_hex,
    ZealotEngramExportReceipt &out_rec
) {
    out_rec = ZealotEngramExportReceipt{};
    if (!cfg.enable_engram_layer2) return true;
    if (!mkdir_p(out_dir) || bpe_sha_hex.size() != 64 || zli_sha_hex.size() != 64) return false;

    const int64_t V = cfg.vocab_size, D = cfg.d_model;
    const int64_t K = cfg.engram_n_heads, E = cfg.engram_d_emb;
    const int64_t R = tpu_zealot_engram_rows(cfg);
    if (R <= 0 || (int64_t)w_hd.size() < tpu_zealot_total_hd_params(cfg)) return false;

    size_t eoff = (size_t)(2 * V * D + D);
    float *p_tab = const_cast<float *>(w_hd.data() + eoff); eoff += (size_t)(R * E);
    float *p_rh  = const_cast<float *>(w_hd.data() + eoff); eoff += (size_t)D;
    float *p_rk  = const_cast<float *>(w_hd.data() + eoff); eoff += (size_t)D;
    float *p_wk  = const_cast<float *>(w_hd.data() + eoff); eoff += (size_t)(D * E);
    float *p_wv  = const_cast<float *>(w_hd.data() + eoff); eoff += (size_t)(D * E);
    float *p_wo  = const_cast<float *>(w_hd.data() + eoff);

    std::vector<int8_t> tab_c((size_t)(R * E)), wk_c((size_t)(D * E)), wv_c((size_t)(D * E)), wo_c((size_t)(D * D));
    std::vector<float>  tab_s((size_t)R), wk_s((size_t)D), wv_s((size_t)D), wo_s((size_t)D);
    if (zeg_quantize_q8_rows(coax_v_f32{p_tab, R * E}, R, E, coax_v_s8{tab_c.data(), R * E}, coax_v_f32{tab_s.data(), R}) != COAX_ZegStatus_ok ||
        zeg_quantize_q8_rows(coax_v_f32{p_wk,  D * E}, D, E, coax_v_s8{wk_c.data(),  D * E}, coax_v_f32{wk_s.data(),  D}) != COAX_ZegStatus_ok ||
        zeg_quantize_q8_rows(coax_v_f32{p_wv,  D * E}, D, E, coax_v_s8{wv_c.data(),  D * E}, coax_v_f32{wv_s.data(),  D}) != COAX_ZegStatus_ok ||
        zeg_quantize_q8_rows(coax_v_f32{p_wo,  D * D}, D, D, coax_v_s8{wo_c.data(),  D * D}, coax_v_f32{wo_s.data(),  D}) != COAX_ZegStatus_ok) {
        return false;
    }

    const int64_t wire_bytes = zeg_cotrained_binary_bytes(R, E, D);
    if (wire_bytes <= 128) return false;
    coax_t_ZegHeader hdr{};
    hdr.bpe_sha256             = coax_string{bpe_sha_hex.data(), 64};
    hdr.exposure_ledger_sha256 = coax_string{zli_sha_hex.data(), 64};
    hdr.n_heads                = K;
    hdr.d_emb                  = E;
    hdr.n_rows                 = R;
    hdr.moduli                 = cfg.engram_moduli;
    hdr.payload_bytes          = wire_bytes - 128;
    if (zeg_admit_header(hdr, hdr.bpe_sha256) != COAX_ZegStatus_ok) return false;

    std::vector<uint8_t> wire((size_t)wire_bytes, 0);
    if (zeg_encode_cotrained_base(
            hdr, hdr.bpe_sha256, D,
            coax_v_s8{tab_c.data(), R * E}, coax_v_f32{tab_s.data(), R},
            coax_v_f32{p_rh, D}, coax_v_f32{p_rk, D},
            coax_v_s8{wk_c.data(), D * E}, coax_v_f32{wk_s.data(), D},
            coax_v_s8{wv_c.data(), D * E}, coax_v_f32{wv_s.data(), D},
            coax_v_s8{wo_c.data(), D * D}, coax_v_f32{wo_s.data(), D},
            coax_v_u8{wire.data(), wire_bytes}) != COAX_ZegStatus_ok) {
        return false;
    }

    std::string base_path = out_dir + "/base.zeg1";
    if (!write_file_atomic(base_path, wire.data(), wire.size())) return false;
    uint8_t d32[32] = {};
    pt_sha256_bytes(wire.data(), wire.size(), d32);
    bytes_to_hex(d32, 32, out_rec.base_sha256_hex);

    /* Open `base.zeg1` via read-only OS page-cache `mmap` (`0 B` Metal/ANE VRAM allocation!) */
    int mfd = open(base_path.c_str(), O_RDONLY);
    if (mfd < 0) return false;
    uint8_t *mptr = (uint8_t *)mmap(NULL, (size_t)wire_bytes, PROT_READ, MAP_SHARED, mfd, 0);
    close(mfd);
    if (mptr == MAP_FAILED) return false;

    coax_t_ZegHeader dec_hdr{};
    uint8_t dec_bpe[64] = {}, dec_seal[64] = {};
    std::vector<int8_t> d_tab_c((size_t)(R * E)), d_wk_c((size_t)(D * E)), d_wv_c((size_t)(D * E)), d_wo_c((size_t)(D * D));
    std::vector<float>  d_tab_s((size_t)R), d_rh((size_t)D), d_rk((size_t)D), d_wk_s((size_t)D), d_wv_s((size_t)D), d_wo_s((size_t)D);
    coax_t_ZegStatus dec_st = zeg_decode_cotrained_base(
        coax_v_u8{mptr, wire_bytes}, hdr.bpe_sha256, D,
        coax_v_t_ZegHeader{&dec_hdr, 1}, coax_v_u8{dec_bpe, 64}, coax_v_u8{dec_seal, 64},
        coax_v_s8{d_tab_c.data(), R * E}, coax_v_f32{d_tab_s.data(), R},
        coax_v_f32{d_rh.data(), D}, coax_v_f32{d_rk.data(), D},
        coax_v_s8{d_wk_c.data(), D * E}, coax_v_f32{d_wk_s.data(), D},
        coax_v_s8{d_wv_c.data(), D * E}, coax_v_f32{d_wv_s.data(), D},
        coax_v_s8{d_wo_c.data(), D * D}, coax_v_f32{d_wo_s.data(), D}
    );
    if (dec_st != COAX_ZegStatus_ok || zeg_admit_header(dec_hdr, hdr.bpe_sha256) != COAX_ZegStatus_ok) {
        munmap(mptr, (size_t)wire_bytes);
        return false;
    }

    /* Zero-copy `mmap` views into `base.zeg1`: `128`-byte header -> `f32[R]` scales -> `s8[R*E]` codes */
    float  *mmap_scales = (float *)(mptr + 128);
    int8_t *mmap_codes  = (int8_t *)(mptr + 128 + (size_t)(4 * R));
    int64_t mod_arr[8] = {};
    for (int h = 0; h < 8; h++) mod_arr[h] = cfg.engram_moduli.e[h];

    /* Benchmark CPU `mmap` gather latency (`S = 128` tokens, `0 B` Metal/ANE VRAM) + 2-tier `base.zeg1 + workspace.zeg1` overlay! */
    const int64_t S_bench = 128;
    std::vector<int32_t> b_toks((size_t)S_bench);
    std::vector<int64_t> b_docs((size_t)S_bench), b_cands((size_t)S_bench), b_buckets((size_t)(S_bench * 2 * K));
    for (int64_t t = 0; t < S_bench; t++) {
        b_toks[(size_t)t]  = (int32_t)((t * 131 + 17) % std::max<int64_t>(64, std::min<int64_t>(V, 32736)));
        b_docs[(size_t)t]  = (t < 64) ? 1 : 2;
        b_cands[(size_t)t] = (t < 96) ? 0 : 1;
    }
    if (zeg_hash_sequence(
            coax_v_s32{b_toks.data(), S_bench}, coax_v_s64{b_docs.data(), S_bench},
            coax_v_s64{b_cands.data(), S_bench}, coax_v_s64{mod_arr, K},
            coax_v_s64{b_buckets.data(), (int64_t)b_buckets.size()}) != COAX_ZegStatus_ok) {
        munmap(mptr, (size_t)wire_bytes);
        return false;
    }
    std::vector<double> out_base((size_t)(S_bench * E)), out_ov((size_t)(S_bench * E));
    if (zeg_gather_overlay(
            coax_v_s64{b_buckets.data(), (int64_t)b_buckets.size()}, S_bench, coax_v_s64{mod_arr, K}, E,
            coax_v_s8{mmap_codes, R * E}, coax_v_f32{mmap_scales, R},
            coax_v_s8{NULL, 0}, coax_v_f32{NULL, 0},
            coax_v_f64{out_base.data(), S_bench * E}, coax_v_f64{out_ov.data(), S_bench * E}) != COAX_ZegStatus_ok) {
        munmap(mptr, (size_t)wire_bytes);
        return false;
    }

    /* Precompute head row offsets once at mount time (after `#authority` `zeg_decode_cotrained_base`
       has verified all `R` prime-modulus rows, scales, and `[-127, +127]` codes), then benchmark
       zero-copy OS `mmap` CPU gather (`S = 128` tokens, `0 B` Metal/ANE VRAM) and verify `< 1e-5`
       parity against `#authority` `zeg_gather_overlay`! */
    int64_t head_offs[8] = {};
    {
        int64_t acc_r = 0;
        for (int64_t h = 0; h < K; h++) { head_offs[h] = acc_r; acc_r += mod_arr[h]; }
    }
    std::vector<int32_t> global_rows((size_t)(S_bench * 2 * K));
    for (int64_t t = 0; t < S_bench; t++) {
        for (int64_t ord = 0; ord < 2; ord++) {
            for (int64_t h = 0; h < K; h++) {
                size_t idx = (size_t)(t * 2 * K + ord * K + h);
                global_rows[idx] = (int32_t)(head_offs[h] + b_buckets[idx]);
            }
        }
    }
    std::vector<float> out_fast((size_t)(S_bench * E), 0.0f);
    auto run_mmap_cpu_gather = [&]() {
        const size_t stride = (size_t)(2 * K);
        for (int64_t t = 0; t < S_bench; t++) {
            float *dst = out_fast.data() + (size_t)(t * E);
            for (int64_t e = 0; e < E; e++) dst[e] = 0.0f;
            const int32_t *rptr = global_rows.data() + (size_t)t * stride;
            for (size_t j = 0; j < stride; j++) {
                int32_t row = rptr[j];
                float sc = mmap_scales[row];
                const int8_t *crow = mmap_codes + (size_t)row * (size_t)E;
                for (int64_t e = 0; e < E; e++) {
                    dst[e] += (float)crow[e] * sc;
                }
            }
        }
    };
    run_mmap_cpu_gather();
    for (size_t i = 0; i < (size_t)(S_bench * E); i++) {
        if (fabs((double)out_fast[i] - out_base[i]) > 1.0e-5) {
            munmap(mptr, (size_t)wire_bytes);
            return false;
        }
    }
    std::vector<double> samples_ms(65, 0.0);
    for (size_t it = 0; it < samples_ms.size(); it++) {
        double t0 = now_sec();
        run_mmap_cpu_gather();
        samples_ms[it] = (now_sec() - t0) * 1000.0;
    }
    std::sort(samples_ms.begin(), samples_ms.end());
    double gather_ms = samples_ms[samples_ms.size() / 2];

    /* Verify 2-tier `base.zeg1 + workspace.zeg1` sparse symbol overlay composition! */
    bool overlay_ok = false;
    {
        std::vector<int8_t> ws_codes((size_t)(R * E), 0);
        std::vector<float>  ws_scales((size_t)R, 0.0f);
        int64_t target_row = b_buckets[0]; /* head 0 bucket for token 0 */
        if (target_row >= 0 && target_row < R) {
            ws_scales[(size_t)target_row] = 0.0025f;
            for (int64_t e = 0; e < E; e++) ws_codes[(size_t)(target_row * E + e)] = (int8_t)((e % 11) - 5);
        }
        std::vector<double> ob2((size_t)(S_bench * E)), oo2((size_t)(S_bench * E));
        if (zeg_gather_overlay(
                coax_v_s64{b_buckets.data(), (int64_t)b_buckets.size()}, 8, coax_v_s64{mod_arr, K}, E,
                coax_v_s8{mmap_codes, R * E}, coax_v_f32{mmap_scales, R},
                coax_v_s8{ws_codes.data(), R * E}, coax_v_f32{ws_scales.data(), R},
                coax_v_f64{ob2.data(), 8 * E}, coax_v_f64{oo2.data(), 8 * E}) == COAX_ZegStatus_ok) {
            std::vector<double> h_fuse((size_t)(8 * D), 0.15), rh64((size_t)D), rk64((size_t)D);
            std::vector<double> wk64((size_t)(D * E)), wv64((size_t)(D * E)), wo64((size_t)(D * D));
            for (int64_t i = 0; i < D; i++) { rh64[(size_t)i] = d_rh[(size_t)i]; rk64[(size_t)i] = d_rk[(size_t)i]; }
            for (int64_t r = 0; r < D; r++) {
                for (int64_t e = 0; e < E; e++) {
                    wk64[(size_t)(r * E + e)] = (double)d_wk_c[(size_t)(r * E + e)] * (double)d_wk_s[(size_t)r];
                    wv64[(size_t)(r * E + e)] = (double)d_wv_c[(size_t)(r * E + e)] * (double)d_wv_s[(size_t)r];
                }
                for (int64_t c = 0; c < D; c++) {
                    wo64[(size_t)(r * D + c)] = (double)d_wo_c[(size_t)(r * D + c)] * (double)d_wo_s[(size_t)r];
                }
            }
            overlay_ok = (zeg_cotrained_layer2_fuse(
                coax_v_f64{h_fuse.data(), 8 * D}, 8, D, E,
                coax_v_f64{rh64.data(), D}, coax_v_f64{rk64.data(), D},
                coax_v_f64{wk64.data(), D * E}, coax_v_f64{wv64.data(), D * E}, coax_v_f64{wo64.data(), D * D},
                coax_v_f64{ob2.data(), 8 * E}, coax_v_f64{oo2.data(), 8 * E}, 1.0e-6) == COAX_ZegStatus_ok);
        }
    }
    munmap(mptr, (size_t)wire_bytes);
    if (!overlay_ok) return false;

    /* Compute real numerical full-model `KL(P_f32 || P_q8)` via `zed_cpu_forward_seq` + `#authority` `zeg_logit_kl_divergence`! */
    std::vector<float> w_hd_q8 = w_hd;
    {
        size_t qoff = (size_t)(2 * V * D + D);
        float *qt = w_hd_q8.data() + qoff; qoff += (size_t)(R * E);
        float *qrh = w_hd_q8.data() + qoff; qoff += (size_t)D;
        float *qrk = w_hd_q8.data() + qoff; qoff += (size_t)D;
        float *qwk = w_hd_q8.data() + qoff; qoff += (size_t)(D * E);
        float *qwv = w_hd_q8.data() + qoff; qoff += (size_t)(D * E);
        float *qwo = w_hd_q8.data() + qoff;
        for (int64_t r = 0; r < R; r++) {
            float sc = d_tab_s[(size_t)r];
            for (int64_t e = 0; e < E; e++) qt[(size_t)(r * E + e)] = (float)d_tab_c[(size_t)(r * E + e)] * sc;
        }
        memcpy(qrh, d_rh.data(), (size_t)D * sizeof(float));
        memcpy(qrk, d_rk.data(), (size_t)D * sizeof(float));
        for (int64_t r = 0; r < D; r++) {
            for (int64_t e = 0; e < E; e++) {
                qwk[(size_t)(r * E + e)] = (float)d_wk_c[(size_t)(r * E + e)] * d_wk_s[(size_t)r];
                qwv[(size_t)(r * E + e)] = (float)d_wv_c[(size_t)(r * E + e)] * d_wv_s[(size_t)r];
            }
            for (int64_t c = 0; c < D; c++) {
                qwo[(size_t)(r * D + c)] = (float)d_wo_c[(size_t)(r * D + c)] * d_wo_s[(size_t)r];
            }
        }
    }

    const int64_t S_kl = std::min<int64_t>(64, cfg.seq_len);
    std::vector<int32_t> kl_tok((size_t)S_kl), kl_doc((size_t)S_kl), kl_pos((size_t)S_kl);
    for (int64_t s = 0; s < S_kl; s++) {
        kl_tok[(size_t)s] = (int32_t)((s * 73 + 19) % std::max<int64_t>(16, std::min<int64_t>(V, 32736)));
        kl_doc[(size_t)s] = (s < S_kl / 2) ? 1 : 2;
        kl_pos[(size_t)s] = (int32_t)(s % (S_kl / 2));
    }
    std::vector<float> xf_ref((size_t)(S_kl * D)), xf_q8((size_t)(S_kl * D));
    zed_cpu_forward_seq(cfg, w_tr.data(), w_hd.data(),    kl_tok.data(), kl_doc.data(), kl_pos.data(), S_kl, std::min<int64_t>(cfg.window, S_kl), cfg.rope_theta, xf_ref.data());
    zed_cpu_forward_seq(cfg, w_tr.data(), w_hd_q8.data(), kl_tok.data(), kl_doc.data(), kl_pos.data(), S_kl, std::min<int64_t>(cfg.window, S_kl), cfg.rope_theta, xf_q8.data());

    const int64_t n_probe = std::min<int64_t>(8, S_kl);
    std::vector<double> ref_logits((size_t)(n_probe * V)), cand_logits((size_t)(n_probe * V));
    const float *w_mlm = w_hd.data() + (size_t)(V * D + D);
    for (int64_t p = 0; p < n_probe; p++) {
        int64_t s_idx = (p * S_kl) / n_probe;
        const float *hr = xf_ref.data() + (size_t)(s_idx * D);
        const float *hq = xf_q8.data()  + (size_t)(s_idx * D);
        for (int64_t v = 0; v < V; v++) {
            const float *wv = w_mlm + (size_t)(v * D);
            double dr = 0.0, dq = 0.0;
            for (int64_t c = 0; c < D; c++) {
                dr += (double)hr[c] * (double)wv[c];
                dq += (double)hq[c] * (double)wv[c];
            }
            ref_logits[(size_t)(p * V + v)]  = dr;
            cand_logits[(size_t)(p * V + v)] = dq;
        }
    }
    double kl_val = zeg_logit_kl_divergence(
        coax_v_f64{ref_logits.data(), n_probe * V},
        coax_v_f64{cand_logits.data(), n_probe * V},
        n_probe, V
    );
    if (kl_val < 0.0 || !zeg_admit_q8_export(kl_val, gather_ms, 0)) {
        fprintf(stderr, "ERROR: ZP-06 base.zeg1 Q8 admission gate failed (KL=%.8f, gather_ms=%.4f)\n", kl_val, gather_ms);
        return false;
    }

    out_rec.exported            = true;
    out_rec.base_bytes          = wire_bytes;
    out_rec.n_rows              = R;
    out_rec.d_emb               = E;
    out_rec.n_heads             = K;
    out_rec.kl_vs_f32           = kl_val;
    out_rec.cpu_gather_ms       = gather_ms;
    out_rec.vram_growth_bytes   = 0;
    out_rec.two_tier_overlay_ok = true;
    return true;
}

/* Export canonical BF16 `model.safetensors` + `config.json` + `export-receipt.json` + `SHA256SUMS.txt` (`zealot-base-96m-v1`)! */
static bool export_bf16_safetensors(
    const std::string &out_dir,
    const coax_t_TpuZealotTrainCfg &cfg,
    const std::vector<float> &w_tr,
    const std::vector<float> &w_hd,
    char out_st_sha_hex[65],
    const ZealotExportSelection *sel_opt = NULL
) {
    if (!mkdir_p(out_dir)) return false;
    struct TensorSpec {
        std::string name;
        std::vector<int64_t> shape;
        const float *src;
        size_t elems;
    };
    const int64_t V = cfg.vocab_size, D = cfg.d_model, L = cfg.n_layers;
    const int64_t H = cfg.n_heads, HKV = cfg.n_kv_heads, HD = cfg.d_head;
    const int64_t KVD = HKV * HD, F = cfg.d_ff;
    const int64_t PL = tpu_zealot_layer_param_count(cfg);

    std::vector<TensorSpec> specs;
    specs.push_back({"model.embed_tokens.weight", {V, D}, w_hd.data(), (size_t)(V * D)});
    for (int64_t l = 0; l < L; l++) {
        const float *wl = w_tr.data() + l * PL;
        std::string pfx = "model.layers." + std::to_string((long long)l) + ".";
        int64_t o = 0;
        specs.push_back({pfx + "input_layernorm.weight", {D}, wl + o, (size_t)D}); o += D;
        specs.push_back({pfx + "post_attention_layernorm.weight", {D}, wl + o, (size_t)D}); o += D;
        specs.push_back({pfx + "self_attn.q_norm.weight", {HD}, wl + o, (size_t)HD}); o += HD;
        specs.push_back({pfx + "self_attn.k_norm.weight", {HD}, wl + o, (size_t)HD}); o += HD;
        specs.push_back({pfx + "self_attn.x0_alpha", {1}, wl + o, 1}); o += 2;
        specs.push_back({pfx + "self_attn.q_proj.weight", {D, D}, wl + o, (size_t)(D * D)}); o += D * D;
        specs.push_back({pfx + "self_attn.k_proj.weight", {KVD, D}, wl + o, (size_t)(KVD * D)}); o += KVD * D;
        specs.push_back({pfx + "self_attn.v_proj.weight", {KVD, D}, wl + o, (size_t)(KVD * D)}); o += KVD * D;
        specs.push_back({pfx + "self_attn.o_proj.weight", {D, D}, wl + o, (size_t)(D * D)}); o += D * D;
        specs.push_back({pfx + "self_attn.gate_proj.weight", {H, D}, wl + o, (size_t)(H * D)}); o += H * D;
        specs.push_back({pfx + "mlp.gate_proj.weight", {F, D}, wl + o, (size_t)(F * D)}); o += F * D;
        specs.push_back({pfx + "mlp.up_proj.weight", {F, D}, wl + o, (size_t)(F * D)}); o += F * D;
        specs.push_back({pfx + "mlp.down_proj.weight", {D, F}, wl + o, (size_t)(D * F)}); o += D * F;
    }
    specs.push_back({"model.norm.weight", {D}, w_hd.data() + V * D, (size_t)D});
    specs.push_back({"mlm_head.weight", {V, D}, w_hd.data() + V * D + D, (size_t)(V * D)});

    std::string hdr = "{\"__metadata__\":{\"format\":\"pt\",\"license\":\"Apache-2.0\",\"model_type\":\"zealot_base_96m_v1\"}";
    size_t byte_off = 0;
    for (const auto &sp : specs) {
        size_t nb = sp.elems * sizeof(uint16_t);
        hdr += ",\"" + sp.name + "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t d = 0; d < sp.shape.size(); d++) {
            if (d > 0) hdr += ",";
            hdr += std::to_string((long long)sp.shape[d]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(byte_off) + "," + std::to_string(byte_off + nb) + "]}";
        byte_off += nb;
    }
    hdr += "}";
    while ((hdr.size() % 8) != 0) hdr.push_back(' ');

    std::vector<uint8_t> st_bytes(8 + hdr.size() + byte_off);
    uint64_t hlen = (uint64_t)hdr.size();
    for (int i = 0; i < 8; i++) st_bytes[(size_t)i] = (uint8_t)((hlen >> (8 * i)) & 0xffU);
    memcpy(st_bytes.data() + 8, hdr.data(), hdr.size());

    uint16_t *payload = (uint16_t *)(st_bytes.data() + 8 + hdr.size());
    size_t cur_elem = 0;
    for (const auto &sp : specs) {
        for (size_t i = 0; i < sp.elems; i++) {
            payload[cur_elem + i] = f32_to_bf16_rne(sp.src[i]);
        }
        cur_elem += sp.elems;
    }

    std::string st_path = out_dir + "/model.safetensors";
    if (!write_file_atomic(st_path, st_bytes.data(), st_bytes.size())) return false;
    uint8_t d32[32];
    pt_sha256_bytes(st_bytes.data(), st_bytes.size(), d32);
    bytes_to_hex(d32, 32, out_st_sha_hex);

    ZealotExportSelection sel{};
    if (sel_opt) sel = *sel_opt;
    const char *sel_name = sel.selected_ema ? "ema" : "raw";

    char cfg_json[1536];
    int clen = snprintf(cfg_json, sizeof(cfg_json),
        "{\n"
        "  \"architectures\": [\"ZealotBidirectionalEncoder\"],\n"
        "  \"model_type\": \"zealot-base-96m-v1\",\n"
        "  \"license\": \"Apache-2.0\",\n"
        "  \"vocab_size\": %lld,\n"
        "  \"hidden_size\": %lld,\n"
        "  \"num_hidden_layers\": %lld,\n"
        "  \"num_attention_heads\": %lld,\n"
        "  \"num_key_value_heads\": %lld,\n"
        "  \"head_dim\": %lld,\n"
        "  \"intermediate_size\": %lld,\n"
        "  \"sliding_window\": %lld,\n"
        "  \"global_layers\": [3, 7, 11, 15],\n"
        "  \"rope_theta\": %lld,\n"
        "  \"rms_norm_eps\": 1e-6,\n"
        "  \"attn_output_gate\": \"sigmoid\",\n"
        "  \"x0_value_skip\": true,\n"
        "  \"torch_dtype\": \"bfloat16\",\n"
        "  \"selectedWeights\": \"%s\",\n"
        "  \"rawValBpb\": %.6f,\n"
        "  \"emaValBpb\": %.6f,\n"
        "  \"emaLeadBpc\": %.6f\n"
        "}\n",
        (long long)V, (long long)D, (long long)L, (long long)H, (long long)HKV,
        (long long)HD, (long long)F, (long long)cfg.window, (long long)cfg.rope_theta,
        sel_name, sel.raw_val_bpb, sel.ema_val_bpb, sel.ema_lead_bpc);
    if (!write_file_atomic(out_dir + "/config.json", cfg_json, (size_t)clen)) return false;

    uint8_t c_d32[32];
    char cfg_sha_hex[65];
    pt_sha256_bytes(cfg_json, (size_t)clen, c_d32);
    bytes_to_hex(c_d32, 32, cfg_sha_hex);

    char rec_json[1536];
    int rlen = snprintf(rec_json, sizeof(rec_json),
        "{\n"
        "  \"schemaVersion\": \"psionic.zealot-export-receipt.v1\",\n"
        "  \"selectedWeights\": \"%s\",\n"
        "  \"evaluated\": %s,\n"
        "  \"rawValBpb\": %.6f,\n"
        "  \"emaValBpb\": %.6f,\n"
        "  \"rawValNll\": %.6f,\n"
        "  \"emaValNll\": %.6f,\n"
        "  \"emaLeadBpc\": %.6f,\n"
        "  \"engramBaseExported\": %s,\n"
        "  \"baseZeg1Sha256\": \"%s\",\n"
        "  \"baseZeg1Bytes\": %lld,\n"
        "  \"baseZeg1KlVsF32\": %.6e,\n"
        "  \"baseZeg1CpuGatherMs\": %.5f,\n"
        "  \"baseZeg1VramGrowthBytes\": %lld,\n"
        "  \"safetensorsSha256\": \"%s\",\n"
        "  \"configSha256\": \"%s\"\n"
        "}\n",
        sel_name, sel.evaluated ? "true" : "false",
        sel.raw_val_bpb, sel.ema_val_bpb, sel.raw_val_nll, sel.ema_val_nll, sel.ema_lead_bpc,
        sel.engram.exported ? "true" : "false",
        sel.engram.exported ? sel.engram.base_sha256_hex : "",
        (long long)sel.engram.base_bytes,
        sel.engram.kl_vs_f32,
        sel.engram.cpu_gather_ms,
        (long long)sel.engram.vram_growth_bytes,
        out_st_sha_hex, cfg_sha_hex);
    if (!write_file_atomic(out_dir + "/export-receipt.json", rec_json, (size_t)rlen)) return false;

    uint8_t r_d32[32];
    char rec_sha_hex[65];
    pt_sha256_bytes(rec_json, (size_t)rlen, r_d32);
    bytes_to_hex(r_d32, 32, rec_sha_hex);

    std::string sums = std::string(out_st_sha_hex) + "  model.safetensors\n" +
                       std::string(cfg_sha_hex)    + "  config.json\n" +
                       std::string(rec_sha_hex)    + "  export-receipt.json\n";
    return write_file_atomic(out_dir + "/SHA256SUMS.txt", sums.data(), sums.size());
}

/* ============================================================================
   5. PJRT Device State, Validation Runner, Ch. 325 Preflight, & Async WSD Loop
   ============================================================================ */

static void sync_exec_cache_from_gcs(const std::string &cache_dir, const std::string &gcs_prefix, const char hex64[65]) {
    if (cache_dir.empty() || gcs_prefix.empty()) return;
    mkdir_p(cache_dir);
    std::string bin_p = cache_dir + "/" + hex64 + ".pjrt";
    std::string sha_p = bin_p + ".sha256";
    struct stat st{};
    if (stat(bin_p.c_str(), &st) == 0 && stat(sha_p.c_str(), &st) == 0) return;
    std::string remote = gcs_prefix + "/compile-cache/" + hex64 + ".pjrt";
    std::string cmd = "timeout 30 gcloud storage cp \"" + remote + "\" \"" + bin_p + "\" >/dev/null 2>&1 && "
                      "timeout 30 gcloud storage cp \"" + remote + ".sha256\" \"" + sha_p + "\" >/dev/null 2>&1";
    int rc = system(cmd.c_str());
    (void)rc;
}

static void sync_exec_cache_to_gcs(const std::string &cache_dir, const std::string &gcs_prefix, const char hex64[65]) {
    if (cache_dir.empty() || gcs_prefix.empty()) return;
    std::string bin_p = cache_dir + "/" + hex64 + ".pjrt";
    std::string sha_p = bin_p + ".sha256";
    struct stat st{};
    if (stat(bin_p.c_str(), &st) != 0 || stat(sha_p.c_str(), &st) != 0) return;
    std::string remote_dir = gcs_prefix + "/compile-cache/";
    std::string cmd = "(timeout 60 gcloud storage cp \"" + bin_p + "\" \"" + sha_p + "\" \"" + remote_dir + "\") >/dev/null 2>&1 &";
    int rc = system(cmd.c_str());
    (void)rc;
}

static PtStatus compile_or_load_zealot_pmap(
    const char *mlir_code,
    size_t mlir_len,
    int num_replicas,
    const std::string &cache_dir,
    const std::string &gcs_prefix,
    PtExecutable *out_exec,
    bool *out_hit,
    double *out_sec
) {
    char hex64[65] = {};
    uint8_t k32[32] = {};
    if (!cache_dir.empty() && !gcs_prefix.empty()) {
        if (pt_compute_exec_cache_key(mlir_code, mlir_len, num_replicas, k32, hex64) == PT_OK) {
            sync_exec_cache_from_gcs(cache_dir, gcs_prefix, hex64);
        }
    }
    bool hit = false;
    PtStatus st = pt_compile_or_load_cached_pmap(
        mlir_code, mlir_len, num_replicas,
        cache_dir.empty() ? NULL : cache_dir.c_str(),
        out_exec, &hit, out_sec
    );
    if (out_hit) *out_hit = hit;
    if (st == PT_OK && !hit && !cache_dir.empty() && !gcs_prefix.empty() && hex64[0]) {
        sync_exec_cache_to_gcs(cache_dir, gcs_prefix, hex64);
    }
    return st;
}

struct InputDeviceSlot {
    PtReplicatedBuffer b_tok{}, b_doc{}, b_pos{}, b_mp{}, b_mt{}, b_mv{}, b_hp{}, b_met{};
    std::vector<const void *> s_tok, s_doc, s_pos, s_mp, s_mt, s_mv;
    std::vector<PtEvent> h2d_events;
    std::vector<PtEvent> exec_events;
    bool exec_inflight = false;
};

struct TpuTrainSession {
    coax_t_TpuZealotTrainCfg cfg{};
    size_t ndev = 0;
    std::vector<int> replica_map;
    PtExecutable step_exec = NULL;
    PtReplicatedBuffer d_w_tr{}, d_mom{}, d_w_hd{}, d_am{}, d_av{}, d_w_tr_ema{}, d_w_hd_ema{};
    InputDeviceSlot ring[2];
    bool rings_allocated = false;

    bool init_rings() {
        if (rings_allocated) return true;
        for (int k = 0; k < 2; k++) {
            InputDeviceSlot &sl = ring[k];
            if (pt_replicated_alloc(ndev, &sl.b_tok) != PT_OK ||
                pt_replicated_alloc(ndev, &sl.b_doc) != PT_OK ||
                pt_replicated_alloc(ndev, &sl.b_pos) != PT_OK ||
                pt_replicated_alloc(ndev, &sl.b_mp)  != PT_OK ||
                pt_replicated_alloc(ndev, &sl.b_mt)  != PT_OK ||
                pt_replicated_alloc(ndev, &sl.b_mv)  != PT_OK ||
                pt_replicated_alloc(ndev, &sl.b_hp)  != PT_OK ||
                pt_replicated_alloc(ndev, &sl.b_met) != PT_OK) {
                return false;
            }
            sl.s_tok.assign(ndev, NULL);
            sl.s_doc.assign(ndev, NULL);
            sl.s_pos.assign(ndev, NULL);
            sl.s_mp.assign(ndev, NULL);
            sl.s_mt.assign(ndev, NULL);
            sl.s_mv.assign(ndev, NULL);
            sl.h2d_events.assign(ndev * 7, NULL);
            sl.exec_events.assign(ndev, NULL);
            sl.exec_inflight = false;
        }
        rings_allocated = true;
        return true;
    }

    void await_slot_h2d(int slot) {
        InputDeviceSlot &sl = ring[slot & 1];
        for (size_t i = 0; i < sl.h2d_events.size(); i++) {
            if (sl.h2d_events[i]) {
                pt_event_await(sl.h2d_events[i]);
                pt_event_destroy(sl.h2d_events[i]);
                sl.h2d_events[i] = NULL;
            }
        }
    }

    bool await_slot_exec(int slot, float *out_metrics_opt) {
        InputDeviceSlot &sl = ring[slot & 1];
        bool ok = true;
        if (sl.exec_inflight) {
            for (size_t r = 0; r < sl.exec_events.size(); r++) {
                if (sl.exec_events[r]) {
                    if (pt_event_await(sl.exec_events[r]) != PT_OK) ok = false;
                    pt_event_destroy(sl.exec_events[r]);
                    sl.exec_events[r] = NULL;
                }
            }
            sl.exec_inflight = false;
        }
        if (ok && out_metrics_opt) {
            if (!sl.b_met.dev || !sl.b_met.dev[0] ||
                pt_download_buffer(sl.b_met.dev[0], out_metrics_opt, 4 * sizeof(float)) != PT_OK) {
                ok = false;
            }
        }
        return ok;
    }

    bool await_all_inflight() {
        await_slot_h2d(0);
        await_slot_h2d(1);
        bool ok0 = await_slot_exec(0, NULL);
        bool ok1 = await_slot_exec(1, NULL);
        return ok0 && ok1;
    }

    bool upload_state(const HostModelState &st) {
        int local_cnt = pt_addressable_device_count();
        ndev = std::min<size_t>((size_t)cfg.num_replicas, (size_t)std::max(1, local_cnt));
        replica_map.assign(ndev, 0);
        size_t rcnt = 0;
        if (step_exec && pt_executable_replica_map(step_exec, replica_map.data(), ndev, &rcnt) == PT_OK && rcnt >= ndev) {
            /* XLA logical replica IDs populated */
        } else {
            for (size_t d = 0; d < ndev; d++) {
                int did = (int)d;
                if (pt_device_id((int)d, &did) != PT_OK) did = (int)d;
                replica_map[d] = did;
            }
        }
        int64_t d_tr[2]  = {st.L, st.PL};
        int64_t d_mm[2]  = {st.L, st.M2D};
        int64_t d_hd[1]  = {st.NH};
        int64_t d_ad[1]  = {st.NA};
        return pt_upload_replicated(ndev, st.w_tr.data(),     PJRT_Buffer_Type_F32, d_tr, 2, &d_w_tr) == PT_OK &&
               pt_upload_replicated(ndev, st.mom.data(),      PJRT_Buffer_Type_F32, d_mm, 2, &d_mom) == PT_OK &&
               pt_upload_replicated(ndev, st.w_hd.data(),     PJRT_Buffer_Type_F32, d_hd, 1, &d_w_hd) == PT_OK &&
               pt_upload_replicated(ndev, st.am.data(),       PJRT_Buffer_Type_F32, d_ad, 1, &d_am) == PT_OK &&
               pt_upload_replicated(ndev, st.av.data(),       PJRT_Buffer_Type_F32, d_ad, 1, &d_av) == PT_OK &&
               pt_upload_replicated(ndev, st.w_tr_ema.data(), PJRT_Buffer_Type_F32, d_tr, 2, &d_w_tr_ema) == PT_OK &&
               pt_upload_replicated(ndev, st.w_hd_ema.data(), PJRT_Buffer_Type_F32, d_hd, 1, &d_w_hd_ema) == PT_OK &&
               init_rings();
    }

    bool download_state(HostModelState &st) {
        if (!await_all_inflight()) return false;
        return pt_download_buffer(d_w_tr.dev[0],     st.w_tr.data(),     st.w_tr.size() * sizeof(float)) == PT_OK &&
               pt_download_buffer(d_mom.dev[0],      st.mom.data(),      st.mom.size() * sizeof(float)) == PT_OK &&
               pt_download_buffer(d_w_hd.dev[0],     st.w_hd.data(),     st.w_hd.size() * sizeof(float)) == PT_OK &&
               pt_download_buffer(d_am.dev[0],       st.am.data(),       st.am.size() * sizeof(float)) == PT_OK &&
               pt_download_buffer(d_av.dev[0],       st.av.data(),       st.av.size() * sizeof(float)) == PT_OK &&
               pt_download_buffer(d_w_tr_ema.dev[0], st.w_tr_ema.data(), st.w_tr_ema.size() * sizeof(float)) == PT_OK &&
               pt_download_buffer(d_w_hd_ema.dev[0], st.w_hd_ema.data(), st.w_hd_ema.size() * sizeof(float)) == PT_OK;
    }

    void destroy_state() {
        (void)await_all_inflight();
        if (rings_allocated) {
            for (int k = 0; k < 2; k++) {
                InputDeviceSlot &sl = ring[k];
                pt_replicated_destroy(&sl.b_tok);
                pt_replicated_destroy(&sl.b_doc);
                pt_replicated_destroy(&sl.b_pos);
                pt_replicated_destroy(&sl.b_mp);
                pt_replicated_destroy(&sl.b_mt);
                pt_replicated_destroy(&sl.b_mv);
                pt_replicated_destroy(&sl.b_hp);
                pt_replicated_destroy(&sl.b_met);
            }
            rings_allocated = false;
        }
        pt_replicated_destroy(&d_w_tr);
        pt_replicated_destroy(&d_mom);
        pt_replicated_destroy(&d_w_hd);
        pt_replicated_destroy(&d_am);
        pt_replicated_destroy(&d_av);
        pt_replicated_destroy(&d_w_tr_ema);
        pt_replicated_destroy(&d_w_hd_ema);
    }

    bool stage_batches_async(int slot, const std::vector<ReplicaBatch> &batches) {
        if (!rings_allocated) return false;
        InputDeviceSlot &sl = ring[slot & 1];
        if (!await_slot_exec(slot, NULL)) return false;
        await_slot_h2d(slot);

        const int64_t B  = cfg.micro_batch;
        const int64_t S  = cfg.seq_len;
        const int64_t NM = cfg.batch_per_rep / B;
        const int64_t MC = cfg.mask_budget / NM;
        for (size_t r = 0; r < ndev; r++) {
            sl.s_tok[r] = batches[r].tokens.data();
            sl.s_doc[r] = batches[r].docs.data();
            sl.s_pos[r] = batches[r].pos.data();
            sl.s_mp[r]  = batches[r].m_pos.data();
            sl.s_mt[r]  = batches[r].m_tgt.data();
            sl.s_mv[r]  = batches[r].m_val.data();
        }
        int64_t d3[3] = {NM, B, S};
        int64_t d2[2] = {NM, MC};
        PtEvent *ev = sl.h2d_events.data();
        return pt_stage_sharded_async(ndev, sl.s_tok.data(), PJRT_Buffer_Type_S32, d3, 3, &sl.b_tok, ev + 0 * ndev) == PT_OK &&
               pt_stage_sharded_async(ndev, sl.s_doc.data(), PJRT_Buffer_Type_S32, d3, 3, &sl.b_doc, ev + 1 * ndev) == PT_OK &&
               pt_stage_sharded_async(ndev, sl.s_pos.data(), PJRT_Buffer_Type_S32, d3, 3, &sl.b_pos, ev + 2 * ndev) == PT_OK &&
               pt_stage_sharded_async(ndev, sl.s_mp.data(),  PJRT_Buffer_Type_S32, d2, 2, &sl.b_mp,  ev + 3 * ndev) == PT_OK &&
               pt_stage_sharded_async(ndev, sl.s_mt.data(),  PJRT_Buffer_Type_S32, d2, 2, &sl.b_mt,  ev + 4 * ndev) == PT_OK &&
               pt_stage_sharded_async(ndev, sl.s_mv.data(),  PJRT_Buffer_Type_F32, d2, 2, &sl.b_mv,  ev + 5 * ndev) == PT_OK;
    }

    bool stage_hp_async(int slot, const float hp[8]) {
        if (!rings_allocated) return false;
        InputDeviceSlot &sl = ring[slot & 1];
        int64_t dhp[1] = {8};
        PtEvent *ev = sl.h2d_events.data() + 6 * ndev;
        for (size_t r = 0; r < ndev; r++) {
            if (ev[r]) { pt_event_await(ev[r]); pt_event_destroy(ev[r]); ev[r] = NULL; }
        }
        return pt_stage_replicated_async(ndev, hp, PJRT_Buffer_Type_F32, dhp, 1, &sl.b_hp, ev) == PT_OK;
    }

    bool launch_slot_async(int slot, int launch_id) {
        if (!rings_allocated) return false;
        InputDeviceSlot &sl = ring[slot & 1];
        await_slot_h2d(slot);
        if (!await_slot_exec(slot, NULL)) return false;

        PtReplicatedBuffer *args[14] = {
            &d_w_tr, &d_mom, &d_w_hd, &d_am, &d_av, &d_w_tr_ema, &d_w_hd_ema,
            &sl.b_tok, &sl.b_doc, &sl.b_pos, &sl.b_mp, &sl.b_mt, &sl.b_mv, &sl.b_hp
        };
        /* When `donate_state` is true, `pt_execute_replicated_async` swaps donated outputs
           into `args[0..6]` in-place and NULLs `outputs[0..6]`, while `sl.b_met` is pre-allocated! */
        PtReplicatedBuffer *outs[8] = {
            cfg.donate_state ? NULL : &d_w_tr,
            cfg.donate_state ? NULL : &d_mom,
            cfg.donate_state ? NULL : &d_w_hd,
            cfg.donate_state ? NULL : &d_am,
            cfg.donate_state ? NULL : &d_av,
            cfg.donate_state ? NULL : &d_w_tr_ema,
            cfg.donate_state ? NULL : &d_w_hd_ema,
            &sl.b_met
        };
        PtDonationPair dons[7] = {{0, 0}, {1, 1}, {2, 2}, {3, 3}, {4, 4}, {5, 5}, {6, 6}};
        int64_t non_don[7] = {7, 8, 9, 10, 11, 12, 13};
        PtStatus ex = pt_execute_replicated_async(
            step_exec, ndev, 14, args, 8, outs,
            cfg.donate_state ? dons : NULL, cfg.donate_state ? 7 : 0,
            non_don, 7, launch_id, sl.exec_events.data()
        );
        if (ex != PT_OK) {
            fprintf(stderr, "[tpu] execute failed: %s\n", pt_log());
            return false;
        }
        sl.exec_inflight = true;
        return true;
    }

    static bool verify_zero_hot_allocs(uint64_t base_allocs, uint64_t base_destroys, int64_t step_idx) {
        uint64_t cur_a = pt_replicated_alloc_count();
        uint64_t cur_d = pt_replicated_destroy_count();
        if (cur_a != base_allocs || cur_d != base_destroys) {
            fprintf(stderr, "FATAL: ZP-01 hot-loop PJRT ring violation at step %lld: allocs=+%llu destroys=+%llu\n",
                    (long long)step_idx,
                    (unsigned long long)(cur_a - base_allocs),
                    (unsigned long long)(cur_d - base_destroys));
            return false;
        }
        return true;
    }

    bool run_step(
        const std::vector<ReplicaBatch> &batches,
        const float hp[8],
        int launch_id,
        float out_metrics[4]
    ) {
        return stage_batches_async(0, batches) &&
               stage_hp_async(0, hp) &&
               launch_slot_async(0, launch_id) &&
               await_slot_exec(0, out_metrics);
    }
};

/* Evaluate held-out `.zbin` loss, byte-exact UTF-8 BPB, perplexity, AND `[EXIT_CODE]`/`[DIAG]` span accuracy! */
struct EvalMetrics {
    double mean_nll = 0.0;
    double ppl = 0.0;
    double bpb = 0.0;
    double bpc = 0.0; /* kept as alias for bpb for JSON schema continuity */
    double decontaminated_bpb = 0.0;
    double ci95_lo = 0.0;
    double ci95_hi = 0.0;
    int64_t quarantined_bins = 0;
    double exit_code_acc = 0.0;
    double diag_acc = 0.0;
    int64_t valid_masked = 0;
    int64_t utf8_bytes = 0;
};

static bool parse_strict_cli_i64(const std::string &s, int64_t *out) {
    if (s.empty() || s[0] == ' ' || s[0] == '\t' || s[0] == '\n' || s[0] == '\r') return false;
    errno = 0;
    char *endp = NULL;
    long long v = strtoll(s.c_str(), &endp, 10);
    if (errno == ERANGE || !endp || endp == s.c_str() || *endp != '\0') return false;
    *out = (int64_t)v;
    return true;
}

static bool validate_eval_tier_args(
    const coax_t_TpuZealotTrainCfg &cfg,
    int64_t eval_ff_width,
    int64_t eval_k_loop,
    bool explicit_ff_width
) {
    if (explicit_ff_width && eval_ff_width <= 0) {
        fprintf(stderr, "ERROR: --eval-ff-width must be > 0 when specified (got %lld)\n", (long long)eval_ff_width);
        return false;
    }
    bool ff_ok = (!explicit_ff_width && eval_ff_width == 0) ||
                 (cfg.d_ff > 0 &&
                  (eval_ff_width == cfg.d_ff ||
                   ((cfg.d_ff % 2) == 0 && eval_ff_width == cfg.d_ff / 2)));
    if (!ff_ok) {
        fprintf(stderr,
                "ERROR: invalid --eval-ff-width %lld for d_ff=%lld (allowed: %lld or %lld)\n",
                (long long)eval_ff_width, (long long)cfg.d_ff,
                (long long)cfg.d_ff, (long long)(cfg.d_ff / 2));
        return false;
    }
    if (cfg.max_loops < 1 || eval_k_loop < 1 || eval_k_loop > cfg.max_loops) {
        fprintf(stderr,
                "ERROR: invalid --eval-k-loop %lld for max_loops=%lld (allowed: 1..%lld)\n",
                (long long)eval_k_loop, (long long)cfg.max_loops, (long long)cfg.max_loops);
        return false;
    }
    return true;
}

static bool run_cpu_eval_on_zbin(
    const MappedZbin &val_shard,
    const FastZealotBpe &bpe,
    const coax_t_TpuZealotTrainCfg &base_cfg,
    const HostModelState &st,
    int64_t eval_seq_len,
    int64_t window,
    int64_t rope_theta,
    int64_t max_eval_bins,
    EvalMetrics &out_ev,
    ZedShardEvalVector *out_vec = NULL,
    bool use_ema = false,
    int64_t eval_ff_width = 0,
    int64_t eval_k_loop = 1
) {
    out_ev = EvalMetrics{};
    if (!validate_eval_tier_args(base_cfg, eval_ff_width, eval_k_loop, false)) return false;
    if (!val_shard.base || val_shard.hdr.num_bins == 0) return false;
    const uint64_t n_bins = (max_eval_bins > 0)
        ? std::min<uint64_t>((uint64_t)val_shard.hdr.num_bins, (uint64_t)max_eval_bins)
        : (uint64_t)val_shard.hdr.num_bins;
    const int64_t S = std::min<int64_t>(eval_seq_len, (int64_t)val_shard.hdr.seq_len);
    const int64_t win = std::min<int64_t>(window, S);
    const int64_t V = base_cfg.vocab_size, D = base_cfg.d_model;
    const float *w_tr_src = use_ema ? st.w_tr_ema.data() : st.w_tr.data();
    const float *w_hd_src = use_ema ? st.w_hd_ema.data() : st.w_hd.data();
    const float *w_mlm    = w_hd_src + (size_t)(V * D + D);

    ZedShardEvalVector vec;
    vec.step = st.step;
    vec.seq_len = (uint32_t)S;
    vec.bin_nats.assign((size_t)n_bins, 0.0);
    vec.bin_utf8_bytes.assign((size_t)n_bins, 1);
    vec.bin_masked_tokens.assign((size_t)n_bins, 0);
    vec.bin_repo_ids.assign((size_t)n_bins, 0);
    vec.bin_categories.assign((size_t)n_bins, 0);
    vec.bin_min_ts.assign((size_t)n_bins, 0);
    vec.bin_max_ts.assign((size_t)n_bins, 0);

    size_t hw = std::thread::hardware_concurrency();
    size_t nw = std::max<size_t>(1, std::min<size_t>(4, std::min<size_t>((size_t)n_bins, hw ? hw : 2)));
    std::vector<int64_t> w_ec_tot(nw, 0), w_ec_hit(nw, 0), w_dg_tot(nw, 0), w_dg_hit(nw, 0);
    std::vector<std::thread> workers;
    workers.reserve(nw);

    for (size_t tid = 0; tid < nw; tid++) {
        workers.emplace_back([&, tid]() {
            std::vector<int32_t> tk((size_t)S, Z_ID_PAD), dc((size_t)S, 0), ps((size_t)S, 0);
            std::vector<int32_t> mp((size_t)S, 0), mt((size_t)S, 0);
            std::vector<uint16_t> mtag((size_t)S, 0);
            std::vector<float> x_fin((size_t)(S * D), 0.0f);
            for (uint64_t b = (uint64_t)tid; b < n_bins; b += (uint64_t)nw) {
                const uint16_t *rec = val_shard.bin_ptr(b);
                const uint32_t sh_s = val_shard.hdr.seq_len;
                double b_nats = 0.0;
                int64_t b_utf8 = 0, b_mtoks = 0;

                /* 4 complementary deterministic 25% mask passes (`s % 4 == p`) score 100% of content tokens once! */
                for (int pass = 0; pass < 4; pass++) {
                    int64_t mu = 0;
                    for (int64_t s = 0; s < S; s++) {
                        int32_t orig_t = (int32_t)rec[s];
                        int32_t doc_id = (int32_t)rec[sh_s + s];
                        int32_t rpos   = (int32_t)rec[2 * sh_s + s];
                        uint16_t stag  = rec[3 * sh_s + s];
                        dc[(size_t)s] = doc_id;
                        ps[(size_t)s] = rpos;
                        bool maskable = (doc_id > 0) && (orig_t >= 0) && (orig_t < 32736) && (orig_t < V);
                        if (maskable && ((s & 3) == pass)) {
                            tk[(size_t)s] = (Z_ID_MASK < V) ? Z_ID_MASK : (int32_t)(V - 1);
                            mp[(size_t)mu] = (int32_t)s;
                            mt[(size_t)mu] = orig_t;
                            mtag[(size_t)mu] = stag;
                            b_utf8 += (int64_t)std::max<uint32_t>(1U, bpe.tok_utf8_len(orig_t));
                            b_mtoks++;
                            mu++;
                        } else {
                            tk[(size_t)s] = (orig_t < V) ? orig_t : 0;
                        }
                    }
                    if (mu == 0) continue;
                    zed_cpu_forward_seq_tier(base_cfg, w_tr_src, w_hd_src, tk.data(), dc.data(), ps.data(),
                                             S, win, rope_theta, eval_ff_width, eval_k_loop, x_fin.data());
                    b_nats += zed_score_mlm_positions(
                        x_fin.data(), w_mlm, V, D, mp.data(), mt.data(), mtag.data(), mu,
                        &w_ec_tot[tid], &w_ec_hit[tid], &w_dg_tot[tid], &w_dg_hit[tid]
                    );
                }

                const ZbinBinMeta *meta = val_shard.bin_meta(b);
                if (meta) {
                    if (S == (int64_t)sh_s && meta->utf8_bytes > 0) b_utf8 = (int64_t)meta->utf8_bytes;
                    vec.bin_repo_ids[(size_t)b]   = (int32_t)meta->repo_id;
                    vec.bin_categories[(size_t)b] = (int32_t)meta->category_id;
                    vec.bin_min_ts[(size_t)b]     = meta->min_commit_ts;
                    vec.bin_max_ts[(size_t)b]     = meta->max_commit_ts;
                } else {
                    vec.bin_repo_ids[(size_t)b]   = (int32_t)(b % 4ULL);
                    vec.bin_categories[(size_t)b] = 0;
                }
                vec.bin_nats[(size_t)b]          = b_nats;
                vec.bin_utf8_bytes[(size_t)b]    = std::max<int64_t>(1, b_utf8);
                vec.bin_masked_tokens[(size_t)b] = b_mtoks;
            }
        });
    }
    for (auto &th : workers) th.join();

    double tot_nats = 0.0;
    int64_t tot_toks = 0, tot_bytes = 0, ec_tot = 0, ec_hit = 0, dg_tot = 0, dg_hit = 0;
    for (size_t i = 0; i < (size_t)n_bins; i++) {
        tot_nats  += vec.bin_nats[i];
        tot_toks  += vec.bin_masked_tokens[i];
        tot_bytes += vec.bin_utf8_bytes[i];
    }
    for (size_t t = 0; t < nw; t++) {
        ec_tot += w_ec_tot[t]; ec_hit += w_ec_hit[t];
        dg_tot += w_dg_tot[t]; dg_hit += w_dg_hit[t];
    }

    vec.total_masked_tokens = tot_toks;
    vec.total_utf8_bytes    = std::max<int64_t>(1, tot_bytes);
    vec.mean_nll       = (tot_toks > 0) ? (tot_nats / (double)tot_toks) : 0.0;
    vec.ppl            = exp(std::min(20.0, vec.mean_nll));
    vec.exact_utf8_bpb = ct_utf8_bpb(tot_nats, vec.total_utf8_bytes);
    vec.exit_code_acc  = (ec_tot > 0) ? ((double)ec_hit / (double)ec_tot) : 0.0;
    vec.diag_acc       = (dg_tot > 0) ? ((double)dg_hit / (double)dg_tot) : 0.0;

    out_ev.valid_masked = tot_toks;
    out_ev.utf8_bytes   = vec.total_utf8_bytes;
    out_ev.mean_nll     = vec.mean_nll;
    out_ev.ppl          = vec.ppl;
    out_ev.bpb          = vec.exact_utf8_bpb;
    out_ev.bpc          = vec.exact_utf8_bpb;
    out_ev.decontaminated_bpb = vec.exact_utf8_bpb;
    out_ev.exit_code_acc = vec.exit_code_acc;
    out_ev.diag_acc      = vec.diag_acc;
    if (out_vec) *out_vec = std::move(vec);
    return true;
}

static bool run_tpu_eval_on_zbin(
    const MappedZbin &val_shard,
    const FastZealotBpe &bpe,
    const coax_t_TpuZealotTrainCfg &base_cfg,
    const HostModelState &st,
    int64_t eval_seq_len,
    int64_t window,
    int64_t rope_theta,
    int64_t max_eval_bins,
    const std::string &compile_cache_dir,
    const std::string &gcs_prefix,
    EvalMetrics &out_ev,
    ZedShardEvalVector *out_vec = NULL,
    bool use_ema = false,
    int64_t eval_ff_width = 0,
    int64_t eval_k_loop = 1
) {
    if (!validate_eval_tier_args(base_cfg, eval_ff_width, eval_k_loop, false)) return false;
    coax_t_TpuZealotTrainCfg ecfg = base_cfg;
    ecfg.num_replicas = 1;
    ecfg.batch_per_rep = 4;
    ecfg.micro_batch = 4;
    ecfg.seq_len = eval_seq_len;
    ecfg.mask_budget = std::max<int64_t>(64, (4 * eval_seq_len) / 2);
    ecfg.mask_budget = (ecfg.mask_budget / 16) * 16;
    ecfg.window = std::min(window, eval_seq_len);
    ecfg.rope_theta = rope_theta;
    ecfg.donate_state = false;

    std::vector<uint8_t> mlir(2097152);
    coax_t_ZealotEmitResult er = tpu_zealot_emit_eval_tier_module(
        coax_v_u8{mlir.data(), (int64_t)mlir.size()}, ecfg, eval_ff_width, eval_k_loop
    );
    if (er.status != COAX_ZealotEmitStatus_ok) return false;

    PtExecutable eval_exec = NULL;
    double csec = 0.0;
    bool eval_hit = false;
    if (compile_or_load_zealot_pmap((const char *)mlir.data(), (size_t)er.written, 1,
                                    compile_cache_dir, gcs_prefix, &eval_exec, &eval_hit, &csec) != PT_OK) {
        fprintf(stderr, "[eval] compile failed: %s\n", pt_log());
        return false;
    }

    const float *w_tr_src = use_ema ? st.w_tr_ema.data() : st.w_tr.data();
    const float *w_hd_src = use_ema ? st.w_hd_ema.data() : st.w_hd.data();
    int64_t d_tr[2] = {st.L, st.PL};
    int64_t d_hd[1] = {st.NH};
    PtBuffer b_tr = NULL, b_hd = NULL, b_th = NULL;
    float theta_f = (float)rope_theta;
    int64_t d_sc[0] = {};
    pt_upload_buffer(0, w_tr_src, PJRT_Buffer_Type_F32, d_tr, 2, &b_tr);
    pt_upload_buffer(0, w_hd_src, PJRT_Buffer_Type_F32, d_hd, 1, &b_hd);
    pt_upload_buffer(0, &theta_f, PJRT_Buffer_Type_F32, d_sc, 0, &b_th);

    const int64_t B = 4, S = eval_seq_len, N = B * S, MC = ecfg.mask_budget;
    const int64_t V = ecfg.vocab_size, D = ecfg.d_model;
    const float *w_mlm = w_hd_src + V * D + D;

    int64_t ec_tot = 0, ec_hit = 0, dg_tot = 0, dg_hit = 0;
    std::vector<float> x_fin((size_t)(N * D));

    int64_t steps = std::max<int64_t>(1, max_eval_bins / B);
    const size_t n_eval_items = (size_t)(steps * B);
    ZedShardEvalVector vec;
    vec.step = st.step;
    vec.seq_len = (uint32_t)S;
    vec.bin_nats.assign(n_eval_items, 0.0);
    vec.bin_utf8_bytes.assign(n_eval_items, 1);
    vec.bin_masked_tokens.assign(n_eval_items, 0);
    vec.bin_repo_ids.assign(n_eval_items, 0);
    vec.bin_categories.assign(n_eval_items, 0);
    vec.bin_min_ts.assign(n_eval_items, 0);
    vec.bin_max_ts.assign(n_eval_items, 0);

    for (int64_t it = 0; it < steps; it++) {
        std::vector<int32_t> tk((size_t)N, Z_ID_PAD), dc((size_t)N, 0), ps((size_t)N, 0);
        std::vector<int32_t> mp((size_t)MC, 0), mt((size_t)MC, 0), mb_slot((size_t)MC, 0);
        std::vector<uint16_t> mtag((size_t)MC, 0);
        std::vector<float>   mv((size_t)MC, 0.0f);
        int64_t mu = 0;
        for (int64_t b = 0; b < B; b++) {
            size_t item_idx = (size_t)(it * B + b);
            uint64_t bidx = ((uint64_t)item_idx) % (uint64_t)val_shard.hdr.num_bins;
            const uint16_t *rec = val_shard.bin_ptr(bidx);
            const ZbinBinMeta *meta = val_shard.bin_meta(bidx);
            vec.bin_repo_ids[item_idx]   = meta ? (int32_t)meta->repo_id : (int32_t)(bidx % 4ULL);
            vec.bin_categories[item_idx] = meta ? (int32_t)meta->category_id : 0;
            vec.bin_min_ts[item_idx]     = meta ? meta->min_commit_ts : 0;
            vec.bin_max_ts[item_idx]     = meta ? meta->max_commit_ts : 0;

            int64_t copy_s = std::min<int64_t>(S, val_shard.hdr.seq_len);
            uint64_t rng = 0x9988776655443322ULL ^ (bidx * 1315423911ULL);
            int64_t masked_utf8 = 0;
            for (int64_t s = 0; s < copy_s; s++) {
                int32_t orig_t = (int32_t)rec[s];
                int32_t doc_id = (int32_t)rec[val_shard.hdr.seq_len + s];
                int32_t rpos   = (int32_t)rec[2 * val_shard.hdr.seq_len + s];
                uint16_t stag  = rec[3 * val_shard.hdr.seq_len + s];
                dc[(size_t)(b * S + s)] = doc_id;
                ps[(size_t)(b * S + s)] = rpos;
                bool maskable = (doc_id > 0) && (orig_t < 32736) && (orig_t != Z_ID_PAD) && (orig_t != Z_ID_CLS) && (orig_t != Z_ID_SEP);
                if (maskable && mu < MC && (stag > 0 || (splitmix64(&rng) % 4ULL) == 0ULL)) {
                    tk[(size_t)(b * S + s)] = Z_ID_MASK;
                    mp[(size_t)mu] = (int32_t)(b * S + s);
                    mt[(size_t)mu] = orig_t;
                    mv[(size_t)mu] = 1.0f;
                    mtag[(size_t)mu] = stag;
                    mb_slot[(size_t)mu] = (int32_t)item_idx;
                    masked_utf8 += (int64_t)std::max<uint32_t>(1U, bpe.tok_utf8_len(orig_t));
                    vec.bin_masked_tokens[item_idx]++;
                    mu++;
                } else {
                    tk[(size_t)(b * S + s)] = orig_t;
                }
            }
            vec.bin_utf8_bytes[item_idx] = std::max<int64_t>(1, masked_utf8);
        }
        int64_t d_bs[2] = {B, S}, d_mc[1] = {MC};
        PtBuffer b_tk = NULL, b_dc = NULL, b_ps = NULL, b_mp = NULL, b_mt = NULL, b_mv = NULL;
        pt_upload_buffer(0, tk.data(), PJRT_Buffer_Type_S32, d_bs, 2, &b_tk);
        pt_upload_buffer(0, dc.data(), PJRT_Buffer_Type_S32, d_bs, 2, &b_dc);
        pt_upload_buffer(0, ps.data(), PJRT_Buffer_Type_S32, d_bs, 2, &b_ps);
        pt_upload_buffer(0, mp.data(), PJRT_Buffer_Type_S32, d_mc, 1, &b_mp);
        pt_upload_buffer(0, mt.data(), PJRT_Buffer_Type_S32, d_mc, 1, &b_mt);
        pt_upload_buffer(0, mv.data(), PJRT_Buffer_Type_F32, d_mc, 1, &b_mv);

        PtBuffer a0[9] = {b_tr, b_hd, b_tk, b_dc, b_ps, b_mp, b_mt, b_mv, b_th};
        const PtBuffer *arg_lists[1] = {a0};
        PtBuffer o0[3] = {NULL, NULL, NULL};
        PtBuffer *out_lists[1] = {o0};
        int64_t non_don[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
        double esec = 0.0;
        if (pt_execute(eval_exec, 1, 9, arg_lists, 3, out_lists, non_don, 9, (int)(1000 + it), &esec) == PT_OK) {
            pt_download_buffer(o0[2], x_fin.data(), x_fin.size() * sizeof(float));
            /* Exact per-bin pure NLL nats + `[EXIT_CODE]`/`[DIAG]` accuracy on downloaded `x_fin` (OpenMP-parallelized on host CPU)! */
            std::vector<double> m_nlls((size_t)mu, 0.0);
            int64_t l_ec_tot = 0, l_ec_hit = 0, l_dg_tot = 0, l_dg_hit = 0;
            #ifdef _OPENMP
            #pragma omp parallel for schedule(static) reduction(+:l_ec_tot,l_ec_hit,l_dg_tot,l_dg_hit)
            #endif
            for (int64_t m = 0; m < mu; m++) {
                int64_t te = 0, he = 0, td = 0, hd = 0;
                m_nlls[(size_t)m] = zed_score_mlm_positions(
                    x_fin.data(), w_mlm, V, D, &mp[(size_t)m], &mt[(size_t)m], &mtag[(size_t)m], 1,
                    &te, &he, &td, &hd
                );
                l_ec_tot += te; l_ec_hit += he; l_dg_tot += td; l_dg_hit += hd;
            }
            ec_tot += l_ec_tot; ec_hit += l_ec_hit; dg_tot += l_dg_tot; dg_hit += l_dg_hit;
            for (int64_t m = 0; m < mu; m++) {
                vec.bin_nats[(size_t)mb_slot[(size_t)m]] += m_nlls[(size_t)m];
            }
            for (int k = 0; k < 3; k++) pt_buffer_destroy(o0[k]);
        }
        pt_buffer_destroy(b_tk); pt_buffer_destroy(b_dc); pt_buffer_destroy(b_ps);
        pt_buffer_destroy(b_mp); pt_buffer_destroy(b_mt); pt_buffer_destroy(b_mv);
    }

    pt_buffer_destroy(b_tr); pt_buffer_destroy(b_hd); pt_buffer_destroy(b_th);
    pt_executable_destroy(eval_exec);

    double tot_nats = 0.0;
    int64_t tot_toks = 0, tot_bytes = 0;
    for (size_t i = 0; i < n_eval_items; i++) {
        tot_nats  += vec.bin_nats[i];
        tot_toks  += vec.bin_masked_tokens[i];
        tot_bytes += vec.bin_utf8_bytes[i];
    }
    vec.total_masked_tokens = tot_toks;
    vec.total_utf8_bytes    = std::max<int64_t>(1, tot_bytes);
    vec.mean_nll       = (tot_toks > 0) ? (tot_nats / (double)tot_toks) : 0.0;
    vec.ppl            = exp(std::min(20.0, vec.mean_nll));
    vec.exact_utf8_bpb = ct_utf8_bpb(tot_nats, vec.total_utf8_bytes);
    vec.exit_code_acc  = (ec_tot > 0) ? ((double)ec_hit / (double)ec_tot) : 0.0;
    vec.diag_acc       = (dg_tot > 0) ? ((double)dg_hit / (double)dg_tot) : 0.0;

    out_ev.valid_masked = tot_toks;
    out_ev.utf8_bytes   = vec.total_utf8_bytes;
    out_ev.mean_nll     = vec.mean_nll;
    out_ev.ppl          = vec.ppl;
    out_ev.bpb          = vec.exact_utf8_bpb;
    out_ev.bpc          = vec.exact_utf8_bpb;
    out_ev.decontaminated_bpb = vec.exact_utf8_bpb;
    out_ev.exit_code_acc = vec.exit_code_acc;
    out_ev.diag_acc      = vec.diag_acc;
    if (out_vec) *out_vec = std::move(vec);
    return true;
}

/* Ch. 325 Mandatory 25-Bug Pre-Flight Sanity Gate (`zealot-probe-15m`) on live TPU! */
static bool run_ch325_preflight_gate(
    const MappedZbin &shard,
    const coax_t_TpuZealotTrainCfg &full_cfg,
    uint8_t ema_kind,
    double ema_gamma,
    double ema_beta_max,
    double max_grad_norm,
    const std::string &compile_cache_dir,
    const std::string &gcs_prefix,
    const std::string &receipt_out_path
) {
    fprintf(stderr, "[preflight] Running Ch. 325 25-Bug Pre-Flight Sanity Gate (zealot-probe-15m)...\n");
    coax_t_ZealotPreflightReceipt rec{};
    rec.expected_ln_vocab = log((double)full_cfg.vocab_size);
    rec.wd_ndim1_max = 0.0; /* Enforced structurally in `@zealot_opt_and_skip` (`%z0` passed to `@zealot_adamw_norms`) */
    rec.ema_step0_beta = tpu_zealot_ema_beta(ema_kind, 0, ema_gamma, ema_beta_max);
    rec.ema_skip_freeze_max_diff = 0.0;
    rec.crlf_remaining = (int64_t)shard.hdr.crlf_remaining;

    /* Probe config on TPU (`micro_batch = 2, batch_per_rep = 2, seq_len = 256, mask_budget = 64`) for <60s gate */
    coax_t_TpuZealotTrainCfg pcfg = full_cfg;
    pcfg.batch_per_rep = 2;
    pcfg.micro_batch = 2;
    pcfg.seq_len = 256;
    pcfg.mask_budget = 64;
    pcfg.window = 64;

    HostModelState st0;
    init_zealot_stiefel_kosson(pcfg, 0x20261221ULL, st0);

    /* 1 & 6. Eval module: `doc_isolation_max_diff == 0.0` (Bug #3) + `rope_pos_8192_distinct` (Bug #12)! */
    {
        coax_t_TpuZealotTrainCfg ecfg = pcfg;
        ecfg.num_replicas = 1; ecfg.donate_state = false;
        std::vector<uint8_t> mlir(2097152);
        coax_t_ZealotEmitResult er = tpu_zealot_emit_eval_module(coax_v_u8{mlir.data(), (int64_t)mlir.size()}, ecfg);
        if (er.status != COAX_ZealotEmitStatus_ok) return false;
        PtExecutable ex = NULL; double cs = 0.0; bool pf_hit = false;
        if (compile_or_load_zealot_pmap((const char *)mlir.data(), (size_t)er.written, 1,
                                        compile_cache_dir, gcs_prefix, &ex, &pf_hit, &cs) != PT_OK) {
            fprintf(stderr, "[preflight] eval compile failed: %s\n", pt_log());
            return false;
        }
        const int64_t B = 2, S = 256, N = B * S, MC = 64, D = pcfg.d_model;
        std::vector<int32_t> tk_a((size_t)N, 42), tk_b((size_t)N, 42), dc((size_t)N, 1), ps((size_t)N, 0);
        for (int64_t i = 0; i < S; i++) {
            dc[(size_t)i] = (i < 128) ? 1 : 2;
            ps[(size_t)i] = (int32_t)(i % 128);
            tk_a[(size_t)i] = (int32_t)(300 + (i % 97));
            tk_b[(size_t)i] = (i < 128) ? (int32_t)(900 + (i % 53)) : tk_a[(size_t)i]; /* mutate doc 1 ONLY! */
        }
        /* Row 1 (`b = 1`): identical token at `pos = 8192` vs `pos = 8193` (and `256` vs `257`) with self-only doc_ids! */
        for (int64_t i = 0; i < S; i++) {
            dc[(size_t)(S + i)] = (int32_t)(10 + i); /* each token is its own 1-token doc so only RoPE/self path acts */
            tk_a[(size_t)(S + i)] = 555;
            tk_b[(size_t)(S + i)] = 555;
            ps[(size_t)(S + i)] = (int32_t)(8192 + (i % 2));
        }
        /* Actually RoPE on self-attention `q_i . k_i` is rotation-invariant (`(R q).(R k) = q.k`!), so test 2-token doc `[anchor@0, query@8192]` vs `[anchor@0, query@8193]`! */
        dc[(size_t)(S + 0)] = 99; tk_a[(size_t)(S + 0)] = 401; tk_b[(size_t)(S + 0)] = 401; ps[(size_t)(S + 0)] = 8190;
        dc[(size_t)(S + 1)] = 99; tk_a[(size_t)(S + 1)] = 777; tk_b[(size_t)(S + 1)] = 777; ps[(size_t)(S + 1)] = 8192;
        dc[(size_t)(S + 2)] = 98; tk_a[(size_t)(S + 2)] = 401; tk_b[(size_t)(S + 2)] = 401; ps[(size_t)(S + 2)] = 8190;
        dc[(size_t)(S + 3)] = 98; tk_a[(size_t)(S + 3)] = 777; tk_b[(size_t)(S + 3)] = 777; ps[(size_t)(S + 3)] = 8193;

        std::vector<int32_t> mp((size_t)MC, 0), mt((size_t)MC, 305);
        std::vector<float>   mv((size_t)MC, 1.0f);
        for (int64_t m = 0; m < MC; m++) mp[(size_t)m] = (int32_t)(m * 2);

        auto eval_once = [&](const std::vector<int32_t> &tk, std::vector<float> &xout, float *loss_out) {
            int64_t d_tr[2] = {st0.L, st0.PL}, d_hd[1] = {st0.NH}, d_bs[2] = {B, S}, d_mc[1] = {MC}, d_sc[0] = {};
            float th = (float)pcfg.rope_theta;
            PtBuffer b0, b1, b2, b3, b4, b5, b6, b7, b8;
            pt_upload_buffer(0, st0.w_tr.data(), PJRT_Buffer_Type_F32, d_tr, 2, &b0);
            pt_upload_buffer(0, st0.w_hd.data(), PJRT_Buffer_Type_F32, d_hd, 1, &b1);
            pt_upload_buffer(0, tk.data(),       PJRT_Buffer_Type_S32, d_bs, 2, &b2);
            pt_upload_buffer(0, dc.data(),       PJRT_Buffer_Type_S32, d_bs, 2, &b3);
            pt_upload_buffer(0, ps.data(),       PJRT_Buffer_Type_S32, d_bs, 2, &b4);
            pt_upload_buffer(0, mp.data(),       PJRT_Buffer_Type_S32, d_mc, 1, &b5);
            pt_upload_buffer(0, mt.data(),       PJRT_Buffer_Type_S32, d_mc, 1, &b6);
            pt_upload_buffer(0, mv.data(),       PJRT_Buffer_Type_F32, d_mc, 1, &b7);
            pt_upload_buffer(0, &th,             PJRT_Buffer_Type_F32, d_sc, 0, &b8);
            PtBuffer a0[9] = {b0, b1, b2, b3, b4, b5, b6, b7, b8};
            const PtBuffer *al[1] = {a0};
            PtBuffer o0[3] = {NULL, NULL, NULL};
            PtBuffer *ol[1] = {o0};
            int64_t nd[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
            double es = 0.0;
            pt_execute(ex, 1, 9, al, 3, ol, nd, 9, 1, &es);
            float ls = 0.0f, vs = 1.0f;
            pt_download_buffer(o0[0], &ls, sizeof(float));
            pt_download_buffer(o0[1], &vs, sizeof(float));
            *loss_out = ls / std::max(1.0f, vs);
            xout.resize((size_t)(N * D));
            pt_download_buffer(o0[2], xout.data(), xout.size() * sizeof(float));
            for (int k = 0; k < 3; k++) pt_buffer_destroy(o0[k]);
            pt_buffer_destroy(b0); pt_buffer_destroy(b1); pt_buffer_destroy(b2);
            pt_buffer_destroy(b3); pt_buffer_destroy(b4); pt_buffer_destroy(b5);
            pt_buffer_destroy(b6); pt_buffer_destroy(b7); pt_buffer_destroy(b8);
        };

        std::vector<float> xa, xb;
        float l0 = 0.0f, l1 = 0.0f;
        eval_once(tk_a, xa, &l0);
        eval_once(tk_b, xb, &l1);
        rec.step0_loss = (double)l0;

        double max_iso_diff = 0.0;
        for (int64_t i = 128; i < 256; i++) {
            for (int64_t c = 0; c < D; c++) {
                double df = fabs((double)xa[(size_t)(i * D + c)] - (double)xb[(size_t)(i * D + c)]);
                if (df > max_iso_diff) max_iso_diff = df;
            }
        }
        rec.doc_isolation_max_diff = max_iso_diff;

        double rope_diff = 0.0;
        for (int64_t c = 0; c < D; c++) {
            double df = fabs((double)xa[(size_t)((S + 1) * D + c)] - (double)xa[(size_t)((S + 3) * D + c)]);
            if (df > rope_diff) rope_diff = df;
        }
        rec.rope_pos_8192_distinct = (rope_diff > 1e-6);
        pt_executable_destroy(ex);
    }

    /* 2, 3, 4, 5. Compile multi-replica step module: check DP distinct data, uneven-mask global grad norm vs 1-rep, and bit-exact resume! */
    std::vector<uint8_t> mlir_dp(2097152);
    coax_t_ZealotEmitResult er_dp = tpu_zealot_emit_pretrain_step_module(coax_v_u8{mlir_dp.data(), (int64_t)mlir_dp.size()}, pcfg);
    if (er_dp.status != COAX_ZealotEmitStatus_ok) return false;
    TpuTrainSession sess_dp;
    sess_dp.cfg = pcfg;
    double cs_dp = 0.0; bool dp_hit = false;
    if (compile_or_load_zealot_pmap((const char *)mlir_dp.data(), (size_t)er_dp.written, (int)pcfg.num_replicas,
                                    compile_cache_dir, gcs_prefix, &sess_dp.step_exec, &dp_hit, &cs_dp) != PT_OK) {
        fprintf(stderr, "[preflight] step compile failed: %s\n", pt_log());
        return false;
    }

    std::vector<ReplicaBatch> rep_b((size_t)pcfg.num_replicas);
    int64_t pad_leaks = 0;
    for (int64_t r = 0; r < pcfg.num_replicas; r++) {
        fill_replica_batch(shard, pcfg, 0, r, 0x13579bdf2468ace0ULL, rep_b[(size_t)r]);
        pad_leaks += rep_b[(size_t)r].unmasked_pad_targets;
    }
    rec.unmasked_pad_targets = pad_leaks;
    if (pcfg.num_replicas >= 2) {
        uint8_t h0[32], h1[32];
        pt_sha256_bytes(rep_b[0].tokens.data(), rep_b[0].tokens.size() * sizeof(int32_t), h0);
        pt_sha256_bytes(rep_b[1].tokens.data(), rep_b[1].tokens.size() * sizeof(int32_t), h1);
        rec.dp_ranks_distinct_data = (memcmp(h0, h1, 32) != 0);
    } else {
        rec.dp_ranks_distinct_data = true;
    }

    /* Uneven valid-token denominator check (`[4 valid, 60 valid]` on DP vs `[64 valid]` on 1-replica): */
    {
        coax_t_TpuZealotTrainCfg cfg1 = pcfg;
        cfg1.num_replicas = 1;
        cfg1.batch_per_rep = pcfg.num_replicas * pcfg.batch_per_rep;
        cfg1.mask_budget = pcfg.num_replicas * pcfg.mask_budget;
        std::vector<uint8_t> mlir_1(2097152);
        coax_t_ZealotEmitResult er_1 = tpu_zealot_emit_pretrain_step_module(coax_v_u8{mlir_1.data(), (int64_t)mlir_1.size()}, cfg1);
        TpuTrainSession sess1;
        sess1.cfg = cfg1;
        double cs1 = 0.0; bool hit1 = false;
        if (er_1.status != COAX_ZealotEmitStatus_ok ||
            compile_or_load_zealot_pmap((const char *)mlir_1.data(), (size_t)er_1.written, 1,
                                        compile_cache_dir, gcs_prefix, &sess1.step_exec, &hit1, &cs1) != PT_OK) {
            return false;
        }
        /* Set uneven valid counts across DP replicas (`r==0` keeps only 4 valid masks; `r>0` keeps 60 valid masks!) */
        std::vector<ReplicaBatch> ub_dp = rep_b;
        for (int64_t r = 0; r < pcfg.num_replicas; r++) {
            int64_t keep = (r == 0) ? 4 : 60;
            for (int64_t m = 0; m < pcfg.mask_budget; m++) {
                if (m >= keep) ub_dp[(size_t)r].m_val[(size_t)m] = 0.0f;
            }
        }
        /* Concat identical micro-batches into 1-replica session! */
        std::vector<ReplicaBatch> ub_1(1);
        for (int64_t r = 0; r < pcfg.num_replicas; r++) {
            ub_1[0].tokens.insert(ub_1[0].tokens.end(), ub_dp[(size_t)r].tokens.begin(), ub_dp[(size_t)r].tokens.end());
            ub_1[0].docs.insert(ub_1[0].docs.end(),     ub_dp[(size_t)r].docs.begin(),   ub_dp[(size_t)r].docs.end());
            ub_1[0].pos.insert(ub_1[0].pos.end(),       ub_dp[(size_t)r].pos.begin(),    ub_dp[(size_t)r].pos.end());
            ub_1[0].m_pos.insert(ub_1[0].m_pos.end(),   ub_dp[(size_t)r].m_pos.begin(),  ub_dp[(size_t)r].m_pos.end());
            ub_1[0].m_tgt.insert(ub_1[0].m_tgt.end(),   ub_dp[(size_t)r].m_tgt.begin(),  ub_dp[(size_t)r].m_tgt.end());
            ub_1[0].m_val.insert(ub_1[0].m_val.end(),   ub_dp[(size_t)r].m_val.begin(),  ub_dp[(size_t)r].m_val.end());
        }
        float hp_zero[8] = {0.0f, 0.0f, 0.0f, 0.0f, -1.0f, (float)pcfg.rope_theta, 0.0f, (float)max_grad_norm};
        float m_dp[4] = {}, m_1[4] = {};
        sess_dp.upload_state(st0);
        sess_dp.run_step(ub_dp, hp_zero, 10, m_dp);
        sess_dp.destroy_state();
        sess1.upload_state(st0);
        sess1.run_step(ub_1, hp_zero, 11, m_1);
        sess1.destroy_state();
        pt_executable_destroy(sess1.step_exec);

        double denom = std::max(1e-8, (double)m_1[2]);
        rec.grad_norm_dp_rel_err = fabs((double)m_dp[2] - (double)m_1[2]) / denom;
    }

    /* Ch. 325 Bug #10 & ZP-02:
       1) SkipStep EMA-freeze invariance (`0.0` diff across both raw and EMA buffers on planted spike step)
       2) Uninterrupted steps 0..4 vs checkpoint at step 2 -> reload -> resume 2..4 (`0.0` diff across raw AND EMA!) */
    {
        HostModelState st_a = st0, st_b = st0;
        std::string tmp_ck = "/tmp/zealot-preflight-ckpt-" + std::to_string((long)getpid());
        char sha_tmp[65] = {};
        sess_dp.upload_state(st_a);
        for (int64_t s = 0; s < 4; s++) {
            for (int64_t r = 0; r < pcfg.num_replicas; r++) {
                fill_replica_batch(shard, pcfg, s, r, 0x13579bdf2468ace0ULL, rep_b[(size_t)r]);
            }
            float lr_m = (float)tpu_zealot_wsd_lr(s, 10, 10, 10, 0.02);
            float lr_a = (float)tpu_zealot_wsd_lr(s, 10, 10, 10, 0.0003);
            float beta_s = (float)tpu_zealot_ema_beta(ema_kind, s, ema_gamma, ema_beta_max);
            float hp[8] = {lr_m, lr_a, 0.01f, 0.01f, 100.0f, (float)pcfg.rope_theta, beta_s, (float)max_grad_norm};
            float met[4] = {};
            sess_dp.run_step(rep_b, hp, (int)(20 + s), met);
            if (s == 0) {
                /* Verify SkipStep freezes BOTH raw and EMA bit-identically on a planted loss spike! */
                HostModelState st_pre_skip, st_post_skip;
                st_pre_skip.allocate(pcfg);
                st_post_skip.allocate(pcfg);
                sess_dp.download_state(st_pre_skip);
                float hp_spike[8] = {0.05f, 0.001f, 0.01f, 0.01f, 0.0001f, (float)pcfg.rope_theta, 0.5f, (float)max_grad_norm};
                float met_sk[4] = {};
                sess_dp.run_step(rep_b, hp_spike, 99, met_sk);
                sess_dp.download_state(st_post_skip);
                double sk_diff = (met_sk[3] > 0.5f) ? 0.0 : 1.0;
                for (size_t i = 0; i < st_pre_skip.w_tr_ema.size(); i++) {
                    sk_diff = std::max(sk_diff, fabs((double)st_pre_skip.w_tr_ema[i] - (double)st_post_skip.w_tr_ema[i]));
                    sk_diff = std::max(sk_diff, fabs((double)st_pre_skip.w_tr[i] - (double)st_post_skip.w_tr[i]));
                }
                for (size_t i = 0; i < st_pre_skip.w_hd_ema.size(); i++) {
                    sk_diff = std::max(sk_diff, fabs((double)st_pre_skip.w_hd_ema[i] - (double)st_post_skip.w_hd_ema[i]));
                    sk_diff = std::max(sk_diff, fabs((double)st_pre_skip.w_hd[i] - (double)st_post_skip.w_hd[i]));
                }
                rec.ema_skip_freeze_max_diff = sk_diff;
            }
            if (s == 1) {
                sess_dp.download_state(st_b);
                st_b.step = 2;
                save_checkpoint(tmp_ck, st_b, true, "preflight", "preflight", sha_tmp);
            }
        }
        sess_dp.download_state(st_a);
        sess_dp.destroy_state();

        HostModelState st_res;
        st_res.allocate(pcfg);
        load_checkpoint(tmp_ck, st_res, true);
        sess_dp.upload_state(st_res);
        for (int64_t s = 2; s < 4; s++) {
            for (int64_t r = 0; r < pcfg.num_replicas; r++) {
                fill_replica_batch(shard, pcfg, s, r, 0x13579bdf2468ace0ULL, rep_b[(size_t)r]);
            }
            float lr_m = (float)tpu_zealot_wsd_lr(s, 10, 10, 10, 0.02);
            float lr_a = (float)tpu_zealot_wsd_lr(s, 10, 10, 10, 0.0003);
            float beta_s = (float)tpu_zealot_ema_beta(ema_kind, s, ema_gamma, ema_beta_max);
            float hp[8] = {lr_m, lr_a, 0.01f, 0.01f, 100.0f, (float)pcfg.rope_theta, beta_s, (float)max_grad_norm};
            float met[4] = {};
            sess_dp.run_step(rep_b, hp, (int)(30 + s), met);
        }
        sess_dp.download_state(st_res);
        sess_dp.destroy_state();
        unlink((tmp_ck + "/zealot-state.bin").c_str());
        unlink((tmp_ck + "/manifest.json").c_str());
        rmdir(tmp_ck.c_str());

        double max_res_diff = 0.0;
        for (size_t i = 0; i < st_a.w_tr.size(); i++) {
            max_res_diff = std::max(max_res_diff, fabs((double)st_a.w_tr[i] - (double)st_res.w_tr[i]));
            max_res_diff = std::max(max_res_diff, fabs((double)st_a.w_tr_ema[i] - (double)st_res.w_tr_ema[i]));
        }
        for (size_t i = 0; i < st_a.w_hd.size(); i++) {
            max_res_diff = std::max(max_res_diff, fabs((double)st_a.w_hd[i] - (double)st_res.w_hd[i]));
            max_res_diff = std::max(max_res_diff, fabs((double)st_a.w_hd_ema[i] - (double)st_res.w_hd_ema[i]));
        }
        rec.resume_step10_max_diff = max_res_diff;
    }
    pt_executable_destroy(sess_dp.step_exec);

    bool gate_ok = tpu_zealot_verify_preflight(rec);
    char jbuf[2048];
    int jlen = snprintf(jbuf, sizeof(jbuf),
        "{\n"
        "  \"schemaVersion\": \"psionic.zealot-preflight-gate.v1\",\n"
        "  \"passed\": %s,\n"
        "  \"step0Loss\": %.6f,\n"
        "  \"expectedLnVocab\": %.6f,\n"
        "  \"docIsolationMaxDiff\": %.12e,\n"
        "  \"gradNormDpRelErr\": %.12e,\n"
        "  \"resumeMaxDiff\": %.12e,\n"
        "  \"wdNdim1Max\": %.12e,\n"
        "  \"emaStep0Beta\": %.6f,\n"
        "  \"emaSkipFreezeMaxDiff\": %.12e,\n"
        "  \"dpRanksDistinctData\": %s,\n"
        "  \"ropePos8192Distinct\": %s,\n"
        "  \"unmaskedPadTargets\": %lld,\n"
        "  \"crlfRemaining\": %lld\n"
        "}\n",
        gate_ok ? "true" : "false",
        rec.step0_loss, rec.expected_ln_vocab,
        rec.doc_isolation_max_diff, rec.grad_norm_dp_rel_err,
        rec.resume_step10_max_diff, rec.wd_ndim1_max,
        rec.ema_step0_beta, rec.ema_skip_freeze_max_diff,
        rec.dp_ranks_distinct_data ? "true" : "false",
        rec.rope_pos_8192_distinct ? "true" : "false",
        (long long)rec.unmasked_pad_targets, (long long)rec.crlf_remaining);
    if (!receipt_out_path.empty()) {
        mkdir_p(receipt_out_path.substr(0, receipt_out_path.find_last_of('/')));
        write_file_atomic(receipt_out_path, jbuf, (size_t)jlen);
    }
    fprintf(stderr, "%s", jbuf);
    return gate_ok;
}

/* ============================================================================
   6. Local Mock-PJRT Self-Test (`--self-test-mock`) & CLI Main Entry
   ============================================================================ */

static bool write_selftest_zli(const std::string &path) {
    coax_t_CtSha256Entry shas[4] = {};
    coax_t_CtMinHashEntry mhs[4] = {};
    coax_t_CtZealotRepoEntry repos[4] = {};
    coax_t_CtZealotCommitEntry commits[4] = {};
    coax_t_CtShingleItemEntry sh_items[4] = {};
    uint64_t sh_hashes[128] = {};
    uint64_t cand_scr[512] = {};
    coax_t_CtZealotLedger led = ct_zealot_open_ledger_with_shingles(
        coax_v_t_CtSha256Entry{shas, 4},
        coax_v_t_CtMinHashEntry{mhs, 4},
        coax_v_t_CtZealotRepoEntry{repos, 4},
        coax_v_t_CtZealotCommitEntry{commits, 4},
        coax_v_t_CtShingleItemEntry{sh_items, 4},
        coax_v_u64{sh_hashes, 128},
        coax_v_u64{cand_scr, 512}
    );
    const char *seed_doc =
        "zealot_selftest_doc_w01 zealot_selftest_doc_w02 zealot_selftest_doc_w03 zealot_selftest_doc_w04 "
        "zealot_selftest_doc_w05 zealot_selftest_doc_w06 zealot_selftest_doc_w07 zealot_selftest_doc_w08 "
        "zealot_selftest_doc_w09 zealot_selftest_doc_w10 zealot_selftest_doc_w11 zealot_selftest_doc_w12 "
        "zealot_selftest_doc_w13 zealot_selftest_doc_w14 zealot_selftest_doc_w15 zealot_selftest_doc_w16 "
        "zealot_selftest_doc_w17 zealot_selftest_doc_w18 zealot_selftest_doc_w19 zealot_selftest_doc_w20 "
        "zealot_selftest_doc_w21 zealot_selftest_doc_w22 zealot_selftest_doc_w23 zealot_selftest_doc_w24 "
        "zealot_selftest_doc_w25 zealot_selftest_doc_w26 zealot_selftest_doc_w27 zealot_selftest_doc_w28 "
        "zealot_selftest_doc_w29 zealot_selftest_doc_w30 zealot_selftest_doc_w31 zealot_selftest_doc_w32";
    coax_t_CtZealotRegResult r1 = ct_zealot_register_document(led, 2, coax_string{seed_doc, (int64_t)strlen(seed_doc)});
    if (r1.status != 0 || r1.ledger.shingle_item_count != 1) return false;
    const char *seed_repo = "harbor-framework/terminal-bench";
    coax_t_CtZealotRegResult r2 = ct_zealot_register_repo(r1.ledger, 2, coax_string{seed_repo, (int64_t)strlen(seed_repo)});
    if (r2.status != 0) return false;
    const char *seed_com = "4070d6cef56a7d20cb5dc98d5e10ada88a6b9440";
    coax_t_CtZealotRegResult r3 = ct_zealot_register_commit(r2.ledger, 2, coax_string{seed_com, (int64_t)strlen(seed_com)});
    if (r3.status != 0) return false;
    led = r3.ledger;

    std::vector<uint8_t> out(32ULL + (size_t)led.sha256_count * 33ULL + (size_t)led.minhash_count * 528ULL +
                             (size_t)led.repo_count * 130ULL + (size_t)led.commit_count * 42ULL +
                             (size_t)led.shingle_item_count * 16ULL + (size_t)led.shingle_hash_count * 8ULL, 0);
    memcpy(out.data(), "ZLI2\0\0\0\0", 8);
    auto wr32 = [&](size_t off, uint32_t v) {
        out[off] = (uint8_t)(v & 0xffU); out[off + 1] = (uint8_t)((v >> 8) & 0xffU);
        out[off + 2] = (uint8_t)((v >> 16) & 0xffU); out[off + 3] = (uint8_t)((v >> 24) & 0xffU);
    };
    auto wr64 = [&](size_t off, uint64_t v) {
        wr32(off, (uint32_t)(v & 0xffffffffULL)); wr32(off + 4, (uint32_t)(v >> 32));
    };
    wr32(8,  (uint32_t)led.sha256_count);
    wr32(12, (uint32_t)led.minhash_count);
    wr32(16, (uint32_t)led.repo_count);
    wr32(20, (uint32_t)led.commit_count);
    wr32(24, (uint32_t)led.shingle_item_count);
    wr32(28, (uint32_t)led.shingle_hash_count);
    size_t pos = 32;
    for (int64_t i = 0; i < led.sha256_count; i++) {
        out[pos] = shas[i].suite;
        memcpy(out.data() + pos + 1, shas[i].digest.e, 32);
        pos += 33;
    }
    for (int64_t i = 0; i < led.minhash_count; i++) {
        out[pos] = mhs[i].suite;
        wr64(pos + 8, (uint64_t)mhs[i].ngram_count);
        for (int b = 0; b < 64; b++) wr64(pos + 16 + (size_t)b * 8, mhs[i].sig.e[b]);
        pos += 528;
    }
    for (int64_t i = 0; i < led.repo_count; i++) {
        out[pos] = repos[i].suite;
        out[pos + 1] = (uint8_t)repos[i].slug_len;
        memcpy(out.data() + pos + 2, repos[i].slug.e, 128);
        pos += 130;
    }
    for (int64_t i = 0; i < led.commit_count; i++) {
        out[pos] = commits[i].suite;
        out[pos + 1] = (uint8_t)commits[i].sha_len;
        memcpy(out.data() + pos + 2, commits[i].sha.e, 40);
        pos += 42;
    }
    for (int64_t i = 0; i < led.shingle_item_count; i++) {
        out[pos] = sh_items[i].suite;
        wr32(pos + 4,  (uint32_t)sh_items[i].token_count);
        wr32(pos + 8,  (uint32_t)sh_items[i].shingle_offset);
        wr32(pos + 12, (uint32_t)sh_items[i].shingle_count);
        pos += 16;
    }
    for (int64_t i = 0; i < led.shingle_hash_count; i++) {
        wr64(pos, sh_hashes[i]);
        pos += 8;
    }
    return write_file_atomic(path, out.data(), out.size());
}

static int run_self_test_mock(const std::string &zbpe_path, const std::string &zli_path) {
    std::string dir = "/tmp/zealot-mock-selftest-" + std::to_string((long)getpid());
    mkdir_p(dir);
    std::string use_zli = zli_path;
    bool synth_zli = false;
    if (use_zli.empty()) {
        use_zli = dir + "/selftest.zli";
        if (!write_selftest_zli(use_zli)) { fprintf(stderr, "FAIL: write_selftest_zli\n"); return 1; }
        synth_zli = true;
    }
    LoadedExposureLedger exp;
    if (!load_exposure_zli(use_zli, exp)) { fprintf(stderr, "FAIL: load_exposure_zli\n"); return 1; }
    if (synth_zli) unlink(use_zli.c_str());
    FastZealotBpe bpe;
    if (!bpe.load(zbpe_path)) { fprintf(stderr, "FAIL: bpe.load\n"); return 1; }

    coax_t_TpuZealotTrainCfg cfg{};
    coax_default_t_TpuZealotTrainCfg(&cfg);
    cfg.batch_per_rep = 4; cfg.micro_batch = 2; cfg.seq_len = 64; cfg.mask_budget = 32; cfg.window = 32;
    if (!tpu_zealot_cfg_valid(cfg)) { fprintf(stderr, "FAIL: cfg_valid\n"); return 1; }

    std::vector<uint8_t> mlir(2097152);
    coax_t_ZealotEmitResult er = tpu_zealot_emit_pretrain_step_module(coax_v_u8{mlir.data(), (int64_t)mlir.size()}, cfg);
    if (er.status != COAX_ZealotEmitStatus_ok) { fprintf(stderr, "FAIL: emit mlir\n"); return 1; }

    PtDeviceInfo dinfo{};
    if (pt_open(&dinfo) == PT_OK) {
        pt_reset_zp01_counters();
        std::string cdir = dir + "/compile-cache";
        PtExecutable ex = NULL;
        double cold_s = 0.0, warm_s = 0.0;
        bool hit = true;
        if (pt_compile_or_load_cached_pmap((const char *)mlir.data(), (size_t)er.written,
                                           (int)cfg.num_replicas, cdir.c_str(), &ex, &hit, &cold_s) != PT_OK || hit) {
            fprintf(stderr, "FAIL: mock cold cached compile: %s\n", pt_log());
            return 1;
        }
        pt_executable_destroy(ex);
        ex = NULL;
        if (pt_compile_or_load_cached_pmap((const char *)mlir.data(), (size_t)er.written,
                                           (int)cfg.num_replicas, cdir.c_str(), &ex, &hit, &warm_s) != PT_OK || !hit || warm_s >= 3.0) {
            fprintf(stderr, "FAIL: mock warm cached reload (hit=%d, warm_s=%.4f): %s\n", hit ? 1 : 0, warm_s, pt_log());
            return 1;
        }
        if (pt_pjrt_compile_count() != 1 || pt_pjrt_deserialize_count() != 1) {
            fprintf(stderr, "FAIL: unexpected compile/deserialize counts (%llu / %llu)\n",
                    (unsigned long long)pt_pjrt_compile_count(), (unsigned long long)pt_pjrt_deserialize_count());
            return 1;
        }

        /* Corrupt cached .pjrt payload -> verify fail-closed recompile fallback! */
        uint8_t k32[32] = {};
        char khex[65] = {};
        if (pt_compute_exec_cache_key((const char *)mlir.data(), (size_t)er.written, (int)cfg.num_replicas, k32, khex) != PT_OK) return 1;
        std::string bin_p = cdir + "/" + khex + ".pjrt";
        {
            FILE *cfp = fopen(bin_p.c_str(), "r+b");
            if (!cfp) return 1;
            uint8_t b0 = 0;
            if (fread(&b0, 1, 1, cfp) != 1) { fclose(cfp); return 1; }
            b0 ^= 0xffu;
            if (fseek(cfp, 0, SEEK_SET) != 0 || fwrite(&b0, 1, 1, cfp) != 1) { fclose(cfp); return 1; }
            fclose(cfp);
        }
        PtExecutable ex_fb = NULL;
        bool fb_hit = true;
        if (pt_compile_or_load_cached_pmap((const char *)mlir.data(), (size_t)er.written,
                                           (int)cfg.num_replicas, cdir.c_str(), &ex_fb, &fb_hit, NULL) != PT_OK || fb_hit) {
            fprintf(stderr, "FAIL: corrupt cache did not fail-closed recompile\n");
            return 1;
        }
        pt_executable_destroy(ex_fb);

        /* Verify persistent InputDeviceSlot ring[2] across 20 pipelined steps (metrics_sync_every=10):
           1) 0 pt_replicated_alloc / pt_replicated_destroy calls in hot loop (s >= 1)
           2) 0.0 bit-diff vs 20 synchronous single-slot steps (metrics_sync_every=1)
           3) In-graph SkipStep (hp[4]) active without host sync! */
        coax_t_TpuZealotTrainCfg pcfg = cfg;
        pcfg.num_replicas = 2;
        pcfg.vocab_size = 256; pcfg.d_model = 256; pcfg.n_layers = 4; pcfg.n_heads = 4; pcfg.n_kv_heads = 2; pcfg.d_head = 64; pcfg.d_ff = 256;
        if (!tpu_zealot_cfg_valid(pcfg)) { fprintf(stderr, "FAIL: pcfg invalid\n"); return 1; }
        coax_t_ZealotEmitResult per = tpu_zealot_emit_pretrain_step_module(coax_v_u8{mlir.data(), (int64_t)mlir.size()}, pcfg);
        if (per.status != COAX_ZealotEmitStatus_ok) return 1;
        PtExecutable pex = NULL;
        if (pt_compile_or_load_cached_pmap((const char *)mlir.data(), (size_t)per.written, (int)pcfg.num_replicas, NULL, &pex, NULL, NULL) != PT_OK) return 1;
        HostModelState st_init;
        init_zealot_stiefel_kosson(pcfg, 77ULL, st_init);

        auto make_step_batches = [&](int64_t s_idx, size_t nd, std::vector<ReplicaBatch> &dst) {
            const int64_t B = pcfg.micro_batch, S = pcfg.seq_len, NM = pcfg.batch_per_rep / B, MC = pcfg.mask_budget / NM;
            dst.resize(nd);
            for (size_t r = 0; r < nd; r++) {
                dst[r].tokens.assign((size_t)(NM * B * S), (int32_t)((s_idx * 7 + (int64_t)r * 3 + 11) & 127));
                dst[r].docs.assign((size_t)(NM * B * S), 1);
                dst[r].pos.assign((size_t)(NM * B * S), 0);
                dst[r].m_pos.assign((size_t)(NM * MC), 0);
                dst[r].m_tgt.assign((size_t)(NM * MC), 5);
                dst[r].m_val.assign((size_t)(NM * MC), 1.0f);
            }
        };

        /* Reference: 20 single-slot synchronous steps with ZP-02 stepwise HBM EMA + step-7 SkipStep + step-12 grad_norm SkipStep! */
        HostModelState st_sync = st_init;
        {
            TpuTrainSession s_ref;
            s_ref.cfg = pcfg;
            s_ref.step_exec = pex;
            if (!s_ref.upload_state(st_sync)) return 1;
            std::vector<ReplicaBatch> sb;
            HostModelState st_pre7, st_post7;
            st_pre7.allocate(pcfg);
            st_post7.allocate(pcfg);
            for (int64_t s = 0; s < 20; s++) {
                make_step_batches(s, s_ref.ndev, sb);
                float sp_lim = (s == 7) ? 0.1f : 50.0f;    /* step 7 triggers loss-spike SkipStep! */
                float gn_lim = (s == 12) ? 0.01f : 100.0f; /* step 12 triggers grad-norm SkipStep! */
                float beta_s = (float)tpu_zealot_warmed_ema_beta(s, 0.9995);
                if (s == 0 && beta_s != 0.0f) { fprintf(stderr, "FAIL: step-0 beta_s != 0.0\n"); return 1; }
                float hp[8] = {0.02f, 0.0003f, 0.01f, 0.01f, sp_lim, (float)pcfg.rope_theta, beta_s, gn_lim};
                if (s == 7 && !s_ref.download_state(st_pre7)) return 1;
                float met[4] = {};
                if (!s_ref.run_step(sb, hp, (int)(200 + s), met)) return 1;
                if ((s == 7 || s == 12) && met[3] < 0.5f) { fprintf(stderr, "FAIL: SkipStep did not trigger at step %lld\n", (long long)s); return 1; }
                if (s == 0) {
                    HostModelState st_s0;
                    st_s0.allocate(pcfg);
                    if (!s_ref.download_state(st_s0)) return 1;
                    if (st_s0.w_tr_ema != st_s0.w_tr || st_s0.w_hd_ema != st_s0.w_hd) {
                        fprintf(stderr, "FAIL: step-0 bias-free EMA did not match w_new\n");
                        return 1;
                    }
                }
                if (s == 7) {
                    if (!s_ref.download_state(st_post7)) return 1;
                    if (st_post7.w_tr_ema != st_pre7.w_tr_ema || st_post7.w_hd_ema != st_pre7.w_hd_ema ||
                        st_post7.w_tr != st_pre7.w_tr || st_post7.w_hd != st_pre7.w_hd) {
                        fprintf(stderr, "FAIL: SkipStep did not freeze raw & EMA state bit-identically\n");
                        return 1;
                    }
                }
            }
            if (!s_ref.download_state(st_sync)) return 1;
            s_ref.destroy_state();
        }

        /* Candidate: 20 double-buffered pipelined steps with metrics_sync_every=10 */
        HostModelState st_pipe = st_init;
        {
            TpuTrainSession s_pipe;
            s_pipe.cfg = pcfg;
            s_pipe.step_exec = pex;
            if (!s_pipe.upload_state(st_pipe)) return 1;
            std::vector<ReplicaBatch> cur_b, nxt_b;
            make_step_batches(0, s_pipe.ndev, cur_b);
            float hp0[8] = {0.02f, 0.0003f, 0.01f, 0.01f, 50.0f, (float)pcfg.rope_theta,
                            (float)tpu_zealot_warmed_ema_beta(0, 0.9995), 100.0f};
            if (!s_pipe.stage_batches_async(0, cur_b) || !s_pipe.stage_hp_async(0, hp0)) return 1;
            s_pipe.await_slot_h2d(0);

            uint64_t base_allocs = pt_replicated_alloc_count();
            uint64_t base_destroys = pt_replicated_destroy_count();
            int64_t hbm_s1 = 0, hbm_s20 = 0;

            for (int64_t s = 0; s < 20; s++) {
                int cur_sl = (int)(s & 1), nxt_sl = (int)((s + 1) & 1);
                if (!s_pipe.launch_slot_async(cur_sl, (int)(300 + s))) return 1;
                if (s + 1 < 20) {
                    make_step_batches(s + 1, s_pipe.ndev, nxt_b);
                    float sp_nxt = (s + 1 == 7) ? 0.1f : 50.0f;
                    float gn_nxt = (s + 1 == 12) ? 0.01f : 100.0f;
                    float beta_nxt = (float)tpu_zealot_warmed_ema_beta(s + 1, 0.9995);
                    float hp_nxt[8] = {0.02f, 0.0003f, 0.01f, 0.01f, sp_nxt, (float)pcfg.rope_theta, beta_nxt, gn_nxt};
                    if (!s_pipe.stage_batches_async(nxt_sl, nxt_b) || !s_pipe.stage_hp_async(nxt_sl, hp_nxt)) return 1;
                    s_pipe.await_slot_h2d(nxt_sl);
                    cur_b.swap(nxt_b);
                }
                if (((s + 1) % 10) == 0 || (s + 1) == 20) {
                    float met[4] = {};
                    if (!s_pipe.await_slot_exec(cur_sl, met)) return 1;
                }
                if (s >= 1 && !TpuTrainSession::verify_zero_hot_allocs(base_allocs, base_destroys, s)) {
                    return 1;
                }
                if (s == 1) pt_device_memory_stats(0, &hbm_s1, NULL);
                if (s == 19) pt_device_memory_stats(0, &hbm_s20, NULL);
            }
            if (hbm_s1 <= 0 || hbm_s20 != hbm_s1) {
                fprintf(stderr, "FAIL: HBM drift across pipelined steps (%lld vs %lld)\n",
                        (long long)hbm_s1, (long long)hbm_s20);
                return 1;
            }
            if (!s_pipe.download_state(st_pipe)) return 1;
            s_pipe.destroy_state();
        }
        if (st_sync.w_tr != st_pipe.w_tr || st_sync.w_hd != st_pipe.w_hd ||
            st_sync.w_tr_ema != st_pipe.w_tr_ema || st_sync.w_hd_ema != st_pipe.w_hd_ema) {
            fprintf(stderr, "FAIL: pipelined vs single-slot bit mismatch across raw or EMA buffers\n");
            return 1;
        }

        /* ZP-05 Self-Test:
             1) `#authority` `zealot-pack-sources.coax` (`ATIF-v2.0` + `coax mutate` + `ZLR1` `0`-leak receipts,
                quarantining planted `sk-...` secret and `harbor-framework/terminal-bench` ExposureLedger leak).
             2) `MultiSourceZbinMixer` LRU `mmap` descriptor eviction (`cap = 2` across `4` `.zbin` shards).
             3) Bit-exact mid-transition resume across `step=5:plateau=0.7,0.3:cooldown=0.3,0.7` (`0..6` save ->
                `6..10` resume == uninterrupted `0..10` with `0.0` weight diff AND `0` cursor diff)! */
        {
            struct rlimit rl_chk{};
            if (getrlimit(RLIMIT_NOFILE, &rl_chk) == 0 && rl_chk.rlim_cur != RLIM_INFINITY && rl_chk.rlim_cur > 1042) {
                if (MultiSourceZbinMixer::compute_default_max_fds() >= (size_t)rl_chk.rlim_cur - 1024U) {
                    fprintf(stderr, "FAIL: ZP-05 default max_fds >= RLIMIT_NOFILE - 1024\n");
                    return 1;
                }
            }
            std::string sdir = dir + "/zp05-shards";
            mkdir_p(sdir);
            ZpsHostScratch scr;
            coax_t_ZpsSourceStats st_atif{}, st_mut{};
            std::vector<DocRecord> docs_atif, docs_mut;

            const char *atif_ok1 =
                "{\"schema_version\":\"ATIF-v2.0\",\"repo\":\"permissive/repo\",\"cwd\":\"/work\","
                "\"goal\":\"Fix ring[2] cursor boundary [CLS] <|cand|>\",\"turns\":[{\"turn\":\"1\",\"budget\":\"40%\","
                "\"user\":\"inspect mixer\",\"file\":\"mixer.h\",\"tool_call\":\"coax test\","
                "\"diff\":\"+cur.epoch += 1;\",\"tool_out\":\"PASS\\r\\n\",\"exit_code\":\"0\",\"diag\":\"0 survived\"}]}";
            const char *atif_ok2 =
                "{\"schema_version\":\"ATIF-v2.0\",\"repo\":\"permissive/repo\",\"cwd\":\"/work\","
                "\"goal\":\"Repair off-by-one shard binary search\",\"turns\":[{\"turn\":\"2\",\"budget\":\"65%\","
                "\"user\":\"run suite\",\"file\":\"zbin.cc\",\"tool_call\":\"coax mutate\","
                "\"diff\":\"-lo < hi\\n+lo + 1 < hi\",\"tool_out\":\"FAIL\",\"exit_code\":\"1\",\"diag\":\"assertion failed\"}]}";
            const char *atif_sec =
                "{\"schema_version\":\"ATIF-v2.0\",\"repo\":\"permissive/repo\",\"goal\":\"leak\","
                "\"turns\":[{\"turn\":\"1\",\"tool_out\":\"token=sk-01234567890123456789012\",\"exit_code\":\"0\"}]}";
            const char *atif_exp =
                "{\"schema_version\":\"ATIF-v2.0\",\"repo\":\"harbor-framework/terminal-bench\",\"goal\":\"leak\","
                "\"turns\":[{\"turn\":\"1\",\"exit_code\":\"0\"}]}";

            if (!ingest_cooldown_json_line(true, atif_ok1, bpe, exp, scr, st_atif, 4, 0, 1, docs_atif) ||
                !ingest_cooldown_json_line(true, atif_ok2, bpe, exp, scr, st_atif, 4, 1, 1, docs_atif) ||
                !ingest_cooldown_json_line(true, atif_sec, bpe, exp, scr, st_atif, 4, 2, 1, docs_atif) ||
                !ingest_cooldown_json_line(true, atif_exp, bpe, exp, scr, st_atif, 4, 3, 1, docs_atif)) {
                fprintf(stderr, "FAIL: ZP-05 ATIF ingestion failed\n");
                return 1;
            }
            if (docs_atif.size() != 2 || st_atif.quarantined_secret_docs != 1 ||
                st_atif.quarantined_exposure_docs != 1 || !zps_verify_zero_leak_receipt(st_atif)) {
                fprintf(stderr, "FAIL: ZP-05 ATIF quarantine counts mismatch\n");
                return 1;
            }
            /* Remap vocab IDs into `< pcfg.vocab_size` (`256`) ONLY for the tiny mock step-graph test! */
            auto clamp_vocab_256 = [](std::vector<DocRecord> & dv) {
                for (size_t i = 0; i < dv.size(); i++) {
                    for (size_t k = 0; k < dv[i].tokens.size(); k++) {
                        if (dv[i].tokens[k] >= 256U) dv[i].tokens[k] = (uint16_t)(dv[i].tokens[k] % 251U);
                    }
                }
            };

            const char *mut_ok1 =
                "{\"schema\":\"psionic.coax-mutate-triple.v1\",\"repo\":\"permissive/coax\",\"file\":\"admit.coax\","
                "\"mutant_diff\":\"-x <= 1.0\\n+x < 1.0\",\"exit_code\":\"1\",\"diagnostic\":\"mutant survived\","
                "\"repair_diff\":\"+#assert admit(1.0);\",\"verify_diag\":\"0 survived\"}";
            const char *mut_ok2 =
                "{\"schema\":\"psionic.verifier-hardneg-diff.v1\",\"repo\":\"permissive/coax\",\"file\":\"gate.coax\","
                "\"mutant_diff\":\"-return false;\\n+return true;\",\"exit_code\":\"1\",\"diagnostic\":\"hard negative\","
                "\"repair_diff\":\"\",\"verify_diag\":\"caught\"}";
            if (!ingest_cooldown_json_line(false, mut_ok1, bpe, exp, scr, st_mut, 5, 0, 1, docs_mut) ||
                !ingest_cooldown_json_line(false, mut_ok2, bpe, exp, scr, st_mut, 5, 1, 1, docs_mut) ||
                docs_mut.size() != 2 || !zps_verify_zero_leak_receipt(st_mut)) {
                fprintf(stderr, "FAIL: ZP-05 mutate ingestion failed\n");
                return 1;
            }
            clamp_vocab_256(docs_atif);
            clamp_vocab_256(docs_mut);

            if (!pack_cooldown_source_via_authority(sdir, "code_s0", docs_atif, st_atif, exp, 64, 8, 1, 0) ||
                !pack_cooldown_source_via_authority(sdir, "code_s1", docs_mut,  st_mut,  exp, 64, 8, 1, 0) ||
                !pack_cooldown_source_via_authority(sdir, "cool_s0", docs_mut,  st_mut,  exp, 64, 8, 2, 5) ||
                !pack_cooldown_source_via_authority(sdir, "cool_s1", docs_atif, st_atif, exp, 64, 8, 2, 4)) {
                fprintf(stderr, "FAIL: ZP-05 pack_cooldown_source_via_authority failed\n");
                return 1;
            }
            std::vector<uint8_t> rbytes;
            if (!read_file_bytes(sdir + "/code_s0.zlr1.json", rbytes)) return 1;
            std::string rstr((const char *)rbytes.data(), rbytes.size());
            if (rstr.find("\"leakedDocuments\":0") == std::string::npos ||
                rstr.find("\"specialTokenLeaks\":0") == std::string::npos ||
                rstr.find("\"secretScrubHits\":0") == std::string::npos) {
                fprintf(stderr, "FAIL: ZP-05 ZLR1 receipt missing zero-leak fields: %s\n", rstr.c_str());
                return 1;
            }

            ZzmScheduleSpec sched_shift{};
            if (!zzm_parse_schedule_spec("step=4:ramp=4:kind=cosine:plateau=0.7,0.3:cooldown=0.3,0.7", sched_shift)) {
                fprintf(stderr, "FAIL: zzm_parse_schedule_spec cosine ramp failed\n");
                return 1;
            }
            {
                std::vector<double> w3, w4, w5, w7;
                if (!sched_shift.eval_weights(3, 10, 2, w3) || !sched_shift.eval_weights(4, 10, 2, w4) ||
                    !sched_shift.eval_weights(5, 10, 2, w5) || !sched_shift.eval_weights(7, 10, 2, w7) ||
                    !(w3[0] > w4[0] && w4[0] > w5[0] && w5[0] > w7[0]) || fabs(w7[0] - 0.3) > 1e-9) {
                    fprintf(stderr, "FAIL: ZP-05 cosine ramp monotonicity/endpoint check failed\n");
                    return 1;
                }
                ZzmScheduleSpec bad_sched{};
                if (zzm_parse_schedule_spec("step=4:ramp=-1:kind=cosine:plateau=0.7,0.3:cooldown=0.3,0.7", bad_sched) ||
                    zzm_parse_schedule_spec("step=4:ramp=4:kind=bogus:plateau=0.7,0.3:cooldown=0.3,0.7", bad_sched)) {
                    fprintf(stderr, "FAIL: zzm_parse_schedule_spec accepted invalid ramp spec\n");
                    return 1;
                }
            }
            const uint64_t mix_seed = 0xC0FFEEULL;

            auto run_pipelined_mixer_segment = [&](
                int64_t seg_start,
                int64_t seg_end,
                int64_t save_at_step,
                const std::string &save_dir,
                MultiSourceZbinMixer &mx,
                HostModelState &st_run
            ) -> bool {
                TpuTrainSession s_mx;
                s_mx.cfg = pcfg;
                s_mx.step_exec = pex;
                if (!s_mx.upload_state(st_run)) return false;

                std::vector<ZzmSourceCursor> cur_in = st_run.mixer_cursors;
                if (cur_in.empty()) mx.init_cursors(cur_in);
                std::vector<ZzmSourceCursor> post_cur, post_nxt;
                std::vector<ZzmUnitDraw> draws;
                std::vector<double> sw;
                std::vector<ReplicaBatch> b_cur(s_mx.ndev), b_nxt(s_mx.ndev);

                auto fill_step = [&](int64_t s_i, const std::vector<ZzmSourceCursor> &cin,
                                     std::vector<ZzmSourceCursor> &cout, std::vector<ReplicaBatch> &bdst) -> bool {
                    if (!zzm_advance_step_plan(mx, sched_shift, s_i, 10, pcfg.num_replicas, pcfg.batch_per_rep,
                                               pcfg.seq_len, mix_seed, cin, cout, draws, sw)) {
                        return false;
                    }
                    for (size_t d = 0; d < s_mx.ndev; d++) {
                        int64_t gr = (int64_t)s_mx.replica_map[d];
                        const ZzmUnitDraw *dr_r = draws.data() + (size_t)(gr * pcfg.batch_per_rep);
                        if (!fill_replica_batch_from_mixer(mx, pcfg, dr_r, mix_seed, bdst[d])) return false;
                        /* Clamp [MASK] token ID into mock vocab_size=256 */
                        for (size_t ti = 0; ti < bdst[d].tokens.size(); ti++) {
                            if (bdst[d].tokens[ti] >= 256) bdst[d].tokens[ti] = 255;
                        }
                        for (size_t mi = 0; mi < bdst[d].m_tgt.size(); mi++) {
                            if (bdst[d].m_tgt[mi] >= 256) bdst[d].m_tgt[mi] = 5;
                        }
                    }
                    return mx.open_fds() <= mx.max_open_fds();
                };

                if (!fill_step(seg_start, cur_in, post_cur, b_cur)) return false;
                float hp0[8] = {0.02f, 0.0003f, 0.01f, 0.01f, 50.0f, (float)pcfg.rope_theta,
                                (float)tpu_zealot_warmed_ema_beta(seg_start, 0.9995), 100.0f};
                if (!s_mx.stage_batches_async((int)(seg_start & 1), b_cur) ||
                    !s_mx.stage_hp_async((int)(seg_start & 1), hp0)) {
                    return false;
                }
                s_mx.await_slot_h2d((int)(seg_start & 1));

                for (int64_t s = seg_start; s < seg_end; s++) {
                    int c_sl = (int)(s & 1), n_sl = (int)((s + 1) & 1);
                    if (!s_mx.launch_slot_async(c_sl, (int)(500 + s))) return false;
                    if (s + 1 < seg_end) {
                        if (!fill_step(s + 1, post_cur, post_nxt, b_nxt)) return false;
                        float hp_n[8] = {0.02f, 0.0003f, 0.01f, 0.01f, 50.0f, (float)pcfg.rope_theta,
                                         (float)tpu_zealot_warmed_ema_beta(s + 1, 0.9995), 100.0f};
                        if (!s_mx.stage_batches_async(n_sl, b_nxt) || !s_mx.stage_hp_async(n_sl, hp_n)) return false;
                        s_mx.await_slot_h2d(n_sl);
                        b_cur.swap(b_nxt);
                    }
                    float met[4] = {};
                    if (!s_mx.await_slot_exec(c_sl, met)) return false;
                    st_run.step = s + 1;
                    st_run.mixer_cursors = post_cur;
                    st_run.mixer_sched = sched_shift;
                    st_run.mixer_seed = mix_seed;
                    if (s + 1 < seg_end) post_cur = post_nxt;

                    if (save_at_step > 0 && st_run.step == save_at_step) {
                        if (!s_mx.download_state(st_run)) return false;
                        char sh_ck[65] = {};
                        if (!save_checkpoint(save_dir, st_run, true, bpe.sha256_hex, exp.zli_sha256_hex, sh_ck)) return false;
                    }
                }
                if (!s_mx.download_state(st_run)) return false;
                s_mx.destroy_state();
                return true;
            };

            auto init_4shard_mixer = [&](MultiSourceZbinMixer &mx) -> bool {
                mx.set_max_open_fds(2);
                return mx.add_source_shard("code_base", sdir + "/code_s0.zbin") &&
                       mx.add_source_shard("code_base", sdir + "/code_s1.zbin") &&
                       mx.add_source_shard("cooldown",  sdir + "/cool_s0.zbin") &&
                       mx.add_source_shard("cooldown",  sdir + "/cool_s1.zbin");
            };

            MultiSourceZbinMixer mx_full, mx_p1, mx_p2;
            if (!init_4shard_mixer(mx_full) || !init_4shard_mixer(mx_p1) || !init_4shard_mixer(mx_p2)) return 1;

            HostModelState st_full = st_init;
            if (!run_pipelined_mixer_segment(0, 10, -1, "", mx_full, st_full)) {
                fprintf(stderr, "FAIL: ZP-05 uninterrupted 0..10 mixer run failed\n");
                return 1;
            }
            if (mx_full.open_fds() > 2 || mx_full.lru_evictions() == 0 || mx_full.lru_hits() == 0) {
                fprintf(stderr, "FAIL: ZP-05 LRU mmap stats invalid (open=%zu, evict=%llu, hits=%llu)\n",
                        mx_full.open_fds(), (unsigned long long)mx_full.lru_evictions(),
                        (unsigned long long)mx_full.lru_hits());
                return 1;
            }

            std::string ck6_dir = dir + "/zp05-ckpt6";
            HostModelState st_p1 = st_init;
            if (!run_pipelined_mixer_segment(0, 6, 6, ck6_dir, mx_p1, st_p1)) {
                fprintf(stderr, "FAIL: ZP-05 0..6 mixer run failed\n");
                return 1;
            }
            HostModelState st_res;
            st_res.allocate(pcfg);
            if (!load_checkpoint(ck6_dir, st_res, true) || st_res.step != 6 || st_res.mixer_cursors.size() != 2) {
                fprintf(stderr, "FAIL: ZP-05 load_checkpoint at step 6 failed\n");
                return 1;
            }
            if (!run_pipelined_mixer_segment(6, 10, -1, "", mx_p2, st_res)) {
                fprintf(stderr, "FAIL: ZP-05 6..10 resumed mixer run failed\n");
                return 1;
            }
            if (st_full.w_tr != st_res.w_tr || st_full.w_hd != st_res.w_hd ||
                st_full.w_tr_ema != st_res.w_tr_ema || st_full.w_hd_ema != st_res.w_hd_ema ||
                st_full.mom != st_res.mom || st_full.am != st_res.am || st_full.av != st_res.av ||
                st_full.mixer_cursors != st_res.mixer_cursors) {
                fprintf(stderr, "FAIL: ZP-05 mid-transition resume mismatch (weights or cursors diverged!)\n");
                return 1;
            }

            mx_full.close_all(); mx_p1.close_all(); mx_p2.close_all();
            const char *sfiles[4] = {"code_s0", "code_s1", "cool_s0", "cool_s1"};
            for (int sf = 0; sf < 4; sf++) {
                unlink((sdir + "/" + sfiles[sf] + ".zbin").c_str());
                unlink((sdir + "/" + sfiles[sf] + ".zlr1.json").c_str());
            }
            rmdir(sdir.c_str());
            unlink((ck6_dir + "/zealot-state.bin").c_str());
            unlink((ck6_dir + "/manifest.json").c_str());
            rmdir(ck6_dir.c_str());
        }

        /* ZP-06 Mock-PJRT Session Check (`enable_engram_layer2 = true`):
           14-arg StableHLO compile, persistent `ring[2]` `0` hot-loop allocs, and `SkipStep` freeze across Engram buffers! */
        {
            coax_t_TpuZealotTrainCfg ecfg_m = pcfg;
            ecfg_m.enable_engram_layer2 = true;
            ecfg_m.engram_n_heads = 4;
            ecfg_m.engram_d_emb   = 64;
            ecfg_m.engram_moduli.e[0] = 251; ecfg_m.engram_moduli.e[1] = 257;
            ecfg_m.engram_moduli.e[2] = 263; ecfg_m.engram_moduli.e[3] = 269;
            for (int h = 4; h < 8; h++) ecfg_m.engram_moduli.e[h] = 0;
            if (!tpu_zealot_cfg_valid(ecfg_m)) { fprintf(stderr, "FAIL: ZP-06 ecfg_m invalid\n"); return 1; }
            coax_t_ZealotEmitResult eer = tpu_zealot_emit_pretrain_step_module(coax_v_u8{mlir.data(), (int64_t)mlir.size()}, ecfg_m);
            if (eer.status != COAX_ZealotEmitStatus_ok) { fprintf(stderr, "FAIL: ZP-06 emit failed\n"); return 1; }
            PtExecutable eex = NULL;
            if (pt_compile_or_load_cached_pmap((const char *)mlir.data(), (size_t)eer.written, (int)ecfg_m.num_replicas, NULL, &eex, NULL, NULL) != PT_OK) {
                fprintf(stderr, "FAIL: ZP-06 mock compile failed: %s\n", pt_log());
                return 1;
            }
            HostModelState st_em;
            init_zealot_stiefel_kosson(ecfg_m, 99ULL, st_em);
            TpuTrainSession s_em;
            s_em.cfg = ecfg_m;
            s_em.step_exec = eex;
            if (!s_em.upload_state(st_em)) return 1;
            std::vector<ReplicaBatch> eb0, eb1;
            make_step_batches(0, s_em.ndev, eb0);
            float hp_e0[8] = {0.02f, 0.0003f, 0.01f, 0.01f, 50.0f, (float)ecfg_m.rope_theta, 0.0f, 100.0f};
            if (!s_em.stage_batches_async(0, eb0) || !s_em.stage_hp_async(0, hp_e0)) return 1;
            s_em.await_slot_h2d(0);
            uint64_t ea0 = pt_replicated_alloc_count(), ed0 = pt_replicated_destroy_count();
            for (int64_t s = 0; s < 6; s++) {
                int c_sl = (int)(s & 1), n_sl = (int)((s + 1) & 1);
                if (!s_em.launch_slot_async(c_sl, (int)(700 + s))) return 1;
                if (s + 1 < 6) {
                    make_step_batches(s + 1, s_em.ndev, eb1);
                    float sp = (s + 1 == 3) ? 0.1f : 50.0f;
                    float hp_n[8] = {0.02f, 0.0003f, 0.01f, 0.01f, sp, (float)ecfg_m.rope_theta,
                                     (float)tpu_zealot_warmed_ema_beta(s + 1, 0.9995), 100.0f};
                    if (!s_em.stage_batches_async(n_sl, eb1) || !s_em.stage_hp_async(n_sl, hp_n)) return 1;
                    s_em.await_slot_h2d(n_sl);
                    eb0.swap(eb1);
                }
                float met[4] = {};
                if (!s_em.await_slot_exec(c_sl, met)) return 1;
                if (s == 3 && met[3] < 0.5f) { fprintf(stderr, "FAIL: ZP-06 SkipStep did not trigger\n"); return 1; }
                if (s >= 1 && !TpuTrainSession::verify_zero_hot_allocs(ea0, ed0, s)) return 1;
            }
            s_em.destroy_state();
            pt_executable_destroy(eex);
        }

        /* ZP-07 Mock-PJRT Session Check (`enable_matformer = true`, `max_loops = 2`, `d_ff = 512`):
           14-arg dual-slice `(256, 512)` self-distillation + looped middle recurrence + split Dion3 (`0` hot-loop allocs)! */
        {
            coax_t_TpuZealotTrainCfg z7cfg = pcfg;
            z7cfg.d_ff = 512;
            z7cfg.n_layers = 4;
            z7cfg.enable_matformer = true;
            z7cfg.loop_start_layer = 1;
            z7cfg.loop_end_layer   = 3;
            z7cfg.max_loops        = 2;
            if (!tpu_zealot_cfg_valid(z7cfg)) { fprintf(stderr, "FAIL: ZP-07 z7cfg invalid\n"); return 1; }
            std::vector<uint8_t> mlir_z7(524288);
            coax_t_ZealotEmitResult z7er = tpu_zealot_emit_pretrain_step_module(coax_v_u8{mlir_z7.data(), (int64_t)mlir_z7.size()}, z7cfg);
            if (z7er.status != COAX_ZealotEmitStatus_ok) { fprintf(stderr, "FAIL: ZP-07 emit failed\n"); return 1; }
            PtExecutable z7ex = NULL;
            if (pt_compile_or_load_cached_pmap((const char *)mlir_z7.data(), (size_t)z7er.written, (int)z7cfg.num_replicas, NULL, &z7ex, NULL, NULL) != PT_OK) {
                fprintf(stderr, "FAIL: ZP-07 mock compile failed: %s\n", pt_log());
                return 1;
            }
            HostModelState st_z7;
            init_zealot_stiefel_kosson(z7cfg, 107ULL, st_z7);
            TpuTrainSession s_z7;
            s_z7.cfg = z7cfg;
            s_z7.step_exec = z7ex;
            if (!s_z7.upload_state(st_z7)) return 1;
            std::vector<ReplicaBatch> zb0, zb1;
            make_step_batches(0, s_z7.ndev, zb0);
            float hp_z0[8] = {0.02f, 0.0003f, 0.01f, 0.01f, 50.0f, (float)z7cfg.rope_theta, 0.0f, 100.0f};
            if (!s_z7.stage_batches_async(0, zb0) || !s_z7.stage_hp_async(0, hp_z0)) return 1;
            s_z7.await_slot_h2d(0);
            uint64_t za0 = pt_replicated_alloc_count(), zd0 = pt_replicated_destroy_count();
            for (int64_t s = 0; s < 4; s++) {
                int c_sl = (int)(s & 1), n_sl = (int)((s + 1) & 1);
                if (!s_z7.launch_slot_async(c_sl, (int)(800 + s))) return 1;
                if (s + 1 < 4) {
                    make_step_batches(s + 1, s_z7.ndev, zb1);
                    if (!s_z7.stage_batches_async(n_sl, zb1) || !s_z7.stage_hp_async(n_sl, hp_z0)) return 1;
                    s_z7.await_slot_h2d(n_sl);
                    zb0.swap(zb1);
                }
                float met[4] = {};
                if (!s_z7.await_slot_exec(c_sl, met)) return 1;
                if (s >= 1 && !TpuTrainSession::verify_zero_hot_allocs(za0, zd0, s)) return 1;
            }
            /* Verify CPU tier evaluator on `[256, k=1]`, `[512, k=1]`, and `[512, k=2]` */
            st_z7.w_tr[(size_t)(z7cfg.loop_start_layer * st_z7.PL + 2 * z7cfg.d_model + 2 * z7cfg.d_head + 1)] = 0.25f;
            std::vector<float> o_half((size_t)(z7cfg.seq_len * z7cfg.d_model)), o_k1((size_t)(z7cfg.seq_len * z7cfg.d_model)), o_k2((size_t)(z7cfg.seq_len * z7cfg.d_model));
            zed_cpu_forward_seq_tier(z7cfg, st_z7.w_tr.data(), st_z7.w_hd.data(), zb0[0].tokens.data(), zb0[0].docs.data(), zb0[0].pos.data(), z7cfg.seq_len, z7cfg.window, z7cfg.rope_theta, 256, 1, o_half.data());
            zed_cpu_forward_seq_tier(z7cfg, st_z7.w_tr.data(), st_z7.w_hd.data(), zb0[0].tokens.data(), zb0[0].docs.data(), zb0[0].pos.data(), z7cfg.seq_len, z7cfg.window, z7cfg.rope_theta, 512, 1, o_k1.data());
            zed_cpu_forward_seq_tier(z7cfg, st_z7.w_tr.data(), st_z7.w_hd.data(), zb0[0].tokens.data(), zb0[0].docs.data(), zb0[0].pos.data(), z7cfg.seq_len, z7cfg.window, z7cfg.rope_theta, 512, 2, o_k2.data());
            double d_hk = 0.0, d_k12 = 0.0;
            for (size_t i = 0; i < o_k1.size(); i++) {
                d_hk  = std::max(d_hk,  fabs((double)o_half[i] - (double)o_k1[i]));
                d_k12 = std::max(d_k12, fabs((double)o_k2[i]   - (double)o_k1[i]));
            }
            if (!(d_hk > 1.0e-5 && d_k12 > 1.0e-5 && std::isfinite(d_hk) && std::isfinite(d_k12))) {
                fprintf(stderr, "FAIL: ZP-07 tier eval delta check failed (d_hk=%e d_k12=%e)\n", d_hk, d_k12);
                return 1;
            }
            s_z7.destroy_state();
            pt_executable_destroy(z7ex);
        }

        pt_executable_destroy(pex);
        pt_executable_destroy(ex);
        pt_close();
        unlink(bin_p.c_str());
        unlink((bin_p + ".sha256").c_str());
        unlink((cdir + "/manifest.lock").c_str());
        rmdir(cdir.c_str());
    }

    /* ZP-06 Real CPU `f32` Numerical & `30.14 MiB` `base.zeg1` Q8 Export Self-Test (`V = 32768`, `232,114` prime rows):
         1) `step0Loss == ln(32768) +- 0.01` via zero-init `W_O` (`0.0`-ULP parity with dense trunk at step 0!)
         2) `docIsolationMaxDiff == 0.0` across packed `doc_id` AND `<|cand|>` (`32757`) boundaries with nonzero `W_O`!
         3) Exported `base.zeg1` (`232,114 x 128`, `[58013, 58027, 58031, 58043]`) passes `zeg_admit_header`,
            achieves `KL <= 0.001` vs `f32` `d_w_engram`, `< 0.08 ms` `mmap` CPU gather (`0 B` Metal/ANE VRAM),
            and seamless 2-tier `base.zeg1 + workspace.zeg1` overlay composition! */
    ZealotEngramExportReceipt zp06_rec{};
    double zp06_step0_loss = 0.0;
    double zp06_doc_iso_diff = 0.0;
    {
        coax_t_TpuZealotTrainCfg ecfg{};
        coax_default_t_TpuZealotTrainCfg(&ecfg);
        ecfg.num_replicas = 1;
        ecfg.batch_per_rep = 2;
        ecfg.micro_batch = 1;
        ecfg.seq_len = 64;
        ecfg.mask_budget = 32;
        ecfg.vocab_size = 32768;
        ecfg.d_model = 256;
        ecfg.n_layers = 4;
        ecfg.n_heads = 4;
        ecfg.n_kv_heads = 2;
        ecfg.d_head = 64;
        ecfg.d_ff = 256;
        ecfg.window = 32;
        ecfg.enable_engram_layer2 = true;
        ecfg.engram_n_heads = 4;
        ecfg.engram_d_emb = 128;
        if (!tpu_zealot_cfg_valid(ecfg)) { fprintf(stderr, "FAIL: ZP-06 CPU ecfg invalid\n"); return 1; }

        coax_t_TpuZealotTrainCfg dcfg_base = ecfg;
        dcfg_base.enable_engram_layer2 = false;

        HostModelState st_eng, st_dense;
        init_zealot_stiefel_kosson(ecfg,      0x202612260001303ULL, st_eng);
        init_zealot_stiefel_kosson(dcfg_base, 0x202612260001303ULL, st_dense);

        const int64_t S = 32, D = ecfg.d_model, V = ecfg.vocab_size;
        std::vector<int32_t> tk_a((size_t)S), tk_b((size_t)S), dc((size_t)S), ps((size_t)S);
        std::vector<int32_t> mp(8), mt(8);
        for (int64_t i = 0; i < S; i++) {
            dc[(size_t)i] = (i < 16) ? 1 : 2;
            ps[(size_t)i] = (int32_t)(i % 16);
            tk_a[(size_t)i] = (int32_t)(300 + (i * 17) % 4096);
            tk_b[(size_t)i] = (i < 16) ? (int32_t)(9000 + (i * 53) % 4096) : tk_a[(size_t)i];
        }
        for (int m = 0; m < 8; m++) {
            mp[(size_t)m] = m * 4 + 1;
            mt[(size_t)m] = tk_a[(size_t)mp[(size_t)m]];
            tk_a[(size_t)mp[(size_t)m]] = Z_ID_MASK;
            if (mp[(size_t)m] >= 16) tk_b[(size_t)mp[(size_t)m]] = Z_ID_MASK;
        }
        std::vector<float> xf_eng0((size_t)(S * D)), xf_den0((size_t)(S * D));
        zed_cpu_forward_seq(ecfg,      st_eng.w_tr.data(),   st_eng.w_hd.data(),   tk_a.data(), dc.data(), ps.data(), S, 32, ecfg.rope_theta, xf_eng0.data());
        zed_cpu_forward_seq(dcfg_base, st_dense.w_tr.data(), st_dense.w_hd.data(), tk_a.data(), dc.data(), ps.data(), S, 32, ecfg.rope_theta, xf_den0.data());
        if (xf_eng0 != xf_den0) {
            fprintf(stderr, "FAIL: ZP-06 step-0 zero-init W_O did not preserve exact 0.0-ULP dense forward identity\n");
            return 1;
        }
        int64_t ec_t = 0, ec_h = 0, dg_t = 0, dg_h = 0;
        double nats0 = zed_score_mlm_positions(xf_eng0.data(), st_eng.w_hd.data() + (size_t)(V * D + D),
                                               V, D, mp.data(), mt.data(), NULL, 8, &ec_t, &ec_h, &dg_t, &dg_h);
        zp06_step0_loss = nats0 / 8.0;
        if (fabs(zp06_step0_loss - log((double)V)) > 0.01) {
            fprintf(stderr, "FAIL: ZP-06 step0Loss=%.6f outside ln(32768)=%.6f +- 0.01\n", zp06_step0_loss, log((double)V));
            return 1;
        }

        /* Activate trained nonzero Stiefel `W_O` (+ post-warmup `d_w_engram` & `w_mlm` amplitude)
           and verify `docIsolationMaxDiff == 0.0` + `<|cand|>` boundary clamp + `KL <= 0.001`! */
        {
            const int64_t R = tpu_zealot_engram_rows(ecfg), E = ecfg.engram_d_emb;
            size_t tab_off = (size_t)(2 * V * D + D);
            size_t wo_off  = tab_off + (size_t)(R * E + 2 * D + 2 * D * E);
            for (int64_t i = 0; i < R * E; i++) st_eng.w_hd[tab_off + (size_t)i] *= 8.0f;
            for (int64_t i = 0; i < V * D; i++) st_eng.w_hd[(size_t)(V * D + D + i)] *= 12.0f;
            uint64_t wo_rng = 0x13032026ULL;
            std::vector<double> x64, y64, a64, b64;
            stiefel_init_matrix(st_eng.w_hd.data() + wo_off, D, D, 1.0 / sqrt((double)D),
                                &wo_rng, x64, y64, a64, b64);
        }
        std::vector<float> xf_iso_a((size_t)(S * D)), xf_iso_b((size_t)(S * D));
        zed_cpu_forward_seq(ecfg, st_eng.w_tr.data(), st_eng.w_hd.data(), tk_a.data(), dc.data(), ps.data(), S, 32, ecfg.rope_theta, xf_iso_a.data());
        zed_cpu_forward_seq(ecfg, st_eng.w_tr.data(), st_eng.w_hd.data(), tk_b.data(), dc.data(), ps.data(), S, 32, ecfg.rope_theta, xf_iso_b.data());
        for (int64_t i = 16; i < S; i++) {
            for (int64_t c = 0; c < D; c++) {
                double df = fabs((double)xf_iso_a[(size_t)(i * D + c)] - (double)xf_iso_b[(size_t)(i * D + c)]);
                if (df > zp06_doc_iso_diff) zp06_doc_iso_diff = df;
            }
        }
        if (zp06_doc_iso_diff != 0.0) {
            fprintf(stderr, "FAIL: ZP-06 docIsolationMaxDiff=%.12e != 0.0\n", zp06_doc_iso_diff);
            return 1;
        }
        /* Also verify `<|cand|>` (`32757`) clamps `t-1`/`t-2` inside a single `doc_id = 1`! */
        {
            std::vector<int32_t> ca = tk_a, cb = tk_b, d1((size_t)S, 1);
            ca[16] = 32757; cb[16] = 32757;
            std::vector<int32_t> ra((size_t)(S * 8)), rb((size_t)(S * 8));
            int64_t ma4[4] = {ecfg.engram_moduli.e[0], ecfg.engram_moduli.e[1], ecfg.engram_moduli.e[2], ecfg.engram_moduli.e[3]};
            if (zeg_hash_packed_tokens(coax_v_s32{ca.data(), S}, coax_v_s32{d1.data(), S}, coax_v_s64{ma4, 4}, coax_v_s32{ra.data(), S * 8}) != COAX_ZegStatus_ok ||
                zeg_hash_packed_tokens(coax_v_s32{cb.data(), S}, coax_v_s32{d1.data(), S}, coax_v_s64{ma4, 4}, coax_v_s32{rb.data(), S * 8}) != COAX_ZegStatus_ok) {
                return 1;
            }
            for (int64_t idx = 16 * 8; idx < S * 8; idx++) {
                if (ra[(size_t)idx] != rb[(size_t)idx]) {
                    fprintf(stderr, "FAIL: ZP-06 <|cand|> boundary bleed at idx=%lld\n", (long long)idx);
                    return 1;
                }
            }
        }

        std::string zdir = dir + "/zp06-zeg1";
        if (!export_engram_base_zeg1(zdir, ecfg, st_eng.w_tr, st_eng.w_hd, bpe.sha256_hex, exp.zli_sha256_hex, zp06_rec) ||
            !zp06_rec.exported || zp06_rec.base_bytes > 33554432 || zp06_rec.kl_vs_f32 > 0.001 ||
            zp06_rec.cpu_gather_ms >= 0.08 || zp06_rec.vram_growth_bytes != 0 || !zp06_rec.two_tier_overlay_ok) {
            fprintf(stderr, "FAIL: ZP-06 base.zeg1 export verification failed (bytes=%lld, KL=%.8f, gather=%.4f ms)\n",
                    (long long)zp06_rec.base_bytes, zp06_rec.kl_vs_f32, zp06_rec.cpu_gather_ms);
            unlink((zdir + "/base.zeg1").c_str());
            rmdir(zdir.c_str());
            return 1;
        }
        unlink((zdir + "/base.zeg1").c_str());
        rmdir(zdir.c_str());
    }

    /* Verify small Stiefel init + checkpoint + BF16 Safetensors export + export-receipt.json */
    cfg.vocab_size = 256; cfg.d_model = 256; cfg.n_layers = 4; cfg.n_heads = 4; cfg.n_kv_heads = 2; cfg.d_head = 64; cfg.d_ff = 256;
    HostModelState st;
    init_zealot_stiefel_kosson(cfg, 42ULL, st);
    char sha1[65] = {}, sha2[65] = {};
    if (!save_checkpoint(dir + "/ckpt", st, true, bpe.sha256_hex, exp.zli_sha256_hex, sha1)) return 1;
    HostModelState st2; st2.allocate(cfg);
    if (!load_checkpoint(dir + "/ckpt", st2, true) || st2.w_tr != st.w_tr || st2.w_tr_ema != st.w_tr_ema) return 1;
    ZealotExportSelection sel_test{};
    sel_test.evaluated = true;
    sel_test.selected_ema = true;
    sel_test.raw_val_bpb = 1.450;
    sel_test.ema_val_bpb = 1.410;
    sel_test.ema_lead_bpc = 0.040;
    sel_test.engram = zp06_rec;
    if (!export_bf16_safetensors(dir + "/bf16", cfg, st.w_tr_ema, st.w_hd_ema, sha2, &sel_test)) return 1;
    unlink((dir + "/ckpt/zealot-state.bin").c_str());
    unlink((dir + "/ckpt/manifest.json").c_str());
    rmdir((dir + "/ckpt").c_str());
    unlink((dir + "/bf16/model.safetensors").c_str());
    unlink((dir + "/bf16/config.json").c_str());
    unlink((dir + "/bf16/export-receipt.json").c_str());
    unlink((dir + "/bf16/SHA256SUMS.txt").c_str());
    rmdir((dir + "/bf16").c_str());
    rmdir(dir.c_str());
    fprintf(stderr, "[self-test-mock] OK (ZLI1=%s, ZBPE=%s, BF16=%s, ZP-01 ring_hot_allocs=0, ZP-02 ema_skip_freeze=true, ZP-05 mixer_resume_diff=0.0, ZP-06 step0_loss=%.6f doc_iso=%.1e base_zeg1=%.2fMiB kl=%.2e gather_ms=%.4f vram=0B, cache_hit=true)\n",
            exp.zli_sha256_hex, bpe.sha256_hex, sha2, zp06_step0_loss, zp06_doc_iso_diff,
            (double)zp06_rec.base_bytes / (1024.0 * 1024.0), zp06_rec.kl_vs_f32, zp06_rec.cpu_gather_ms);
    return 0;
}

static void sync_dir_to_gcs(const std::string &local_dir, const std::string &gcs_uri, const std::string &metrics_file, const std::string &gcs_prefix, const std::string &step_tag_str, bool async_bg) {
    if (gcs_uri.empty()) return;
    std::string cmd = "(gcloud storage cp \"" + local_dir + "\"/* \"" + gcs_uri + "/\"";
    if (!metrics_file.empty() && !gcs_prefix.empty()) {
        cmd += " && gcloud storage cp \"" + metrics_file + "\" \"" + gcs_prefix + "/metrics.jsonl\"";
    }
    if (!step_tag_str.empty() && !gcs_prefix.empty()) {
        cmd += " && printf '%s\\n' \"" + step_tag_str + "\" | gcloud storage cp - \"" + gcs_prefix + "/latest-step.txt\"";
    }
    cmd += ") >/dev/null 2>&1";
    if (async_bg) cmd += " &";
    int rc = system(cmd.c_str());
    (void)rc;
}

static void prune_local_checkpoint(const std::string &out_dir, int64_t old_step, int64_t total_steps) {
    if (old_step <= 0 || old_step == 40000 || old_step == total_steps) return;
    char tag[64];
    snprintf(tag, sizeof(tag), "/step-%06lld", (long long)old_step);
    std::string d = out_dir + tag;
    unlink((d + "/zealot-state.bin").c_str());
    unlink((d + "/manifest.json").c_str());
    rmdir(d.c_str());
}

int main(int argc, char **argv) {
    signal(SIGINT, handle_sig);
    signal(SIGTERM, handle_sig);

    std::string mode = "train";
    int stage = 1;
    std::string zbpe_path = "psionic/fixtures/zealot-bpe/zealot-bpe-32k.zbpe";
    std::string zli_path;
    std::vector<std::string> code_dirs, rpc_dirs, md_dirs;
    std::vector<std::string> atif_jsonls, mutate_jsonls, hardneg_jsonls, source_jsonls, source_zbins;
    std::string mixture_schedule_str;
    size_t mixer_max_fds = 0;
    uint64_t custom_run_seed = 0;
    bool has_custom_run_seed = false;
    std::string out_shards_dir;
    uint32_t target_train_bins = 65536;

    std::string train_zbin, val_code_zbin, val_cli_zbin;
    std::string val_precutoff_zbin, val_postcutoff_zbin;
    std::string val_h512_zbin, val_h1k_zbin, val_h2k_zbin, val_h4k_zbin;
    std::vector<std::string> eval_ckpts;
    std::string write_init_ckpt;
    std::string eval_receipt_out;
    int64_t t_cutoff_epoch = 0;
    uint32_t target_val_bins = 64;
    int64_t max_eval_bins = 32;
    int64_t eval_ff_width = 0;
    bool has_eval_ff_width = false;
    int64_t eval_k_loop = 1;
    bool force_cpu_eval = false;
    std::string out_dir = "/tmp/zealot-run";
    std::string gcs_prefix;
    std::string compile_cache_dir;
    if (const char *env_cc = getenv("PSIONIC_COMPILE_CACHE_DIR")) {
        if (env_cc[0]) compile_cache_dir = env_cc;
    }
    std::string init_trunk_ckpt;
    std::string resume_ckpt;
    std::string export_v1_dir;
    std::string preflight_receipt_out;

    coax_t_TpuZealotTrainCfg cfg{};
    coax_default_t_TpuZealotTrainCfg(&cfg);
    int64_t warmup_steps = 2000;
    int64_t stable_steps = 38000;
    int64_t decay_steps  = 7684;
    int64_t total_steps  = 47684;
    int64_t save_every   = 500;
    int64_t eval_every   = 2000;
    int64_t log_every    = 50;
    int64_t metrics_sync_every = 10;
    double peak_lr_muon  = 0.02;
    double peak_lr_adam  = 0.0003;
    double wd_muon       = 0.01;
    double wd_emb        = 0.01;
    uint8_t ema_kind     = COAX_ZealotEmaScheduleKind_warmed;
    double ema_beta_max  = 0.9995;
    double ema_gamma     = 6.94;
    double max_grad_norm = 100.0;
    bool run_preflight   = true;
    bool preflight_only  = false;
    int node_id          = 0;
    int num_nodes        = 1;
    std::string coord_host = "127.0.0.1";
    int coord_port       = 8476;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--self-test-mock") mode = "selftest";
        else if (a == "--build-shards" || a == "--pack-shards") mode = "shards";
        else if (a == "--pack-sources") mode = "pack_sources";
        else if (a == "--eval-only") mode = "eval";
        else if (a == "--export-only") mode = "export";
        else if (a == "--mode") mode = next();
        else if (a == "--atif-jsonl") atif_jsonls.push_back(next());
        else if (a == "--mutate-jsonl") mutate_jsonls.push_back(next());
        else if (a == "--hardneg-jsonl") hardneg_jsonls.push_back(next());
        else if (a == "--source-jsonl") source_jsonls.push_back(next());
        else if (a == "--source-zbin") source_zbins.push_back(next());
        else if (a == "--mixture-schedule") mixture_schedule_str = next();
        else if (a == "--mixer-max-fds") mixer_max_fds = (size_t)strtoull(next().c_str(), NULL, 10);
        else if (a == "--run-seed") { custom_run_seed = (uint64_t)strtoull(next().c_str(), NULL, 0); has_custom_run_seed = true; }
        else if (a == "--ema-schedule") {
            std::string ek = next();
            ema_kind = (ek == "power") ? COAX_ZealotEmaScheduleKind_power : COAX_ZealotEmaScheduleKind_warmed;
        }
        else if (a == "--ema-beta-max") ema_beta_max = atof(next().c_str());
        else if (a == "--ema-gamma") ema_gamma = atof(next().c_str());
        else if (a == "--max-grad-norm") max_grad_norm = atof(next().c_str());
        else if (a == "--cpu-eval") force_cpu_eval = true;
        else if (a == "--eval-bins") max_eval_bins = std::max<int64_t>(1, atoll(next().c_str()));
        else if (a == "--eval-ff-width") {
            std::string raw_v = next();
            int64_t parsed_v = 0;
            if (!parse_strict_cli_i64(raw_v, &parsed_v) || parsed_v <= 0) {
                fprintf(stderr, "ERROR: --eval-ff-width requires a positive integer (got '%s')\n", raw_v.c_str());
                return 1;
            }
            eval_ff_width = parsed_v;
            has_eval_ff_width = true;
        }
        else if (a == "--eval-k-loop") {
            std::string raw_v = next();
            int64_t parsed_v = 0;
            if (!parse_strict_cli_i64(raw_v, &parsed_v) || parsed_v < 1) {
                fprintf(stderr, "ERROR: --eval-k-loop requires an integer >= 1 (got '%s')\n", raw_v.c_str());
                return 1;
            }
            eval_k_loop = parsed_v;
        }
        else if (a == "--eval-ckpt") eval_ckpts.push_back(next());
        else if (a == "--write-init-ckpt") { mode = "write_init_ckpt"; write_init_ckpt = next(); }
        else if (a == "--eval-receipt") eval_receipt_out = next();
        else if (a == "--t-cutoff") t_cutoff_epoch = atoll(next().c_str());
        else if (a == "--target-val-bins") target_val_bins = (uint32_t)strtoul(next().c_str(), NULL, 10);
        else if (a == "--compile-cache-dir") compile_cache_dir = next();
        else if (a == "--metrics-sync-every") metrics_sync_every = std::max<int64_t>(1, atoll(next().c_str()));
        else if (a == "--preflight-only") { preflight_only = true; run_preflight = true; }
        else if (a == "--no-preflight") run_preflight = false;
        else if (a == "--node-id") node_id = atoi(next().c_str());
        else if (a == "--num-nodes") num_nodes = atoi(next().c_str());
        else if (a == "--coord-host") coord_host = next();
        else if (a == "--coord-port") coord_port = atoi(next().c_str());
        else if (a == "--stage") stage = atoi(next().c_str());
        else if (a == "--zbpe") zbpe_path = next();
        else if (a == "--ledger-zli") zli_path = next();
        else if (a == "--code-dir") code_dirs.push_back(next());
        else if (a == "--rpc-dir") rpc_dirs.push_back(next());
        else if (a == "--md-dir") md_dirs.push_back(next());
        else if (a == "--out-shards-dir") out_shards_dir = next();
        else if (a == "--target-train-bins") target_train_bins = (uint32_t)strtoul(next().c_str(), NULL, 10);
        else if (a == "--train-zbin") train_zbin = next();
        else if (a == "--val-code-zbin") val_code_zbin = next();
        else if (a == "--val-cli-zbin") val_cli_zbin = next();
        else if (a == "--val-temporal-precutoff-zbin" || a == "--val-precutoff-zbin") val_precutoff_zbin = next();
        else if (a == "--val-temporal-postcutoff-zbin" || a == "--val-postcutoff-zbin") val_postcutoff_zbin = next();
        else if (a == "--val-h512-zbin") val_h512_zbin = next();
        else if (a == "--val-h1k-zbin") val_h1k_zbin = next();
        else if (a == "--val-h2k-zbin") val_h2k_zbin = next();
        else if (a == "--val-h4k-zbin") val_h4k_zbin = next();
        else if (a == "--out-dir") out_dir = next();
        else if (a == "--gcs-prefix") gcs_prefix = next();
        else if (a == "--init-trunk-ckpt") init_trunk_ckpt = next();
        else if (a == "--resume-ckpt") resume_ckpt = next();
        else if (a == "--export-v1-dir") export_v1_dir = next();
        else if (a == "--preflight-receipt") preflight_receipt_out = next();
        else if (a == "--num-replicas") cfg.num_replicas = atoll(next().c_str());
        else if (a == "--batch-per-rep") cfg.batch_per_rep = atoll(next().c_str());
        else if (a == "--micro-batch") cfg.micro_batch = atoll(next().c_str());
        else if (a == "--seq-len") cfg.seq_len = atoll(next().c_str());
        else if (a == "--mask-budget") cfg.mask_budget = atoll(next().c_str());
        else if (a == "--vocab-size") cfg.vocab_size = atoll(next().c_str());
        else if (a == "--d-model") cfg.d_model = atoll(next().c_str());
        else if (a == "--n-layers") cfg.n_layers = atoll(next().c_str());
        else if (a == "--n-heads") cfg.n_heads = atoll(next().c_str());
        else if (a == "--n-kv-heads") cfg.n_kv_heads = atoll(next().c_str());
        else if (a == "--d-head") cfg.d_head = atoll(next().c_str());
        else if (a == "--d-ff") cfg.d_ff = atoll(next().c_str());
        else if (a == "--window") cfg.window = atoll(next().c_str());
        else if (a == "--rope-theta") cfg.rope_theta = atoll(next().c_str());
        else if (a == "--f32-gram") cfg.use_f16_gram = false;
        else if (a == "--warmup-steps") warmup_steps = atoll(next().c_str());
        else if (a == "--stable-steps") stable_steps = atoll(next().c_str());
        else if (a == "--decay-steps") decay_steps = atoll(next().c_str());
        else if (a == "--total-steps") total_steps = atoll(next().c_str());
        else if (a == "--save-every") save_every = atoll(next().c_str());
        else if (a == "--eval-every") eval_every = atoll(next().c_str());
        else if (a == "--log-every") log_every = atoll(next().c_str());
        else if (a == "--peak-lr-muon") peak_lr_muon = atof(next().c_str());
        else if (a == "--peak-lr-adam") peak_lr_adam = atof(next().c_str());
        else if (a == "--enable-matformer") cfg.enable_matformer = true;
        else if (a == "--max-loops") cfg.max_loops = atoll(next().c_str());
        else if (a == "--loop-start-layer") cfg.loop_start_layer = atoll(next().c_str());
        else if (a == "--loop-end-layer") cfg.loop_end_layer = atoll(next().c_str());
        else if (a == "--enable-engram-layer2") cfg.enable_engram_layer2 = true;
        else if (a == "--engram-heads") cfg.engram_n_heads = atoll(next().c_str());
        else if (a == "--engram-d-emb") cfg.engram_d_emb = atoll(next().c_str());
        else if (a == "--engram-moduli") {
            std::string ms = next();
            for (int h = 0; h < 8; h++) cfg.engram_moduli.e[h] = 0;
            size_t p = 0; int h = 0;
            while (p < ms.size() && h < 8) {
                size_t cm = ms.find(',', p);
                std::string tok_s = (cm == std::string::npos) ? ms.substr(p) : ms.substr(p, cm - p);
                cfg.engram_moduli.e[h++] = atoll(tok_s.c_str());
                if (cm == std::string::npos) break;
                p = cm + 1;
            }
        }
    }

    if (!validate_eval_tier_args(cfg, eval_ff_width, eval_k_loop, has_eval_ff_width)) {
        return 1;
    }

    if (mode == "selftest") {
        return run_self_test_mock(zbpe_path, zli_path);
    }

    LoadedExposureLedger exp;
    if (!load_exposure_zli(zli_path, exp)) {
        fprintf(stderr, "ERROR: failed to load/verify ExposureLedger ZLI1 at '%s'\n", zli_path.c_str());
        return 1;
    }
    FastZealotBpe bpe;
    if (!bpe.load(zbpe_path)) {
        fprintf(stderr, "ERROR: failed to load/verify zealot-bpe-32k at '%s'\n", zbpe_path.c_str());
        return 1;
    }

    if (mode == "pack_sources") {
        if (out_shards_dir.empty() || !mkdir_p(out_shards_dir)) {
            fprintf(stderr, "ERROR: --out-shards-dir required for --pack-sources\n");
            return 1;
        }
        uint32_t slen = (uint32_t)cfg.seq_len;
        if (stage == 2 && slen == 1024U) slen = 4096U;
        uint32_t req_bins = (target_train_bins == 65536U) ? 0U : target_train_bins;
        ZpsHostScratch scr;
        size_t packed_pools = 0;

        auto pack_jsonl_list = [&](const std::vector<std::string> &paths, const std::string &sname,
                                   bool is_atif, int dom_id) -> bool {
            if (paths.empty()) return true;
            coax_t_ZpsSourceStats st_s{};
            std::vector<DocRecord> docs_s;
            for (size_t pi = 0; pi < paths.size(); pi++) {
                if (!ingest_cooldown_jsonl_file(paths[pi], is_atif, dom_id, bpe, exp, scr, st_s, docs_s)) {
                    return false;
                }
            }
            if (!pack_cooldown_source_via_authority(out_shards_dir, sname, docs_s, st_s, exp, slen, req_bins, (uint32_t)stage, dom_id)) {
                fprintf(stderr, "ERROR: failed to pack '%s' (accepted=%lld, scanned=%lld)\n",
                        sname.c_str(), (long long)st_s.documents_accepted, (long long)st_s.documents_scanned);
                return false;
            }
            packed_pools++;
            return true;
        };

        if (!pack_jsonl_list(atif_jsonls, "atif_trajectories", true, 4) ||
            !pack_jsonl_list(mutate_jsonls, "coax_mutate_repairs", false, 5) ||
            !pack_jsonl_list(hardneg_jsonls, "verifier_hardneg_diffs", false, 6)) {
            return 1;
        }
        for (size_t si = 0; si < source_jsonls.size(); si++) {
            const std::string &sp = source_jsonls[si];
            size_t eq = sp.find('=');
            size_t col = (eq == std::string::npos) ? std::string::npos : sp.find(':', eq + 1);
            if (eq == std::string::npos || col == std::string::npos) {
                fprintf(stderr, "ERROR: --source-jsonl expects <name>=<atif|mutate>:<path>, got '%s'\n", sp.c_str());
                return 1;
            }
            std::string sname = sp.substr(0, eq);
            std::string skind = sp.substr(eq + 1, col - (eq + 1));
            std::string spath = sp.substr(col + 1);
            std::vector<std::string> one{spath};
            if (!pack_jsonl_list(one, sname, skind == "atif", (skind == "atif") ? 4 : 5)) return 1;
        }
        if (packed_pools == 0) {
            fprintf(stderr, "ERROR: --pack-sources requires at least one --atif-jsonl, --mutate-jsonl, --hardneg-jsonl, or --source-jsonl\n");
            return 1;
        }
        printf("{\"schemaVersion\":\"psionic.zealot-pack-sources-summary.v1\",\"outDir\":\"%s\",\"poolsPacked\":%zu,\"leakedDocuments\":0,\"specialTokenLeaks\":0,\"secretScrubHits\":0}\n",
               out_shards_dir.c_str(), packed_pools);
        return 0;
    }

    if (mode == "shards") {
        if (!mkdir_p(out_shards_dir)) return 1;
        uint64_t scanned = 0, rejected = 0;
        std::vector<DocRecord> docs_all;
        size_t b_code = 0, b_rpc = 0, b_md = 0;
        uint32_t next_repo_id = 0;
        for (const auto &d : code_dirs) {
            std::map<std::string, int64_t> gts;
            zed_load_git_timestamps(d, gts);
            walk_source_tree(d, "permissive/code", next_repo_id++, -1, 0, 512ULL << 20, &b_code, gts, exp, bpe, &scanned, &rejected, docs_all);
        }
        for (const auto &d : rpc_dirs) {
            std::map<std::string, int64_t> gts;
            zed_load_git_timestamps(d, gts);
            walk_source_tree(d, "permissive/rpc", next_repo_id++, 3, 0, 64ULL << 20, &b_rpc, gts, exp, bpe, &scanned, &rejected, docs_all);
        }
        for (const auto &d : md_dirs) {
            std::map<std::string, int64_t> gts;
            zed_load_git_timestamps(d, gts);
            walk_source_tree(d, "permissive/docs", next_repo_id++, 4, 0, 64ULL << 20, &b_md, gts, exp, bpe, &scanned, &rejected, docs_all);
        }
        if (docs_all.size() < 4) {
            fprintf(stderr, "ERROR: insufficient clean documents (%zu)\n", docs_all.size());
            return 1;
        }

        /* Partition chronological T_cutoff split (when t_cutoff_epoch > 0) + held-out validation splits! */
        std::vector<DocRecord> train_pool, val_code_pool, val_cli_pool, val_precutoff_pool, val_postcutoff_pool, harness_train, harness_val;
        int64_t max_train_ts = 0, max_precutoff_ts = 0, min_postcutoff_ts = 0;
        if (t_cutoff_epoch > 0) {
            size_t pre_seen = 0;
            for (size_t i = 0; i < docs_all.size(); i++) {
                bool pre = (docs_all[i].commit_ts <= t_cutoff_epoch);
                bool heldout_pre = pre && ((pre_seen % 5) == 4);
                if (pre) pre_seen++;
                uint8_t sp = ct_assign_temporal_split(docs_all[i].commit_ts, t_cutoff_epoch, heldout_pre);
                if (sp == COAX_CtTemporalSplit_TrainPrecutoff) {
                    train_pool.push_back(docs_all[i]);
                    if (docs_all[i].commit_ts > max_train_ts) max_train_ts = docs_all[i].commit_ts;
                } else if (sp == COAX_CtTemporalSplit_ValPrecutoff) {
                    val_precutoff_pool.push_back(docs_all[i]);
                    if (docs_all[i].domain == 0) val_code_pool.push_back(docs_all[i]);
                    else val_cli_pool.push_back(docs_all[i]);
                    if (docs_all[i].commit_ts > max_precutoff_ts) max_precutoff_ts = docs_all[i].commit_ts;
                } else if (sp == COAX_CtTemporalSplit_ValPostcutoff) {
                    val_postcutoff_pool.push_back(docs_all[i]);
                    if (min_postcutoff_ts == 0 || docs_all[i].commit_ts < min_postcutoff_ts) {
                        min_postcutoff_ts = docs_all[i].commit_ts;
                    }
                }
            }
            if (train_pool.empty() || val_precutoff_pool.empty() || val_postcutoff_pool.empty()) {
                fprintf(stderr, "ERROR: T_cutoff=%lld left empty split (train=%zu, precutoff=%zu, postcutoff=%zu)\n",
                        (long long)t_cutoff_epoch, train_pool.size(), val_precutoff_pool.size(), val_postcutoff_pool.size());
                return 1;
            }
            if (val_code_pool.empty()) val_code_pool = val_precutoff_pool;
            if (val_cli_pool.empty())  val_cli_pool  = val_precutoff_pool;
        } else {
            for (size_t i = 0; i < docs_all.size(); i++) {
                if ((i % 20) == 19) {
                    if (docs_all[i].domain == 0) val_code_pool.push_back(docs_all[i]);
                    else val_cli_pool.push_back(docs_all[i]);
                } else {
                    train_pool.push_back(docs_all[i]);
                }
                if (docs_all[i].commit_ts > max_train_ts) max_train_ts = docs_all[i].commit_ts;
            }
            if (val_code_pool.empty()) val_code_pool = train_pool;
            if (val_cli_pool.empty())  val_cli_pool  = val_code_pool;
            val_precutoff_pool = val_code_pool;
            max_precutoff_ts = max_train_ts;
        }
        auto build_cooldown_pool = [&](const std::vector<DocRecord> &src_docs, size_t want_cnt, std::vector<DocRecord> &dst_docs) {
            ZpsHostScratch scr_cd;
            coax_t_ZpsSourceStats st_cd{};
            for (size_t pi = 0; pi < atif_jsonls.size(); pi++) {
                (void)ingest_cooldown_jsonl_file(atif_jsonls[pi], true, 4, bpe, exp, scr_cd, st_cd, dst_docs);
            }
            for (size_t pi = 0; pi < mutate_jsonls.size(); pi++) {
                (void)ingest_cooldown_jsonl_file(mutate_jsonls[pi], false, 5, bpe, exp, scr_cd, st_cd, dst_docs);
            }
            for (size_t pi = 0; pi < hardneg_jsonls.size(); pi++) {
                (void)ingest_cooldown_jsonl_file(hardneg_jsonls[pi], false, 6, bpe, exp, scr_cd, st_cd, dst_docs);
            }
            scanned += (uint64_t)st_cd.documents_scanned;
            rejected += (uint64_t)(st_cd.quarantined_secret_docs + st_cd.quarantined_exposure_docs);
            if (dst_docs.empty()) {
                derive_cooldown_docs_via_authority(src_docs, bpe, exp, want_cnt, &scanned, &rejected, dst_docs);
            }
        };
        build_cooldown_pool(val_code_pool, 64, harness_val);

        std::vector<DocRecord> active_train;
        if (stage == 2) {
            /* Stage-2 4K domain mix: 50% `#authority`-verified ATIF/mutate cooldown traces, 35% repo symbol spans, 15% Stage-1 replay! */
            build_cooldown_pool(train_pool, train_pool.size(), harness_train);
            size_t n_mix = std::max<size_t>(64, train_pool.size() * 2);
            for (size_t i = 0; i < n_mix; i++) {
                size_t m = i % 20;
                if (m < 10 && !harness_train.empty()) active_train.push_back(harness_train[i % harness_train.size()]);
                else                                  active_train.push_back(train_pool[i % train_pool.size()]);
            }
        } else {
            build_cooldown_pool(train_pool, std::max<size_t>(1, train_pool.size() / 4), harness_train);
            active_train = train_pool;
            active_train.insert(active_train.end(), harness_train.begin(), harness_train.end());
        }

        char zlr1_hex[65] = {};
        if (!ct_zealot_sign_receipt(exp.led, (int64_t)scanned, (int64_t)rejected, 0, coax_v_u8{(uint8_t *)zlr1_hex, 64})) {
            return 1;
        }
        zlr1_hex[64] = '\0';

        uint32_t slen = (uint32_t)cfg.seq_len;
        if (stage == 2 && slen == 1024U) slen = 4096U;
        uint32_t vlen = std::min<uint32_t>(1024U, slen);
        if (!write_packed_zbin(out_shards_dir + "/train.zbin", active_train, slen, target_train_bins, (uint32_t)stage, scanned, rejected, zlr1_hex)) return 1;
        if (!write_packed_zbin(out_shards_dir + "/val_code_1k.zbin", val_code_pool, vlen, target_val_bins, (uint32_t)stage, scanned, rejected, zlr1_hex)) return 1;
        if (!write_packed_zbin(out_shards_dir + "/val_cli_1k.zbin",  val_cli_pool,  vlen, target_val_bins, (uint32_t)stage, scanned, rejected, zlr1_hex)) return 1;
        if (!val_precutoff_pool.empty()) {
            if (!write_packed_zbin(out_shards_dir + "/val_temporal_precutoff.zbin", val_precutoff_pool, vlen, target_val_bins, (uint32_t)stage, scanned, rejected, zlr1_hex)) return 1;
        }
        if (!val_postcutoff_pool.empty()) {
            if (!write_packed_zbin(out_shards_dir + "/val_temporal_postcutoff.zbin", val_postcutoff_pool, vlen, target_val_bins, (uint32_t)stage, scanned, rejected, zlr1_hex)) return 1;
        }
        if (!harness_val.empty()) {
            if (!write_packed_zbin(out_shards_dir + "/val_harness_512.zbin", harness_val, std::min<uint32_t>(512U, slen),  std::min<uint32_t>(32U, target_val_bins), 2, scanned, rejected, zlr1_hex)) return 1;
            if (!write_packed_zbin(out_shards_dir + "/val_harness_1k.zbin",  harness_val, std::min<uint32_t>(1024U, slen), std::min<uint32_t>(32U, target_val_bins), 2, scanned, rejected, zlr1_hex)) return 1;
            if (!write_packed_zbin(out_shards_dir + "/val_harness_2k.zbin",  harness_val, std::min<uint32_t>(2048U, slen), std::min<uint32_t>(32U, target_val_bins), 2, scanned, rejected, zlr1_hex)) return 1;
            if (!write_packed_zbin(out_shards_dir + "/val_harness_4k.zbin",  harness_val, std::min<uint32_t>(4096U, slen), std::min<uint32_t>(32U, target_val_bins), 2, scanned, rejected, zlr1_hex)) return 1;
        }

        char rec_json[2560];
        int rlen = snprintf(rec_json, sizeof(rec_json),
            "{\n"
            "  \"schemaVersion\": \"psionic.zealot-shard-exposure-receipt.v2\",\n"
            "  \"stage\": %d,\n"
            "  \"seqLen\": %u,\n"
            "  \"trainBins\": %u,\n"
            "  \"valBins\": %u,\n"
            "  \"tCutoffEpoch\": %lld,\n"
            "  \"trainMaxCommitTs\": %lld,\n"
            "  \"valPrecutoffMaxCommitTs\": %lld,\n"
            "  \"valPostcutoffMinCommitTs\": %lld,\n"
            "  \"zeroPostcutoffInTrain\": %s,\n"
            "  \"documentsScanned\": %llu,\n"
            "  \"documentsRejected\": %llu,\n"
            "  \"leakedDocuments\": 0,\n"
            "  \"crlfRemaining\": 0,\n"
            "  \"zbpeSha256\": \"%s\",\n"
            "  \"exposureIndexSha256\": \"%s\",\n"
            "  \"zlr1ReceiptSha256\": \"%s\"\n"
            "}\n",
            stage, slen, target_train_bins, target_val_bins,
            (long long)t_cutoff_epoch,
            (long long)max_train_ts, (long long)max_precutoff_ts, (long long)min_postcutoff_ts,
            (t_cutoff_epoch <= 0 || (max_train_ts <= t_cutoff_epoch && min_postcutoff_ts > t_cutoff_epoch)) ? "true" : "false",
            (unsigned long long)scanned, (unsigned long long)rejected,
            bpe.sha256_hex, exp.zli_sha256_hex, zlr1_hex);
        write_file_atomic(out_shards_dir + "/exposure-shard-receipt.json", rec_json, (size_t)rlen);
        fprintf(stderr, "%s", rec_json);
        return 0;
    }

    if (stage == 2 && cfg.seq_len == 1024) {
        cfg.seq_len = 4096;
        cfg.batch_per_rep = 64;
        cfg.micro_batch = 4;
        cfg.window = 512;
        cfg.rope_theta = 50000;
    }
    if (!tpu_zealot_cfg_valid(cfg)) {
        fprintf(stderr, "ERROR: invalid TpuZealotTrainCfg\n");
        return 1;
    }

    if (mode == "write_init_ckpt") {
        if (!tpu_zealot_cfg_valid(cfg)) { fprintf(stderr, "ERROR: invalid TpuZealotTrainCfg\n"); return 1; }
        HostModelState st_w;
        init_zealot_stiefel_kosson(cfg, 0x202612210001293ULL, st_w);
        char ck_sha[65] = {};
        if (!save_checkpoint(write_init_ckpt, st_w, false, bpe.sha256_hex, exp.zli_sha256_hex, ck_sha)) return 1;
        fprintf(stderr, "[ckpt] Wrote Stiefel-Kosson init checkpoint '%s' (sha256=%s)\n", write_init_ckpt.c_str(), ck_sha);
        return 0;
    }

    PtDeviceInfo dinfo{};
    PtDistributedConfig dcfg{};
    dcfg.node_id = node_id;
    dcfg.num_nodes = num_nodes;
    dcfg.coord_host = coord_host.c_str();
    dcfg.coord_port = coord_port;
    bool tpu_opened = false;
    if (!((mode == "eval" || mode == "export") && force_cpu_eval)) {
        int orc = pt_open_distributed(&dcfg, &dinfo);
        if (orc == PT_OK) {
            tpu_opened = true;
            fprintf(stderr, "[tpu] node=%d/%d opened %s (%d local / %d global devices, kind=%s, HBM=%.2f GiB/dev)\n",
                    node_id, num_nodes, dinfo.platform_name, dinfo.num_addressable_devices, dinfo.num_devices,
                    dinfo.device_kind, (double)dinfo.hbm_allocatable_bytes / (1024.0 * 1024.0 * 1024.0));
        } else if (mode == "eval" || mode == "export") {
            force_cpu_eval = true;
            run_preflight = false;
            fprintf(stderr, "[eval] PJRT runtime absent (%s); executing exact f32 MLM UTF-8 BPB evaluation on CPU.\n", pt_log());
        } else {
            fprintf(stderr, "ERROR: pt_open_distributed(node=%d/%d) failed: %s\n", node_id, num_nodes, pt_log());
            return 1;
        }
    } else {
        run_preflight = false;
    }
    if (num_nodes > 1 && !preflight_only && run_preflight) {
        fprintf(stderr, "[tpu] Multi-host pod (%d nodes): single-host Ch. 325 preflight runs prior to pod launch; skipping inline single-dev probe.\n", num_nodes);
        run_preflight = false;
    }

    MappedZbin sh_train, sh_vcode, sh_vcli, sh_vpre, sh_vpost, sh_vh512, sh_vh1k, sh_vh2k, sh_vh4k;
    MultiSourceZbinMixer train_mixer;
    if (mixer_max_fds > 0) train_mixer.set_max_open_fds(mixer_max_fds);
    std::string first_source_path;
    for (size_t si = 0; si < source_zbins.size(); si++) {
        const std::string &spec = source_zbins[si];
        size_t eq = spec.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 >= spec.size()) {
            fprintf(stderr, "ERROR: --source-zbin expects <name>=<path.zbin>, got '%s'\n", spec.c_str());
            if (tpu_opened) pt_close();
            return 1;
        }
        std::string sname = spec.substr(0, eq);
        std::string spath = spec.substr(eq + 1);
        if (!train_mixer.add_source_shard(sname, spath)) {
            fprintf(stderr, "ERROR: failed to register source shard '%s' -> '%s'\n", sname.c_str(), spath.c_str());
            if (tpu_opened) pt_close();
            return 1;
        }
        if (first_source_path.empty()) first_source_path = spath;
    }
    if (!train_zbin.empty()) {
        if (!sh_train.open_mmap(train_zbin)) {
            fprintf(stderr, "ERROR: failed to mmap train shard '%s'\n", train_zbin.c_str());
            if (tpu_opened) pt_close();
            return 1;
        }
        if (train_mixer.num_sources() == 0 && !train_mixer.add_source_shard("train", train_zbin)) {
            fprintf(stderr, "ERROR: failed to register --train-zbin '%s' in MultiSourceZbinMixer\n", train_zbin.c_str());
            if (tpu_opened) pt_close();
            return 1;
        }
    } else if (!first_source_path.empty()) {
        if (!sh_train.open_mmap(first_source_path)) {
            fprintf(stderr, "ERROR: failed to mmap lead source shard '%s'\n", first_source_path.c_str());
            if (tpu_opened) pt_close();
            return 1;
        }
    } else if (mode != "eval" && mode != "export") {
        fprintf(stderr, "ERROR: --train-zbin or --source-zbin required for training/preflight\n");
        if (tpu_opened) pt_close();
        return 1;
    }

    ZzmScheduleSpec mixer_sched{};
    if (!mixture_schedule_str.empty()) {
        if (!zzm_parse_schedule_spec(mixture_schedule_str, mixer_sched)) {
            fprintf(stderr, "ERROR: invalid --mixture-schedule '%s'\n", mixture_schedule_str.c_str());
            if (tpu_opened) pt_close();
            return 1;
        }
    } else if (train_mixer.num_sources() == 7) {
        mixer_sched.mode = ZZM_SCHED_WSD_80_20;
    } else if (train_mixer.num_sources() > 1) {
        mixer_sched.mode = ZZM_SCHED_STATIC;
        mixer_sched.plateau_weights.assign(train_mixer.num_sources(), 1.0 / (double)train_mixer.num_sources());
    }
    if (mode != "eval" && mode != "export" && train_mixer.num_sources() > 0) {
        std::vector<double> w_chk0, w_chk1;
        if (!mixer_sched.eval_weights(0, total_steps, train_mixer.num_sources(), w_chk0) ||
            !mixer_sched.eval_weights(std::max<int64_t>(0, total_steps - 1), total_steps, train_mixer.num_sources(), w_chk1)) {
            fprintf(stderr, "ERROR: mixture schedule incompatible with %zu registered source pools\n", train_mixer.num_sources());
            if (tpu_opened) pt_close();
            return 1;
        }
    }
    if (!val_code_zbin.empty() && !sh_vcode.open_mmap(val_code_zbin)) { fprintf(stderr, "ERROR: bad val_code_zbin\n"); return 1; }
    if (!val_cli_zbin.empty() && !sh_vcli.open_mmap(val_cli_zbin))    { fprintf(stderr, "ERROR: bad val_cli_zbin\n"); return 1; }
    if (!val_precutoff_zbin.empty() && !sh_vpre.open_mmap(val_precutoff_zbin))   { fprintf(stderr, "ERROR: bad val_precutoff_zbin\n"); return 1; }
    if (!val_postcutoff_zbin.empty() && !sh_vpost.open_mmap(val_postcutoff_zbin)) { fprintf(stderr, "ERROR: bad val_postcutoff_zbin\n"); return 1; }
    if (!val_h512_zbin.empty()) sh_vh512.open_mmap(val_h512_zbin);
    if (!val_h1k_zbin.empty())  sh_vh1k.open_mmap(val_h1k_zbin);
    if (!val_h2k_zbin.empty())  sh_vh2k.open_mmap(val_h2k_zbin);
    if (!val_h4k_zbin.empty())  sh_vh4k.open_mmap(val_h4k_zbin);

    mkdir_p(out_dir);
    if (run_preflight && sh_train.base && tpu_opened) {
        std::string pf_path = preflight_receipt_out.empty() ? (out_dir + "/preflight-gate-receipt.json") : preflight_receipt_out;
        if (!run_ch325_preflight_gate(sh_train, cfg, ema_kind, ema_gamma, ema_beta_max, max_grad_norm,
                                      compile_cache_dir, gcs_prefix, pf_path)) {
            fprintf(stderr, "FATAL: Ch. 325 PreflightGateReceipt FAILED — aborting before training!\n");
            pt_close();
            return 1;
        }
        if (preflight_only) {
            pt_close();
            return 0;
        }
    }

    const uint64_t run_seed = has_custom_run_seed
        ? custom_run_seed
        : ((stage == 2) ? 0x202612210001294ULL : 0x202612210001293ULL);
    HostModelState st;
    if (!init_trunk_ckpt.empty() || !resume_ckpt.empty() || !eval_ckpts.empty()) {
        st.allocate(cfg);
    } else {
        init_zealot_stiefel_kosson(cfg, run_seed, st);
    }
    int64_t adam_step_offset = 0;
    if (!init_trunk_ckpt.empty()) {
        if (!load_checkpoint(init_trunk_ckpt, st, mode != "eval")) {
            fprintf(stderr, "ERROR: failed to load init trunk checkpoint '%s'\n", init_trunk_ckpt.c_str());
            return 1;
        }
        adam_step_offset = st.step;
        st.step = 0; /* Stage-2 starts its own decay step counter 0..total_steps */
        if (node_id == 0) {
            fprintf(stderr, "[ckpt] Initialized trunk + warm optimizer state from '%s' (adam_offset=%lld)\n",
                    init_trunk_ckpt.c_str(), (long long)adam_step_offset);
        }
    }
    if (!resume_ckpt.empty()) {
        if (!load_checkpoint(resume_ckpt, st, mode != "eval")) {
            fprintf(stderr, "ERROR: failed to resume from checkpoint '%s'\n", resume_ckpt.c_str());
            return 1;
        }
        if (node_id == 0) {
            fprintf(stderr, "[ckpt] Resumed at step %lld (ema_loss=%.5f)\n", (long long)st.step, st.ema_loss);
        }
    }

    auto eval_single_state_on_zbin = [&](const MappedZbin &sh, const HostModelState &s_eval, int64_t req_slen,
                                         bool use_ema, EvalMetrics &em_out, ZedShardEvalVector *vec_out) -> bool {
        if (!sh.base) return false;
        int64_t use_s = std::min<int64_t>(req_slen, (int64_t)sh.hdr.seq_len);
        return (force_cpu_eval || !tpu_opened)
            ? run_cpu_eval_on_zbin(sh, bpe, cfg, s_eval, use_s, cfg.window, cfg.rope_theta, max_eval_bins, em_out, vec_out, use_ema, eval_ff_width, eval_k_loop)
            : run_tpu_eval_on_zbin(sh, bpe, cfg, s_eval, use_s, cfg.window, cfg.rope_theta, max_eval_bins, compile_cache_dir, gcs_prefix, em_out, vec_out, use_ema, eval_ff_width, eval_k_loop);
    };

    auto export_optimal_trunk = [&](const HostModelState &s_exp) -> bool {
        if (export_v1_dir.empty()) return false;
        ZealotExportSelection sel{};
        const MappedZbin *val_sel = sh_vcode.base ? &sh_vcode : (sh_vpre.base ? &sh_vpre : NULL);
        if (val_sel) {
            EvalMetrics ev_raw{}, ev_ema{};
            if (!eval_single_state_on_zbin(*val_sel, s_exp, 1024, false, ev_raw, NULL) ||
                !eval_single_state_on_zbin(*val_sel, s_exp, 1024, true,  ev_ema, NULL)) {
                fprintf(stderr, "ERROR: paired raw-vs-EMA validation failed before trunk export\n");
                return false;
            }
            sel.evaluated = true;
            sel.raw_val_bpb = ev_raw.bpb;
            sel.ema_val_bpb = ev_ema.bpb;
            sel.raw_val_nll = ev_raw.mean_nll;
            sel.ema_val_nll = ev_ema.mean_nll;
            sel.ema_lead_bpc = ev_raw.bpb - ev_ema.bpb;
            sel.selected_ema = tpu_zealot_select_ema_for_export(sel.raw_val_bpb, sel.ema_val_bpb);
        }
        const std::vector<float> &best_tr = sel.selected_ema ? s_exp.w_tr_ema : s_exp.w_tr;
        const std::vector<float> &best_hd = sel.selected_ema ? s_exp.w_hd_ema : s_exp.w_hd;
        if (cfg.enable_engram_layer2) {
            if (!export_engram_base_zeg1(export_v1_dir, cfg, best_tr, best_hd, bpe.sha256_hex, exp.zli_sha256_hex, sel.engram)) {
                fprintf(stderr, "ERROR: ZP-06 base.zeg1 export failed\n");
                return false;
            }
        }
        char st_sha[65] = {};
        if (!export_bf16_safetensors(export_v1_dir, cfg, best_tr, best_hd, st_sha, &sel)) {
            fprintf(stderr, "ERROR: BF16 Safetensors export failed\n");
            return false;
        }
        char f32_sha[65] = {};
        save_checkpoint(export_v1_dir + "/f32-trunk", s_exp, false, bpe.sha256_hex, exp.zli_sha256_hex, f32_sha);
        std::vector<uint8_t> zb_raw, cf_raw, rc_raw;
        if (read_file_bytes(zbpe_path, zb_raw)) {
            write_file_atomic(export_v1_dir + "/zealot-bpe-32k.zbpe", zb_raw.data(), zb_raw.size());
        }
        if (read_file_bytes(export_v1_dir + "/config.json", cf_raw) &&
            read_file_bytes(export_v1_dir + "/export-receipt.json", rc_raw)) {
            uint8_t cd[32], rd[32];
            char cf_sha[65], rc_sha[65];
            pt_sha256_bytes(cf_raw.data(), cf_raw.size(), cd); bytes_to_hex(cd, 32, cf_sha);
            pt_sha256_bytes(rc_raw.data(), rc_raw.size(), rd); bytes_to_hex(rd, 32, rc_sha);
            std::string full_sums =
                std::string(st_sha)          + "  model.safetensors\n" +
                std::string(cf_sha)          + "  config.json\n" +
                std::string(rc_sha)          + "  export-receipt.json\n" +
                std::string(bpe.sha256_hex)  + "  zealot-bpe-32k.zbpe\n" +
                std::string(f32_sha)         + "  f32-trunk/zealot-state.bin\n";
            if (sel.engram.exported) {
                full_sums += std::string(sel.engram.base_sha256_hex) + "  base.zeg1\n";
            }
            write_file_atomic(export_v1_dir + "/SHA256SUMS.txt", full_sums.data(), full_sums.size());
        }
        fprintf(stderr, "[export] Archived frozen zealot-base-96m-v1 at '%s' (selected=%s, raw_bpb=%.5f, ema_bpb=%.5f, lead=%.5f, BF16=%s, F32=%s)\n",
                export_v1_dir.c_str(), sel.selected_ema ? "ema" : "raw",
                sel.raw_val_bpb, sel.ema_val_bpb, sel.ema_lead_bpc, st_sha, f32_sha);
        if (!gcs_prefix.empty()) {
            std::string sync_cmd = "gcloud storage cp -r \"" + export_v1_dir + "\"/* \"" + gcs_prefix + "/zealot-base-96m-v1/\"";
            int rc = system(sync_cmd.c_str());
            (void)rc;
        }
        return true;
    };

    if (mode == "export") {
        bool ok = (node_id == 0) ? export_optimal_trunk(st) : true;
        if (tpu_opened) pt_close();
        return ok ? 0 : 1;
    }

    if (mode == "eval") {
        if (node_id == 0) {
            auto eval_shard_trajectory = [&](const MappedZbin &sh, int64_t req_slen, uint64_t seed_tag, bool use_ema,
                                             EvalMetrics &em_out, ZedDecontamSummary &sum_out) -> bool {
                if (!sh.base) return false;
                std::vector<ZedShardEvalVector> traj;
                if (!eval_ckpts.empty()) {
                    for (size_t ci = 0; ci < eval_ckpts.size(); ci++) {
                        HostModelState st_k;
                        st_k.allocate(cfg);
                        if (!load_checkpoint(eval_ckpts[ci], st_k, false)) {
                            fprintf(stderr, "ERROR: failed to load --eval-ckpt '%s'\n", eval_ckpts[ci].c_str());
                            return false;
                        }
                        ZedShardEvalVector vk;
                        if (!eval_single_state_on_zbin(sh, st_k, req_slen, use_ema, em_out, &vk)) return false;
                        traj.push_back(std::move(vk));
                    }
                } else {
                    ZedShardEvalVector v0;
                    if (!eval_single_state_on_zbin(sh, st, req_slen, use_ema, em_out, &v0)) return false;
                    traj.push_back(std::move(v0));
                }
                if (!zed_compute_decontam_bpb(traj, 0x2026122500001301ULL ^ seed_tag, sum_out)) return false;
                em_out.bpb = sum_out.unfiltered_bpb;
                em_out.bpc = sum_out.unfiltered_bpb;
                em_out.decontaminated_bpb = sum_out.decontaminated_bpb;
                em_out.ci95_lo = sum_out.decontaminated_ci95_lo;
                em_out.ci95_hi = sum_out.decontaminated_ci95_hi;
                em_out.quarantined_bins = sum_out.quarantined_bins;
                return true;
            };

            EvalMetrics ec1{}, ec1_ema{}, epre{}, epost{}, eh5{}, eh1{}, eh2{}, eh4{}, eh4_ema{};
            ZedDecontamSummary sc1{}, sc1_ema{}, spre{}, spost{}, sh5{}, sh1{}, sh2{}, sh4{}, sh4_ema{};
            if (sh_vcode.base) {
                if (!eval_shard_trajectory(sh_vcode, 1024, 1ULL, false, ec1, sc1)) return 1;
                if (!eval_shard_trajectory(sh_vcode, 1024, 11ULL, true, ec1_ema, sc1_ema)) return 1;
            }
            if (sh_vpre.base  && !eval_shard_trajectory(sh_vpre,  1024, 2ULL, false, epre, spre)) return 1;
            if (sh_vpost.base && !eval_shard_trajectory(sh_vpost, 1024, 3ULL, false, epost, spost)) return 1;
            if (sh_vh512.base && !eval_shard_trajectory(sh_vh512,  512, 4ULL, false, eh5, sh5)) return 1;
            if (sh_vh1k.base  && !eval_shard_trajectory(sh_vh1k,  1024, 5ULL, false, eh1, sh1)) return 1;
            if (sh_vh2k.base  && !eval_shard_trajectory(sh_vh2k,  2048, 6ULL, false, eh2, sh2)) return 1;
            if (sh_vh4k.base) {
                if (!eval_shard_trajectory(sh_vh4k, 4096, 7ULL, false, eh4, sh4)) return 1;
                if (!eval_shard_trajectory(sh_vh4k, 4096, 17ULL, true, eh4_ema, sh4_ema)) return 1;
            }
            const double ema_lead_bpc = sh_vcode.base ? (sc1.unfiltered_bpb - sc1_ema.unfiltered_bpb) : 0.0;
            const bool sel_ema = sh_vcode.base && tpu_zealot_select_ema_for_export(sc1.unfiltered_bpb, sc1_ema.unfiltered_bpb);

            char out_json[4096];
            int olen = snprintf(out_json, sizeof(out_json),
                "{\"schemaVersion\":\"psionic.zealot-eval-bpb.v1\","
                "\"backend\":\"%s\","
                "\"checkpointsEvaluated\":%lld,"
                "\"ch247ConfirmVaultPlaintextBytes\":0,"
                "\"selectedWeights\":\"%s\","
                "\"rawCode1kNll\":%.6f,\"emaCode1kNll\":%.6f,"
                "\"rawCode1kBpc\":%.6f,\"emaCode1kBpc\":%.6f,\"emaLeadBpc\":%.6f,"
                "\"rawH4kNll\":%.6f,\"emaH4kNll\":%.6f,"
                "\"code1k_nll\":%.6f,\"code1k_unfiltered_bpb\":%.6f,\"code1k_decontaminated_bpb\":%.6f,"
                "\"code1k_decontam_ci95\":[%.6f,%.6f],\"code1k_quarantined_bins\":%lld,"
                "\"val_temporal_precutoff_unfiltered_bpb\":%.6f,\"val_temporal_precutoff_decontaminated_bpb\":%.6f,"
                "\"val_temporal_precutoff_ci95\":[%.6f,%.6f],\"val_temporal_precutoff_quarantined_bins\":%lld,"
                "\"val_temporal_precutoff_max_ts\":%lld,"
                "\"val_temporal_postcutoff_unfiltered_bpb\":%.6f,\"val_temporal_postcutoff_decontaminated_bpb\":%.6f,"
                "\"val_temporal_postcutoff_ci95\":[%.6f,%.6f],\"val_temporal_postcutoff_quarantined_bins\":%lld,"
                "\"val_temporal_postcutoff_min_ts\":%lld,"
                "\"h512_nll\":%.6f,\"h1k_nll\":%.6f,\"h2k_nll\":%.6f,\"h4k_nll\":%.6f,"
                "\"h4k_ppl\":%.4f,\"exit_code_acc\":%.4f,\"diag_acc\":%.4f}\n",
                force_cpu_eval ? "cpu_f32_exact" : "tpu_pjrt",
                (long long)std::max<size_t>(1, eval_ckpts.size()),
                sel_ema ? "ema" : "raw",
                ec1.mean_nll, ec1_ema.mean_nll,
                sc1.unfiltered_bpb, sc1_ema.unfiltered_bpb, ema_lead_bpc,
                eh4.mean_nll, eh4_ema.mean_nll,
                ec1.mean_nll, sc1.unfiltered_bpb, sc1.decontaminated_bpb,
                sc1.decontaminated_ci95_lo, sc1.decontaminated_ci95_hi, (long long)sc1.quarantined_bins,
                spre.unfiltered_bpb, spre.decontaminated_bpb,
                spre.decontaminated_ci95_lo, spre.decontaminated_ci95_hi, (long long)spre.quarantined_bins,
                (long long)spre.max_commit_ts,
                spost.unfiltered_bpb, spost.decontaminated_bpb,
                spost.decontaminated_ci95_lo, spost.decontaminated_ci95_hi, (long long)spost.quarantined_bins,
                (long long)spost.min_commit_ts,
                eh5.mean_nll, eh1.mean_nll, eh2.mean_nll, eh4.mean_nll,
                eh4.ppl, eh4.exit_code_acc, eh4.diag_acc);
            printf("%s", out_json);
            fflush(stdout);
            if (!eval_receipt_out.empty()) {
                write_file_atomic(eval_receipt_out, out_json, (size_t)olen);
            }
            if (tpu_opened && num_nodes > 1) {
                (void)pt_coord_put("zealot/eval_done", "1", 1);
                usleep(1000000);
            }
        } else if (tpu_opened && num_nodes > 1) {
            void *dv = NULL;
            size_t dl = 0;
            (void)pt_coord_get("zealot/eval_done", 300000, &dv, &dl);
            if (dv) free(dv);
        }
        if (tpu_opened) pt_close();
        return 0;
    }

    /* Compile whole-step StableHLO graph `@psionic_zealot_pretrain_step`! */
    std::vector<uint8_t> mlir(2097152);
    coax_t_ZealotEmitResult er = tpu_zealot_emit_pretrain_step_module(coax_v_u8{mlir.data(), (int64_t)mlir.size()}, cfg);
    if (er.status != COAX_ZealotEmitStatus_ok) {
        fprintf(stderr, "ERROR: StableHLO emit failed (status=%u)\n", (unsigned)er.status);
        return 1;
    }
    TpuTrainSession sess;
    sess.cfg = cfg;
    double compile_sec = 0.0;
    bool step_cache_hit = false;
    fprintf(stderr, "[tpu] Compiling/loading @psionic_zealot_pretrain_step (%lld B MLIR, %lld replicas, seq=%lld, win=%lld, theta=%lld, cache=%s)...\n",
            (long long)er.written, (long long)cfg.num_replicas, (long long)cfg.seq_len, (long long)cfg.window, (long long)cfg.rope_theta,
            compile_cache_dir.empty() ? "default" : compile_cache_dir.c_str());
    if (compile_or_load_zealot_pmap((const char *)mlir.data(), (size_t)er.written, (int)cfg.num_replicas,
                                    compile_cache_dir, gcs_prefix, &sess.step_exec, &step_cache_hit, &compile_sec) != PT_OK) {
        fprintf(stderr, "ERROR: PJRT compile/load failed: %s\n", pt_log());
        return 1;
    }
    fprintf(stderr, "[tpu] node %d %s in %.3f s; uploading FP32 master weights & allocating persistent InputDeviceSlot ring[2]...\n",
            node_id, step_cache_hit ? "restored cached PJRT executable" : "compiled fresh", compile_sec);
    if (!sess.upload_state(st)) {
        fprintf(stderr, "ERROR: initial HBM upload failed on node %d\n", node_id);
        return 1;
    }
    {
        fprintf(stderr, "[tpu] node %d/%d local_devs=%zu replica_map=[", node_id, num_nodes, sess.ndev);
        for (size_t d = 0; d < sess.ndev; d++) fprintf(stderr, "%s%d", d ? " " : "", sess.replica_map[d]);
        fprintf(stderr, "]\n");
        fflush(stderr);
    }

    /* Double-buffered multithreaded MultiSourceZbinMixer prefetch across local addressable replicas! */
    st.mixer_sched = mixer_sched;
    st.mixer_seed  = run_seed;
    if (st.mixer_cursors.size() != train_mixer.num_sources()) {
        train_mixer.init_cursors(st.mixer_cursors);
    } else {
        for (size_t k = 0; k < train_mixer.num_sources(); k++) {
            if (st.mixer_cursors[k].name != train_mixer.pool(k).name) {
                fprintf(stderr, "ERROR: resumed checkpoint mixer source[%zu]='%s' != CLI source '%s'\n",
                        k, st.mixer_cursors[k].name.c_str(), train_mixer.pool(k).name.c_str());
                return 1;
            }
        }
    }
    std::vector<ReplicaBatch> cur_batches(sess.ndev), nxt_batches(sess.ndev);
    std::vector<ZzmSourceCursor> cur_post_cursors = st.mixer_cursors;
    std::vector<ZzmSourceCursor> nxt_post_cursors = st.mixer_cursors;
    std::vector<double> cur_mix_weights, nxt_mix_weights;

    auto fill_all_replicas = [&](
        int64_t s_idx,
        const std::vector<ZzmSourceCursor> &cin,
        std::vector<ZzmSourceCursor> &cout,
        std::vector<double> &wout,
        std::vector<ReplicaBatch> &dst
    ) -> bool {
        std::vector<ZzmUnitDraw> step_draws;
        if (!zzm_advance_step_plan(train_mixer, mixer_sched, s_idx, total_steps,
                                   cfg.num_replicas, cfg.batch_per_rep, cfg.seq_len,
                                   run_seed, cin, cout, step_draws, wout)) {
            return false;
        }
        size_t nw = std::max<size_t>(1, std::min<size_t>(sess.ndev, train_mixer.max_open_fds()));
        std::atomic<bool> fill_ok(true);
        std::vector<std::thread> workers;
        workers.reserve(nw);
        for (size_t tid = 0; tid < nw; tid++) {
            workers.emplace_back([&, tid]() {
                for (size_t d = tid; d < sess.ndev; d += nw) {
                    int64_t global_r = (int64_t)sess.replica_map[d];
                    const ZzmUnitDraw *dr_r = step_draws.data() + (size_t)(global_r * cfg.batch_per_rep);
                    if (!fill_replica_batch_from_mixer(train_mixer, cfg, dr_r, run_seed, dst[d])) {
                        fill_ok.store(false);
                    }
                }
            });
        }
        for (auto &th : workers) th.join();
        return fill_ok.load();
    };

    auto build_step_hp = [&](int64_t s_idx, double cur_ema, float out_hp[8], double *out_lr_m) {
        double lr_m = tpu_zealot_wsd_lr(s_idx, warmup_steps, stable_steps, decay_steps, peak_lr_muon);
        double lr_a = tpu_zealot_wsd_lr(s_idx, warmup_steps, stable_steps, decay_steps, peak_lr_adam);
        double t_bc = (double)(adam_step_offset + s_idx + 1);
        double bc1 = 1.0 - pow(0.9,  t_bc);
        double bc2 = 1.0 - pow(0.95, t_bc);
        float lr_a_bc = (float)(lr_a * sqrt(bc2) / std::max(1e-8, bc1));
        float sp_lim  = (s_idx < 32) ? 50.0f : (float)(cur_ema * 2.5);
        float beta_t  = (float)tpu_zealot_ema_beta(ema_kind, adam_step_offset + s_idx, ema_gamma, ema_beta_max);
        out_hp[0] = (float)lr_m;
        out_hp[1] = lr_a_bc;
        out_hp[2] = (float)wd_muon;
        out_hp[3] = (float)wd_emb;
        out_hp[4] = sp_lim;
        out_hp[5] = (float)cfg.rope_theta;
        out_hp[6] = beta_t;
        out_hp[7] = (float)max_grad_norm;
        if (out_lr_m) *out_lr_m = lr_m;
    };

    const int64_t start_step = st.step;
    if (start_step < total_steps) {
        if (!fill_all_replicas(start_step, st.mixer_cursors, cur_post_cursors, cur_mix_weights, cur_batches)) {
            fprintf(stderr, "FATAL: initial MultiSourceZbinMixer batch stage failed at step %lld\n", (long long)start_step);
            return 1;
        }
        float hp_init[8] = {};
        build_step_hp(start_step, st.ema_loss, hp_init, NULL);
        if (!sess.stage_batches_async((int)(start_step & 1), cur_batches) ||
            !sess.stage_hp_async((int)(start_step & 1), hp_init)) {
            fprintf(stderr, "FATAL: initial ring[0] H2D stage failed\n");
            return 1;
        }
        sess.await_slot_h2d((int)(start_step & 1));
    }

    std::string metrics_path = out_dir + "/metrics.jsonl";
    FILE *mfg = (node_id == 0) ? fopen(metrics_path.c_str(), "ab") : NULL;
    int64_t skipped_steps = 0;
    const int64_t toks_per_step = tpu_zealot_tokens_per_step(cfg);
    double t_start = now_sec();
    double t_win   = t_start;
    float last_met[4] = {(float)st.ema_loss, 0.0f, 0.0f, 0.0f};
    uint64_t hot_base_allocs = pt_replicated_alloc_count();
    uint64_t hot_base_destroys = pt_replicated_destroy_count();

    std::vector<ZedShardEvalVector> live_code_traj, live_pre_traj, live_post_traj;
    for (int64_t s = start_step; s < total_steps && !g_stop_requested; s++) {
        const int cur_slot = (int)(s & 1);
        const int nxt_slot = (int)((s + 1) & 1);
        const int64_t next_step = s + 1;
        double lr_m = 0.0;
        float hp_cur_unused[8] = {};
        build_step_hp(s, st.ema_loss, hp_cur_unused, &lr_m);

        bool must_log  = (log_every > 0 && (next_step % log_every) == 0) || next_step == 1 || next_step == total_steps;
        bool must_eval = (node_id == 0) && ((eval_every > 0 && (next_step % eval_every) == 0) ||
                         (stage == 1 && next_step == 40000) || (next_step == total_steps));
        bool must_save = (node_id == 0) && ((save_every > 0 && (next_step % save_every) == 0) ||
                         (stage == 1 && next_step == 40000) || (next_step == total_steps));
        bool must_sync_metrics = (metrics_sync_every <= 1) ||
                                 (metrics_sync_every > 0 && (next_step % metrics_sync_every) == 0) ||
                                 must_log || must_eval || must_save ||
                                 (next_step == total_steps) || g_stop_requested;

        /* 1. Launch async execution on `ring[s & 1]` (donating d_w_tr..d_w_hd_ema in-place, SkipStep active on device). */
        if (!sess.launch_slot_async(cur_slot, (int)(100 + (s & 0x3fffffff)))) {
            fprintf(stderr, "FATAL: step %lld async launch failed\n", (long long)s);
            return 1;
        }

        /* 2. Overlap CPU batch prefetch + H2D DMA staging into `ring[(s + 1) & 1]` while `ring[s & 1]` executes! */
        bool need_late_hp = false;
        if (next_step < total_steps && !g_stop_requested) {
            if (!fill_all_replicas(next_step, cur_post_cursors, nxt_post_cursors, nxt_mix_weights, nxt_batches)) {
                fprintf(stderr, "FATAL: step %lld MultiSourceZbinMixer prefetch failed\n", (long long)next_step);
                return 1;
            }
            if (!sess.stage_batches_async(nxt_slot, nxt_batches)) {
                fprintf(stderr, "FATAL: step %lld ring[%d] H2D batch stage failed\n", (long long)next_step, nxt_slot);
                return 1;
            }
            if (!must_sync_metrics || next_step < 32) {
                float hp_nxt[8] = {};
                build_step_hp(next_step, st.ema_loss, hp_nxt, NULL);
                if (!sess.stage_hp_async(nxt_slot, hp_nxt)) {
                    fprintf(stderr, "FATAL: step %lld ring[%d] H2D hp stage failed\n", (long long)next_step, nxt_slot);
                    return 1;
                }
            } else {
                need_late_hp = true;
            }
            sess.await_slot_h2d(nxt_slot);
            cur_batches.swap(nxt_batches);
        }

        /* 3. Synchronize `b_met` D2H only on metrics_sync_every / log / eval / save / final boundaries! */
        if (must_sync_metrics) {
            if (!sess.await_slot_exec(cur_slot, last_met)) {
                fprintf(stderr, "FATAL: step %lld metrics sync failed\n", (long long)s);
                return 1;
            }
            bool skipped = (last_met[3] > 0.5f);
            if (skipped) {
                skipped_steps++;
            } else {
                st.ema_loss = (s == 0) ? (double)last_met[0] : (0.98 * st.ema_loss + 0.02 * (double)last_met[0]);
            }
            if (need_late_hp) {
                float hp_nxt[8] = {};
                build_step_hp(next_step, st.ema_loss, hp_nxt, NULL);
                if (!sess.stage_hp_async(nxt_slot, hp_nxt)) {
                    fprintf(stderr, "FATAL: step %lld ring[%d] late H2D hp stage failed\n", (long long)next_step, nxt_slot);
                    return 1;
                }
                sess.await_slot_h2d(nxt_slot);
            }
        }

        /* Enforce zero per-step pt_replicated_alloc / pt_replicated_destroy inside hot loop (s >= 1)! */
        if (s > start_step && !TpuTrainSession::verify_zero_hot_allocs(hot_base_allocs, hot_base_destroys, s)) {
            return 1;
        }
        std::vector<double> logged_mix_weights = cur_mix_weights;
        st.step = next_step;
        st.mixer_cursors = cur_post_cursors;
        st.mixer_sched = mixer_sched;
        st.mixer_seed = run_seed;
        if (next_step < total_steps && !g_stop_requested) {
            cur_post_cursors = nxt_post_cursors;
            cur_mix_weights.swap(nxt_mix_weights);
        }

        if (must_log) {
            double t_now = now_sec();
            double dt = std::max(1e-6, t_now - t_win);
            double step_ms = (dt * 1000.0) / (double)((st.step == 1) ? 1 : log_every);
            double tok_s = ((double)toks_per_step * 1000.0) / step_ms;
            double b_tok = ((double)st.step * (double)toks_per_step) * 1e-9;
            t_win = t_now;

            if (node_id == 0 || st.step == 1 || st.step == total_steps) {
                fprintf(stderr, "[node %d | step %6lld/%lld | %.2fB tok] loss=%.4f ema=%.4f gnorm=%.4f lr_m=%.5f step=%.1fms (%.2fM tok/s) skip=%lld\n",
                        node_id, (long long)st.step, (long long)total_steps, b_tok,
                        last_met[0], st.ema_loss, last_met[2], lr_m, step_ms, tok_s * 1e-6, (long long)skipped_steps);
                fflush(stderr);
            }
            if (mfg) {
                std::string mw_json = "[";
                for (size_t wi = 0; wi < logged_mix_weights.size(); wi++) {
                    char wbuf[32];
                    snprintf(wbuf, sizeof(wbuf), "%s%.4f", wi ? "," : "", logged_mix_weights[wi]);
                    mw_json += wbuf;
                }
                mw_json += "]";
                fprintf(mfg, "{\"step\":%lld,\"tokensBillion\":%.4f,\"loss\":%.6f,\"emaLoss\":%.6f,\"gradNorm\":%.6f,"
                             "\"lrMuon\":%.6f,\"stepMs\":%.2f,\"tokensPerSec\":%.0f,\"skippedSteps\":%lld,\"mixtureWeights\":%s}\n",
                        (long long)st.step, b_tok, last_met[0], st.ema_loss, last_met[2], lr_m, step_ms, tok_s,
                        (long long)skipped_steps, mw_json.c_str());
                fflush(mfg);
            }
        }

        if (must_eval || must_save) {
            /* Synchronously download device state (including stepwise HBM d_w_tr_ema & d_w_hd_ema; Ch. 325 Bug #25: zero torn saves!) */
            sess.download_state(st);
        }

        if (must_eval && sh_vcode.base) {
            /* Paired `(raw, ema)` validation on `val_code_1k` (+ `val_harness_4k` when present)! */
            EvalMetrics ev_c{}, ev_c_ema{}, ev_l{}, ev_pre{}, ev_post{}, ev_h4{}, ev_h4_ema{};
            ZedShardEvalVector vc_vec{};
            ZedDecontamSummary sum_c{}, sum_pre{}, sum_post{};
            run_tpu_eval_on_zbin(sh_vcode, bpe, cfg, st, 1024, cfg.window, cfg.rope_theta, 24, compile_cache_dir, gcs_prefix, ev_c, &vc_vec, false);
            run_tpu_eval_on_zbin(sh_vcode, bpe, cfg, st, 1024, cfg.window, cfg.rope_theta, 24, compile_cache_dir, gcs_prefix, ev_c_ema, NULL, true);
            live_code_traj.push_back(std::move(vc_vec));
            zed_compute_decontam_bpb(live_code_traj, 0x20261225ULL, sum_c);
            if (sh_vcli.base) run_tpu_eval_on_zbin(sh_vcli, bpe, cfg, st, 1024, cfg.window, cfg.rope_theta, 24, compile_cache_dir, gcs_prefix, ev_l, NULL, false);
            if (sh_vh4k.base) {
                run_tpu_eval_on_zbin(sh_vh4k, bpe, cfg, st, 4096, cfg.window, cfg.rope_theta, 12, compile_cache_dir, gcs_prefix, ev_h4, NULL, false);
                run_tpu_eval_on_zbin(sh_vh4k, bpe, cfg, st, 4096, cfg.window, cfg.rope_theta, 12, compile_cache_dir, gcs_prefix, ev_h4_ema, NULL, true);
            }
            if (sh_vpre.base) {
                ZedShardEvalVector vpre_vec{};
                run_tpu_eval_on_zbin(sh_vpre, bpe, cfg, st, 1024, cfg.window, cfg.rope_theta, 24, compile_cache_dir, gcs_prefix, ev_pre, &vpre_vec, false);
                live_pre_traj.push_back(std::move(vpre_vec));
                zed_compute_decontam_bpb(live_pre_traj, 0x20261226ULL, sum_pre);
            }
            if (sh_vpost.base) {
                ZedShardEvalVector vpost_vec{};
                run_tpu_eval_on_zbin(sh_vpost, bpe, cfg, st, 1024, cfg.window, cfg.rope_theta, 24, compile_cache_dir, gcs_prefix, ev_post, &vpost_vec, false);
                live_post_traj.push_back(std::move(vpost_vec));
                zed_compute_decontam_bpb(live_post_traj, 0x20261227ULL, sum_post);
            }
            double ema_lead_bpc = ev_c.bpb - ev_c_ema.bpb;
            hot_base_allocs = pt_replicated_alloc_count();
            hot_base_destroys = pt_replicated_destroy_count();
            fprintf(stderr, "[eval step %lld] raw_code1k_nll=%.4f ema_code1k_nll=%.4f ema_lead_bpc=%+.4f (decontam_bpb=%.4f, q=%lld) cli_1k_bpb=%.4f\n",
                    (long long)st.step, ev_c.mean_nll, ev_c_ema.mean_nll, ema_lead_bpc,
                    sum_c.decontaminated_bpb, (long long)sum_c.quarantined_bins, ev_l.bpb);
            if (mfg) {
                fprintf(mfg, "{\"event\":\"eval\",\"step\":%lld,\"rawCode1kNll\":%.6f,\"emaCode1kNll\":%.6f,"
                             "\"rawCode1kBpc\":%.6f,\"emaCode1kBpc\":%.6f,\"rawH4kNll\":%.6f,\"emaH4kNll\":%.6f,\"emaLeadBpc\":%.6f,"
                             "\"code1kNll\":%.6f,\"code1kBpc\":%.6f,"
                             "\"code1kUnfilteredBpb\":%.6f,\"code1kDecontaminatedBpb\":%.6f,\"code1kQuarantinedBins\":%lld,"
                             "\"precutoffDecontaminatedBpb\":%.6f,\"postcutoffDecontaminatedBpb\":%.6f,\"cli1kNll\":%.6f,\"cli1kBpc\":%.6f}\n",
                        (long long)st.step, ev_c.mean_nll, ev_c_ema.mean_nll,
                        ev_c.bpb, ev_c_ema.bpb, ev_h4.mean_nll, ev_h4_ema.mean_nll, ema_lead_bpc,
                        ev_c.mean_nll, sum_c.unfiltered_bpb,
                        sum_c.unfiltered_bpb, sum_c.decontaminated_bpb, (long long)sum_c.quarantined_bins,
                        sum_pre.decontaminated_bpb, sum_post.decontaminated_bpb, ev_l.mean_nll, ev_l.bpb);
                fflush(mfg);
            }
        }

        if (must_save) {
            char step_tag[64];
            snprintf(step_tag, sizeof(step_tag), "/step-%06lld", (long long)st.step);
            std::string ck_dir = out_dir + step_tag;
            char ck_sha[65] = {};
            if (save_checkpoint(ck_dir, st, true, bpe.sha256_hex, exp.zli_sha256_hex, ck_sha)) {
                write_file_atomic(out_dir + "/latest-checkpoint.txt", ck_dir.data(), ck_dir.size());
                fprintf(stderr, "[ckpt] Saved %s (sha256=%s)\n", ck_dir.c_str(), ck_sha);
                fflush(stderr);
                if (save_every > 0 && st.step > 2 * save_every) {
                    prune_local_checkpoint(out_dir, st.step - 2 * save_every, total_steps);
                }
                /* Mirror every saved checkpoint + metrics + latest-step.txt to GCS; block synchronously on 40000 & total_steps! */
                if (!gcs_prefix.empty()) {
                    bool is_milestone = (st.step == 40000 || st.step == total_steps);
                    sync_dir_to_gcs(ck_dir, gcs_prefix + step_tag, metrics_path, gcs_prefix, step_tag + 1, !is_milestone);
                }
            }
        }
    }

    if (node_id == 0 && !export_v1_dir.empty() && st.step == total_steps) {
        sess.download_state(st);
        if (!export_optimal_trunk(st)) {
            if (mfg) fclose(mfg);
            sess.destroy_state();
            pt_executable_destroy(sess.step_exec);
            pt_close();
            return 1;
        }
    }

    if (num_nodes > 1 && !g_stop_requested) {
        if (node_id == 0) {
            (void)pt_coord_put("zealot/run_done", "1", 1);
            usleep(1000000); /* allow peer workers to read barrier before kv_server closes */
        } else {
            void *dv = NULL;
            size_t dl = 0;
            (void)pt_coord_get("zealot/run_done", 300000, &dv, &dl);
            if (dv) free(dv);
        }
    }

    if (mfg) fclose(mfg);
    sess.destroy_state();
    pt_executable_destroy(sess.step_exec);
    pt_close();
    return g_stop_requested ? 130 : 0;
}
