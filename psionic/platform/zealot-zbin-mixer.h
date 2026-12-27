/* Firm reason: 5 (zero-Python C++14 LRU mmap multi-source .zbin shard pool, SplitMix64 +
   4-round Feistel per-source cursor state, and atomic zealot-state.bin cursor persistence for
   zealot-base-96m-v2 & Dragoon WSD pretraining, Issue #1302 / ZP-05; delegates all #authority
   mixture schedule validation, SplitMix64 draws, and Feistel permutations to zealot-train-admit.coax). */
#ifndef PSIONIC_ZEALOT_ZBIN_MIXER_H_
#define PSIONIC_ZEALOT_ZBIN_MIXER_H_

#include "zealot-train-coax.h"
#include "zealot-eval-decontam.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <string>
#include <thread>
#include <vector>

static const size_t ZZM_MAX_SOURCES = 32;

#pragma pack(push, 1)
struct ZzmBinHeaderWire {
    char     magic[8];          /* "ZBIN0001" */
    uint32_t seq_len;
    uint32_t num_bins;
    uint64_t total_doc_tokens;
    uint64_t scanned_docs;
    uint64_t rejected_docs;
    uint32_t stage;
    uint32_t crlf_remaining;
    char     zlr1_hex[64];
};

struct ZzmCkptHeader {
    char     magic[8];          /* "ZMIX0001" */
    uint32_t num_sources;
    uint32_t schedule_mode;
    uint64_t run_seed;
    int64_t  transition_step;
};

struct ZzmCkptCursorWire {
    char     name[64];
    uint64_t epoch;
    uint64_t feistel_cursor;
    uint64_t units_consumed;
    uint64_t tokens_consumed;
};
#pragma pack(pop)

static_assert(sizeof(ZzmBinHeaderWire) == 112, "ZzmBinHeaderWire must be 112 bytes");
static_assert(sizeof(ZzmCkptHeader) == 32, "ZzmCkptHeader must be 32 bytes");
static_assert(sizeof(ZzmCkptCursorWire) == 96, "ZzmCkptCursorWire must be 96 bytes");

struct ZzmSourceCursor {
    std::string name;
    uint64_t epoch = 0;
    uint64_t feistel_cursor = 0;
    uint64_t units_consumed = 0;
    uint64_t tokens_consumed = 0;

    bool operator==(const ZzmSourceCursor &o) const {
        return name == o.name &&
               epoch == o.epoch &&
               feistel_cursor == o.feistel_cursor &&
               units_consumed == o.units_consumed &&
               tokens_consumed == o.tokens_consumed;
    }
    bool operator!=(const ZzmSourceCursor &o) const { return !(*this == o); }
};

enum ZzmScheduleMode : uint32_t {
    ZZM_SCHED_STATIC    = 0,
    ZZM_SCHED_WSD_80_20 = 1,
    ZZM_SCHED_PIECEWISE = 2
};

struct ZzmScheduleSpec {
    ZzmScheduleMode mode = ZZM_SCHED_STATIC;
    int64_t transition_step = 0; /* 0 => auto 80% for WSD_80_20 */
    int64_t ramp_steps = 0;      /* 0 => instant step jump; >0 => smooth interpolation over ramp_steps */
    int32_t ramp_kind = 0;       /* 0=step, 1=linear, 2=cosine */
    std::vector<double> plateau_weights;
    std::vector<double> cooldown_weights;

    bool eval_weights(int64_t step, int64_t total_steps, size_t num_sources, std::vector<double> &out_w) const {
        if (num_sources == 0 || num_sources > ZZM_MAX_SOURCES || total_steps < 1) return false;
        int64_t clamp_step = std::max<int64_t>(0, std::min<int64_t>(step, total_steps - 1));
        out_w.assign(num_sources, 0.0);
        if (mode == ZZM_SCHED_STATIC) {
            if (plateau_weights.size() == num_sources) {
                out_w = plateau_weights;
            } else if (num_sources == 1) {
                out_w[0] = 1.0;
            } else {
                return false;
            }
            return tpu_zealot_mixture_valid(coax_rv_f64{out_w.data(), (int64_t)out_w.size()});
        }
        if (mode == ZZM_SCHED_WSD_80_20) {
            int64_t cd_step = (transition_step > 0) ? transition_step : tpu_zealot_wsd_cooldown_start(total_steps);
            if (cd_step <= 0 || cd_step >= total_steps) cd_step = std::max<int64_t>(1, (total_steps * 4) / 5);
            if (num_sources == 7) {
                return tpu_zealot_wsd_canonical_weights(
                    clamp_step, total_steps, cd_step,
                    coax_v_f64{out_w.data(), (int64_t)out_w.size()}
                );
            }
            if (plateau_weights.size() == num_sources && cooldown_weights.size() == num_sources) {
                return tpu_zealot_ramped_mixture_weights(
                    clamp_step, total_steps, cd_step, ramp_steps, ramp_kind,
                    coax_rv_f64{plateau_weights.data(), (int64_t)plateau_weights.size()},
                    coax_rv_f64{cooldown_weights.data(), (int64_t)cooldown_weights.size()},
                    coax_v_f64{out_w.data(), (int64_t)out_w.size()}
                );
            }
            return false;
        }
        if (mode == ZZM_SCHED_PIECEWISE) {
            if (plateau_weights.size() != num_sources || cooldown_weights.size() != num_sources) return false;
            return tpu_zealot_ramped_mixture_weights(
                clamp_step, total_steps, transition_step, ramp_steps, ramp_kind,
                coax_rv_f64{plateau_weights.data(), (int64_t)plateau_weights.size()},
                coax_rv_f64{cooldown_weights.data(), (int64_t)cooldown_weights.size()},
                coax_v_f64{out_w.data(), (int64_t)out_w.size()}
            );
        }
        return false;
    }
};

static inline bool zzm_parse_csv_doubles(const std::string &csv, std::vector<double> &out) {
    out.clear();
    size_t pos = 0;
    while (pos <= csv.size()) {
        size_t comma = csv.find(',', pos);
        std::string tok = (comma == std::string::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos);
        if (tok.empty()) return false;
        char *endp = NULL;
        double v = strtod(tok.c_str(), &endp);
        if (!endp || *endp != '\0') return false;
        out.push_back(v);
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return !out.empty();
}

static inline bool zzm_parse_i64_strict(const std::string &s, int64_t &out_v) {
    if (s.empty()) return false;
    char *endp = NULL;
    errno = 0;
    long long v = strtoll(s.c_str(), &endp, 10);
    if (errno != 0 || !endp || *endp != '\0') return false;
    out_v = (int64_t)v;
    return true;
}

/* Parse `--mixture-schedule` CLI strings:
     - `wsd80_20` (or `wsd80_20:1600`)
     - `static:0.5,0.5`
     - `step=5:plateau=0.7,0.3:cooldown=0.3,0.7`
     - `step=1400:ramp=400:kind=cosine:plateau=0.9,0.1:cooldown=0.6,0.4` */
static inline bool zzm_parse_schedule_spec(const std::string &spec, ZzmScheduleSpec &out) {
    out = ZzmScheduleSpec{};
    if (spec == "wsd80_20") {
        out.mode = ZZM_SCHED_WSD_80_20;
        out.transition_step = 0;
        return true;
    }
    if (spec.compare(0, 9, "wsd80_20:") == 0) {
        out.mode = ZZM_SCHED_WSD_80_20;
        if (!zzm_parse_i64_strict(spec.substr(9), out.transition_step)) return false;
        return out.transition_step > 0;
    }
    if (spec.compare(0, 7, "static:") == 0) {
        out.mode = ZZM_SCHED_STATIC;
        return zzm_parse_csv_doubles(spec.substr(7), out.plateau_weights) &&
               tpu_zealot_mixture_valid(coax_rv_f64{out.plateau_weights.data(), (int64_t)out.plateau_weights.size()});
    }
    if (spec.compare(0, 5, "step=") == 0) {
        size_t p_plat = spec.find(":plateau=");
        size_t p_cool = spec.find(":cooldown=");
        if (p_plat == std::string::npos || p_cool == std::string::npos || p_cool <= p_plat) return false;
        out.mode = ZZM_SCHED_PIECEWISE;
        /* Parse header tokens before `:plateau=`: `step=<N>` plus optional `:ramp=<R>` and `:kind=<step|linear|cosine>` */
        std::string hdr = spec.substr(0, p_plat);
        bool have_step = false;
        bool have_kind = false;
        size_t pos = 0;
        while (pos <= hdr.size()) {
            size_t col = hdr.find(':', pos);
            std::string tok = (col == std::string::npos) ? hdr.substr(pos) : hdr.substr(pos, col - pos);
            if (tok.compare(0, 5, "step=") == 0) {
                if (!zzm_parse_i64_strict(tok.substr(5), out.transition_step) || out.transition_step < 0) return false;
                have_step = true;
            } else if (tok.compare(0, 5, "ramp=") == 0) {
                if (!zzm_parse_i64_strict(tok.substr(5), out.ramp_steps) || out.ramp_steps < 0) return false;
                if (!have_kind && out.ramp_steps > 0) out.ramp_kind = 2; /* default cosine ramp */
            } else if (tok.compare(0, 5, "kind=") == 0) {
                std::string k = tok.substr(5);
                if (k == "step") out.ramp_kind = 0;
                else if (k == "linear") out.ramp_kind = 1;
                else if (k == "cosine") out.ramp_kind = 2;
                else return false;
                have_kind = true;
            } else {
                return false;
            }
            if (col == std::string::npos) break;
            pos = col + 1;
        }
        if (!have_step) return false;
        std::string s_plat = spec.substr(p_plat + 9, p_cool - (p_plat + 9));
        std::string s_cool = spec.substr(p_cool + 10);
        if (!zzm_parse_csv_doubles(s_plat, out.plateau_weights) ||
            !zzm_parse_csv_doubles(s_cool, out.cooldown_weights) ||
            out.plateau_weights.size() != out.cooldown_weights.size()) {
            return false;
        }
        return tpu_zealot_mixture_valid(coax_rv_f64{out.plateau_weights.data(), (int64_t)out.plateau_weights.size()}) &&
               tpu_zealot_mixture_valid(coax_rv_f64{out.cooldown_weights.data(), (int64_t)out.cooldown_weights.size()});
    }
    return false;
}

class MultiSourceZbinMixer {
public:
    struct ShardEntry {
        std::string path;
        ZzmBinHeaderWire hdr{};
        size_t file_bytes = 0;
        bool has_meta = false;
        int fd = -1;
        const uint8_t *base = NULL;
        uint64_t last_tick = 0;
        uint32_t pin_count = 0;
    };

    struct SourcePool {
        std::string name;
        std::vector<size_t> shard_ids;
        std::vector<uint64_t> prefix_bins;
        uint64_t total_bins = 0;
        uint32_t seq_len = 0;
        uint32_t max_crlf_remaining = 0;
    };

    MultiSourceZbinMixer() {
        pthread_mutex_init(&mu_, NULL);
        max_open_fds_ = compute_default_max_fds();
    }

    ~MultiSourceZbinMixer() {
        close_all();
        pthread_mutex_destroy(&mu_);
    }

    static size_t compute_default_max_fds() {
        struct rlimit rl{};
        if (getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY) {
            if (rl.rlim_cur > 1024 + 17) {
                return std::min<size_t>(16384U, (size_t)rl.rlim_cur - 1025U);
            }
            return std::max<size_t>(16U, (size_t)(rl.rlim_cur / 2));
        }
        return 16384U;
    }

    void set_max_open_fds(size_t cap) {
        pthread_mutex_lock(&mu_);
        max_open_fds_ = std::max<size_t>(1U, std::min<size_t>(16384U, cap));
        while (open_fds_ > max_open_fds_) {
            if (!evict_one_locked()) break;
        }
        pthread_mutex_unlock(&mu_);
    }

    size_t max_open_fds() const { return max_open_fds_; }
    size_t open_fds() const { return open_fds_; }
    uint64_t lru_hits() const { return lru_hits_; }
    uint64_t lru_misses() const { return lru_misses_; }
    uint64_t lru_evictions() const { return lru_evictions_; }
    size_t num_sources() const { return pools_.size(); }
    const SourcePool &pool(size_t i) const { return pools_[i]; }

    uint32_t total_crlf_remaining() const {
        uint32_t m = 0;
        for (size_t i = 0; i < pools_.size(); i++) {
            if (pools_[i].max_crlf_remaining > m) m = pools_[i].max_crlf_remaining;
        }
        return m;
    }

    bool add_source_shard(const std::string &source_name, const std::string &zbin_path) {
        if (source_name.empty() || source_name.size() >= 64 || zbin_path.empty()) return false;

        /* Validate ZBIN0001 header & exact byte length up front without keeping fd open! */
        int fd = open(zbin_path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        ZzmBinHeaderWire hdr{};
        bool ok = (fstat(fd, &st) == 0) &&
                  ((size_t)st.st_size >= sizeof(ZzmBinHeaderWire)) &&
                  (pread(fd, &hdr, sizeof(hdr), 0) == (ssize_t)sizeof(hdr));
        close(fd);
        if (!ok) return false;

        size_t fbytes = (size_t)st.st_size;
        size_t want_base = sizeof(ZzmBinHeaderWire) + (size_t)hdr.num_bins * (size_t)hdr.seq_len * 8ULL;
        size_t want_meta = want_base + (size_t)hdr.num_bins * sizeof(ZbinBinMeta);
        if (memcmp(hdr.magic, "ZBIN0001", 8) != 0 || hdr.num_bins == 0 || hdr.seq_len < 64 ||
            (fbytes != want_base && fbytes != want_meta)) {
            return false;
        }

        size_t pool_idx = pools_.size();
        for (size_t i = 0; i < pools_.size(); i++) {
            if (pools_[i].name == source_name) { pool_idx = i; break; }
        }
        if (pool_idx == pools_.size()) {
            if (pools_.size() >= ZZM_MAX_SOURCES) return false;
            SourcePool np;
            np.name = source_name;
            np.seq_len = hdr.seq_len;
            pools_.push_back(np);
        } else if (pools_[pool_idx].seq_len != hdr.seq_len) {
            return false;
        }

        ShardEntry se;
        se.path = zbin_path;
        se.hdr = hdr;
        se.file_bytes = fbytes;
        se.has_meta = (fbytes == want_meta);
        size_t sid = shards_.size();
        shards_.push_back(se);

        SourcePool &pl = pools_[pool_idx];
        pl.prefix_bins.push_back(pl.total_bins);
        pl.shard_ids.push_back(sid);
        pl.total_bins += (uint64_t)hdr.num_bins;
        if (hdr.crlf_remaining > pl.max_crlf_remaining) pl.max_crlf_remaining = hdr.crlf_remaining;
        return true;
    }

    void init_cursors(std::vector<ZzmSourceCursor> &out) const {
        out.resize(pools_.size());
        for (size_t k = 0; k < pools_.size(); k++) {
            out[k] = ZzmSourceCursor{};
            out[k].name = pools_[k].name;
        }
    }

    /* Pin shard in LRU `mmap` descriptor table and return zero-copy raw `uint16_t*` bin view! */
    const uint16_t *pin_bin_ptr(size_t source_id, uint64_t global_bin, uint32_t *out_seq_len, size_t *out_shard_id) {
        if (source_id >= pools_.size()) return NULL;
        const SourcePool &pl = pools_[source_id];
        if (global_bin >= pl.total_bins || pl.shard_ids.empty()) return NULL;

        /* Binary search `prefix_bins` for the owning shard file */
        size_t lo = 0, hi = pl.prefix_bins.size();
        while (lo + 1 < hi) {
            size_t mid = lo + (hi - lo) / 2;
            if (pl.prefix_bins[mid] <= global_bin) lo = mid;
            else hi = mid;
        }
        uint64_t local_bin = global_bin - pl.prefix_bins[lo];
        size_t sid = pl.shard_ids[lo];

        pthread_mutex_lock(&mu_);
        ShardEntry &se = shards_[sid];
        if (se.base != NULL) {
            lru_hits_++;
            se.last_tick = ++tick_;
            se.pin_count++;
            const uint8_t *base_ptr = se.base;
            pthread_mutex_unlock(&mu_);
            *out_seq_len = se.hdr.seq_len;
            *out_shard_id = sid;
            return (const uint16_t *)(base_ptr + sizeof(ZzmBinHeaderWire) + local_bin * (size_t)se.hdr.seq_len * 8ULL);
        }

        while (open_fds_ >= max_open_fds_) {
            if (!evict_one_locked()) break;
        }
        int fd = open(se.path.c_str(), O_RDONLY);
        if (fd < 0) {
            pthread_mutex_unlock(&mu_);
            return NULL;
        }
        void *p = mmap(NULL, se.file_bytes, PROT_READ, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) {
            close(fd);
            pthread_mutex_unlock(&mu_);
            return NULL;
        }
        se.fd = fd;
        se.base = (const uint8_t *)p;
        se.last_tick = ++tick_;
        se.pin_count = 1;
        open_fds_++;
        lru_misses_++;
        const uint8_t *base_ptr = se.base;
        pthread_mutex_unlock(&mu_);

        *out_seq_len = se.hdr.seq_len;
        *out_shard_id = sid;
        return (const uint16_t *)(base_ptr + sizeof(ZzmBinHeaderWire) + local_bin * (size_t)se.hdr.seq_len * 8ULL);
    }

    void unpin_shard(size_t shard_id) {
        pthread_mutex_lock(&mu_);
        if (shard_id < shards_.size() && shards_[shard_id].pin_count > 0) {
            shards_[shard_id].pin_count--;
        }
        pthread_mutex_unlock(&mu_);
    }

    void close_all() {
        pthread_mutex_lock(&mu_);
        for (size_t i = 0; i < shards_.size(); i++) {
            if (shards_[i].base && shards_[i].file_bytes > 0) {
                munmap((void *)shards_[i].base, shards_[i].file_bytes);
            }
            if (shards_[i].fd >= 0) close(shards_[i].fd);
            shards_[i].base = NULL;
            shards_[i].fd = -1;
            shards_[i].pin_count = 0;
        }
        open_fds_ = 0;
        pthread_mutex_unlock(&mu_);
    }

private:
    bool evict_one_locked() {
        size_t victim = shards_.size();
        uint64_t best_tick = UINT64_MAX;
        for (size_t i = 0; i < shards_.size(); i++) {
            if (shards_[i].base != NULL && shards_[i].pin_count == 0 && shards_[i].last_tick < best_tick) {
                best_tick = shards_[i].last_tick;
                victim = i;
            }
        }
        if (victim == shards_.size()) return false;
        munmap((void *)shards_[victim].base, shards_[victim].file_bytes);
        if (shards_[victim].fd >= 0) close(shards_[victim].fd);
        shards_[victim].base = NULL;
        shards_[victim].fd = -1;
        if (open_fds_ > 0) open_fds_--;
        lru_evictions_++;
        return true;
    }

    pthread_mutex_t mu_{};
    size_t max_open_fds_ = 16384;
    size_t open_fds_ = 0;
    uint64_t tick_ = 0;
    uint64_t lru_hits_ = 0;
    uint64_t lru_misses_ = 0;
    uint64_t lru_evictions_ = 0;
    std::vector<ShardEntry> shards_;
    std::vector<SourcePool> pools_;
};

static inline bool zzm_serialize_cursors(
    const std::vector<ZzmSourceCursor> &cursors,
    const ZzmScheduleSpec &sched,
    uint64_t run_seed,
    std::vector<uint8_t> &out_bytes
) {
    if (cursors.empty() || cursors.size() > ZZM_MAX_SOURCES) return false;
    ZzmCkptHeader hdr{};
    memcpy(hdr.magic, "ZMIX0001", 8);
    hdr.num_sources = (uint32_t)cursors.size();
    hdr.schedule_mode = (uint32_t)sched.mode;
    hdr.run_seed = run_seed;
    hdr.transition_step = sched.transition_step;

    out_bytes.resize(sizeof(ZzmCkptHeader) + cursors.size() * sizeof(ZzmCkptCursorWire), 0);
    memcpy(out_bytes.data(), &hdr, sizeof(hdr));
    for (size_t k = 0; k < cursors.size(); k++) {
        ZzmCkptCursorWire w{};
        size_t nlen = std::min<size_t>(63, cursors[k].name.size());
        memcpy(w.name, cursors[k].name.data(), nlen);
        w.epoch = cursors[k].epoch;
        w.feistel_cursor = cursors[k].feistel_cursor;
        w.units_consumed = cursors[k].units_consumed;
        w.tokens_consumed = cursors[k].tokens_consumed;
        memcpy(out_bytes.data() + sizeof(ZzmCkptHeader) + k * sizeof(ZzmCkptCursorWire), &w, sizeof(w));
    }
    return true;
}

static inline bool zzm_deserialize_cursors(
    FILE *fp,
    std::vector<ZzmSourceCursor> &out_cursors
) {
    ZzmCkptHeader hdr{};
    if (fread(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) return false;
    if (memcmp(hdr.magic, "ZMIX0001", 8) != 0 || hdr.num_sources == 0 || hdr.num_sources > ZZM_MAX_SOURCES) {
        return false;
    }
    out_cursors.resize(hdr.num_sources);
    for (uint32_t k = 0; k < hdr.num_sources; k++) {
        ZzmCkptCursorWire w{};
        if (fread(&w, 1, sizeof(w), fp) != sizeof(w)) return false;
        w.name[63] = '\0';
        out_cursors[k].name = w.name;
        out_cursors[k].epoch = w.epoch;
        out_cursors[k].feistel_cursor = w.feistel_cursor;
        out_cursors[k].units_consumed = w.units_consumed;
        out_cursors[k].tokens_consumed = w.tokens_consumed;
    }
    return true;
}

static inline std::string zzm_format_manifest_json_array(const std::vector<ZzmSourceCursor> &cursors) {
    std::string s = "[";
    for (size_t k = 0; k < cursors.size(); k++) {
        char buf[256];
        snprintf(buf, sizeof(buf),
                 "%s{\"name\":\"%s\",\"epoch\":%llu,\"feistelCursor\":%llu,\"unitsConsumed\":%llu,\"tokensConsumed\":%llu}",
                 k ? "," : "",
                 cursors[k].name.c_str(),
                 (unsigned long long)cursors[k].epoch,
                 (unsigned long long)cursors[k].feistel_cursor,
                 (unsigned long long)cursors[k].units_consumed,
                 (unsigned long long)cursors[k].tokens_consumed);
        s += buf;
    }
    s += "]";
    return s;
}

struct ZzmUnitDraw {
    uint32_t source_id;
    uint64_t pool_bin;
    uint64_t global_seq;
};

static inline bool zzm_advance_step_plan(
    const MultiSourceZbinMixer &mixer,
    const ZzmScheduleSpec &sched,
    int64_t global_step,
    int64_t total_steps,
    int64_t num_replicas,
    int64_t batch_per_rep,
    int64_t seq_len,
    uint64_t run_seed,
    const std::vector<ZzmSourceCursor> &cursors_in,
    std::vector<ZzmSourceCursor> &cursors_out,
    std::vector<ZzmUnitDraw> &out_draws,
    std::vector<double> &out_weights
) {
    const size_t K = mixer.num_sources();
    if (K == 0 || K > ZZM_MAX_SOURCES || cursors_in.size() != K ||
        num_replicas < 1 || batch_per_rep < 1 || seq_len < 64) {
        return false;
    }
    if (!sched.eval_weights(global_step, total_steps, K, out_weights)) {
        return false;
    }
    cursors_out = cursors_in;
    const size_t total_units = (size_t)(num_replicas * batch_per_rep);
    out_draws.resize(total_units);
    const uint64_t base_seq = (uint64_t)global_step * (uint64_t)total_units;
    for (size_t u = 0; u < total_units; u++) {
        uint64_t gseq = base_seq + (uint64_t)u;
        uint64_t draw_seed = tpu_zealot_splitmix64(run_seed ^ (gseq * 0x9e3779b97f4a7c15ULL));
        int64_t k_src = tpu_zealot_pick_mixture_source(
            coax_rv_f64{out_weights.data(), (int64_t)K}, draw_seed
        );
        if (k_src < 0 || (size_t)k_src >= K) return false;

        const MultiSourceZbinMixer::SourcePool &pl = mixer.pool((size_t)k_src);
        if (pl.total_bins == 0 || (int64_t)pl.seq_len < seq_len) return false;

        ZzmSourceCursor &cur = cursors_out[(size_t)k_src];
        uint64_t slot = cur.feistel_cursor % pl.total_bins;
        uint64_t ep_seed = tpu_zealot_source_feistel_seed(run_seed, k_src, cur.epoch);
        uint64_t p_bin = tpu_zealot_feistel_permute(slot, pl.total_bins, ep_seed);

        cur.feistel_cursor = slot + 1ULL;
        if (cur.feistel_cursor >= pl.total_bins) {
            cur.feistel_cursor = 0ULL;
            cur.epoch += 1ULL;
        }
        cur.units_consumed += 1ULL;
        cur.tokens_consumed += (uint64_t)seq_len;

        out_draws[u].source_id = (uint32_t)k_src;
        out_draws[u].pool_bin  = p_bin;
        out_draws[u].global_seq = gseq;
    }
    return true;
}

#endif /* PSIONIC_ZEALOT_ZBIN_MIXER_H_ */
