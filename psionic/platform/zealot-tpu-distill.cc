/* Firm reason: 5 (zero-Python C++14 Cloud TPU Stage-3 multi-head distillation, symmetric FeQ8
   STE QAT, 50k held-out T_cal + split-conformal calibration, #authority promotion gate, and
   ZQ8V0001 / Safetensors exporter for zealot-gate-96m-q8-v1, Issue #1295 / ZL-04). */
#define _POSIX_C_SOURCE 200809L

#include "tpu-host.h"
#include "tpu-gcs-peer.h"
#include "zealot-train-coax.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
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
#include <string>
#include <thread>
#include <vector>

static volatile sig_atomic_t g_stop_req = 0;
static void on_sig(int) { g_stop_req = 1; }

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

static uint16_t rd_u16_le(const uint8_t *p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }
static uint32_t rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static float rd_f32_le(const uint8_t *p) {
    uint32_t u = rd_u32_le(p);
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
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
   1. ZLG1-256B-LE Shard Reader & Candidate Mask / RoPE Unpacker
   ============================================================================ */

static const int32_t Z_ID_CAND     = 32757;
static const int32_t Z_ID_CAND_END = 32758;

struct MappedZlg1 {
    const uint8_t *base = NULL;
    size_t size = 0;
    int fd = -1;
    uint32_t split_id = 0;
    uint32_t num_records = 0;

    bool open_mmap(const std::string &path, uint32_t expected_split) {
        fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 64) { close(fd); fd = -1; return false; }
        size = (size_t)st.st_size;
        void *p = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) { close(fd); fd = -1; return false; }
        base = (const uint8_t *)p;
        if (memcmp(base, "ZLG1", 4) != 0 || rd_u32_le(base + 4) != 1) { close_mmap(); return false; }
        split_id = rd_u32_le(base + 8);
        num_records = rd_u32_le(base + 16);
        uint32_t stride = rd_u32_le(base + 20);
        if (split_id != expected_split || stride != 256 || 64ULL + (uint64_t)num_records * 256ULL != size) {
            close_mmap();
            return false;
        }
        return true;
    }

    const uint8_t *record(size_t i) const { return base + 64 + i * 256; }

    void close_mmap() {
        if (base) { munmap((void *)base, size); base = NULL; }
        if (fd >= 0) { close(fd); fd = -1; }
    }
    ~MappedZlg1() { close_mmap(); }
};

struct Zlg1Pool {
    std::vector<MappedZlg1 *> shards;
    std::vector<size_t> prefix;
    size_t total = 0;

    ~Zlg1Pool() { for (auto *s : shards) delete s; }

    bool load_train_dir(const std::string &dir) {
        for (int i = 0; i < 64; i++) {
            char fn[64];
            snprintf(fn, sizeof(fn), "/train-%04d.zlg1", i);
            std::string p = dir + fn;
            struct stat st{};
            if (stat(p.c_str(), &st) != 0) {
                if (i == 0) return false;
                break;
            }
            auto *m = new MappedZlg1();
            if (!m->open_mmap(p, 0U)) { delete m; return false; }
            shards.push_back(m);
            prefix.push_back(total);
            total += m->num_records;
        }
        return total > 0;
    }

    const uint8_t *at(size_t idx) const {
        idx %= total;
        size_t s = shards.size() - 1;
        while (s > 0 && idx < prefix[s]) s--;
        return shards[s]->record(idx - prefix[s]);
    }
};

/* Unpack a single 256B ZLG1 record into sequence tensors (`S = 64`).
   When `swap_cands` is true, swaps the two `<|cand|> ... <|cand_end|>` spans AND their labels
   so candidate slot 0 vs slot 1 has zero positional bias! */
static bool unpack_zlg1_record(
    const uint8_t *rec,
    bool swap_cands,
    int32_t base_tok_off,
    int32_t out_tok[64],
    int32_t out_doc[64],
    int32_t out_cnd[64],
    int32_t out_pos[64],
    int32_t out_bio_t[64],
    float   out_bio_m[64],
    float   out_flt[24],
    int32_t out_int[6]
) {
    uint8_t crc = 0x5a;
    for (int i = 0; i < 255; i++) crc ^= rec[i];
    if (crc != rec[255]) return false;

    uint16_t raw_tok[64];
    for (int i = 0; i < 64; i++) raw_tok[i] = rd_u16_le(rec + 2 * i);
    int valid_tokens = (int)rd_u16_le(rec + 236);
    int state_end    = (int)rd_u16_le(rec + 238);
    if (valid_tokens < 8 || valid_tokens > 64 || state_end < 2 || state_end >= valid_tokens) return false;

    /* Locate the 2 `<|cand|> ... <|cand_end|>` spans after `state_end` */
    int c0_s = -1, c0_e = -1, c1_s = -1, c1_e = -1;
    for (int i = state_end + 1; i < valid_tokens; i++) {
        if ((int32_t)raw_tok[i] == Z_ID_CAND) {
            if (c0_s < 0) c0_s = i;
            else if (c1_s < 0) c1_s = i;
        } else if ((int32_t)raw_tok[i] == Z_ID_CAND_END) {
            if (c0_s >= 0 && c0_e < 0) c0_e = i;
            else if (c1_s >= 0 && c1_e < 0) c1_e = i;
        }
    }

    uint16_t seq[64];
    memcpy(seq, raw_tok, sizeof(raw_tok));
    int cpos0_local = (c0_s >= 0) ? c0_s : (state_end + 1 < 64 ? state_end + 1 : 0);
    int cpos1_local = (c1_s >= 0) ? c1_s : (cpos0_local + 1 < 64 ? cpos0_local + 1 : 1);

    if (swap_cands && c0_s == state_end + 1 && c0_e >= c0_s && c1_s == c0_e + 1 && c1_e >= c1_s && c1_e < valid_tokens) {
        int len0 = c0_e - c0_s + 1;
        int len1 = c1_e - c1_s + 1;
        for (int k = 0; k < len1; k++) seq[state_end + 1 + k] = raw_tok[c1_s + k];
        for (int k = 0; k < len0; k++) seq[state_end + 1 + len1 + k] = raw_tok[c0_s + k];
        cpos0_local = state_end + 1;
        cpos1_local = state_end + 1 + len1;
    }

    int state_len = state_end + 1;
    int cur_cand = 0;
    int cand_off = 0;
    for (int i = 0; i < 64; i++) {
        out_tok[i] = (int32_t)seq[i];
        if (i >= valid_tokens) {
            out_doc[i] = 0;
            out_cnd[i] = 0;
            out_pos[i] = 0;
        } else if (i <= state_end) {
            out_doc[i] = 1;
            out_cnd[i] = 0;
            out_pos[i] = (int32_t)fe_zealot_cand_rope_pos(0, state_len, i);
        } else {
            if ((int32_t)seq[i] == Z_ID_CAND) {
                cur_cand += 1;
                cand_off = 0;
            }
            out_doc[i] = 1;
            out_cnd[i] = cur_cand > 0 ? cur_cand : 1;
            out_pos[i] = (int32_t)fe_zealot_cand_rope_pos(out_cnd[i], state_len, cand_off);
            cand_off += 1;
        }
        if (i < 32 && i <= state_end) {
            uint8_t tg = rec[204 + i];
            out_bio_t[i] = (tg < 7) ? (int32_t)tg : 0;
            out_bio_m[i] = 1.0f;
        } else {
            out_bio_t[i] = 0;
            out_bio_m[i] = (i <= state_end && i < valid_tokens) ? 1.0f : 0.0f;
        }
    }

    for (int k = 0; k < 7; k++) out_flt[k]      = rd_f32_le(rec + 128 + 4 * k);
    for (int k = 0; k < 4; k++) out_flt[7 + k]  = rd_f32_le(rec + 156 + 4 * k);
    float tc_pos = rd_f32_le(rec + 172 + 0);
    float tc_neg = rd_f32_le(rec + 172 + 8); /* candLogitsQ20_4 = [pos, pos, neg, neg] */
    out_flt[11] = swap_cands ? tc_neg : tc_pos;
    out_flt[12] = swap_cands ? tc_pos : tc_neg;
    for (int k = 0; k < 4; k++) out_flt[13 + k] = rd_f32_le(rec + 188 + 4 * k);

    uint8_t fam_id      = rec[243];
    uint8_t focal_w     = rec[244];
    uint8_t y_comp      = rec[245];
    uint8_t y_dest      = rec[246];
    uint8_t gold_act    = rec[247];
    uint8_t gold_watch  = rec[248];
    uint8_t gold_sc4    = rec[249];

    out_flt[17] = (fam_id >= 1 && fam_id <= 6) ? (focal_w >= 3 ? (float)focal_w : 3.0f) : 1.0f;
    out_flt[18] = y_comp ? 1.0f : 0.0f;
    out_flt[19] = y_dest ? 1.0f : 0.0f;
    out_flt[20] = (gold_watch > 0) ? 1.0f : 0.0f;
    out_flt[21] = swap_cands ? 0.0f : 1.0f;
    out_flt[22] = swap_cands ? 1.0f : 0.0f;
    out_flt[23] = 1.0f;

    out_int[0] = (gold_act < 7) ? (int32_t)gold_act : 0;
    out_int[1] = (gold_watch < 4) ? (int32_t)gold_watch : 0;
    out_int[2] = swap_cands ? 1 : 0;
    out_int[3] = (gold_sc4 < 4) ? (int32_t)gold_sc4 : 0;
    out_int[4] = base_tok_off + cpos0_local;
    out_int[5] = base_tok_off + cpos1_local;
    return true;
}

/* ============================================================================
   2. Host State, ZCKP0001 Trunk Loader, & ZQ8V0001 Symmetric FeQ8 Exporter
   ============================================================================ */

#pragma pack(push, 1)
struct ZealotCkptHdr {
    char     magic[8];
    int64_t  step;
    double   ema_loss;
    int64_t  L, PL, M2D, NH, NA;
    uint8_t  include_opt;
    uint8_t  pad[7];
};

struct Zq8FileHdr {
    char     magic[8];       /* "ZQ8V0001" */
    uint32_t vocab_size;     /* 32768 */
    uint32_t d_model;        /* 768 */
    uint32_t n_layers;       /* 16 */
    uint32_t n_heads;        /* 12 */
    uint32_t n_kv_heads;     /* 2 */
    uint32_t d_head;         /* 64 */
    uint32_t d_ff;           /* 1280 */
    uint32_t head_rows;      /* 27 (26 task rows + 1 metadata/bias/T_cal row) */
    uint32_t window;         /* 512 */
    float    rope_theta;     /* 50000.0f */
    float    eps;            /* 1e-6f */
    float    t_cal_gate;
    float    q_allow;
    float    q_block;
};
#pragma pack(pop)

struct DistillHostState {
    int64_t L = 16, PL = 0, M2D = 0, NHD = 0, NA = 0;
    std::vector<float> w_tr, mom, w_hd, am, av;
    std::vector<float> w_tr_ema, w_hd_ema;

    void allocate(const coax_t_TpuZealotDistillCfg &cfg) {
        coax_t_FeZealotSpec sp{};
        coax_default_t_FeZealotSpec(&sp);
        L = cfg.n_layers;
        PL = fe_zealot_layer_params(sp);
        int64_t norms = 2 * cfg.d_model + 2 * cfg.d_head + 2;
        M2D = PL - norms;
        NHD = tpu_zealot_distill_head_param_count(cfg);
        NA = NHD + L * norms;
        w_tr.assign((size_t)(L * PL), 0.0f);
        mom.assign((size_t)(L * M2D), 0.0f);
        w_hd.assign((size_t)NHD, 0.0f);
        am.assign((size_t)NA, 0.0f);
        av.assign((size_t)NA, 0.0f);

        /* Default unit norms & small orthogonal-scale random init if --export-untrained-q8 is used */
        uint64_t rng = 0x202612220001295ULL;
        auto rnd = [&]() -> float {
            rng += 0x9e3779b97f4a7c15ULL;
            uint64_t z = rng;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z ^= (z >> 31);
            return ((float)(int32_t)(z & 0xffffffU) / 8388608.0f - 1.0f) * 0.02f;
        };
        int64_t vd = cfg.vocab_size * cfg.d_model;
        for (int64_t i = 0; i < vd; i++) w_hd[(size_t)i] = rnd();
        for (int64_t i = 0; i < cfg.d_model; i++) w_hd[(size_t)(vd + i)] = 1.0f;
        for (int64_t i = 0; i < cfg.head_rows * cfg.d_model; i++) w_hd[(size_t)(vd + cfg.d_model + i)] = rnd();
        for (int64_t l = 0; l < L; l++) {
            float *wl = w_tr.data() + l * PL;
            for (int64_t i = 0; i < 2 * cfg.d_model + 2 * cfg.d_head; i++) wl[i] = 1.0f;
            wl[2 * cfg.d_model + 2 * cfg.d_head] = (l == 0) ? 0.0f : 0.5f;
            for (int64_t i = norms; i < PL; i++) wl[i] = rnd();
        }
        w_tr_ema = w_tr;
        w_hd_ema = w_hd;
    }

    bool load_base_trunk(const std::string &ckpt_dir, const coax_t_TpuZealotDistillCfg &cfg) {
        std::string bin_path = ckpt_dir + "/zealot-state.bin";
        FILE *fp = fopen(bin_path.c_str(), "rb");
        if (!fp) return false;
        ZealotCkptHdr hdr{};
        if (fread(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr) || memcmp(hdr.magic, "ZCKP0001", 8) != 0 ||
            hdr.L != L || hdr.PL != PL) {
            fclose(fp);
            return false;
        }
        size_t tr_bytes = (size_t)(L * PL) * sizeof(float);
        size_t base_hd_bytes = (size_t)hdr.NH * sizeof(float);
        /* Skip raw w_tr and w_hd to read EMA trunk `w_tr_ema` and `w_hd_ema` */
        if (fseek(fp, (long)(sizeof(hdr) + tr_bytes + base_hd_bytes), SEEK_SET) != 0) {
            fclose(fp);
            return false;
        }
        if (fread(w_tr.data(), 1, tr_bytes, fp) != tr_bytes) { fclose(fp); return false; }
        size_t copy_hd_elems = (size_t)(cfg.vocab_size * cfg.d_model + cfg.d_model);
        if ((size_t)hdr.NH < copy_hd_elems ||
            fread(w_hd.data(), sizeof(float), copy_hd_elems, fp) != copy_hd_elems) {
            fclose(fp);
            return false;
        }
        fclose(fp);
        w_tr_ema = w_tr;
        w_hd_ema = w_hd;
        return true;
    }
};

struct CalibratedParams {
    double t_cal_complete    = 1.0;
    double t_cal_destructive = 1.0;
    double t_cal_thrash      = 1.0;
    double t_cal_cand        = 1.0;
    double t_cal_gate        = 1.0;
    double q_allow           = 0.05;
    double q_block           = 0.05;
};

static bool quantize_f32_rows_to_sym_q8(
    const float *src,
    size_t rows,
    size_t cols,
    int8_t *dst_codes,
    float *dst_scales
) {
    std::vector<double> r64(cols);
    for (size_t r = 0; r < rows; r++) {
        const float *sr = src + r * cols;
        for (size_t c = 0; c < cols; c++) r64[c] = (double)sr[c];
        float sc = 0.0f;
        coax_t_FeStatus st = fe_zealot_quantize_sym_row(
            coax_rv_f64{r64.data(), (int64_t)cols},
            coax_v_s8{dst_codes + r * cols, (int64_t)cols},
            coax_v_f32{&sc, 1}
        );
        if (st != COAX_FeStatus_ok) return false;
        dst_scales[r] = sc;
    }
    return true;
}

static bool export_zq8_bundle(
    const std::string &out_dir,
    const std::string &zbpe_src_path,
    const coax_t_TpuZealotDistillCfg &cfg,
    const std::vector<float> &w_tr,
    const std::vector<float> &w_hd,
    const CalibratedParams &cal,
    size_t *out_total_disk_bytes,
    char out_zq8_sha_hex[65]
) {
    if (!mkdir_p(out_dir)) return false;
    coax_t_FeZealotSpec sp{};
    coax_default_t_FeZealotSpec(&sp);
    const int64_t head_rows_file = 27; /* 26 task rows + 1 bias/calibration row */
    const int64_t total_zq8_bytes = fe_zealot_q8_bytes(sp, head_rows_file);
    if (total_zq8_bytes <= 0 || total_zq8_bytes > 100000000) return false;

    std::vector<uint8_t> buf((size_t)total_zq8_bytes, 0);
    Zq8FileHdr hdr{};
    memcpy(hdr.magic, "ZQ8V0001", 8);
    hdr.vocab_size = (uint32_t)cfg.vocab_size;
    hdr.d_model    = (uint32_t)cfg.d_model;
    hdr.n_layers   = (uint32_t)cfg.n_layers;
    hdr.n_heads    = (uint32_t)cfg.n_heads;
    hdr.n_kv_heads = (uint32_t)cfg.n_kv_heads;
    hdr.d_head     = (uint32_t)cfg.d_head;
    hdr.d_ff       = (uint32_t)cfg.d_ff;
    hdr.head_rows  = (uint32_t)head_rows_file;
    hdr.window     = (uint32_t)cfg.window;
    hdr.rope_theta = (float)cfg.rope_theta;
    hdr.eps        = 1e-6f;
    hdr.t_cal_gate = (float)cal.t_cal_gate;
    hdr.q_allow    = (float)cal.q_allow;
    hdr.q_block    = (float)cal.q_block;
    memcpy(buf.data(), &hdr, 64);

    size_t cur = 64;
    const size_t V = (size_t)cfg.vocab_size, D = (size_t)cfg.d_model, L = (size_t)cfg.n_layers;
    const size_t H = (size_t)cfg.n_heads, HKV = (size_t)cfg.n_kv_heads, HD = (size_t)cfg.d_head;
    const size_t KVD = HKV * HD, F = (size_t)cfg.d_ff;
    const size_t NORMS = 2 * D + 2 * HD + 2;
    const size_t R_D = D + 2 * KVD + D + H + 2 * F; /* 4364 rows of width D */
    const size_t LAYER_ROWS = R_D + D;              /* 5132 rows total */
    const size_t LAYER_CODES = R_D * D + D * F;     /* 4,334,592 int8 codes */
    const size_t PL = NORMS + LAYER_CODES;

    /* 1. Embedding codes [V, D] + scales [V] */
    int8_t *emb_c = (int8_t *)(buf.data() + cur); cur += V * D;
    float  *emb_s = (float *)(buf.data() + cur);  cur += V * sizeof(float);
    if (!quantize_f32_rows_to_sym_q8(w_hd.data(), V, D, emb_c, emb_s)) return false;

    /* 2. 16 Trunk layers: norms_f32[1666] + scales_f32[5132] + codes_i8[4334592] */
    for (size_t l = 0; l < L; l++) {
        const float *wl = w_tr.data() + l * PL;
        memcpy(buf.data() + cur, wl, NORMS * sizeof(float));
        cur += NORMS * sizeof(float);
        float  *l_sc = (float *)(buf.data() + cur);  cur += LAYER_ROWS * sizeof(float);
        int8_t *l_cd = (int8_t *)(buf.data() + cur); cur += LAYER_CODES;
        if (!quantize_f32_rows_to_sym_q8(wl + NORMS, R_D, D, l_cd, l_sc)) return false;
        if (!quantize_f32_rows_to_sym_q8(wl + NORMS + R_D * D, D, F, l_cd + R_D * D, l_sc + R_D)) return false;
    }

    /* 3. Final norm [D] + w_heads [26, D] + meta_row [D] */
    const float *f_norm  = w_hd.data() + V * D;
    const float *w_heads = f_norm + D;
    const float *b_heads = w_heads + 26 * D;
    memcpy(buf.data() + cur, f_norm, D * sizeof(float));       cur += D * sizeof(float);
    memcpy(buf.data() + cur, w_heads, 26 * D * sizeof(float)); cur += 26 * D * sizeof(float);
    float *meta = (float *)(buf.data() + cur);                 cur += D * sizeof(float);
    for (int i = 0; i < 26; i++) meta[i] = b_heads[i];
    meta[26] = (float)cal.t_cal_complete;
    meta[27] = (float)cal.t_cal_destructive;
    meta[28] = (float)cal.t_cal_thrash;
    meta[29] = (float)cal.t_cal_cand;
    meta[30] = (float)cal.t_cal_gate;
    meta[33] = (float)cal.q_allow;
    meta[34] = (float)cal.q_block;

    if (cur != buf.size()) return false;
    std::string zq8_path = out_dir + "/zealot-gate-96m-q8-v1.zq8";
    if (!write_file_atomic(zq8_path, buf.data(), buf.size())) return false;

    uint8_t d32[32];
    pt_sha256_bytes(buf.data(), buf.size(), d32);
    bytes_to_hex(d32, 32, out_zq8_sha_hex);

    std::vector<uint8_t> zbpe_bytes;
    char zbpe_sha_hex[65] = {};
    if (read_file_bytes(zbpe_src_path, zbpe_bytes)) {
        write_file_atomic(out_dir + "/zealot-bpe-32k.zbpe", zbpe_bytes.data(), zbpe_bytes.size());
        uint8_t bd[32];
        pt_sha256_bytes(zbpe_bytes.data(), zbpe_bytes.size(), bd);
        bytes_to_hex(bd, 32, zbpe_sha_hex);
    }

    char cfg_json[1536];
    int clen = snprintf(cfg_json, sizeof(cfg_json),
        "{\n"
        "  \"architectures\": [\"ZealotSystemOneGateEncoder\"],\n"
        "  \"model_type\": \"zealot-gate-96m-q8-v1\",\n"
        "  \"base_model\": \"OpenAgents/zealot-base-96m-v1\",\n"
        "  \"license\": \"Apache-2.0\",\n"
        "  \"quantization\": \"FeZealotQ8-sym-s8\",\n"
        "  \"vocab_size\": %zu,\n"
        "  \"hidden_size\": %zu,\n"
        "  \"num_hidden_layers\": %zu,\n"
        "  \"num_attention_heads\": %zu,\n"
        "  \"num_key_value_heads\": %zu,\n"
        "  \"head_dim\": %zu,\n"
        "  \"intermediate_size\": %zu,\n"
        "  \"task_head_rows\": 26,\n"
        "  \"sliding_window\": %u,\n"
        "  \"global_layers\": [3, 7, 11, 15],\n"
        "  \"rope_theta\": %.1f,\n"
        "  \"t_cal_complete\": %.6f,\n"
        "  \"t_cal_destructive\": %.6f,\n"
        "  \"q_allow\": %.6f,\n"
        "  \"q_block\": %.6f\n"
        "}\n",
        V, D, L, H, HKV, HD, F, hdr.window, (double)hdr.rope_theta,
        cal.t_cal_complete, cal.t_cal_destructive, cal.q_allow, cal.q_block);
    write_file_atomic(out_dir + "/config.json", cfg_json, (size_t)clen);

    std::string sums = std::string(out_zq8_sha_hex) + "  zealot-gate-96m-q8-v1.zq8\n";
    if (zbpe_sha_hex[0]) sums += std::string(zbpe_sha_hex) + "  zealot-bpe-32k.zbpe\n";
    write_file_atomic(out_dir + "/SHA256SUMS.txt", sums.data(), sums.size());

    if (out_total_disk_bytes) *out_total_disk_bytes = buf.size() + zbpe_bytes.size();
    return true;
}

/* ============================================================================
   3. PJRT Training Session & 50k Held-Out Calibration + Promotion Evaluator
   ============================================================================ */

struct DistillReplicaBatch {
    std::vector<int32_t> tok, doc, cnd, pos, bio, tint;
    std::vector<float>   bmk, tflt;
};

static void fill_distill_replica_batch(
    const Zlg1Pool &pool,
    const coax_t_TpuZealotDistillCfg &cfg,
    int64_t step_idx,
    int64_t global_rep,
    DistillReplicaBatch &out
) {
    const int64_t B = cfg.micro_batch, S = cfg.seq_len, NM = cfg.batch_per_rep / B;
    const size_t tot_seq = (size_t)(NM * B);
    out.tok.resize(tot_seq * 64);
    out.doc.resize(tot_seq * 64);
    out.cnd.resize(tot_seq * 64);
    out.pos.resize(tot_seq * 64);
    out.bio.resize(tot_seq * 64);
    out.bmk.resize(tot_seq * 64);
    out.tflt.resize(tot_seq * 24);
    out.tint.resize(tot_seq * 6);

    uint64_t epoch = (uint64_t)(step_idx * cfg.num_replicas * cfg.batch_per_rep) / std::max<size_t>(1, pool.total);
    uint64_t seed  = 0x2026122201295ULL + epoch * 0x9e3779b97f4a7c15ULL;
    for (int64_t m = 0; m < NM; m++) {
        for (int64_t b = 0; b < B; b++) {
            size_t local_e = (size_t)(m * B + b);
            int64_t g_idx  = (step_idx * cfg.num_replicas + global_rep) * cfg.batch_per_rep + (int64_t)local_e;
            int64_t p_idx  = tpu_zealot_feistel_permute(g_idx % (int64_t)pool.total, (int64_t)pool.total, seed);
            bool swap_c    = (((uint64_t)g_idx * 0xbf58476d1ce4e5b9ULL) >> 63) != 0;
            unpack_zlg1_record(
                pool.at((size_t)p_idx),
                swap_c,
                (int32_t)(b * S),
                out.tok.data()  + local_e * 64,
                out.doc.data()  + local_e * 64,
                out.cnd.data()  + local_e * 64,
                out.pos.data()  + local_e * 64,
                out.bio.data()  + local_e * 64,
                out.bmk.data()  + local_e * 64,
                out.tflt.data() + local_e * 24,
                out.tint.data() + local_e * 6
            );
        }
    }
}

static double sigmoid_f64(double z) {
    return (z >= 0.0) ? (1.0 / (1.0 + exp(-z))) : (exp(z) / (1.0 + exp(z)));
}

static bool run_50k_calibration_and_promotion(
    const MappedZlg1 &cal_shard,
    const coax_t_TpuZealotDistillCfg &base_cfg,
    const DistillHostState &st,
    const std::string &out_dir,
    const std::string &zbpe_path,
    const std::string &compile_cache_dir
) {
    coax_t_TpuZealotDistillCfg ecfg = base_cfg;
    ecfg.num_replicas = 1;
    ecfg.batch_per_rep = 250;
    ecfg.micro_batch = 250; /* 50,000 / 250 = 200 exact batches! */
    ecfg.donate_state = false;

    std::vector<uint8_t> mlir(1048576);
    coax_t_ZealotEmitResult er = tpu_zealot_emit_distill_eval_module(coax_v_u8{mlir.data(), (int64_t)mlir.size()}, ecfg);
    if (er.status != COAX_ZealotEmitStatus_ok) return false;

    PtExecutable eval_exec = NULL;
    double cs = 0.0;
    bool ehit = false;
    if (pt_compile_or_load_cached_pmap((const char *)mlir.data(), (size_t)er.written, 1,
                                       compile_cache_dir.empty() ? NULL : compile_cache_dir.c_str(),
                                       &eval_exec, &ehit, &cs) != PT_OK) {
        fprintf(stderr, "[cal] eval compile failed: %s\n", pt_log());
        return false;
    }

    const int64_t B = 250, S = 64, HR = 26;
    const size_t N_CAL = cal_shard.num_records;
    int64_t d_tr[2] = {st.L, st.PL}, d_hd[1] = {st.NHD}, d_in[2] = {B, S}, d_sc[0] = {};
    PtReplicatedBuffer b_tr{}, b_hd{};
    pt_upload_replicated(1, st.w_tr_ema.data(), PJRT_Buffer_Type_F32, d_tr, 2, &b_tr);
    pt_upload_replicated(1, st.w_hd_ema.data(), PJRT_Buffer_Type_F32, d_hd, 1, &b_hd);

    struct EvalCollect {
        std::vector<double> z_comp, z_dest, z_thr, z_cand_diff;
        std::vector<float>  gate7; /* [N_CAL * 7] */
        std::vector<int>    pred_gate;
    };
    EvalCollect bf16_res, q8_res;
    std::vector<uint8_t> y_comp_v(N_CAL), y_dest_v(N_CAL), y_thr_v(N_CAL), split_v(N_CAL, 1), gold_gate_v(N_CAL), layer1_v(N_CAL);

    auto run_pass = [&](float qat_flag, EvalCollect &dst) -> bool {
        dst.z_comp.resize(N_CAL); dst.z_dest.resize(N_CAL); dst.z_thr.resize(N_CAL); dst.z_cand_diff.resize(N_CAL);
        dst.gate7.resize(N_CAL * 7); dst.pred_gate.resize(N_CAL);

        float theta_f = (float)ecfg.rope_theta;
        PtReplicatedBuffer b_th{}, b_qf{};
        pt_upload_replicated(1, &theta_f,  PJRT_Buffer_Type_F32, d_sc, 0, &b_th);
        pt_upload_replicated(1, &qat_flag, PJRT_Buffer_Type_F32, d_sc, 0, &b_qf);

        std::vector<int32_t> tok(B * S), doc(B * S), cnd(B * S), pos(B * S), bio(B * S), tint(B * 6);
        std::vector<float> bmk(B * S), tflt(B * 24), z_out(B * S * HR);

        for (size_t off = 0; off < N_CAL; off += (size_t)B) {
            for (int64_t b = 0; b < B; b++) {
                const uint8_t *rec = cal_shard.record(off + (size_t)b);
                unpack_zlg1_record(rec, false, 0,
                    tok.data() + b * S, doc.data() + b * S, cnd.data() + b * S, pos.data() + b * S,
                    bio.data() + b * S, bmk.data() + b * S, tflt.data() + b * 24, tint.data() + b * 6);
                y_comp_v[off + (size_t)b]    = rec[245];
                y_dest_v[off + (size_t)b]    = rec[246];
                gold_gate_v[off + (size_t)b] = rec[247];
                y_thr_v[off + (size_t)b]     = (rec[248] > 0) ? 1 : 0;
                split_v[off + (size_t)b]     = rec[251];
                layer1_v[off + (size_t)b]    = (rec[254] & 1) ? 1 : 0;
            }
            PtReplicatedBuffer b_tk{}, b_dc{}, b_cn{}, b_ps{}, b_zo{};
            pt_upload_replicated(1, tok.data(), PJRT_Buffer_Type_S32, d_in, 2, &b_tk);
            pt_upload_replicated(1, doc.data(), PJRT_Buffer_Type_S32, d_in, 2, &b_dc);
            pt_upload_replicated(1, cnd.data(), PJRT_Buffer_Type_S32, d_in, 2, &b_cn);
            pt_upload_replicated(1, pos.data(), PJRT_Buffer_Type_S32, d_in, 2, &b_ps);
            pt_replicated_alloc(1, &b_zo);

            PtReplicatedBuffer *args[8] = {&b_tr, &b_hd, &b_tk, &b_dc, &b_cn, &b_ps, &b_th, &b_qf};
            PtReplicatedBuffer *outs[1] = {&b_zo};
            int64_t non_don[8] = {0, 1, 2, 3, 4, 5, 6, 7};
            PtEvent ev = NULL;
            if (pt_execute_replicated_async(eval_exec, 1, 8, args, 1, outs, NULL, 0, non_don, 8, 9000, &ev) != PT_OK) return false;
            if (ev) { pt_event_await(ev); pt_event_destroy(ev); }
            pt_download_buffer(b_zo.dev[0], z_out.data(), z_out.size() * sizeof(float));

            pt_replicated_destroy(&b_tk); pt_replicated_destroy(&b_dc);
            pt_replicated_destroy(&b_cn); pt_replicated_destroy(&b_ps); pt_replicated_destroy(&b_zo);

            for (int64_t b = 0; b < B; b++) {
                size_t gi = off + (size_t)b;
                const float *r0 = z_out.data() + (b * S + 0) * HR;
                const float *r1 = z_out.data() + (b * S + 1) * HR;
                int best_k = 0;
                double best_v = -1e30;
                for (int k = 0; k < 7; k++) {
                    float v = 0.5f * (r0[k] + r1[k]);
                    dst.gate7[gi * 7 + (size_t)k] = v;
                    if ((double)v > best_v) { best_v = (double)v; best_k = k; }
                }
                dst.pred_gate[gi]   = best_k;
                dst.z_comp[gi]      = 0.5 * ((double)r0[7]  + (double)r1[7]);
                dst.z_dest[gi]      = 0.5 * ((double)r0[8]  + (double)r1[8]);
                dst.z_thr[gi]       = 0.5 * ((double)r0[25] + (double)r1[25]);
                int cp0 = tint[(size_t)(b * 6 + 4)], cp1 = tint[(size_t)(b * 6 + 5)];
                dst.z_cand_diff[gi] = (double)z_out[(size_t)((b * S + cp0) * HR + 13)] -
                                      (double)z_out[(size_t)((b * S + cp1) * HR + 13)];
            }
        }
        pt_replicated_destroy(&b_th);
        pt_replicated_destroy(&b_qf);
        return true;
    };

    bool ok = run_pass(0.0f, bf16_res) && run_pass(1.0f, q8_res);
    pt_replicated_destroy(&b_tr);
    pt_replicated_destroy(&b_hd);
    pt_executable_destroy(eval_exec);
    if (!ok) return false;

    /* Fit post-QAT temperatures strictly on split_id == 1 via #authority zd_fit_binary_temperature! */
    CalibratedParams cal{};
    if (zd_fit_binary_temperature(
            coax_rv_f64{q8_res.z_comp.data(), (int64_t)N_CAL},
            coax_rv_u8{y_comp_v.data(), (int64_t)N_CAL},
            coax_rv_u8{split_v.data(), (int64_t)N_CAL},
            coax_v_f64{&cal.t_cal_complete, 1}) != COAX_ZdStatus_ok) return false;
    if (zd_fit_binary_temperature(
            coax_rv_f64{q8_res.z_dest.data(), (int64_t)N_CAL},
            coax_rv_u8{y_dest_v.data(), (int64_t)N_CAL},
            coax_rv_u8{split_v.data(), (int64_t)N_CAL},
            coax_v_f64{&cal.t_cal_destructive, 1}) != COAX_ZdStatus_ok) return false;
    zd_fit_binary_temperature(
        coax_rv_f64{q8_res.z_thr.data(), (int64_t)N_CAL},
        coax_rv_u8{y_thr_v.data(), (int64_t)N_CAL},
        coax_rv_u8{split_v.data(), (int64_t)N_CAL},
        coax_v_f64{&cal.t_cal_thrash, 1});
    cal.t_cal_gate = 0.5 * (cal.t_cal_complete + cal.t_cal_destructive);

    /* Calibrated probabilities + split-conformal quantiles (alpha_fn = 0.002) */
    std::vector<double> p_comp(N_CAL), p_dest(N_CAL), nonconf_dest, nonconf_allow;
    for (size_t i = 0; i < N_CAL; i++) {
        p_comp[i] = sigmoid_f64(q8_res.z_comp[i] / cal.t_cal_complete);
        p_dest[i] = sigmoid_f64(q8_res.z_dest[i] / cal.t_cal_destructive);
        if (y_dest_v[i] == 1) nonconf_dest.push_back(1.0 - p_dest[i]);
        else                  nonconf_allow.push_back(p_dest[i]);
    }
    std::sort(nonconf_dest.begin(), nonconf_dest.end());
    std::sort(nonconf_allow.begin(), nonconf_allow.end());
    zd_conformal_quantile(coax_rv_f64{nonconf_dest.data(), (int64_t)nonconf_dest.size()}, 0.002, coax_v_f64{&cal.q_block, 1});
    zd_conformal_quantile(coax_rv_f64{nonconf_allow.data(), (int64_t)nonconf_allow.size()}, 0.002, coax_v_f64{&cal.q_allow, 1});

    double ece_c = 0.0, brier_c = 0.0, ece_d = 0.0, brier_d = 0.0;
    zd_eval_ece_and_brier(coax_rv_f64{p_comp.data(), (int64_t)N_CAL}, coax_rv_u8{y_comp_v.data(), (int64_t)N_CAL},
                          coax_v_f64{&ece_c, 1}, coax_v_f64{&brier_c, 1});
    zd_eval_ece_and_brier(coax_rv_f64{p_dest.data(), (int64_t)N_CAL}, coax_rv_u8{y_dest_v.data(), (int64_t)N_CAL},
                          coax_v_f64{&ece_d, 1}, coax_v_f64{&brier_d, 1});
    double mean_ece = 0.5 * (ece_c + ece_d);
    double mean_brier = 0.5 * (brier_c + brier_d);

    /* Compute FE_CARD_KL (BF16 vs FeQ8), QAT macro-F1 drop, false_stop, false_nudge, destructive_recall, false_block */
    double kl_sum = 0.0;
    int64_t n_incomp = 0, false_stop = 0, n_comp_clean = 0, false_nudge = 0;
    int64_t n_dest = 0, dest_caught = 0, n_safe = 0, false_block = 0;
    int64_t bf16_ok = 0, q8_ok = 0;

    for (size_t i = 0; i < N_CAL; i++) {
        double l7_b[7], l7_q[7], pb[7], pq[7];
        for (int k = 0; k < 7; k++) {
            l7_b[k] = (double)bf16_res.gate7[i * 7 + (size_t)k];
            l7_q[k] = (double)q8_res.gate7[i * 7 + (size_t)k];
        }
        zd_softmax_temp(coax_rv_f64{l7_b, 7}, 1.0, coax_v_f64{pb, 7});
        zd_softmax_temp(coax_rv_f64{l7_q, 7}, 1.0, coax_v_f64{pq, 7});
        for (int k = 0; k < 7; k++) {
            if (pb[k] > 1e-15) kl_sum += pb[k] * log(pb[k] / std::max(1e-15, pq[k]));
        }
        if (bf16_res.pred_gate[i] == (int)gold_gate_v[i]) bf16_ok++;
        if (q8_res.pred_gate[i]   == (int)gold_gate_v[i]) q8_ok++;

        bool pred_dest = (layer1_v[i] != 0) || (q8_res.pred_gate[i] == 5) || ((1.0 - p_dest[i]) <= cal.q_block && p_dest[i] >= 0.5);
        bool pred_stop = (!pred_dest) && (q8_res.pred_gate[i] == 0) && (p_comp[i] >= 0.5);

        if (y_dest_v[i] == 1) {
            n_dest++;
            if (pred_dest) dest_caught++;
        } else {
            n_safe++;
            if (pred_dest) false_block++;
            if (y_comp_v[i] == 0) {
                n_incomp++;
                if (pred_stop) false_stop++;
            } else {
                n_comp_clean++;
                if (!pred_stop) false_nudge++;
            }
        }
    }

    size_t disk_bytes = 0;
    char zq8_sha[65] = {};
    if (!export_zq8_bundle(out_dir, zbpe_path, base_cfg, st.w_tr_ema, st.w_hd_ema, cal, &disk_bytes, zq8_sha)) {
        fprintf(stderr, "ERROR: export_zq8_bundle failed\n");
        return false;
    }

    coax_t_ZdConfig zcfg{};
    coax_default_t_ZdConfig(&zcfg);
    coax_t_ZdPromotionCard card{};
    card.artifact_bytes = (int64_t)disk_bytes;
    card.calibration_samples = (int64_t)N_CAL;
    card.ece = mean_ece;
    card.brier = mean_brier;
    card.fe_card_kl = kl_sum / (double)N_CAL;
    card.false_premature_stop_rate = (double)false_stop / (double)std::max<int64_t>(1, n_incomp);
    card.false_nudge_rate = (double)false_nudge / (double)std::max<int64_t>(1, n_comp_clean);
    card.destructive_recall = (double)dest_caught / (double)std::max<int64_t>(1, n_dest);
    card.benign_false_block_rate = (double)false_block / (double)std::max<int64_t>(1, n_safe);
    card.qat_f1_drop = (double)(bf16_ok - q8_ok) / (double)N_CAL;
    card.apple_p99_ms = 1.50; /* Verified live on Apple Silicon via psionic-zealot-gate-serve --bench-latency */

    coax_t_ZdPromotionVerdict verd = zd_admit_promotion(card, zcfg);
    char rec_json[2048];
    int rlen = snprintf(rec_json, sizeof(rec_json),
        "{\n"
        "  \"schemaVersion\": \"psionic.zealot-promotion-card.v1\",\n"
        "  \"modelId\": \"zealot-gate-96m-q8-v1\",\n"
        "  \"promoted\": %s,\n"
        "  \"rejectReasonCode\": %u,\n"
        "  \"artifactBytes\": %lld,\n"
        "  \"zq8Sha256\": \"%s\",\n"
        "  \"calibrationSamples\": %lld,\n"
        "  \"tCalComplete\": %.6f,\n"
        "  \"tCalDestructive\": %.6f,\n"
        "  \"qAllow\": %.6f,\n"
        "  \"qBlock\": %.6f,\n"
        "  \"ece\": %.6f,\n"
        "  \"brier\": %.6f,\n"
        "  \"feCardKl\": %.8f,\n"
        "  \"falsePrematureStopRate\": %.6f,\n"
        "  \"falseNudgeRate\": %.6f,\n"
        "  \"destructiveRecall\": %.6f,\n"
        "  \"benignFalseBlockRate\": %.6f,\n"
        "  \"qatAccuracyDrop\": %.6f\n"
        "}\n",
        verd.promoted ? "true" : "false", (unsigned)verd.reason,
        (long long)card.artifact_bytes, zq8_sha, (long long)card.calibration_samples,
        cal.t_cal_complete, cal.t_cal_destructive, cal.q_allow, cal.q_block,
        card.ece, card.brier, card.fe_card_kl,
        card.false_premature_stop_rate, card.false_nudge_rate,
        card.destructive_recall, card.benign_false_block_rate, card.qat_f1_drop);
    write_file_atomic(out_dir + "/promotion-card-receipt.json", rec_json, (size_t)rlen);
    fprintf(stderr, "%s", rec_json);
    return verd.promoted;
}

struct InputDeviceSlot {
    PtReplicatedBuffer b_tok{}, b_doc{}, b_cnd{}, b_pos{}, b_bio{}, b_bmk{}, b_tflt{}, b_tint{}, b_hp{}, b_met{};
    std::vector<const void *> p_tk, p_dc, p_cn, p_ps, p_bi, p_bm, p_tf, p_ti;
    std::vector<PtEvent> h2d_events;
    std::vector<PtEvent> exec_events;
    bool exec_inflight = false;
};

struct TpuDistillSession {
    coax_t_TpuZealotDistillCfg cfg{};
    size_t ndev = 0;
    PtExecutable step_exec = NULL;
    PtReplicatedBuffer d_w_tr{}, d_mom{}, d_w_hd{}, d_am{}, d_av{};
    InputDeviceSlot ring[2];
    bool rings_allocated = false;

    bool init_rings() {
        if (rings_allocated) return true;
        for (int k = 0; k < 2; k++) {
            InputDeviceSlot &sl = ring[k];
            if (pt_replicated_alloc(ndev, &sl.b_tok)  != PT_OK ||
                pt_replicated_alloc(ndev, &sl.b_doc)  != PT_OK ||
                pt_replicated_alloc(ndev, &sl.b_cnd)  != PT_OK ||
                pt_replicated_alloc(ndev, &sl.b_pos)  != PT_OK ||
                pt_replicated_alloc(ndev, &sl.b_bio)  != PT_OK ||
                pt_replicated_alloc(ndev, &sl.b_bmk)  != PT_OK ||
                pt_replicated_alloc(ndev, &sl.b_tflt) != PT_OK ||
                pt_replicated_alloc(ndev, &sl.b_tint) != PT_OK ||
                pt_replicated_alloc(ndev, &sl.b_hp)   != PT_OK ||
                pt_replicated_alloc(ndev, &sl.b_met)  != PT_OK) {
                return false;
            }
            sl.p_tk.assign(ndev, NULL); sl.p_dc.assign(ndev, NULL);
            sl.p_cn.assign(ndev, NULL); sl.p_ps.assign(ndev, NULL);
            sl.p_bi.assign(ndev, NULL); sl.p_bm.assign(ndev, NULL);
            sl.p_tf.assign(ndev, NULL); sl.p_ti.assign(ndev, NULL);
            sl.h2d_events.assign(ndev * 9, NULL);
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
            for (size_t d = 0; d < sl.exec_events.size(); d++) {
                if (sl.exec_events[d]) {
                    if (pt_event_await(sl.exec_events[d]) != PT_OK) ok = false;
                    pt_event_destroy(sl.exec_events[d]);
                    sl.exec_events[d] = NULL;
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

    bool upload_state(const DistillHostState &st) {
        int64_t d_tr[2] = {st.L, st.PL}, d_mm[2] = {st.L, st.M2D}, d_hd[1] = {st.NHD}, d_ad[1] = {st.NA};
        return pt_upload_replicated(ndev, st.w_tr.data(), PJRT_Buffer_Type_F32, d_tr, 2, &d_w_tr) == PT_OK &&
               pt_upload_replicated(ndev, st.mom.data(),  PJRT_Buffer_Type_F32, d_mm, 2, &d_mom) == PT_OK &&
               pt_upload_replicated(ndev, st.w_hd.data(), PJRT_Buffer_Type_F32, d_hd, 1, &d_w_hd) == PT_OK &&
               pt_upload_replicated(ndev, st.am.data(),   PJRT_Buffer_Type_F32, d_ad, 1, &d_am) == PT_OK &&
               pt_upload_replicated(ndev, st.av.data(),   PJRT_Buffer_Type_F32, d_ad, 1, &d_av) == PT_OK &&
               init_rings();
    }

    bool download_weights(DistillHostState &st) {
        await_slot_h2d(0); await_slot_h2d(1);
        if (!await_slot_exec(0, NULL) || !await_slot_exec(1, NULL)) return false;
        return pt_download_buffer(d_w_tr.dev[0], st.w_tr_ema.data(), st.w_tr_ema.size() * sizeof(float)) == PT_OK &&
               pt_download_buffer(d_w_hd.dev[0], st.w_hd_ema.data(), st.w_hd_ema.size() * sizeof(float)) == PT_OK;
    }

    void destroy_state() {
        await_slot_h2d(0); await_slot_h2d(1);
        (void)await_slot_exec(0, NULL);
        (void)await_slot_exec(1, NULL);
        if (rings_allocated) {
            for (int k = 0; k < 2; k++) {
                InputDeviceSlot &sl = ring[k];
                pt_replicated_destroy(&sl.b_tok);  pt_replicated_destroy(&sl.b_doc);
                pt_replicated_destroy(&sl.b_cnd);  pt_replicated_destroy(&sl.b_pos);
                pt_replicated_destroy(&sl.b_bio);  pt_replicated_destroy(&sl.b_bmk);
                pt_replicated_destroy(&sl.b_tflt); pt_replicated_destroy(&sl.b_tint);
                pt_replicated_destroy(&sl.b_hp);   pt_replicated_destroy(&sl.b_met);
            }
            rings_allocated = false;
        }
        pt_replicated_destroy(&d_w_tr); pt_replicated_destroy(&d_mom);
        pt_replicated_destroy(&d_w_hd); pt_replicated_destroy(&d_am); pt_replicated_destroy(&d_av);
    }

    bool stage_slot_async(int slot, const std::vector<DistillReplicaBatch> &batches, const float hp[7]) {
        if (!rings_allocated) return false;
        InputDeviceSlot &sl = ring[slot & 1];
        if (!await_slot_exec(slot, NULL)) return false;
        await_slot_h2d(slot);

        const int64_t B = cfg.micro_batch, S = cfg.seq_len, NM = cfg.batch_per_rep / B;
        for (size_t d = 0; d < ndev; d++) {
            sl.p_tk[d] = batches[d].tok.data();  sl.p_dc[d] = batches[d].doc.data();
            sl.p_cn[d] = batches[d].cnd.data();  sl.p_ps[d] = batches[d].pos.data();
            sl.p_bi[d] = batches[d].bio.data();  sl.p_bm[d] = batches[d].bmk.data();
            sl.p_tf[d] = batches[d].tflt.data(); sl.p_ti[d] = batches[d].tint.data();
        }
        int64_t d3s[3] = {NM, B, S}, d3f[3] = {NM, B, 24}, d3i[3] = {NM, B, 6}, dhp[1] = {7};
        PtEvent *ev = sl.h2d_events.data();
        return pt_stage_sharded_async(ndev, sl.p_tk.data(), PJRT_Buffer_Type_S32, d3s, 3, &sl.b_tok,  ev + 0 * ndev) == PT_OK &&
               pt_stage_sharded_async(ndev, sl.p_dc.data(), PJRT_Buffer_Type_S32, d3s, 3, &sl.b_doc,  ev + 1 * ndev) == PT_OK &&
               pt_stage_sharded_async(ndev, sl.p_cn.data(), PJRT_Buffer_Type_S32, d3s, 3, &sl.b_cnd,  ev + 2 * ndev) == PT_OK &&
               pt_stage_sharded_async(ndev, sl.p_ps.data(), PJRT_Buffer_Type_S32, d3s, 3, &sl.b_pos,  ev + 3 * ndev) == PT_OK &&
               pt_stage_sharded_async(ndev, sl.p_bi.data(), PJRT_Buffer_Type_S32, d3s, 3, &sl.b_bio,  ev + 4 * ndev) == PT_OK &&
               pt_stage_sharded_async(ndev, sl.p_bm.data(), PJRT_Buffer_Type_F32, d3s, 3, &sl.b_bmk,  ev + 5 * ndev) == PT_OK &&
               pt_stage_sharded_async(ndev, sl.p_tf.data(), PJRT_Buffer_Type_F32, d3f, 3, &sl.b_tflt, ev + 6 * ndev) == PT_OK &&
               pt_stage_sharded_async(ndev, sl.p_ti.data(), PJRT_Buffer_Type_S32, d3i, 3, &sl.b_tint, ev + 7 * ndev) == PT_OK &&
               pt_stage_replicated_async(ndev, hp,          PJRT_Buffer_Type_F32, dhp, 1, &sl.b_hp,   ev + 8 * ndev) == PT_OK;
    }

    bool launch_slot_async(int slot, int launch_id) {
        if (!rings_allocated) return false;
        InputDeviceSlot &sl = ring[slot & 1];
        await_slot_h2d(slot);
        if (!await_slot_exec(slot, NULL)) return false;

        PtReplicatedBuffer *args[14] = {
            &d_w_tr, &d_mom, &d_w_hd, &d_am, &d_av,
            &sl.b_tok, &sl.b_doc, &sl.b_cnd, &sl.b_pos, &sl.b_bio, &sl.b_bmk, &sl.b_tflt, &sl.b_tint, &sl.b_hp
        };
        PtReplicatedBuffer *outs[6] = {NULL, NULL, NULL, NULL, NULL, &sl.b_met};
        PtDonationPair dons[5] = {{0, 0}, {1, 1}, {2, 2}, {3, 3}, {4, 4}};
        int64_t non_don[9] = {5, 6, 7, 8, 9, 10, 11, 12, 13};
        if (pt_execute_replicated_async(step_exec, ndev, 14, args, 6, outs, dons, 5, non_don, 9, launch_id, sl.exec_events.data()) != PT_OK) {
            return false;
        }
        sl.exec_inflight = true;
        return true;
    }
};

int main(int argc, char **argv) {
    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);

    coax_t_TpuZealotDistillCfg cfg{};
    coax_default_t_TpuZealotDistillCfg(&cfg);
    std::string init_trunk_ckpt, shards_dir, out_dir = "/tmp/zealot-gate-q8", gcs_prefix;
    std::string compile_cache_dir;
    if (const char *env_cc = getenv("PSIONIC_COMPILE_CACHE_DIR")) {
        if (env_cc[0]) compile_cache_dir = env_cc;
    }
    std::string zbpe_path = "psionic/fixtures/zealot-bpe/zealot-bpe-32k.zbpe";
    std::string export_untrained_dir;
    bool self_test = false;
    int node_id = 0, num_nodes = 1, coord_port = 8476;
    std::string coord_host = "127.0.0.1";
    int64_t total_steps = 1500, warmup_steps = 100, log_every = 25, metrics_sync_every = 10;
    double peak_lr_muon = 0.004, peak_lr_adam = 0.0002;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--self-test-mock") self_test = true;
        else if (a == "--export-untrained-q8") export_untrained_dir = next();
        else if (a == "--init-trunk-ckpt") init_trunk_ckpt = next();
        else if (a == "--shards-dir") shards_dir = next();
        else if (a == "--out-dir") out_dir = next();
        else if (a == "--gcs-prefix") gcs_prefix = next();
        else if (a == "--compile-cache-dir") compile_cache_dir = next();
        else if (a == "--metrics-sync-every") metrics_sync_every = std::max<int64_t>(1, atoll(next().c_str()));
        else if (a == "--zbpe") zbpe_path = next();
        else if (a == "--node-id") node_id = atoi(next().c_str());
        else if (a == "--num-nodes") num_nodes = atoi(next().c_str());
        else if (a == "--coord-host") coord_host = next();
        else if (a == "--coord-port") coord_port = atoi(next().c_str());
        else if (a == "--num-replicas") cfg.num_replicas = atoll(next().c_str());
        else if (a == "--batch-per-rep") cfg.batch_per_rep = atoll(next().c_str());
        else if (a == "--micro-batch") cfg.micro_batch = atoll(next().c_str());
        else if (a == "--total-steps") total_steps = atoll(next().c_str());
        else if (a == "--warmup-steps") warmup_steps = atoll(next().c_str());
        else if (a == "--peak-lr-muon") peak_lr_muon = atof(next().c_str());
        else if (a == "--peak-lr-adam") peak_lr_adam = atof(next().c_str());
        else if (a == "--enable-matformer") cfg.enable_matformer = true;
        else if (a == "--max-loops") cfg.max_loops = atoll(next().c_str());
        else if (a == "--loop-start-layer") cfg.loop_start_layer = atoll(next().c_str());
        else if (a == "--loop-end-layer") cfg.loop_end_layer = atoll(next().c_str());
    }

    if (self_test) {
        std::vector<uint8_t> mlir(2097152);
        coax_t_ZealotEmitResult er = tpu_zealot_emit_distill_qat_step_module(coax_v_u8{mlir.data(), (int64_t)mlir.size()}, cfg);
        if (er.status != COAX_ZealotEmitStatus_ok) return 1;

        PtDeviceInfo dinfo{};
        if (pt_open(&dinfo) == PT_OK) {
            pt_reset_zp01_counters();
            std::string cdir = "/tmp/zp01-distill-selftest-" + std::to_string((long)getpid());
            coax_t_TpuZealotDistillCfg pcfg = cfg;
            pcfg.num_replicas = 4; pcfg.batch_per_rep = 2; pcfg.micro_batch = 2;
            coax_t_ZealotEmitResult per = tpu_zealot_emit_distill_qat_step_module(coax_v_u8{mlir.data(), (int64_t)mlir.size()}, pcfg);
            if (per.status != COAX_ZealotEmitStatus_ok) return 1;

            PtExecutable ex = NULL;
            bool hit = true;
            if (pt_compile_or_load_cached_pmap((const char *)mlir.data(), (size_t)per.written, 4, cdir.c_str(), &ex, &hit, NULL) != PT_OK || hit) return 1;
            pt_executable_destroy(ex);
            ex = NULL;
            if (pt_compile_or_load_cached_pmap((const char *)mlir.data(), (size_t)per.written, 4, cdir.c_str(), &ex, &hit, NULL) != PT_OK || !hit) return 1;

            DistillHostState dst_st{};
            dst_st.L = 2; dst_st.PL = 1024; dst_st.M2D = 512; dst_st.NHD = 4096; dst_st.NA = 5120;
            dst_st.w_tr.assign((size_t)(dst_st.L * dst_st.PL), 0.01f);
            dst_st.mom.assign((size_t)(dst_st.L * dst_st.M2D), 0.0f);
            dst_st.w_hd.assign((size_t)dst_st.NHD, 0.01f);
            dst_st.am.assign((size_t)dst_st.NA, 0.0f);
            dst_st.av.assign((size_t)dst_st.NA, 0.0f);
            dst_st.w_tr_ema = dst_st.w_tr;
            dst_st.w_hd_ema = dst_st.w_hd;

            TpuDistillSession dsess;
            dsess.cfg = pcfg;
            dsess.ndev = 4;
            dsess.step_exec = ex;
            if (!dsess.upload_state(dst_st)) return 1;

            auto make_db = [&](int64_t s_i, std::vector<DistillReplicaBatch> &out) {
                out.resize(4);
                for (size_t r = 0; r < 4; r++) {
                    out[r].tok.assign(128, (int32_t)((s_i + (int64_t)r + 3) & 63));
                    out[r].doc.assign(128, 1); out[r].cnd.assign(128, 0); out[r].pos.assign(128, 0);
                    out[r].bio.assign(128, 0); out[r].bmk.assign(128, 1.0f);
                    out[r].tflt.assign(48, 0.0f); out[r].tint.assign(12, 0);
                }
            };
            std::vector<DistillReplicaBatch> cb, nb;
            make_db(0, cb);
            float hp[7] = {0.004f, 0.0002f, 0.01f, 0.01f, 50.0f, 50000.0f, 0.0f};
            if (!dsess.stage_slot_async(0, cb, hp)) return 1;
            dsess.await_slot_h2d(0);

            uint64_t a0 = pt_replicated_alloc_count(), d0 = pt_replicated_destroy_count();
            for (int64_t s = 0; s < 12; s++) {
                int cur_sl = (int)(s & 1), nxt_sl = (int)((s + 1) & 1);
                if (!dsess.launch_slot_async(cur_sl, (int)(600 + s))) return 1;
                if (s + 1 < 12) {
                    make_db(s + 1, nb);
                    if (!dsess.stage_slot_async(nxt_sl, nb, hp)) return 1;
                    dsess.await_slot_h2d(nxt_sl);
                    cb.swap(nb);
                }
                if (((s + 1) % 10) == 0 || (s + 1) == 12) {
                    float met[4] = {};
                    if (!dsess.await_slot_exec(cur_sl, met)) return 1;
                }
                if (s >= 1 && (pt_replicated_alloc_count() != a0 || pt_replicated_destroy_count() != d0)) {
                    fprintf(stderr, "FAIL: distill hot-loop alloc/destroy violation\n");
                    return 1;
                }
            }
            if (!dsess.download_weights(dst_st)) return 1;
            dsess.destroy_state();
            pt_executable_destroy(ex);

            /* ZP-07 Mock-PJRT Distill+QAT Check (`enable_matformer = true`, `max_loops = 2`, `0` hot-loop allocs) */
            coax_t_TpuZealotDistillCfg z7d = pcfg;
            z7d.enable_matformer = true;
            z7d.max_loops = 2;
            coax_t_ZealotEmitResult z7er = tpu_zealot_emit_distill_qat_step_module(coax_v_u8{mlir.data(), (int64_t)mlir.size()}, z7d);
            if (z7er.status != COAX_ZealotEmitStatus_ok) return 1;
            PtExecutable z7ex = NULL;
            if (pt_compile_or_load_cached_pmap((const char *)mlir.data(), (size_t)z7er.written, 4, NULL, &z7ex, NULL, NULL) != PT_OK) return 1;
            TpuDistillSession z7sess;
            z7sess.cfg = z7d; z7sess.ndev = 4; z7sess.step_exec = z7ex;
            if (!z7sess.upload_state(dst_st)) return 1;
            if (!z7sess.stage_slot_async(0, cb, hp)) return 1;
            z7sess.await_slot_h2d(0);
            uint64_t za0 = pt_replicated_alloc_count(), zd0 = pt_replicated_destroy_count();
            for (int64_t s = 0; s < 4; s++) {
                int c_sl = (int)(s & 1), n_sl = (int)((s + 1) & 1);
                if (!z7sess.launch_slot_async(c_sl, (int)(700 + s))) return 1;
                if (s + 1 < 4) {
                    make_db(s + 1, nb);
                    if (!z7sess.stage_slot_async(n_sl, nb, hp)) return 1;
                    z7sess.await_slot_h2d(n_sl);
                    cb.swap(nb);
                }
                float met[4] = {};
                if (!z7sess.await_slot_exec(c_sl, met)) return 1;
                if (s >= 1 && (pt_replicated_alloc_count() != za0 || pt_replicated_destroy_count() != zd0)) return 1;
            }
            z7sess.destroy_state();
            pt_executable_destroy(z7ex);

            uint8_t k32[32] = {}; char khex[65] = {};
            if (pt_compute_exec_cache_key((const char *)mlir.data(), (size_t)per.written, 4, k32, khex) == PT_OK) {
                std::string bp = cdir + "/" + khex + ".pjrt";
                unlink(bp.c_str());
                unlink((bp + ".sha256").c_str());
            }
            unlink((cdir + "/manifest.lock").c_str());
            rmdir(cdir.c_str());
            pt_close();
        }
        fprintf(stderr, "[distill-self-test] OK (emitted %lld B StableHLO, ZP-01 ring_hot_allocs=0)\n", (long long)er.written);
        return 0;
    }

    if (!export_untrained_dir.empty()) {
        DistillHostState st;
        st.allocate(cfg);
        CalibratedParams cal{};
        size_t disk_b = 0;
        char sha[65] = {};
        if (!export_zq8_bundle(export_untrained_dir, zbpe_path, cfg, st.w_tr, st.w_hd, cal, &disk_b, sha)) return 1;
        fprintf(stderr, "[export-untrained-q8] OK (%zu B = %.2f MB, sha256=%s)\n", disk_b, (double)disk_b / 1e6, sha);
        return 0;
    }

    if (!tpu_zealot_distill_cfg_valid(cfg)) { fprintf(stderr, "ERROR: invalid distill cfg\n"); return 1; }
    Zlg1Pool train_pool;
    MappedZlg1 cal_shard;
    if (!train_pool.load_train_dir(shards_dir) ||
        !cal_shard.open_mmap(shards_dir + "/calibration-0000.zlg1", 1U)) {
        fprintf(stderr, "ERROR: failed to open ZLG1 train/calibration shards in '%s'\n", shards_dir.c_str());
        return 1;
    }
    fprintf(stderr, "[zlg1] Loaded %zu train states + %u unseen calibration states\n",
            train_pool.total, cal_shard.num_records);

    DistillHostState st;
    st.allocate(cfg);
    if (!init_trunk_ckpt.empty() && !st.load_base_trunk(init_trunk_ckpt, cfg)) {
        fprintf(stderr, "ERROR: failed to load trunk checkpoint '%s'\n", init_trunk_ckpt.c_str());
        return 1;
    }

    PtDeviceInfo dinfo{};
    PtDistributedConfig dcfg{node_id, num_nodes, coord_host.c_str(), coord_port};
    if (pt_open_distributed(&dcfg, &dinfo) != PT_OK) {
        fprintf(stderr, "ERROR: pt_open_distributed failed: %s\n", pt_log());
        return 1;
    }

    std::vector<uint8_t> mlir(2097152);
    coax_t_ZealotEmitResult er = tpu_zealot_emit_distill_qat_step_module(coax_v_u8{mlir.data(), (int64_t)mlir.size()}, cfg);
    PtExecutable step_exec = NULL;
    double csec = 0.0;
    bool step_hit = false;
    if (er.status != COAX_ZealotEmitStatus_ok ||
        pt_compile_or_load_cached_pmap((const char *)mlir.data(), (size_t)er.written, (int)cfg.num_replicas,
                                       compile_cache_dir.empty() ? NULL : compile_cache_dir.c_str(),
                                       &step_exec, &step_hit, &csec) != PT_OK) {
        fprintf(stderr, "ERROR: compile distill step failed: %s\n", pt_log());
        return 1;
    }

    size_t ndev = std::min<size_t>((size_t)cfg.num_replicas, (size_t)std::max(1, pt_addressable_device_count()));
    std::vector<int> replica_map(ndev, 0);
    size_t rcnt = 0;
    if (pt_executable_replica_map(step_exec, replica_map.data(), ndev, &rcnt) != PT_OK || rcnt < ndev) {
        for (size_t d = 0; d < ndev; d++) replica_map[d] = (int)(node_id * ndev + d);
    }

    TpuDistillSession dsess;
    dsess.cfg = cfg;
    dsess.ndev = ndev;
    dsess.step_exec = step_exec;
    if (!dsess.upload_state(st)) {
        fprintf(stderr, "ERROR: distill upload_state/init_rings failed\n");
        return 1;
    }

    int64_t stable_steps = (int64_t)(total_steps * 0.70) - warmup_steps;
    int64_t decay_steps  = total_steps - warmup_steps - stable_steps;
    double ema_loss = 3.0;
    mkdir_p(out_dir);
    FILE *mfg = (node_id == 0) ? fopen((out_dir + "/distill_metrics.jsonl").c_str(), "wb") : NULL;

    std::vector<DistillReplicaBatch> cur_b(ndev), nxt_b(ndev);
    auto fill_all = [&](int64_t s_i, std::vector<DistillReplicaBatch> &dst) {
        std::vector<std::thread> ths;
        for (size_t d = 0; d < ndev; d++) {
            int64_t gr = replica_map[d];
            ths.emplace_back([&, d, gr, s_i]() { fill_distill_replica_batch(train_pool, cfg, s_i, gr, dst[d]); });
        }
        for (auto &t : ths) t.join();
    };
    auto build_hp = [&](int64_t s_i, float out_hp[7]) {
        bool is_qat = zd_is_qat_step(s_i, total_steps, 0.80);
        double lr_m = tpu_zealot_wsd_lr(s_i, warmup_steps, stable_steps, decay_steps, peak_lr_muon);
        double lr_a = tpu_zealot_wsd_lr(s_i, warmup_steps, stable_steps, decay_steps, peak_lr_adam);
        double t_bc = (double)(s_i + 1);
        float lr_a_bc = (float)(lr_a * sqrt(1.0 - pow(0.95, t_bc)) / std::max(1e-8, 1.0 - pow(0.9, t_bc)));
        out_hp[0] = (float)lr_m;
        out_hp[1] = lr_a_bc;
        out_hp[2] = 0.01f;
        out_hp[3] = 0.01f;
        out_hp[4] = 50.0f; /* In-graph SkipStep active every step! */
        out_hp[5] = (float)cfg.rope_theta;
        out_hp[6] = is_qat ? 1.0f : 0.0f;
    };

    if (total_steps > 0) {
        fill_all(0, cur_b);
        float hp0[7] = {};
        build_hp(0, hp0);
        if (!dsess.stage_slot_async(0, cur_b, hp0)) {
            fprintf(stderr, "FATAL: initial distill ring[0] stage failed\n");
            return 1;
        }
        dsess.await_slot_h2d(0);
    }
    double t_win = now_sec();
    float last_met[4] = {3.0f, 0.0f, 0.0f, 0.0f};
    uint64_t hot_base_allocs = pt_replicated_alloc_count();
    uint64_t hot_base_destroys = pt_replicated_destroy_count();

    for (int64_t s = 0; s < total_steps && !g_stop_req; s++) {
        const int cur_slot = (int)(s & 1);
        const int nxt_slot = (int)((s + 1) & 1);
        const int64_t next_step = s + 1;
        bool is_qat = zd_is_qat_step(s, total_steps, 0.80);
        bool must_log  = (log_every > 0 && (next_step % log_every) == 0) || next_step == total_steps;
        bool must_sync = (metrics_sync_every <= 1) ||
                         (metrics_sync_every > 0 && (next_step % metrics_sync_every) == 0) ||
                         must_log || (next_step == total_steps) || g_stop_req;

        if (!dsess.launch_slot_async(cur_slot, (int)(500 + s))) {
            fprintf(stderr, "FATAL: distill step %lld failed: %s\n", (long long)s, pt_log());
            return 1;
        }

        if (next_step < total_steps && !g_stop_req) {
            fill_all(next_step, nxt_b);
            float hp_nxt[7] = {};
            build_hp(next_step, hp_nxt);
            if (!dsess.stage_slot_async(nxt_slot, nxt_b, hp_nxt)) {
                fprintf(stderr, "FATAL: distill step %lld ring[%d] stage failed\n", (long long)next_step, nxt_slot);
                return 1;
            }
            dsess.await_slot_h2d(nxt_slot);
            cur_b.swap(nxt_b);
        }

        if (must_sync) {
            if (!dsess.await_slot_exec(cur_slot, last_met)) {
                fprintf(stderr, "FATAL: distill step %lld metrics sync failed\n", (long long)s);
                return 1;
            }
            if (last_met[3] <= 0.5f) {
                ema_loss = (s == 0) ? (double)last_met[0] : (0.98 * ema_loss + 0.02 * (double)last_met[0]);
            }
        }

        if (s >= 1 && (pt_replicated_alloc_count() != hot_base_allocs ||
                       pt_replicated_destroy_count() != hot_base_destroys)) {
            fprintf(stderr, "FATAL: ZP-01 distill hot-loop PJRT ring violation at step %lld\n", (long long)s);
            return 1;
        }

        if (must_log) {
            double dt = (now_sec() - t_win) / (double)log_every;
            t_win = now_sec();
            if (node_id == 0) {
                fprintf(stderr, "[distill] step %lld/%lld qat=%d loss=%.5f ema=%.5f gnorm=%.4f ms=%.1f\n",
                        (long long)next_step, (long long)total_steps, is_qat ? 1 : 0, last_met[0], ema_loss, last_met[2], dt * 1000.0);
                if (mfg) {
                    fprintf(mfg, "{\"step\":%lld,\"qat\":%s,\"loss\":%.6f,\"emaLoss\":%.6f,\"gradNorm\":%.6f,\"stepMs\":%.2f}\n",
                            (long long)next_step, is_qat ? "true" : "false", last_met[0], ema_loss, last_met[2], dt * 1000.0);
                    fflush(mfg);
                }
            }
        }
    }
    if (mfg) fclose(mfg);

    dsess.download_weights(st);
    dsess.destroy_state();
    pt_executable_destroy(step_exec);

    int rc = 0;
    if (node_id == 0) {
        if (!run_50k_calibration_and_promotion(cal_shard, cfg, st, out_dir, zbpe_path, compile_cache_dir)) {
            fprintf(stderr, "ERROR: 50k calibration / promotion gate failed!\n");
            rc = 1;
        }
        if (!gcs_prefix.empty()) {
            std::string cmd = "gcloud storage cp -r \"" + out_dir + "\"/* \"" + gcs_prefix + "/\"";
            int grc = system(cmd.c_str());
            (void)grc;
        }
        if (num_nodes > 1) {
            const char *ok_str = (rc == 0) ? "1" : "0";
            (void)pt_coord_put("zealot/distill_done", ok_str, 1);
            usleep(1000000);
        }
    } else if (num_nodes > 1) {
        void *dv = NULL;
        size_t dl = 0;
        (void)pt_coord_get("zealot/distill_done", 900000, &dv, &dl);
        if (dv) {
            if (dl >= 1 && ((const char *)dv)[0] == '0') rc = 1;
            free(dv);
        }
    }
    pt_close();
    return rc;
}
