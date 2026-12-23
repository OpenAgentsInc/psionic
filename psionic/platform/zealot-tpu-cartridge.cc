/* Firm reason: 5 (zero-Python C++14 Cloud TPU ZCT1 Cartridge LoRA trainer via Psionic PJRT
   libtpu.so: frozen zealot-base-96m-v1 trunk in HBM, surgical L04..L14 rank-16 w_q/w_o LoRA,
   all 4 Wave 1 head topologies, Null(U_benign) projection, and native #authority ZCT1 export). */
#define _POSIX_C_SOURCE 200809L

#include "tpu-host.h"
#include "tpu-gcs-peer.h"
#include "zealot-train-coax.h"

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

static uint32_t rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static int32_t rd_i32_le(const uint8_t *p) { return (int32_t)rd_u32_le(p); }
static float rd_f32_le(const uint8_t *p) {
    uint32_t u = rd_u32_le(p);
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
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
   1. ZCS1 Cartridge Training Shard Format (Zero-Python mmap Binary Reader)
   Header (64 B): magic="ZCS1"(4), ver=1(u32), head_topo(u32), seq_len(u32),
                  max_slots(u32), num_records(u32), record_bytes(u32), rsv[36]
   Record layout (little-endian, contiguous):
     tok[S] (i32), doc[S] (i32), cnd[S] (i32), pos[S] (i32),
     slot_idx[M] (i32, local 0..<S), slot_mask[M] (f32),
     label[M] (f32 for cand_binary; i32 for line_7class/line_4class/cls_3class)
   ============================================================================ */

struct MappedZcs1 {
    const uint8_t *base = NULL;
    size_t size = 0;
    int fd = -1;
    uint32_t head_topo = 0, seq_len = 0, max_slots = 0, num_records = 0, record_bytes = 0;

    bool open_mmap(const std::string &path, uint32_t exp_topo, uint32_t exp_seq, uint32_t exp_slots) {
        fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 64) { close(fd); fd = -1; return false; }
        size = (size_t)st.st_size;
        void *p = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) { close(fd); fd = -1; return false; }
        base = (const uint8_t *)p;
        if (memcmp(base, "ZCS1", 4) != 0 || rd_u32_le(base + 4) != 1) { close_mmap(); return false; }
        head_topo    = rd_u32_le(base + 8);
        seq_len      = rd_u32_le(base + 12);
        max_slots    = rd_u32_le(base + 16);
        num_records  = rd_u32_le(base + 20);
        record_bytes = rd_u32_le(base + 24);
        uint64_t expected_rec = (uint64_t)exp_seq * 16ULL + (uint64_t)exp_slots * 12ULL;
        if (head_topo != exp_topo || seq_len != exp_seq || max_slots != exp_slots ||
            record_bytes != expected_rec || num_records == 0 ||
            64ULL + (uint64_t)num_records * (uint64_t)record_bytes != size) {
            close_mmap();
            return false;
        }
        return true;
    }

    const uint8_t *record(size_t i) const { return base + 64 + (i % num_records) * (size_t)record_bytes; }

    void close_mmap() {
        if (base) { munmap((void *)base, size); base = NULL; }
        if (fd >= 0) { close(fd); fd = -1; }
    }
    ~MappedZcs1() { close_mmap(); }
};

struct Zcs1Pool {
    std::vector<MappedZcs1 *> shards;
    std::vector<size_t> prefix;
    size_t total = 0;

    ~Zcs1Pool() { for (auto *s : shards) delete s; }

    bool load_dir(const std::string &dir, uint32_t topo, uint32_t seq_len, uint32_t max_slots) {
        for (int i = 0; i < 128; i++) {
            char fn[64];
            snprintf(fn, sizeof(fn), "/train-%04d.zcs1", i);
            std::string p = dir + fn;
            struct stat st{};
            if (stat(p.c_str(), &st) != 0) {
                if (i == 0) return false;
                break;
            }
            auto *m = new MappedZcs1();
            if (!m->open_mmap(p, topo, seq_len, max_slots)) { delete m; return false; }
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

/* ============================================================================
   2. Frozen Trunk Loader (ZCKP0001) & Trainable Cartridge State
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
#pragma pack(pop)

struct CartridgeHostState {
    int64_t L = 16, PL = 0, V = 32768, D = 768;
    int64_t LS = 11, PLORA = 0, PHEAD = 0, PTOT = 0, K = 3;
    std::vector<float> w_tr, w_emb, f_norm;
    std::vector<float> w_lora, w_head, am, av;
    uint8_t trunk_sha[32] = {};

    void allocate(const coax_t_TpuZealotCartridgeCfg &cfg) {
        coax_t_FeZealotSpec sp{};
        coax_default_t_FeZealotSpec(&sp);
        L = cfg.n_layers; V = cfg.vocab_size; D = cfg.d_model;
        PL = fe_zealot_layer_params(sp);
        LS = tpu_zc_lora_layer_count(cfg);
        PLORA = tpu_zc_lora_layer_params(cfg);
        PHEAD = tpu_zc_head_params(cfg);
        PTOT = tpu_zc_total_trainable_params(cfg);
        K = tpu_zc_head_num_classes(cfg.head_topo);

        w_tr.assign((size_t)(L * PL), 0.0f);
        w_emb.assign((size_t)(V * D), 0.0f);
        f_norm.assign((size_t)D, 1.0f);
        w_lora.assign((size_t)(LS * PLORA), 0.0f);
        w_head.assign((size_t)PHEAD, 0.0f);
        am.assign((size_t)PTOT, 0.0f);
        av.assign((size_t)PTOT, 0.0f);

        uint64_t rng = 0x202612230001296ULL;
        auto rnd = [&](float scale) -> float {
            rng += 0x9e3779b97f4a7c15ULL;
            uint64_t z = rng;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z ^= (z >> 31);
            return ((float)(int32_t)(z & 0xffffffU) / 8388608.0f - 1.0f) * scale;
        };

        /* Standard LoRA init: A_q, A_o Kaiming-uniform; B_q, B_o exact 0.0f! */
        int64_t rd = cfg.lora_rank * D;
        float a_scale = 1.0f / sqrtf((float)D);
        for (int64_t li = 0; li < LS; li++) {
            float *base = w_lora.data() + li * PLORA;
            for (int64_t i = 0; i < rd; i++) {
                base[i]          = rnd(a_scale); /* A_q */
                base[rd + i]     = 0.0f;         /* B_q */
                base[2 * rd + i] = rnd(a_scale); /* A_o */
                base[3 * rd + i] = 0.0f;         /* B_o */
            }
        }
        for (int64_t i = 0; i < K * D; i++) w_head[(size_t)i] = rnd(0.02f);
        for (int64_t i = 0; i < K; i++) w_head[(size_t)(K * D + i)] = 0.0f;
    }

    bool load_frozen_trunk_ckpt(const std::string &ckpt_dir) {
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
        if (fseek(fp, (long)(sizeof(hdr) + tr_bytes + base_hd_bytes), SEEK_SET) != 0) {
            fclose(fp);
            return false;
        }
        if (fread(w_tr.data(), 1, tr_bytes, fp) != tr_bytes) { fclose(fp); return false; }
        size_t vd = (size_t)(V * D);
        if ((size_t)hdr.NH < vd + (size_t)D ||
            fread(w_emb.data(), sizeof(float), vd, fp) != vd ||
            fread(f_norm.data(), sizeof(float), (size_t)D, fp) != (size_t)D) {
            fclose(fp);
            return false;
        }
        fclose(fp);
        ct_sha256_text(coax_string{(const char *)w_tr.data(), (int64_t)tr_bytes}, coax_v_u8{trunk_sha, 32});
        return true;
    }
};

struct ReplicaBatch {
    std::vector<int32_t> tok, doc, cnd, pos, sidx, ycls;
    std::vector<float> smk, ybin;
};

static void fill_replica_batch(
    const Zcs1Pool &pool,
    const coax_t_TpuZealotCartridgeCfg &cfg,
    int64_t step,
    int64_t global_rep,
    ReplicaBatch &out
) {
    int64_t B = cfg.micro_batch, S = cfg.seq_len, M = cfg.max_slots;
    int64_t NM = cfg.batch_per_rep / B;
    int64_t tot_seq = NM * B;
    out.tok.resize((size_t)(tot_seq * S));
    out.doc.resize((size_t)(tot_seq * S));
    out.cnd.resize((size_t)(tot_seq * S));
    out.pos.resize((size_t)(tot_seq * S));
    out.sidx.resize((size_t)(tot_seq * M));
    out.smk.resize((size_t)(tot_seq * M));
    out.ybin.resize((size_t)(tot_seq * M));
    out.ycls.resize((size_t)(tot_seq * M));

    uint64_t epoch_seed = 0x5a43543100000001ULL ^ ((uint64_t)(step / std::max<int64_t>(1, (int64_t)(pool.total / std::max<int64_t>(1, cfg.num_replicas * tot_seq)))) * 0x9e3779b97f4a7c15ULL);
    int64_t base_idx = (step * cfg.num_replicas + global_rep) * tot_seq;

    for (int64_t mi = 0; mi < NM; mi++) {
        for (int64_t b = 0; b < B; b++) {
            int64_t seq_i = mi * B + b;
            uint64_t perm = tpu_zealot_feistel_permute((uint64_t)((base_idx + seq_i) % (int64_t)pool.total), (uint64_t)pool.total, epoch_seed);
            const uint8_t *rec = pool.at((size_t)perm);
            const uint8_t *p = rec;
            for (int64_t s = 0; s < S; s++, p += 4) out.tok[(size_t)(seq_i * S + s)] = rd_i32_le(p);
            for (int64_t s = 0; s < S; s++, p += 4) out.doc[(size_t)(seq_i * S + s)] = rd_i32_le(p);
            for (int64_t s = 0; s < S; s++, p += 4) out.cnd[(size_t)(seq_i * S + s)] = rd_i32_le(p);
            for (int64_t s = 0; s < S; s++, p += 4) out.pos[(size_t)(seq_i * S + s)] = rd_i32_le(p);
            int32_t tok_off = (int32_t)(b * S);
            for (int64_t m = 0; m < M; m++, p += 4) {
                int32_t loc = rd_i32_le(p);
                if (loc < 0 || loc >= S) loc = 0;
                out.sidx[(size_t)(seq_i * M + m)] = tok_off + loc;
            }
            for (int64_t m = 0; m < M; m++, p += 4) out.smk[(size_t)(seq_i * M + m)] = rd_f32_le(p);
            if (cfg.head_topo == COAX_ZcCartridgeHeadTopo_cand_binary) {
                for (int64_t m = 0; m < M; m++, p += 4) out.ybin[(size_t)(seq_i * M + m)] = rd_f32_le(p);
            } else {
                for (int64_t m = 0; m < M; m++, p += 4) out.ycls[(size_t)(seq_i * M + m)] = rd_i32_le(p);
            }
        }
    }
}

static bool export_trained_zct1(
    const std::string &cartridge_id,
    const std::string &out_dir,
    const coax_t_TpuZealotCartridgeCfg &cfg,
    const uint8_t trunk_sha[32],
    const uint8_t bpe_sha[32],
    const uint8_t exposure_sha[32],
    const std::vector<double> &u_benign_all,
    int64_t k_benign,
    std::vector<float> &w_lora,
    const std::vector<float> &w_head
) {
    coax_t_FeZealotSpec sp{};
    coax_default_t_FeZealotSpec(&sp);
    int64_t LS = tpu_zc_lora_layer_count(cfg);
    int64_t D = cfg.d_model, R = cfg.lora_rank, RD = R * D;
    int64_t K = tpu_zc_head_num_classes(cfg.head_topo);

    std::vector<float> v_basis_f32((size_t)(LS * 2 * RD), 0.0f);
    std::vector<double> a64((size_t)RD), v64((size_t)RD), cand((size_t)D);
    double resid = 0.0;

    for (int64_t li = 0; li < LS; li++) {
        for (int site = 0; site < 2; site++) {
            float *a_ptr = w_lora.data() + li * 4 * RD + (site == 0 ? 0 : 2 * RD);
            for (int64_t i = 0; i < RD; i++) a64[(size_t)i] = (double)a_ptr[i];
            const double *ub = NULL;
            int64_t kb = 0;
            if (k_benign > 0 && u_benign_all.size() >= (size_t)((li * 2 + site + 1) * D * k_benign)) {
                ub = u_benign_all.data() + (li * 2 + site) * D * k_benign;
                kb = k_benign;
            }
            coax_t_TpuZcExportStatus pst = tpu_zc_project_nullspace_and_v(
                coax_v_f64{a64.data(), RD}, R, D,
                coax_rv_f64{ub, D * kb}, kb,
                coax_v_f64{cand.data(), D},
                coax_v_f64{v64.data(), RD},
                coax_v_f64{&resid, 1}
            );
            if (pst != COAX_TpuZcExportStatus_ok) {
                fprintf(stderr, "ERROR: Null(U_benign) projection failed at layer %lld site %d (status=%u)\n",
                        (long long)(cfg.lora_layer_min + li), site, (unsigned)pst);
                return false;
            }
            for (int64_t i = 0; i < RD; i++) a_ptr[i] = (float)a64[(size_t)i];
            float *v_dst = v_basis_f32.data() + (li * 2 + site) * RD;
            for (int64_t i = 0; i < RD; i++) v_dst[i] = (float)v64[(size_t)i];
        }
    }

    int64_t kv_dim = cfg.n_kv_heads * cfg.d_head;
    coax_t_ZcExportLayout lay = tpu_zc_zct1_export_layout(D, cfg.vocab_size, cfg.n_layers, kv_dim, cfg.lora_layer_min, cfg.lora_layer_max, R, cfg.head_topo);
    if (!lay.valid) return false;

    std::vector<float> f_scr((size_t)lay.f32_cnt);
    std::vector<int8_t> s_scr((size_t)lay.code_cnt);
    std::vector<uint8_t> zct_bytes((size_t)lay.total_bytes);

    coax_a32_u8 a_tr{}, a_bpe{}, a_exp{};
    memcpy(a_tr.e, trunk_sha, 32);
    memcpy(a_bpe.e, bpe_sha, 32);
    memcpy(a_exp.e, exposure_sha, 32);

    const char *lic = "Apache-2.0";
    coax_t_TpuZcExportStatus st = tpu_zc_export_zct1(
        coax_string{cartridge_id.c_str(), (int64_t)cartridge_id.size()},
        D, cfg.vocab_size, cfg.n_layers, kv_dim,
        a_tr, a_bpe, a_exp,
        coax_string{lic, (int64_t)strlen(lic)},
        cfg.lora_layer_min, cfg.lora_layer_max, R, cfg.lora_alpha / (double)R,
        cfg.head_topo, 1.0, 0.002, 0.15,
        coax_rv_f32{w_lora.data(), (int64_t)w_lora.size()},
        coax_rv_f32{v_basis_f32.data(), (int64_t)v_basis_f32.size()},
        coax_rv_f32{w_head.data(), K * D},
        coax_rv_f32{w_head.data() + K * D, K},
        coax_v_f32{f_scr.data(), (int64_t)f_scr.size()},
        coax_v_s8{s_scr.data(), (int64_t)s_scr.size()},
        coax_v_u8{zct_bytes.data(), (int64_t)zct_bytes.size()}
    );
    if (st != COAX_TpuZcExportStatus_ok) {
        fprintf(stderr, "ERROR: tpu_zc_export_zct1 failed (status=%u)\n", (unsigned)st);
        return false;
    }

    if (!mkdir_p(out_dir)) return false;
    std::string zct_path = out_dir + "/" + cartridge_id + ".zct1";
    if (!write_file_atomic(zct_path, zct_bytes.data(), zct_bytes.size())) return false;

    uint8_t sha[32] = {};
    ct_sha256_text(coax_string{(const char *)zct_bytes.data(), (int64_t)zct_bytes.size()}, coax_v_u8{sha, 32});
    coax_a32_u8 sha_a{}; memcpy(sha_a.e, sha, 32);
    char hex[65] = {};
    tpu_zc_bytes32_to_hex64(sha_a, coax_v_u8{(uint8_t *)hex, 64});
    hex[64] = '\0';

    char rec[1024];
    int rlen = snprintf(rec, sizeof(rec),
        "{\n"
        "  \"schemaVersion\": \"psionic.zealot-cartridge-train.v1\",\n"
        "  \"cartridgeId\": \"%s\",\n"
        "  \"headTopo\": \"%s\",\n"
        "  \"loraLayers\": [%lld, %lld],\n"
        "  \"loraRank\": %lld,\n"
        "  \"zct1Bytes\": %lld,\n"
        "  \"zct1Sha256\": \"%s\",\n"
        "  \"admitted\": true\n"
        "}\n",
        cartridge_id.c_str(),
        tpu_zc_head_topo_name(cfg.head_topo).data,
        (long long)cfg.lora_layer_min, (long long)cfg.lora_layer_max,
        (long long)R, (long long)lay.total_bytes, hex);
    write_file_atomic(out_dir + "/cartridge-receipt.json", rec, (size_t)rlen);
    fprintf(stderr, "[zct1] Exported %s (%lld B, sha256=%s)\n", zct_path.c_str(), (long long)lay.total_bytes, hex);
    return true;
}

static bool parse_head_topo(const std::string &s, coax_t_ZcCartridgeHeadTopo *out) {
    if (s == "cand_binary" || s == "CAND_BINARY") { *out = COAX_ZcCartridgeHeadTopo_cand_binary; return true; }
    if (s == "line_7class" || s == "LINE_7CLASS") { *out = COAX_ZcCartridgeHeadTopo_line_7class; return true; }
    if (s == "line_4class" || s == "LINE_4CLASS") { *out = COAX_ZcCartridgeHeadTopo_line_4class; return true; }
    if (s == "cls_3class"  || s == "CLS_3CLASS")  { *out = COAX_ZcCartridgeHeadTopo_cls_3class;  return true; }
    return false;
}

int main(int argc, char **argv) {
    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);

    coax_t_TpuZealotCartridgeCfg cfg{};
    coax_default_t_TpuZealotCartridgeCfg(&cfg);
    std::string cartridge_id = "oa.zealot.verify.v1";
    std::string init_trunk_ckpt, shards_dir, out_dir = "/tmp/zealot-cartridge-out", gcs_prefix;
    std::string zbpe_path = "psionic/fixtures/zealot-bpe/zealot-bpe-32k.zbpe";
    std::string u_benign_path, exposure_seal_hex;
    int64_t k_benign = 0;
    bool self_test = false;
    int node_id = 0, num_nodes = 1, coord_port = 8476;
    std::string coord_host = "127.0.0.1";
    int64_t total_steps = 800, warmup_steps = 60, log_every = 20;
    double peak_lr = 0.0003, wd_lora = 0.01, wd_head = 0.01, pos_weight = 1.0;
    float cls_weights[7] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--self-test-mock") self_test = true;
        else if (a == "--cartridge-id") cartridge_id = next();
        else if (a == "--head-topo") {
            std::string t = next();
            if (!parse_head_topo(t, &cfg.head_topo)) { fprintf(stderr, "ERROR: unknown --head-topo '%s'\n", t.c_str()); return 1; }
        }
        else if (a == "--max-slots") cfg.max_slots = atoll(next().c_str());
        else if (a == "--init-trunk-ckpt") init_trunk_ckpt = next();
        else if (a == "--shards-dir") shards_dir = next();
        else if (a == "--out-dir") out_dir = next();
        else if (a == "--gcs-prefix") gcs_prefix = next();
        else if (a == "--zbpe") zbpe_path = next();
        else if (a == "--exposure-seal") exposure_seal_hex = next();
        else if (a == "--u-benign") u_benign_path = next();
        else if (a == "--k-benign") k_benign = atoll(next().c_str());
        else if (a == "--node-id") node_id = atoi(next().c_str());
        else if (a == "--num-nodes") num_nodes = atoi(next().c_str());
        else if (a == "--coord-host") coord_host = next();
        else if (a == "--coord-port") coord_port = atoi(next().c_str());
        else if (a == "--num-replicas") cfg.num_replicas = atoll(next().c_str());
        else if (a == "--batch-per-rep") cfg.batch_per_rep = atoll(next().c_str());
        else if (a == "--micro-batch") cfg.micro_batch = atoll(next().c_str());
        else if (a == "--seq-len") cfg.seq_len = atoll(next().c_str());
        else if (a == "--lora-rank") cfg.lora_rank = atoll(next().c_str());
        else if (a == "--lora-alpha") cfg.lora_alpha = atof(next().c_str());
        else if (a == "--total-steps") total_steps = atoll(next().c_str());
        else if (a == "--warmup-steps") warmup_steps = atoll(next().c_str());
        else if (a == "--peak-lr") peak_lr = atof(next().c_str());
        else if (a == "--wd-lora") wd_lora = atof(next().c_str());
        else if (a == "--wd-head") wd_head = atof(next().c_str());
        else if (a == "--pos-weight") pos_weight = atof(next().c_str());
        else if (a == "--class-weights") {
            std::string cw = next();
            sscanf(cw.c_str(), "%f,%f,%f,%f,%f,%f,%f",
                   &cls_weights[0], &cls_weights[1], &cls_weights[2], &cls_weights[3],
                   &cls_weights[4], &cls_weights[5], &cls_weights[6]);
        }
    }

    if (self_test) {
        std::vector<uint8_t> mlir(2097152);
        const coax_t_ZcCartridgeHeadTopo topos[4] = {
            COAX_ZcCartridgeHeadTopo_cand_binary,
            COAX_ZcCartridgeHeadTopo_line_7class,
            COAX_ZcCartridgeHeadTopo_line_4class,
            COAX_ZcCartridgeHeadTopo_cls_3class
        };
        const int64_t slots[4] = {8, 64, 64, 1};
        for (int ti = 0; ti < 4; ti++) {
            coax_t_TpuZealotCartridgeCfg tc = cfg;
            tc.head_topo = topos[ti];
            tc.max_slots = slots[ti];
            coax_t_ZealotEmitResult er = tpu_zealot_emit_cartridge_step_module(coax_v_u8{mlir.data(), (int64_t)mlir.size()}, tc);
            if (er.status != COAX_ZealotEmitStatus_ok) return 1;
            fprintf(stderr, "[cartridge-self-test] topo=%s OK (%lld B StableHLO, trainable=%lld)\n",
                    tpu_zc_head_topo_name(tc.head_topo).data, (long long)er.written,
                    (long long)tpu_zc_total_trainable_params(tc));
        }
        return 0;
    }

    if (!tpu_zc_cfg_valid(cfg)) {
        fprintf(stderr, "ERROR: invalid TpuZealotCartridgeCfg (topo=%s, max_slots=%lld, rank=%lld)\n",
                tpu_zc_head_topo_name(cfg.head_topo).data, (long long)cfg.max_slots, (long long)cfg.lora_rank);
        return 1;
    }

    uint8_t bpe_sha[32] = {}, exp_sha[32] = {};
    std::vector<uint8_t> zbpe_bytes;
    if (!read_file_bytes(zbpe_path, zbpe_bytes) ||
        !ct_sha256_text(coax_string{(const char *)zbpe_bytes.data(), (int64_t)zbpe_bytes.size()}, coax_v_u8{bpe_sha, 32})) {
        fprintf(stderr, "ERROR: failed to read BPE '%s'\n", zbpe_path.c_str());
        return 1;
    }
    if (exposure_seal_hex.size() != 64 ||
        !tpu_zc_hex64_to_bytes32(coax_string{exposure_seal_hex.c_str(), 64}, coax_v_u8{exp_sha, 32})) {
        fprintf(stderr, "ERROR: --exposure-seal must be a 64-char lowercase hex SHA-256 ExposureLedger seal\n");
        return 1;
    }

    Zcs1Pool train_pool;
    if (!train_pool.load_dir(shards_dir, (uint32_t)cfg.head_topo, (uint32_t)cfg.seq_len, (uint32_t)cfg.max_slots)) {
        fprintf(stderr, "ERROR: failed to open ZCS1 shards in '%s'\n", shards_dir.c_str());
        return 1;
    }

    CartridgeHostState st;
    st.allocate(cfg);
    if (init_trunk_ckpt.empty() || !st.load_frozen_trunk_ckpt(init_trunk_ckpt)) {
        fprintf(stderr, "ERROR: failed to load frozen zealot-base-96m-v1 trunk from '%s'\n", init_trunk_ckpt.c_str());
        return 1;
    }

    std::vector<double> u_benign_all;
    if (!u_benign_path.empty() && k_benign > 0) {
        std::vector<uint8_t> ub_raw;
        if (!read_file_bytes(u_benign_path, ub_raw)) {
            fprintf(stderr, "ERROR: failed to read --u-benign '%s'\n", u_benign_path.c_str());
            return 1;
        }
        u_benign_all.resize(ub_raw.size() / sizeof(double));
        memcpy(u_benign_all.data(), ub_raw.data(), u_benign_all.size() * sizeof(double));
    }

    PtDeviceInfo dinfo{};
    PtDistributedConfig dcfg{node_id, num_nodes, coord_host.c_str(), coord_port};
    if (pt_open_distributed(&dcfg, &dinfo) != PT_OK) {
        fprintf(stderr, "ERROR: pt_open_distributed failed: %s\n", pt_log());
        return 1;
    }

    std::vector<uint8_t> mlir(2097152);
    coax_t_ZealotEmitResult er = tpu_zealot_emit_cartridge_step_module(coax_v_u8{mlir.data(), (int64_t)mlir.size()}, cfg);
    PtExecutable step_exec = NULL;
    double csec = 0.0;
    if (er.status != COAX_ZealotEmitStatus_ok ||
        pt_compile_mlir_pmap((const char *)mlir.data(), (size_t)er.written, (int)cfg.num_replicas, &step_exec, &csec) != PT_OK) {
        fprintf(stderr, "ERROR: compile cartridge step failed: %s\n", pt_log());
        return 1;
    }
    fprintf(stderr, "[tpu] Compiled @psionic_zealot_cartridge_step (%s) in %.2fs\n",
            tpu_zc_head_topo_name(cfg.head_topo).data, csec);

    size_t ndev = std::min<size_t>((size_t)cfg.num_replicas, (size_t)std::max(1, pt_addressable_device_count()));
    std::vector<int> replica_map(ndev, 0);
    size_t rcnt = 0;
    if (pt_executable_replica_map(step_exec, replica_map.data(), ndev, &rcnt) != PT_OK || rcnt < ndev) {
        for (size_t d = 0; d < ndev; d++) replica_map[d] = (int)(node_id * ndev + d);
    }

    int64_t d_tr[2] = {st.L, st.PL}, d_emb[2] = {st.V, st.D}, d_fn[1] = {st.D};
    int64_t d_lo[2] = {st.LS, st.PLORA}, d_hd[1] = {st.PHEAD}, d_ad[1] = {st.PTOT}, d_cw[1] = {7};
    PtReplicatedBuffer b_w_tr{}, b_w_emb{}, b_f_norm{}, b_w_lora{}, b_w_head{}, b_am{}, b_av{}, b_clsw{};
    pt_upload_replicated(ndev, st.w_tr.data(),   PJRT_Buffer_Type_F32, d_tr,  2, &b_w_tr);
    pt_upload_replicated(ndev, st.w_emb.data(),  PJRT_Buffer_Type_F32, d_emb, 2, &b_w_emb);
    pt_upload_replicated(ndev, st.f_norm.data(), PJRT_Buffer_Type_F32, d_fn,  1, &b_f_norm);
    pt_upload_replicated(ndev, st.w_lora.data(), PJRT_Buffer_Type_F32, d_lo,  2, &b_w_lora);
    pt_upload_replicated(ndev, st.w_head.data(), PJRT_Buffer_Type_F32, d_hd,  1, &b_w_head);
    pt_upload_replicated(ndev, st.am.data(),     PJRT_Buffer_Type_F32, d_ad,  1, &b_am);
    pt_upload_replicated(ndev, st.av.data(),     PJRT_Buffer_Type_F32, d_ad,  1, &b_av);
    if (cfg.head_topo == COAX_ZcCartridgeHeadTopo_line_7class) {
        pt_upload_replicated(ndev, cls_weights, PJRT_Buffer_Type_F32, d_cw, 1, &b_clsw);
    }

    const int64_t B = cfg.micro_batch, S = cfg.seq_len, M = cfg.max_slots, NM = cfg.batch_per_rep / B, BM = B * M;
    int64_t stable_steps = std::max<int64_t>(0, (int64_t)(total_steps * 0.70) - warmup_steps);
    int64_t decay_steps  = std::max<int64_t>(1, total_steps - warmup_steps - stable_steps);
    mkdir_p(out_dir);
    FILE *mfg = (node_id == 0) ? fopen((out_dir + "/cartridge_metrics.jsonl").c_str(), "wb") : NULL;

    std::vector<ReplicaBatch> cur_b(ndev), nxt_b(ndev);
    auto fill_all = [&](int64_t s_i, std::vector<ReplicaBatch> &dst) {
        std::vector<std::thread> ths;
        for (size_t d = 0; d < ndev; d++) {
            int64_t gr = replica_map[d];
            ths.emplace_back([&, d, gr, s_i]() { fill_replica_batch(train_pool, cfg, s_i, gr, dst[d]); });
        }
        for (auto &t : ths) t.join();
    };
    fill_all(0, cur_b);
    double t_win = now_sec();

    for (int64_t s = 0; s < total_steps && !g_stop_req; s++) {
        std::thread pf;
        if (s + 1 < total_steps) pf = std::thread([&, s]() { fill_all(s + 1, nxt_b); });

        double lr = tpu_zealot_wsd_lr(s, warmup_steps, stable_steps, decay_steps, peak_lr);
        double t_bc = (double)(s + 1);
        float lr_bc = (float)(lr * sqrt(1.0 - pow(0.95, t_bc)) / std::max(1e-8, 1.0 - pow(0.9, t_bc)));
        float hp[7] = {lr_bc, (float)wd_lora, (float)wd_head, 50.0f, (float)cfg.rope_theta,
                       (float)(cfg.lora_alpha / (double)cfg.lora_rank), (float)pos_weight};

        std::vector<const void *> p_tk(ndev), p_dc(ndev), p_cn(ndev), p_ps(ndev), p_si(ndev), p_sm(ndev), p_yb(ndev), p_yc(ndev);
        for (size_t d = 0; d < ndev; d++) {
            p_tk[d] = cur_b[d].tok.data(); p_dc[d] = cur_b[d].doc.data();
            p_cn[d] = cur_b[d].cnd.data(); p_ps[d] = cur_b[d].pos.data();
            p_si[d] = cur_b[d].sidx.data(); p_sm[d] = cur_b[d].smk.data();
            p_yb[d] = cur_b[d].ybin.data(); p_yc[d] = cur_b[d].ycls.data();
        }
        int64_t d3s[3] = {NM, B, S}, d2m[2] = {NM, BM}, d2b[2] = {NM, B}, dhp[1] = {7};
        PtReplicatedBuffer b_tk{}, b_dc{}, b_cn{}, b_ps{}, b_si{}, b_sm{}, b_yt{}, b_hp{}, b_met{};
        pt_upload_sharded(ndev, p_tk.data(), PJRT_Buffer_Type_S32, d3s, 3, &b_tk);
        pt_upload_sharded(ndev, p_dc.data(), PJRT_Buffer_Type_S32, d3s, 3, &b_dc);
        pt_upload_sharded(ndev, p_cn.data(), PJRT_Buffer_Type_S32, d3s, 3, &b_cn);
        pt_upload_sharded(ndev, p_ps.data(), PJRT_Buffer_Type_S32, d3s, 3, &b_ps);
        pt_upload_replicated(ndev, hp, PJRT_Buffer_Type_F32, dhp, 1, &b_hp);
        pt_replicated_alloc(ndev, &b_met);

        PtReplicatedBuffer *args[16] = {&b_w_tr, &b_w_emb, &b_f_norm, &b_w_lora, &b_w_head, &b_am, &b_av, &b_tk, &b_dc, &b_cn, &b_ps};
        size_t nargs = 11;
        if (cfg.head_topo == COAX_ZcCartridgeHeadTopo_cand_binary) {
            pt_upload_sharded(ndev, p_si.data(), PJRT_Buffer_Type_S32, d2m, 2, &b_si);
            pt_upload_sharded(ndev, p_sm.data(), PJRT_Buffer_Type_F32, d2m, 2, &b_sm);
            pt_upload_sharded(ndev, p_yb.data(), PJRT_Buffer_Type_F32, d2m, 2, &b_yt);
            args[nargs++] = &b_si; args[nargs++] = &b_sm; args[nargs++] = &b_yt;
        } else if (cfg.head_topo == COAX_ZcCartridgeHeadTopo_line_7class) {
            pt_upload_sharded(ndev, p_si.data(), PJRT_Buffer_Type_S32, d2m, 2, &b_si);
            pt_upload_sharded(ndev, p_sm.data(), PJRT_Buffer_Type_F32, d2m, 2, &b_sm);
            pt_upload_sharded(ndev, p_yc.data(), PJRT_Buffer_Type_S32, d2m, 2, &b_yt);
            args[nargs++] = &b_si; args[nargs++] = &b_sm; args[nargs++] = &b_yt; args[nargs++] = &b_clsw;
        } else if (cfg.head_topo == COAX_ZcCartridgeHeadTopo_line_4class) {
            pt_upload_sharded(ndev, p_si.data(), PJRT_Buffer_Type_S32, d2m, 2, &b_si);
            pt_upload_sharded(ndev, p_sm.data(), PJRT_Buffer_Type_F32, d2m, 2, &b_sm);
            pt_upload_sharded(ndev, p_yc.data(), PJRT_Buffer_Type_S32, d2m, 2, &b_yt);
            args[nargs++] = &b_si; args[nargs++] = &b_sm; args[nargs++] = &b_yt;
        } else {
            pt_upload_sharded(ndev, p_sm.data(), PJRT_Buffer_Type_F32, d2b, 2, &b_sm);
            pt_upload_sharded(ndev, p_yc.data(), PJRT_Buffer_Type_S32, d2b, 2, &b_yt);
            args[nargs++] = &b_sm; args[nargs++] = &b_yt;
        }
        args[nargs++] = &b_hp;

        PtReplicatedBuffer *outs[5] = {NULL, NULL, NULL, NULL, &b_met};
        PtDonationPair dons[4] = {{3, 0}, {4, 1}, {5, 2}, {6, 3}};
        int64_t non_don[12];
        size_t n_nondon = 0;
        non_don[n_nondon++] = 0; non_don[n_nondon++] = 1; non_don[n_nondon++] = 2;
        for (size_t k = 7; k < nargs; k++) non_don[n_nondon++] = (int64_t)k;

        std::vector<PtEvent> evs(ndev, NULL);
        if (pt_execute_replicated_async(step_exec, ndev, nargs, args, 5, outs, dons, 4, non_don, n_nondon, (int)(900 + s), evs.data()) != PT_OK) {
            if (pf.joinable()) pf.join();
            fprintf(stderr, "FATAL: cartridge step %lld failed: %s\n", (long long)s, pt_log());
            return 1;
        }
        for (size_t d = 0; d < ndev; d++) if (evs[d]) { pt_event_await(evs[d]); pt_event_destroy(evs[d]); }
        float met[4] = {};
        pt_download_buffer(b_met.dev[0], met, sizeof(met));

        pt_replicated_destroy(&b_tk); pt_replicated_destroy(&b_dc); pt_replicated_destroy(&b_cn);
        pt_replicated_destroy(&b_ps); pt_replicated_destroy(&b_sm); pt_replicated_destroy(&b_yt);
        pt_replicated_destroy(&b_hp); pt_replicated_destroy(&b_met);
        if (cfg.head_topo != COAX_ZcCartridgeHeadTopo_cls_3class) pt_replicated_destroy(&b_si);

        if (pf.joinable()) pf.join();
        cur_b.swap(nxt_b);

        if ((s + 1) % log_every == 0 || s + 1 == total_steps) {
            double dt = (now_sec() - t_win) / (double)log_every;
            t_win = now_sec();
            if (node_id == 0) {
                fprintf(stderr, "[cartridge:%s] step %lld/%lld loss=%.5f slots=%.0f gnorm=%.4f skip=%.0f ms=%.1f\n",
                        cartridge_id.c_str(), (long long)(s + 1), (long long)total_steps,
                        met[0], met[1], met[2], met[3], dt * 1000.0);
                if (mfg) {
                    fprintf(mfg, "{\"step\":%lld,\"loss\":%.6f,\"validSlots\":%.1f,\"gradNorm\":%.6f,\"skip\":%.0f,\"stepMs\":%.2f}\n",
                            (long long)(s + 1), met[0], met[1], met[2], met[3], dt * 1000.0);
                    fflush(mfg);
                }
            }
        }
    }
    if (mfg) fclose(mfg);

    pt_download_buffer(b_w_lora.dev[0], st.w_lora.data(), st.w_lora.size() * sizeof(float));
    pt_download_buffer(b_w_head.dev[0], st.w_head.data(), st.w_head.size() * sizeof(float));

    pt_replicated_destroy(&b_w_tr); pt_replicated_destroy(&b_w_emb); pt_replicated_destroy(&b_f_norm);
    pt_replicated_destroy(&b_w_lora); pt_replicated_destroy(&b_w_head);
    pt_replicated_destroy(&b_am); pt_replicated_destroy(&b_av);
    if (cfg.head_topo == COAX_ZcCartridgeHeadTopo_line_7class) pt_replicated_destroy(&b_clsw);
    pt_executable_destroy(step_exec);

    int rc = 0;
    if (node_id == 0) {
        if (!export_trained_zct1(cartridge_id, out_dir, cfg, st.trunk_sha, bpe_sha, exp_sha, u_benign_all, k_benign, st.w_lora, st.w_head)) {
            rc = 1;
        } else if (!gcs_prefix.empty()) {
            std::string cmd = "gcloud storage cp -r \"" + out_dir + "\"/* \"" + gcs_prefix + "/\"";
            int grc = system(cmd.c_str());
            (void)grc;
        }
    }
    pt_close();
    return rc;
}
