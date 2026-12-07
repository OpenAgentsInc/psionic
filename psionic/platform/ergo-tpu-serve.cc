/* Firm reason: 5 (zero-Python C++14 Cloud TPU runtime CLI & OpenAI HTTP SSE server
   for 64-layer Amazon-FMR/Ergo 1.1T MoE + Amazon-FMR/Ergo-dspark speculative decoding;
   links Coax-emitted StableHLO graphs, pure-C11 PJRT host tpu-host.{h,c}, pure-C11
   streaming safetensors loader tpu-ergo-loader.{h,c}, and reuses ergo-serve.h). */
#define _POSIX_C_SOURCE 200809L
#include <strings.h>

#include "tpu-host.h"
#include "tpu-ergo-loader.h"
#include "tpu-gcs-peer.h"
#include "l3-cache.h"
#include "tpu-coax.h"
#include "psionic-serve-security.h"
#include "tpu-pylon-beacon.h"
#include "ergo-serve.h"
#include "batch-scheduler.h"

#include <pthread.h>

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
#include <unistd.h>

#include <algorithm>
#include <string>
#include <vector>

/* ---- FNV-1a 64-bit Hash & XLA Executable Disk Cache ---------------------- */

static uint64_t fnv1a_update(uint64_t h, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t hash_exec_key(const PtDeviceInfo &info, int tp_ways,
                              const char *tag, const char *mlir, size_t mlir_len) {
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_update(h, tag, strlen(tag));
    h = fnv1a_update(h, "|", 1);
    h = fnv1a_update(h, info.device_kind, strlen(info.device_kind));
    h = fnv1a_update(h, "|", 1);
    h = fnv1a_update(h, info.platform_version, strlen(info.platform_version));
    h = fnv1a_update(h, &tp_ways, sizeof(tp_ways));
    h = fnv1a_update(h, mlir, mlir_len);
    return h;
}

static void mkdir_p(const std::string &dir) {
    std::string cur;
    for (size_t i = 0; i < dir.size(); i++) {
        cur.push_back(dir[i]);
        if (dir[i] == '/' && cur.size() > 1) {
            (void)mkdir(cur.c_str(), 0755);
        }
    }
    if (!cur.empty()) (void)mkdir(cur.c_str(), 0755);
}

static bool read_file_all(const std::string &path, std::vector<uint8_t> &out) {
    FILE *fp = fopen(path.c_str(), "rb");
    if (!fp) return false;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return false; }
    long sz = ftell(fp);
    if (sz <= 0) { fclose(fp); return false; }
    rewind(fp);
    out.resize((size_t)sz);
    bool ok = (fread(out.data(), 1, (size_t)sz, fp) == (size_t)sz);
    fclose(fp);
    return ok;
}

static bool write_file_atomic(const std::string &path, const uint8_t *data, size_t len) {
    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "%s.tmp.%ld", path.c_str(), (long)getpid());
    FILE *fp = fopen(tmp, "wb");
    if (!fp) return false;
    bool ok = (len == 0 || fwrite(data, 1, len, fp) == len);
    if (fclose(fp) != 0) ok = false;
    if (!ok) { unlink(tmp); return false; }
    if (rename(tmp, path.c_str()) != 0) { unlink(tmp); return false; }
    return true;
}

static PtStatus compile_or_load_cached(
    const PtDeviceInfo &info, const std::string &cache_dir, bool use_cache,
    const char *tag, int tp_ways, const char *mlir, size_t mlir_len,
    PtExecutable *out_exec, double *out_sec, bool *out_hit,
    const int64_t *dev_ids = nullptr, size_t n_dev_ids = 0
) {
    if (out_hit) *out_hit = false;
    char key_hex[32];
    uint64_t h = hash_exec_key(info, tp_ways, tag, mlir, mlir_len);
    if (dev_ids && n_dev_ids > 0) {
        h = fnv1a_update(h, dev_ids, n_dev_ids * sizeof(int64_t));
    }
    snprintf(key_hex, sizeof(key_hex), "%016llx", (unsigned long long)h);
    std::string cpath = cache_dir + "/" + std::string(tag) + "_" + key_hex + ".pjrt";

    if (use_cache && !cache_dir.empty()) {
        std::vector<uint8_t> blob;
        if (read_file_all(cpath, blob)) {
            PtStatus dst = pt_executable_deserialize_and_load(blob.data(), blob.size(), out_exec, out_sec);
            if (dst == PT_OK) {
                if (out_hit) *out_hit = true;
                return PT_OK;
            }
        }
    }

    PtStatus st = pt_compile_mlir_pmap_ordered(mlir, mlir_len, tp_ways, dev_ids, n_dev_ids, out_exec, out_sec);
    if (st != PT_OK) return st;

    if (use_cache && !cache_dir.empty()) {
        uint8_t *ser = nullptr;
        size_t ser_len = 0;
        if (pt_executable_serialize(*out_exec, &ser, &ser_len) == PT_OK && ser && ser_len > 0) {
            mkdir_p(cache_dir);
            (void)write_file_atomic(cpath, ser, ser_len);
        }
        free(ser);
    }
    return PT_OK;
}

/* ---- Chip Detection & Coax Helpers --------------------------------------- */

static coax_t_TpuChip detect_chip_from_info(const PtDeviceInfo &info) {
    std::string dk = std::string(info.device_kind) + " " + std::string(info.platform_version);
    for (size_t i = 0; i < dk.size(); i++) dk[i] = (char)tolower((unsigned char)dk[i]);
    if (dk.find("7x") != std::string::npos || dk.find("v7") != std::string::npos ||
        dk.find("ironwood") != std::string::npos) {
        return COAX_TpuChip_v7x;
    }
    if (dk.find("v6") != std::string::npos || dk.find("trillium") != std::string::npos) {
        return COAX_TpuChip_v6e;
    }
    if (dk.find("lite") != std::string::npos || dk.find("v5e") != std::string::npos) {
        return COAX_TpuChip_v5e;
    }
    if (dk.find("v5") != std::string::npos) {
        return COAX_TpuChip_v5p;
    }
    return COAX_TpuChip_v5e;
}

static coax_v_u8 coax_view_str(const char *s) {
    coax_v_u8 v;
    v.data = (uint8_t *)(s ? s : "");
    v.count = s ? (int64_t)strlen(s) : 0;
    return v;
}

static void log_compiled_mem(const char *name, PtExecutable exec, double sec, bool hit, int node_id) {
    if (node_id != 0) return;
    PtCompiledMemoryStats ms;
    memset(&ms, 0, sizeof(ms));
    if (pt_executable_get_compiled_memory_stats(exec, &ms) == PT_OK) {
        fprintf(stderr,
                "[psionic-ergo-tpu] %s: %s=%.3fs | code=%.2f MB arg=%.2f MB temp=%.2f MB peak=%.2f MB\n",
                name, hit ? "cache_deser" : "compile", sec,
                (double)ms.generated_code_bytes / (1024.0 * 1024.0),
                (double)ms.argument_bytes / (1024.0 * 1024.0),
                (double)ms.temp_bytes / (1024.0 * 1024.0),
                (double)ms.peak_memory_bytes / (1024.0 * 1024.0));
    } else {
        fprintf(stderr, "[psionic-ergo-tpu] %s: %s=%.3fs\n",
                name, hit ? "cache_deser" : "compile", sec);
    }
    fflush(stderr);
}

/* ---- Runtime Engine Configuration & State -------------------------------- */

enum RunMode {
    MODE_MULTICYCLE = 0,
    MODE_DSPARK = 1,
    MODE_B1 = 2
};

struct CliConfig {
    std::string model_dir;
    std::string dspark_dir;
    std::string tokenizer_path;
    std::string cache_dir;
    bool use_cache = true;
    RunMode mode = MODE_MULTICYCLE;
    coax_t_TpuMxfp4Mode mxfp4_mode = COAX_TpuMxfp4Mode_fp4;
    bool fp8_ep = false;
    int tp_ways = 0;
    int ep_ways = 0;
    int dpa_ways = 0;     /* --dpa-ways 1..32 (0 => auto ep_ways / tp_ways) */
    int max_slots = 1;    /* --max-slots / --max-batch 1..32 (1 => legacy B=1/multicycle) */
    int tree_nodes = 64;
    int tree_blocks = 1;
    int markov_shortlist = 0;
    bool fp8_dspark = false;
    bool fp8_dense = false;
    bool scanned_moe = false;
    bool fuse_moe_ar = false;
    bool bf16_ar = false;
    bool host_order = true;
    bool bench_b1 = false;
    int attn_chunk = 512;
    int n_layers = 64;
    int hidden = 8192;
    int q_heads = 64;
    int kv_heads = 8;
    int head_dim = 128;
    int dense_inter = 32768;
    int moe_inter = 4096;
    int shared_inter = 8192;
    int experts = 256;
    int vocab = 262144;
    int local_window = 512;
    int global_every = 4;
    int max_seq = 20480;
    int local_kv_cap = 1024;
    int prefill_chunk = 64;
    int ds_layers = 5;
    int ds_inter = 16384;
    int ds_markov_rank = 256;
    int stream_cycles = 2;
    int max_out_tokens = 256;
    int mxu_dim = 0; /* 0 => auto from chip */
    bool grouped_moe = true;
    bool skip_admit = false;

    /* Multi-host coordination */
    int num_nodes = 1;
    int node_id = 0;
    std::string coord_host = "127.0.0.1";
    int coord_port = 8476;

    /* Pylon beacon & GCP spend-guard telemetry (Milestone 4) */
    std::string pylon_provider;
    std::string pylon_slug = "ergo-tpu";
    std::string pylon_label = "Psionic Ergo 1.1T TPU";
    std::string pylon_model_digest;
    int pylon_ttl = 300;
    int pylon_slots = 1;
    int64_t budget_usd_cents = 0;
    int64_t chip_hourly_cents = 0;
    int64_t elapsed_offset_secs = 0;

    /* Actions & Security Policy */
    bool do_serve = false;
    std::string serve_host = "127.0.0.1";
    int serve_port = 8091;
    std::string allow_host;
    std::string allow_origin;
    bool zdr_mode = false;
    int cache_ttl_sec = 0;
    bool encrypt_disk_cache = false;
    std::string cache_master_key_file;
    std::string l3_cache_dir;
    int64_t l3_max_gib = 0;
    int64_t l3_max_write_gib_day = -1;
    bool do_bench = false;
    bool do_parity = false;
    bool do_bench_long = false;
    bool bench_thinking = false;
    bool synthetic_smoke = false;
    bool synthetic_parity = false;
    std::string prompt;
    int max_new = 150;
};

struct GenResult {
    std::vector<int32_t> tokens;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double decode_tok_s = 0.0;
    double avg_accept = 0.0;
    int cycles = 0;
    int cached_prefix = 0;
    bool stopped_eos = false;
    std::string finish_reason = "length";
};

struct TpuErgoEngine {
    CliConfig cfg;
    PtDeviceInfo info;
    size_t n_local = 0;
    int replica_map[64] = {0};
    bool has_dspark = false;
    int64_t h_loc = 0;
    int64_t started_at_unix = 0;
    coax_t_TpuChip chip_kind = COAX_TpuChip_v5e;

    PtErgoModel ergo;
    PtDsparkModel dspark;
    ErgoTokenizer tok;
    bool has_tokenizer = false;

    /* Compiled executables */
    PtExecutable exec_b1 = nullptr;
    PtExecutable exec_prefill = nullptr;
    PtExecutable exec_verify_b8 = nullptr;
    PtExecutable exec_ds_draft = nullptr;
    PtExecutable exec_ds_prefill_chunk = nullptr;
    PtExecutable exec_ds_prefill_8 = nullptr;
    PtExecutable exec_ds_prefill_ctx = nullptr;
    PtExecutable exec_ds_prefill_1 = nullptr;
    PtExecutable exec_multicycle = nullptr;

    /* Persistent on-device ctx_loc [ctx_rows, h_loc] buffer for multicycle donation */
    int ctx_rows = 8;
    PtReplicatedBuffer ctx_buf_8;

    /* Prefix KV cache tracking */
    std::vector<int32_t> kv_tokens;
    int dspark_kv_len = 0;
    int kv_high_water = 0;
    PsionicL3Store *l3_store = nullptr;
    uint8_t l3_model_sha32[32] = {0};

    /* Multi-host command sequence counter */
    uint64_t coord_seq = 0;

    /* IR3 continuous batching + SpeculationController */
    PsBatchScheduler *batch_sched = nullptr;
    pthread_t batch_worker_thr;
    bool batch_worker_started = false;
    pthread_mutex_t telem_mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_t http_conn_mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t http_conn_cv = PTHREAD_COND_INITIALIZER;
    int inflight_http_conns = 0;
    int active_slots_live = 0;
    uint64_t aborted_requests_total = 0;
    uint64_t prefix_forks_total = 0;
    PsSpecSource last_spec_source = PS_SPEC_NONE;
    int last_spec_k = 0;
    std::vector<int32_t> slot_toks[PS_BATCH_MAX_SLOTS];
};

/* ---- Multi-Host Command Broadcast over pt_coord_put / pt_coord_get ------- */

enum CoordCmdType {
    COORD_CMD_GEN        = 1,
    COORD_CMD_EXIT       = 2,
    COORD_CMD_BATCH_STEP = 3
};

struct CoordGenCmd {
    int32_t cmd_type;
    int32_t run_mode;
    int32_t max_new;
    int32_t cached_prefix;
    int32_t stop_on_eos;
    int32_t cycles_per_call;
    int32_t n_prompt;
};

static bool coord_broadcast_cmd(TpuErgoEngine &eng, CoordGenCmd &cmd, std::vector<int32_t> &prompt_ids) {
    if (eng.cfg.num_nodes <= 1) return true;
    uint64_t seq = ++eng.coord_seq;
    char key[64];
    snprintf(key, sizeof(key), "oa_m3_cmd_%llu", (unsigned long long)seq);

    if (eng.cfg.node_id == 0) {
        size_t total = sizeof(CoordGenCmd) + (size_t)cmd.n_prompt * sizeof(int32_t);
        std::vector<uint8_t> buf(total);
        memcpy(buf.data(), &cmd, sizeof(CoordGenCmd));
        if (cmd.n_prompt > 0) {
            memcpy(buf.data() + sizeof(CoordGenCmd), prompt_ids.data(), (size_t)cmd.n_prompt * sizeof(int32_t));
        }
        return pt_coord_put(key, buf.data(), buf.size()) == PT_OK;
    } else {
        void *val = nullptr;
        size_t vlen = 0;
        if (pt_coord_get(key, 86400000, &val, &vlen) != PT_OK || !val || vlen < sizeof(CoordGenCmd)) {
            free(val);
            return false;
        }
        memcpy(&cmd, val, sizeof(CoordGenCmd));
        prompt_ids.resize((size_t)cmd.n_prompt);
        if (cmd.n_prompt > 0 && vlen >= sizeof(CoordGenCmd) + (size_t)cmd.n_prompt * sizeof(int32_t)) {
            memcpy(prompt_ids.data(), (const uint8_t *)val + sizeof(CoordGenCmd),
                   (size_t)cmd.n_prompt * sizeof(int32_t));
        }
        free(val);
        return true;
    }
}

static bool coord_sync_flag(TpuErgoEngine &eng, uint64_t sub_id, int32_t &flag) {
    if (eng.cfg.num_nodes <= 1) return true;
    char key[96];
    snprintf(key, sizeof(key), "oa_m3_flg_%llu_%llu",
             (unsigned long long)eng.coord_seq, (unsigned long long)sub_id);
    if (eng.cfg.node_id == 0) {
        return pt_coord_put(key, &flag, sizeof(flag)) == PT_OK;
    } else {
        void *val = nullptr;
        size_t vlen = 0;
        if (pt_coord_get(key, 600000, &val, &vlen) != PT_OK || !val || vlen != sizeof(flag)) {
            free(val);
            return false;
        }
        memcpy(&flag, val, sizeof(flag));
        free(val);
        return true;
    }
}

/* ---- Execution Wrappers for Ergo & DSpark Modules ------------------------ */

static PtStatus run_target_step(
    TpuErgoEngine &eng, PtExecutable exec, int batch,
    const int32_t *tok_ids, int32_t pos, bool emit_taps,
    int32_t *out_toks, PtReplicatedBuffer *out_ctx_loc
) {
    int64_t d_tok[1] = {batch};
    PtReplicatedBuffer b_tok, b_pos;
    memset(&b_tok, 0, sizeof(b_tok));
    memset(&b_pos, 0, sizeof(b_pos));

    PtStatus st = pt_upload_replicated(eng.n_local, tok_ids, PJRT_Buffer_Type_S32, d_tok, 1, &b_tok);
    if (st == PT_OK) st = pt_upload_replicated(eng.n_local, &pos, PJRT_Buffer_Type_S32, NULL, 0, &b_pos);
    if (st != PT_OK) {
        pt_replicated_destroy(&b_tok);
        pt_replicated_destroy(&b_pos);
        return st;
    }

    PtReplicatedBuffer *args[48];
    args[0] = &b_tok;
    args[1] = &b_pos;
    for (int s = 2; s < PT_ERGO_NUM_ARGS; s++) args[s] = &eng.ergo.slots[s];
    size_t n_args = PT_ERGO_NUM_ARGS;
    if (emit_taps) {
        args[47] = &eng.dspark.slots[PT_DSPARK_SLOT_FC];
        n_args = 48;
    }

    PtReplicatedBuffer o_toks, o_vals, o_kl, o_vl, o_kg, o_vg, o_ctx;
    memset(&o_toks, 0, sizeof(o_toks));
    memset(&o_vals, 0, sizeof(o_vals));
    memset(&o_kl, 0, sizeof(o_kl));
    memset(&o_vl, 0, sizeof(o_vl));
    memset(&o_kg, 0, sizeof(o_kg));
    memset(&o_vg, 0, sizeof(o_vg));
    memset(&o_ctx, 0, sizeof(o_ctx));

    PtReplicatedBuffer *outs[7] = {&o_toks, &o_vals, &o_kl, &o_vl, &o_kg, &o_vg, &o_ctx};
    size_t n_outs = emit_taps ? 7 : 6;

    const PtDonationPair dons[4] = {
        {PT_ERGO_ARG_K_LOCAL, 2},
        {PT_ERGO_ARG_V_LOCAL, 3},
        {PT_ERGO_ARG_K_GLOBAL, 4},
        {PT_ERGO_ARG_V_GLOBAL, 5}
    };

    st = pt_execute_replicated(exec, eng.n_local, n_args, args, n_outs, outs, dons, 4, NULL, 0, 0, NULL);
    if (st == PT_OK && out_toks) {
        st = pt_download_buffer(o_toks.dev[0], out_toks, (size_t)batch * sizeof(int32_t));
    }

    pt_replicated_destroy(&b_tok);
    pt_replicated_destroy(&b_pos);
    pt_replicated_destroy(&o_toks);
    pt_replicated_destroy(&o_vals);
    if (emit_taps) {
        if (st == PT_OK && out_ctx_loc) {
            pt_replicated_destroy(out_ctx_loc);
            *out_ctx_loc = o_ctx;
            memset(&o_ctx, 0, sizeof(o_ctx));
        } else {
            pt_replicated_destroy(&o_ctx);
        }
    }
    return st;
}

static PtStatus run_dspark_kv_prefill(
    TpuErgoEngine &eng, PtExecutable exec, PtReplicatedBuffer *ctx_loc,
    int32_t n_valid, int32_t pos_base
) {
    int32_t params[2] = {n_valid, pos_base};
    int64_t d_p[1] = {2};
    PtReplicatedBuffer b_params;
    memset(&b_params, 0, sizeof(b_params));
    PtStatus st = pt_upload_replicated(eng.n_local, params, PJRT_Buffer_Type_S32, d_p, 1, &b_params);
    if (st != PT_OK) return st;

    PtReplicatedBuffer *args[9] = {
        ctx_loc,
        &b_params,
        &eng.ergo.slots[PT_ERGO_ARG_ROPE_COS],
        &eng.ergo.slots[PT_ERGO_ARG_ROPE_SIN],
        &eng.dspark.slots[PT_DSPARK_SLOT_K_CACHE],
        &eng.dspark.slots[PT_DSPARK_SLOT_V_CACHE],
        &eng.dspark.slots[PT_DSPARK_SLOT_HIDDEN_NORM],
        &eng.dspark.slots[PT_DSPARK_SLOT_K_NORM],
        &eng.dspark.slots[PT_DSPARK_SLOT_WQKV]
    };

    PtReplicatedBuffer o_k, o_v;
    memset(&o_k, 0, sizeof(o_k));
    memset(&o_v, 0, sizeof(o_v));
    PtReplicatedBuffer *outs[2] = {&o_k, &o_v};
    const PtDonationPair dons[2] = {{4, 0}, {5, 1}};

    st = pt_execute_replicated(exec, eng.n_local, 9, args, 2, outs, dons, 2, NULL, 0, 0, NULL);
    pt_replicated_destroy(&b_params);
    return st;
}

static PtStatus run_dspark_draft_b8(
    TpuErgoEngine &eng, int32_t anchor_tok, int32_t n_ctx_new,
    int32_t ctx_pos_base, int32_t draft_start, PtReplicatedBuffer *ctx_loc,
    int32_t out_verify_toks[8]
) {
    int32_t din[8];
    din[0] = anchor_tok;
    for (int i = 1; i < 8; i++) din[i] = ER_TOK_MASK;
    int32_t params[3] = {n_ctx_new, ctx_pos_base, draft_start};
    int64_t d_8[1] = {8}, d_3[1] = {3};

    PtReplicatedBuffer b_din, b_params;
    memset(&b_din, 0, sizeof(b_din));
    memset(&b_params, 0, sizeof(b_params));
    PtStatus st = pt_upload_replicated(eng.n_local, din, PJRT_Buffer_Type_S32, d_8, 1, &b_din);
    if (st == PT_OK) st = pt_upload_replicated(eng.n_local, params, PJRT_Buffer_Type_S32, d_3, 1, &b_params);
    if (st != PT_OK) {
        pt_replicated_destroy(&b_din);
        pt_replicated_destroy(&b_params);
        return st;
    }

    PtReplicatedBuffer *args[22];
    args[0] = &b_din;
    args[1] = &b_params;
    args[2] = ctx_loc;
    args[3] = &eng.ergo.slots[PT_ERGO_ARG_ROPE_COS];
    args[4] = &eng.ergo.slots[PT_ERGO_ARG_ROPE_SIN];
    args[5] = &eng.dspark.slots[PT_DSPARK_SLOT_K_CACHE];
    args[6] = &eng.dspark.slots[PT_DSPARK_SLOT_V_CACHE];
    args[7] = &eng.ergo.slots[PT_ERGO_ARG_TOK_EMB];
    args[8] = &eng.ergo.slots[PT_ERGO_ARG_LM_HEAD];
    for (int i = 0; i < 13; i++) {
        args[9 + i] = &eng.dspark.slots[PT_DSPARK_SLOT_HIDDEN_NORM + i];
    }

    PtReplicatedBuffer o_vtoks, o_dsk, o_dsv;
    memset(&o_vtoks, 0, sizeof(o_vtoks));
    memset(&o_dsk, 0, sizeof(o_dsk));
    memset(&o_dsv, 0, sizeof(o_dsv));
    PtReplicatedBuffer *outs[3] = {&o_vtoks, &o_dsk, &o_dsv};
    const PtDonationPair dons[2] = {{5, 1}, {6, 2}};

    st = pt_execute_replicated(eng.exec_ds_draft, eng.n_local, 22, args, 3, outs, dons, 2, NULL, 0, 0, NULL);
    if (st == PT_OK && out_verify_toks) {
        st = pt_download_buffer(o_vtoks.dev[0], out_verify_toks, 8 * sizeof(int32_t));
    }
    pt_replicated_destroy(&b_din);
    pt_replicated_destroy(&b_params);
    pt_replicated_destroy(&o_vtoks);
    return st;
}

static PtStatus run_dspark_multicycle(
    TpuErgoEngine &eng, const int32_t state_in[7],
    std::vector<int32_t> &out_toks, int32_t state_out[8]
) {
    int64_t d_7[1] = {7};
    PtReplicatedBuffer b_state;
    memset(&b_state, 0, sizeof(b_state));
    PtStatus st = pt_upload_replicated(eng.n_local, state_in, PJRT_Buffer_Type_S32, d_7, 1, &b_state);
    if (st != PT_OK) return st;

    PtReplicatedBuffer *args[63];
    args[0] = &b_state;
    args[1] = &eng.ctx_buf_8;
    args[2] = &eng.ergo.slots[PT_ERGO_ARG_ROPE_COS];
    args[3] = &eng.ergo.slots[PT_ERGO_ARG_ROPE_SIN];
    args[4] = &eng.ergo.slots[PT_ERGO_ARG_K_LOCAL];
    args[5] = &eng.ergo.slots[PT_ERGO_ARG_V_LOCAL];
    args[6] = &eng.ergo.slots[PT_ERGO_ARG_K_GLOBAL];
    args[7] = &eng.ergo.slots[PT_ERGO_ARG_V_GLOBAL];
    args[8] = &eng.dspark.slots[PT_DSPARK_SLOT_K_CACHE];
    args[9] = &eng.dspark.slots[PT_DSPARK_SLOT_V_CACHE];
    /* 39 Ergo weights: slots 8..46 -> args 10..48 */
    for (int s = PT_ERGO_ARG_TOK_EMB; s < PT_ERGO_NUM_ARGS; s++) {
        args[10 + (s - PT_ERGO_ARG_TOK_EMB)] = &eng.ergo.slots[s];
    }
    /* 14 DSpark weights: slots 0..13 -> args 49..62 */
    for (int s = 0; s < 14; s++) {
        args[49 + s] = &eng.dspark.slots[s];
    }

    PtReplicatedBuffer o_toks, o_st, o_ctx, o_kl, o_vl, o_kg, o_vg, o_dsk, o_dsv;
    memset(&o_toks, 0, sizeof(o_toks));
    memset(&o_st, 0, sizeof(o_st));
    memset(&o_ctx, 0, sizeof(o_ctx));
    memset(&o_kl, 0, sizeof(o_kl));
    memset(&o_vl, 0, sizeof(o_vl));
    memset(&o_kg, 0, sizeof(o_kg));
    memset(&o_vg, 0, sizeof(o_vg));
    memset(&o_dsk, 0, sizeof(o_dsk));
    memset(&o_dsv, 0, sizeof(o_dsv));

    PtReplicatedBuffer *outs[9] = {&o_toks, &o_st, &o_ctx, &o_kl, &o_vl, &o_kg, &o_vg, &o_dsk, &o_dsv};
    const PtDonationPair dons[7] = {
        {1, 2}, {4, 3}, {5, 4}, {6, 5}, {7, 6}, {8, 7}, {9, 8}
    };

    st = pt_execute_replicated(eng.exec_multicycle, eng.n_local, 63, args, 9, outs, dons, 7, NULL, 0, 0, NULL);
    if (st == PT_OK) {
        out_toks.resize((size_t)eng.cfg.max_out_tokens);
        st = pt_download_buffer(o_toks.dev[0], out_toks.data(),
                                (size_t)eng.cfg.max_out_tokens * sizeof(int32_t));
        if (st == PT_OK) {
            st = pt_download_buffer(o_st.dev[0], state_out, 8 * sizeof(int32_t));
        }
    }
    pt_replicated_destroy(&b_state);
    pt_replicated_destroy(&o_toks);
    pt_replicated_destroy(&o_st);
    return st;
}

/* ---- Core Generation Driver (B=1, Host-Pipelined DSpark, On-Device Multicycle) */

static PtStatus generate_sequence(
    TpuErgoEngine &eng, const std::vector<int32_t> &prompt_ids,
    int cached_prefix, int max_new, RunMode run_mode, bool stop_on_eos,
    int cycles_per_call, ErgoStreamState *sse, GenResult &res
) {
    res = GenResult{};
    res.cached_prefix = cached_prefix;
    int n_prompt = (int)prompt_ids.size();
    if (n_prompt < 1 || max_new < 1) return PT_ARGUMENT;

    double t_prefill0 = pt_seconds();
    int32_t first_tok = 0;
    int pos = cached_prefix;
    bool exec_has_taps = eng.has_dspark;
    bool fill_ds_kv = eng.has_dspark && (run_mode != MODE_B1);

    /* 1. Chunked prefill (prefill_chunk -> verify_b8 -> b1 tail) */
    while (pos < n_prompt) {
        int rem = n_prompt - pos;
        if (eng.exec_prefill && rem >= eng.cfg.prefill_chunk) {
            int chunk = eng.cfg.prefill_chunk;
            std::vector<int32_t> out_t((size_t)chunk, 0);
            PtReplicatedBuffer ctx_c;
            memset(&ctx_c, 0, sizeof(ctx_c));
            PtStatus st = run_target_step(eng, eng.exec_prefill, chunk, prompt_ids.data() + pos, pos,
                                          exec_has_taps, out_t.data(), fill_ds_kv ? &ctx_c : nullptr);
            if (st != PT_OK) { pt_replicated_destroy(&ctx_c); return st; }
            if (fill_ds_kv) {
                st = run_dspark_kv_prefill(eng, eng.exec_ds_prefill_chunk, &ctx_c, chunk, pos);
                pt_replicated_destroy(&ctx_c);
                if (st != PT_OK) return st;
            }
            if (pos + chunk == n_prompt) first_tok = out_t[(size_t)(chunk - 1)];
            pos += chunk;
        } else if (eng.exec_verify_b8 && rem >= 8) {
            int32_t out_t[8] = {0};
            PtReplicatedBuffer ctx_8;
            memset(&ctx_8, 0, sizeof(ctx_8));
            PtStatus st = run_target_step(eng, eng.exec_verify_b8, 8, prompt_ids.data() + pos, pos,
                                          exec_has_taps, out_t, fill_ds_kv ? &ctx_8 : nullptr);
            if (st != PT_OK) { pt_replicated_destroy(&ctx_8); return st; }
            if (fill_ds_kv) {
                st = run_dspark_kv_prefill(eng, eng.exec_ds_prefill_8, &ctx_8, 8, pos);
                pt_replicated_destroy(&ctx_8);
                if (st != PT_OK) return st;
            }
            if (pos + 8 == n_prompt) first_tok = out_t[7];
            pos += 8;
        } else {
            int32_t out_t = 0;
            PtReplicatedBuffer ctx_1;
            memset(&ctx_1, 0, sizeof(ctx_1));
            PtStatus st = run_target_step(eng, eng.exec_b1, 1, prompt_ids.data() + pos, pos,
                                          exec_has_taps, &out_t, fill_ds_kv ? &ctx_1 : nullptr);
            if (st != PT_OK) { pt_replicated_destroy(&ctx_1); return st; }
            if (fill_ds_kv) {
                st = run_dspark_kv_prefill(eng, eng.exec_ds_prefill_1, &ctx_1, 1, pos);
                pt_replicated_destroy(&ctx_1);
                if (st != PT_OK) return st;
            }
            if (pos + 1 == n_prompt) first_tok = out_t;
            pos += 1;
        }
    }

    double t_gen0 = pt_seconds();
    res.prefill_ms = (t_gen0 - t_prefill0) * 1000.0;
    if (n_prompt > eng.kv_high_water) eng.kv_high_water = n_prompt;

    res.tokens.push_back(first_tok);
    bool stopped = false;
    if (stop_on_eos && (first_tok == ER_TOK_EOS || first_tok == ER_TOK_CTRL100)) {
        stopped = true;
        res.stopped_eos = true;
    }
    if (sse && eng.cfg.node_id == 0) {
        sse->emit_initial_role();
        if (sse->on_token(first_tok, eng.tok)) stopped = true;
    }
    if (sse) {
        int32_t flg = stopped ? 1 : 0;
        if (!coord_sync_flag(eng, 0, flg)) return PT_DEVICE;
        if (flg) stopped = true;
    }

    int generated = 1;
    int start = n_prompt;
    int32_t anchor = first_tok;
    int n_ctx_new = 0;
    int ctx_pos_base = n_prompt;
    int total_acc = 0;
    int cycles = 0;
    uint64_t sync_id = 1;

    if (!stopped && generated < max_new) {
        if (run_mode == MODE_B1 || !eng.has_dspark) {
            /* Pure B=1 autoregressive decode */
            while (!stopped && generated < max_new && start < eng.cfg.max_seq) {
                int32_t next_tok = 0;
                PtStatus st = run_target_step(eng, eng.exec_b1, 1, &anchor, start, exec_has_taps, &next_tok, nullptr);
                if (st != PT_OK) return st;
                start++;
                if (start > eng.kv_high_water) eng.kv_high_water = start;
                res.tokens.push_back(next_tok);
                generated++;
                cycles++;
                anchor = next_tok;
                if (stop_on_eos && (next_tok == ER_TOK_EOS || next_tok == ER_TOK_CTRL100)) {
                    stopped = true;
                    res.stopped_eos = true;
                }
                if (sse && eng.cfg.node_id == 0) {
                    if (sse->on_token(next_tok, eng.tok)) stopped = true;
                }
                if (sse) {
                    int32_t flg = stopped ? 1 : 0;
                    if (!coord_sync_flag(eng, sync_id++, flg)) return PT_DEVICE;
                    if (flg) stopped = true;
                }
            }
        } else if (run_mode == MODE_MULTICYCLE && eng.exec_multicycle) {
            /* Zero-roundtrip on-device multi-cycle DSpark + Ergo loop */
            std::vector<int32_t> chunk_toks;
            while (!stopped && generated < max_new && start + eng.ctx_rows <= eng.cfg.max_seq) {
                int rem = max_new - generated;
                int want_out = rem < eng.cfg.max_out_tokens ? rem : eng.cfg.max_out_tokens;
                int32_t st_in[7] = {
                    start, anchor, n_ctx_new, ctx_pos_base,
                    cycles_per_call, want_out, stop_on_eos ? 1 : 0
                };
                int32_t st_out[8] = {0};
                PtStatus st = run_dspark_multicycle(eng, st_in, chunk_toks, st_out);
                if (st != PT_OK) return st;

                int emitted = st_out[4];
                if (emitted < 0) emitted = 0;
                if (emitted > want_out) emitted = want_out;

                start = st_out[0];
                anchor = st_out[1];
                n_ctx_new = st_out[2];
                ctx_pos_base = st_out[3];
                total_acc += st_out[5];
                cycles += st_out[6];
                if (start + eng.ctx_rows > eng.kv_high_water) eng.kv_high_water = start + eng.ctx_rows;

                for (int i = 0; i < emitted && generated < max_new; i++) {
                    int32_t tk = chunk_toks[(size_t)i];
                    res.tokens.push_back(tk);
                    generated++;
                    if (stop_on_eos && (tk == ER_TOK_EOS || tk == ER_TOK_CTRL100)) {
                        stopped = true;
                        res.stopped_eos = true;
                    }
                    if (sse && eng.cfg.node_id == 0) {
                        if (sse->on_token(tk, eng.tok)) stopped = true;
                    }
                    if (stopped) break;
                }
                if (st_out[7] != 0) { stopped = true; res.stopped_eos = true; }
                if (st_out[6] <= 0) break;

                if (sse) {
                    int32_t flg = stopped ? 1 : 0;
                    if (!coord_sync_flag(eng, sync_id++, flg)) return PT_DEVICE;
                    if (flg) stopped = true;
                }
            }
            /* Flush trailing verified contexts to DSpark KV so Turn 2 gets 100% prefix hit */
            PtExecutable flush_ex = eng.exec_ds_prefill_ctx ? eng.exec_ds_prefill_ctx : eng.exec_ds_prefill_8;
            if (n_ctx_new > 0 && flush_ex) {
                (void)run_dspark_kv_prefill(eng, flush_ex, &eng.ctx_buf_8, n_ctx_new, ctx_pos_base);
                n_ctx_new = 0;
            }
        } else {
            /* Single-cycle host-driven dspark_draft_b8 -> verify_step_b8 */
            while (!stopped && generated < max_new && start + 8 <= eng.cfg.max_seq) {
                int32_t vtoks[8] = {0};
                int32_t ttoks[8] = {0};
                PtStatus st = run_dspark_draft_b8(eng, anchor, n_ctx_new, ctx_pos_base, start,
                                                  &eng.ctx_buf_8, vtoks);
                if (st != PT_OK) return st;
                st = run_target_step(eng, eng.exec_verify_b8, 8, vtoks, start, true, ttoks, &eng.ctx_buf_8);
                if (st != PT_OK) return st;
                if (start + 8 > eng.kv_high_water) eng.kv_high_water = start + 8;

                int acc = 0;
                while (acc < 7 && ttoks[acc] == vtoks[acc + 1]) acc++;
                cycles++;
                total_acc += acc;

                int step_emit = acc + 1;
                for (int i = 0; i < step_emit && generated < max_new; i++) {
                    int32_t tk = ttoks[i];
                    res.tokens.push_back(tk);
                    generated++;
                    if (stop_on_eos && (tk == ER_TOK_EOS || tk == ER_TOK_CTRL100)) {
                        stopped = true;
                        res.stopped_eos = true;
                    }
                    if (sse && eng.cfg.node_id == 0) {
                        if (sse->on_token(tk, eng.tok)) stopped = true;
                    }
                    if (stopped) break;
                }
                ctx_pos_base = start;
                n_ctx_new = acc + 1;
                start += acc + 1;
                anchor = ttoks[acc];

                if (sse) {
                    int32_t flg = stopped ? 1 : 0;
                    if (!coord_sync_flag(eng, sync_id++, flg)) return PT_DEVICE;
                    if (flg) stopped = true;
                }
            }
            if (n_ctx_new > 0 && eng.exec_ds_prefill_8) {
                (void)run_dspark_kv_prefill(eng, eng.exec_ds_prefill_8, &eng.ctx_buf_8, n_ctx_new, ctx_pos_base);
                n_ctx_new = 0;
            }
        }
    }

    double t_end = pt_seconds();
    double dec_s = t_end - t_gen0;
    res.decode_ms = dec_s * 1000.0;
    res.decode_tok_s = (generated > 1 && dec_s > 0.0) ? ((double)(generated - 1) / dec_s) : 0.0;
    res.avg_accept = cycles > 0 ? ((double)total_acc / (double)cycles) : 0.0;
    res.cycles = cycles;
    if (sse && eng.cfg.node_id == 0 && !sse->all_tools.empty() && stopped) {
        res.finish_reason = "tool_calls";
    } else if (stopped) {
        res.finish_reason = "stop";
    } else {
        res.finish_reason = "length";
    }

    /* Update prefix KV cache state (prompt + all verified tokens up to `start`) */
    eng.kv_tokens.assign(prompt_ids.begin(), prompt_ids.end());
    int verified_gen = start - n_prompt;
    if (verified_gen > (int)res.tokens.size()) verified_gen = (int)res.tokens.size();
    for (int i = 0; i < verified_gen; i++) eng.kv_tokens.push_back(res.tokens[(size_t)i]);
    eng.dspark_kv_len = (fill_ds_kv) ? (int)eng.kv_tokens.size() : 0;

    return PT_OK;
}

/* ---- Deterministic Synthetic FP8-EP Weight Uploader (for --synthetic-parity) */

static uint16_t syn_f32_to_bf16(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

static float syn_randf(uint32_t &st, float scale) {
    st = st * 1664525u + 1013904223u;
    int32_t s = (int32_t)(st >> 8) - (1 << 23);
    return ((float)s / (float)(1 << 23)) * scale;
}

static PtStatus upload_synthetic_fp8_ep_models(
    TpuErgoEngine &eng, const PtMemoryLayout ergo_layouts[PT_ERGO_NUM_ARGS]
) {
    const CliConfig &c = eng.cfg;
    int64_t h = c.hidden, tp = c.tp_ways, ep = c.ep_ways, E = c.experts, M = c.n_layers - 1;
    int64_t qh = c.q_heads / tp;
    int64_t kvh = (tp <= c.kv_heads) ? (c.kv_heads / tp) : 1;
    int64_t d = c.head_dim, hd = d / 2;
    int64_t q_loc = qh * d, kv_loc = kvh * d, qkv_loc = q_loc + 2 * kv_loc;
    int64_t dl = c.dense_inter / tp, h_loc = h / tp, e_loc = E / ep;
    int64_t sh_loc = c.shared_inter / tp, vl = c.vocab / tp;
    int64_t cap = c.local_kv_cap, G = c.max_seq;
    int64_t n_glob = c.n_layers / c.global_every;
    int64_t n_loc = c.n_layers - n_glob;
    int64_t n_gslot = n_glob > 0 ? n_glob : 1;

    eng.ergo.cfg.n_layers = c.n_layers;
    eng.ergo.cfg.hidden = h;
    eng.ergo.cfg.q_heads = c.q_heads;
    eng.ergo.cfg.kv_heads = c.kv_heads;
    eng.ergo.cfg.head_dim = d;
    eng.ergo.cfg.dense_inter = c.dense_inter;
    eng.ergo.cfg.moe_inter = c.moe_inter;
    eng.ergo.cfg.shared_inter = c.shared_inter;
    eng.ergo.cfg.experts = E;
    eng.ergo.cfg.vocab = c.vocab;
    eng.ergo.cfg.local_window = c.local_window;
    eng.ergo.cfg.global_every = c.global_every;
    eng.ergo.cfg.max_global_seq = G;
    eng.ergo.cfg.tp_ways = tp;
    eng.ergo.cfg.rope_theta = 1000000.0;
    eng.ergo.local_kv_cap = cap;
    eng.ergo.ep_ways = ep;
    eng.ergo.bf16_kv = true;
    eng.ergo.mxfp4_f8e5m2_ep = true;
    eng.ergo.num_local_devs = eng.n_local;

    uint32_t rng = 0x13579BDFu;
    auto mk_f32 = [&](int64_t n, float sc, float bias) {
        std::vector<float> v((size_t)n);
        for (int64_t i = 0; i < n; i++) v[(size_t)i] = bias + syn_randf(rng, sc);
        return v;
    };
    auto mk_bf16 = [&](int64_t n, float sc) {
        std::vector<uint16_t> v((size_t)n);
        for (int64_t i = 0; i < n; i++) v[(size_t)i] = syn_f32_to_bf16(syn_randf(rng, sc));
        return v;
    };
    auto mk_f8 = [&](int64_t n) {
        std::vector<uint8_t> v((size_t)n);
        for (int64_t i = 0; i < n; i++) {
            rng = rng * 1664525u + 1013904223u;
            uint8_t nib = (uint8_t)((rng >> 24) & 0x0Fu);
            uint8_t sc = (uint8_t)(122 + ((rng >> 28) & 3u)); /* 2^-5 .. 2^-2 -> exact in f8E5M2 bias+6 */
            int ov = 0;
            v[(size_t)i] = pt_ergo_mxfp4_to_f8e5m2_bias6(nib, sc, &ov);
        }
        return v;
    };

    /* RoPE + BF16 KV caches */
    std::vector<float> rcos((size_t)(G * hd)), rsin((size_t)(G * hd));
    pt_ergo_precompute_rope(G, d, 1000000.0, rcos.data(), rsin.data());
    int64_t d_rope[2] = {G, hd};
    PtStatus st = pt_upload_replicated(eng.n_local, rcos.data(), PJRT_Buffer_Type_F32, d_rope, 2, &eng.ergo.slots[PT_ERGO_ARG_ROPE_COS]);
    if (st == PT_OK) st = pt_upload_replicated(eng.n_local, rsin.data(), PJRT_Buffer_Type_F32, d_rope, 2, &eng.ergo.slots[PT_ERGO_ARG_ROPE_SIN]);
    if (st == PT_OK) st = pt_ergo_reset_kv_caches(&eng.ergo);

    auto up_f32 = [&](int slot, const std::vector<float> &v, const int64_t *dims, size_t nd) {
        if (st != PT_OK) return;
        st = pt_upload_replicated(eng.n_local, v.data(), PJRT_Buffer_Type_F32, dims, nd, &eng.ergo.slots[slot]);
    };
    auto up_bf = [&](int slot, const std::vector<uint16_t> &v, const int64_t *dims, size_t nd) {
        if (st != PT_OK) return;
        if (eng.cfg.fp8_dense && slot != PT_ERGO_ARG_M_ROUTER_W) {
            std::vector<uint8_t> f8(v.size());
            for (size_t i = 0; i < v.size(); i++) f8[i] = pt_ergo_bf16_to_f8e4m3_bias5(v[i], nullptr);
            st = pt_upload_replicated(eng.n_local, f8.data(), PJRT_Buffer_Type_F8E4M3FN, dims, nd, &eng.ergo.slots[slot]);
        } else {
            st = pt_upload_replicated(eng.n_local, v.data(), PJRT_Buffer_Type_BF16, dims, nd, &eng.ergo.slots[slot]);
        }
    };

    int64_t d_vh[2] = {vl, h}, d_h[1] = {h}, d_d[1] = {d};
    int64_t d_qkv[2] = {qkv_loc, h}, d_wo[2] = {h, q_loc}, d_lu[2] = {dl, h}, d_ld[2] = {h, dl};
    up_f32(PT_ERGO_ARG_TOK_EMB, mk_f32(vl * h, 0.2f, 0.0f), d_vh, 2);
    up_f32(PT_ERGO_ARG_FINAL_NORM, mk_f32(h, 0.05f, 1.0f), d_h, 1);
    up_bf(PT_ERGO_ARG_LM_HEAD, mk_bf16(vl * h, 0.2f), d_vh, 2);
    up_f32(PT_ERGO_ARG_L0_ATTN_NORM, mk_f32(h, 0.05f, 1.0f), d_h, 1);
    up_bf(PT_ERGO_ARG_L0_WQKV, mk_bf16(qkv_loc * h, 0.12f), d_qkv, 2);
    up_f32(PT_ERGO_ARG_L0_Q_NORM, mk_f32(d, 0.05f, 1.0f), d_d, 1);
    up_f32(PT_ERGO_ARG_L0_K_NORM, mk_f32(d, 0.05f, 1.0f), d_d, 1);
    up_bf(PT_ERGO_ARG_L0_WO, mk_bf16(h * q_loc, 0.12f), d_wo, 2);
    up_f32(PT_ERGO_ARG_L0_POST_ATTN, mk_f32(h, 0.05f, 1.0f), d_h, 1);
    up_f32(PT_ERGO_ARG_L0_ATTN_BG, mk_f32(h, 0.02f, 0.5f), d_h, 1);
    up_f32(PT_ERGO_ARG_L0_ATTN_RG, mk_f32(h, 0.02f, 0.866f), d_h, 1);
    up_f32(PT_ERGO_ARG_L0_FFN_NORM, mk_f32(h, 0.05f, 1.0f), d_h, 1);
    up_bf(PT_ERGO_ARG_L0_UP, mk_bf16(dl * h, 0.12f), d_lu, 2);
    up_bf(PT_ERGO_ARG_L0_DN, mk_bf16(h * dl, 0.12f), d_ld, 2);
    up_f32(PT_ERGO_ARG_L0_POST_FFN, mk_f32(h, 0.05f, 1.0f), d_h, 1);
    up_f32(PT_ERGO_ARG_L0_FFN_BG, mk_f32(h, 0.02f, 0.5f), d_h, 1);
    up_f32(PT_ERGO_ARG_L0_FFN_RG, mk_f32(h, 0.02f, 0.866f), d_h, 1);

    int64_t d_mh[2] = {M, h}, d_md[2] = {M, d}, d_me[2] = {M, E};
    int64_t d_mwqkv[3] = {M, qkv_loc, h}, d_mwo[3] = {M, h, q_loc}, d_mrw[3] = {M, E, h};
    int64_t d_men[3] = {M, e_loc, h}, d_msu[3] = {M, sh_loc, h};
    int64_t d_mup[4] = {M, e_loc, h, c.moe_inter}, d_mdn[4] = {M, e_loc, c.moe_inter, h}, d_dum[4] = {1, 1, 1, 1};
    up_f32(PT_ERGO_ARG_M_ATTN_NORM, mk_f32(M * h, 0.05f, 1.0f), d_mh, 2);
    up_bf(PT_ERGO_ARG_M_WQKV, mk_bf16(M * qkv_loc * h, 0.12f), d_mwqkv, 3);
    up_f32(PT_ERGO_ARG_M_Q_NORM, mk_f32(M * d, 0.05f, 1.0f), d_md, 2);
    up_f32(PT_ERGO_ARG_M_K_NORM, mk_f32(M * d, 0.05f, 1.0f), d_md, 2);
    up_bf(PT_ERGO_ARG_M_WO, mk_bf16(M * h * q_loc, 0.12f), d_mwo, 3);
    up_f32(PT_ERGO_ARG_M_POST_ATTN, mk_f32(M * h, 0.05f, 1.0f), d_mh, 2);
    up_f32(PT_ERGO_ARG_M_ATTN_BG, mk_f32(M * h, 0.02f, 0.5f), d_mh, 2);
    up_f32(PT_ERGO_ARG_M_ATTN_RG, mk_f32(M * h, 0.02f, 0.866f), d_mh, 2);
    up_f32(PT_ERGO_ARG_M_FFN_NORM, mk_f32(M * h, 0.05f, 1.0f), d_mh, 2);
    up_bf(PT_ERGO_ARG_M_ROUTER_W, mk_bf16(M * E * h, 0.15f), d_mrw, 3);
    up_f32(PT_ERGO_ARG_M_ROUTER_B, mk_f32(M * E, 0.05f, 0.0f), d_me, 2);

    auto f8_up = mk_f8(M * e_loc * h * c.moe_inter);
    auto f8_dn = mk_f8(M * e_loc * c.moe_inter * h);
    uint8_t z_dum = 0;
    const PtMemoryLayout *lup = ergo_layouts[PT_ERGO_ARG_M_UP_P].valid ? &ergo_layouts[PT_ERGO_ARG_M_UP_P] : NULL;
    const PtMemoryLayout *ldn = ergo_layouts[PT_ERGO_ARG_M_DN_P].valid ? &ergo_layouts[PT_ERGO_ARG_M_DN_P] : NULL;
    if (st == PT_OK) st = pt_upload_replicated_with_layout(eng.n_local, f8_up.data(), PJRT_Buffer_Type_F8E5M2, d_mup, 4, lup, &eng.ergo.slots[PT_ERGO_ARG_M_UP_P]);
    if (st == PT_OK) st = pt_upload_replicated(eng.n_local, &z_dum, PJRT_Buffer_Type_U8, d_dum, 4, &eng.ergo.slots[PT_ERGO_ARG_M_UP_S]);
    if (st == PT_OK) st = pt_upload_replicated_with_layout(eng.n_local, f8_dn.data(), PJRT_Buffer_Type_F8E5M2, d_mdn, 4, ldn, &eng.ergo.slots[PT_ERGO_ARG_M_DN_P]);
    if (st == PT_OK) st = pt_upload_replicated(eng.n_local, &z_dum, PJRT_Buffer_Type_U8, d_dum, 4, &eng.ergo.slots[PT_ERGO_ARG_M_DN_S]);

    up_f32(PT_ERGO_ARG_M_ENORM, mk_f32(M * e_loc * h, 0.05f, 1.0f), d_men, 3);
    up_bf(PT_ERGO_ARG_M_SH_UP, mk_bf16(M * sh_loc * h, 0.12f), d_msu, 3);
    up_bf(PT_ERGO_ARG_M_SH_DN, mk_bf16(M * sh_loc * h, 0.12f), d_msu, 3);
    up_f32(PT_ERGO_ARG_M_SH_NORM, mk_f32(M * h, 0.05f, 1.0f), d_mh, 2);
    up_f32(PT_ERGO_ARG_M_POST_FFN, mk_f32(M * h, 0.05f, 1.0f), d_mh, 2);
    up_f32(PT_ERGO_ARG_M_FFN_BG, mk_f32(M * h, 0.02f, 0.5f), d_mh, 2);
    up_f32(PT_ERGO_ARG_M_FFN_RG, mk_f32(M * h, 0.02f, 0.866f), d_mh, 2);

    /* DSpark synthetic weights */
    int64_t Ld = c.ds_layers, ds_loc = c.ds_inter / tp, R = c.ds_markov_rank;
    eng.dspark.cfg.ds_layers = Ld;
    eng.dspark.cfg.hidden = h;
    eng.dspark.cfg.q_heads = c.q_heads;
    eng.dspark.cfg.kv_heads = c.kv_heads;
    eng.dspark.cfg.head_dim = d;
    eng.dspark.cfg.ds_inter = c.ds_inter;
    eng.dspark.cfg.markov_rank = R;
    eng.dspark.cfg.vocab = c.vocab;
    eng.dspark.cfg.max_seq = G;
    eng.dspark.cfg.tp_ways = tp;
    eng.dspark.bf16_kv = true;
    eng.dspark.num_local_devs = eng.n_local;

    auto ds_f32 = [&](int slot, const std::vector<float> &v, const int64_t *dims, size_t nd) {
        if (st != PT_OK) return;
        st = pt_upload_replicated(eng.n_local, v.data(), PJRT_Buffer_Type_F32, dims, nd, &eng.dspark.slots[slot]);
    };
    auto ds_bf = [&](int slot, const std::vector<uint16_t> &v, const int64_t *dims, size_t nd) {
        if (st != PT_OK) return;
        bool is_layer = (slot == PT_DSPARK_SLOT_WQKV || slot == PT_DSPARK_SLOT_WO ||
                         slot == PT_DSPARK_SLOT_WGATE || slot == PT_DSPARK_SLOT_WUP ||
                         slot == PT_DSPARK_SLOT_WDOWN);
        if (eng.cfg.fp8_dspark && is_layer) {
            std::vector<uint8_t> f8(v.size());
            for (size_t i = 0; i < v.size(); i++) f8[i] = pt_ergo_bf16_to_f8e4m3_unbiased(v[i], nullptr);
            st = pt_upload_replicated(eng.n_local, f8.data(), PJRT_Buffer_Type_F8E4M3FN, dims, nd, &eng.dspark.slots[slot]);
        } else {
            st = pt_upload_replicated(eng.n_local, v.data(), PJRT_Buffer_Type_BF16, dims, nd, &eng.dspark.slots[slot]);
        }
    };
    int64_t d_fc[3] = {5, h_loc, h}, d_w1[2] = {c.vocab, R}, d_w2[2] = {vl, R};
    int64_t d_lh[2] = {Ld, h}, d_ldim[2] = {Ld, d}, d_lqkv[3] = {Ld, qkv_loc, h}, d_lwo[3] = {Ld, h, q_loc};
    int64_t d_lgu[3] = {Ld, ds_loc, h}, d_lwd[3] = {Ld, h, ds_loc};
    ds_bf(PT_DSPARK_SLOT_FC, mk_bf16(5 * h_loc * h, 0.1f), d_fc, 3);
    ds_f32(PT_DSPARK_SLOT_HIDDEN_NORM, mk_f32(h, 0.05f, 1.0f), d_h, 1);
    ds_f32(PT_DSPARK_SLOT_NORM, mk_f32(h, 0.05f, 1.0f), d_h, 1);
    ds_bf(PT_DSPARK_SLOT_MARKOV_W1, mk_bf16(c.vocab * R, 0.1f), d_w1, 2);
    ds_bf(PT_DSPARK_SLOT_MARKOV_W2, mk_bf16(vl * R, 0.1f), d_w2, 2);
    ds_f32(PT_DSPARK_SLOT_IN_NORM, mk_f32(Ld * h, 0.05f, 1.0f), d_lh, 2);
    ds_f32(PT_DSPARK_SLOT_POST_NORM, mk_f32(Ld * h, 0.05f, 1.0f), d_lh, 2);
    ds_f32(PT_DSPARK_SLOT_Q_NORM, mk_f32(Ld * d, 0.05f, 1.0f), d_ldim, 2);
    ds_f32(PT_DSPARK_SLOT_K_NORM, mk_f32(Ld * d, 0.05f, 1.0f), d_ldim, 2);
    ds_bf(PT_DSPARK_SLOT_WQKV, mk_bf16(Ld * qkv_loc * h, 0.12f), d_lqkv, 3);
    ds_bf(PT_DSPARK_SLOT_WO, mk_bf16(Ld * h * q_loc, 0.12f), d_lwo, 3);
    ds_bf(PT_DSPARK_SLOT_WGATE, mk_bf16(Ld * ds_loc * h, 0.12f), d_lgu, 3);
    ds_bf(PT_DSPARK_SLOT_WUP, mk_bf16(Ld * ds_loc * h, 0.12f), d_lgu, 3);
    ds_bf(PT_DSPARK_SLOT_WDOWN, mk_bf16(Ld * h * ds_loc, 0.12f), d_lwd, 3);
    if (st == PT_OK) st = pt_dspark_reset_kv_caches(&eng.dspark);
    (void)n_loc; (void)n_gslot;
    return st;
}

/* ---- Engine Initialization: Admit -> Compile -> Layout Query -> Load ----- */

static PtStatus init_engine(TpuErgoEngine &eng, const CliConfig &cfg) {
    eng.cfg = cfg;
    eng.has_dspark = !cfg.dspark_dir.empty() || cfg.synthetic_parity;
    if (!eng.has_dspark && eng.cfg.mode != MODE_B1) eng.cfg.mode = MODE_B1;
    if (eng.cfg.fp8_ep && eng.has_dspark && eng.cfg.mode == MODE_DSPARK) {
        eng.cfg.mode = MODE_MULTICYCLE;
    }

    PtDistributedConfig dcfg;
    dcfg.node_id = cfg.node_id;
    dcfg.num_nodes = cfg.num_nodes;
    dcfg.coord_host = cfg.coord_host.c_str();
    dcfg.coord_port = cfg.coord_port;

    PtStatus st = pt_open_distributed(&dcfg, &eng.info);
    if (st != PT_OK) {
        fprintf(stderr, "[psionic-ergo-tpu] pt_open_distributed failed: %s\n", pt_log());
        return st;
    }

    coax_t_TpuChip chip = detect_chip_from_info(eng.info);
    eng.chip_kind = chip;
    eng.started_at_unix = (int64_t)time(NULL);
    coax_t_TpuChipSpec spec = tpu_chip_spec(chip);

    int total_devs = eng.info.num_devices > 0 ? eng.info.num_devices : eng.info.num_addressable_devices;
    if (eng.cfg.fp8_ep) {
        if (eng.cfg.ep_ways <= 0) eng.cfg.ep_ways = total_devs;
        if (eng.cfg.tp_ways <= 0) {
            int want = (chip == COAX_TpuChip_v7x) ? 8 : 16;
            if (want > eng.cfg.q_heads) want = eng.cfg.q_heads;
            if (want > eng.cfg.ep_ways) want = eng.cfg.ep_ways;
            while (want > 1 && (eng.cfg.ep_ways % want != 0 || eng.cfg.q_heads % want != 0)) want /= 2;
            eng.cfg.tp_ways = want;
        }
        if (eng.cfg.tree_blocks < 1) eng.cfg.tree_blocks = 1;
        if (eng.cfg.tree_blocks > 6) eng.cfg.tree_blocks = 6;
        if (eng.cfg.tree_nodes == 8) eng.cfg.tree_blocks = 1;
        else if (eng.cfg.tree_nodes == 32 && eng.cfg.tree_blocks > 4) eng.cfg.tree_blocks = 4;
        else if (eng.cfg.tree_nodes == 64 && eng.cfg.tree_blocks > 5) eng.cfg.tree_blocks = 5;
        else if (eng.cfg.tree_nodes == 128 && eng.cfg.tree_blocks > 4) eng.cfg.tree_blocks = 4;
        else if (eng.cfg.tree_nodes == 256 && (eng.cfg.tree_blocks < 4 || eng.cfg.tree_blocks > 6)) eng.cfg.tree_blocks = 4;
        eng.ctx_rows = (int)tpu_ep_tree_max_win(eng.cfg.tree_nodes, eng.cfg.tree_blocks);
    } else {
        if (eng.cfg.tp_ways <= 0) eng.cfg.tp_ways = total_devs;
        eng.cfg.ep_ways = eng.cfg.tp_ways;
        eng.ctx_rows = 8;
    }
    int compile_reps = eng.cfg.fp8_ep ? eng.cfg.ep_ways : eng.cfg.tp_ways;

    std::vector<int64_t> topo_ids;
    if (eng.cfg.fp8_ep && eng.cfg.host_order && eng.cfg.num_nodes > 1 && compile_reps == total_devs) {
        topo_ids.resize((size_t)compile_reps);
        size_t got_ids = 0;
        if (pt_build_topology_device_ids(eng.cfg.tp_ways, topo_ids.data(), topo_ids.size(), &got_ids) != PT_OK ||
            got_ids != (size_t)compile_reps) {
            topo_ids.clear();
        }
    }
    const int64_t *topo_ptr = topo_ids.empty() ? nullptr : topo_ids.data();
    size_t topo_n = topo_ids.size();

    if (eng.cfg.mxu_dim <= 0) eng.cfg.mxu_dim = (int)spec.mxu_dim;
    eng.h_loc = eng.cfg.hidden / eng.cfg.tp_ways;

    if (cfg.node_id == 0) {
        fprintf(stderr,
                "[psionic-ergo-tpu] opened PJRT v%d.%d (%s / %s) | global_devs=%d local_devs=%d tp=%d ep=%d fp8_ep=%d tree=%d blk=%d mshort=%d fp8_ds=%d fp8_dn=%d scan=%d fuse_ar=%d bf16_ar=%d topo=%s hbm=%.2f GiB mxu=%d\n",
                eng.info.api_major, eng.info.api_minor, eng.info.device_kind, eng.info.platform_version,
                eng.info.num_devices, eng.info.num_addressable_devices, eng.cfg.tp_ways, eng.cfg.ep_ways,
                eng.cfg.fp8_ep ? 1 : 0, eng.cfg.fp8_ep ? eng.cfg.tree_nodes : 8,
                eng.cfg.fp8_ep ? eng.cfg.tree_blocks : 1, eng.cfg.markov_shortlist,
                eng.cfg.fp8_dspark ? 1 : 0, eng.cfg.fp8_dense ? 1 : 0, eng.cfg.scanned_moe ? 1 : 0, eng.cfg.fuse_moe_ar ? 1 : 0, eng.cfg.bf16_ar ? 1 : 0,
                topo_n > 0 ? "host_cube" : "default",
                (double)eng.info.hbm_allocatable_bytes / (1024.0 * 1024.0 * 1024.0), eng.cfg.mxu_dim);
        fflush(stderr);
    }

    /* 1. Coax #authority admission gate against live PJRT_Device_MemoryStats */
    if (!cfg.skip_admit && eng.cfg.n_layers == 64 && eng.cfg.hidden == 8192) {
        if (eng.cfg.fp8_ep) {
            int64_t hbm_dev = eng.info.hbm_allocatable_bytes > 0
                ? eng.info.hbm_allocatable_bytes : spec.hbm_per_device_bytes;
            int64_t limit_dev = (hbm_dev * 90LL) / 100LL;
            /* Per-device HBM in FP8-EP: 2 * 63 * (256/ep) * 8192 * 4096 B MoE + dense/attn/embed + BF16 KV + DSpark */
            int64_t moe_dev = 2LL * 63LL * (256LL / eng.cfg.ep_ways) * 8192LL * 4096LL;
            int64_t dense_dev = (36LL * 1024LL * 1024LL * 1024LL) / eng.cfg.tp_ways + 512LL * 1024LL * 1024LL;
            int64_t kvh_loc = (eng.cfg.kv_heads > eng.cfg.tp_ways)
                ? ((int64_t)eng.cfg.kv_heads / eng.cfg.tp_ways) : 1LL;
            int64_t kv_dev = 2LL * (48LL * eng.cfg.local_kv_cap + 16LL * eng.cfg.max_seq
                                    + (eng.has_dspark ? (int64_t)eng.cfg.ds_layers * eng.cfg.max_seq : 0LL))
                             * kvh_loc * 128LL * 2LL;
            int64_t ds_dev = eng.has_dspark ? ((6500LL * 1000LL * 1000LL) / eng.cfg.tp_ways + 134LL * 1024LL * 1024LL) : 0LL;
            int64_t scratch = 2LL * 1024LL * 1024LL * 1024LL;
            int64_t total_dev = moe_dev + dense_dev + kv_dev + ds_dev + scratch;
            if (total_dev > limit_dev) {
                fprintf(stderr, "[psionic-ergo-tpu] FP8-EP admission REFUSED: %.2f GiB > 90%% limit %.2f GiB\n",
                        (double)total_dev / (1024.0 * 1024.0 * 1024.0),
                        (double)limit_dev / (1024.0 * 1024.0 * 1024.0));
                return PT_MEMORY;
            }
            if (cfg.node_id == 0) {
                fprintf(stderr, "[psionic-ergo-tpu] FP8-EP admission PASS | per_dev=%.2f / %.2f GiB (moe=%.2f GiB, e_loc=%d)\n",
                        (double)total_dev / (1024.0 * 1024.0 * 1024.0),
                        (double)limit_dev / (1024.0 * 1024.0 * 1024.0),
                        (double)moe_dev / (1024.0 * 1024.0 * 1024.0),
                        eng.cfg.experts / eng.cfg.ep_ways);
            }
        } else {
            coax_t_TpuAdmitRequest areq;
            coax_default_t_TpuAdmitRequest(&areq);
            areq.topology.chip = chip;
            areq.topology.devices = eng.cfg.tp_ways;
            areq.topology.hosts = cfg.num_nodes;
            areq.topology.mesh.tp_ways = eng.cfg.tp_ways;
            areq.topology.mesh.pp_ways = 1;
            areq.topology.mesh.dp_ways = 1;
            areq.shape = tpu_ergo_shape();
            areq.hbm_per_device_bytes = eng.info.hbm_allocatable_bytes > 0
                ? eng.info.hbm_allocatable_bytes : spec.hbm_per_device_bytes;
            areq.model_weight_bytes = 625993710592LL; /* ER_TOTAL_BYTES from model.safetensors.index.json */
            int64_t kv_local_all = 2LL * 48LL * eng.cfg.local_kv_cap * 8LL * 128LL * 4LL;
            int64_t kv_global_all = 2LL * 16LL * eng.cfg.max_seq * 8LL * 128LL * 4LL;
            int64_t kv_ds_all = eng.has_dspark ? (2LL * eng.cfg.ds_layers * eng.cfg.max_seq * 8LL * 128LL * 4LL) : 0LL;
            areq.kv_budget_bytes = kv_local_all + kv_global_all + kv_ds_all;
            areq.dspark_bytes = eng.has_dspark ? (6500LL * 1000LL * 1000LL) : 0;
            areq.dspark_sharded = true;
            areq.xla_scratch_bytes = 2LL * 1024LL * 1024LL * 1024LL;
            coax_t_TpuAdmitPlan plan = tpu_admit(areq);
            if (plan.status != COAX_TpuAdmitStatus_ok) {
                fprintf(stderr,
                        "[psionic-ergo-tpu] Coax #authority tpu_admit REFUSED (status=%u, total=%.2f GiB, limit=%.2f GiB, headroom=%.2f GiB)\n",
                        (unsigned)plan.status,
                        (double)plan.budget.per_device_total_bytes / (1024.0 * 1024.0 * 1024.0),
                        (double)plan.budget.per_device_limit_bytes / (1024.0 * 1024.0 * 1024.0),
                        (double)plan.budget.per_device_headroom_bytes / (1024.0 * 1024.0 * 1024.0));
                return PT_MEMORY;
            }
            if (cfg.node_id == 0) {
                fprintf(stderr,
                        "[psionic-ergo-tpu] Coax #authority tpu_admit PASS | per_dev=%.2f / %.2f GiB (headroom=%.2f GiB, agg_bw=%lld GB/s)\n",
                        (double)plan.budget.per_device_total_bytes / (1024.0 * 1024.0 * 1024.0),
                        (double)plan.budget.per_device_limit_bytes / (1024.0 * 1024.0 * 1024.0),
                        (double)plan.budget.per_device_headroom_bytes / (1024.0 * 1024.0 * 1024.0),
                        (long long)plan.budget.aggregate_bw_gbps);
            }
        }
    }

    /* 2. Build Coax configs */
    coax_t_TpuErgoM3Config mc;
    coax_default_t_TpuErgoM3Config(&mc);
    mc.base.n_layers = eng.cfg.n_layers;
    mc.base.batch = 1;
    mc.base.hidden = eng.cfg.hidden;
    mc.base.q_heads = eng.cfg.q_heads;
    mc.base.kv_heads = eng.cfg.kv_heads;
    mc.base.head_dim = eng.cfg.head_dim;
    mc.base.dense_inter = eng.cfg.dense_inter;
    mc.base.moe_inter = eng.cfg.moe_inter;
    mc.base.shared_inter = eng.cfg.shared_inter;
    mc.base.experts = eng.cfg.experts;
    mc.base.top_k = (eng.cfg.experts >= 8) ? 8 : 2;
    if (eng.cfg.synthetic_parity && eng.cfg.experts <= 16) mc.base.top_k = 2;
    mc.base.vocab = eng.cfg.vocab;
    mc.base.local_window = eng.cfg.local_window;
    mc.base.global_every = eng.cfg.global_every;
    mc.base.max_global_seq = eng.cfg.max_seq;
    mc.base.tp_ways = eng.cfg.tp_ways;
    mc.base.donate_kv = true;
    mc.local_kv_cap = eng.cfg.local_kv_cap;
    mc.mxfp4_mode = eng.cfg.mxfp4_mode;
    mc.mxu_dim = eng.cfg.mxu_dim;
    mc.grouped_moe = eng.cfg.grouped_moe;
    mc.emit_dspark_taps = eng.has_dspark;
    if (eng.cfg.n_layers < 64) {
        mc.tap0 = 1;
        mc.tap1 = (eng.cfg.n_layers > 2) ? 2 : 1;
        mc.tap2 = (eng.cfg.n_layers > 3) ? 3 : mc.tap1;
        mc.tap3 = mc.tap2;
        mc.tap4 = mc.tap2;
    }

    coax_t_TpuDsparkConfig dc;
    coax_default_t_TpuDsparkConfig(&dc);
    dc.ds_layers = eng.cfg.ds_layers;
    dc.ds_block = 8;
    dc.spec_k = 7;
    dc.max_ctx_batch = eng.ctx_rows;
    dc.hidden = eng.cfg.hidden;
    dc.q_heads = eng.cfg.q_heads;
    dc.kv_heads = eng.cfg.kv_heads;
    dc.head_dim = eng.cfg.head_dim;
    dc.ds_inter = eng.cfg.ds_inter;
    dc.markov_rank = eng.cfg.ds_markov_rank;
    dc.vocab = eng.cfg.vocab;
    dc.max_seq = eng.cfg.max_seq;
    dc.tp_ways = eng.cfg.tp_ways;
    dc.donate_kv = true;

    coax_t_TpuErgoEpConfig ec;
    coax_default_t_TpuErgoEpConfig(&ec);
    ec.base = mc.base;
    ec.ep_ways = eng.cfg.ep_ways;
    ec.local_kv_cap = eng.cfg.local_kv_cap;
    ec.attn_chunk = eng.cfg.attn_chunk;
    ec.emit_dspark_taps = eng.has_dspark;
    ec.bf16_ar = eng.cfg.bf16_ar;
    ec.tree_nodes = 0;
    ec.tree_blocks = eng.cfg.tree_blocks;
    ec.fp8_dense = eng.cfg.fp8_dense;
    ec.scanned_moe = eng.cfg.scanned_moe;
    ec.fuse_moe_ar = eng.cfg.fuse_moe_ar;
    ec.tap0 = mc.tap0; ec.tap1 = mc.tap1; ec.tap2 = mc.tap2; ec.tap3 = mc.tap3; ec.tap4 = mc.tap4;

    coax_t_TpuDsparkEpConfig dec;
    coax_default_t_TpuDsparkEpConfig(&dec);
    dec.base = dc;
    dec.ep_ways = eng.cfg.ep_ways;
    dec.attn_chunk = eng.cfg.attn_chunk;
    dec.bf16_ar = eng.cfg.bf16_ar;
    dec.tree_nodes = eng.cfg.tree_nodes;
    dec.n_draft_blocks = eng.cfg.tree_blocks;
    dec.fp8_dspark = eng.cfg.fp8_dspark;
    dec.fp8_lm_head = eng.cfg.fp8_dense;
    dec.markov_shortlist = eng.cfg.markov_shortlist;

    std::vector<uint8_t> mlir_buf(16 * 1024 * 1024);
    coax_v_u8 mlir_v = {mlir_buf.data(), (int64_t)mlir_buf.size()};

    /* 3. Compile primary executable FIRST with mhlo.layout_mode="auto" on 4D MoE weights
          and query XLA's chosen parameter layouts so weight upload is 100% zero-copy! */
    PtMemoryLayout ergo_layouts[PT_ERGO_NUM_ARGS];
    memset(ergo_layouts, 0, sizeof(ergo_layouts));
    PtExecutable primary_exec = nullptr;
    int primary_mxfp4_base = PT_ERGO_ARG_M_UP_P;
    const char *auto_s = "auto";
    double csec = 0.0;
    bool chit = false;

    if (eng.has_dspark && eng.cfg.mode == MODE_MULTICYCLE) {
        coax_t_TpuEmitResult er;
        const char *mtag = eng.cfg.fp8_ep ? "ergo_ep_multicycle" : "ergo_multicycle";
        if (eng.cfg.fp8_ep) {
            coax_t_TpuErgoEpConfig ec_v = ec;
            ec_v.base.batch = eng.cfg.tree_nodes;
            ec_v.tree_nodes = eng.cfg.tree_nodes;
            ec_v.emit_dspark_taps = true;
            er = tpu_ergo_ep_emit_multicycle_module(
                mlir_v, ec_v, dec, eng.cfg.max_out_tokens,
                coax_view_str(auto_s), coax_view_str(auto_s));
        } else {
            coax_t_TpuErgoM3Config mc_v = mc;
            mc_v.base.batch = 8;
            mc_v.emit_dspark_taps = true;
            er = tpu_ergo_emit_dspark_multicycle_module(
                mlir_v, mc_v, dc, eng.cfg.max_out_tokens,
                coax_view_str(auto_s), coax_view_str(auto_s),
                coax_view_str(auto_s), coax_view_str(auto_s));
        }
        if (er.status != COAX_TpuEmitStatus_ok) {
            fprintf(stderr, "[psionic-ergo-tpu] emit multicycle failed (status=%u)\n", (unsigned)er.status);
            return PT_COMPILE;
        }
        st = compile_or_load_cached(eng.info, eng.cfg.cache_dir, eng.cfg.use_cache,
                                    mtag, compile_reps,
                                    (const char *)mlir_buf.data(), (size_t)er.written,
                                    &eng.exec_multicycle, &csec, &chit, topo_ptr, topo_n);
        if (st != PT_OK) {
            fprintf(stderr, "[psionic-ergo-tpu] compile multicycle failed: %s\n", pt_log());
            return st;
        }
        log_compiled_mem(mtag, eng.exec_multicycle, csec, chit, cfg.node_id);
        primary_exec = eng.exec_multicycle;
        primary_mxfp4_base = 38; /* args 38..41 in multicycle */
    } else if (eng.has_dspark) {
        coax_t_TpuErgoM3Config mc_v = mc;
        mc_v.base.batch = 8;
        mc_v.emit_dspark_taps = true;
        coax_t_TpuEmitResult er = tpu_ergo_emit_m3_target_module(
            mlir_v, mc_v, coax_view_str(auto_s), coax_view_str(auto_s),
            coax_view_str(auto_s), coax_view_str(auto_s));
        if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
        st = compile_or_load_cached(eng.info, eng.cfg.cache_dir, eng.cfg.use_cache,
                                    "ergo_verify_b8", compile_reps,
                                    (const char *)mlir_buf.data(), (size_t)er.written,
                                    &eng.exec_verify_b8, &csec, &chit, topo_ptr, topo_n);
        if (st != PT_OK) {
            fprintf(stderr, "[psionic-ergo-tpu] compile verify_b8 failed: %s\n", pt_log());
            return st;
        }
        log_compiled_mem("verify_step_b8", eng.exec_verify_b8, csec, chit, cfg.node_id);
        primary_exec = eng.exec_verify_b8;
        primary_mxfp4_base = PT_ERGO_ARG_M_UP_P;
    } else {
        coax_t_TpuEmitResult er;
        const char *b1tag = eng.cfg.fp8_ep ? "ergo_ep_decode_b1" : "ergo_decode_b1";
        if (eng.cfg.fp8_ep) {
            coax_t_TpuErgoEpConfig ec_b1 = ec;
            ec_b1.base.batch = 1;
            ec_b1.emit_dspark_taps = false;
            er = tpu_ergo_ep_emit_target_module(mlir_v, ec_b1, coax_view_str(auto_s), coax_view_str(auto_s));
        } else {
            coax_t_TpuErgoM3Config mc_b1 = mc;
            mc_b1.base.batch = 1;
            mc_b1.emit_dspark_taps = false;
            er = tpu_ergo_emit_m3_target_module(
                mlir_v, mc_b1, coax_view_str(auto_s), coax_view_str(auto_s),
                coax_view_str(auto_s), coax_view_str(auto_s));
        }
        if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
        st = compile_or_load_cached(eng.info, eng.cfg.cache_dir, eng.cfg.use_cache,
                                    b1tag, compile_reps,
                                    (const char *)mlir_buf.data(), (size_t)er.written,
                                    &eng.exec_b1, &csec, &chit, topo_ptr, topo_n);
        if (st != PT_OK) {
            fprintf(stderr, "[psionic-ergo-tpu] compile decode_b1 failed: %s\n", pt_log());
            return st;
        }
        log_compiled_mem(b1tag, eng.exec_b1, csec, chit, cfg.node_id);
        primary_exec = eng.exec_b1;
        primary_mxfp4_base = PT_ERGO_ARG_M_UP_P;
    }

    /* Query exact compiled parameter layouts & local->logical replica map from primary_exec */
    {
        PtMemoryLayout raw_lays[64];
        memset(raw_lays, 0, sizeof(raw_lays));
        size_t n_lay = 0;
        if (pt_executable_get_parameter_layouts(primary_exec, raw_lays, 64, &n_lay) == PT_OK) {
            for (int i = 0; i < 4; i++) {
                if (eng.cfg.fp8_ep && (i == 1 || i == 3)) continue; /* dummy 1x1x1x1 scale buffers */
                size_t idx = (size_t)(primary_mxfp4_base + i);
                if (idx < n_lay && raw_lays[idx].valid) {
                    ergo_layouts[PT_ERGO_ARG_M_UP_P + i] = raw_lays[idx];
                }
            }
            if (cfg.node_id == 0) {
                fprintf(stderr, "[psionic-ergo-tpu] compiled MoE layouts (%zu params): up_p=%s up_s=%s dn_p=%s dn_s=%s\n",
                        n_lay,
                        ergo_layouts[PT_ERGO_ARG_M_UP_P].valid ? ergo_layouts[PT_ERGO_ARG_M_UP_P].serialized : "default",
                        ergo_layouts[PT_ERGO_ARG_M_UP_S].valid ? ergo_layouts[PT_ERGO_ARG_M_UP_S].serialized : "default",
                        ergo_layouts[PT_ERGO_ARG_M_DN_P].valid ? ergo_layouts[PT_ERGO_ARG_M_DN_P].serialized : "default",
                        ergo_layouts[PT_ERGO_ARG_M_DN_S].valid ? ergo_layouts[PT_ERGO_ARG_M_DN_S].serialized : "default");
            }
        }
        size_t rcnt = 0;
        if (pt_executable_replica_map(primary_exec, eng.replica_map, 64, &rcnt) == PT_OK && rcnt > 0) {
            eng.n_local = rcnt;
        } else {
            eng.n_local = (size_t)eng.info.num_addressable_devices;
            for (size_t d = 0; d < eng.n_local; d++) eng.replica_map[d] = (int)d;
        }
        if (cfg.node_id == 0) {
            fprintf(stderr, "[psionic-ergo-tpu] w0 local_replicas=[");
            for (size_t d = 0; d < eng.n_local; d++) fprintf(stderr, "%s%d", d ? " " : "", eng.replica_map[d]);
            fprintf(stderr, "]\n");
            fflush(stderr);
        }
        /* Publish exact live EP count and local PJRT replica IDs so sparse range prefetchers
           fetch only local experts without assuming MegaCore (4/VM) vs Dual-Core (8/VM) on v7x. */
        if (!eng.cfg.model_dir.empty() && !eng.cfg.synthetic_smoke && !eng.cfg.synthetic_parity) {
            std::string etmp = eng.cfg.model_dir + "/.ep_ways.tmp";
            std::string efin = eng.cfg.model_dir + "/.ep_ways";
            FILE *ef = fopen(etmp.c_str(), "w");
            if (ef) {
                fprintf(ef, "%d\n", eng.cfg.ep_ways);
                fclose(ef);
                (void)rename(etmp.c_str(), efin.c_str());
            }
            std::string rtmp = eng.cfg.model_dir + "/.local_replicas.tmp";
            std::string rfin = eng.cfg.model_dir + "/.local_replicas";
            FILE *rf = fopen(rtmp.c_str(), "w");
            if (rf) {
                for (size_t d = 0; d < eng.n_local; d++) {
                    fprintf(rf, "%s%d", d ? " " : "", eng.replica_map[d]);
                }
                fprintf(rf, "\n");
                fclose(rf);
                (void)rename(rtmp.c_str(), rfin.c_str());
            }
        }
    }

    const char *l_upp = ergo_layouts[PT_ERGO_ARG_M_UP_P].valid ? ergo_layouts[PT_ERGO_ARG_M_UP_P].serialized : "";
    const char *l_ups = ergo_layouts[PT_ERGO_ARG_M_UP_S].valid ? ergo_layouts[PT_ERGO_ARG_M_UP_S].serialized : "";
    const char *l_dnp = ergo_layouts[PT_ERGO_ARG_M_DN_P].valid ? ergo_layouts[PT_ERGO_ARG_M_DN_P].serialized : "";
    const char *l_dns = ergo_layouts[PT_ERGO_ARG_M_DN_S].valid ? ergo_layouts[PT_ERGO_ARG_M_DN_S].serialized : "";

    /* 4. Compile remaining companion executables pinned to the EXACT same MoE layouts! */
    if (!eng.exec_b1) {
        coax_t_TpuEmitResult er;
        const char *b1tag = eng.cfg.fp8_ep ? "ergo_ep_decode_b1" : "ergo_decode_b1";
        if (eng.cfg.fp8_ep) {
            coax_t_TpuErgoEpConfig ec_b1 = ec;
            ec_b1.base.batch = 1;
            ec_b1.emit_dspark_taps = eng.has_dspark;
            er = tpu_ergo_ep_emit_target_module(mlir_v, ec_b1, coax_view_str(l_upp), coax_view_str(l_dnp));
        } else {
            coax_t_TpuErgoM3Config mc_b1 = mc;
            mc_b1.base.batch = 1;
            mc_b1.emit_dspark_taps = eng.has_dspark;
            er = tpu_ergo_emit_m3_target_module(
                mlir_v, mc_b1, coax_view_str(l_upp), coax_view_str(l_ups),
                coax_view_str(l_dnp), coax_view_str(l_dns));
        }
        if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
        st = compile_or_load_cached(eng.info, eng.cfg.cache_dir, eng.cfg.use_cache,
                                    b1tag, compile_reps,
                                    (const char *)mlir_buf.data(), (size_t)er.written,
                                    &eng.exec_b1, &csec, &chit, topo_ptr, topo_n);
        if (st != PT_OK) { fprintf(stderr, "[psionic-ergo-tpu] compile b1 failed: %s\n", pt_log()); return st; }
        log_compiled_mem(b1tag, eng.exec_b1, csec, chit, cfg.node_id);
    }

    if (eng.cfg.prefill_chunk > 8 && eng.cfg.prefill_chunk <= eng.cfg.local_window) {
        coax_t_TpuEmitResult er;
        if (eng.cfg.fp8_ep) {
            coax_t_TpuErgoEpConfig ec_p = ec;
            ec_p.base.batch = eng.cfg.prefill_chunk;
            ec_p.emit_dspark_taps = eng.has_dspark;
            er = tpu_ergo_ep_emit_target_module(mlir_v, ec_p, coax_view_str(l_upp), coax_view_str(l_dnp));
        } else {
            coax_t_TpuErgoM3Config mc_p = mc;
            mc_p.base.batch = eng.cfg.prefill_chunk;
            mc_p.emit_dspark_taps = eng.has_dspark;
            er = tpu_ergo_emit_m3_target_module(
                mlir_v, mc_p, coax_view_str(l_upp), coax_view_str(l_ups),
                coax_view_str(l_dnp), coax_view_str(l_dns));
        }
        if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
        char ptag[64];
        snprintf(ptag, sizeof(ptag), "%s_b%d", eng.cfg.fp8_ep ? "ergo_ep_prefill" : "ergo_prefill", eng.cfg.prefill_chunk);
        st = compile_or_load_cached(eng.info, eng.cfg.cache_dir, eng.cfg.use_cache,
                                    ptag, compile_reps,
                                    (const char *)mlir_buf.data(), (size_t)er.written,
                                    &eng.exec_prefill, &csec, &chit, topo_ptr, topo_n);
        if (st != PT_OK) { fprintf(stderr, "[psionic-ergo-tpu] compile prefill failed: %s\n", pt_log()); return st; }
        log_compiled_mem(ptag, eng.exec_prefill, csec, chit, cfg.node_id);
    }

    if (eng.has_dspark) {
        if (!eng.exec_verify_b8) {
            coax_t_TpuEmitResult er;
            const char *vtag = eng.cfg.fp8_ep ? "ergo_ep_prefill_b8" : "ergo_verify_b8";
            if (eng.cfg.fp8_ep) {
                coax_t_TpuErgoEpConfig ec_v = ec;
                ec_v.base.batch = 8;
                ec_v.emit_dspark_taps = true;
                er = tpu_ergo_ep_emit_target_module(mlir_v, ec_v, coax_view_str(l_upp), coax_view_str(l_dnp));
            } else {
                coax_t_TpuErgoM3Config mc_v = mc;
                mc_v.base.batch = 8;
                mc_v.emit_dspark_taps = true;
                er = tpu_ergo_emit_m3_target_module(
                    mlir_v, mc_v, coax_view_str(l_upp), coax_view_str(l_ups),
                    coax_view_str(l_dnp), coax_view_str(l_dns));
            }
            if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
            st = compile_or_load_cached(eng.info, eng.cfg.cache_dir, eng.cfg.use_cache,
                                        vtag, compile_reps,
                                        (const char *)mlir_buf.data(), (size_t)er.written,
                                        &eng.exec_verify_b8, &csec, &chit, topo_ptr, topo_n);
            if (st != PT_OK) return st;
            log_compiled_mem(vtag, eng.exec_verify_b8, csec, chit, cfg.node_id);
        }

        if (!eng.cfg.fp8_ep && eng.cfg.mode == MODE_DSPARK) {
            coax_t_TpuEmitResult er = tpu_ergo_emit_dspark_draft_module(mlir_v, dc);
            if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
            st = compile_or_load_cached(eng.info, eng.cfg.cache_dir, eng.cfg.use_cache,
                                        "dspark_draft_b8", compile_reps,
                                        (const char *)mlir_buf.data(), (size_t)er.written,
                                        &eng.exec_ds_draft, &csec, &chit, topo_ptr, topo_n);
            if (st != PT_OK) return st;
            log_compiled_mem("dspark_draft_b8", eng.exec_ds_draft, csec, chit, cfg.node_id);
        }

        /* DSpark KV prefill helpers (chunk, 8, ctx_rows if != 8, and 1) */
        auto emit_ds_pf = [&](int cb) -> coax_t_TpuEmitResult {
            if (eng.cfg.fp8_ep) return tpu_ergo_ep_emit_dspark_prefill_module(mlir_v, dec, cb);
            return tpu_ergo_emit_dspark_prefill_module(mlir_v, dc, cb);
        };
        if (eng.exec_prefill) {
            coax_t_TpuEmitResult er = emit_ds_pf(eng.cfg.prefill_chunk);
            if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
            char dtag[64];
            snprintf(dtag, sizeof(dtag), "%s_b%d", eng.cfg.fp8_ep ? "dspark_ep_prefill" : "dspark_prefill", eng.cfg.prefill_chunk);
            st = compile_or_load_cached(eng.info, eng.cfg.cache_dir, eng.cfg.use_cache,
                                        dtag, compile_reps,
                                        (const char *)mlir_buf.data(), (size_t)er.written,
                                        &eng.exec_ds_prefill_chunk, &csec, &chit, topo_ptr, topo_n);
            if (st != PT_OK) return st;
            log_compiled_mem(dtag, eng.exec_ds_prefill_chunk, csec, chit, cfg.node_id);
        }
        {
            coax_t_TpuEmitResult er = emit_ds_pf(8);
            if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
            const char *dtag = eng.cfg.fp8_ep ? "dspark_ep_prefill_b8" : "dspark_prefill_b8";
            st = compile_or_load_cached(eng.info, eng.cfg.cache_dir, eng.cfg.use_cache,
                                        dtag, compile_reps,
                                        (const char *)mlir_buf.data(), (size_t)er.written,
                                        &eng.exec_ds_prefill_8, &csec, &chit, topo_ptr, topo_n);
            if (st != PT_OK) return st;
            log_compiled_mem(dtag, eng.exec_ds_prefill_8, csec, chit, cfg.node_id);
        }
        if (eng.ctx_rows != 8) {
            coax_t_TpuEmitResult er = emit_ds_pf(eng.ctx_rows);
            if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
            char dtag[64];
            snprintf(dtag, sizeof(dtag), "dspark_ep_prefill_b%d", eng.ctx_rows);
            st = compile_or_load_cached(eng.info, eng.cfg.cache_dir, eng.cfg.use_cache,
                                        dtag, compile_reps,
                                        (const char *)mlir_buf.data(), (size_t)er.written,
                                        &eng.exec_ds_prefill_ctx, &csec, &chit, topo_ptr, topo_n);
            if (st != PT_OK) return st;
            log_compiled_mem(dtag, eng.exec_ds_prefill_ctx, csec, chit, cfg.node_id);
        }
        {
            coax_t_TpuEmitResult er = emit_ds_pf(1);
            if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
            const char *dtag = eng.cfg.fp8_ep ? "dspark_ep_prefill_b1" : "dspark_prefill_b1";
            st = compile_or_load_cached(eng.info, eng.cfg.cache_dir, eng.cfg.use_cache,
                                        dtag, compile_reps,
                                        (const char *)mlir_buf.data(), (size_t)er.written,
                                        &eng.exec_ds_prefill_1, &csec, &chit, topo_ptr, topo_n);
            if (st != PT_OK) return st;
            log_compiled_mem(dtag, eng.exec_ds_prefill_1, csec, chit, cfg.node_id);
        }
    }

    /* 5. Load tokenizer on node 0 (or all nodes if available) */
    std::string tok_path = eng.cfg.tokenizer_path;
    if (tok_path.empty() && !eng.cfg.model_dir.empty()) {
        tok_path = eng.cfg.model_dir + "/tokenizer.json";
    }
    if (!tok_path.empty() && access(tok_path.c_str(), R_OK) == 0) {
        if (eng.tok.load(tok_path.c_str())) {
            eng.has_tokenizer = true;
            if (cfg.node_id == 0) {
                fprintf(stderr, "[psionic-ergo-tpu] loaded tokenizer (%zu vocab) from %s\n",
                        eng.tok.id_to_str.size(), tok_path.c_str());
            }
        }
    }

    /* 6. Stream weights onto TPU HBM directly in XLA's compiled device layouts! */
    if (eng.cfg.synthetic_parity) {
        st = upload_synthetic_fp8_ep_models(eng, ergo_layouts);
        if (st != PT_OK) {
            fprintf(stderr, "[psionic-ergo-tpu] synthetic FP8-EP upload failed: %s\n", pt_log());
            return st;
        }
    } else if (!eng.cfg.synthetic_smoke) {
        PtErgoLoaderConfig lcfg;
        memset(&lcfg, 0, sizeof(lcfg));
        lcfg.n_layers = eng.cfg.n_layers;
        lcfg.hidden = eng.cfg.hidden;
        lcfg.q_heads = eng.cfg.q_heads;
        lcfg.kv_heads = eng.cfg.kv_heads;
        lcfg.head_dim = eng.cfg.head_dim;
        lcfg.dense_inter = eng.cfg.dense_inter;
        lcfg.moe_inter = eng.cfg.moe_inter;
        lcfg.shared_inter = eng.cfg.shared_inter;
        lcfg.experts = eng.cfg.experts;
        lcfg.vocab = eng.cfg.vocab;
        lcfg.local_window = eng.cfg.local_window;
        lcfg.global_every = eng.cfg.global_every;
        lcfg.max_global_seq = eng.cfg.max_seq;
        lcfg.tp_ways = eng.cfg.tp_ways;
        lcfg.rope_theta = 1000000.0;

        PtErgoLoadOptions lopts;
        memset(&lopts, 0, sizeof(lopts));
        lopts.local_kv_cap = eng.cfg.local_kv_cap;
        lopts.param_layouts = ergo_layouts;
        lopts.num_param_layouts = PT_ERGO_NUM_ARGS;
        lopts.replica_for_local_dev = eng.replica_map;
        lopts.num_local_devs = eng.n_local;
        lopts.mxfp4_f4_direct = (!eng.cfg.fp8_ep && eng.cfg.mxfp4_mode == COAX_TpuMxfp4Mode_fp4);
        lopts.mxfp4_f8e5m2_ep = eng.cfg.fp8_ep;
        lopts.ep_ways = eng.cfg.ep_ways;
        lopts.bf16_kv = eng.cfg.fp8_ep;
        lopts.fp8_dense = eng.cfg.fp8_dense;

        char err[512] = {0};
        st = pt_ergo_load_safetensors_ex(eng.cfg.model_dir.c_str(), &lcfg, &lopts, &eng.ergo, err, sizeof(err));
        if (st != PT_OK) {
            fprintf(stderr, "[psionic-ergo-tpu] Ergo load failed: %s\n", err[0] ? err : pt_log());
            return st;
        }
        if (cfg.node_id == 0) {
            int64_t used = 0, lim = 0;
            (void)pt_device_memory_stats(0, &used, &lim);
            fprintf(stderr, "[psionic-ergo-tpu] loaded Ergo in %.2fs (%.2f GiB/dev; f8e5m2_ovf=%llu f8e4m3_ovf=%llu; live HBM %.2f / %.2f GiB)\n",
                    eng.ergo.load_seconds,
                    (double)eng.ergo.bytes_per_device / (1024.0 * 1024.0 * 1024.0),
                    (unsigned long long)eng.ergo.f8e5m2_overflow_count,
                    (unsigned long long)eng.ergo.f8e4m3_overflow_count,
                    (double)used / (1024.0 * 1024.0 * 1024.0),
                    (double)lim / (1024.0 * 1024.0 * 1024.0));
            fflush(stderr);
        }

        if (eng.has_dspark) {
            PtDsparkLoaderConfig dscfg;
            memset(&dscfg, 0, sizeof(dscfg));
            dscfg.ds_layers = eng.cfg.ds_layers;
            dscfg.hidden = eng.cfg.hidden;
            dscfg.q_heads = eng.cfg.q_heads;
            dscfg.kv_heads = eng.cfg.kv_heads;
            dscfg.head_dim = eng.cfg.head_dim;
            dscfg.ds_inter = eng.cfg.ds_inter;
            dscfg.markov_rank = eng.cfg.ds_markov_rank;
            dscfg.vocab = eng.cfg.vocab;
            dscfg.max_seq = eng.cfg.max_seq;
            dscfg.tp_ways = eng.cfg.tp_ways;

            PtDsparkLoadOptions dsopts;
            memset(&dsopts, 0, sizeof(dsopts));
            dsopts.replica_for_local_dev = eng.replica_map;
            dsopts.num_local_devs = eng.n_local;
            dsopts.ep_ways = eng.cfg.ep_ways;
            dsopts.bf16_kv = eng.cfg.fp8_ep;
            dsopts.replicate_markov_w1 = eng.cfg.fp8_ep;
            dsopts.fp8_dspark = eng.cfg.fp8_dspark;

            st = pt_dspark_load_safetensors(eng.cfg.dspark_dir.c_str(), &dscfg, &dsopts,
                                            &eng.dspark, err, sizeof(err));
            if (st != PT_OK) {
                fprintf(stderr, "[psionic-ergo-tpu] DSpark load failed: %s\n", err[0] ? err : pt_log());
                return st;
            }
            if (cfg.node_id == 0) {
                int64_t used = 0, lim = 0;
                (void)pt_device_memory_stats(0, &used, &lim);
                fprintf(stderr, "[psionic-ergo-tpu] loaded DSpark in %.2fs (%.2f GiB/dev; f8e4m3_ovf=%llu; total live HBM %.2f / %.2f GiB)\n",
                        eng.dspark.load_seconds,
                        (double)eng.dspark.bytes_per_device / (1024.0 * 1024.0 * 1024.0),
                        (unsigned long long)eng.dspark.f8e4m3_overflow_count,
                        (double)used / (1024.0 * 1024.0 * 1024.0),
                        (double)lim / (1024.0 * 1024.0 * 1024.0));
                fflush(stderr);
            }
        }
    }

    if (eng.has_dspark) {
        std::vector<float> z((size_t)((int64_t)eng.ctx_rows * eng.h_loc), 0.0f);
        int64_t d_ctx[2] = {eng.ctx_rows, eng.h_loc};
        st = pt_upload_replicated(eng.n_local, z.data(), PJRT_Buffer_Type_F32, d_ctx, 2, &eng.ctx_buf_8);
        if (st != PT_OK) return st;
    }

    const char *mref = !eng.cfg.pylon_model_digest.empty() ? eng.cfg.pylon_model_digest.c_str()
                                                           : (!eng.cfg.model_dir.empty() ? eng.cfg.model_dir.c_str() : "ergo-1.1t");
    psionic_l3_model_sha256_from_str(mref, eng.l3_model_sha32);
    if (!eng.cfg.l3_cache_dir.empty()) {
        PsionicL3Config l3c;
        memset(&l3c, 0, sizeof(l3c));
        l3c.cache_dir               = eng.cfg.l3_cache_dir.c_str();
        l3c.requested_max_gib       = eng.cfg.l3_max_gib;
        l3c.requested_write_gib_day = eng.cfg.l3_max_write_gib_day;
        l3c.is_pylon                = 1;
        l3c.is_cloud_ephemeral      = 1;
        l3c.zdr_mode                = eng.cfg.zdr_mode ? 1 : 0;
        l3c.encrypt_disk_cache      = eng.cfg.encrypt_disk_cache ? 1 : 0;
        l3c.cache_ttl_sec           = eng.cfg.cache_ttl_sec;
        char l3err[256] = {0};
        if (psionic_l3_open(&l3c, &eng.l3_store, l3err, sizeof(l3err)) != 0) {
            fprintf(stderr, "[psionic-ergo-tpu] %s\n", l3err[0] ? l3err : "l3_open failed");
            return PT_ARGUMENT;
        }
    }

    return PT_OK;
}

static void destroy_engine(TpuErgoEngine &eng) {
    if (eng.batch_sched) {
        ps_batch_shutdown(eng.batch_sched);
        if (eng.batch_worker_started) {
            (void)pthread_join(eng.batch_worker_thr, nullptr);
            eng.batch_worker_started = false;
        }
        ps_batch_destroy(eng.batch_sched);
        eng.batch_sched = nullptr;
    }
    if (eng.l3_store) {
        psionic_l3_close(eng.l3_store);
        eng.l3_store = nullptr;
    }
    pt_replicated_destroy(&eng.ctx_buf_8);
    pt_dspark_model_destroy(&eng.dspark);
    pt_ergo_model_destroy(&eng.ergo);
    if (eng.exec_b1) pt_executable_destroy(eng.exec_b1);
    if (eng.exec_prefill) pt_executable_destroy(eng.exec_prefill);
    if (eng.exec_verify_b8) pt_executable_destroy(eng.exec_verify_b8);
    if (eng.exec_ds_draft) pt_executable_destroy(eng.exec_ds_draft);
    if (eng.exec_ds_prefill_chunk) pt_executable_destroy(eng.exec_ds_prefill_chunk);
    if (eng.exec_ds_prefill_8) pt_executable_destroy(eng.exec_ds_prefill_8);
    if (eng.exec_ds_prefill_ctx) pt_executable_destroy(eng.exec_ds_prefill_ctx);
    if (eng.exec_ds_prefill_1) pt_executable_destroy(eng.exec_ds_prefill_1);
    if (eng.exec_multicycle) pt_executable_destroy(eng.exec_multicycle);
    (void)pt_close();
}

/* ---- Benchmark Mode (Gate A + Gate B + Optional 4K/8K/16K Long Context) -- */

static int run_bench_one(
    TpuErgoEngine &eng, const char *label, const std::string &prompt_text,
    int max_new, RunMode run_mode, bool use_prefix_cache, GenResult &out
) {
    std::vector<int32_t> pids;
    if (eng.cfg.node_id == 0) {
        if (eng.has_tokenizer) {
            EjVal msgs;
            msgs.type = EJ_ARR;
            EjVal m;
            m.type = EJ_OBJ;
            EjVal r; r.type = EJ_STR; r.sval = "user";
            EjVal c; c.type = EJ_STR; c.sval = prompt_text;
            m.obj.push_back(std::make_pair(std::string("role"), r));
            m.obj.push_back(std::make_pair(std::string("content"), c));
            msgs.arr.push_back(m);
            std::string formatted = ergo_format_chat(&msgs, nullptr, eng.cfg.bench_thinking);
            std::vector<int> enc;
            eng.tok.encode(formatted, enc, false);
            pids.assign(enc.begin(), enc.end());
        } else {
            pids = {2, 10, 11, 12};
        }
    }
    int cached = 0;
    if (eng.cfg.node_id == 0 && use_prefix_cache) {
        int max_m = (int)pids.size() - 1;
        if (max_m > eng.dspark_kv_len) max_m = eng.dspark_kv_len;
        while (cached < max_m && pids[(size_t)cached] == eng.kv_tokens[(size_t)cached]) cached++;
        if (cached > 0 && (eng.kv_high_water - cached) > (eng.cfg.local_kv_cap - eng.cfg.local_window)) {
            cached = 0;
        }
    }

    CoordGenCmd cmd;
    cmd.cmd_type = COORD_CMD_GEN;
    cmd.run_mode = (int32_t)run_mode;
    cmd.max_new = max_new;
    cmd.cached_prefix = cached;
    cmd.stop_on_eos = 0;
    cmd.cycles_per_call = 64;
    cmd.n_prompt = (int32_t)pids.size();
    if (!coord_broadcast_cmd(eng, cmd, pids)) return 1;

    PtStatus st = generate_sequence(eng, pids, cmd.cached_prefix, cmd.max_new,
                                    (RunMode)cmd.run_mode, cmd.stop_on_eos != 0,
                                    cmd.cycles_per_call, nullptr, out);
    if (st != PT_OK) {
        fprintf(stderr, "[bench:%s] FAILED: %s\n", label, pt_log());
        return 1;
    }

    if (eng.cfg.node_id == 0) {
        uint64_t thash = 14695981039346656037ULL;
        for (size_t i = 0; i < out.tokens.size(); i++) {
            thash ^= (uint64_t)(uint32_t)out.tokens[i];
            thash *= 1099511628211ULL;
        }
        double avg_emit = (out.cycles > 0 && out.tokens.size() > 1)
            ? ((double)(out.tokens.size() - 1) / (double)out.cycles) : 0.0;
        printf("[bench:%s] mode=%s prompt=%zu (cached=%d, prefill=%.1f ms @ %.0f tok/s) | "
               "gen=%zu tok in %.1f ms = %.2f tok/s | cycles=%d (%.2f ms/cyc) avg_accept=%.2f avg_emit=%.2f tok_hash=%016llx\n",
               label,
               run_mode == MODE_MULTICYCLE ? "multicycle" : (run_mode == MODE_DSPARK ? "dspark" : "b1"),
               pids.size(), out.cached_prefix, out.prefill_ms,
               out.prefill_ms > 0.0 ? (double)(pids.size() - (size_t)out.cached_prefix) * 1000.0 / out.prefill_ms : 0.0,
               out.tokens.size(), out.decode_ms, out.decode_tok_s, out.cycles,
               out.cycles > 0 ? (out.decode_ms / (double)out.cycles) : 0.0, out.avg_accept, avg_emit,
               (unsigned long long)thash);
        if (eng.has_tokenizer) {
            std::string preview;
            size_t lim = out.tokens.size() < 40 ? out.tokens.size() : 40;
            for (size_t i = 0; i < lim; i++) preview += eng.tok.decode_piece(out.tokens[i]);
            for (size_t i = 0; i < preview.size(); i++) {
                if (preview[i] == '\n' || preview[i] == '\r') preview[i] = ' ';
            }
            printf("  preview: %.140s\n", preview.c_str());
        }
        fflush(stdout);
    }
    return 0;
}

static int run_bench_suite(TpuErgoEngine &eng, bool send_exit) {
    const std::string p_fib =
        "Write a Python function to compute the nth Fibonacci number.";
    const std::string p_c11 =
        "Write a concise C11 function implementing binary search on a sorted int array.";

    int rc = 0;
    /* Warmup 1 short call to populate XLA instruction caches */
    GenResult warm;
    if (run_bench_one(eng, "warmup", p_fib, 16, eng.cfg.mode, false, warm) != 0) rc = 1;

    GenResult r_fib, r_c11;
    if (rc == 0 && run_bench_one(eng, "fib_150", p_fib, 150, eng.cfg.mode, false, r_fib) != 0) rc = 1;
    if (rc == 0 && run_bench_one(eng, "c11_200", p_c11, 200, eng.cfg.mode, false, r_c11) != 0) rc = 1;

    if (rc == 0 && eng.cfg.fp8_ep && !eng.cfg.bench_thinking) {
        eng.cfg.bench_thinking = true;
        GenResult r_fib_t, r_c11_t;
        if (run_bench_one(eng, "fib_150_think", p_fib, 150, eng.cfg.mode, false, r_fib_t) != 0) rc = 1;
        if (rc == 0 && run_bench_one(eng, "c11_200_think", p_c11, 200, eng.cfg.mode, false, r_c11_t) != 0) rc = 1;
        eng.cfg.bench_thinking = false;
    }

    if (rc == 0 && eng.cfg.bench_b1 && eng.cfg.mode != MODE_B1) {
        GenResult r_b1;
        if (run_bench_one(eng, "fib_32_b1", p_fib, 32, MODE_B1, false, r_b1) != 0) rc = 1;
    }

    if (rc == 0 && eng.cfg.do_parity && eng.cfg.mode != MODE_B1) {
        GenResult r_fib_b1;
        if (run_bench_one(eng, "fib_150_b1_ref", p_fib, 150, MODE_B1, false, r_fib_b1) != 0) {
            rc = 1;
        } else if (eng.cfg.node_id == 0) {
            size_t n = std::min(r_fib.tokens.size(), r_fib_b1.tokens.size());
            size_t match = 0;
            for (size_t i = 0; i < n; i++) {
                if (r_fib.tokens[i] == r_fib_b1.tokens[i]) match++;
                else break;
            }
            printf("[parity:fib_150] %zu/%zu exact greedy match vs B=1 (%s)\n",
                   match, n, (match == n && r_fib.tokens.size() == r_fib_b1.tokens.size()) ? "PASS" : "MISMATCH");
            if (match < n) {
                printf("  first_diff pos=%zu mc=%d b1=%d\n",
                       match, r_fib.tokens[match], r_fib_b1.tokens[match]);
            }
            fflush(stdout);
            if (match != n || r_fib.tokens.size() != r_fib_b1.tokens.size()) rc = 1;
        }
    }

    if (rc == 0 && eng.cfg.do_bench_long) {
        const int targets[3] = {4096, 8192, 16384};
        for (int ti = 0; ti < 3 && rc == 0; ti++) {
            int want = targets[ti];
            if (want + 256 > eng.cfg.max_seq) continue;
            std::string lp = "Analyze the following C11 systems repository excerpt and summarize its architecture:\n";
            const char *blk = "static inline int ring_advance(int pos, int cap) { return (pos + 1) % cap; }\n"
                              "/* Verify zero-copy HBM layout match and donated KV cache invariance. */\n";
            while ((int)lp.size() < want * 4) lp += blk;
            char lb[64];
            snprintf(lb, sizeof(lb), "long_%d_t1", want);
            GenResult r1, r2;
            if (run_bench_one(eng, lb, lp, 128, eng.cfg.mode, false, r1) != 0) { rc = 1; break; }
            snprintf(lb, sizeof(lb), "long_%d_t2_prefix", want);
            std::string lp2 = lp + "\nNow list the three most critical invariants in one bullet list.";
            if (run_bench_one(eng, lb, lp2, 128, eng.cfg.mode, true, r2) != 0) { rc = 1; break; }
        }
    }

    if ((send_exit || rc != 0) && eng.cfg.num_nodes > 1 && eng.cfg.node_id == 0) {
        CoordGenCmd exit_cmd;
        memset(&exit_cmd, 0, sizeof(exit_cmd));
        exit_cmd.cmd_type = COORD_CMD_EXIT;
        std::vector<int32_t> empty;
        (void)coord_broadcast_cmd(eng, exit_cmd, empty);
    }
    return rc;
}

/* ---- OpenAI HTTP SSE Server (--serve) ------------------------------------ */

static volatile sig_atomic_t g_stop_server = 0;
static void on_sigint(int) { g_stop_server = 1; }

static const char *ergo_spec_source_str(PsSpecSource src) {
    switch (src) {
        case PS_SPEC_NGRAM_LOOKUP: return "ngram_lookup";
        case PS_SPEC_MTP:          return "mtp";
        case PS_SPEC_DSPARK:       return "dspark";
        case PS_SPEC_DFLASH2:      return "dflash2";
        default:                   return "none";
    }
}

static void *ergo_batch_worker_main(void *varg) {
    TpuErgoEngine &eng = *(TpuErgoEngine *)varg;
    const bool emit_taps = eng.has_dspark;
    while (ps_batch_worker_wait(eng.batch_sched, 50)) {
        PsBatchForkPlan fork;
        if (ps_batch_plan_prefix_fork(eng.batch_sched, &fork) && fork.valid) {
            (void)ps_batch_advance_prefix(eng.batch_sched, fork.lead_req_id, fork.shared_len);
            ps_batch_set_cached_tokens(eng.batch_sched, fork.lead_req_id, 0);
            for (int fi = 0; fi < fork.n_followers; fi++) {
                (void)ps_batch_advance_prefix(eng.batch_sched, fork.follower_req_ids[fi], fork.shared_len);
                ps_batch_set_cached_tokens(eng.batch_sched, fork.follower_req_ids[fi], fork.shared_len);
            }
            pthread_mutex_lock(&eng.telem_mu);
            eng.prefix_forks_total += 1;
            pthread_mutex_unlock(&eng.telem_mu);
        }

        PsBatchStepPlan plan;
        int n_items = ps_batch_step(eng.batch_sched, &plan);
        if (plan.n_aborted_slots > 0) {
            for (int a = 0; a < plan.n_aborted_slots; a++) {
                int sl = plan.aborted_slots[a];
                if (sl >= 0 && sl < PS_BATCH_MAX_SLOTS) eng.slot_toks[sl].clear();
            }
            pthread_mutex_lock(&eng.telem_mu);
            eng.aborted_requests_total += (uint64_t)plan.n_aborted_slots;
            pthread_mutex_unlock(&eng.telem_mu);
        }
        if (n_items <= 0) {
            pthread_mutex_lock(&eng.telem_mu);
            eng.active_slots_live = 0;
            pthread_mutex_unlock(&eng.telem_mu);
            continue;
        }

        int32_t ng_drafts[PS_BATCH_SPEC_MAX_K];
        double ng_conf = 0.0;
        int ng_k = (n_items == 1 && plan.items[0].is_decode)
            ? ps_batch_propose_ngram(eng.batch_sched, plan.items[0].req_id, 7, ng_drafts, &ng_conf)
            : 0;
        PsSpecChoice sc = ps_batch_spec_choose(eng.batch_sched, n_items, ng_k, ng_conf);
        pthread_mutex_lock(&eng.telem_mu);
        eng.active_slots_live = n_items;
        eng.last_spec_source = sc.source;
        eng.last_spec_k = sc.k;
        pthread_mutex_unlock(&eng.telem_mu);

        for (int i = 0; i < n_items; i++) {
            const PsBatchWorkItem &it = plan.items[i];
            double t0 = pt_seconds();
            if (!it.is_decode) {
                int p = it.pos;
                int end = it.pos + it.count;
                int32_t last_tok = 0;
                PtStatus st = PT_OK;
                while (p < end && st == PT_OK) {
                    int rem = end - p;
                    int step_b = 1;
                    PtExecutable ex = eng.exec_b1;
                    if (eng.exec_prefill && rem >= eng.cfg.prefill_chunk) {
                        step_b = eng.cfg.prefill_chunk;
                        ex = eng.exec_prefill;
                    } else if (eng.exec_verify_b8 && rem >= 8) {
                        step_b = 8;
                        ex = eng.exec_verify_b8;
                    }
                    std::vector<int32_t> chunk_in(it.prompt_ptr + p, it.prompt_ptr + p + step_b);
                    pthread_mutex_lock(&eng.http_conn_mu);
    while (eng.inflight_http_conns > 0) {
        pthread_cond_wait(&eng.http_conn_cv, &eng.http_conn_mu);
    }
    pthread_mutex_unlock(&eng.http_conn_mu);
    if (eng.batch_sched) {
        ps_batch_shutdown(eng.batch_sched);
        if (eng.batch_worker_started) {
            (void)pthread_join(eng.batch_worker_thr, nullptr);
            eng.batch_worker_started = false;
        }
    }
    if (eng.cfg.num_nodes > 1) {
                        CoordGenCmd bcmd = { COORD_CMD_BATCH_STEP, step_b, p, 0, 0, 0, step_b };
                        if (!coord_broadcast_cmd(eng, bcmd, chunk_in)) { st = PT_DEVICE; break; }
                    }
                    std::vector<int32_t> out_t((size_t)step_b, 0);
                    st = run_target_step(eng, ex, step_b, chunk_in.data(), p, emit_taps, out_t.data(), nullptr);
                    last_tok = out_t[(size_t)(step_b - 1)];
                    p += step_b;
                }
                if (st != PT_OK) { ps_batch_fail_request(eng.batch_sched, it.req_id); continue; }
                if (it.emit) {
                    bool fin = false;
                    (void)ps_batch_publish_token(eng.batch_sched, it.req_id, last_tok, false, &fin);
                }
            } else if (sc.source == PS_SPEC_NGRAM_LOOKUP && sc.k > 0 && n_items == 1 && eng.exec_verify_b8) {
                int k_use = std::min(sc.k, 7);
                std::vector<int32_t> vtoks(8, it.pending_tok);
                for (int j = 0; j < k_use; j++) vtoks[(size_t)(j + 1)] = ng_drafts[j];
                pthread_mutex_lock(&eng.http_conn_mu);
    while (eng.inflight_http_conns > 0) {
        pthread_cond_wait(&eng.http_conn_cv, &eng.http_conn_mu);
    }
    pthread_mutex_unlock(&eng.http_conn_mu);
    if (eng.batch_sched) {
        ps_batch_shutdown(eng.batch_sched);
        if (eng.batch_worker_started) {
            (void)pthread_join(eng.batch_worker_thr, nullptr);
            eng.batch_worker_started = false;
        }
    }
    if (eng.cfg.num_nodes > 1) {
                    CoordGenCmd bcmd = { COORD_CMD_BATCH_STEP, 8, it.pos, 0, 0, 0, 8 };
                    if (!coord_broadcast_cmd(eng, bcmd, vtoks)) { ps_batch_fail_request(eng.batch_sched, it.req_id); continue; }
                }
                int32_t ttoks[8] = {0};
                PtStatus st = run_target_step(eng, eng.exec_verify_b8, 8, vtoks.data(), it.pos, emit_taps, ttoks, nullptr);
                double step_ms = (pt_seconds() - t0) * 1000.0;
                if (st != PT_OK) { ps_batch_fail_request(eng.batch_sched, it.req_id); continue; }
                int acc = 0;
                while (acc < k_use && ttoks[acc] == vtoks[(size_t)(acc + 1)]) acc++;
                ps_batch_spec_observe(eng.batch_sched, n_items, PS_SPEC_NGRAM_LOOKUP, k_use, acc, step_ms, 0.0);
                for (int j = 0; j <= acc; j++) {
                    bool fin = false;
                    (void)ps_batch_publish_token(eng.batch_sched, it.req_id, ttoks[j], j > 0, &fin);
                    if (fin) break;
                }
            } else {
                std::vector<int32_t> tin(1, it.pending_tok);
                pthread_mutex_lock(&eng.http_conn_mu);
    while (eng.inflight_http_conns > 0) {
        pthread_cond_wait(&eng.http_conn_cv, &eng.http_conn_mu);
    }
    pthread_mutex_unlock(&eng.http_conn_mu);
    if (eng.batch_sched) {
        ps_batch_shutdown(eng.batch_sched);
        if (eng.batch_worker_started) {
            (void)pthread_join(eng.batch_worker_thr, nullptr);
            eng.batch_worker_started = false;
        }
    }
    if (eng.cfg.num_nodes > 1) {
                    CoordGenCmd bcmd = { COORD_CMD_BATCH_STEP, 1, it.pos, 0, 0, 0, 1 };
                    if (!coord_broadcast_cmd(eng, bcmd, tin)) { ps_batch_fail_request(eng.batch_sched, it.req_id); continue; }
                }
                int32_t next_tok = 0;
                PtStatus st = run_target_step(eng, eng.exec_b1, 1, tin.data(), it.pos, emit_taps, &next_tok, nullptr);
                double step_ms = (pt_seconds() - t0) * 1000.0;
                ps_batch_spec_observe(eng.batch_sched, n_items, PS_SPEC_NONE, 0, 0, step_ms, 0.0);
                if (st != PT_OK) { ps_batch_fail_request(eng.batch_sched, it.req_id); continue; }
                bool fin = false;
                (void)ps_batch_publish_token(eng.batch_sched, it.req_id, next_tok, false, &fin);
            }
        }
    }
    return nullptr;
}

static bool ergo_start_batch_scheduler(TpuErgoEngine &eng) {
    if (eng.batch_sched || eng.cfg.max_slots <= 1) return true;
    PsBatchConfig bcfg;
    memset(&bcfg, 0, sizeof(bcfg));
    bcfg.max_slots = std::min(eng.cfg.max_slots, PS_BATCH_MAX_SLOTS);
    bcfg.max_step_tokens = std::max(bcfg.max_slots, eng.cfg.prefill_chunk * 2);
    bcfg.prefill_chunk = std::max(1, eng.cfg.prefill_chunk);
    bcfg.kv_budget_tokens = bcfg.max_slots * eng.cfg.max_seq;
    bcfg.enable_ngram = true;
    bcfg.enable_dspark = eng.has_dspark;
    bcfg.max_k_ngram = 7;
    bcfg.max_k_dspark = 7;
    bcfg.draft_ms_dspark = 3.0;
    bcfg.init_base_ms = 28.0;
    bcfg.init_gamma_ms = 1.1;
    if (ps_batch_create(&bcfg, &eng.batch_sched) != 0) return false;
    if (pthread_create(&eng.batch_worker_thr, nullptr, ergo_batch_worker_main, &eng) != 0) {
        ps_batch_destroy(eng.batch_sched);
        eng.batch_sched = nullptr;
        return false;
    }
    eng.batch_worker_started = true;
    return true;
}

static int run_worker_loop(TpuErgoEngine &eng) {
    for (;;) {
        CoordGenCmd cmd;
        memset(&cmd, 0, sizeof(cmd));
        std::vector<int32_t> pids;
        if (!coord_broadcast_cmd(eng, cmd, pids)) return 1;
        if (cmd.cmd_type == COORD_CMD_EXIT) return 0;
        if (cmd.cmd_type == COORD_CMD_BATCH_STEP) {
            int step_b = cmd.run_mode;
            int pos = cmd.max_new;
            PtExecutable ex = (step_b > 8 && eng.exec_prefill) ? eng.exec_prefill
                            : ((step_b == 8 && eng.exec_verify_b8) ? eng.exec_verify_b8 : eng.exec_b1);
            std::vector<int32_t> out_t((size_t)std::max(1, step_b), 0);
            if (run_target_step(eng, ex, step_b, pids.data(), pos, eng.has_dspark, out_t.data(), nullptr) != PT_OK) {
                return 1;
            }
            continue;
        }
        GenResult res;
        PtStatus st = generate_sequence(eng, pids, cmd.cached_prefix, cmd.max_new,
                                        (RunMode)cmd.run_mode, cmd.stop_on_eos != 0,
                                        cmd.cycles_per_call, nullptr, res);
        if (st != PT_OK) {
            fprintf(stderr, "[psionic-ergo-tpu worker %d] generate failed: %s\n", eng.cfg.node_id, pt_log());
            return 1;
        }
    }
}

struct ErgoHttpBatchConn {
    TpuErgoEngine *eng;
    int cfd;
    unsigned long req_seq;
    HttpRequest hreq;
    std::string cors_orig;
    uint8_t master_key[32];
};

static void *ergo_http_batch_conn_main(void *varg) {
    ErgoHttpBatchConn *ctx = (ErgoHttpBatchConn *)varg;
    TpuErgoEngine &eng = *ctx->eng;
    int cfd = ctx->cfd;
    ergo_set_cors_origin(ctx->cors_orig.c_str());

    auto finish_conn = [&]() {
        psionic_secure_zero(ctx->master_key, sizeof(ctx->master_key));
        close(cfd);
        delete ctx;
        pthread_mutex_lock(&eng.http_conn_mu);
        eng.inflight_http_conns--;
        if (eng.inflight_http_conns <= 0) pthread_cond_broadcast(&eng.http_conn_cv);
        pthread_mutex_unlock(&eng.http_conn_mu);
    };

    EjParser jp{ctx->hreq.body.data(), ctx->hreq.body.size(), 0};
    EjVal root;
    if (!jp.parse_value(root) || root.type != EJ_OBJ) {
        http_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\"}}");
        finish_conn(); return nullptr;
    }
    const EjVal *msgs = root.get("messages");
    if (!msgs || msgs->type != EJ_ARR) {
        http_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Missing messages array\"}}");
        finish_conn(); return nullptr;
    }
    bool is_stream = false;
    if (const EjVal *sv = root.get("stream")) is_stream = (sv->type == EJ_BOOL && sv->bval);
    int req_max = 1024;
    if (const EjVal *mv = root.get("max_completion_tokens")) {
        if (mv->type == EJ_NUM && mv->nval >= 1.0) req_max = (int)mv->nval;
    } else if (const EjVal *mv2 = root.get("max_tokens")) {
        if (mv2->type == EJ_NUM && mv2->nval >= 1.0) req_max = (int)mv2->nval;
    }
    bool enable_thinking = true;
    if (const EjVal *et = root.get("enable_thinking")) { if (et->type == EJ_BOOL) enable_thinking = et->bval; }
    std::vector<std::string> stops;
    if (const EjVal *stv = root.get("stop")) {
        if (stv->type == EJ_STR && !stv->sval.empty()) stops.push_back(stv->sval);
        else if (stv->type == EJ_ARR) {
            for (const auto &s : stv->arr) if (s.type == EJ_STR && !s.sval.empty()) stops.push_back(s.sval);
        }
    }
    std::vector<int32_t> prompt_ids;
    if (eng.has_tokenizer) {
        std::string prompt_str = ergo_format_chat(msgs, root.get("tools"), enable_thinking);
        std::vector<int> enc;
        enc.reserve(prompt_str.size() / 3 + 32);
        eng.tok.encode(prompt_str, enc, false);
        prompt_ids.assign(enc.begin(), enc.end());
    } else {
        prompt_ids = {2, 10, 11};
    }
    int n_prompt = (int)prompt_ids.size();
    if (n_prompt <= 0 || n_prompt + 16 > eng.cfg.max_seq) {
        http_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Prompt exceeds max_ctx\"}}");
        finish_conn(); return nullptr;
    }
    if (n_prompt + req_max + 9 > eng.cfg.max_seq) req_max = std::max(1, eng.cfg.max_seq - n_prompt - 9);

    const char *body_salt = nullptr;
    if (const EjVal *csv = root.get("cache_salt")) { if (csv->type == EJ_STR && !csv->sval.empty()) body_salt = csv->sval.c_str(); }
    PsionicTenantCtx req_tc;
    (void)psionic_derive_tenant_from_http(ctx->master_key, ctx->hreq.raw_headers.data(), ctx->hreq.raw_headers.size(), body_salt, &req_tc);

    PsBatchRequest breq;
    memset(&breq, 0, sizeof(breq));
    breq.client_id = (int)(req_tc.salt_id & 7ULL);
    breq.client_fd = cfd;
    breq.prompt_tokens = prompt_ids.data();
    breq.prompt_len = n_prompt;
    breq.max_tokens = req_max;
    breq.salt_id = req_tc.salt_id;
    breq.num_stop_ids = 2;
    breq.stop_ids[0] = ER_TOK_EOS;
    breq.stop_ids[1] = ER_TOK_CTRL100;
    psionic_secure_zero(&req_tc, sizeof(req_tc));

    PsBatchTicket *ticket = nullptr;
    if (ps_batch_submit(eng.batch_sched, &breq, &ticket) != 0 || !ticket) {
        http_send_json(cfd, 503, "Service Unavailable", "{\"error\":{\"message\":\"Batch queue full\"}}");
        finish_conn(); return nullptr;
    }
    char rid[64];
    snprintf(rid, sizeof(rid), "chatcmpl-ergo-tpu-%lu", ctx->req_seq);
    long created = (long)time(NULL);
    ErgoStreamState sse;
    sse.init(cfd, is_stream, rid, created, "ergo-1.1t", enable_thinking, stops);
    if (is_stream) {
        http_begin_sse(cfd);
        sse.emit_initial_role();
    }
    double t0 = pt_seconds(), t_first = 0.0, ttft_ms = 0.0;
    int cached_toks = 0, n_gen = 0;
    bool aborted = false, exec_err = false, stopped = false;
    for (;;) {
        PsBatchEvent ev;
        int wrc = ps_batch_wait_event(eng.batch_sched, ticket, &ev, 100);
        if (wrc == 0) {
            if (ps_batch_socket_disconnected(cfd)) { ps_batch_cancel(eng.batch_sched, ticket); aborted = true; break; }
            continue;
        }
        if (wrc < 0) { exec_err = true; break; }
        cached_toks = ev.cached_tokens;
        if (ev.finish == PS_FINISH_ABORT) { aborted = true; break; }
        if (ev.finish == PS_FINISH_ERROR) { exec_err = true; break; }
        if (t_first == 0.0) { t_first = pt_seconds(); ttft_ms = (t_first - t0) * 1000.0; }
        if (ev.token_id >= 0 && ev.token_id != ER_TOK_EOS && ev.token_id != ER_TOK_CTRL100) {
            n_gen++;
            if (sse.on_token(ev.token_id, eng.tok)) { ps_batch_cancel(eng.batch_sched, ticket); stopped = true; break; }
            if (is_stream && ps_batch_socket_disconnected(cfd)) { ps_batch_cancel(eng.batch_sched, ticket); aborted = true; break; }
        } else if (ev.token_id == ER_TOK_EOS || ev.token_id == ER_TOK_CTRL100) {
            stopped = true;
        }
        if (ev.finish == PS_FINISH_STOP) { stopped = true; break; }
        if (ev.finish != PS_FINISH_NONE) break;
    }
    ps_batch_ticket_release(eng.batch_sched, ticket);
    if (!aborted) {
        if (exec_err) {
            if (!is_stream) http_send_json(cfd, 500, "Internal Server Error", "{\"error\":{\"message\":\"TPU execution error\"}}");
        } else {
            double dec_ms = (t_first > 0.0) ? std::max(0.001, (pt_seconds() - t_first) * 1000.0) : 0.0;
            double tok_s = (n_gen > 1 && dec_ms > 0.0) ? ((double)(n_gen - 1) * 1000.0 / dec_ms) : 0.0;
            const char *fin = (!sse.all_tools.empty() && stopped) ? "tool_calls" : (stopped ? "stop" : "length");
            sse.finish(fin, n_prompt, cached_toks, ttft_ms, dec_ms, tok_s, 1.0);
        }
    }
    finish_conn();
    return nullptr;
}

static int run_http_server(TpuErgoEngine &eng) {
    if (eng.cfg.node_id != 0) return run_worker_loop(eng);

    signal(SIGPIPE, SIG_IGN);
    {
        struct sigaction sa;
        memset(&sa, 0, sizeof(sa));
        sa.sa_handler = on_sigint;
        sa.sa_flags = 0; /* Do NOT set SA_RESTART so accept() wakes immediately on SIGTERM/SIGINT */
        sigaction(SIGINT, &sa, NULL);
        sigaction(SIGTERM, &sa, NULL);
    }

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { perror("socket"); return 1; }
    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)eng.cfg.serve_port);
    if (inet_pton(AF_INET, eng.cfg.serve_host.c_str(), &addr.sin_addr) <= 0) {
        fprintf(stderr, "invalid --host: %s\n", eng.cfg.serve_host.c_str());
        close(srv);
        return 1;
    }
    if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) < 0) { perror("bind"); close(srv); return 1; }
    if (listen(srv, 16) < 0) { perror("listen"); close(srv); return 1; }

    if (eng.cfg.max_slots > 1 && !ergo_start_batch_scheduler(eng)) {
        fprintf(stderr, "[psionic-ergo-tpu] failed starting batch scheduler\n");
        close(srv);
        return 1;
    }

    fprintf(stderr,
            "[psionic-ergo-tpu] HTTP SSE server ready on http://%s:%d (model=ergo-1.1t, tp=%d, ep=%d, max_slots=%d, device=%s, dspark=%s, max_ctx=%d)\n",
            eng.cfg.serve_host.c_str(), eng.cfg.serve_port, eng.cfg.tp_ways, eng.cfg.ep_ways, eng.cfg.max_slots,
            eng.info.device_kind, eng.has_dspark ? "true" : "false", eng.cfg.max_seq);
    fflush(stderr);

    uint8_t cache_master_key[32];
    {
        char kerr[256] = {0};
        const char *mkf = !eng.cfg.cache_master_key_file.empty() ? eng.cfg.cache_master_key_file.c_str()
                                                                 : getenv("PSIONIC_CACHE_MASTER_KEY_FILE");
        if (psionic_load_or_gen_master_key(mkf, cache_master_key, kerr, sizeof(kerr)) != 0) {
            fprintf(stderr, "[psionic-ergo-tpu] %s\n", kerr[0] ? kerr : "master key load failed");
            close(srv);
            return 1;
        }
        if ((!mkf || !mkf[0]) && eng.l3_store) {
            (void)psionic_l3_sync_default_salt_key(eng.l3_store, cache_master_key);
        }
    }
    int eff_ttl_sec = (eng.cfg.cache_ttl_sec > 0) ? eng.cfg.cache_ttl_sec
                                                  : (eng.cfg.zdr_mode ? PSIONIC_DEFAULT_ZDR_TTL_S : 0);
    uint64_t live_kv_salt_id = 0;
    int64_t live_kv_expires_ms = 0;

    unsigned long req_seq = 0;
    while (!g_stop_server) {
        int cfd = accept(srv, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            perror("accept");
            break;
        }
        int nodelay = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        ergo_set_cors_origin("");
        HttpRequest hreq;
        if (!http_read_request(cfd, hreq)) { close(cfd); continue; }

        char cors_orig[256] = {0};
        int guard_rc = psionic_check_raw_http_guard(
            hreq.raw_headers.data(), hreq.raw_headers.size(),
            eng.cfg.serve_host.c_str(), eng.cfg.allow_host.c_str(), eng.cfg.allow_origin.c_str(),
            cors_orig, sizeof(cors_orig));
        if (guard_rc < 0) {
            http_send_json(cfd, 403, "Forbidden",
                           guard_rc == -1 ? "{\"error\":{\"message\":\"forbidden Host header\",\"type\":\"permission_error\"}}"
                                          : "{\"error\":{\"message\":\"forbidden Origin header\",\"type\":\"permission_error\"}}");
            close(cfd);
            continue;
        }
        ergo_set_cors_origin(cors_orig);

        if (hreq.method == "OPTIONS") {
            char cors_hdr[384];
            psionic_format_cors_headers(cors_orig, cors_hdr, sizeof(cors_hdr));
            char resp[768];
            int rn = snprintf(resp, sizeof(resp),
                "HTTP/1.1 204 No Content\r\n"
                "%s"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Access-Control-Allow-Headers: Content-Type, Authorization, X-Psionic-Cache-Salt, X-OpenAgents-Client\r\n"
                "Connection: close\r\n\r\n",
                cors_hdr);
            if (rn > 0) http_send_all(cfd, resp, (size_t)rn);
            close(cfd);
            continue;
        }

        if (hreq.method == "GET" && hreq.path == "/health") {
            int64_t now_u = (int64_t)time(NULL);
            TpuPylonTelemetryCfg bcfg;
            bcfg.chip_tag = (uint8_t)eng.chip_kind;
            bcfg.devices = (int64_t)eng.n_local * (int64_t)eng.cfg.num_nodes;
            bcfg.hosts = eng.cfg.num_nodes;
            bcfg.tp_ways = eng.cfg.tp_ways;
            bcfg.ep_ways = eng.cfg.ep_ways;
            bcfg.max_seq = eng.cfg.max_seq;
            bcfg.dspark = eng.has_dspark;
            bcfg.provider = eng.cfg.pylon_provider;
            bcfg.pylon = eng.cfg.pylon_slug;
            bcfg.label = eng.cfg.pylon_label;
            bcfg.model_digest = eng.cfg.pylon_model_digest;
            bcfg.since_unix = eng.started_at_unix;
            bcfg.ttl_secs = eng.cfg.pylon_ttl;
            bcfg.total_slots = eng.cfg.pylon_slots;
            bcfg.chip_hourly_cents = eng.cfg.chip_hourly_cents;
            bcfg.budget_cents = eng.cfg.budget_usd_cents;
            bcfg.elapsed_offset_secs = eng.cfg.elapsed_offset_secs;
            coax_t_TpuSpendEval sev = tpu_pylon_eval_spend(bcfg, now_u);
            int64_t n_chips = tpu_pylon_chips_for_cfg(bcfg);
            bool pylon_ready = !bcfg.provider.empty() && !bcfg.model_digest.empty() && tpu_pylon_allows_inference(sev);
            PsionicL3Stats l3s;
            psionic_l3_get_stats(eng.l3_store, &l3s);
            int dpa_eff = (eng.cfg.dpa_ways > 0)
                ? eng.cfg.dpa_ways
                : ((eng.cfg.ep_ways > eng.cfg.tp_ways && eng.cfg.tp_ways > 0) ? (eng.cfg.ep_ways / eng.cfg.tp_ways) : 1);
            int act_sl = 0, sp_k = 0;
            uint64_t abrt_tot = 0, pfx_forks = 0;
            PsSpecSource sp_src = PS_SPEC_NONE;
            pthread_mutex_lock(&eng.telem_mu);
            act_sl = eng.active_slots_live;
            abrt_tot = eng.aborted_requests_total;
            pfx_forks = eng.prefix_forks_total;
            sp_src = eng.last_spec_source;
            sp_k = eng.last_spec_k;
            pthread_mutex_unlock(&eng.telem_mu);
            char j[2048];
            snprintf(j, sizeof(j),
                     "{\"ok\":%s,\"model\":\"ergo-1.1t\",\"backend\":\"psionic-tpu-zero-python\","
                     "\"device\":\"%s\",\"chip\":\"%s\",\"devices\":%lld,\"chips\":%lld,"
                     "\"tp\":%d,\"dpa_ways\":%d,\"ep\":%d,"
                     "\"max_slots\":%d,\"active_slots\":%d,"
                     "\"spec_source\":\"%s\",\"spec_draft_k\":%d,"
                     "\"aborted_requests\":%llu,\"prefix_forks\":%llu,"
                     "\"tree_nodes\":%d,\"nodes\":%d,\"dspark\":%s,"
                     "\"mxfp4_mode\":\"%s\",\"max_ctx\":%d,\"prefill_chunk\":%d,"
                     "\"zdr\":%s,\"cache_ttl_sec\":%d,"
                     "\"l3_enabled\":%s,\"l3_hits_tokens\":%llu,\"l3_blocks_written\":%llu,"
                     "\"l3_last_restore_ms\":%.3f,\"l3_last_restored_tokens\":%d,"
                     "\"spend_state\":\"%s\",\"spend_usd_cents\":%lld,\"budget_usd_cents\":%lld,"
                     "\"pylon_ready\":%s}",
                     tpu_pylon_allows_inference(sev) ? "true" : "false",
                     eng.info.device_kind, tpu_pylon_chip_str(bcfg.chip_tag),
                     (long long)bcfg.devices, (long long)n_chips,
                     eng.cfg.tp_ways, dpa_eff, eng.cfg.ep_ways,
                     std::max(1, eng.cfg.max_slots), act_sl,
                     ergo_spec_source_str(sp_src), sp_k,
                     (unsigned long long)abrt_tot, (unsigned long long)pfx_forks,
                     eng.cfg.fp8_ep ? eng.cfg.tree_nodes : 8, eng.cfg.num_nodes,
                     eng.has_dspark ? "true" : "false",
                     eng.cfg.fp8_ep ? "fp8_ep"
                         : (eng.cfg.mxfp4_mode == COAX_TpuMxfp4Mode_fp4 ? "fp4"
                         : (eng.cfg.mxfp4_mode == COAX_TpuMxfp4Mode_fused ? "fused"
                         : (eng.cfg.mxfp4_mode == COAX_TpuMxfp4Mode_mosaic ? "mosaic" : "stablehlo"))),
                     eng.cfg.max_seq, eng.cfg.prefill_chunk,
                     eng.cfg.zdr_mode ? "true" : "false", eff_ttl_sec,
                     eng.l3_store ? "true" : "false",
                     (unsigned long long)l3s.hits_tokens,
                     (unsigned long long)l3s.blocks_written,
                     l3s.last_restore_ms,
                     l3s.last_restored_tokens,
                     tpu_pylon_spend_state_str(sev.state),
                     (long long)sev.spent_cents, (long long)bcfg.budget_cents,
                     pylon_ready ? "true" : "false");
            http_send_json(cfd, 200, "OK", j);
            close(cfd);
            continue;
        }

        if (hreq.method == "GET" && hreq.path.compare(0, 16, "/v1/swarm/shard/") == 0) {
            std::string sname = hreq.path.substr(16);
            if (sname.empty() || sname.find("..") != std::string::npos || sname.find('/') != std::string::npos ||
                sname.size() < 13 || sname.compare(sname.size() - 12, 12, ".safetensors") != 0 ||
                eng.cfg.model_dir.empty() || pt_gcs_is_remote_uri(eng.cfg.model_dir.c_str())) {
                http_send_json(cfd, 404, "Not Found", "{\"error\":{\"message\":\"Shard not available locally\"}}");
                close(cfd);
                continue;
            }
            std::string spath = eng.cfg.model_dir + "/" + sname;
            int sfd = open(spath.c_str(), O_RDONLY);
            struct stat sst;
            if (sfd < 0 || fstat(sfd, &sst) != 0 || sst.st_size <= 0) {
                if (sfd >= 0) close(sfd);
                http_send_json(cfd, 404, "Not Found", "{\"error\":{\"message\":\"Shard file not found\"}}");
                close(cfd);
                continue;
            }
            void *smap = mmap(nullptr, (size_t)sst.st_size, PROT_READ, MAP_PRIVATE, sfd, 0);
            close(sfd);
            if (smap == MAP_FAILED) {
                http_send_json(cfd, 500, "Internal Server Error", "{\"error\":{\"message\":\"Shard mmap failed\"}}");
                close(cfd);
                continue;
            }
            (void)pt_peer_seed_serve_http_range(cfd, hreq.raw_headers.c_str(), (const uint8_t *)smap, (size_t)sst.st_size);
            munmap(smap, (size_t)sst.st_size);
            close(cfd);
            continue;
        }

        if (hreq.method == "GET" && hreq.path == "/v1/pylon/beacon") {
            int64_t now_u = (int64_t)time(NULL);
            TpuPylonTelemetryCfg bcfg;
            bcfg.chip_tag = (uint8_t)eng.chip_kind;
            bcfg.devices = (int64_t)eng.n_local * (int64_t)eng.cfg.num_nodes;
            bcfg.hosts = eng.cfg.num_nodes;
            bcfg.tp_ways = eng.cfg.tp_ways;
            bcfg.ep_ways = eng.cfg.ep_ways;
            bcfg.max_seq = eng.cfg.max_seq;
            bcfg.dspark = eng.has_dspark;
            bcfg.provider = eng.cfg.pylon_provider;
            bcfg.pylon = eng.cfg.pylon_slug;
            bcfg.label = eng.cfg.pylon_label;
            bcfg.model_digest = eng.cfg.pylon_model_digest;
            bcfg.generation = (int64_t)req_seq + 1;
            bcfg.since_unix = eng.started_at_unix;
            bcfg.ttl_secs = eng.cfg.pylon_ttl;
            bcfg.total_slots = eng.cfg.pylon_slots;
            bcfg.chip_hourly_cents = eng.cfg.chip_hourly_cents;
            bcfg.budget_cents = eng.cfg.budget_usd_cents;
            bcfg.elapsed_offset_secs = eng.cfg.elapsed_offset_secs;
            std::string b_content, b_digest, b_json;
            coax_t_TpuBeaconResult bres;
            bool ok = tpu_pylon_build_beacon(bcfg, now_u, b_content, b_digest, b_json, bres);
            http_send_json(cfd, ok ? 200 : 400, ok ? "OK" : "Bad Request", b_json.c_str());
            close(cfd);
            continue;
        }

        if (hreq.method == "GET" && hreq.path == "/v1/models") {
            char j[512];
            snprintf(j, sizeof(j),
                     "{\"object\":\"list\",\"data\":[{\"id\":\"ergo-1.1t\",\"object\":\"model\","
                     "\"created\":%ld,\"owned_by\":\"psionic\",\"max_context_length\":%d}]}",
                     (long)time(NULL), eng.cfg.max_seq);
            http_send_json(cfd, 200, "OK", j);
            close(cfd);
            continue;
        }

        if (hreq.method == "POST" && hreq.path == "/v1/chat/completions") {
            {
                TpuPylonTelemetryCfg scfg;
                scfg.chip_tag = (uint8_t)eng.chip_kind;
                scfg.devices = (int64_t)eng.n_local * (int64_t)eng.cfg.num_nodes;
                scfg.since_unix = eng.started_at_unix;
                scfg.chip_hourly_cents = eng.cfg.chip_hourly_cents;
                scfg.budget_cents = eng.cfg.budget_usd_cents;
                scfg.elapsed_offset_secs = eng.cfg.elapsed_offset_secs;
                coax_t_TpuSpendEval sev = tpu_pylon_eval_spend(scfg, (int64_t)time(NULL));
                if (!tpu_pylon_allows_inference(sev)) {
                    http_send_json(cfd, 503, "Service Unavailable",
                                   "{\"error\":{\"code\":\"spend_guard_stop\",\"message\":\"TPU spend-guard budget exhausted\"}}");
                    close(cfd);
                    continue;
                }
            }
            if (eng.batch_sched) {
                ErgoHttpBatchConn *bctx = new ErgoHttpBatchConn{ &eng, cfd, ++req_seq, hreq, std::string(cors_orig), {0} };
                memcpy(bctx->master_key, cache_master_key, sizeof(cache_master_key));
                pthread_mutex_lock(&eng.http_conn_mu);
                eng.inflight_http_conns++;
                pthread_mutex_unlock(&eng.http_conn_mu);
                pthread_t cthr;
                if (pthread_create(&cthr, nullptr, ergo_http_batch_conn_main, bctx) == 0) {
                    (void)pthread_detach(cthr);
                } else {
                    pthread_mutex_lock(&eng.http_conn_mu);
                    eng.inflight_http_conns--;
                    pthread_mutex_unlock(&eng.http_conn_mu);
                    psionic_secure_zero(bctx->master_key, sizeof(bctx->master_key));
                    delete bctx;
                    http_send_json(cfd, 503, "Service Unavailable", "{\"error\":{\"message\":\"Thread spawn failed\"}}");
                    close(cfd);
                }
                continue;
            }
            EjParser jp{hreq.body.data(), hreq.body.size(), 0};
            EjVal root;
            if (!jp.parse_value(root) || root.type != EJ_OBJ) {
                http_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\"}}");
                close(cfd);
                continue;
            }
            const EjVal *msgs = root.get("messages");
            if (!msgs || msgs->type != EJ_ARR) {
                http_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Missing messages array\"}}");
                close(cfd);
                continue;
            }

            bool is_stream = false;
            if (const EjVal *sv = root.get("stream")) is_stream = (sv->type == EJ_BOOL && sv->bval);
            int req_max = 1024;
            if (const EjVal *mv = root.get("max_completion_tokens")) {
                if (mv->type == EJ_NUM && mv->nval >= 1.0) req_max = (int)mv->nval;
            } else if (const EjVal *mv2 = root.get("max_tokens")) {
                if (mv2->type == EJ_NUM && mv2->nval >= 1.0) req_max = (int)mv2->nval;
            }
            bool enable_thinking = true;
            if (const EjVal *et = root.get("enable_thinking")) {
                if (et->type == EJ_BOOL) enable_thinking = et->bval;
            }
            std::vector<std::string> stops;
            if (const EjVal *stv = root.get("stop")) {
                if (stv->type == EJ_STR && !stv->sval.empty()) stops.push_back(stv->sval);
                else if (stv->type == EJ_ARR) {
                    for (const auto &s : stv->arr) if (s.type == EJ_STR && !s.sval.empty()) stops.push_back(s.sval);
                }
            }

            std::vector<int32_t> prompt_ids;
            if (eng.has_tokenizer) {
                std::string prompt_str = ergo_format_chat(msgs, root.get("tools"), enable_thinking);
                std::vector<int> enc;
                enc.reserve(prompt_str.size() / 3 + 32);
                eng.tok.encode(prompt_str, enc, false);
                prompt_ids.assign(enc.begin(), enc.end());
            } else {
                prompt_ids = {2, 10, 11};
            }

            int n_prompt = (int)prompt_ids.size();
            if (n_prompt <= 0 || n_prompt + 16 > eng.cfg.max_seq) {
                char eb[256];
                snprintf(eb, sizeof(eb), "{\"error\":{\"message\":\"Prompt tokens (%d) exceed max_ctx (%d)\"}}",
                         n_prompt, eng.cfg.max_seq);
                http_send_json(cfd, 400, "Bad Request", eb);
                close(cfd);
                continue;
            }
            if (n_prompt + req_max + 9 > eng.cfg.max_seq) {
                req_max = eng.cfg.max_seq - n_prompt - 9;
                if (req_max < 1) req_max = 1;
            }

            const char *body_salt = nullptr;
            if (const EjVal *csv = root.get("cache_salt")) {
                if (csv->type == EJ_STR && !csv->sval.empty()) body_salt = csv->sval.c_str();
            }
            PsionicTenantCtx req_tc;
            (void)psionic_derive_tenant_from_http(
                cache_master_key, hreq.raw_headers.data(), hreq.raw_headers.size(), body_salt, &req_tc);
            int64_t req_now_ms = (int64_t)time(NULL) * 1000LL;
            if ((live_kv_expires_ms > 0 && req_now_ms >= live_kv_expires_ms) ||
                live_kv_salt_id != req_tc.salt_id) {
                if (!eng.kv_tokens.empty()) {
                    psionic_secure_zero(eng.kv_tokens.data(), eng.kv_tokens.size() * sizeof(int32_t));
                    eng.kv_tokens.clear();
                }
                eng.dspark_kv_len = 0;
                eng.kv_high_water = 0;
            }
            live_kv_salt_id = req_tc.salt_id;
            live_kv_expires_ms = (eff_ttl_sec > 0) ? (req_now_ms + (int64_t)eff_ttl_sec * 1000LL) : 0;
            psionic_secure_zero(&req_tc, sizeof(req_tc));

            int cached = 0;
            int max_match = n_prompt - 1;
            if (eng.has_dspark && max_match > eng.dspark_kv_len) max_match = eng.dspark_kv_len;
            if (max_match > (int)eng.kv_tokens.size()) max_match = (int)eng.kv_tokens.size();
            while (cached < max_match && prompt_ids[(size_t)cached] == eng.kv_tokens[(size_t)cached]) cached++;
            if (cached > 0 && (eng.kv_high_water - cached) > (eng.cfg.local_kv_cap - eng.cfg.local_window)) {
                cached = 0;
            }

            char rid[64];
            snprintf(rid, sizeof(rid), "chatcmpl-ergo-tpu-%lu", ++req_seq);
            long created = (long)time(NULL);
            ErgoStreamState sse;
            sse.init(cfd, is_stream, rid, created, "ergo-1.1t", enable_thinking, stops);
            if (is_stream) http_begin_sse(cfd);

            CoordGenCmd cmd;
            cmd.cmd_type = COORD_CMD_GEN;
            cmd.run_mode = (int32_t)eng.cfg.mode;
            cmd.max_new = req_max;
            cmd.cached_prefix = cached;
            cmd.stop_on_eos = 1;
            cmd.cycles_per_call = eng.cfg.stream_cycles;
            cmd.n_prompt = n_prompt;
            if (!coord_broadcast_cmd(eng, cmd, prompt_ids)) {
                close(cfd);
                break;
            }

            GenResult res;
            PtStatus st = generate_sequence(eng, prompt_ids, cached, req_max, eng.cfg.mode, true,
                                            eng.cfg.stream_cycles, &sse, res);
            if (st != PT_OK) {
                fprintf(stderr, "[psionic-ergo-tpu] request %s failed: %s\n", rid, pt_log());
                if (!is_stream) http_send_json(cfd, 500, "Internal Server Error", "{\"error\":{\"message\":\"TPU execution error\"}}");
                close(cfd);
                continue;
            }

            sse.finish(res.finish_reason.c_str(), n_prompt, cached,
                       res.prefill_ms, res.decode_ms, res.decode_tok_s, res.avg_accept);
            close(cfd);
            continue;
        }

        http_send_json(cfd, 404, "Not Found", "{\"error\":{\"message\":\"Not found\"}}");
        close(cfd);
    }

    pthread_mutex_lock(&eng.http_conn_mu);
    while (eng.inflight_http_conns > 0) {
        pthread_cond_wait(&eng.http_conn_cv, &eng.http_conn_mu);
    }
    pthread_mutex_unlock(&eng.http_conn_mu);
    if (eng.batch_sched) {
        ps_batch_shutdown(eng.batch_sched);
        if (eng.batch_worker_started) {
            (void)pthread_join(eng.batch_worker_thr, nullptr);
            eng.batch_worker_started = false;
        }
    }
    if (eng.cfg.num_nodes > 1) {
        CoordGenCmd exit_cmd;
        memset(&exit_cmd, 0, sizeof(exit_cmd));
        exit_cmd.cmd_type = COORD_CMD_EXIT;
        std::vector<int32_t> empty;
        (void)coord_broadcast_cmd(eng, exit_cmd, empty);
    }
    psionic_secure_zero(cache_master_key, sizeof(cache_master_key));
    close(srv);
    return 0;
}

/* ---- CLI Argument Parsing ------------------------------------------------ */

static void print_usage(const char *argv0) {
    fprintf(stderr,
            "Usage: %s --model-dir <dir> [options]\n"
            "  --dspark-dir <dir>         Optional Amazon-FMR/Ergo-dspark directory\n"
            "  --tokenizer <path>         Path to tokenizer.json (default <model-dir>/tokenizer.json)\n"
            "  --cache-dir <dir>          XLA cache dir (default ~/.openagents/cache/tpu-xla)\n"
            "  --no-cache                 Disable XLA disk cache\n"
            "  --mode multicycle|dspark|b1  Decode mode (default multicycle if --dspark-dir else b1)\n"
            "  --mxfp4-mode fp8_ep|fp4|fused|mosaic|stablehlo  MXFP4 matmul kernel (default fp4)\n"
            "  --tp <N>                   Attention TP ways (default auto: 8 on v7x, 16 on v5p/v6e in fp8_ep)\n"
            "  --dpa-ways <N>             Data-Parallel Attention groups across hosts (default auto ep/tp)\n"
            "  --ep-ways <N>              Global EP replicas in fp8_ep mode (default global devices)\n"
            "  --max-slots <1..32>        Multi-slot continuous batching slots (1 => legacy B=1/multicycle)\n"
            "  --tree-nodes 8|32|64|128|256  Dynamic beam speculative tree size in fp8_ep mode (default 64)\n"
            "  --tree-blocks 1..6         Speculative draft blocks (up to 6 for 256-node tree; default 1)\n"
            "  --markov-shortlist <S>     [experimental] Zero-collective Markov shortlist (0=exact full vocab, recommended)\n"
            "  --fp8-dspark               [deprecated] Unbiased f8E4M3FN DSpark weights (degrades avg_accept; use BF16)\n"
            "  --fp8-dense                [experimental] 2^5-biased f8E4M3FN dense/attn/lm_head (use BF16 for best accept)\n"
            "  --fuse-moe-ar              Fuse MoE routed+shared all_reduce into one AR_ep (saves 63 collectives)\n"
            "  --bf16-ar                  Use BF16 all_reduce in target (default F32 for exact parity)\n"
            "  --attn-chunk <C>           Online BF16 Flash-Attention chunk size (default 512)\n"
            "  --n-layers <L>             Model layers (default 64)\n"
            "  --max-seq <S>              Max global context length (default 20480)\n"
            "  --local-kv-cap <C>         Local ring KV capacity >= 512 (default 1024)\n"
            "  --prefill-chunk <B>        Prefill chunk size (default 64)\n"
            "  --stream-cycles <N>        On-device speculative cycles per SSE flush (default 2)\n"
            "  --num-nodes <N> --node-id <I> --coord-host <IP> --coord-port <P>  Multi-host TP/EP\n"
            "  --bench [--parity] [--bench-long] [--bench-thinking]  Run benchmark + parity suite\n"
            "  --serve [--host 127.0.0.1] [--port 8091]  Run OpenAI HTTP SSE server\n"
            "  --pylon-provider <hex64> --pylon-model-digest <hex64> [--pylon-slug <S>] [--pylon-label <L>]\n"
            "  --pylon-ttl <sec> --pylon-slots <N> --budget-usd-cents <C> --chip-hourly-cents <C>\n"
            "  --prompt <text> [--max-new <N>]  One-shot CLI generation\n"
            "  --synthetic-smoke          Compile/layout smoke without weight files\n"
            "  --synthetic-parity         Compile + run synthetic FP8-EP B=1 vs tree parity test\n",
            argv0);
}

int main(int argc, char **argv) {
    CliConfig cfg;
    const char *home = getenv("HOME");
    cfg.cache_dir = (home && home[0]) ? (std::string(home) + "/.openagents/cache/tpu-xla") : "/tmp/tpu-xla-cache";

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto need = [&](int n) -> bool { return i + n < argc; };
        if (a == "--model-dir" && need(1)) cfg.model_dir = argv[++i];
        else if (a == "--dspark-dir" && need(1)) cfg.dspark_dir = argv[++i];
        else if (a == "--tokenizer" && need(1)) cfg.tokenizer_path = argv[++i];
        else if (a == "--cache-dir" && need(1)) cfg.cache_dir = argv[++i];
        else if (a == "--no-cache") cfg.use_cache = false;
        else if (a == "--mode" && need(1)) {
            std::string m = argv[++i];
            if (m == "multicycle") cfg.mode = MODE_MULTICYCLE;
            else if (m == "dspark") cfg.mode = MODE_DSPARK;
            else if (m == "b1") cfg.mode = MODE_B1;
            else { fprintf(stderr, "unknown --mode: %s\n", m.c_str()); return 2; }
        } else if (a == "--mxfp4-mode" && need(1)) {
            std::string m = argv[++i];
            if (m == "fp8_ep") { cfg.fp8_ep = true; }
            else if (m == "fp4") { cfg.fp8_ep = false; cfg.mxfp4_mode = COAX_TpuMxfp4Mode_fp4; }
            else if (m == "fused") { cfg.fp8_ep = false; cfg.mxfp4_mode = COAX_TpuMxfp4Mode_fused; }
            else if (m == "mosaic") { cfg.fp8_ep = false; cfg.mxfp4_mode = COAX_TpuMxfp4Mode_mosaic; }
            else if (m == "stablehlo") { cfg.fp8_ep = false; cfg.mxfp4_mode = COAX_TpuMxfp4Mode_stablehlo; }
            else { fprintf(stderr, "unknown --mxfp4-mode: %s\n", m.c_str()); return 2; }
        } else if (a == "--tp" && need(1)) cfg.tp_ways = atoi(argv[++i]);
        else if (a == "--dpa-ways" && need(1)) cfg.dpa_ways = std::max(1, std::min(32, atoi(argv[++i])));
        else if (a == "--ep-ways" && need(1)) cfg.ep_ways = atoi(argv[++i]);
        else if ((a == "--max-slots" || a == "--max-batch") && need(1)) {
            cfg.max_slots = std::max(1, std::min(32, atoi(argv[++i])));
        }
        else if (a == "--tree-nodes" && need(1)) cfg.tree_nodes = atoi(argv[++i]);
        else if (a == "--tree-blocks" && need(1)) cfg.tree_blocks = atoi(argv[++i]);
        else if (a == "--markov-shortlist" && need(1)) cfg.markov_shortlist = atoi(argv[++i]);
        else if (a == "--fp8-dspark") {
            fprintf(stderr, "[psionic-ergo-tpu] WARN: --fp8-dspark degrades DSpark avg_accept; omit for clean BF16!\n");
            cfg.fp8_dspark = true;
        }
        else if (a == "--fp8-dense") cfg.fp8_dense = true;
        else if (a == "--scanned-moe") cfg.scanned_moe = true;
        else if (a == "--fuse-moe-ar") cfg.fuse_moe_ar = true;
        else if (a == "--bf16-ar") cfg.bf16_ar = true;
        else if (a == "--no-host-order") cfg.host_order = false;
        else if (a == "--host-order") cfg.host_order = true;
        else if (a == "--bench-b1") cfg.bench_b1 = true;
        else if (a == "--attn-chunk" && need(1)) cfg.attn_chunk = atoi(argv[++i]);
        else if (a == "--n-layers" && need(1)) cfg.n_layers = atoi(argv[++i]);
        else if (a == "--hidden" && need(1)) cfg.hidden = atoi(argv[++i]);
        else if (a == "--q-heads" && need(1)) cfg.q_heads = atoi(argv[++i]);
        else if (a == "--kv-heads" && need(1)) cfg.kv_heads = atoi(argv[++i]);
        else if (a == "--head-dim" && need(1)) cfg.head_dim = atoi(argv[++i]);
        else if (a == "--dense-inter" && need(1)) cfg.dense_inter = atoi(argv[++i]);
        else if (a == "--moe-inter" && need(1)) cfg.moe_inter = atoi(argv[++i]);
        else if (a == "--shared-inter" && need(1)) cfg.shared_inter = atoi(argv[++i]);
        else if (a == "--experts" && need(1)) cfg.experts = atoi(argv[++i]);
        else if (a == "--vocab" && need(1)) cfg.vocab = atoi(argv[++i]);
        else if (a == "--local-window" && need(1)) cfg.local_window = atoi(argv[++i]);
        else if (a == "--max-seq" && need(1)) cfg.max_seq = atoi(argv[++i]);
        else if (a == "--local-kv-cap" && need(1)) cfg.local_kv_cap = atoi(argv[++i]);
        else if (a == "--prefill-chunk" && need(1)) cfg.prefill_chunk = atoi(argv[++i]);
        else if (a == "--ds-layers" && need(1)) cfg.ds_layers = atoi(argv[++i]);
        else if (a == "--ds-inter" && need(1)) cfg.ds_inter = atoi(argv[++i]);
        else if (a == "--ds-markov-rank" && need(1)) cfg.ds_markov_rank = atoi(argv[++i]);
        else if (a == "--stream-cycles" && need(1)) cfg.stream_cycles = atoi(argv[++i]);
        else if (a == "--max-out-tokens" && need(1)) cfg.max_out_tokens = atoi(argv[++i]);
        else if (a == "--mxu-dim" && need(1)) cfg.mxu_dim = atoi(argv[++i]);
        else if (a == "--no-grouped-moe") cfg.grouped_moe = false;
        else if (a == "--skip-admit") cfg.skip_admit = true;
        else if (a == "--num-nodes" && need(1)) cfg.num_nodes = atoi(argv[++i]);
        else if (a == "--node-id" && need(1)) cfg.node_id = atoi(argv[++i]);
        else if (a == "--coord-host" && need(1)) cfg.coord_host = argv[++i];
        else if (a == "--coord-port" && need(1)) cfg.coord_port = atoi(argv[++i]);
        else if (a == "--serve") cfg.do_serve = true;
        else if (a == "--host" && need(1)) cfg.serve_host = argv[++i];
        else if (a == "--allow-host" && need(1)) cfg.allow_host = argv[++i];
        else if (a == "--allow-origin" && need(1)) cfg.allow_origin = argv[++i];
        else if (a == "--port" && need(1)) cfg.serve_port = atoi(argv[++i]);
        else if (a == "--zdr") { cfg.zdr_mode = true; cfg.use_cache = false; }
        else if (a == "--cache-ttl-sec" && need(1)) cfg.cache_ttl_sec = atoi(argv[++i]);
        else if (a == "--encrypt-disk-cache") cfg.encrypt_disk_cache = true;
        else if (a == "--cache-master-key-file" && need(1)) cfg.cache_master_key_file = argv[++i];
        else if (a == "--l3-cache-dir" && need(1)) cfg.l3_cache_dir = argv[++i];
        else if (a == "--l3-max-gib" && need(1)) cfg.l3_max_gib = strtoll(argv[++i], NULL, 10);
        else if (a == "--l3-max-write-gib-per-day" && need(1)) cfg.l3_max_write_gib_day = strtoll(argv[++i], NULL, 10);
        else if (a == "--pylon-provider" && need(1)) cfg.pylon_provider = argv[++i];
        else if (a == "--pylon-slug" && need(1)) cfg.pylon_slug = argv[++i];
        else if (a == "--pylon-label" && need(1)) cfg.pylon_label = argv[++i];
        else if (a == "--pylon-model-digest" && need(1)) cfg.pylon_model_digest = argv[++i];
        else if (a == "--pylon-ttl" && need(1)) cfg.pylon_ttl = atoi(argv[++i]);
        else if (a == "--pylon-slots" && need(1)) cfg.pylon_slots = atoi(argv[++i]);
        else if (a == "--budget-usd-cents" && need(1)) cfg.budget_usd_cents = strtoll(argv[++i], NULL, 10);
        else if (a == "--chip-hourly-cents" && need(1)) cfg.chip_hourly_cents = strtoll(argv[++i], NULL, 10);
        else if (a == "--elapsed-offset-secs" && need(1)) cfg.elapsed_offset_secs = strtoll(argv[++i], NULL, 10);
        else if (a == "--bench") cfg.do_bench = true;
        else if (a == "--parity") cfg.do_parity = true;
        else if (a == "--bench-long") cfg.do_bench_long = true;
        else if (a == "--bench-thinking") cfg.bench_thinking = true;
        else if (a == "--synthetic-smoke") cfg.synthetic_smoke = true;
        else if (a == "--synthetic-parity") { cfg.synthetic_parity = true; cfg.fp8_ep = true; }
        else if (a == "--prompt" && need(1)) cfg.prompt = argv[++i];
        else if (a == "--max-new" && need(1)) cfg.max_new = atoi(argv[++i]);
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else { fprintf(stderr, "unknown argument: %s\n", a.c_str()); print_usage(argv[0]); return 2; }
    }

    if (cfg.model_dir.empty() && !cfg.synthetic_smoke && !cfg.synthetic_parity) {
        print_usage(argv[0]);
        return 2;
    }

    TpuErgoEngine eng;
    memset(&eng.info, 0, sizeof(eng.info));
    memset(&eng.ergo, 0, sizeof(eng.ergo));
    memset(&eng.dspark, 0, sizeof(eng.dspark));
    memset(&eng.ctx_buf_8, 0, sizeof(eng.ctx_buf_8));

    PtStatus st = init_engine(eng, cfg);
    if (st != PT_OK) {
        destroy_engine(eng);
        return 1;
    }

    int rc = 0;
    if (cfg.synthetic_parity) {
        std::vector<int32_t> pids = {2, 7, 13, 19, 23, 29, 31, 37, 41};
        GenResult r_b1, r_mc;
        PtStatus st1 = generate_sequence(eng, pids, 0, 32, MODE_B1, false, 32, nullptr, r_b1);
        if (st1 == PT_OK) st1 = pt_ergo_reset_kv_caches(&eng.ergo);
        if (st1 == PT_OK) st1 = pt_dspark_reset_kv_caches(&eng.dspark);
        if (st1 == PT_OK) st1 = generate_sequence(eng, pids, 0, 32, MODE_MULTICYCLE, false, 32, nullptr, r_mc);
        if (st1 != PT_OK) {
            fprintf(stderr, "synthetic-parity FAILED: %s\n", pt_log());
            rc = 1;
        } else if (cfg.node_id == 0) {
            size_t n = std::min(r_b1.tokens.size(), r_mc.tokens.size());
            size_t match = 0;
            for (size_t i = 0; i < n; i++) {
                if (r_b1.tokens[i] == r_mc.tokens[i]) match++;
                else break;
            }
            printf("psionic-ergo-tpu synthetic-parity %s (%zu/%zu exact match, tree=%d, b1=%.1fms, mc=%.1fms, cyc=%d, avg_acc=%.2f)\n",
                   (match == n && r_b1.tokens.size() == r_mc.tokens.size()) ? "PASS" : "MISMATCH",
                   match, n, eng.cfg.tree_nodes, r_b1.decode_ms, r_mc.decode_ms, r_mc.cycles, r_mc.avg_accept);
            if (match < n) {
                printf("  first_diff pos=%zu mc=%d b1=%d\n", match, r_mc.tokens[match], r_b1.tokens[match]);
                rc = 1;
            }
        }
    } else if (cfg.synthetic_smoke) {
        if (cfg.node_id == 0) {
            printf("psionic-ergo-tpu synthetic-smoke PASS (tp=%d, ep=%d, local=%zu, dspark=%s, mxfp4=%s, tree=%d)\n",
                   eng.cfg.tp_ways, eng.cfg.ep_ways, eng.n_local, eng.has_dspark ? "on" : "off",
                   eng.cfg.fp8_ep ? "fp8_ep" : "mxfp4", eng.cfg.fp8_ep ? eng.cfg.tree_nodes : 8);
        }
    } else if (cfg.do_bench && cfg.do_serve) {
        if (cfg.num_nodes > 1 && cfg.node_id != 0) {
            rc = run_worker_loop(eng);
        } else {
            rc = run_bench_suite(eng, false);
            if (rc == 0) rc = run_http_server(eng);
            else if (cfg.num_nodes > 1) {
                CoordGenCmd exit_cmd;
                memset(&exit_cmd, 0, sizeof(exit_cmd));
                exit_cmd.cmd_type = COORD_CMD_EXIT;
                std::vector<int32_t> empty;
                (void)coord_broadcast_cmd(eng, exit_cmd, empty);
            }
        }
    } else if (cfg.do_serve) {
        rc = run_http_server(eng);
    } else if (cfg.do_bench) {
        if (cfg.num_nodes > 1 && cfg.node_id != 0) rc = run_worker_loop(eng);
        else rc = run_bench_suite(eng, true);
    } else if (!cfg.prompt.empty()) {
        if (cfg.num_nodes > 1 && cfg.node_id != 0) {
            rc = run_worker_loop(eng);
        } else {
            GenResult out;
            rc = run_bench_one(eng, "prompt", cfg.prompt, cfg.max_new, eng.cfg.mode, false, out);
            if (rc == 0 && eng.has_tokenizer) {
                std::string text;
                for (size_t i = 0; i < out.tokens.size(); i++) text += eng.tok.decode_piece(out.tokens[i]);
                printf("%s\n", text.c_str());
            }
            if (cfg.num_nodes > 1) {
                CoordGenCmd exit_cmd;
                memset(&exit_cmd, 0, sizeof(exit_cmd));
                exit_cmd.cmd_type = COORD_CMD_EXIT;
                std::vector<int32_t> empty;
                (void)coord_broadcast_cmd(eng, exit_cmd, empty);
            }
        }
    } else {
        fprintf(stderr, "specify one of --serve, --bench, --prompt <text>, or --synthetic-smoke\n");
        rc = 2;
    }

    destroy_engine(eng);
    return rc;
}
