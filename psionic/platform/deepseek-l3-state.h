/* Firm reason: 5 (shared C++14 Cloud TPU L1<->L3 hybrid state engine & GCS/HTTP remote
   adapter for DeepSeek-V4.1-Flash-1017 and Ergo-1.1T; delegates all FP4/FP8/Indexer
   packing to #authority psionic/lib/deepseek/cache.coax and all block hashing, admission,
   SSD P/E endurance, LRU eviction, and 2-turn pruning to #authority psionic/lib/l3-cache.coax). */
#ifndef PSIONIC_DEEPSEEK_L3_STATE_H
#define PSIONIC_DEEPSEEK_L3_STATE_H

#include "l3-cache.h"
#include "tpu-deepseek-loader.h"
#include "tpu-gcs-peer.h"
#include "tpu-host.h"

#include <math.h>
#ifndef _WIN32
#include <pthread.h>
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <string>
#include <vector>

/* Coax C ABI declarations from #authority psionic/lib/deepseek/cache.coax (safe if tpu-coax.h
   was already included above due to identical COAX_*_DEFINED guards). */
#ifdef __cplusplus
extern "C" {
#ifndef _Bool
#define _Bool bool
#define DS41_L3_UNDEF_BOOL 1
#endif
#endif

#ifndef COAX_coax_v_u8_DEFINED
#define COAX_coax_v_u8_DEFINED
typedef struct { uint8_t *data; int64_t count; } coax_v_u8;
#endif

#ifndef COAX_coax_v_u16_DEFINED
#define COAX_coax_v_u16_DEFINED
typedef struct { uint16_t *data; int64_t count; } coax_v_u16;
#endif

#ifndef COAX_coax_t_DkResult_DEFINED
#define COAX_coax_t_DkResult_DEFINED
typedef struct coax_t_DkResult { uint8_t status; int64_t written; } coax_t_DkResult;
#endif

#ifndef COAX_coax_t_DkScalar_DEFINED
#define COAX_coax_t_DkScalar_DEFINED
typedef struct coax_t_DkScalar { uint8_t status; uint16_t bits; } coax_t_DkScalar;
#endif

#ifndef COAX_coax_t_DkPacked_DEFINED
#define COAX_coax_t_DkPacked_DEFINED
typedef struct coax_t_DkPacked { coax_v_u8 data; coax_v_u8 scales; } coax_t_DkPacked;
#endif

coax_t_DkScalar dk_bf16(float x);
coax_t_DkResult dk_pack(uint8_t kind, int64_t rows, int64_t width, coax_v_u16 x, coax_t_DkPacked out, coax_v_u8 stage, _Bool overlap);
coax_t_DkResult dk_unpack(uint8_t kind, int64_t rows, int64_t width, coax_t_DkPacked x, coax_v_u16 out, coax_v_u16 stage, _Bool overlap);

#ifdef __cplusplus
#ifdef DS41_L3_UNDEF_BOOL
#undef _Bool
#undef DS41_L3_UNDEF_BOOL
#endif
}
#endif

struct PsionicTpuL3RemoteCtx {
    std::string base_uri;
    std::string publish_mirror_dir; /* optional local/NFS/tmpfs mirror root for peer HTTP Range seeding */
    std::string bearer_token;
    int         io_threads = 8;

    static int fetch_cb(void *vctx, const char *rel_path, uint8_t **out_buf, size_t *out_len) {
        if (out_buf) *out_buf = nullptr;
        if (out_len) *out_len = 0;
        PsionicTpuL3RemoteCtx *ctx = (PsionicTpuL3RemoteCtx *)vctx;
        if (!ctx || ctx->base_uri.empty() || !rel_path || !rel_path[0]) return -1;
        std::string full = ctx->base_uri;
        while (!full.empty() && full.back() == '/') full.pop_back();
        full += "/";
        full += rel_path;

        const char *tok = ctx->bearer_token.empty() ? nullptr : ctx->bearer_token.c_str();
        char tok_buf[2048] = {0};
        char err_buf[256]  = {0};
        if (!tok && strncmp(full.c_str(), "gs://", 5) == 0) {
            if (pt_gcs_fetch_access_token(tok_buf, sizeof(tok_buf), err_buf, sizeof(err_buf)) == PT_OK && tok_buf[0]) {
                tok = tok_buf;
            }
        }
        PtStatus st = pt_gcs_fetch_object_alloc(
            full.c_str(), tok, ctx->io_threads > 0 ? ctx->io_threads : 4,
            out_buf, out_len, err_buf, sizeof(err_buf));
        return (st == PT_OK && *out_buf && *out_len > 0) ? 0 : -1;
    }

    static int put_cb(void *vctx, const char *rel_path, const char *local_path) {
        PsionicTpuL3RemoteCtx *ctx = (PsionicTpuL3RemoteCtx *)vctx;
        if (!ctx || ctx->publish_mirror_dir.empty() || !rel_path || !local_path) return 0;
        std::string dst = ctx->publish_mirror_dir;
        while (!dst.empty() && dst.back() == '/') dst.pop_back();
        dst += "/";
        dst += rel_path;
        size_t slash = dst.rfind('/');
        if (slash != std::string::npos && slash > 0) {
            std::string parent = dst.substr(0, slash);
            (void)psionic_mkdir_0700_recursive(parent.c_str());
        }
        FILE *in = fopen(local_path, "rb");
        if (!in) return -1;
        FILE *out = psionic_fopen_0600_write(dst.c_str());
        if (!out) { fclose(in); return -1; }
        uint8_t buf[16384];
        size_t n = 0;
        int ok = 1;
        while ((n = fread(buf, 1, sizeof(buf), in)) > 0) {
            if (fwrite(buf, 1, n, out) != n) { ok = 0; break; }
        }
        fclose(in);
        if (fflush(out) != 0) ok = 0;
        if (fclose(out) != 0) ok = 0;
        return ok ? 0 : -1;
    }

    PsionicL3RemoteOps make_ops() {
        PsionicL3RemoteOps ops;
        ops.ctx = this;
        ops.fetch_alloc = base_uri.empty() ? nullptr : &PsionicTpuL3RemoteCtx::fetch_cb;
        ops.put_file    = publish_mirror_dir.empty() ? nullptr : &PsionicTpuL3RemoteCtx::put_cb;
        return ops;
    }
};

/* Exact DeepSeek-V4.1-Flash-1017 Hybrid State Engine:
   - 40-layer 128-token sliding window (`win_kv` [40, 128, 512] BF16 <-> FP8 528 B/row)
   - [2, 8, 14] 2:1 compressed + [20] 1:1 MLA KV (`comp_kv` [4, max_comp_seq, 512] BF16 <-> FP4 288 B/row)
   - [2, 8, 14, 20] Lightning Indexer keys (`idx_k` [4, max_comp_seq, 128] BF16 <-> FP8-Index 68 B/row)
   - 3-source 2:1 compressor carry (`comp_carry` [3, 2, 512] F32)
   - 4-gram Engram token tail (`eg_history` [3] i32, pad_id = 2)
   - 3-layer DSpark state (`dspark_taps` [3, 5120] BF16 + `dspark_swa_kv` [2, 128, 512] + `dspark_full_kv` [max_seq, 512]) */
struct Ds41L3StateEngine {
    static constexpr int kLayers       = 40;
    static constexpr int kWindow       = 128;
    static constexpr int kHeadDim      = 512;
    static constexpr int kIdxDim       = 128;
    static constexpr int kHidden       = 5120;
    static constexpr int kVocab        = 129280;
    static constexpr int kPadId        = 2;
    static constexpr int kBlkToks      = PSIONIC_L3_BLOCK_TOKENS; /* 2048 */
    static constexpr int kCompBlkRows  = (kBlkToks / 2) * 3 + kBlkToks; /* 5120 rows/block across [2,8,14,20] */

    /* DK_FP8 = 0, DK_FP4 = 1, DK_INDEX = 2 from psionic/lib/deepseek/cache.coax */
    static constexpr uint8_t kDkFp8    = 0;
    static constexpr uint8_t kDkFp4    = 1;
    static constexpr uint8_t kDkIndex  = 2;

    int  max_seq      = 36864;
    int  max_comp_seq = 36864;
    bool enable_dspark = true;
    int  pos          = 0;
    int32_t eg_history[3] = { kPadId, kPadId, kPadId };

    std::vector<uint16_t> win_kv;         /* [40 * 128 * 512] */
    std::vector<uint16_t> comp_kv;        /* [4 * max_comp_seq * 512] */
    std::vector<uint16_t> idx_k;          /* [4 * max_comp_seq * 128] */
    std::vector<float>    comp_carry;     /* [3 * 2 * 512] */
    std::vector<uint16_t> dspark_taps;    /* [3 * 5120] */
    std::vector<uint16_t> dspark_swa_kv;  /* [2 * 128 * 512] */
    std::vector<uint16_t> dspark_full_kv; /* [max_seq * 512] */
    std::vector<int32_t>  live_tokens;

    /* Canonical packed L1 KV representations (matching TPU HBM FP8/FP4/Indexer storage
       so L1 <-> L3 block streaming is zero-copy with zero double-quantization drift!) */
    std::vector<uint8_t>  win_kv_pk;      /* [40 * 128 * 528] */
    std::vector<uint8_t>  comp_kv_pk;     /* [4 * max_comp_seq * 288] */
    std::vector<uint8_t>  idx_k_pk;       /* [4 * max_comp_seq * 68] */
    std::vector<uint8_t>  dspark_swa_pk;  /* [2 * 128 * 528] */
    std::vector<uint8_t>  dspark_full_pk; /* [max_seq * 288] */
    bool                  pk_synced = false;

    /* Scratch buffers reused across per-block callbacks (zero L2 cache pool) */
    std::vector<uint8_t>  blk_scratch;
    std::vector<uint8_t>  dk_stage_u8;
    std::vector<uint16_t> dk_stage_u16;

    void init(int seq_cap, int comp_cap, bool with_dspark) {
        max_seq       = (seq_cap > 0) ? seq_cap : 36864;
        max_comp_seq  = (comp_cap >= max_seq) ? comp_cap : max_seq;
        enable_dspark = with_dspark;
        win_kv.assign((size_t)kLayers * kWindow * kHeadDim, 0);
        comp_kv.assign(4u * (size_t)max_comp_seq * kHeadDim, 0);
        idx_k.assign(4u * (size_t)max_comp_seq * kIdxDim, 0);
        comp_carry.assign(3u * 2u * kHeadDim, 0.0f);
        win_kv_pk.assign((size_t)kLayers * kWindow * 528u, 0);
        comp_kv_pk.assign(4u * (size_t)max_comp_seq * 288u, 0);
        idx_k_pk.assign(4u * (size_t)max_comp_seq * 68u, 0);
        if (enable_dspark) {
            dspark_taps.assign(3u * kHidden, 0);
            dspark_swa_kv.assign(2u * kWindow * kHeadDim, 0);
            dspark_full_kv.assign((size_t)max_seq * kHeadDim, 0);
            dspark_swa_pk.assign(2u * kWindow * 528u, 0);
            dspark_full_pk.assign((size_t)max_seq * 288u, 0);
        } else {
            dspark_taps.clear();
            dspark_swa_kv.clear();
            dspark_full_kv.clear();
            dspark_swa_pk.clear();
            dspark_full_pk.clear();
        }
        live_tokens.clear();
        reset();
    }

    void reset() {
        pos = 0;
        pk_synced = false;
        eg_history[0] = eg_history[1] = eg_history[2] = kPadId;
        std::fill(win_kv.begin(), win_kv.end(), (uint16_t)0);
        std::fill(comp_kv.begin(), comp_kv.end(), (uint16_t)0);
        std::fill(idx_k.begin(), idx_k.end(), (uint16_t)0);
        std::fill(comp_carry.begin(), comp_carry.end(), 0.0f);
        std::fill(win_kv_pk.begin(), win_kv_pk.end(), (uint8_t)0);
        std::fill(comp_kv_pk.begin(), comp_kv_pk.end(), (uint8_t)0);
        std::fill(idx_k_pk.begin(), idx_k_pk.end(), (uint8_t)0);
        std::fill(dspark_taps.begin(), dspark_taps.end(), (uint16_t)0);
        std::fill(dspark_swa_kv.begin(), dspark_swa_kv.end(), (uint16_t)0);
        std::fill(dspark_full_kv.begin(), dspark_full_kv.end(), (uint16_t)0);
        std::fill(dspark_swa_pk.begin(), dspark_swa_pk.end(), (uint8_t)0);
        std::fill(dspark_full_pk.begin(), dspark_full_pk.end(), (uint8_t)0);
        live_tokens.clear();
    }

    uint64_t quant_profile() const {
        return 0x445334314C330000ULL | (enable_dspark ? 1ULL : 0ULL);
    }

    static float bf16_to_f32(uint16_t b) {
        uint32_t u = ((uint32_t)b) << 16;
        float f = 0.0f;
        memcpy(&f, &u, sizeof(f));
        return f;
    }

    static uint16_t f32_to_bf16(float x) {
        return dk_bf16(x).bits;
    }

    bool pack_bf16_matrix(uint8_t kind, int64_t rows, int64_t width, uint16_t *bf16_inout,
                          uint8_t *dst_data, int64_t data_bytes,
                          uint8_t *dst_scales, int64_t scale_bytes,
                          bool canonicalize_in_place) {
        if (rows <= 0) return true;
        size_t need_u8 = (size_t)(data_bytes + scale_bytes);
        if (dk_stage_u8.size() < need_u8) dk_stage_u8.resize(need_u8);
        coax_v_u16 c_in  = { bf16_inout, rows * width };
        coax_t_DkPacked c_pk = { { dst_data, data_bytes }, { dst_scales, scale_bytes } };
        coax_v_u8  c_st  = { dk_stage_u8.data(), (int64_t)need_u8 };
        coax_t_DkResult r = dk_pack(kind, rows, width, c_in, c_pk, c_st, false);
        if (r.status != 0) return false;
        if (canonicalize_in_place) {
            size_t need_u16 = (size_t)(rows * width);
            if (dk_stage_u16.size() < need_u16) dk_stage_u16.resize(need_u16);
            coax_v_u16 c_st16 = { dk_stage_u16.data(), (int64_t)need_u16 };
            coax_t_DkResult ru = dk_unpack(kind, rows, width, c_pk, c_in, c_st16, false);
            if (ru.status != 0) return false;
        }
        return true;
    }

    bool unpack_bf16_matrix(uint8_t kind, int64_t rows, int64_t width,
                            const uint8_t *src_data, int64_t data_bytes,
                            const uint8_t *src_scales, int64_t scale_bytes,
                            uint16_t *bf16_out) {
        if (rows <= 0) return true;
        size_t need_u16 = (size_t)(rows * width);
        if (dk_stage_u16.size() < need_u16) dk_stage_u16.resize(need_u16);
        coax_t_DkPacked c_pk = {
            { (uint8_t *)src_data, data_bytes },
            { (uint8_t *)src_scales, scale_bytes }
        };
        coax_v_u16 c_out  = { bf16_out, rows * width };
        coax_v_u16 c_st16 = { dk_stage_u16.data(), (int64_t)need_u16 };
        coax_t_DkResult r = dk_unpack(kind, rows, width, c_pk, c_out, c_st16, false);
        return (r.status == 0);
    }

    size_t block_packed_bytes() const {
        /* 5,120 rows of FP4 comp_kv (288 B/row = 1,474,560 B)
           + 5,120 rows of Indexer idx_k (68 B/row = 348,160 B)
           + optional 2,048 rows of DSpark full-attn FP4 KV (288 B/row = 589,824 B) */
        size_t b = (size_t)kCompBlkRows * 288u + (size_t)kCompBlkRows * 68u;
        if (enable_dspark) b += (size_t)kBlkToks * 288u;
        return b;
    }

    static int gather_block_cb(void *vctx, int block_idx, PsionicL3ConstSpan *out_spans,
                               size_t max_spans, size_t *out_n_spans, size_t *out_block_bytes) {
        Ds41L3StateEngine *e = (Ds41L3StateEngine *)vctx;
        size_t need_spans = (e && e->enable_dspark) ? 9u : 8u;
        if (!e || block_idx < 0 || max_spans < need_spans) return -1;
        size_t total = 0;
        size_t ns = 0;

        for (int src = 0; src < 4; src++) {
            int rows = (src < 3) ? (kBlkToks / 2) : kBlkToks;
            int row0 = block_idx * rows;
            int64_t db = (int64_t)rows * 256, sb = (int64_t)rows * 32;
            uint8_t *pk_c = &e->comp_kv_pk[((size_t)src * (size_t)e->max_comp_seq + (size_t)row0) * 288u];
            if (!e->pk_synced) {
                uint16_t *ckv = &e->comp_kv[((size_t)src * (size_t)e->max_comp_seq + (size_t)row0) * kHeadDim];
                if (!e->pack_bf16_matrix(kDkFp4, rows, kHeadDim, ckv, pk_c, db, pk_c + (size_t)db, sb, true)) return -1;
            }
            out_spans[ns++] = { pk_c, (size_t)(db + sb) };
            total += (size_t)(db + sb);

            int64_t idb = (int64_t)rows * 64, isb = (int64_t)rows * 4;
            uint8_t *pk_i = &e->idx_k_pk[((size_t)src * (size_t)e->max_comp_seq + (size_t)row0) * 68u];
            if (!e->pk_synced) {
                uint16_t *ik = &e->idx_k[((size_t)src * (size_t)e->max_comp_seq + (size_t)row0) * kIdxDim];
                if (!e->pack_bf16_matrix(kDkIndex, rows, kIdxDim, ik, pk_i, idb, pk_i + (size_t)idb, isb, true)) return -1;
            }
            out_spans[ns++] = { pk_i, (size_t)(idb + isb) };
            total += (size_t)(idb + isb);
        }

        if (e->enable_dspark) {
            int row0 = block_idx * kBlkToks;
            int64_t db = (int64_t)kBlkToks * 256, sb = (int64_t)kBlkToks * 32;
            uint8_t *pk_d = &e->dspark_full_pk[(size_t)row0 * 288u];
            if (!e->pk_synced) {
                uint16_t *dkv = &e->dspark_full_kv[(size_t)row0 * kHeadDim];
                if (!e->pack_bf16_matrix(kDkFp4, kBlkToks, kHeadDim, dkv, pk_d, db, pk_d + (size_t)db, sb, true)) return -1;
            }
            out_spans[ns++] = { pk_d, (size_t)(db + sb) };
            total += (size_t)(db + sb);
        }

        if (total != e->block_packed_bytes()) return -1;
        *out_n_spans     = ns;
        *out_block_bytes = total;
        return 0;
    }

    static int prepare_block_cb(void *vctx, int block_idx, int total_restored_tokens,
                                PsionicL3MutSpan *out_spans, size_t max_spans, size_t *out_n_spans) {
        Ds41L3StateEngine *e = (Ds41L3StateEngine *)vctx;
        size_t need_spans = (e && e->enable_dspark) ? 9u : 8u;
        if (!e || block_idx < 0 || total_restored_tokens > e->max_seq || max_spans < need_spans) return -1;
        if (block_idx == 0) e->reset();
        size_t ns = 0;
        for (int src = 0; src < 4; src++) {
            int rows = (src < 3) ? (kBlkToks / 2) : kBlkToks;
            int row0 = block_idx * rows;
            out_spans[ns++] = {
                &e->comp_kv_pk[((size_t)src * (size_t)e->max_comp_seq + (size_t)row0) * 288u],
                (size_t)rows * 288u
            };
            out_spans[ns++] = {
                &e->idx_k_pk[((size_t)src * (size_t)e->max_comp_seq + (size_t)row0) * 68u],
                (size_t)rows * 68u
            };
        }
        if (e->enable_dspark) {
            int row0 = block_idx * kBlkToks;
            out_spans[ns++] = {
                &e->dspark_full_pk[(size_t)row0 * 288u],
                (size_t)kBlkToks * 288u
            };
        }
        *out_n_spans = ns;
        return 0;
    }

    static bool unpack_matrix_with_stage(uint8_t kind, int64_t rows, int64_t width,
                                         const uint8_t *src_data, int64_t data_bytes,
                                         const uint8_t *src_scales, int64_t scale_bytes,
                                         uint16_t *bf16_out, std::vector<uint16_t> &stage_u16) {
        if (rows <= 0) return true;
        size_t need = (size_t)(rows * width);
        if (stage_u16.size() < need) stage_u16.resize(need);
        coax_t_DkPacked c_pk = {
            { (uint8_t *)src_data, data_bytes },
            { (uint8_t *)src_scales, scale_bytes }
        };
        coax_v_u16 c_out  = { bf16_out, rows * width };
        coax_v_u16 c_st16 = { stage_u16.data(), (int64_t)need };
        return (dk_unpack(kind, rows, width, c_pk, c_out, c_st16, false).status == 0);
    }

    int unpack_single_block(int block_idx, std::vector<uint16_t> &stage_u16) {
        for (int src = 0; src < 4; src++) {
            int rows = (src < 3) ? (kBlkToks / 2) : kBlkToks;
            int row0 = block_idx * rows;
            const uint8_t *pk_c = &comp_kv_pk[((size_t)src * (size_t)max_comp_seq + (size_t)row0) * 288u];
            uint16_t *ckv = &comp_kv[((size_t)src * (size_t)max_comp_seq + (size_t)row0) * kHeadDim];
            int64_t db = (int64_t)rows * 256, sb = (int64_t)rows * 32;
            if (!unpack_matrix_with_stage(kDkFp4, rows, kHeadDim, pk_c, db, pk_c + (size_t)db, sb, ckv, stage_u16)) {
                return -1;
            }
            const uint8_t *pk_i = &idx_k_pk[((size_t)src * (size_t)max_comp_seq + (size_t)row0) * 68u];
            uint16_t *ik = &idx_k[((size_t)src * (size_t)max_comp_seq + (size_t)row0) * kIdxDim];
            int64_t idb = (int64_t)rows * 64, isb = (int64_t)rows * 4;
            if (!unpack_matrix_with_stage(kDkIndex, rows, kIdxDim, pk_i, idb, pk_i + (size_t)idb, isb, ik, stage_u16)) {
                return -1;
            }
        }
        if (enable_dspark) {
            int row0 = block_idx * kBlkToks;
            const uint8_t *pk_d = &dspark_full_pk[(size_t)row0 * 288u];
            uint16_t *dkv = &dspark_full_kv[(size_t)row0 * kHeadDim];
            int64_t db = (int64_t)kBlkToks * 256, sb = (int64_t)kBlkToks * 32;
            if (!unpack_matrix_with_stage(kDkFp4, kBlkToks, kHeadDim, pk_d, db, pk_d + (size_t)db, sb, dkv, stage_u16)) {
                return -1;
            }
        }
        return 0;
    }

    struct UnpackJob {
        Ds41L3StateEngine *eng;
        int n_blocks;
        int tid;
        int n_threads;
        int err;
    };

    static void *unpack_worker_main(void *arg) {
        UnpackJob *j = (UnpackJob *)arg;
        std::vector<uint16_t> stage_u16((size_t)kBlkToks * kHeadDim);
        for (int b = j->tid; b < j->n_blocks; b += j->n_threads) {
            if (j->eng->unpack_single_block(b, stage_u16) != 0) {
                j->err = -1;
                return nullptr;
            }
        }
        const int total_win = kLayers * kWindow;
        for (int r = j->tid; r < total_win; r += j->n_threads) {
            const uint8_t *pkw = &j->eng->win_kv_pk[(size_t)r * 528u];
            if (!unpack_matrix_with_stage(kDkFp8, 1, kHeadDim, pkw, 512, pkw + 512, 16,
                                          &j->eng->win_kv[(size_t)r * kHeadDim], stage_u16)) {
                j->err = -1;
                return nullptr;
            }
        }
        return nullptr;
    }

    int unpack_blocks_and_window_parallel(int n_blocks) {
#ifndef _WIN32
        int nth = (n_blocks >= 8) ? 8 : 4;
        UnpackJob jobs[8];
        pthread_t ths[8];
        for (int t = 0; t < nth; t++) {
            jobs[t] = { this, n_blocks, t, nth, 0 };
            if (t > 0) {
                if (pthread_create(&ths[t], nullptr, &Ds41L3StateEngine::unpack_worker_main, &jobs[t]) != 0) {
                    for (int k = 1; k < t; k++) (void)pthread_join(ths[k], nullptr);
                    nth = 1;
                    break;
                }
            }
        }
        if (nth > 1) {
            (void)unpack_worker_main(&jobs[0]);
            int err = jobs[0].err;
            for (int t = 1; t < nth; t++) {
                (void)pthread_join(ths[t], nullptr);
                if (jobs[t].err != 0) err = -1;
            }
            return err;
        }
#endif
        UnpackJob single = { this, n_blocks, 0, 1, 0 };
        (void)unpack_worker_main(&single);
        return single.err;
    }

    static int finish_block_cb(void *vctx, int block_idx, int total_restored_tokens) {
        (void)vctx;
        (void)block_idx;
        (void)total_restored_tokens;
        return 0;
    }

    struct SidecarHdr {
        char     magic[8];
        uint32_t version;
        int32_t  pos;
        int32_t  n_blocks;
        int32_t  tail_toks;
        int32_t  eg_history[3];
        int32_t  has_dspark;
    };

    static int apply_sidecar_cb(void *vctx, const int32_t *tokens, int n_tokens, int n_blocks,
                                int has_logits, const uint8_t *sbuf, size_t slen) {
        (void)has_logits;
        Ds41L3StateEngine *e = (Ds41L3StateEngine *)vctx;
        if (!e || !tokens || n_tokens <= 0 || n_tokens > e->max_seq || !sbuf || slen < sizeof(SidecarHdr)) {
            return -1;
        }
        if (n_blocks == 0) e->reset();

        SidecarHdr sh;
        memcpy(&sh, sbuf, sizeof(sh));
        int tail_toks = n_tokens - n_blocks * kBlkToks;
        if (memcmp(sh.magic, "DS41L3S1", 8) != 0 || sh.version != 1u ||
            sh.pos != n_tokens || sh.n_blocks != n_blocks || sh.tail_toks != tail_toks ||
            (sh.has_dspark != 0) != e->enable_dspark) {
            return -1;
        }

        size_t cur = sizeof(sh);
        /* 1) 40-layer 128-token FP8 sliding window (`5120 * 528 = 2,703,360` bytes, 528 B/row) */
        const size_t win_total_b = (size_t)(kLayers * kWindow) * 528u;
        if (cur + win_total_b > slen) return -1;
        memcpy(e->win_kv_pk.data(), sbuf + cur, win_total_b);
        if (e->unpack_blocks_and_window_parallel(n_blocks) != 0) return -1;
        cur += win_total_b;

        /* 2) 3-source 2:1 compressor carry (`3 * 2 * 512` f32 = 12,288 bytes) */
        size_t carry_b = e->comp_carry.size() * sizeof(float);
        if (cur + carry_b > slen) return -1;
        memcpy(e->comp_carry.data(), sbuf + cur, carry_b);
        cur += carry_b;

        /* 3) Post-block `< 2,048` tail of [2, 8, 14, 20] comp_kv + idx_k (row-major 288 B/row + 68 B/row) */
        for (int src = 0; src < 4; src++) {
            int blk_r = (src < 3) ? (n_blocks * (kBlkToks / 2)) : (n_blocks * kBlkToks);
            int tot_r = (src < 3) ? (n_tokens / 2) : n_tokens;
            int tr    = tot_r - blk_r;
            if (tr > 0) {
                size_t cb_tot = (size_t)tr * 288u;
                size_t ib_tot = (size_t)tr * 68u;
                if (cur + cb_tot + ib_tot > slen) return -1;
                memcpy(&e->comp_kv_pk[((size_t)src * (size_t)e->max_comp_seq + (size_t)blk_r) * 288u], sbuf + cur, cb_tot);
                for (int r = 0; r < tr; r++) {
                    const uint8_t *pkc = sbuf + cur + (size_t)r * 288u;
                    uint16_t *ckv = &e->comp_kv[((size_t)src * (size_t)e->max_comp_seq + (size_t)(blk_r + r)) * kHeadDim];
                    if (!e->unpack_bf16_matrix(kDkFp4, 1, kHeadDim, pkc, 256, pkc + 256, 32, ckv)) return -1;
                }
                cur += cb_tot;
                memcpy(&e->idx_k_pk[((size_t)src * (size_t)e->max_comp_seq + (size_t)blk_r) * 68u], sbuf + cur, ib_tot);
                for (int r = 0; r < tr; r++) {
                    const uint8_t *pki = sbuf + cur + (size_t)r * 68u;
                    uint16_t *ik = &e->idx_k[((size_t)src * (size_t)e->max_comp_seq + (size_t)(blk_r + r)) * kIdxDim];
                    if (!e->unpack_bf16_matrix(kDkIndex, 1, kIdxDim, pki, 64, pki + 64, 4, ik)) return -1;
                }
                cur += ib_tot;
            }
        }

        /* 4) Optional DSpark taps + 2 SWA-128 windows + <2,048 full-attn tail */
        if (e->enable_dspark) {
            size_t taps_b = e->dspark_taps.size() * sizeof(uint16_t);
            size_t swa_tot = (size_t)(2 * kWindow) * 528u;
            if (cur + taps_b + swa_tot > slen) return -1;
            memcpy(e->dspark_taps.data(), sbuf + cur, taps_b);
            cur += taps_b;
            memcpy(e->dspark_swa_pk.data(), sbuf + cur, swa_tot);
            for (size_t ridx = 0; ridx < (size_t)(2 * kWindow); ridx++) {
                const uint8_t *pks = &e->dspark_swa_pk[ridx * 528u];
                if (!e->unpack_bf16_matrix(kDkFp8, 1, kHeadDim, pks, 512, pks + 512, 16, &e->dspark_swa_kv[ridx * kHeadDim])) {
                    return -1;
                }
            }
            cur += swa_tot;
            if (tail_toks > 0) {
                size_t ftot = (size_t)tail_toks * 288u;
                if (cur + ftot > slen) return -1;
                size_t base_r = (size_t)(n_blocks * kBlkToks);
                memcpy(&e->dspark_full_pk[base_r * 288u], sbuf + cur, ftot);
                for (int r = 0; r < tail_toks; r++) {
                    const uint8_t *pkd = sbuf + cur + (size_t)r * 288u;
                    if (!e->unpack_bf16_matrix(kDkFp4, 1, kHeadDim, pkd, 256, pkd + 256, 32,
                                               &e->dspark_full_kv[(base_r + (size_t)r) * kHeadDim])) {
                        return -1;
                    }
                }
                cur += ftot;
            }
        }
        if (cur != slen) return -1;

        e->pos = n_tokens;
        e->pk_synced = true;
        memcpy(e->eg_history, sh.eg_history, sizeof(e->eg_history));
        e->live_tokens.assign(tokens, tokens + n_tokens);
        return 0;
    }

    int commit_l3(PsionicL3Store *store, const uint8_t model_sha32[32], uint64_t salt_id,
                  const uint8_t enc_key32[32], int cache_prompt, int prev_ckpt_tokens,
                  int is_sys_prefix, int64_t io_now_epoch_sec = 0) {
        if (!store || !model_sha32) return PSIONIC_L3_REFUSE_SHAPE;
        if (!cache_prompt || pos <= 0 || (int)live_tokens.size() < pos) {
            return psionic_l3_commit(store, model_sha32, quant_profile(), salt_id, enc_key32,
                                     cache_prompt, live_tokens.empty() ? nullptr : live_tokens.data(),
                                     pos, prev_ckpt_tokens, is_sys_prefix, 0, io_now_epoch_sec,
                                     nullptr, nullptr, nullptr, 0);
        }

        const int n_blocks  = pos / kBlkToks;
        const int tail_toks = pos - n_blocks * kBlkToks;
        SidecarHdr sh;
        memset(&sh, 0, sizeof(sh));
        memcpy(sh.magic, "DS41L3S1", 8);
        sh.version    = 1u;
        sh.pos        = pos;
        sh.n_blocks   = n_blocks;
        sh.tail_toks  = tail_toks;
        memcpy(sh.eg_history, eg_history, sizeof(eg_history));
        sh.has_dspark = enable_dspark ? 1 : 0;

        /* Pack compact boundary sidecar with #authority dk_pack (canonicalizing in-memory L1 grid) */
        size_t sid_cap = sizeof(sh) + (size_t)(kLayers * kWindow) * 528u + comp_carry.size() * sizeof(float);
        for (int src = 0; src < 4; src++) {
            int blk_r = (src < 3) ? (n_blocks * (kBlkToks / 2)) : (n_blocks * kBlkToks);
            int tot_r = (src < 3) ? (pos / 2) : pos;
            if (tot_r > blk_r) sid_cap += (size_t)(tot_r - blk_r) * (288u + 68u);
        }
        if (enable_dspark) {
            sid_cap += dspark_taps.size() * sizeof(uint16_t) + (size_t)(2 * kWindow) * 528u +
                       (size_t)tail_toks * 288u;
        }
        std::vector<uint8_t> sbuf(sid_cap, 0);
        size_t cur = 0;
        memcpy(sbuf.data(), &sh, sizeof(sh));
        cur += sizeof(sh);

        const size_t win_total_b = (size_t)(kLayers * kWindow) * 528u;
        if (!pk_synced) {
            for (size_t ridx = 0; ridx < (size_t)(kLayers * kWindow); ridx++) {
                uint8_t *pkw = &win_kv_pk[ridx * 528u];
                if (!pack_bf16_matrix(kDkFp8, 1, kHeadDim, &win_kv[ridx * kHeadDim], pkw, 512, pkw + 512, 16, true)) {
                    return PSIONIC_L3_ERR_IO;
                }
            }
        }
        memcpy(sbuf.data() + cur, win_kv_pk.data(), win_total_b);
        cur += win_total_b;

        size_t carry_b = comp_carry.size() * sizeof(float);
        memcpy(sbuf.data() + cur, comp_carry.data(), carry_b);
        cur += carry_b;

        for (int src = 0; src < 4; src++) {
            int blk_r = (src < 3) ? (n_blocks * (kBlkToks / 2)) : (n_blocks * kBlkToks);
            int tot_r = (src < 3) ? (pos / 2) : pos;
            int tr    = tot_r - blk_r;
            if (tr > 0) {
                if (!pk_synced) {
                    for (int r = 0; r < tr; r++) {
                        size_t ridx = (size_t)src * (size_t)max_comp_seq + (size_t)(blk_r + r);
                        uint8_t *pkc = &comp_kv_pk[ridx * 288u];
                        uint8_t *pki = &idx_k_pk[ridx * 68u];
                        if (!pack_bf16_matrix(kDkFp4, 1, kHeadDim, &comp_kv[ridx * kHeadDim], pkc, 256, pkc + 256, 32, true)) return PSIONIC_L3_ERR_IO;
                        if (!pack_bf16_matrix(kDkIndex, 1, kIdxDim, &idx_k[ridx * kIdxDim], pki, 64, pki + 64, 4, true)) return PSIONIC_L3_ERR_IO;
                    }
                }
                size_t cb_tot = (size_t)tr * 288u, ib_tot = (size_t)tr * 68u;
                memcpy(sbuf.data() + cur, &comp_kv_pk[((size_t)src * (size_t)max_comp_seq + (size_t)blk_r) * 288u], cb_tot);
                cur += cb_tot;
                memcpy(sbuf.data() + cur, &idx_k_pk[((size_t)src * (size_t)max_comp_seq + (size_t)blk_r) * 68u], ib_tot);
                cur += ib_tot;
            }
        }

        if (enable_dspark) {
            size_t taps_b = dspark_taps.size() * sizeof(uint16_t);
            memcpy(sbuf.data() + cur, dspark_taps.data(), taps_b);
            cur += taps_b;
            size_t swa_tot = (size_t)(2 * kWindow) * 528u;
            if (!pk_synced) {
                for (size_t ridx = 0; ridx < (size_t)(2 * kWindow); ridx++) {
                    uint8_t *pks = &dspark_swa_pk[ridx * 528u];
                    if (!pack_bf16_matrix(kDkFp8, 1, kHeadDim, &dspark_swa_kv[ridx * kHeadDim], pks, 512, pks + 512, 16, true)) {
                        return PSIONIC_L3_ERR_IO;
                    }
                }
            }
            memcpy(sbuf.data() + cur, dspark_swa_pk.data(), swa_tot);
            cur += swa_tot;
            if (tail_toks > 0) {
                size_t base_r = (size_t)(n_blocks * kBlkToks);
                if (!pk_synced) {
                    for (int r = 0; r < tail_toks; r++) {
                        uint8_t *pkd = &dspark_full_pk[(base_r + (size_t)r) * 288u];
                        if (!pack_bf16_matrix(kDkFp4, 1, kHeadDim, &dspark_full_kv[(base_r + (size_t)r) * kHeadDim],
                                              pkd, 256, pkd + 256, 32, true)) return PSIONIC_L3_ERR_IO;
                    }
                }
                size_t ftot = (size_t)tail_toks * 288u;
                memcpy(sbuf.data() + cur, &dspark_full_pk[base_r * 288u], ftot);
                cur += ftot;
            }
        }

        PsionicL3ConstSpan ssp = { sbuf.data(), cur };
        return psionic_l3_commit(store, model_sha32, quant_profile(), salt_id, enc_key32,
                                 cache_prompt, live_tokens.data(), pos, prev_ckpt_tokens,
                                 is_sys_prefix, 0, io_now_epoch_sec,
                                 &Ds41L3StateEngine::gather_block_cb, this, &ssp, 1);
    }

    int restore_l3(PsionicL3Store *store, const uint8_t model_sha32[32], uint64_t salt_id,
                   const uint8_t enc_key32[32], int cache_prompt,
                   const int32_t *req_tokens, int req_n_tokens,
                   int *out_restored_tokens, int64_t io_now_epoch_sec = 0) {
        return psionic_l3_restore(store, model_sha32, quant_profile(), salt_id, enc_key32,
                                  cache_prompt, req_tokens, req_n_tokens, io_now_epoch_sec,
                                  &Ds41L3StateEngine::prepare_block_cb,
                                  &Ds41L3StateEngine::finish_block_cb,
                                  &Ds41L3StateEngine::apply_sidecar_cb,
                                  this, out_restored_tokens);
    }

    /* Synchronize PJRT TPU HBM slots[3..6] (`win_kv`, `comp_kv`, `idx_k`, `comp_carry`) <-> host state */
    PtStatus download_from_pjrt(const PtDeepseekTpuWeights &w, const std::vector<int32_t> &toks, int cur_pos) {
        if (!w.slots[PT_DS41_ARG_WIN_KV].dev || w.num_local_devs == 0) return PT_ARGUMENT;
        if (cur_pos > max_seq || w.max_comp_seq > max_comp_seq) {
            init((int)std::max<int64_t>(cur_pos, w.max_seq), (int)w.max_comp_seq, false);
        }
        PtStatus st = pt_download_buffer(w.slots[PT_DS41_ARG_WIN_KV].dev[0], win_kv.data(), win_kv.size() * sizeof(uint16_t));
        if (st != PT_OK) return st;

        std::vector<uint16_t> tmp_comp((size_t)(4 * w.max_comp_seq * kHeadDim));
        st = pt_download_buffer(w.slots[PT_DS41_ARG_COMP_KV].dev[0], tmp_comp.data(), tmp_comp.size() * sizeof(uint16_t));
        if (st != PT_OK) return st;
        for (int src = 0; src < 4; src++) {
            memcpy(&comp_kv[(size_t)src * (size_t)max_comp_seq * kHeadDim],
                   &tmp_comp[(size_t)src * (size_t)w.max_comp_seq * kHeadDim],
                   (size_t)w.max_comp_seq * kHeadDim * sizeof(uint16_t));
        }

        std::vector<uint16_t> tmp_idx((size_t)(4 * w.max_comp_seq * kIdxDim));
        st = pt_download_buffer(w.slots[PT_DS41_ARG_IDX_K].dev[0], tmp_idx.data(), tmp_idx.size() * sizeof(uint16_t));
        if (st != PT_OK) return st;
        for (int src = 0; src < 4; src++) {
            memcpy(&idx_k[(size_t)src * (size_t)max_comp_seq * kIdxDim],
                   &tmp_idx[(size_t)src * (size_t)w.max_comp_seq * kIdxDim],
                   (size_t)w.max_comp_seq * kIdxDim * sizeof(uint16_t));
        }

        st = pt_download_buffer(w.slots[PT_DS41_ARG_COMP_CARRY].dev[0], comp_carry.data(), comp_carry.size() * sizeof(float));
        if (st != PT_OK) return st;

        pos = cur_pos;
        pk_synced = false;
        live_tokens.assign(toks.begin(), toks.begin() + cur_pos);
        eg_history[0] = (cur_pos >= 3) ? toks[(size_t)(cur_pos - 3)] : kPadId;
        eg_history[1] = (cur_pos >= 2) ? toks[(size_t)(cur_pos - 2)] : kPadId;
        eg_history[2] = (cur_pos >= 1) ? toks[(size_t)(cur_pos - 1)] : kPadId;
        return PT_OK;
    }

    PtStatus upload_to_pjrt(PtDeepseekTpuWeights &w) const {
        if (w.num_local_devs == 0) return PT_ARGUMENT;
        int64_t d_win[4]   = { kLayers, 1, kWindow, kHeadDim };
        int64_t d_comp[4]  = { 4, 1, w.max_comp_seq, kHeadDim };
        int64_t d_idx[4]   = { 4, 1, w.max_comp_seq, kIdxDim };
        int64_t d_carry[4] = { 3, 1, 2, kHeadDim };

        std::vector<uint16_t> tmp_comp((size_t)(4 * w.max_comp_seq * kHeadDim), 0);
        std::vector<uint16_t> tmp_idx((size_t)(4 * w.max_comp_seq * kIdxDim), 0);
        int64_t copy_rows = std::min<int64_t>(w.max_comp_seq, max_comp_seq);
        for (int src = 0; src < 4; src++) {
            memcpy(&tmp_comp[(size_t)src * (size_t)w.max_comp_seq * kHeadDim],
                   &comp_kv[(size_t)src * (size_t)max_comp_seq * kHeadDim],
                   (size_t)copy_rows * kHeadDim * sizeof(uint16_t));
            memcpy(&tmp_idx[(size_t)src * (size_t)w.max_comp_seq * kIdxDim],
                   &idx_k[(size_t)src * (size_t)max_comp_seq * kIdxDim],
                   (size_t)copy_rows * kIdxDim * sizeof(uint16_t));
        }

        (void)pt_replicated_destroy(&w.slots[PT_DS41_ARG_WIN_KV]);
        (void)pt_replicated_destroy(&w.slots[PT_DS41_ARG_COMP_KV]);
        (void)pt_replicated_destroy(&w.slots[PT_DS41_ARG_IDX_K]);
        (void)pt_replicated_destroy(&w.slots[PT_DS41_ARG_COMP_CARRY]);

        PtStatus st = pt_upload_replicated_with_layout(
            w.num_local_devs, win_kv.data(), PJRT_Buffer_Type_BF16, d_win, 4,
            w.kv_layouts[0].valid ? &w.kv_layouts[0] : nullptr, &w.slots[PT_DS41_ARG_WIN_KV]);
        if (st != PT_OK) return st;
        st = pt_upload_replicated_with_layout(
            w.num_local_devs, tmp_comp.data(), PJRT_Buffer_Type_BF16, d_comp, 4,
            w.kv_layouts[1].valid ? &w.kv_layouts[1] : nullptr, &w.slots[PT_DS41_ARG_COMP_KV]);
        if (st != PT_OK) return st;
        st = pt_upload_replicated_with_layout(
            w.num_local_devs, tmp_idx.data(), PJRT_Buffer_Type_BF16, d_idx, 4,
            w.kv_layouts[2].valid ? &w.kv_layouts[2] : nullptr, &w.slots[PT_DS41_ARG_IDX_K]);
        if (st != PT_OK) return st;
        return pt_upload_replicated_with_layout(
            w.num_local_devs, comp_carry.data(), PJRT_Buffer_Type_F32, d_carry, 4,
            w.kv_layouts[3].valid ? &w.kv_layouts[3] : nullptr, &w.slots[PT_DS41_ARG_COMP_CARRY]);
    }

    /* Deterministic host reference MLA + 128-window + 2:1 compressor + 4-gram EgHistory + DSpark
       step engine for bit-exact 32K+ (`32,768`+ tokens) L3 round-trip verification under ASan/UBSan. */
    void step_host_reference_tokens(const int32_t *toks, int n_toks, float *out_logits_vocab) {
        for (int i = 0; i < n_toks; i++) {
            int32_t tok = toks[i];
            int p = pos;
            uint32_t eg4 = ((uint32_t)eg_history[0] * 2654435761u) ^
                           ((uint32_t)eg_history[1] * 2246822519u) ^
                           ((uint32_t)eg_history[2] * 3266489917u) ^
                           ((uint32_t)tok * 668265263u);

            int win_slot = p % kWindow;
            for (int l = 0; l < kLayers; l++) {
                uint16_t *wrow = &win_kv[((size_t)l * kWindow + (size_t)win_slot) * kHeadDim];
                uint32_t seed = eg4 ^ ((uint32_t)l * 0x9E3779B9u) ^ (uint32_t)p;
                for (int d = 0; d < kHeadDim; d++) {
                    uint32_t h = seed ^ ((uint32_t)d * 747796405u);
                    h ^= h >> 16;
                    float val = ((float)((int32_t)(h & 1023u) - 512)) * (1.0f / 256.0f);
                    wrow[d] = f32_to_bf16(val);
                }
            }

            /* Update [2, 8, 14] 2:1 compressor carry & compressed KV/Indexer rows */
            const int src_layers[4] = { 2, 8, 14, 20 };
            for (int src = 0; src < 3; src++) {
                int sl = src_layers[src];
                const uint16_t *wrow = &win_kv[((size_t)sl * kWindow + (size_t)win_slot) * kHeadDim];
                float *carry = &comp_carry[((size_t)src * 2u + (size_t)(p & 1)) * kHeadDim];
                for (int d = 0; d < kHeadDim; d++) carry[d] = bf16_to_f32(wrow[d]);
                if ((p & 1) == 1) {
                    int crow = p / 2;
                    const float *c0 = &comp_carry[(size_t)src * 2u * kHeadDim];
                    const float *c1 = &comp_carry[((size_t)src * 2u + 1u) * kHeadDim];
                    uint16_t *ckv = &comp_kv[((size_t)src * (size_t)max_comp_seq + (size_t)crow) * kHeadDim];
                    uint16_t *ik  = &idx_k[((size_t)src * (size_t)max_comp_seq + (size_t)crow) * kIdxDim];
                    for (int d = 0; d < kHeadDim; d++) {
                        ckv[d] = f32_to_bf16(0.5f * (c0[d] + c1[d]));
                    }
                    for (int d = 0; d < kIdxDim; d++) {
                        float s = 0.25f * (c0[d * 4] + c1[d * 4 + 1] + c0[d * 4 + 2] + c1[d * 4 + 3]);
                        ik[d] = f32_to_bf16(s);
                    }
                }
            }

            /* Source 3 (layer 20): 1:1 full resolution MLA KV + Indexer key */
            {
                const uint16_t *w20 = &win_kv[((size_t)20 * kWindow + (size_t)win_slot) * kHeadDim];
                uint16_t *ckv = &comp_kv[((size_t)3 * (size_t)max_comp_seq + (size_t)p) * kHeadDim];
                uint16_t *ik  = &idx_k[((size_t)3 * (size_t)max_comp_seq + (size_t)p) * kIdxDim];
                memcpy(ckv, w20, (size_t)kHeadDim * sizeof(uint16_t));
                for (int d = 0; d < kIdxDim; d++) {
                    ik[d] = w20[d * 4];
                }
            }

            if (enable_dspark) {
                for (size_t t = 0; t < dspark_taps.size(); t++) {
                    uint32_t th = eg4 ^ ((uint32_t)t * 1597334677u);
                    dspark_taps[t] = f32_to_bf16(((float)((int32_t)(th & 511u) - 256)) * (1.0f / 256.0f));
                }
                for (int sl = 0; sl < 2; sl++) {
                    uint16_t *dsw = &dspark_swa_kv[((size_t)sl * kWindow + (size_t)win_slot) * kHeadDim];
                    memcpy(dsw, &win_kv[((size_t)(37 + sl) * kWindow + (size_t)win_slot) * kHeadDim],
                           (size_t)kHeadDim * sizeof(uint16_t));
                }
                memcpy(&dspark_full_kv[(size_t)p * kHeadDim],
                       &win_kv[((size_t)39 * kWindow + (size_t)win_slot) * kHeadDim],
                       (size_t)kHeadDim * sizeof(uint16_t));
            }

            eg_history[0] = eg_history[1];
            eg_history[1] = eg_history[2];
            eg_history[2] = tok;
            live_tokens.push_back(tok);
            pos = p + 1;

            /* Canonicalize newly completed 2,048-token block onto the exact TPU FP4/Indexer grid ONCE */
            if ((pos % kBlkToks) == 0) {
                int bi = (pos / kBlkToks) - 1;
                for (int src = 0; src < 4; src++) {
                    int rows = (src < 3) ? (kBlkToks / 2) : kBlkToks;
                    int row0 = bi * rows;
                    int64_t db = (int64_t)rows * 256, sb = (int64_t)rows * 32;
                    uint16_t *ckv = &comp_kv[((size_t)src * (size_t)max_comp_seq + (size_t)row0) * kHeadDim];
                    uint8_t  *pkc = &comp_kv_pk[((size_t)src * (size_t)max_comp_seq + (size_t)row0) * 288u];
                    (void)pack_bf16_matrix(kDkFp4, rows, kHeadDim, ckv, pkc, db, pkc + (size_t)db, sb, true);

                    int64_t idb = (int64_t)rows * 64, isb = (int64_t)rows * 4;
                    uint16_t *ik  = &idx_k[((size_t)src * (size_t)max_comp_seq + (size_t)row0) * kIdxDim];
                    uint8_t  *pki = &idx_k_pk[((size_t)src * (size_t)max_comp_seq + (size_t)row0) * 68u];
                    (void)pack_bf16_matrix(kDkIndex, rows, kIdxDim, ik, pki, idb, pki + (size_t)idb, isb, true);
                }
                if (enable_dspark) {
                    int row0 = bi * kBlkToks;
                    int64_t db = (int64_t)kBlkToks * 256, sb = (int64_t)kBlkToks * 32;
                    uint16_t *dkv = &dspark_full_kv[(size_t)row0 * kHeadDim];
                    uint8_t  *pkd = &dspark_full_pk[(size_t)row0 * 288u];
                    (void)pack_bf16_matrix(kDkFp4, kBlkToks, kHeadDim, dkv, pkd, db, pkd + (size_t)db, sb, true);
                }
            }
        }

        /* Canonicalize active 128-window & <2,048 post-block tail onto exact TPU FP8/FP4/Index grids ONCE */
        if (n_toks > 0 && pos > 0) {
            int start_p = pos - n_toks;
            /* Only quantize window slots touched during `[start_p ..< pos)` so untouched slots aren't double-packed! */
            int touched_win = (n_toks >= kWindow) ? kWindow : n_toks;
            for (int l = 0; l < kLayers; l++) {
                for (int w = 0; w < touched_win; w++) {
                    int slot = (start_p + w) % kWindow;
                    size_t ridx = (size_t)l * kWindow + (size_t)slot;
                    uint8_t *pkw = &win_kv_pk[ridx * 528u];
                    (void)pack_bf16_matrix(kDkFp8, 1, kHeadDim, &win_kv[ridx * kHeadDim], pkw, 512, pkw + 512, 16, true);
                }
            }
            int n_blocks = pos / kBlkToks;
            int tail_toks = pos - n_blocks * kBlkToks;
            if (tail_toks > 0) {
                int tail_base_p = std::max(n_blocks * kBlkToks, start_p);
                for (int src = 0; src < 4; src++) {
                    int r0 = (src < 3) ? (tail_base_p / 2) : tail_base_p;
                    int r1 = (src < 3) ? (pos / 2) : pos;
                    for (int r = r0; r < r1; r++) {
                        size_t ridx = (size_t)src * (size_t)max_comp_seq + (size_t)r;
                        uint8_t *pkc = &comp_kv_pk[ridx * 288u];
                        uint8_t *pki = &idx_k_pk[ridx * 68u];
                        (void)pack_bf16_matrix(kDkFp4, 1, kHeadDim, &comp_kv[ridx * kHeadDim], pkc, 256, pkc + 256, 32, true);
                        (void)pack_bf16_matrix(kDkIndex, 1, kIdxDim, &idx_k[ridx * kIdxDim], pki, 64, pki + 64, 4, true);
                    }
                }
                if (enable_dspark && pos > tail_base_p) {
                    for (int r = tail_base_p; r < pos; r++) {
                        uint8_t *pkd = &dspark_full_pk[(size_t)r * 288u];
                        (void)pack_bf16_matrix(kDkFp4, 1, kHeadDim, &dspark_full_kv[(size_t)r * kHeadDim], pkd, 256, pkd + 256, 32, true);
                    }
                }
            }
            if (enable_dspark) {
                for (int sl = 0; sl < 2; sl++) {
                    for (int w = 0; w < touched_win; w++) {
                        int slot = (start_p + w) % kWindow;
                        size_t ridx = (size_t)sl * kWindow + (size_t)slot;
                        uint8_t *pks = &dspark_swa_pk[ridx * 528u];
                        (void)pack_bf16_matrix(kDkFp8, 1, kHeadDim, &dspark_swa_kv[ridx * kHeadDim], pks, 512, pks + 512, 16, true);
                    }
                }
            }
            pk_synced = true;
        }

        if (!out_logits_vocab) return;

        float summary[64];
        memset(summary, 0, sizeof(summary));

        /* Attend across full MLA compressed history [0..pos) using Indexer keys + FP4 KV */
        for (int src = 0; src < 4; src++) {
            int nrows = (src < 3) ? (pos / 2) : pos;
            int stride = (nrows > 512) ? (nrows / 512) : 1;
            for (int r = 0; r < nrows; r += stride) {
                const uint16_t *ik  = &idx_k[((size_t)src * (size_t)max_comp_seq + (size_t)r) * kIdxDim];
                const uint16_t *ckv = &comp_kv[((size_t)src * (size_t)max_comp_seq + (size_t)r) * kHeadDim];
                float gate = bf16_to_f32(ik[r & 127]) * 0.125f + 1.0f;
                for (int c = 0; c < 16; c++) {
                    summary[src * 16 + c] += gate * bf16_to_f32(ckv[(size_t)(c * 31 + (r & 15)) & 511u]);
                }
            }
        }
        /* Fold 40-layer 128-window FP8 KV + 3-source comp_carry + 4-gram EgHistory + DSpark */
        int win_n = (pos < kWindow) ? pos : kWindow;
        for (int l = 0; l < kLayers; l++) {
            for (int w = 0; w < win_n; w++) {
                int slot = (pos - 1 - w) % kWindow;
                const uint16_t *wr = &win_kv[((size_t)l * kWindow + (size_t)slot) * kHeadDim];
                summary[(l + w) & 63] += 0.05f * bf16_to_f32(wr[(l * 13 + w * 7) & 511]);
            }
        }
        for (size_t i = 0; i < comp_carry.size(); i += 16) {
            summary[(i / 16) & 63] += 0.1f * comp_carry[i];
        }
        summary[0] += 0.001f * (float)eg_history[0];
        summary[1] += 0.001f * (float)eg_history[1];
        summary[2] += 0.001f * (float)eg_history[2];
        if (enable_dspark && pos > 0) {
            summary[3] += 0.05f * bf16_to_f32(dspark_taps[pos % dspark_taps.size()]);
            int dstride = (pos > 256) ? (pos / 256) : 1;
            for (int r = 0; r < pos; r += dstride) {
                summary[4 + (r & 15)] += 0.02f * bf16_to_f32(dspark_full_kv[(size_t)r * kHeadDim + (size_t)(r & 511)]);
            }
        }

        for (int v = 0; v < kVocab; v++) {
            float a = summary[v & 63];
            float b = summary[(v >> 6) & 63];
            float c = summary[(v >> 12) & 63];
            float w1 = ((float)(((v * 1103515245u + 12345u) >> 16) & 255u) - 128.0f) * (1.0f / 256.0f);
            float w2 = ((float)(((v * 2654435761u + 7u) >> 16) & 255u) - 128.0f) * (1.0f / 256.0f);
            out_logits_vocab[v] = a * w1 + b * w2 + 0.25f * c;
        }
    }
};

#endif /* PSIONIC_DEEPSEEK_L3_STATE_H */
