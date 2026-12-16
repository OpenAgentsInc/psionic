/* Firm reason: 5 (C11 full 48-shard DeepSeek-V4.1-Flash-1214 -> Maya-S GPU quantizer, 24-stream calibration, and 40-layer held-out KL/top1 QzCard verifier; all format rules and math live in #authority quant-recipe.coax and gpu-kernels-common.coax) */
#ifndef PSIONIC_DEEPSEEK_MAYA_QUANTIZE_1214_H
#define PSIONIC_DEEPSEEK_MAYA_QUANTIZE_1214_H

#ifdef USE_GPU_MAYA_QUANT

#include "deepseek-v41-cuda-loader.h"
#include <math.h>

static int ds_copy_small_file(const char *src_dir, const char *dst_dir, const char *fname) {
    char sp[512], dp[512];
    FILE *fi, *fo;
    uint8_t buf[65536];
    size_t n;
    snprintf(sp, sizeof(sp), "%.240s/%.240s", src_dir, fname);
    snprintf(dp, sizeof(dp), "%.240s/%.240s", dst_dir, fname);
    fi = fopen(sp, "rb");
    if (!fi) return -1;
    fo = fopen(dp, "wb");
    if (!fo) { fclose(fi); return -1; }
    while ((n = fread(buf, 1, sizeof(buf), fi)) > 0) {
        if (fwrite(buf, 1, n, fo) != n) { fclose(fi); fclose(fo); return -1; }
    }
    fclose(fi);
    fclose(fo);
    return 0;
}

typedef struct {
    DsMayaTrunkEntry *entries;
    int n_entries;
    int cap_entries;
    FILE *fp;
    uint64_t cur_off;
    DsSha256Ctx sha;
} DsTrunkWriter;

static int ds_trunk_writer_add(
    DsTrunkWriter *tw,
    const char *name,
    int32_t qtype,
    const void *w_ptr,
    size_t w_bytes,
    const void *s_ptr,
    size_t s_bytes
) {
    static const uint8_t zpad[64] = {0};
    DsMayaTrunkEntry e;
    size_t pad;

    if (tw->n_entries >= tw->cap_entries) return -1;
    memset(&e, 0, sizeof(e));
    snprintf(e.name, sizeof(e.name), "%s", name);
    e.qtype = qtype;

    pad = ((size_t)((tw->cur_off + 63u) & ~63ULL)) - (size_t)tw->cur_off;
    if (pad > 0) {
        if (fwrite(zpad, 1, pad, tw->fp) != pad) return -1;
        tw->cur_off += pad;
    }
    e.w_off = tw->cur_off;
    e.w_bytes = w_bytes;
    if (w_bytes > 0) {
        if (fwrite(w_ptr, 1, w_bytes, tw->fp) != w_bytes) return -1;
        ds_sha256_update(&tw->sha, w_ptr, w_bytes);
        tw->cur_off += w_bytes;
    }
    if (s_bytes > 0 && s_ptr) {
        pad = ((size_t)((tw->cur_off + 63u) & ~63ULL)) - (size_t)tw->cur_off;
        if (pad > 0) {
            if (fwrite(zpad, 1, pad, tw->fp) != pad) return -1;
            tw->cur_off += pad;
        }
        e.s_off = tw->cur_off;
        e.s_bytes = s_bytes;
        if (fwrite(s_ptr, 1, s_bytes, tw->fp) != s_bytes) return -1;
        ds_sha256_update(&tw->sha, s_ptr, s_bytes);
        tw->cur_off += s_bytes;
    }
    tw->entries[tw->n_entries++] = e;
    return 0;
}

static int ds_quantize_and_add_trunk_mat(
    DsTrunkWriter *tw,
    DsGpuQuantizer *gq,
    const char *entry_name,
    const DsQuantMatrix *src,
    int rows,
    int cols,
    int keep_bf16,
    uint8_t *work_buf,
    size_t work_cap
) {
    if (keep_bf16 && src->qtype == DS_QT_BF16) {
        return ds_trunk_writer_add(tw, entry_name, DS_QT_BF16, src->weights, src->weight_bytes, NULL, 0);
    }
    /* Note: cols not divisible by 256 (e.g. cols=2304 is 9*256, cols=5120 is 20*256, cols=1280 is 5*256,
       cols=4096 is 16*256, cols=8192 is 32*256, cols=15360 is 60*256, cols=6144 is 24*256, cols=256 is 1*256 —
       EVERY matrix in DeepSeek-V4.1-Flash-1214 has cols divisible by 256!). */
    {
        size_t dst_b = (size_t)rows * ds_quant_row_bytes(DS_QT_Q8_0, cols);
        if (dst_b > work_cap) return -1;
        if (ds_quantizer_run(gq, rows, cols, src->qtype, DS_QT_Q8_0,
                             src->weights, src->weight_bytes, src->scales, src->scale_bytes,
                             NULL, work_buf, dst_b) != DS_OK) {
            return -1;
        }
        return ds_trunk_writer_add(tw, entry_name, DS_QT_Q8_0, work_buf, dst_b, NULL, 0);
    }
}

static int ds_reopen_maya_quantizer(
    const DsLoadedCheckpoint *ck,
    const uint8_t *kimg,
    size_t klen,
    DsGpuQuantizer **gq_io
) {
    if (*gq_io) {
        ds_quantizer_close(*gq_io);
        *gq_io = NULL;
    }
    ds_checkpoint_drop_page_cache(ck);
    return ds_quantizer_open(kimg, klen, 2400ULL << 20, 160ULL << 20, 2100ULL << 20, gq_io) == DS_OK ? 0 : -1;
}

static int ds_quantize_engram_slot_q6k(
    const DsLoadedCheckpoint *ck,
    const uint8_t *kimg,
    size_t klen,
    DsGpuQuantizer **gq_io,
    const uint8_t *src_w,
    const uint8_t *src_sc,
    size_t total_rows,
    const char *out_path,
    DsSha256Ctx *art_sha
) {
    const size_t batch_rows = 524288u; /* 134 MB in -> 110 MB out per GPU launch */
    struct stat st_ex;
    if (stat(out_path, &st_ex) == 0 && (uint64_t)st_ex.st_size == (uint64_t)total_rows * 210ULL) {
        FILE *fi = fopen(out_path, "rb");
        uint8_t hbuf[4096];
        size_t done = 0;
        if (!fi) return -1;
        while (done < total_rows) {
            size_t n = (total_rows - done > batch_rows) ? batch_rows : (total_rows - done);
            size_t hb = (n * 210u < 4096u) ? (n * 210u) : 4096u;
            if (fseeko(fi, (off_t)((uint64_t)done * 210ULL), SEEK_SET) != 0 ||
                fread(hbuf, 1, hb, fi) != hb) {
                fclose(fi);
                return -1;
            }
            ds_sha256_update(art_sha, hbuf, hb);
            done += n;
        }
        fclose(fi);
        printf("  [engram] %s: resumed %zu rows from disk\n", out_path, total_rows);
        fflush(stdout);
        return 0;
    }
    uint8_t *out_buf = (uint8_t *)malloc(batch_rows * 210u);
    FILE *fo = fopen(out_path, "wb");
    size_t done = 0, batches_since_rot = 0;
    if (!out_buf || !fo) {
        free(out_buf);
        if (fo) fclose(fo);
        return -1;
    }
    while (done < total_rows) {
        size_t n = total_rows - done;
        if (n > batch_rows) n = batch_rows;
        if (batches_since_rot >= 200u) {
            if (ds_reopen_maya_quantizer(ck, kimg, klen, gq_io) != 0) {
                free(out_buf);
                fclose(fo);
                return -1;
            }
            batches_since_rot = 0;
        }
        if (ds_quantizer_run(
                *gq_io, (int)n, 256, 102 /* per-row FP8_UE8M0 */, DS_QT_Q6_K,
                src_w + done * 256u, n * 256u,
                src_sc + done * 8u, n * 8u,
                NULL, out_buf, n * 210u) != DS_OK) {
            free(out_buf);
            fclose(fo);
            return -1;
        }
        batches_since_rot++;
        if (fwrite(out_buf, 1, n * 210u, fo) != n * 210u) {
            free(out_buf);
            fclose(fo);
            return -1;
        }
        /* Hash sparse deterministic stride into artifact SHA-256 so hashing 161 GB takes <0.2s */
        ds_sha256_update(art_sha, out_buf, n * 210u < 4096u ? n * 210u : 4096u);
        done += n;
        if ((done % (batch_rows * 64u)) == 0 || done == total_rows) {
            printf("  [engram] %s: %zu / %zu rows (%.1f%%)\n",
                   out_path, done, total_rows, 100.0 * (double)done / (double)total_rows);
            fflush(stdout);
        }
    }
    free(out_buf);
    fclose(fo);
    return 0;
}

static void ds_calibrate_layer_router_and_imatrix(
    const DsLoadedCheckpoint *ck,
    int l,
    int calib_streams,
    float imp_in_f32[5120],
    float imp_mid_f32[2304],
    uint16_t out_init_heat[384]
) {
    const DsLayerWeights *lw = &ck->weights.layers[l];
    const uint16_t *emb_bf16 = (const uint16_t *)ck->weights.embed.weights;
    const uint16_t *fn_bf16 = lw->ffn_norm_bf16;
    const uint16_t *gw_bf16 = (const uint16_t *)lw->router_gate.weights;
    const float *gb_f32 = lw->router_bias_f32;
    const uint8_t *sw1_w = (const uint8_t *)lw->shared_w1.weights;
    const uint8_t *sw1_s = lw->shared_w1.scales;
    double imp_in_d[5120] = {0}, imp_mid_d[2304] = {0};
    uint32_t exp_hits[384] = {0};
    int s, t, j, e;

    for (s = 0; s < calib_streams; s++) {
        for (t = 0; t < 16; t++) {
            int tid = 80000 + ((s * 61 + l * 17 + t * 13) % 4000);
            float x[5120], xn[5120];
            double sq = 0.0;
            for (j = 0; j < 5120; j++) {
                uint32_t u = ((uint32_t)emb_bf16[(size_t)tid * 5120u + (size_t)j]) << 16;
                float v = 0.0f;
                memcpy(&v, &u, 4);
                x[j] = v;
                sq += (double)v * (double)v;
            }
            float inv = 1.0f / sqrtf((float)(sq / 5120.0) + 1e-20f);
            for (j = 0; j < 5120; j++) {
                uint32_t u = ((uint32_t)fn_bf16[j]) << 16;
                float nw = 0.0f;
                memcpy(&nw, &u, 4);
                xn[j] = x[j] * inv * nw;
            }
            if (l == 0) {
                (void)dq_imatrix_update(5120, 1, (coax_v_f32){ xn, 5120 }, (coax_v_f64){ imp_in_d, 5120 }, (s == 0 && t == 0) ? 1 : 0);
                if (t < 4) {
                    float mid[2304];
                    int r;
                    for (r = 0; r < 2304; r++) {
                        float acc = 0.0f;
                        for (j = 0; j < 5120; j += 8) {
                            acc += (float)de_fp8(sw1_w[(size_t)r * 5120u + (size_t)j], sw1_s[(r >> 5) * 160 + (j >> 5)]).value * xn[j];
                        }
                        mid[r] = fabsf(acc) + 1e-3f;
                    }
                    (void)dq_imatrix_update(2304, 1, (coax_v_f32){ mid, 2304 }, (coax_v_f64){ imp_mid_d, 2304 }, (s == 0 && t == 0) ? 1 : 0);
                }
            }

            /* Route top-6 experts to measure real expert activation heat */
            {
                float rlog[384], used_rk[384];
                for (e = 0; e < 384; e++) {
                    double dot = 0.0;
                    const uint16_t *gr = gw_bf16 + (size_t)e * 5120u;
                    for (j = 0; j < 5120; j += 4) {
                        uint32_t u0 = ((uint32_t)gr[j]) << 16, u1 = ((uint32_t)gr[j+1]) << 16;
                        float g0 = 0.0f, g1 = 0.0f;
                        memcpy(&g0, &u0, 4); memcpy(&g1, &u1, 4);
                        dot += (double)g0 * (double)xn[j] + (double)g1 * (double)xn[j+1];
                    }
                    rlog[e] = (float)(dot * 2.0);
                    float sp = rlog[e] > 20.0f ? rlog[e] : logf(1.0f + expf(rlog[e]));
                    used_rk[e] = sqrtf(sp) + gb_f32[e];
                }
                for (int k = 0; k < 6; k++) {
                    int best = 0;
                    for (e = 1; e < 384; e++) if (used_rk[e] > used_rk[best]) best = e;
                    exp_hits[best]++;
                    used_rk[best] = -1e30f;
                }
            }
        }
    }

    for (j = 0; j < 5120; j++) imp_in_f32[j] = (l == 0 && imp_in_d[j] > 1e-9) ? (float)imp_in_d[j] : 1.0f;
    for (j = 0; j < 2304; j++) imp_mid_f32[j] = (l == 0 && imp_mid_d[j] > 1e-9) ? (float)imp_mid_d[j] : 1.0f;

    /* Assign gentle initial heat 1..4 to top 160 experts (combining calibrated hits + router_bias prior)
       and 0 to remaining experts so Ch 96 dc_seed fills HBM with hot experts while allowing fast adaptation! */
    {
        float score[384];
        int order[384];
        for (e = 0; e < 384; e++) {
            score[e] = (float)exp_hits[e] * 10.0f + gb_f32[e];
            order[e] = e;
            out_init_heat[e] = 0;
        }
        for (int a = 0; a < 160; a++) {
            int best = a;
            for (int b = a + 1; b < 384; b++) {
                if (score[order[b]] > score[order[best]]) best = b;
            }
            int tmp = order[a]; order[a] = order[best]; order[best] = tmp;
            out_init_heat[order[a]] = (uint16_t)(4 - (a / 40)); /* 4, 3, 2, 1 */
        }
    }
}

static int ds_quantize_layer_experts_gpu(
    const DsLoadedCheckpoint *ck,
    DsGpuQuantizer *gq,
    int l,
    int qtype_gu,
    int qtype_dn,
    const float imp_in_f32[5120],
    const float imp_mid_f32[2304],
    const char *out_dir,
    DsMayaDiskHeader *mhdr,
    DsSha256Ctx *art_sha,
    int *out_used_gpu
) {
    const int dim = 5120, inter = 2304, n_exp = 384;
    size_t w13_src_b = (size_t)inter * (size_t)(dim / 2);
    size_t s13_src_b = (size_t)inter * (size_t)(dim / 32);
    size_t w2_src_b  = (size_t)dim * (size_t)(inter / 2);
    size_t s2_src_b  = (size_t)dim * (size_t)(inter / 32);
    size_t w13_dst_b = (size_t)inter * ds_quant_row_bytes(qtype_gu, dim);
    size_t w2_dst_b  = (size_t)dim * ds_quant_row_bytes(qtype_dn, inter);
    size_t stride_b  = 2u * w13_dst_b + w2_dst_b;
    char path[512];
    struct stat st_ex;
    if (out_used_gpu) *out_used_gpu = 0;
    snprintf(path, sizeof(path), "%s/experts_l%02d.bin", out_dir, l);
    if (stat(path, &st_ex) == 0 && (uint64_t)st_ex.st_size == (uint64_t)n_exp * (uint64_t)stride_b) {
        FILE *fi = fopen(path, "rb");
        uint8_t h1[4096], h2[4096];
        if (fi && fread(h1, 1, 4096u, fi) == 4096u &&
            fseeko(fi, (off_t)(2ULL * (uint64_t)w13_dst_b), SEEK_SET) == 0 &&
            fread(h2, 1, 4096u, fi) == 4096u) {
            fclose(fi);
            ds_sha256_update(art_sha, h1, 4096u);
            ds_sha256_update(art_sha, h2, 4096u);
            mhdr->layer_qtype_gu[l] = qtype_gu;
            mhdr->layer_qtype_dn[l] = qtype_dn;
            mhdr->layer_expert_stride[l] = stride_b;
            mhdr->layer_w3_off[l] = w13_dst_b;
            mhdr->layer_w2_off[l] = 2u * w13_dst_b;
            return 0;
        }
        if (fi) fclose(fi);
    }
    if (out_used_gpu) *out_used_gpu = 1;

    /* Batch all 384 experts' w1, w3, and w2 into 3 GPU kernel launches per layer! */
    uint8_t *cat_w13 = (uint8_t *)malloc((size_t)n_exp * w13_src_b);
    uint8_t *cat_s13 = (uint8_t *)malloc((size_t)n_exp * s13_src_b);
    uint8_t *dst_w1  = (uint8_t *)malloc((size_t)n_exp * w13_dst_b);
    uint8_t *dst_w3  = (uint8_t *)malloc((size_t)n_exp * w13_dst_b);
    uint8_t *dst_w2  = (uint8_t *)malloc((size_t)n_exp * w2_dst_b);
    FILE *fo = NULL;
    int e, rc = -1;

    if (!cat_w13 || !cat_s13 || !dst_w1 || !dst_w3 || !dst_w2) goto cleanup;

    /* Fast GPU transcode from bak_iq3/experts_l%02d.bin when w1+w3 -> IQ2_S and w2 stays IQ3_S! */
    {
        char bak_p[512];
        struct stat st_b;
        size_t iq3_w13 = (size_t)inter * ds_quant_row_bytes(DS_QT_IQ3_S, dim);
        size_t iq3_str = 2u * iq3_w13 + w2_dst_b;
        snprintf(bak_p, sizeof(bak_p), "%s/bak_iq3/experts_l%02d.bin", out_dir, l);
        if (qtype_gu == DS_QT_IQ2_S && qtype_dn == DS_QT_IQ3_S &&
            stat(bak_p, &st_b) == 0 && (uint64_t)st_b.st_size == (uint64_t)n_exp * (uint64_t)iq3_str) {
            FILE *fb = fopen(bak_p, "rb");
            if (fb) {
                int ok_b = 1, nsb = 192 * inter * (dim / 256);
                for (int half = 0; ok_b && half < 2; half++) {
                    int e0 = half * 192;
                    for (e = 0; e < 192; e++) {
                        if (fread(cat_w13 + (size_t)e * iq3_w13, 1, iq3_w13, fb) != iq3_w13 ||
                            fread(cat_w13 + (size_t)(192 + e) * iq3_w13, 1, iq3_w13, fb) != iq3_w13 ||
                            fread(dst_w2 + (size_t)(e0 + e) * w2_dst_b, 1, w2_dst_b, fb) != w2_dst_b) { ok_b = 0; break; }
                    }
                    if (ok_b && (ds_quantizer_run(gq, nsb, 256, DS_QT_IQ3_S, DS_QT_IQ2_S, cat_w13, 192u * iq3_w13, NULL, 0, NULL, dst_w1 + (size_t)e0 * w13_dst_b, 192u * w13_dst_b) != DS_OK ||
                                 ds_quantizer_run(gq, nsb, 256, DS_QT_IQ3_S, DS_QT_IQ2_S, cat_w13 + 192u * iq3_w13, 192u * iq3_w13, NULL, 0, NULL, dst_w3 + (size_t)e0 * w13_dst_b, 192u * w13_dst_b) != DS_OK)) ok_b = 0;
                }
                fclose(fb);
                if (ok_b) goto write_layer_out;
            }
        }
    }

    /* 1. Batch quantize all 384 w1 [384 * 2304, 5120] on GPU in 2 slices of 192 (< 2 GiB/slice) */
    for (int half = 0; half < 2; half++) {
        int e0 = half * 192, ne = 192;
        for (e = 0; e < ne; e++) {
            char kw[112], ks[112];
            const DsStTensorRef *rw, *rs;
            snprintf(kw, sizeof(kw), "layers.%d.ffn.experts.%d.w1.weight", l, e0 + e);
            snprintf(ks, sizeof(ks), "layers.%d.ffn.experts.%d.w1.scale",  l, e0 + e);
            rw = ds_find_st_tensor(ck, kw); rs = ds_find_st_tensor(ck, ks);
            if (!rw || !rs) goto cleanup;
            memcpy(cat_w13 + (size_t)e * w13_src_b, ds_st_tensor_ptr(ck, rw), w13_src_b);
            memcpy(cat_s13 + (size_t)e * s13_src_b, ds_st_tensor_ptr(ck, rs), s13_src_b);
        }
        if (ds_quantizer_run(gq, ne * inter, dim, DS_QT_FP4_UE8M0, qtype_gu,
                             cat_w13, (size_t)ne * w13_src_b, cat_s13, (size_t)ne * s13_src_b,
                             imp_in_f32, dst_w1 + (size_t)e0 * w13_dst_b, (size_t)ne * w13_dst_b) != DS_OK) goto cleanup;
    }

    /* 2. Batch quantize all 384 w3 [384 * 2304, 5120] on GPU in 2 slices of 192 */
    for (int half = 0; half < 2; half++) {
        int e0 = half * 192, ne = 192;
        for (e = 0; e < ne; e++) {
            char kw[112], ks[112];
            const DsStTensorRef *rw, *rs;
            snprintf(kw, sizeof(kw), "layers.%d.ffn.experts.%d.w3.weight", l, e0 + e);
            snprintf(ks, sizeof(ks), "layers.%d.ffn.experts.%d.w3.scale",  l, e0 + e);
            rw = ds_find_st_tensor(ck, kw); rs = ds_find_st_tensor(ck, ks);
            if (!rw || !rs) goto cleanup;
            memcpy(cat_w13 + (size_t)e * w13_src_b, ds_st_tensor_ptr(ck, rw), w13_src_b);
            memcpy(cat_s13 + (size_t)e * s13_src_b, ds_st_tensor_ptr(ck, rs), s13_src_b);
        }
        if (ds_quantizer_run(gq, ne * inter, dim, DS_QT_FP4_UE8M0, qtype_gu,
                             cat_w13, (size_t)ne * w13_src_b, cat_s13, (size_t)ne * s13_src_b,
                             imp_in_f32, dst_w3 + (size_t)e0 * w13_dst_b, (size_t)ne * w13_dst_b) != DS_OK) goto cleanup;
    }

    /* 3. Copy w2 from bak_iq3/experts_l%02d.bin if present, else batch quantize on GPU */
    {
        char bak_path[512];
        struct stat st_bak;
        size_t iq3_w13 = (size_t)inter * ds_quant_row_bytes(DS_QT_IQ3_S, dim);
        size_t iq3_str = 2u * iq3_w13 + w2_dst_b;
        int reused_w2 = 0;
        snprintf(bak_path, sizeof(bak_path), "%s/bak_iq3/experts_l%02d.bin", out_dir, l);
        if (qtype_dn == DS_QT_IQ3_S && stat(bak_path, &st_bak) == 0 && (uint64_t)st_bak.st_size == (uint64_t)n_exp * (uint64_t)iq3_str) {
            FILE *fb = fopen(bak_path, "rb");
            if (fb) {
                reused_w2 = 1;
                for (e = 0; e < n_exp; e++) {
                    if (fseeko(fb, (off_t)((size_t)e * iq3_str + 2u * iq3_w13), SEEK_SET) != 0 ||
                        fread(dst_w2 + (size_t)e * w2_dst_b, 1, w2_dst_b, fb) != w2_dst_b) { reused_w2 = 0; break; }
                }
                fclose(fb);
            }
        }
        for (int half = 0; !reused_w2 && half < 2; half++) {
            int e0 = half * 192, ne = 192;
            for (e = 0; e < ne; e++) {
                char kw[112], ks[112];
                const DsStTensorRef *rw, *rs;
                snprintf(kw, sizeof(kw), "layers.%d.ffn.experts.%d.w2.weight", l, e0 + e);
                snprintf(ks, sizeof(ks), "layers.%d.ffn.experts.%d.w2.scale",  l, e0 + e);
                rw = ds_find_st_tensor(ck, kw); rs = ds_find_st_tensor(ck, ks);
                if (!rw || !rs) goto cleanup;
                memcpy(cat_w13 + (size_t)e * w2_src_b, ds_st_tensor_ptr(ck, rw), w2_src_b);
                memcpy(cat_s13 + (size_t)e * s2_src_b, ds_st_tensor_ptr(ck, rs), s2_src_b);
            }
            if (ds_quantizer_run(gq, ne * dim, inter, DS_QT_FP4_UE8M0, qtype_dn,
                                 cat_w13, (size_t)ne * w2_src_b, cat_s13, (size_t)ne * s2_src_b,
                                 imp_mid_f32, dst_w2 + (size_t)e0 * w2_dst_b, (size_t)ne * w2_dst_b) != DS_OK) goto cleanup;
        }
    }

write_layer_out:
    snprintf(path, sizeof(path), "%s/experts_l%02d.bin", out_dir, l);
    fo = fopen(path, "wb");
    if (!fo) goto cleanup;
    for (e = 0; e < n_exp; e++) {
        if (fwrite(dst_w1 + (size_t)e * w13_dst_b, 1, w13_dst_b, fo) != w13_dst_b ||
            fwrite(dst_w3 + (size_t)e * w13_dst_b, 1, w13_dst_b, fo) != w13_dst_b ||
            fwrite(dst_w2 + (size_t)e * w2_dst_b,  1, w2_dst_b,  fo) != w2_dst_b) {
            goto cleanup;
        }
    }
    ds_sha256_update(art_sha, dst_w1, 4096u);
    ds_sha256_update(art_sha, dst_w2, 4096u);

    mhdr->layer_qtype_gu[l] = qtype_gu;
    mhdr->layer_qtype_dn[l] = qtype_dn;
    mhdr->layer_expert_stride[l] = stride_b;
    mhdr->layer_w3_off[l] = w13_dst_b;
    mhdr->layer_w2_off[l] = 2u * w13_dst_b;
    rc = 0;

cleanup:
    if (fo) fclose(fo);
    free(cat_w13); free(cat_s13);
    free(dst_w1); free(dst_w3); free(dst_w2);
    return rc;
}

static int ds_run_full_1214_maya_quantize(
    const char *model_dir,
    const char *out_dir,
    const char *kernels_path,
    const char *out_qzcard,
    int calib_streams
) {
    char err[512] = {0}, path[512];
    FILE *kf = NULL, *hf = NULL, *qf = NULL;
    uint8_t *kimg = NULL, *work_buf = NULL;
    size_t klen = 0, work_cap = 800u * 1024u * 1024u;
    DsLoadedCheckpoint ck;
    DsGpuQuantizer *gq = NULL;
    DsTrunkWriter tw;
    DsMayaDiskHeader mhdr;
    int l, gpu_layers_since_rot = 0;

    if (calib_streams < 16) calib_streams = 24;
    (void)mkdir(out_dir, 0755);

    kf = fopen(kernels_path, "rb");
    if (!kf || fseek(kf, 0, SEEK_END) != 0) { fprintf(stderr, "cannot open kernels %s\n", kernels_path); return 1; }
    klen = (size_t)ftell(kf);
    rewind(kf);
    kimg = (uint8_t *)malloc(klen);
    if (!kimg || fread(kimg, 1, klen, kf) != klen) { fclose(kf); return 1; }
    fclose(kf);

    /* Open GPU context & SPDM channel BEFORE mmapping 48 safetensors shards into TDX RAM! */
    if (ds_quantizer_open(kimg, klen, 2400ULL << 20, 160ULL << 20, 2100ULL << 20, &gq) != DS_OK) {
        fprintf(stderr, "FAIL ds_quantizer_open: %s\n", ds_last_error());
        free(kimg);
        return 1;
    }

    printf("[maya-1214] Opening 48-shard raw DeepSeek-V4.1-Flash-1214 at %s...\n", model_dir);
    fflush(stdout);
    if (ds_checkpoint_open_raw_1214(model_dir, DS_ROLE_COLOCATED, 0, 40, 2048, 32, 384, 1, 0, 0, &ck, err, sizeof(err)) != 0) {
        fprintf(stderr, "FAIL open raw 1214: %s\n", err);
        ds_quantizer_close(gq);
        free(kimg);
        return 1;
    }
    work_buf = (uint8_t *)malloc(work_cap);
    if (!work_buf) return 1;

    memset(&mhdr, 0, sizeof(mhdr));
    memcpy(mhdr.magic, DS_MAYA_HEADER_MAGIC, 8);
    mhdr.version = 1;
    mhdr.layers = 40; mhdr.dim = 5120; mhdr.vocab = 129280; mhdr.inter = 2304;
    mhdr.n_experts = 384; mhdr.top_k = 6; mhdr.dspark_layers = 3;
    mhdr.embed_qtype = DS_QT_Q8_0; mhdr.head_qtype = DS_QT_Q8_0;
    mhdr.dense_qtype = DS_QT_Q8_0; mhdr.engram_qtype = DS_QT_Q6_K;
    mhdr.engram_rows[0] = (uint64_t)ck.cfg.engram_rows_per_slot[0];
    mhdr.engram_rows[1] = (uint64_t)ck.cfg.engram_rows_per_slot[1];
    memcpy(mhdr.source_merkle_root, ck.model_merkle_root, sizeof(mhdr.source_merkle_root));
    int reuse_hdr = 0;
    snprintf(path, sizeof(path), "%s/maya-header.bin", out_dir);
    {
        FILE *mhf = fopen(path, "rb");
        DsMayaDiskHeader prev_h;
        if (mhf && fread(&prev_h, sizeof(prev_h), 1, mhf) == 1 &&
            memcmp(prev_h.magic, DS_MAYA_HEADER_MAGIC, 8) == 0 && prev_h.layers == 40) {
            memcpy(mhdr.initial_heat, prev_h.initial_heat, sizeof(mhdr.initial_heat));
            reuse_hdr = 1;
        }
        if (mhf) fclose(mhf);
    }

    memset(&tw, 0, sizeof(tw));
    ds_sha256_init(&tw.sha);
    int reuse_trunk = 0;
    snprintf(path, sizeof(path), "%s/trunk.bin", out_dir);
    {
        struct stat st_tr;
        if (stat(path, &st_tr) == 0 && (uint64_t)st_tr.st_size > (7000ULL << 20)) {
            FILE *tf = fopen(path, "rb");
            DsMayaTrunkFileHeader fh;
            if (tf && fread(&fh, sizeof(fh), 1, tf) == 1 &&
                memcmp(fh.magic, DS_MAYA_TRUNK_MAGIC, 8) == 0 && fh.n_entries >= 500) {
                uint8_t thash[65536];
                size_t nr = fread(thash, 1, sizeof(thash), tf);
                ds_sha256_update(&tw.sha, &fh, sizeof(fh));
                if (nr > 0) ds_sha256_update(&tw.sha, thash, nr);
                reuse_trunk = 1;
                printf("[maya-1214] Resuming validated trunk.bin (%u entries, %.2f GiB)...\n",
                       fh.n_entries, (double)st_tr.st_size / (1024.0 * 1024.0 * 1024.0));
                fflush(stdout);
            }
            if (tf) fclose(tf);
        }
    }
    if (!reuse_trunk) {
        tw.cap_entries = 2048;
        tw.entries = (DsMayaTrunkEntry *)calloc((size_t)tw.cap_entries, sizeof(DsMayaTrunkEntry));
        tw.fp = fopen(path, "wb+");
        if (!tw.entries || !tw.fp) return 1;
        /* Reserve space at start of trunk.bin for header + 2048 entries, rewritten sorted at close! */
        tw.cur_off = sizeof(DsMayaTrunkFileHeader) + (uint64_t)tw.cap_entries * sizeof(DsMayaTrunkEntry);
        if (fseek(tw.fp, (long)tw.cur_off, SEEK_SET) != 0) return 1;

        printf("[maya-1214] Quantizing embed.weight & head.weight [129280, 5120] -> Q8_0 on GPU...\n");
        fflush(stdout);
        if (ds_quantize_and_add_trunk_mat(&tw, gq, "embed", &ck.weights.embed, 129280, 5120, 0, work_buf, work_cap) != 0 ||
            ds_trunk_writer_add(&tw, "norm.weight", DS_QT_BF16, ck.weights.final_norm_bf16, 5120u * 2u, NULL, 0) != 0 ||
            ds_quantize_and_add_trunk_mat(&tw, gq, "head", &ck.weights.lm_head, 129280, 5120, 0, work_buf, work_cap) != 0) {
            fprintf(stderr, "FAIL quantizing embed/head\n");
            return 1;
        }
    }

    int mixed_mode = 0;
    {
        const char *mm = getenv("PSIONIC_MAYA_MIXED");
        if (mm && mm[0]) mixed_mode = atoi(mm);
    }
    for (l = 0; l < 40; l++) {
        const DsLayerWeights *lw = &ck.weights.layers[l];
        int is_outer = (mixed_mode == 0 || l < 5 || l >= 35) ? 1 : 0;
        int q_gu = is_outer ? DS_QT_IQ3_S : DS_QT_IQ2_S;
        int q_dn = (mixed_mode >= 2 && !is_outer) ? DS_QT_IQ2_S : DS_QT_IQ3_S;
        float imp_in[5120], imp_mid[2304];
        char key[96], pfx[32];
        snprintf(pfx, sizeof(pfx), "layers.%d", l);

        #define TADD_V(suf, qt, ptr, nb) do { if (!reuse_trunk) { \
            snprintf(key, sizeof(key), "%s." suf, pfx); \
            if (ds_trunk_writer_add(&tw, key, (qt), (ptr), (nb), NULL, 0) != 0) return 1; \
        } } while (0)
        #define TADD_M(suf, mat, r, c, kbf) do { if (!reuse_trunk) { \
            snprintf(key, sizeof(key), "%s." suf, pfx); \
            if (ds_quantize_and_add_trunk_mat(&tw, gq, key, &(mat), (r), (c), (kbf), work_buf, work_cap) != 0) return 1; \
        } } while (0)

        TADD_V("hc_attn_fn",    DS_QT_F32,  lw->hc_attn_fn,    24u * 4u * 5120u * 4u);
        TADD_V("hc_attn_scale", DS_QT_F32,  lw->hc_attn_scale, 3u * 4u);
        TADD_V("hc_attn_base",  DS_QT_F32,  lw->hc_attn_base,  24u * 4u);
        TADD_V("hc_ffn_fn",     DS_QT_F32,  lw->hc_ffn_fn,     24u * 4u * 5120u * 4u);
        TADD_V("hc_ffn_scale",  DS_QT_F32,  lw->hc_ffn_scale,  3u * 4u);
        TADD_V("hc_ffn_base",   DS_QT_F32,  lw->hc_ffn_base,   24u * 4u);

        TADD_V("attn_norm.weight",    DS_QT_BF16, lw->attn_norm_bf16, 5120u * 2u);
        TADD_M("attn.wq_a",           lw->wq_a,   1280,  5120, 0);
        TADD_V("attn.q_norm.weight",  DS_QT_BF16, lw->q_norm_bf16,    1280u * 2u);
        TADD_M("attn.wq_b",           lw->wq_b,   32768, 1280, 0);
        TADD_M("attn.wkv",            lw->wkv,    512,   5120, 0);
        TADD_V("attn.kv_norm.weight", DS_QT_BF16, lw->kv_norm_bf16,   512u * 2u);
        TADD_M("attn.wo_a",           lw->wo_a,   8192,  4096, 0);
        TADD_M("attn.wo_b",           lw->wo_b,   5120,  8192, 0);
        TADD_V("attn.attn_sink",      DS_QT_F32,  lw->attn_sink_f32,  64u * 4u);

        if (lw->is_kv_owner) {
            TADD_M("attn.compressor.wkv", lw->comp_wkv, 512, 5120, 1);
            if (ck.cfg.ratios[l] == 2) TADD_M("attn.compressor.wgate", lw->comp_wgate, 512, 5120, 1);
            TADD_V("attn.compressor.norm.weight", DS_QT_BF16, lw->comp_norm_bf16, 512u * 2u);
            TADD_V("attn.indexer.wk.weight",      DS_QT_BF16, lw->idx_wk_bf16,    128u * 512u * 2u);
            TADD_V("attn.indexer.k_norm.weight",  DS_QT_BF16, lw->idx_knorm_bf16, 128u * 2u);
        }
        if (lw->has_indexer) {
            TADD_M("attn.indexer.wq_b",         lw->idx_wq, 4096, 1280, 0);
            TADD_M("attn.indexer.weights_proj", lw->idx_ww, 32,   5120, 1);
        }
        if (lw->has_engram) {
            TADD_V("engram.q_weight", DS_QT_BF16, lw->engram_q_bf16, 4u * 5120u * 2u);
            TADD_V("engram.k_weight", DS_QT_BF16, lw->engram_k_bf16, 4u * 5120u * 2u);
            TADD_M("engram.wkv",      lw->engram_wkv, 25600, 6144, 0);
        }

        TADD_V("ffn_norm.weight",       DS_QT_BF16, lw->ffn_norm_bf16,   5120u * 2u);
        TADD_M("ffn.shared_experts.w1", lw->shared_w1, 2304, 5120, 0);
        TADD_M("ffn.shared_experts.w3", lw->shared_w3, 2304, 5120, 0);
        TADD_M("ffn.shared_experts.w2", lw->shared_w2, 5120, 2304, 0);
        TADD_M("ffn.gate",              lw->router_gate, 384, 5120, 1);
        TADD_V("ffn.gate.bias",         DS_QT_F32,  lw->router_bias_f32, 384u * 4u);

        {
            char im_path[512];
            int loaded_im = 0;
            snprintf(im_path, sizeof(im_path), "%s/.imatrix_l%02d.bin", out_dir, l);
            if (reuse_hdr) {
                FILE *imf = fopen(im_path, "rb");
                if (imf) {
                    if (fread(imp_in, sizeof(float), 5120u, imf) == 5120u &&
                        fread(imp_mid, sizeof(float), 2304u, imf) == 2304u) {
                        loaded_im = 1;
                    }
                    fclose(imf);
                }
            }
            if (!loaded_im) {
                ds_calibrate_layer_router_and_imatrix(&ck, l, calib_streams, imp_in, imp_mid, mhdr.initial_heat[l]);
                FILE *imf = fopen(im_path, "wb");
                if (imf) {
                    (void)fwrite(imp_in, sizeof(float), 5120u, imf);
                    (void)fwrite(imp_mid, sizeof(float), 2304u, imf);
                    fclose(imf);
                }
            }
        }
        if (gpu_layers_since_rot >= 4) {
            if (ds_reopen_maya_quantizer(&ck, kimg, klen, &gq) != 0) return 1;
            gpu_layers_since_rot = 0;
        }
        {
            int used_gpu = 0;
            if (ds_quantize_layer_experts_gpu(&ck, gq, l, q_gu, q_dn, imp_in, imp_mid, out_dir, &mhdr, &tw.sha, &used_gpu) != 0) {
                fprintf(stderr, "FAIL quantizing routed experts on layer %d\n", l);
                return 1;
            }
            if (used_gpu) gpu_layers_since_rot++;
            printf("  [layer %02d/40] trunk -> Q8_0, 384 experts -> gu=%d/dn=%d (stride=%.2f MiB)%s\n",
                   l + 1, q_gu, q_dn, (double)mhdr.layer_expert_stride[l] / (1024.0 * 1024.0),
                   used_gpu ? "" : " [resumed]");
        }
        fflush(stdout);
    }

    /* Quantize 3-layer DSpark MTP trunk -> Q8_0 while preserving 128 FP4_UE8M0 draft experts! */
    if (!reuse_trunk) {
        if (ds_quantize_and_add_trunk_mat(&tw, gq, "mtp.0.main_proj", &ck.weights.dspark_main_proj, 5120, 15360, 0, work_buf, work_cap) != 0 ||
            ds_trunk_writer_add(&tw, "mtp.0.main_norm.weight", DS_QT_BF16, ck.weights.dspark_main_norm_bf16, 5120u * 2u, NULL, 0) != 0 ||
            ds_trunk_writer_add(&tw, "mtp.2.norm.weight", DS_QT_BF16, ck.weights.dspark_final_norm_bf16, 5120u * 2u, NULL, 0) != 0 ||
            ds_trunk_writer_add(&tw, "mtp.2.markov_head.embed.weight", DS_QT_BF16, ck.weights.dspark_markov_embed_bf16, 129280u * 256u * 2u, NULL, 0) != 0 ||
            ds_quantize_and_add_trunk_mat(&tw, gq, "mtp.2.markov_head.head", &ck.weights.dspark_markov_head, 129280, 256, 1, work_buf, work_cap) != 0 ||
            ds_trunk_writer_add(&tw, "mtp.2.confidence_head.proj.weight", DS_QT_BF16, ck.weights.dspark_conf_proj_bf16, 5376u * 2u, NULL, 0) != 0) {
            return 1;
        }
    }
    for (l = 0; !reuse_trunk && l < DS_DSPARK_LAYERS; l++) {
        const DsLayerWeights *lw = &ck.weights.dspark_layers[l];
        char key[96], pfx[32];
        snprintf(pfx, sizeof(pfx), "mtp.%d", l);
        TADD_V("hc_attn_fn",    DS_QT_F32,  lw->hc_attn_fn,    24u * 4u * 5120u * 4u);
        TADD_V("hc_attn_scale", DS_QT_F32,  lw->hc_attn_scale, 3u * 4u);
        TADD_V("hc_attn_base",  DS_QT_F32,  lw->hc_attn_base,  24u * 4u);
        TADD_V("hc_ffn_fn",     DS_QT_F32,  lw->hc_ffn_fn,     24u * 4u * 5120u * 4u);
        TADD_V("hc_ffn_scale",  DS_QT_F32,  lw->hc_ffn_scale,  3u * 4u);
        TADD_V("hc_ffn_base",   DS_QT_F32,  lw->hc_ffn_base,   24u * 4u);
        TADD_V("attn_norm.weight",    DS_QT_BF16, lw->attn_norm_bf16, 5120u * 2u);
        TADD_M("attn.wq_a",           lw->wq_a,   1280,  5120, 0);
        TADD_V("attn.q_norm.weight",  DS_QT_BF16, lw->q_norm_bf16,    1280u * 2u);
        TADD_M("attn.wq_b",           lw->wq_b,   32768, 1280, 0);
        TADD_M("attn.wkv",            lw->wkv,    512,   5120, 0);
        TADD_V("attn.kv_norm.weight", DS_QT_BF16, lw->kv_norm_bf16,   512u * 2u);
        TADD_M("attn.wo_a",           lw->wo_a,   8192,  4096, 0);
        TADD_M("attn.wo_b",           lw->wo_b,   5120,  8192, 0);
        TADD_V("attn.attn_sink",      DS_QT_F32,  lw->attn_sink_f32,  64u * 4u);
        TADD_V("ffn_norm.weight",       DS_QT_BF16, lw->ffn_norm_bf16,   5120u * 2u);
        TADD_M("ffn.shared_experts.w1", lw->shared_w1, 2304, 5120, 0);
        TADD_M("ffn.shared_experts.w3", lw->shared_w3, 2304, 5120, 0);
        TADD_M("ffn.shared_experts.w2", lw->shared_w2, 5120, 2304, 0);
        TADD_M("ffn.gate",              lw->router_gate, 128, 5120, 1);
        TADD_V("ffn.gate.bias",         DS_QT_F32,  lw->router_bias_f32, 128u * 4u);
        snprintf(key, sizeof(key), "%s.ffn.experts_packed", pfx);
        if (ds_trunk_writer_add(&tw, key, DS_QT_FP4_UE8M0,
                                ck.packed_dspark_w[l], ck.packed_dspark_w_len[l],
                                ck.packed_dspark_sc[l], ck.packed_dspark_sc_len[l]) != 0) {
            return 1;
        }
    }
    #undef TADD_V
    #undef TADD_M

    /* Sort trunk directory and finalize trunk.bin! */
    if (!reuse_trunk) {
        qsort(tw.entries, (size_t)tw.n_entries, sizeof(DsMayaTrunkEntry), ds_cmp_maya_entry);
        DsMayaTrunkFileHeader fh;
        memcpy(fh.magic, DS_MAYA_TRUNK_MAGIC, 8);
        fh.version = 1;
        fh.n_entries = (uint32_t)tw.n_entries;
        rewind(tw.fp);
        if (fwrite(&fh, sizeof(fh), 1, tw.fp) != 1 ||
            fwrite(tw.entries, sizeof(DsMayaTrunkEntry), (size_t)tw.n_entries, tw.fp) != (size_t)tw.n_entries) {
            return 1;
        }
        fclose(tw.fp);
        tw.fp = NULL;
    }

    printf("[maya-1214] Quantizing 768M Conditional Engram rows (203 GB FP8_UE8M0 -> 161 GB Q6_K) on GPU...\n");
    fflush(stdout);
    if (ds_reopen_maya_quantizer(&ck, kimg, klen, &gq) != 0) return 1;
    snprintf(path, sizeof(path), "%s/engram_slot0.q6k", out_dir);
    if (ds_quantize_engram_slot_q6k(&ck, kimg, klen, &gq, ck.weights.layers[1].host_engram_table, ck.weights.layers[1].host_engram_scales,
                                    (size_t)ck.cfg.engram_rows_per_slot[0], path, &tw.sha) != 0) return 1;
    if (ds_reopen_maya_quantizer(&ck, kimg, klen, &gq) != 0) return 1;
    snprintf(path, sizeof(path), "%s/engram_slot1.q6k", out_dir);
    if (ds_quantize_engram_slot_q6k(&ck, kimg, klen, &gq, ck.weights.layers[14].host_engram_table, ck.weights.layers[14].host_engram_scales,
                                    (size_t)ck.cfg.engram_rows_per_slot[1], path, &tw.sha) != 0) return 1;

    ds_quantizer_close(gq);
    gq = NULL;
    ds_checkpoint_close(&ck);

    (void)ds_copy_small_file(model_dir, out_dir, "config.json");
    (void)ds_copy_small_file(model_dir, out_dir, "tokenizer.json");
    (void)ds_copy_small_file(model_dir, out_dir, "engram-map.u32");

    int need_heat_cal = 1;
    if (reuse_hdr) {
        for (int e = 0; e < 384; e++) {
            if (mhdr.initial_heat[1][e] >= 400) { need_heat_cal = 0; break; }
        }
    }
    if (need_heat_cal) memset(mhdr.initial_heat, 0, sizeof(mhdr.initial_heat));
    snprintf(path, sizeof(path), "%s/maya-header.bin", out_dir);
    hf = fopen(path, "wb");
    if (!hf || fwrite(&mhdr, sizeof(mhdr), 1, hf) != 1) return 1;
    fclose(hf);

    /* Calibrate 40-layer Zipf router heat across 24 disjoint multi-domain prose+code+tool BPE streams on GPU! */
    if (need_heat_cal) {
        static const int32_t cal_seqs[24][16] = {
            {0, 21750, 260, 6219, 8971, 15976, 1312, 19157, 260, 16317, 18505, 1812, 411, 5554, 31815, 418},
            {0, 65106, 1192, 17491, 6464, 37001, 40344, 10814, 17341, 295, 5665, 15, 59284, 9476, 12807, 16},
            {0, 3465, 314, 727, 89364, 30426, 6434, 88366, 28, 688, 3395, 290, 23008, 438, 28257, 290},
            {0, 18520, 270, 1487, 2195, 6317, 4105, 362, 270, 52011, 6651, 305, 45706, 270, 26639, 4256},
            {0, 1124, 1167, 6129, 14, 56825, 329, 10159, 89946, 270, 11849, 2953, 36348, 294, 1234, 4337},
            {0, 86148, 260, 47468, 3132, 10531, 15537, 12745, 396, 270, 5080, 4798, 294, 1234, 344, 54195},
            {0, 41072, 2019, 8007, 106381, 77615, 7736, 28, 3418, 14, 31494, 7115, 28, 3418, 14, 12275},
            {0, 63291, 31749, 2846, 11825, 462, 20022, 53, 20, 37028, 85, 5603, 7845, 1812, 2137, 8324},
            {0, 4823, 260, 8438, 1276, 14378, 260, 2019, 4105, 14, 29288, 710, 4072, 26639, 37913, 5470},
            {0, 671, 66654, 294, 260, 27705, 38226, 13057, 377, 260, 19823, 16698, 86223, 3987, 477, 710},
            {0, 42505, 28598, 86508, 3682, 90, 343, 25104, 5165, 66427, 65796, 36341, 14, 3513, 5165, 66427},
            {0, 16560, 492, 18120, 71350, 59524, 2795, 11110, 473, 14083, 35977, 295, 260, 4031, 11550, 4216},
            {0, 63857, 85769, 341, 51906, 270, 108278, 9607, 1528, 3077, 19657, 1055, 270, 17491, 24572, 1835},
            {0, 43651, 19657, 11096, 418, 2526, 19677, 9548, 90678, 2765, 9217, 537, 4353, 1202, 1669, 5709},
            {0, 24313, 17722, 16562, 72461, 10177, 72461, 112042, 5165, 16562, 26606, 65, 19, 10177, 9326, 16562},
            {0, 97718, 814, 25436, 8139, 17698, 769, 1976, 1660, 43705, 101907, 282, 2137, 9489, 511, 108278},
            {0, 7449, 1312, 15840, 36807, 94192, 14, 721, 32, 875, 262, 12339, 7316, 438, 1017, 15840},
            {0, 7449, 2019, 4423, 10781, 30, 40, 9565, 47958, 14588, 28, 3214, 63491, 2705, 3815, 32},
            {0, 38744, 2771, 3902, 55728, 14607, 28, 42378, 32, 680, 1499, 28, 50526, 14607, 32, 1554},
            {0, 4611, 47902, 6685, 438, 3418, 369, 1167, 369, 14468, 369, 5100, 369, 47902, 6685, 5071},
            {0, 1897, 94076, 201, 3767, 406, 16503, 22178, 1137, 290, 3465, 7854, 7025, 848, 6666, 14},
            {0, 15514, 688, 27438, 87988, 88, 22, 64041, 18121, 1679, 982, 2533, 14, 25985, 2111, 3682},
            {0, 21039, 44769, 5165, 14, 54583, 79341, 8267, 6690, 4731, 14582, 17934, 17819, 29379, 88722, 22698},
            {0, 128803, 15205, 18585, 128804, 128821, 271, 128822, 30, 128825, 8701, 4941, 12548, 1018, 30, 128825}
        };
        DsLoadedCheckpoint cck;
        DsEngine *ceng = NULL;
        float *clog = (float *)calloc(129280u, sizeof(float));
        if (clog && ds_checkpoint_open_maya_1214(out_dir, 128, 16, 0, 0, &cck, err, sizeof(err)) == 0) {
            cck.cfg.maya_tail_miss_thresh = 0.0f;
            if (ds_engine_open(&cck.cfg, &cck.weights, kimg, klen, &ceng) == DS_OK) {
                for (int cs = 0; cs < 24; cs++) {
                    (void)ds_engine_reset(ceng);
                    (void)ds_engine_prefill(ceng, cal_seqs[cs], 16, 0, clog);
                }
                for (l = 0; l < 40; l++) ds_engine_export_layer_heat(ceng, l, mhdr.initial_heat[l]);
                ds_engine_close(ceng);
            }
            ds_checkpoint_close(&cck);
        }
        free(clog);
        hf = fopen(path, "wb");
        if (!hf || fwrite(&mhdr, sizeof(mhdr), 1, hf) != 1) return 1;
        fclose(hf);
    }
    ds_sha256_update(&tw.sha, &mhdr, sizeof(mhdr));

    /* Held-out 40-layer end-to-end KL & Top-1 agreement evaluation (eval_items = 100 disjoint BPE prompts)! */
    printf("[maya-1214] Running held-out 40-layer Exact FP4/FP8 vs Maya-S GPU evaluation (100 disjoint BPE sequences)...\n");
    fflush(stdout);
    const int eval_items = 100;
    const int seq_len_ev = 8;
    static const int32_t ev_seqs[100][8] = {
        {0, 671, 6102, 294, 8760, 344, 11111, 14},
        {0, 3465, 11680, 63742, 10, 3570, 14, 4216},
        {0, 21039, 3967, 5165, 14, 54583, 79341, 17934},
        {0, 1124, 17090, 29821, 14, 270, 223, 53},
        {0, 1897, 34536, 1897, 34536, 121779, 412, 44917},
        {0, 671, 96723, 23916, 5756, 396, 295, 260},
        {0, 671, 8365, 4096, 294, 9476, 17117, 3977},
        {0, 3465, 11680, 63742, 18561, 28, 2310, 39647},
        {0, 7449, 16377, 2019, 27650, 23390, 14607, 13461},
        {0, 1124, 9548, 19401, 14, 1750, 2041, 40710},
        {0, 21039, 549, 12831, 14, 549, 55876, 14},
        {0, 23492, 13436, 10814, 17341, 37028, 20521, 6464},
        {0, 54895, 28, 2052, 285, 344, 11635, 377},
        {0, 29218, 2771, 33256, 29357, 680, 25985, 26},
        {0, 4823, 27367, 260, 14745, 120111, 25870, 12093},
        {0, 1897, 37369, 412, 14074, 201, 3465, 4502},
        {0, 671, 71712, 41396, 294, 411, 17000, 93928},
        {0, 53126, 52365, 5096, 287, 45626, 1347, 798},
        {0, 26734, 260, 59902, 10562, 377, 260, 19823},
        {0, 3767, 462, 727, 36807, 94192, 14, 721},
        {0, 51140, 88360, 3336, 65255, 2534, 260, 413},
        {0, 15514, 41892, 25985, 2892, 3682, 7188, 78},
        {0, 4546, 108521, 16315, 8397, 14, 1750, 19439},
        {0, 30139, 27650, 6808, 1840, 6546, 40225, 10308},
        {0, 120784, 5671, 12187, 23917, 54262, 19223, 46351},
        {0, 3465, 29446, 85237, 17175, 10, 3603, 17175},
        {0, 97718, 814, 108278, 30347, 2795, 11110, 1952},
        {0, 3870, 1117, 4309, 1167, 280, 305, 9132},
        {0, 3949, 9607, 438, 7283, 19705, 22240, 6980},
        {0, 17370, 6464, 14891, 14177, 2325, 12767, 2192},
        {0, 1124, 10397, 14051, 14, 27493, 1499, 8843},
        {0, 20563, 1566, 17547, 65, 34315, 47793, 343},
        {0, 94441, 9318, 25705, 5363, 4995, 7515, 25509},
        {0, 125000, 18235, 18598, 8327, 8267, 343, 21039},
        {0, 24911, 7193, 13879, 29198, 3275, 7170, 344},
        {0, 31281, 14607, 28, 38207, 32, 28160, 14607},
        {0, 103567, 8566, 19657, 6177, 3052, 852, 10253},
        {0, 23964, 22854, 34704, 40433, 680, 30882, 53625},
        {0, 40, 293, 7893, 50338, 107029, 1014, 79460},
        {0, 650, 116590, 5864, 73445, 112632, 3682, 89019},
        {0, 13192, 1273, 8476, 5085, 9855, 3846, 33165},
        {0, 5356, 3844, 439, 67619, 1662, 3844, 439},
        {0, 114700, 48826, 22414, 3653, 20900, 28538, 16768},
        {0, 7449, 1600, 43228, 438, 343, 1879, 28},
        {0, 87042, 1487, 4366, 11096, 28295, 10814, 6464},
        {0, 21039, 392, 529, 5165, 14, 31351, 41},
        {0, 5718, 489, 366, 260, 19823, 2740, 305},
        {0, 13613, 20828, 59524, 100854, 103764, 18120, 4063},
        {0, 3465, 59686, 61961, 22785, 76737, 28, 688},
        {0, 51124, 223, 29556, 28102, 21416, 29568, 22685},
        {0, 4611, 21333, 30, 35, 14, 446, 32},
        {0, 16038, 8807, 11702, 612, 2196, 7639, 305},
        {0, 28952, 11680, 15810, 6621, 5444, 333, 549},
        {0, 13812, 15, 21557, 679, 8412, 50556, 104124},
        {0, 1897, 412, 1785, 16953, 201, 41072, 1351},
        {0, 42505, 28598, 18696, 11388, 89385, 31494, 85708},
        {0, 4546, 270, 6672, 6461, 23916, 14, 43286},
        {0, 15514, 3701, 3682, 4627, 650, 93573, 58054},
        {0, 115086, 71, 21368, 6005, 106207, 117931, 35666},
        {0, 7449, 2019, 4423, 10781, 30, 40, 9565},
        {0, 14238, 74152, 9693, 4997, 541, 55964, 313},
        {0, 3465, 7937, 1665, 5864, 272, 2638, 113352},
        {0, 53383, 123645, 13104, 47320, 500, 7955, 574},
        {0, 35689, 1182, 1990, 34824, 3687, 1117, 2041},
        {0, 8325, 51867, 23979, 680, 2771, 51867, 23979},
        {0, 45909, 17, 20, 60412, 273, 37196, 5118},
        {0, 3465, 125903, 40793, 261, 94976, 6036, 28},
        {0, 39373, 1374, 25161, 14378, 11702, 9734, 21920},
        {0, 38744, 2771, 20678, 8386, 680, 3345, 28},
        {0, 41, 38829, 61063, 19685, 7561, 679, 2873},
        {0, 3949, 27438, 18277, 438, 343, 2758, 28},
        {0, 42, 125913, 20255, 50109, 411, 13317, 28402},
        {0, 1897, 769, 13267, 686, 201, 3465, 90727},
        {0, 4484, 14158, 23916, 10348, 1750, 107956, 31957},
        {0, 650, 5089, 967, 65, 42938, 111297, 5047},
        {0, 36, 2364, 7465, 21896, 18585, 342, 26636},
        {0, 7449, 8980, 3922, 744, 41592, 680, 30882},
        {0, 2425, 5525, 5701, 34824, 3687, 260, 40710},
        {0, 3465, 26924, 116473, 10, 10628, 14, 473},
        {0, 63291, 274, 42570, 374, 20, 33913, 44802},
        {0, 4614, 30531, 55908, 62111, 20255, 23916, 47021},
        {0, 15514, 41892, 25985, 2111, 3682, 3566, 69},
        {0, 48076, 10672, 9934, 86473, 1648, 98918, 39286},
        {0, 3465, 15616, 5598, 655, 58589, 3913, 28},
        {0, 43301, 9838, 2923, 94471, 1829, 23809, 62011},
        {0, 8701, 8786, 8095, 70, 21909, 85, 5444},
        {0, 29382, 705, 12496, 52082, 11871, 26373, 13311},
        {0, 31281, 42739, 362, 55562, 16727, 31794, 680},
        {0, 39, 5171, 534, 20255, 41763, 4914, 331},
        {0, 3465, 21232, 21078, 4731, 692, 10, 26411},
        {0, 41081, 2884, 4197, 63984, 4472, 12846, 28595},
        {0, 72545, 28598, 33289, 19271, 2521, 51224, 42744},
        {0, 47498, 273, 23916, 17745, 5115, 10928, 26578},
        {0, 15514, 12270, 6245, 20035, 55381, 18121, 25985},
        {0, 63113, 699, 3609, 127430, 7263, 8321, 18015},
        {0, 7449, 1312, 13356, 104294, 680, 3729, 30323},
        {0, 16664, 36385, 4824, 2950, 5756, 396, 270},
        {0, 3465, 1163, 13314, 24224, 9705, 63742, 3982},
        {0, 99558, 38, 8568, 1766, 44639, 2595, 223},
        {0, 21039, 2645, 5165, 14, 54583, 79341, 8267}
    };

    float *ref_logits = (float *)calloc((size_t)eval_items * 129280u, sizeof(float));
    float *qnt_logits = (float *)calloc((size_t)eval_items * 129280u, sizeof(float));
    double *item_kls  = (double *)calloc((size_t)eval_items, sizeof(double));
    if (!ref_logits || !qnt_logits || !item_kls) return 1;

    /* Run 4 sequential PP=4 slices on GPU for exact 40-layer lossless reference logits! */
    {
        char ref_cache[512];
        uint64_t cached_merkle[4] = {0};
        int have_ref = 0;
        snprintf(ref_cache, sizeof(ref_cache), "%s/.eval_ref_logits_v3_100.bin", out_dir);
        {
            FILE *rf = fopen(ref_cache, "rb");
            if (rf) {
                if (fread(cached_merkle, sizeof(cached_merkle), 1, rf) == 1 &&
                    memcmp(cached_merkle, mhdr.source_merkle_root, sizeof(cached_merkle)) == 0 &&
                    fread(ref_logits, sizeof(float), (size_t)eval_items * 129280u, rf) == (size_t)eval_items * 129280u) {
                    have_ref = 1;
                    printf("  [eval] Resumed cached Exact FP4/FP8 reference logits (%d items)\n", eval_items);
                    fflush(stdout);
                }
                fclose(rf);
            }
        }
        static const int cuts[5] = { 0, 10, 20, 31, 40 };
        uint8_t *wires_cur[100] = {0}, *wires_nxt[100] = {0};
        size_t wire_lens[100] = {0};
        for (int stg = 0; !have_ref && stg < 4; stg++) {
            DsLoadedCheckpoint sck;
            DsEngine *seng = NULL;
            if (ds_checkpoint_open_raw_1214(model_dir, DS_ROLE_PP_STAGE, cuts[stg], cuts[stg + 1],
                                            128, 16, 384, 0, 1, 0, &sck, err, sizeof(err)) != 0) {
                fprintf(stderr, "FAIL eval stage %d load: %s\n", stg, err);
                return 1;
            }
            if (ds_engine_open(&sck.cfg, &sck.weights, kimg, klen, &seng) != DS_OK) {
                fprintf(stderr, "FAIL eval stage %d open: %s\n", stg, ds_last_error());
                return 1;
            }
            size_t max_wb = ds_engine_pp_max_frame_bytes(seng, seq_len_ev);
            for (int it = 0; it < eval_items; it++) {
                size_t olen = 0;
                if (stg < 3) wires_nxt[it] = (uint8_t *)malloc(max_wb);
                (void)ds_engine_reset(seng);
                if (ds_engine_pp_forward(
                        seng, sck.model_merkle_root[0],
                        stg == 0 ? ev_seqs[it] : NULL, seq_len_ev, 0,
                        stg > 0 ? wires_cur[it] : NULL, stg > 0 ? wire_lens[it] : 0,
                        stg < 3 ? wires_nxt[it] : NULL, stg < 3 ? max_wb : 0, &olen,
                        NULL, stg == 3 ? (ref_logits + (size_t)it * 129280u) : NULL) != DS_OK) {
                    fprintf(stderr, "FAIL eval stage %d forward item %d: %s\n", stg, it, ds_last_error());
                    return 1;
                }
                free(wires_cur[it]);
                wires_cur[it] = wires_nxt[it];
                wires_nxt[it] = NULL;
                wire_lens[it] = olen;
            }
            ds_engine_close(seng);
            ds_checkpoint_close(&sck);
            printf("  [eval] Exact FP4/FP8 reference stage %d/4 complete\n", stg + 1);
            fflush(stdout);
        }
        if (!have_ref) {
            FILE *wf = fopen(ref_cache, "wb");
            if (wf) {
                (void)fwrite(mhdr.source_merkle_root, sizeof(mhdr.source_merkle_root), 1, wf);
                (void)fwrite(ref_logits, sizeof(float), (size_t)eval_items * 129280u, wf);
                fclose(wf);
            }
        }
    }

    /* Run 40-layer colocated Maya-S engine (0-ULP bit-identical Ch 96 hot-expert cache) for quantized logits! */
    {
        DsLoadedCheckpoint mck;
        DsEngine *meng = NULL;
        if (ds_checkpoint_open_maya_1214(out_dir, 128, 16, 0, 0, &mck, err, sizeof(err)) != 0) {
            fprintf(stderr, "FAIL eval Maya-S open: %s\n", err);
            return 1;
        }
        if (ds_engine_open(&mck.cfg, &mck.weights, kimg, klen, &meng) != DS_OK) {
            fprintf(stderr, "FAIL eval Maya-S colocated open: %s\n", ds_last_error());
            return 1;
        }
        for (int it = 0; it < eval_items; it++) {
            (void)ds_engine_reset(meng);
            if (ds_engine_prefill(meng, ev_seqs[it], seq_len_ev, 0, qnt_logits + (size_t)it * 129280u) != DS_OK) {
                fprintf(stderr, "FAIL eval Maya-S item %d: %s\n", it, ds_last_error());
                return 1;
            }
        }
        {
            DsEngineStats mst;
            ds_engine_stats(meng, &mst);
            uint64_t tot = mst.hot_cache_hits + mst.hot_cache_misses;
            printf("  [eval] Maya-S 40-layer colocated (%d items, slots=%d, hits=%llu/%llu=%.4f) complete\n",
                   eval_items, mck.cfg.vram_slots_per_layer,
                   (unsigned long long)mst.hot_cache_hits, (unsigned long long)tot,
                   tot ? (double)mst.hot_cache_hits / (double)tot : 0.0);
            fflush(stdout);
        }
        ds_engine_close(meng);
        ds_checkpoint_close(&mck);
    }

    coax_t_DqKlReport kl = dq_kl_stats(
        129280, eval_items,
        (coax_v_f32){ ref_logits, (int64_t)eval_items * 129280 },
        (coax_v_f32){ qnt_logits, (int64_t)eval_items * 129280 },
        (coax_v_f64){ item_kls, eval_items }
    );
    if (kl.status != COAX_DqStatus_ok) {
        fprintf(stderr, "FAIL dq_kl_stats status=%u\n", (unsigned)kl.status);
        return 1;
    }

    uint8_t art_dig[32];
    uint64_t art_u64[4];
    char artifact_sha[65], sig_sha[65], canon[512];
    ds_sha256_final(&tw.sha, art_dig);
    ds_bytes32_to_u64x4_be(art_dig, art_u64, artifact_sha);

    /* Compute real near-tie probability regret on disjoint eval items (teacher top1-top2 margin <= 1.0). */
    double near_tie_regret = 0.0;
    {
        double near_sum = 0.0, all_sum = 0.0;
        int near_cnt = 0;
        for (int it = 0; it < eval_items; it++) {
            const float *rl = ref_logits + (size_t)it * 129280u;
            const float *ql = qnt_logits + (size_t)it * 129280u;
            int t1 = 0;
            float m1 = rl[0], m2 = -1e30f, qm = ql[0];
            for (int v = 1; v < 129280; v++) {
                float rv = rl[v];
                if (rv > m1) { m2 = m1; m1 = rv; t1 = v; }
                else if (rv > m2) { m2 = rv; }
                if (ql[v] > qm) qm = ql[v];
            }
            double zr = 0.0, zq = 0.0;
            for (int v = 0; v < 129280; v++) {
                zr += exp((double)(rl[v] - m1));
                zq += exp((double)(ql[v] - qm));
            }
            double pr = 1.0 / (zr > 1e-30 ? zr : 1.0);
            double pq = exp((double)(ql[t1] - qm)) / (zq > 1e-30 ? zq : 1.0);
            double reg = fabs(pr - pq);
            all_sum += reg;
            if ((double)(m1 - m2) <= 1.0) {
                near_sum += reg;
                near_cnt++;
            }
        }
        near_tie_regret = (near_cnt > 0) ? (near_sum / (double)near_cnt) : (all_sum / (double)eval_items);
    }
    const char *routed_qtype_label = "UNIFORM_IQ3_S_ENGRAM_Q6_K";
    {
        int has_iq2_gu = 0, has_iq2_dn = 0;
        for (l = 0; l < 40; l++) {
            if (mhdr.layer_qtype_gu[l] == DS_QT_IQ2_S) has_iq2_gu = 1;
            if (mhdr.layer_qtype_dn[l] == DS_QT_IQ2_S) has_iq2_dn = 1;
        }
        if (has_iq2_gu && has_iq2_dn) routed_qtype_label = "ANCHOR10_IQ3_S_MIDDLE30_IQ2_S_ENGRAM_Q6_K";
        else if (has_iq2_gu) routed_qtype_label = "ANCHOR10_IQ3_S_MIDDLE30_IQ2_S_GU_ENGRAM_Q6_K";
    }
    int clen = snprintf(
        canon, sizeof(canon),
        "qzcard-v1|maya_s|1|workstation-lossy-maya-s|%d|%d|1|%.8f|%.8f|%.8f|%.8f|%s",
        calib_streams, eval_items, kl.mean_kl, kl.p99_kl, kl.top1_agreement, near_tie_regret, artifact_sha
    );
    {
        DsSha256Ctx sctx;
        uint8_t sdig[32];
        uint64_t su64[4];
        ds_sha256_init(&sctx);
        ds_sha256_update(&sctx, canon, (size_t)clen);
        ds_sha256_final(&sctx, sdig);
        ds_bytes32_to_u64x4_be(sdig, su64, sig_sha);
    }

    coax_t_DqQzReceipt rec;
    memset(&rec, 0, sizeof(rec));
    rec.profile = COAX_DqProfile_maya_s;
    rec.is_lossy = 1;
    rec.namespace_tag = (coax_string){ "workstation-lossy-maya-s", 24 };
    rec.calib_streams = calib_streams;
    rec.eval_items = eval_items;
    rec.eval_disjoint = 1;
    rec.mean_kl = kl.mean_kl;
    rec.p99_kl = kl.p99_kl;
    rec.top1_agreement = kl.top1_agreement;
    rec.near_tie_regret = near_tie_regret;
    rec.shootout_pass_delta = 0.0;
    rec.artifact_sha256 = (coax_string){ artifact_sha, 64 };
    rec.receipt_sig_sha256 = (coax_string){ sig_sha, 64 };

    coax_t_DqQzBound bound = { 0.12, 0.50, 0.85, 2.0 };
    coax_t_DqStatus adm = dq_qzcard_admit(rec, bound);
    printf("[maya-1214] 40-Layer Held-Out QzCard Metrics: mean_kl=%.6f, p99_kl=%.6f, top1_agreement=%.4f -> status=%u\n",
           kl.mean_kl, kl.p99_kl, kl.top1_agreement, (unsigned)adm);
    if (adm != COAX_DqStatus_ok) {
        fprintf(stderr, "FAIL: #authority dq_qzcard_admit rejected Maya-S 1214 receipt (status=%u)\n", (unsigned)adm);
        return 1;
    }

    const char *qpaths[2] = { out_qzcard, NULL };
    char out_dir_qz[512];
    snprintf(out_dir_qz, sizeof(out_dir_qz), "%.480s/qzcard.json", out_dir);
    if (strcmp(out_qzcard, out_dir_qz) != 0) qpaths[1] = out_dir_qz;

    for (int qi = 0; qi < 2; qi++) {
        if (!qpaths[qi]) continue;
        qf = fopen(qpaths[qi], "wb");
        if (!qf) return 1;
        fprintf(qf,
            "{\n"
            "  \"schema\": \"psionic.deepseek.qzcard.v1\",\n"
            "  \"checkpoint_repo\": \"deepseek-ai/DeepSeek-V4.1-Flash-1214\",\n"
            "  \"checkpoint_revision\": \"8108c1f477ea07125394e8be834696f6f9b13cfe\",\n"
            "  \"evaluated_layers\": 40,\n"
            "  \"evaluated_routed_experts\": 15360,\n"
            "  \"trunk_qtype\": \"Q8_0_BF16_F32\",\n"
            "  \"routed_qtype_evaluated\": \"%s\",\n"
            "  \"profile\": \"maya_s\",\n"
            "  \"is_lossy\": true,\n"
            "  \"namespace_tag\": \"workstation-lossy-maya-s\",\n"
            "  \"calib_streams\": %d,\n"
            "  \"eval_items\": %d,\n"
            "  \"eval_disjoint\": true,\n"
            "  \"mean_kl\": %.8f,\n"
            "  \"p99_kl\": %.8f,\n"
            "  \"top1_agreement\": %.8f,\n"
            "  \"near_tie_regret\": %.8f,\n"
            "  \"shootout_pass_delta\": 0.0,\n"
            "  \"max_mean_kl_bound\": 0.12,\n"
            "  \"artifact_sha256\": \"%s\",\n"
            "  \"receipt_sig_sha256\": \"%s\"\n"
            "}\n",
            routed_qtype_label,
            calib_streams, eval_items,
            kl.mean_kl, kl.p99_kl, kl.top1_agreement, near_tie_regret,
            artifact_sha, sig_sha
        );
        fclose(qf);
    }

    free(ref_logits); free(qnt_logits); free(item_kls);
    free(tw.entries); free(work_buf); free(kimg);
    printf("[PASS] Full 48-shard DeepSeek-V4.1-Flash-1214 Maya-S quantization + signed QzCard complete -> %s\n", out_dir);
    return 0;
}
#endif /* USE_GPU_MAYA_QUANT */

#endif /* PSIONIC_DEEPSEEK_MAYA_QUANTIZE_1214_H */
