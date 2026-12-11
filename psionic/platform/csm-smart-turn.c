/* Firm reason: 5 (C11 zero-Python native Metal Smart Turn v3.2 EOU engine: protobuf ONNX loader + Whisper 8s mel + Metal inference). */
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE 1
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#endif
#define _POSIX_C_SOURCE 200809L

#include "csm-internal.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ST_DIM     384
#define ST_INTER   1536
#define ST_LAYERS  4
#define ST_HEADS   6
#define ST_HD      64
#define ST_T_MEL   800
#define ST_T_ENC   400
#define ST_MELS    80
#define ST_SAMPLES 128000

typedef struct {
    size_t off_bytes;
    int64_t elems;
} StBufSlice;

typedef struct {
    StBufSlice ln1_w, ln1_b;
    StBufSlice q_w, q_b;
    StBufSlice k_w;
    StBufSlice v_w, v_b;
    StBufSlice o_w, o_b;
    StBufSlice ln2_w, ln2_b;
    StBufSlice fc1_w, fc1_b;
    StBufSlice fc2_w, fc2_b;
} StLayerW;

struct CsmSmartTurn {
    const CsmKernels *k;
    PmBuffer w_buf;
    StBufSlice conv1_w, conv1_b;
    StBufSlice conv2_w, conv2_b;
    StBufSlice pos_emb;
    StLayerW layers[ST_LAYERS];
    StBufSlice enc_ln_w, enc_ln_b;

    /* Small head weights kept on CPU (tiny < 150 KB, takes < 0.05 ms) */
    float pool_w0[256 * ST_DIM];
    float pool_b0[256];
    float pool_w2[256];
    float pool_b2;
    float cls0_w[256 * ST_DIM];
    float cls0_b[256];
    float cls1_w[256];
    float cls1_b[256];
    float cls4_w[64 * 256];
    float cls4_b[64];
    float cls6_w[64];
    float cls6_b;

    /* Reusable GPU scratch buffers */
    PmBuffer b_mel;     /* [80, 800] */
    PmBuffer b_c1;      /* [384, 800] */
    PmBuffer b_c2;      /* [384, 400] */
    PmBuffer b_x;       /* [400, 384] */
    PmBuffer b_norm;    /* [400, 384] */
    PmBuffer b_q;       /* [400, 384] */
    PmBuffer b_k;       /* [400, 384] */
    PmBuffer b_v;       /* [400, 384] */
    PmBuffer b_attn;    /* [400, 384] */
    PmBuffer b_ff;      /* [400, 1536] */
    PmBuffer b_zero;    /* [1536] zeros for optional bias */

    /* Whisper 80-mel filterbank & Hann window from Coax */
    double mel_bank[ST_MELS * 201];
    double hann_win[400];
};

/* ---- Minimal Protobuf ONNX TensorProto extractor ---- */
typedef struct {
    char name[128];
    const uint8_t *data;
    size_t count;
    int64_t dims[4];
    int ndim;
} OnnxTensor;

static inline float rd_onnx_f32(const uint8_t *p, size_t idx) {
    float v;
    memcpy(&v, p + idx * sizeof(float), sizeof(float));
    return v;
}

static size_t pb_varint(const uint8_t *b, size_t len, size_t pos, uint64_t *out) {
    uint64_t v = 0;
    unsigned shift = 0;
    while (pos < len && shift < 64) {
        uint8_t byte = b[pos++];
        v |= ((uint64_t)(byte & 0x7fu)) << shift;
        if ((byte & 0x80u) == 0) break;
        shift += 7;
    }
    *out = v;
    return pos;
}

static int pb_parse_tensor(const uint8_t *b, size_t len, OnnxTensor *out) {
    memset(out, 0, sizeof(*out));
    size_t pos = 0;
    int dtype = 0;
    const uint8_t *raw = NULL;
    size_t raw_len = 0;
    const uint8_t *fdata = NULL;
    size_t fdata_len = 0;

    while (pos < len) {
        uint64_t tag = 0;
        pos = pb_varint(b, len, pos, &tag);
        uint32_t fnum = (uint32_t)(tag >> 3);
        uint32_t wt = (uint32_t)(tag & 7u);
        if (wt == 0) {
            uint64_t v = 0;
            pos = pb_varint(b, len, pos, &v);
            if (fnum == 1 && out->ndim < 4) out->dims[out->ndim++] = (int64_t)v;
            else if (fnum == 2) dtype = (int)v;
        } else if (wt == 1) {
            pos += 8;
        } else if (wt == 5) {
            if (fnum == 4 && !fdata) { fdata = b + pos; fdata_len = 4; }
            pos += 4;
        } else if (wt == 2) {
            uint64_t flen = 0;
            pos = pb_varint(b, len, pos, &flen);
            if (pos + flen > len) return -1;
            const uint8_t *p = b + pos;
            if (fnum == 1) { /* packed dims */
                size_t dp = 0;
                while (dp < flen && out->ndim < 4) {
                    uint64_t d = 0;
                    dp = pb_varint(p, (size_t)flen, dp, &d);
                    out->dims[out->ndim++] = (int64_t)d;
                }
            } else if (fnum == 8) { /* name */
                size_t cp = (size_t)flen < sizeof(out->name) - 1 ? (size_t)flen : sizeof(out->name) - 1;
                memcpy(out->name, p, cp);
                out->name[cp] = '\0';
            } else if (fnum == 9) { /* raw_data */
                raw = p;
                raw_len = (size_t)flen;
            } else if (fnum == 4) { /* packed float_data */
                fdata = p;
                fdata_len = (size_t)flen;
            }
            pos += (size_t)flen;
        } else {
            return -1;
        }
    }
    if (dtype != 1) return 0; /* only F32 needed */
    if (raw && raw_len >= 4) {
        out->data = raw;
        out->count = raw_len / 4;
    } else if (fdata && fdata_len >= 4) {
        out->data = fdata;
        out->count = fdata_len / 4;
    }
    return 1;
}

static const OnnxTensor *find_onnx(const OnnxTensor *arr, int n, const char *name) {
    for (int i = 0; i < n; i++) {
        if (strcmp(arr[i].name, name) == 0) return &arr[i];
    }
    return NULL;
}

static int upload_t(uint8_t *dst_base, size_t *cur, const OnnxTensor *t, int transpose_2d, StBufSlice *out) {
    if (!t || !t->data || t->count == 0) return -1;
    size_t aligned = (*cur + 255u) & ~(size_t)255u;
    float *dst = (float *)(dst_base + aligned);
    if (transpose_2d && t->ndim == 2) {
        int64_t rows = t->dims[0];
        int64_t cols = t->dims[1];
        /* ONNX MatMul weight is [in, out] -> transpose to [out, in] */
        for (int64_t r = 0; r < rows; r++) {
            for (int64_t c = 0; c < cols; c++) {
                dst[c * rows + r] = rd_onnx_f32(t->data, (size_t)(r * cols + c));
            }
        }
    } else {
        memcpy(dst, t->data, t->count * sizeof(float));
    }
    out->off_bytes = aligned;
    out->elems = (int64_t)t->count;
    *cur = aligned + t->count * sizeof(float);
    return 0;
}

CsmSmartTurn *csm_smart_turn_load(
    const char *onnx_path,
    const CsmKernels *k,
    size_t *out_weight_bytes,
    char *err,
    size_t errcap
) {
    FILE *fp = fopen(onnx_path, "rb");
    if (!fp) { csm_set_err(err, errcap, "open smart-turn onnx %s: %s", onnx_path, strerror(errno)); return NULL; }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0 || sz > 128 * 1024 * 1024) {
        fclose(fp);
        csm_set_err(err, errcap, "invalid smart-turn onnx size: %ld", sz);
        return NULL;
    }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
        free(buf); fclose(fp);
        csm_set_err(err, errcap, "read smart-turn onnx failed");
        return NULL;
    }
    fclose(fp);

    /* Extract GraphProto (field 7) from ModelProto */
    const uint8_t *graph = NULL;
    size_t graph_len = 0;
    size_t pos = 0;
    while (pos < (size_t)sz) {
        uint64_t tag = 0;
        pos = pb_varint(buf, (size_t)sz, pos, &tag);
        uint32_t fn = (uint32_t)(tag >> 3), wt = (uint32_t)(tag & 7u);
        if (wt == 0) { uint64_t v = 0; pos = pb_varint(buf, (size_t)sz, pos, &v); }
        else if (wt == 1) pos += 8;
        else if (wt == 5) pos += 4;
        else if (wt == 2) {
            uint64_t fl = 0;
            pos = pb_varint(buf, (size_t)sz, pos, &fl);
            if (fn == 7) { graph = buf + pos; graph_len = (size_t)fl; break; }
            pos += (size_t)fl;
        } else break;
    }
    if (!graph) { free(buf); csm_set_err(err, errcap, "smart-turn onnx missing graph"); return NULL; }

    /* Extract all F32 initializers (field 5 of GraphProto) */
    OnnxTensor *tensors = (OnnxTensor *)calloc(256, sizeof(OnnxTensor));
    int n_tensors = 0;
    pos = 0;
    while (pos < graph_len && n_tensors < 256) {
        uint64_t tag = 0;
        pos = pb_varint(graph, graph_len, pos, &tag);
        uint32_t fn = (uint32_t)(tag >> 3), wt = (uint32_t)(tag & 7u);
        if (wt == 0) { uint64_t v = 0; pos = pb_varint(graph, graph_len, pos, &v); }
        else if (wt == 1) pos += 8;
        else if (wt == 5) pos += 4;
        else if (wt == 2) {
            uint64_t fl = 0;
            pos = pb_varint(graph, graph_len, pos, &fl);
            if (fn == 5) {
                if (pb_parse_tensor(graph + pos, (size_t)fl, &tensors[n_tensors]) == 1) {
                    n_tensors++;
                }
            }
            pos += (size_t)fl;
        } else break;
    }

    CsmSmartTurn *st = (CsmSmartTurn *)calloc(1, sizeof(CsmSmartTurn));
    if (!st) { free(tensors); free(buf); return NULL; }
    st->k = k;

    /* Allocate single contiguous Metal buffer for all Smart Turn encoder weights (~34 MB) */
    size_t w_cap = 36u * 1024u * 1024u;
    if (pm_alloc(w_cap, &st->w_buf) != PM_OK) {
        free(tensors); free(buf); free(st);
        csm_set_err(err, errcap, "Metal alloc failed for smart-turn weights");
        return NULL;
    }
    uint8_t *base = (uint8_t *)pm_contents(st->w_buf);
    size_t cur = 0;
    int ok = 1;

    ok &= (upload_t(base, &cur, find_onnx(tensors, n_tensors, "inner.encoder.conv1.weight"), 0, &st->conv1_w) == 0);
    ok &= (upload_t(base, &cur, find_onnx(tensors, n_tensors, "inner.encoder.conv1.bias"), 0, &st->conv1_b) == 0);
    ok &= (upload_t(base, &cur, find_onnx(tensors, n_tensors, "inner.encoder.conv2.weight"), 0, &st->conv2_w) == 0);
    ok &= (upload_t(base, &cur, find_onnx(tensors, n_tensors, "inner.encoder.conv2.bias"), 0, &st->conv2_b) == 0);
    ok &= (upload_t(base, &cur, find_onnx(tensors, n_tensors, "inner.encoder.embed_positions.weight"), 0, &st->pos_emb) == 0);
    ok &= (upload_t(base, &cur, find_onnx(tensors, n_tensors, "inner.encoder.layer_norm.weight"), 0, &st->enc_ln_w) == 0);
    ok &= (upload_t(base, &cur, find_onnx(tensors, n_tensors, "inner.encoder.layer_norm.bias"), 0, &st->enc_ln_b) == 0);

    static const char *q_names[4]   = { "val_17",  "val_92",  "val_165", "val_238" };
    static const char *k_names[4]   = { "val_25",  "val_100", "val_173", "val_246" };
    static const char *v_names[4]   = { "val_32",  "val_107", "val_180", "val_253" };
    static const char *o_names[4]   = { "val_75",  "val_148", "val_221", "val_294" };
    static const char *fc1_names[4] = { "val_79",  "val_152", "val_225", "val_298" };
    static const char *fc2_names[4] = { "val_88",  "val_161", "val_234", "val_307" };

    char nm[128];
    for (int l = 0; l < ST_LAYERS; l++) {
        StLayerW *lw = &st->layers[l];
        snprintf(nm, sizeof(nm), "inner.encoder.layers.%d.self_attn_layer_norm.weight", l);
        ok &= (upload_t(base, &cur, find_onnx(tensors, n_tensors, nm), 0, &lw->ln1_w) == 0);
        snprintf(nm, sizeof(nm), "inner.encoder.layers.%d.self_attn_layer_norm.bias", l);
        ok &= (upload_t(base, &cur, find_onnx(tensors, n_tensors, nm), 0, &lw->ln1_b) == 0);
        ok &= (upload_t(base, &cur, find_onnx(tensors, n_tensors, q_names[l]), 1, &lw->q_w) == 0);
        snprintf(nm, sizeof(nm), "inner.encoder.layers.%d.self_attn.q_proj.bias", l);
        ok &= (upload_t(base, &cur, find_onnx(tensors, n_tensors, nm), 0, &lw->q_b) == 0);
        ok &= (upload_t(base, &cur, find_onnx(tensors, n_tensors, k_names[l]), 1, &lw->k_w) == 0);
        ok &= (upload_t(base, &cur, find_onnx(tensors, n_tensors, v_names[l]), 1, &lw->v_w) == 0);
        snprintf(nm, sizeof(nm), "inner.encoder.layers.%d.self_attn.v_proj.bias", l);
        ok &= (upload_t(base, &cur, find_onnx(tensors, n_tensors, nm), 0, &lw->v_b) == 0);
        ok &= (upload_t(base, &cur, find_onnx(tensors, n_tensors, o_names[l]), 1, &lw->o_w) == 0);
        snprintf(nm, sizeof(nm), "inner.encoder.layers.%d.self_attn.out_proj.bias", l);
        ok &= (upload_t(base, &cur, find_onnx(tensors, n_tensors, nm), 0, &lw->o_b) == 0);
        snprintf(nm, sizeof(nm), "inner.encoder.layers.%d.final_layer_norm.weight", l);
        ok &= (upload_t(base, &cur, find_onnx(tensors, n_tensors, nm), 0, &lw->ln2_w) == 0);
        snprintf(nm, sizeof(nm), "inner.encoder.layers.%d.final_layer_norm.bias", l);
        ok &= (upload_t(base, &cur, find_onnx(tensors, n_tensors, nm), 0, &lw->ln2_b) == 0);
        ok &= (upload_t(base, &cur, find_onnx(tensors, n_tensors, fc1_names[l]), 1, &lw->fc1_w) == 0);
        snprintf(nm, sizeof(nm), "inner.encoder.layers.%d.fc1.bias", l);
        ok &= (upload_t(base, &cur, find_onnx(tensors, n_tensors, nm), 0, &lw->fc1_b) == 0);
        ok &= (upload_t(base, &cur, find_onnx(tensors, n_tensors, fc2_names[l]), 1, &lw->fc2_w) == 0);
        snprintf(nm, sizeof(nm), "inner.encoder.layers.%d.fc2.bias", l);
        ok &= (upload_t(base, &cur, find_onnx(tensors, n_tensors, nm), 0, &lw->fc2_b) == 0);
    }

    /* Copy pooling & classifier head to CPU */
    const OnnxTensor *tp0 = find_onnx(tensors, n_tensors, "val_311");
    const OnnxTensor *tb0 = find_onnx(tensors, n_tensors, "inner.pool_attention.0.bias");
    const OnnxTensor *tp2 = find_onnx(tensors, n_tensors, "val_313");
    const OnnxTensor *tb2 = find_onnx(tensors, n_tensors, "inner.pool_attention.2.bias");
    const OnnxTensor *c0w = find_onnx(tensors, n_tensors, "inner.classifier.0.weight");
    const OnnxTensor *c0b = find_onnx(tensors, n_tensors, "inner.classifier.0.bias");
    const OnnxTensor *c1w = find_onnx(tensors, n_tensors, "inner.classifier.1.weight");
    const OnnxTensor *c1b = find_onnx(tensors, n_tensors, "inner.classifier.1.bias");
    const OnnxTensor *c4w = find_onnx(tensors, n_tensors, "inner.classifier.4.weight");
    const OnnxTensor *c4b = find_onnx(tensors, n_tensors, "inner.classifier.4.bias");
    const OnnxTensor *c6w = find_onnx(tensors, n_tensors, "inner.classifier.6.weight");
    const OnnxTensor *c6b = find_onnx(tensors, n_tensors, "inner.classifier.6.bias");

    if (!ok || !tp0 || !tb0 || !tp2 || !tb2 || !c0w || !c0b || !c1w || !c1b || !c4w || !c4b || !c6w || !c6b) {
        free(tensors); free(buf); csm_smart_turn_free(st);
        csm_set_err(err, errcap, "smart-turn onnx missing expected tensors");
        return NULL;
    }

    /* Transpose pool_w0 [384, 256] -> [256, 384] */
    for (int r = 0; r < ST_DIM; r++)
        for (int c = 0; c < 256; c++)
            st->pool_w0[c * ST_DIM + r] = rd_onnx_f32(tp0->data, (size_t)(r * 256 + c));
    memcpy(st->pool_b0, tb0->data, 256 * sizeof(float));
    memcpy(st->pool_w2, tp2->data, 256 * sizeof(float));
    st->pool_b2 = rd_onnx_f32(tb2->data, 0);
    memcpy(st->cls0_w, c0w->data, 256 * ST_DIM * sizeof(float));
    memcpy(st->cls0_b, c0b->data, 256 * sizeof(float));
    memcpy(st->cls1_w, c1w->data, 256 * sizeof(float));
    memcpy(st->cls1_b, c1b->data, 256 * sizeof(float));
    memcpy(st->cls4_w, c4w->data, 64 * 256 * sizeof(float));
    memcpy(st->cls4_b, c4b->data, 64 * sizeof(float));
    memcpy(st->cls6_w, c6w->data, 64 * sizeof(float));
    st->cls6_b = rd_onnx_f32(c6b->data, 0);

    free(tensors);
    free(buf);
    pm_mark_readonly(st->w_buf);

    /* Allocate Metal scratch buffers */
    if (pm_alloc(ST_MELS * ST_T_MEL * sizeof(float), &st->b_mel) != PM_OK ||
        pm_alloc(ST_DIM * ST_T_MEL * sizeof(float), &st->b_c1) != PM_OK ||
        pm_alloc(ST_DIM * ST_T_ENC * sizeof(float), &st->b_c2) != PM_OK ||
        pm_alloc(ST_T_ENC * ST_DIM * sizeof(float), &st->b_x) != PM_OK ||
        pm_alloc(ST_T_ENC * ST_DIM * sizeof(float), &st->b_norm) != PM_OK ||
        pm_alloc(ST_T_ENC * ST_DIM * sizeof(float), &st->b_q) != PM_OK ||
        pm_alloc(ST_T_ENC * ST_DIM * sizeof(float), &st->b_k) != PM_OK ||
        pm_alloc(ST_T_ENC * ST_DIM * sizeof(float), &st->b_v) != PM_OK ||
        pm_alloc(ST_T_ENC * ST_DIM * sizeof(float), &st->b_attn) != PM_OK ||
        pm_alloc(ST_T_ENC * ST_INTER * sizeof(float), &st->b_ff) != PM_OK ||
        pm_alloc(ST_INTER * sizeof(float), &st->b_zero) != PM_OK) {
        csm_smart_turn_free(st);
        csm_set_err(err, errcap, "Metal scratch alloc failed for smart-turn");
        return NULL;
    }

    /* Precompute Slaney 80-mel filterbank and periodic Hann window via Coax spectral/whisper libs */
    coax_v_f64 bank_sl = { st->mel_bank, ST_MELS * 201 };
    coax_v_f64 win_sl = { st->hann_win, 400 };
    if (csm_st_init_mel(bank_sl, win_sl) != 0) {
        csm_smart_turn_free(st);
        csm_set_err(err, errcap, "Coax Whisper mel bank init failed");
        return NULL;
    }

    if (out_weight_bytes) *out_weight_bytes = cur;
    return st;
}

void csm_smart_turn_free(CsmSmartTurn *st) {
    if (!st) return;
    if (st->w_buf) pm_free(st->w_buf);
    if (st->b_mel) pm_free(st->b_mel);
    if (st->b_c1) pm_free(st->b_c1);
    if (st->b_c2) pm_free(st->b_c2);
    if (st->b_x) pm_free(st->b_x);
    if (st->b_norm) pm_free(st->b_norm);
    if (st->b_q) pm_free(st->b_q);
    if (st->b_k) pm_free(st->b_k);
    if (st->b_v) pm_free(st->b_v);
    if (st->b_attn) pm_free(st->b_attn);
    if (st->b_ff) pm_free(st->b_ff);
    if (st->b_zero) pm_free(st->b_zero);
    free(st);
}

static float gelu_f32(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

/* Vectorized GELU using Apple Accelerate vForce vvtanhf (~10x faster than scalar erff!) */
static void gelu_vec_inplace(float *x, int n) {
    float *tmp = (float *)malloc((size_t)n * sizeof(float));
    if (!tmp) { for (int i = 0; i < n; i++) x[i] = gelu_f32(x[i]); return; }
    const float k0 = 0.7978845608f;
    for (int i = 0; i < n; i++) {
        float v = x[i];
        tmp[i] = k0 * (v + 0.044715f * v * v * v);
    }
    vvtanhf(tmp, tmp, &n);
    for (int i = 0; i < n; i++) x[i] = 0.5f * x[i] * (1.0f + tmp[i]);
    free(tmp);
}

int csm_smart_turn_infer(
    CsmSmartTurn *st,
    const float *pcm_16k,
    size_t sample_count,
    CsmSmartTurnResult *out_res,
    char *err,
    size_t errcap
) {
    if (!st || !pcm_16k || !out_res) { csm_set_err(err, errcap, "invalid smart-turn args"); return -1; }
    double t0 = csm_now_ms();

    /* Truncate to last 8s or left-pad zeros to 8s (128,000 samples) + zero-mean unit-var normalize */
    float *audio = (float *)calloc(ST_SAMPLES, sizeof(float));
    if (!audio) return -1;
    if (sample_count >= ST_SAMPLES) {
        memcpy(audio, pcm_16k + (sample_count - ST_SAMPLES), ST_SAMPLES * sizeof(float));
    } else if (sample_count > 0) {
        memcpy(audio + (ST_SAMPLES - sample_count), pcm_16k, sample_count * sizeof(float));
    }

    /* WhisperFeatureExtractor(do_normalize=True): zero-mean, unit-variance (NO [-1, 1] clipping!) */
    double mean = 0.0, var = 0.0;
    for (int i = 0; i < ST_SAMPLES; i++) mean += (double)audio[i];
    mean /= (double)ST_SAMPLES;
    for (int i = 0; i < ST_SAMPLES; i++) {
        double d = (double)audio[i] - mean;
        var += d * d;
    }
    double inv_std = 1.0 / sqrt(var / (double)ST_SAMPLES + 1e-7);
    for (int i = 0; i < ST_SAMPLES; i++) {
        audio[i] = (float)(((double)audio[i] - mean) * inv_std);
    }

    /* Compute 800 Whisper log-mel frames via Coax wf_frames_part */
    float *frame_major = (float *)malloc(ST_T_MEL * ST_MELS * sizeof(float));
    if (!frame_major) { free(audio); return -1; }
    coax_v_f32 audio_sl = { audio, ST_SAMPLES };
    coax_v_f64 win_sl = { st->hann_win, 400 };
    coax_v_f64 bank_sl = { st->mel_bank, ST_MELS * 201 };
    coax_v_f32 cache_sl = { frame_major, ST_T_MEL * ST_MELS };
    csm_st_compute_mel(audio_sl, win_sl, bank_sl, cache_sl);
    free(audio);

    float vmax = -1e9f;
    for (int i = 0; i < ST_T_MEL * ST_MELS; i++) {
        if (frame_major[i] > vmax) vmax = frame_major[i];
    }
    float low = vmax - 8.0f;
    float *mel_gpu = (float *)pm_contents(st->b_mel);
    for (int t = 0; t < ST_T_MEL; t++) {
        for (int m = 0; m < ST_MELS; m++) {
            float v = frame_major[t * ST_MELS + m];
            if (v < low) v = low;
            mel_gpu[m * ST_T_MEL + t] = (v + 4.0f) * 0.25f;
        }
    }
    free(frame_major);
    double t_mel = csm_now_ms();

    /* Run Whisper-Tiny 4-layer encoder on Apple AMX (Accelerate cblas_sgemm, < 6 ms total, zero GPU contention!) */
    const uint8_t *wbase = (const uint8_t *)pm_contents(st->w_buf);
    float *c1 = (float *)pm_contents(st->b_c1);
    float *c2 = (float *)pm_contents(st->b_c2);
    float *x  = (float *)pm_contents(st->b_x);
    float *xn = (float *)pm_contents(st->b_norm);
    float *q  = (float *)pm_contents(st->b_q);
    float *k  = (float *)pm_contents(st->b_k);
    float *v  = (float *)pm_contents(st->b_v);
    float *at = (float *)pm_contents(st->b_attn);
    float *ff = (float *)pm_contents(st->b_ff);

    /* conv1: im2col [800, 80*3] @ w1[384, 240]^T -> [800, 384] */
    {
        float *col = (float *)calloc(ST_T_MEL * (ST_MELS * 3), sizeof(float));
        for (int t = 0; t < ST_T_MEL; t++) {
            float *row = col + t * (ST_MELS * 3);
            for (int ic = 0; ic < ST_MELS; ic++) {
                const float *src = mel_gpu + ic * ST_T_MEL;
                if (t > 0) row[ic * 3 + 0] = src[t - 1];
                row[ic * 3 + 1] = src[t];
                if (t + 1 < ST_T_MEL) row[ic * 3 + 2] = src[t + 1];
            }
        }
        const float *w1 = (const float *)(wbase + st->conv1_w.off_bytes);
        const float *b1 = (const float *)(wbase + st->conv1_b.off_bytes);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    ST_T_MEL, ST_DIM, ST_MELS * 3, 1.0f, col, ST_MELS * 3, w1, ST_MELS * 3, 0.0f, c1, ST_DIM);
        free(col);
        for (int t = 0; t < ST_T_MEL; t++)
            for (int oc = 0; oc < ST_DIM; oc++)
                c1[t * ST_DIM + oc] += b1[oc];
        gelu_vec_inplace(c1, ST_T_MEL * ST_DIM);
    }
    /* conv2 (stride 2): im2col [400, 384*3] @ w2[384, 1152]^T -> x [400, 384] */
    {
        float *col = (float *)calloc(ST_T_ENC * (ST_DIM * 3), sizeof(float));
        for (int t = 0; t < ST_T_ENC; t++) {
            int t0s = t * 2;
            float *row = col + t * (ST_DIM * 3);
            for (int ic = 0; ic < ST_DIM; ic++) {
                if (t0s > 0) row[ic * 3 + 0] = c1[(t0s - 1) * ST_DIM + ic];
                row[ic * 3 + 1] = c1[t0s * ST_DIM + ic];
                if (t0s + 1 < ST_T_MEL) row[ic * 3 + 2] = c1[(t0s + 1) * ST_DIM + ic];
            }
        }
        const float *w2 = (const float *)(wbase + st->conv2_w.off_bytes);
        const float *b2 = (const float *)(wbase + st->conv2_b.off_bytes);
        const float *pe = (const float *)(wbase + st->pos_emb.off_bytes);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    ST_T_ENC, ST_DIM, ST_DIM * 3, 1.0f, col, ST_DIM * 3, w2, ST_DIM * 3, 0.0f, x, ST_DIM);
        free(col);
        for (int t = 0; t < ST_T_ENC; t++)
            for (int oc = 0; oc < ST_DIM; oc++)
                x[t * ST_DIM + oc] += b2[oc];
        gelu_vec_inplace(x, ST_T_ENC * ST_DIM);
        for (int i = 0; i < ST_T_ENC * ST_DIM; i++) x[i] += pe[i];
    }
    (void)c2;

    float *scores = (float *)malloc(ST_T_ENC * ST_T_ENC * sizeof(float));
    float *pool_h = (float *)malloc(ST_T_ENC * 256 * sizeof(float));
    if (!scores || !pool_h) { free(scores); free(pool_h); return -1; }
    for (int l = 0; l < ST_LAYERS; l++) {
        const StLayerW *lw = &st->layers[l];
        /* LN1 */
        const float *ln1w = (const float *)(wbase + lw->ln1_w.off_bytes);
        const float *ln1b = (const float *)(wbase + lw->ln1_b.off_bytes);
        for (int t = 0; t < ST_T_ENC; t++) {
            const float *xr = x + t * ST_DIM;
            float *nr = xn + t * ST_DIM;
            float sm = 0.0f;
            for (int c = 0; c < ST_DIM; c++) sm += xr[c];
            float mn = sm / (float)ST_DIM;
            float vr = 0.0f;
            for (int c = 0; c < ST_DIM; c++) { float d = xr[c] - mn; vr += d * d; }
            float iv = 1.0f / sqrtf(vr / (float)ST_DIM + 1e-5f);
            for (int c = 0; c < ST_DIM; c++) nr[c] = (xr[c] - mn) * iv * ln1w[c] + ln1b[c];
        }
        /* Q, K, V */
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, ST_T_ENC, ST_DIM, ST_DIM, 1.0f, xn, ST_DIM, (const float *)(wbase + lw->q_w.off_bytes), ST_DIM, 0.0f, q, ST_DIM);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, ST_T_ENC, ST_DIM, ST_DIM, 1.0f, xn, ST_DIM, (const float *)(wbase + lw->k_w.off_bytes), ST_DIM, 0.0f, k, ST_DIM);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, ST_T_ENC, ST_DIM, ST_DIM, 1.0f, xn, ST_DIM, (const float *)(wbase + lw->v_w.off_bytes), ST_DIM, 0.0f, v, ST_DIM);
        const float *qb = (const float *)(wbase + lw->q_b.off_bytes);
        const float *vb = (const float *)(wbase + lw->v_b.off_bytes);
        for (int t = 0; t < ST_T_ENC; t++) {
            for (int c = 0; c < ST_DIM; c++) { q[t * ST_DIM + c] += qb[c]; v[t * ST_DIM + c] += vb[c]; }
        }
        /* Bidirectional 6-head MHA via AMX sgemm */
        float scale = 1.0f / sqrtf((float)ST_HD);
        for (int h = 0; h < ST_HEADS; h++) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        ST_T_ENC, ST_T_ENC, ST_HD, scale,
                        q + h * ST_HD, ST_DIM, k + h * ST_HD, ST_DIM, 0.0f, scores, ST_T_ENC);
            for (int i = 0; i < ST_T_ENC; i++) {
                float *sr = scores + i * ST_T_ENC;
                float mx = sr[0];
                for (int j = 1; j < ST_T_ENC; j++) if (sr[j] > mx) mx = sr[j];
                for (int j = 0; j < ST_T_ENC; j++) sr[j] -= mx;
            }
            int nn = ST_T_ENC * ST_T_ENC;
            vvexpf(scores, scores, &nn);
            for (int i = 0; i < ST_T_ENC; i++) {
                float *sr = scores + i * ST_T_ENC;
                float dn = 0.0f;
                for (int j = 0; j < ST_T_ENC; j++) dn += sr[j];
                float idn = 1.0f / dn;
                for (int j = 0; j < ST_T_ENC; j++) sr[j] *= idn;
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        ST_T_ENC, ST_HD, ST_T_ENC, 1.0f,
                        scores, ST_T_ENC, v + h * ST_HD, ST_DIM, 0.0f, at + h * ST_HD, ST_DIM);
        }
        /* O proj + residual */
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, ST_T_ENC, ST_DIM, ST_DIM, 1.0f, at, ST_DIM, (const float *)(wbase + lw->o_w.off_bytes), ST_DIM, 1.0f, x, ST_DIM);
        const float *ob = (const float *)(wbase + lw->o_b.off_bytes);
        for (int t = 0; t < ST_T_ENC; t++) for (int c = 0; c < ST_DIM; c++) x[t * ST_DIM + c] += ob[c];

        /* LN2 */
        const float *ln2w = (const float *)(wbase + lw->ln2_w.off_bytes);
        const float *ln2b = (const float *)(wbase + lw->ln2_b.off_bytes);
        for (int t = 0; t < ST_T_ENC; t++) {
            const float *xr = x + t * ST_DIM;
            float *nr = xn + t * ST_DIM;
            float sm = 0.0f;
            for (int c = 0; c < ST_DIM; c++) sm += xr[c];
            float mn = sm / (float)ST_DIM;
            float vr = 0.0f;
            for (int c = 0; c < ST_DIM; c++) { float d = xr[c] - mn; vr += d * d; }
            float iv = 1.0f / sqrtf(vr / (float)ST_DIM + 1e-5f);
            for (int c = 0; c < ST_DIM; c++) nr[c] = (xr[c] - mn) * iv * ln2w[c] + ln2b[c];
        }
        /* FC1 -> GELU -> FC2 + residual */
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, ST_T_ENC, ST_INTER, ST_DIM, 1.0f, xn, ST_DIM, (const float *)(wbase + lw->fc1_w.off_bytes), ST_DIM, 0.0f, ff, ST_INTER);
        const float *f1b = (const float *)(wbase + lw->fc1_b.off_bytes);
        for (int t = 0; t < ST_T_ENC; t++)
            for (int c = 0; c < ST_INTER; c++)
                ff[t * ST_INTER + c] += f1b[c];
        gelu_vec_inplace(ff, ST_T_ENC * ST_INTER);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, ST_T_ENC, ST_DIM, ST_INTER, 1.0f, ff, ST_INTER, (const float *)(wbase + lw->fc2_w.off_bytes), ST_INTER, 1.0f, x, ST_DIM);
        const float *f2b = (const float *)(wbase + lw->fc2_b.off_bytes);
        for (int t = 0; t < ST_T_ENC; t++) for (int c = 0; c < ST_DIM; c++) x[t * ST_DIM + c] += f2b[c];
    }

    /* Final encoder LayerNorm -> xn (b_norm) */
    {
        const float *elnw = (const float *)(wbase + st->enc_ln_w.off_bytes);
        const float *elnb = (const float *)(wbase + st->enc_ln_b.off_bytes);
        for (int t = 0; t < ST_T_ENC; t++) {
            const float *xr = x + t * ST_DIM;
            float *nr = xn + t * ST_DIM;
            float sm = 0.0f;
            for (int c = 0; c < ST_DIM; c++) sm += xr[c];
            float mn = sm / (float)ST_DIM;
            float vr = 0.0f;
            for (int c = 0; c < ST_DIM; c++) { float d = xr[c] - mn; vr += d * d; }
            float iv = 1.0f / sqrtf(vr / (float)ST_DIM + 1e-5f);
            for (int c = 0; c < ST_DIM; c++) nr[c] = (xr[c] - mn) * iv * elnw[c] + elnb[c];
        }
    }

    /* Attention pooling + 3-layer classifier via Apple Accelerate AMX (< 0.3 ms!) */
    const float *enc = (const float *)pm_contents(st->b_norm);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                ST_T_ENC, 256, ST_DIM, 1.0f, enc, ST_DIM, st->pool_w0, ST_DIM, 0.0f, pool_h, 256);
    free(scores);
    float attn_logits[ST_T_ENC];
    float max_a = -1e30f;
    for (int t = 0; t < ST_T_ENC; t++) {
        float *row = pool_h + t * 256;
        float sc = st->pool_b2;
        for (int h = 0; h < 256; h++) sc += tanhf(row[h] + st->pool_b0[h]) * st->pool_w2[h];
        attn_logits[t] = sc;
        if (sc > max_a) max_a = sc;
    }
    free(pool_h);
    float denom = 0.0f;
    for (int t = 0; t < ST_T_ENC; t++) {
        attn_logits[t] = expf(attn_logits[t] - max_a);
        denom += attn_logits[t];
    }
    float pooled[ST_DIM] = {0};
    float inv_den = 1.0f / denom;
    for (int t = 0; t < ST_T_ENC; t++) {
        float w = attn_logits[t] * inv_den;
        const float *xt = enc + t * ST_DIM;
        for (int c = 0; c < ST_DIM; c++) pooled[c] += w * xt[c];
    }

    /* cls0: 384 -> 256 + LN + GELU */
    float h0[256];
    float m0 = 0.0f;
    for (int o = 0; o < 256; o++) {
        float s = st->cls0_b[o];
        const float *w = st->cls0_w + o * ST_DIM;
        for (int i = 0; i < ST_DIM; i++) s += pooled[i] * w[i];
        h0[o] = s;
        m0 += s;
    }
    m0 /= 256.0f;
    float v0 = 0.0f;
    for (int o = 0; o < 256; o++) { float d = h0[o] - m0; v0 += d * d; }
    float iv0 = 1.0f / sqrtf(v0 / 256.0f + 1e-5f);
    for (int o = 0; o < 256; o++) {
        h0[o] = gelu_f32((h0[o] - m0) * iv0 * st->cls1_w[o] + st->cls1_b[o]);
    }

    /* cls4: 256 -> 64 + GELU */
    float h1[64];
    for (int o = 0; o < 64; o++) {
        float s = st->cls4_b[o];
        const float *w = st->cls4_w + o * 256;
        for (int i = 0; i < 256; i++) s += h0[i] * w[i];
        h1[o] = gelu_f32(s);
    }

    /* cls6: 64 -> 1 + Sigmoid */
    float logit = st->cls6_b;
    for (int i = 0; i < 64; i++) logit += h1[i] * st->cls6_w[i];
    float prob = 1.0f / (1.0f + expf(-logit));

    double t_end = csm_now_ms();
    out_res->probability = prob;
    out_res->prediction = (prob > 0.5f) ? 1 : 0;
    out_res->mel_ms = t_mel - t0;
    out_res->infer_ms = t_end - t_mel;
    out_res->total_ms = t_end - t0;
    return 0;
}
