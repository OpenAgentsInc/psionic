/* Firm reason: 5 (Apple Silicon Metal compute host for psionic-decision-serve). */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include "decision-metal-host.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint32_t T, N, K, add_residual, fmt; } NdGemmParams;
typedef struct { uint32_t T, D; float eps; uint32_t fmt, out_bf16; } NdNormParams;
typedef struct { uint32_t T, T_pad, heads, head_dim, apply_q_scale, orig_max_pos; float llama4_beta, q_attn_scale; } NdRopeParams;
typedef struct { uint32_t T, T_pad, heads, kv_heads, head_dim, layout, state_len; float scale; uint32_t out_bf16; } NdAttnParams;
typedef struct { uint32_t total, out_bf16; } NdSwigluParams;
typedef struct { uint32_t T, D, vocab, fmt, out_f16; } NdEmbedParams;
typedef struct { uint32_t total_cands, D, vocab, fmt; } NdReadoutParams;
typedef struct { uint32_t T, D; float eps; uint32_t gain_fmt, has_res, out_f32_only; } NdResNormI8Params;
typedef struct { uint32_t T, T_pad, heads, kv_heads, head_dim, orig_max_pos; float llama4_beta, q_attn_scale; uint32_t out_f16; } NdRopeQkvI32Params;
typedef struct { uint32_t T, HID; } NdSwigluI32Params;
typedef struct { uint32_t T, D, is_f16; } NdQuantActParams;

typedef struct {
    id<MTLBuffer> attn_norm, wq, wk, wv, wo, ffn_norm, w1, w2, w3;
    /* Native Metal 4 W8A8 per-channel INT8 buffers (used when use_m4_i8 != 0) */
    id<MTLBuffer> wqkv_i8, wqkv_sc, wo_i8, wo_sc, w13_i8, w13_sc, w2_i8, w2_sc;
} NdMetalLayerBufs;

struct NdMetalEngine {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    int has_metal4;
    int use_m4_i8;
    id<MTLComputePipelineState> p_embed;
    id<MTLComputePipelineState> p_rmsnorm;
    id<MTLComputePipelineState> p_gemm;
    id<MTLComputePipelineState> p_gemm_tiled;
    id<MTLComputePipelineState> p_gemm_m4_bf16;
    id<MTLComputePipelineState> p_gemm_m4_q8_0;
    id<MTLComputePipelineState> p_gemm_m4_q4_0;
    id<MTLComputePipelineState> p_gemm_m4_i8_128x64;
    id<MTLComputePipelineState> p_gemm_m4_i8_64x128;
    id<MTLComputePipelineState> p_gemm_m4_i8_48x128;
    id<MTLComputePipelineState> p_gemm_m4_i8_64x64;
    id<MTLComputePipelineState> p_res_rmsnorm_i8;
    id<MTLComputePipelineState> p_rope_qkv_i32;
    id<MTLComputePipelineState> p_quant_act_i8;
    id<MTLComputePipelineState> p_swiglu_i32_i8;
    id<MTLComputePipelineState> p_rope;
    id<MTLComputePipelineState> p_rope_q_f16;
    id<MTLComputePipelineState> p_rope_kv_f16;
    id<MTLComputePipelineState> p_attn;
    id<MTLComputePipelineState> p_attn_flash_m4;
    id<MTLComputePipelineState> p_attn_flash_m4_f16;
    id<MTLComputePipelineState> p_attn_flash_m4_gqa4;
    id<MTLComputePipelineState> p_swiglu;
    id<MTLComputePipelineState> p_readout;
    char dev_name[128];

    NdMetalModelDesc desc;
    id<MTLBuffer> b_embed;
    id<MTLBuffer> b_final_norm;
    id<MTLBuffer> b_lm_head;
    id<MTLBuffer> b_freqs;
    NdMetalLayerBufs *layers;

    int scratch_tokens;
    int scratch_cands;
    id<MTLBuffer> b_tok, b_pos, b_seg;
    id<MTLBuffer> b_x, b_norm, b_norm_bf16;
    id<MTLBuffer> b_q, b_k, b_v, b_q_h, b_k_h, b_v_h;
    id<MTLBuffer> b_attn_o, b_attn_o_bf16, b_gate, b_gate_bf16, b_up;
    id<MTLBuffer> b_act_i8, b_act_sc, b_i32_out;
    id<MTLBuffer> b_rrows, b_cids, b_logits;
};

static void set_err(char *err, size_t cap, const char *msg) {
    if (err && cap > 0) snprintf(err, cap, "%s", msg ? msg : "metal error");
}

static id<MTLComputePipelineState> make_pipe(
    id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name, int required, char *err, size_t errcap
) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        if (required) {
            set_err(err, errcap, [[NSString stringWithFormat:@"missing Metal function %@", name] UTF8String]);
        }
        return nil;
    }
    NSError *nsErr = nil;
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&nsErr];
    if (!ps && required) {
        set_err(err, errcap, nsErr ? [[nsErr localizedDescription] UTF8String] : "pipeline build failed");
        return nil;
    }
    return ps;
}

NdMetalEngine *nd_metal_open(const char *shader_path, char *err, size_t errcap) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { set_err(err, errcap, "no Metal GPU device"); return NULL; }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) { set_err(err, errcap, "failed to create Metal command queue"); return NULL; }

        NSError *nsErr = nil;
        NSString *path = [NSString stringWithUTF8String:shader_path];
        NSString *src = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&nsErr];
        if (!src) {
            set_err(err, errcap, nsErr ? [[nsErr localizedDescription] UTF8String] : "cannot read decision-metal.metal");
            return NULL;
        }
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        int has_metal4 = 0;
#if defined(__MAC_26_0)
        if (@available(macOS 26.0, *)) {
            opts.languageVersion = MTLLanguageVersion4_0;
            has_metal4 = 1;
        }
#endif
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&nsErr];
        if (!lib && has_metal4) {
            /* Fall back gracefully to Metal 3.1 if runtime lacks Metal 4 shader compiler. */
            has_metal4 = 0;
            opts.languageVersion = MTLLanguageVersion3_1;
            nsErr = nil;
            lib = [dev newLibraryWithSource:src options:opts error:&nsErr];
        }
        if (!lib) {
            set_err(err, errcap, nsErr ? [[nsErr localizedDescription] UTF8String] : "Metal shader compile failed");
            return NULL;
        }

        NdMetalEngine *eng = (NdMetalEngine *)calloc(1, sizeof(NdMetalEngine));
        if (!eng) { set_err(err, errcap, "oom"); return NULL; }
        eng->device = dev;
        eng->queue = q;
        eng->lib = lib;
        eng->has_metal4 = has_metal4;
        snprintf(eng->dev_name, sizeof(eng->dev_name), "%s%s",
                 [[dev name] UTF8String], has_metal4 ? " (Metal 4)" : "");

        eng->p_embed      = make_pipe(dev, lib, @"nd_embed", 1, err, errcap);
        eng->p_rmsnorm    = make_pipe(dev, lib, @"nd_rmsnorm", 1, err, errcap);
        eng->p_gemm       = make_pipe(dev, lib, @"nd_gemm", 1, err, errcap);
        eng->p_gemm_tiled = make_pipe(dev, lib, @"nd_gemm_tiled", 1, err, errcap);
        eng->p_rope       = make_pipe(dev, lib, @"nd_rope_half", 1, err, errcap);
        eng->p_rope_q_f16 = make_pipe(dev, lib, @"nd_rope_q_f16", 1, err, errcap);
        eng->p_rope_kv_f16 = make_pipe(dev, lib, @"nd_rope_kv_f16", 1, err, errcap);
        eng->p_attn       = make_pipe(dev, lib, @"nd_attn_decision", 1, err, errcap);
        eng->p_swiglu     = make_pipe(dev, lib, @"nd_swiglu", 1, err, errcap);
        eng->p_readout    = make_pipe(dev, lib, @"nd_readout_cand", 1, err, errcap);
        eng->p_res_rmsnorm_i8 = make_pipe(dev, lib, @"nd_res_rmsnorm_i8", 1, err, errcap);
        eng->p_rope_qkv_i32   = make_pipe(dev, lib, @"nd_rope_qkv_i32", 1, err, errcap);
        eng->p_quant_act_i8   = make_pipe(dev, lib, @"nd_quant_act_i8", 1, err, errcap);
        eng->p_swiglu_i32_i8  = make_pipe(dev, lib, @"nd_swiglu_i32_i8", 1, err, errcap);
        if (has_metal4) {
            eng->p_gemm_m4_bf16      = make_pipe(dev, lib, @"nd_gemm_m4_bf16", 0, err, errcap);
            eng->p_gemm_m4_q8_0      = make_pipe(dev, lib, @"nd_gemm_m4_q8_0", 0, err, errcap);
            eng->p_gemm_m4_q4_0      = make_pipe(dev, lib, @"nd_gemm_m4_q4_0", 0, err, errcap);
            eng->p_gemm_m4_i8_128x64     = make_pipe(dev, lib, @"nd_gemm_m4_i8_128x64_static", 0, err, errcap);
            eng->p_gemm_m4_i8_64x128     = make_pipe(dev, lib, @"nd_gemm_m4_i8_64x128_static", 0, err, errcap);
            eng->p_gemm_m4_i8_48x128     = make_pipe(dev, lib, @"nd_gemm_m4_i8_48x128_static", 0, err, errcap);
            eng->p_gemm_m4_i8_64x64      = make_pipe(dev, lib, @"nd_gemm_m4_i8_raw_64x64", 0, err, errcap);
            eng->p_attn_flash_m4      = make_pipe(dev, lib, @"nd_attn_decision_flash_m4", 0, err, errcap);
            eng->p_attn_flash_m4_f16  = make_pipe(dev, lib, @"nd_attn_decision_flash_m4_f16", 0, err, errcap);
            eng->p_attn_flash_m4_gqa4 = make_pipe(dev, lib, @"nd_attn_decision_flash_m4_gqa4", 0, err, errcap);
            if (!eng->p_gemm_m4_bf16 || !eng->p_gemm_m4_q8_0 || !eng->p_gemm_m4_q4_0 ||
                !eng->p_gemm_m4_i8_128x64 || !eng->p_gemm_m4_i8_64x128 || !eng->p_gemm_m4_i8_48x128 ||
                !eng->p_gemm_m4_i8_64x64 ||
                !eng->p_attn_flash_m4 || !eng->p_attn_flash_m4_f16 || !eng->p_attn_flash_m4_gqa4) {
                eng->has_metal4 = 0;
            }
        }
        if (!eng->p_embed || !eng->p_rmsnorm || !eng->p_gemm || !eng->p_gemm_tiled || !eng->p_rope ||
            !eng->p_rope_q_f16 || !eng->p_rope_kv_f16 || !eng->p_attn || !eng->p_swiglu || !eng->p_readout ||
            !eng->p_res_rmsnorm_i8 || !eng->p_rope_qkv_i32 || !eng->p_quant_act_i8 || !eng->p_swiglu_i32_i8) {
            nd_metal_close(eng);
            return NULL;
        }
        return eng;
    }
}

void nd_metal_close(NdMetalEngine *eng) {
    if (!eng) return;
    @autoreleasepool {
        if (eng->layers) {
            for (int l = 0; l < eng->desc.layers; l++) {
                eng->layers[l].attn_norm = nil;
                eng->layers[l].wq = nil;
                eng->layers[l].wk = nil;
                eng->layers[l].wv = nil;
                eng->layers[l].wo = nil;
                eng->layers[l].ffn_norm = nil;
                eng->layers[l].w1 = nil;
                eng->layers[l].w2 = nil;
                eng->layers[l].w3 = nil;
                eng->layers[l].wqkv_i8 = nil; eng->layers[l].wqkv_sc = nil;
                eng->layers[l].wo_i8 = nil;   eng->layers[l].wo_sc = nil;
                eng->layers[l].w13_i8 = nil;  eng->layers[l].w13_sc = nil;
                eng->layers[l].w2_i8 = nil;   eng->layers[l].w2_sc = nil;
            }
            free(eng->layers);
        }
        eng->b_embed = nil; eng->b_final_norm = nil; eng->b_lm_head = nil; eng->b_freqs = nil;
        eng->b_tok = nil; eng->b_pos = nil; eng->b_seg = nil;
        eng->b_x = nil; eng->b_norm = nil; eng->b_norm_bf16 = nil;
        eng->b_q = nil; eng->b_k = nil; eng->b_v = nil;
        eng->b_q_h = nil; eng->b_k_h = nil; eng->b_v_h = nil;
        eng->b_attn_o = nil; eng->b_attn_o_bf16 = nil;
        eng->b_gate = nil; eng->b_gate_bf16 = nil; eng->b_up = nil;
        eng->b_act_i8 = nil; eng->b_act_sc = nil; eng->b_i32_out = nil;
        eng->b_rrows = nil; eng->b_cids = nil; eng->b_logits = nil;
        eng->p_embed = nil; eng->p_rmsnorm = nil; eng->p_gemm = nil; eng->p_gemm_tiled = nil;
        eng->p_gemm_m4_bf16 = nil; eng->p_gemm_m4_q8_0 = nil; eng->p_gemm_m4_q4_0 = nil;
        eng->p_gemm_m4_i8_128x64 = nil; eng->p_gemm_m4_i8_64x128 = nil;
        eng->p_gemm_m4_i8_48x128 = nil; eng->p_gemm_m4_i8_64x64 = nil;
        eng->p_res_rmsnorm_i8 = nil; eng->p_rope_qkv_i32 = nil;
        eng->p_quant_act_i8 = nil; eng->p_swiglu_i32_i8 = nil;
        eng->p_rope = nil; eng->p_rope_q_f16 = nil; eng->p_rope_kv_f16 = nil;
        eng->p_attn = nil; eng->p_attn_flash_m4 = nil; eng->p_attn_flash_m4_f16 = nil; eng->p_attn_flash_m4_gqa4 = nil; eng->p_swiglu = nil; eng->p_readout = nil;
        eng->lib = nil; eng->queue = nil; eng->device = nil;
        free(eng);
    }
}

const char *nd_metal_device_name(const NdMetalEngine *eng) {
    return eng ? eng->dev_name : "none";
}

static id<MTLBuffer> upload_buf(id<MTLDevice> dev, const void *src, size_t bytes) {
    if (bytes == 0) bytes = 4;
    return [dev newBufferWithBytes:src length:bytes options:MTLResourceStorageModeShared];
}

static size_t linear_matrix_bytes(size_t rows, size_t cols, int fmt) {
    if (fmt == 1) return rows * cols * 4;
    if (fmt == 2) return rows * (cols / 32) * 34; /* Q8_0 */
    if (fmt == 3) return rows * (cols / 32) * 18; /* Q4_0 */
    return rows * cols * 2; /* BF16 */
}

static inline float nd_fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (uint32_t)(h >> 10) & 0x1fu;
    uint32_t m = (uint32_t)(h & 0x03ffu);
    uint32_t u;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            int shift = 0;
            while ((m & 0x0400u) == 0u) { m <<= 1; shift++; }
            m &= 0x03ffu;
            u = s | ((uint32_t)(127 - 14 - shift) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + (127u - 15u)) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* Repack a Q8_0 matrix [rows, cols] into contiguous per-channel int8_t [rows, cols] + float scale [rows] at row_off. */
static void repack_q8_0_to_perchan(
    const void *q8_src, size_t rows, size_t cols,
    int8_t *dst_i8, float *dst_sc, size_t row_off
) {
    size_t nb = cols / 32;
    const uint8_t *src = (const uint8_t *)q8_src;
    dispatch_apply(rows, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
        const uint8_t *row_p = src + (r * nb) * 34u;
        float row_amax = 0.0f;
        for (size_t b = 0; b < nb; b++) {
            const uint8_t *bp = row_p + b * 34u;
            uint16_t d16;
            memcpy(&d16, bp, 2);
            float d = fabsf(nd_fp16_to_f32(d16));
            const int8_t *qs = (const int8_t *)(bp + 2u);
            int qmax = 0;
            for (int i = 0; i < 32; i++) {
                int aq = qs[i] < 0 ? -qs[i] : qs[i];
                if (aq > qmax) qmax = aq;
            }
            float bmax = d * (float)qmax;
            if (bmax > row_amax) row_amax = bmax;
        }
        float sc = row_amax * (1.0f / 127.0f);
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        dst_sc[row_off + r] = sc;
        int8_t *out = dst_i8 + (row_off + r) * cols;
        for (size_t b = 0; b < nb; b++) {
            const uint8_t *bp = row_p + b * 34u;
            uint16_t d16;
            memcpy(&d16, bp, 2);
            float ratio = nd_fp16_to_f32(d16) * inv;
            const int8_t *qs = (const int8_t *)(bp + 2u);
            for (int i = 0; i < 32; i++) {
                int q = (int)lrintf((float)qs[i] * ratio);
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                out[b * 32u + (size_t)i] = (int8_t)q;
            }
        }
    });
}

static int ensure_scratch(NdMetalEngine *eng, int n_tokens, int total_cands, char *err, size_t errcap);

int nd_metal_load_weights(
    NdMetalEngine *eng,
    const NdMetalModelDesc *desc,
    const void *embed_tokens,
    const NdMetalLayerPtrs *layers,
    const void *final_norm,
    const void *lm_head,
    const float *rope_freqs,
    char *err,
    size_t errcap
) {
    if (!eng || !desc) { set_err(err, errcap, "invalid args"); return -1; }
    @autoreleasepool {
        eng->desc = *desc;
        size_t eb = desc->is_f32 ? 4 : 2;
        int lfmt = desc->linear_fmt;
        size_t d = (size_t)desc->width;
        size_t qdim = (size_t)desc->heads * (size_t)desc->head_dim;
        size_t kvdim = (size_t)desc->kv_heads * (size_t)desc->head_dim;
        size_t h = (size_t)desc->hidden;
        size_t v = (size_t)desc->vocab;

        eng->b_embed      = upload_buf(eng->device, embed_tokens, v * d * eb);
        eng->b_final_norm = upload_buf(eng->device, final_norm, d * eb);
        eng->b_lm_head    = upload_buf(eng->device, lm_head, v * d * eb);
        eng->b_freqs      = upload_buf(eng->device, rope_freqs, ((size_t)desc->head_dim / 2) * sizeof(float));
        if (!eng->b_embed || !eng->b_final_norm || !eng->b_lm_head || !eng->b_freqs) {
            set_err(err, errcap, "Metal weight buffer allocation failed");
            return -1;
        }
        eng->layers = (NdMetalLayerBufs *)calloc((size_t)desc->layers, sizeof(NdMetalLayerBufs));
        if (!eng->layers) { set_err(err, errcap, "oom"); return -1; }
        eng->use_m4_i8 = (eng->has_metal4 && lfmt == 2 &&
                          (d & 31u) == 0u && (qdim & 31u) == 0u && (kvdim & 31u) == 0u && (h & 31u) == 0u);
        for (int l = 0; l < desc->layers; l++) {
            eng->layers[l].attn_norm = upload_buf(eng->device, layers[l].attn_norm, d * eb);
            eng->layers[l].ffn_norm  = upload_buf(eng->device, layers[l].ffn_norm, d * eb);
            if (eng->use_m4_i8) {
                size_t qkv_rows = qdim + 2u * kvdim;
                size_t gu_rows = 2u * h;
                MTLResourceOptions opt = MTLResourceStorageModeShared;
                eng->layers[l].wqkv_i8 = [eng->device newBufferWithLength:qkv_rows * d options:opt];
                eng->layers[l].wqkv_sc = [eng->device newBufferWithLength:qkv_rows * sizeof(float) options:opt];
                eng->layers[l].wo_i8   = [eng->device newBufferWithLength:d * qdim options:opt];
                eng->layers[l].wo_sc   = [eng->device newBufferWithLength:d * sizeof(float) options:opt];
                eng->layers[l].w13_i8  = [eng->device newBufferWithLength:gu_rows * d options:opt];
                eng->layers[l].w13_sc  = [eng->device newBufferWithLength:gu_rows * sizeof(float) options:opt];
                eng->layers[l].w2_i8   = [eng->device newBufferWithLength:d * h options:opt];
                eng->layers[l].w2_sc   = [eng->device newBufferWithLength:d * sizeof(float) options:opt];
                if (!eng->layers[l].attn_norm || !eng->layers[l].ffn_norm ||
                    !eng->layers[l].wqkv_i8 || !eng->layers[l].wqkv_sc ||
                    !eng->layers[l].wo_i8   || !eng->layers[l].wo_sc ||
                    !eng->layers[l].w13_i8  || !eng->layers[l].w13_sc ||
                    !eng->layers[l].w2_i8   || !eng->layers[l].w2_sc) {
                    set_err(err, errcap, "Metal INT8 layer weight buffer allocation failed");
                    return -1;
                }
                int8_t *qkv_p = (int8_t *)[eng->layers[l].wqkv_i8 contents];
                float  *qkv_s = (float  *)[eng->layers[l].wqkv_sc contents];
                repack_q8_0_to_perchan(layers[l].wq, qdim,  d, qkv_p, qkv_s, 0);
                repack_q8_0_to_perchan(layers[l].wk, kvdim, d, qkv_p, qkv_s, qdim);
                repack_q8_0_to_perchan(layers[l].wv, kvdim, d, qkv_p, qkv_s, qdim + kvdim);
                repack_q8_0_to_perchan(layers[l].wo, d, qdim,
                                       (int8_t *)[eng->layers[l].wo_i8 contents],
                                       (float  *)[eng->layers[l].wo_sc contents], 0);
                int8_t *gu_p = (int8_t *)[eng->layers[l].w13_i8 contents];
                float  *gu_s = (float  *)[eng->layers[l].w13_sc contents];
                repack_q8_0_to_perchan(layers[l].w1, h, d, gu_p, gu_s, 0);
                repack_q8_0_to_perchan(layers[l].w3, h, d, gu_p, gu_s, h);
                repack_q8_0_to_perchan(layers[l].w2, d, h,
                                       (int8_t *)[eng->layers[l].w2_i8 contents],
                                       (float  *)[eng->layers[l].w2_sc contents], 0);
            } else {
                eng->layers[l].wq = upload_buf(eng->device, layers[l].wq, linear_matrix_bytes(qdim, d, lfmt));
                eng->layers[l].wk = upload_buf(eng->device, layers[l].wk, linear_matrix_bytes(kvdim, d, lfmt));
                eng->layers[l].wv = upload_buf(eng->device, layers[l].wv, linear_matrix_bytes(kvdim, d, lfmt));
                eng->layers[l].wo = upload_buf(eng->device, layers[l].wo, linear_matrix_bytes(d, qdim, lfmt));
                eng->layers[l].w1 = upload_buf(eng->device, layers[l].w1, linear_matrix_bytes(h, d, lfmt));
                eng->layers[l].w2 = upload_buf(eng->device, layers[l].w2, linear_matrix_bytes(d, h, lfmt));
                eng->layers[l].w3 = upload_buf(eng->device, layers[l].w3, linear_matrix_bytes(h, d, lfmt));
                if (!eng->layers[l].attn_norm || !eng->layers[l].wq || !eng->layers[l].wk ||
                    !eng->layers[l].wv || !eng->layers[l].wo || !eng->layers[l].ffn_norm ||
                    !eng->layers[l].w1 || !eng->layers[l].w2 || !eng->layers[l].w3) {
                    set_err(err, errcap, "Metal layer weight buffer allocation failed");
                    return -1;
                }
            }
        }
        if (desc->width >= 1024) {
            /* Pre-allocate 2K-token Private GPU scratch at load time so first 1K/2K requests hit zero page-fault stalls. */
            if (ensure_scratch(eng, 2048, 256, err, errcap) != 0) return -1;
        }
        return 0;
    }
}

static int ensure_scratch(NdMetalEngine *eng, int n_tokens, int total_cands, char *err, size_t errcap) {
    int need_pad = ((n_tokens + 127) & ~127);
    if (need_pad > eng->scratch_tokens) {
        int min_cap = eng->desc.width >= 1024 ? 2048 : 256;
        int cap = need_pad < min_cap ? min_cap : need_pad;
        size_t d = (size_t)eng->desc.width;
        size_t qdim = (size_t)eng->desc.heads * (size_t)eng->desc.head_dim;
        size_t kvdim = (size_t)eng->desc.kv_heads * (size_t)eng->desc.head_dim;
        size_t h = (size_t)eng->desc.hidden;
        MTLResourceOptions opt_sh = MTLResourceStorageModeShared;
        MTLResourceOptions opt_pr = MTLResourceStorageModePrivate;
        eng->b_tok         = [eng->device newBufferWithLength:(size_t)cap * sizeof(int32_t) options:opt_sh];
        eng->b_pos         = [eng->device newBufferWithLength:(size_t)cap * sizeof(int32_t) options:opt_sh];
        eng->b_seg         = [eng->device newBufferWithLength:(size_t)cap * sizeof(int32_t) options:opt_sh];
        eng->b_x           = [eng->device newBufferWithLength:(size_t)cap * d * sizeof(float) options:opt_pr];
        eng->b_norm        = [eng->device newBufferWithLength:(size_t)cap * d * sizeof(float) options:opt_pr];
        eng->b_norm_bf16   = [eng->device newBufferWithLength:(size_t)cap * d * sizeof(uint16_t) options:opt_pr];
        eng->b_q           = [eng->device newBufferWithLength:(size_t)cap * qdim * sizeof(float) options:opt_pr];
        eng->b_k           = [eng->device newBufferWithLength:(size_t)cap * kvdim * sizeof(float) options:opt_pr];
        eng->b_v           = [eng->device newBufferWithLength:(size_t)cap * kvdim * sizeof(float) options:opt_pr];
        eng->b_q_h         = [eng->device newBufferWithLength:(size_t)cap * qdim * sizeof(uint16_t) options:opt_pr];
        eng->b_k_h         = [eng->device newBufferWithLength:(size_t)cap * kvdim * sizeof(uint16_t) options:opt_pr];
        eng->b_v_h         = [eng->device newBufferWithLength:(size_t)cap * kvdim * sizeof(uint16_t) options:opt_pr];
        eng->b_attn_o      = [eng->device newBufferWithLength:(size_t)cap * qdim * sizeof(float) options:opt_pr];
        eng->b_attn_o_bf16 = [eng->device newBufferWithLength:(size_t)cap * qdim * sizeof(uint16_t) options:opt_pr];
        eng->b_gate        = [eng->device newBufferWithLength:(size_t)cap * h * sizeof(float) options:opt_pr];
        eng->b_gate_bf16   = [eng->device newBufferWithLength:(size_t)cap * h * sizeof(uint16_t) options:opt_pr];
        eng->b_up          = [eng->device newBufferWithLength:(size_t)cap * h * sizeof(float) options:opt_pr];
        if (eng->use_m4_i8) {
            size_t act_cols = d > h ? d : h;
            if (qdim > act_cols) act_cols = qdim;
            size_t out_cols = 2u * h;
            if (qdim + 2u * kvdim > out_cols) out_cols = qdim + 2u * kvdim;
            if (d > out_cols) out_cols = d;
            eng->b_act_i8  = [eng->device newBufferWithLength:(size_t)cap * act_cols options:opt_pr];
            eng->b_act_sc  = [eng->device newBufferWithLength:(size_t)cap * sizeof(float) options:opt_pr];
            eng->b_i32_out = [eng->device newBufferWithLength:(size_t)cap * out_cols * sizeof(int32_t) options:opt_pr];
            if (!eng->b_act_i8 || !eng->b_act_sc || !eng->b_i32_out) {
                set_err(err, errcap, "Metal INT8 scratch allocation failed");
                return -1;
            }
        }
        if (!eng->b_tok || !eng->b_pos || !eng->b_seg || !eng->b_x || !eng->b_norm || !eng->b_norm_bf16 ||
            !eng->b_q || !eng->b_k || !eng->b_v || !eng->b_q_h || !eng->b_k_h || !eng->b_v_h ||
            !eng->b_attn_o || !eng->b_attn_o_bf16 || !eng->b_gate || !eng->b_gate_bf16 || !eng->b_up) {
            set_err(err, errcap, "Metal scratch allocation failed");
            return -1;
        }
        eng->scratch_tokens = cap;
    }
    if (total_cands > eng->scratch_cands) {
        int cap = total_cands < 256 ? 256 : total_cands;
        MTLResourceOptions opt = MTLResourceStorageModeShared;
        eng->b_rrows  = [eng->device newBufferWithLength:(size_t)cap * sizeof(int32_t) options:opt];
        eng->b_cids   = [eng->device newBufferWithLength:(size_t)cap * sizeof(int32_t) options:opt];
        eng->b_logits = [eng->device newBufferWithLength:(size_t)cap * sizeof(float) options:opt];
        if (!eng->b_rrows || !eng->b_cids || !eng->b_logits) {
            set_err(err, errcap, "Metal readout scratch allocation failed");
            return -1;
        }
        eng->scratch_cands = cap;
    }
    return 0;
}

static void enc_gemm(
    NdMetalEngine *eng,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> X_f32, id<MTLBuffer> X_bf16,
    id<MTLBuffer> W, id<MTLBuffer> Y,
    uint32_t T, uint32_t N, uint32_t K, uint32_t add_res, uint32_t fmt,
    int use_m4_bf16_act
) {
    NdGemmParams p = { T, N, K, add_res, fmt };
    MTLSize tg = MTLSizeMake(128, 1, 1); /* 4 simdgroups */
    if (use_m4_bf16_act) {
        if (fmt == 0u) {
            [enc setComputePipelineState:eng->p_gemm_m4_bf16];
            [enc setBuffer:X_bf16 offset:0 atIndex:0];
            [enc setBuffer:W offset:0 atIndex:1];
            [enc setBuffer:Y offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            /* N-inner grid with 64x64 tile and 2 simdgroups (64 threads) hits 64.3 TFLOP/s on M5 Max */
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (T + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            return;
        }
        if ((fmt == 2u || fmt == 3u) && (K & 63u) == 0u) {
            [enc setComputePipelineState:(fmt == 2u ? eng->p_gemm_m4_q8_0 : eng->p_gemm_m4_q4_0)];
            [enc setBuffer:X_bf16 offset:0 atIndex:0];
            [enc setBuffer:W offset:0 atIndex:1];
            [enc setBuffer:Y offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            /* N-inner grid with 128x64 tile (2x weight reuse) */
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (T + 127u) / 128u, 1) threadsPerThreadgroup:tg];
            return;
        }
    }
    int use_tiled = (T >= 8u && N >= 32u && K >= 32u);
    [enc setComputePipelineState:(use_tiled ? eng->p_gemm_tiled : eng->p_gemm)];
    [enc setBuffer:X_f32 offset:0 atIndex:0];
    [enc setBuffer:W offset:0 atIndex:1];
    [enc setBuffer:W offset:0 atIndex:2];
    [enc setBuffer:Y offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    MTLSize grid = use_tiled
        ? MTLSizeMake((N + 63u) / 64u, (T + 31u) / 32u, 1)
        : MTLSizeMake((N + 3u) / 4u, T, 1);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

static void enc_gemm_m4_i8(
    NdMetalEngine *eng,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> X_i8, id<MTLBuffer> W_i8, id<MTLBuffer> Y_i32,
    uint32_t T, uint32_t T_pad, uint32_t N, uint32_t K
) {
    /* Dedicated single-instantiation static-extent kernels (zero dextents fallback register bloat!):
     * - 48x128 SG4 1D M-inner whenever ceil(T/48)*48 < ceil(T/64)*64 (e.g. T=997 -> 1008 vs 1024!).
     * - 64x128 SG4 1D M-inner for wide N >= 16384 or when T_pad64 < T_pad128 (e.g. T=1829 -> 1856!).
     * - 128x64 SG4 for remaining large T >= 96; 64x64 SG2 dextents fallback for small T. */
    uint32_t T_pad48 = ((T + 47u) / 48u) * 48u;
    uint32_t T_pad64 = (T + 63u) & ~63u;
    if (T >= 192u && T_pad48 < T_pad64 && T_pad48 <= T_pad && (N & 127u) == 0u) {
        NdGemmParams p = { T_pad48, N, K, 0u, 2u };
        [enc setComputePipelineState:eng->p_gemm_m4_i8_48x128];
        [enc setBuffer:X_i8 offset:0 atIndex:0];
        [enc setBuffer:W_i8 offset:0 atIndex:1];
        [enc setBuffer:Y_i32 offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((N / 128u) * (T_pad48 / 48u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (T >= 64u && (N & 127u) == 0u && (N >= 16384u || T_pad64 < T_pad)) {
        NdGemmParams p = { T_pad64, N, K, 0u, 2u };
        [enc setComputePipelineState:eng->p_gemm_m4_i8_64x128];
        [enc setBuffer:X_i8 offset:0 atIndex:0];
        [enc setBuffer:W_i8 offset:0 atIndex:1];
        [enc setBuffer:Y_i32 offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((N / 128u) * (T_pad64 / 64u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (T >= 96u && (N & 63u) == 0u) {
        NdGemmParams p = { T_pad, N, K, 0u, 2u };
        [enc setComputePipelineState:eng->p_gemm_m4_i8_128x64];
        [enc setBuffer:X_i8 offset:0 atIndex:0];
        [enc setBuffer:W_i8 offset:0 atIndex:1];
        [enc setBuffer:Y_i32 offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(N / 64u, T_pad / 128u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        NdGemmParams p = { T, N, K, 0u, 2u };
        [enc setComputePipelineState:eng->p_gemm_m4_i8_64x64];
        [enc setBuffer:X_i8 offset:0 atIndex:0];
        [enc setBuffer:W_i8 offset:0 atIndex:1];
        [enc setBuffer:Y_i32 offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (T + 63u) / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
}

static void enc_res_rmsnorm_i8(
    NdMetalEngine *eng,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> gain,
    id<MTLBuffer> res_w_sc,
    uint32_t T, uint32_t D, uint32_t is_f32, uint32_t has_res, uint32_t out_f32_only
) {
    NdResNormI8Params np = { T, D, eng->desc.rms_eps, is_f32, has_res, out_f32_only };
    [enc setComputePipelineState:eng->p_res_rmsnorm_i8];
    [enc setBuffer:eng->b_x offset:0 atIndex:0];
    [enc setBuffer:eng->b_i32_out offset:0 atIndex:1];
    [enc setBuffer:eng->b_act_sc offset:0 atIndex:2];
    [enc setBuffer:(res_w_sc ? res_w_sc : eng->b_act_sc) offset:0 atIndex:3];
    [enc setBuffer:gain offset:0 atIndex:4];
    [enc setBuffer:gain offset:0 atIndex:5];
    [enc setBuffer:eng->b_norm offset:0 atIndex:6];
    [enc setBuffer:eng->b_act_i8 offset:0 atIndex:7];
    [enc setBuffer:eng->b_act_sc offset:0 atIndex:8];
    [enc setBytes:&np length:sizeof(np) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

int nd_metal_forward(
    NdMetalEngine *eng,
    const int32_t *token_ids,
    const int32_t *pos_ids,
    const int32_t *seg_ids,
    int n_tokens,
    int layout,
    const int32_t *readout_rows,
    const int32_t *cand_ids,
    int total_cands,
    float *out_logits,
    char *err,
    size_t errcap
) {
    if (!eng || n_tokens < 1 || total_cands < 1) {
        set_err(err, errcap, "invalid forward dimensions");
        return -1;
    }
    @autoreleasepool {
        if (ensure_scratch(eng, n_tokens, total_cands, err, errcap) != 0) return -1;
        memcpy([eng->b_tok contents], token_ids, (size_t)n_tokens * sizeof(int32_t));
        memcpy([eng->b_pos contents], pos_ids, (size_t)n_tokens * sizeof(int32_t));
        memcpy([eng->b_seg contents], seg_ids, (size_t)n_tokens * sizeof(int32_t));
        memcpy([eng->b_rrows contents], readout_rows, (size_t)total_cands * sizeof(int32_t));
        memcpy([eng->b_cids contents], cand_ids, (size_t)total_cands * sizeof(int32_t));

        uint32_t T = (uint32_t)n_tokens;
        uint32_t T_pad = (T + 127u) & ~127u;
        uint32_t state_len = 0u;
        while (state_len < T && seg_ids[state_len] == 0) state_len++;
        for (uint32_t k = state_len; k < T; k++) {
            if (seg_ids[k] == 0) { state_len = 0u; break; }
        }
        uint32_t D = (uint32_t)eng->desc.width;
        uint32_t H = (uint32_t)eng->desc.heads;
        uint32_t KVH = (uint32_t)eng->desc.kv_heads;
        uint32_t HD = (uint32_t)eng->desc.head_dim;
        uint32_t QDIM = H * HD;
        uint32_t KVDIM = KVH * HD;
        uint32_t HID = (uint32_t)eng->desc.hidden;
        uint32_t VOC = (uint32_t)eng->desc.vocab;
        uint32_t ISF32 = (uint32_t)eng->desc.is_f32;
        uint32_t LFMT = (uint32_t)eng->desc.linear_fmt;
        float attn_scale = 1.0f / sqrtf((float)HD);
        float q_attn_scale_log2 = attn_scale * 1.4426950408889634f;

        /* Metal 4 matmul2d BF16/Q8_0/Q4_0 fast path requires T >= 8 and K divisible by 64 for Q8/Q4. */
        int use_m4_gemm = eng->has_metal4 && T >= 8u && LFMT != 1u &&
                          (LFMT == 0u || ((D & 63u) == 0u && (QDIM & 63u) == 0u && (HID & 63u) == 0u));
        int use_m4_flash = eng->has_metal4 && HD == 128u && T >= 16u;
        /* 0 = float, 1 = bfloat (BF16 weights), 2 = half (Q8_0/Q4_0 weights -> 11-bit mantissa) */
        uint32_t act_bf16 = !use_m4_gemm ? 0u : ((LFMT == 0u) ? 1u : 2u);

        id<MTLCommandBuffer> cb = [eng->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        /* 1. Embedding gather (write half residual stream for W8A8 fast path, float otherwise) */
        {
            NdEmbedParams ep = { T, D, VOC, ISF32, eng->use_m4_i8 ? 1u : 0u };
            [enc setComputePipelineState:eng->p_embed];
            [enc setBuffer:eng->b_embed offset:0 atIndex:0];
            [enc setBuffer:eng->b_embed offset:0 atIndex:1];
            [enc setBuffer:eng->b_tok offset:0 atIndex:2];
            [enc setBuffer:eng->b_x offset:0 atIndex:3];
            [enc setBytes:&ep length:sizeof(ep) atIndex:4];
            uint32_t tot = T * D;
            [enc dispatchThreads:MTLSizeMake(tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(tot < 256 ? tot : 256, 1, 1)];
        }

        /* 2. Transformer layers */
        if (eng->use_m4_i8) {
            /* Layer 0 input RMSNorm -> int8 + scale */
            enc_res_rmsnorm_i8(eng, enc, eng->layers[0].attn_norm, nil, T, D, ISF32, 0u, 0u);
            for (int l = 0; l < eng->desc.layers; l++) {
                NdMetalLayerBufs *ly = &eng->layers[l];

                /* Fused QKV GEMM (int8 x int8 -> int32) */
                enc_gemm_m4_i8(eng, enc, eng->b_act_i8, ly->wqkv_i8, eng->b_i32_out, T, T_pad, QDIM + 2u * KVDIM, D);

                /* Fused dequant_i32 + RoPE Q/K + V copy (head-major [H, T_pad, HD] for FlashAttention) */
                {
                    NdRopeQkvI32Params rp = {
                        T, T_pad, H, KVH, HD, (uint32_t)eng->desc.orig_max_pos, eng->desc.llama4_beta,
                        q_attn_scale_log2, use_m4_flash ? 1u : 0u
                    };
                    [enc setComputePipelineState:eng->p_rope_qkv_i32];
                    [enc setBuffer:eng->b_i32_out offset:0 atIndex:0];
                    [enc setBuffer:eng->b_act_sc offset:0 atIndex:1];
                    [enc setBuffer:ly->wqkv_sc offset:0 atIndex:2];
                    [enc setBuffer:eng->b_pos offset:0 atIndex:3];
                    [enc setBuffer:eng->b_freqs offset:0 atIndex:4];
                    [enc setBuffer:(use_m4_flash ? eng->b_q_h : eng->b_q) offset:0 atIndex:5];
                    [enc setBuffer:(use_m4_flash ? eng->b_k_h : eng->b_k) offset:0 atIndex:6];
                    [enc setBuffer:(use_m4_flash ? eng->b_v_h : eng->b_v) offset:0 atIndex:7];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:8];
                    uint32_t T_eff = use_m4_flash ? T_pad : T;
                    uint32_t tot = T_eff * (H + 2u * KVH) * (HD / 2u);
                    [enc dispatchThreads:MTLSizeMake(tot, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(tot < 256 ? tot : 256, 1, 1)];
                }

                /* Attention -> half (GQA-4 SRAM-Q Flash when H == 4*KVH, else Flash f16) or float fallback */
                if (use_m4_flash) {
                    NdAttnParams ap = { T, T_pad, H, KVH, HD, (uint32_t)layout, state_len, attn_scale, 2u };
                    if (H == KVH * 4u) {
                        [enc setComputePipelineState:eng->p_attn_flash_m4_gqa4];
                        [enc setBuffer:eng->b_q_h offset:0 atIndex:0];
                        [enc setBuffer:eng->b_k_h offset:0 atIndex:1];
                        [enc setBuffer:eng->b_v_h offset:0 atIndex:2];
                        [enc setBuffer:eng->b_seg offset:0 atIndex:3];
                        [enc setBuffer:eng->b_attn_o_bf16 offset:0 atIndex:4];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(KVH, (T + 7u) / 8u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:eng->p_attn_flash_m4_f16];
                        [enc setBuffer:eng->b_q_h offset:0 atIndex:0];
                        [enc setBuffer:eng->b_k_h offset:0 atIndex:1];
                        [enc setBuffer:eng->b_v_h offset:0 atIndex:2];
                        [enc setBuffer:eng->b_seg offset:0 atIndex:3];
                        [enc setBuffer:eng->b_attn_o_bf16 offset:0 atIndex:4];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(H, (T + 31u) / 32u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                } else {
                    NdAttnParams ap = { T, T_pad, H, KVH, HD, (uint32_t)layout, state_len, attn_scale, 0u };
                    [enc setComputePipelineState:eng->p_attn];
                    [enc setBuffer:eng->b_q offset:0 atIndex:0];
                    [enc setBuffer:eng->b_k offset:0 atIndex:1];
                    [enc setBuffer:eng->b_v offset:0 atIndex:2];
                    [enc setBuffer:eng->b_seg offset:0 atIndex:3];
                    [enc setBuffer:eng->b_attn_o offset:0 atIndex:4];
                    [enc setBuffer:eng->b_attn_o_bf16 offset:0 atIndex:5];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(H, T, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                {
                    NdQuantActParams qp = { T, QDIM, use_m4_flash ? 1u : 0u };
                    [enc setComputePipelineState:eng->p_quant_act_i8];
                    [enc setBuffer:(use_m4_flash ? eng->b_attn_o_bf16 : eng->b_attn_o) offset:0 atIndex:0];
                    [enc setBuffer:eng->b_act_i8 offset:0 atIndex:1];
                    [enc setBuffer:eng->b_act_sc offset:0 atIndex:2];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                /* O projection (int8 x int8 -> int32) */
                enc_gemm_m4_i8(eng, enc, eng->b_act_i8, ly->wo_i8, eng->b_i32_out, T, T_pad, D, QDIM);

                /* Fused residual add (O_i32) + post-attention RMSNorm + int8 quant */
                enc_res_rmsnorm_i8(eng, enc, ly->ffn_norm, ly->wo_sc, T, D, ISF32, 1u, 0u);

                /* Fused Gate+Up GEMM (int8 x int8 -> int32) */
                enc_gemm_m4_i8(eng, enc, eng->b_act_i8, ly->w13_i8, eng->b_i32_out, T, T_pad, 2u * HID, D);

                /* Fused dequant_i32 + SwiGLU + int8 quant (zero-SRAM 1024-thread register path for HID <= 16384) */
                {
                    NdSwigluI32Params sp = { T, HID };
                    [enc setComputePipelineState:eng->p_swiglu_i32_i8];
                    [enc setBuffer:eng->b_i32_out offset:0 atIndex:0];
                    [enc setBuffer:eng->b_act_sc offset:0 atIndex:1];
                    [enc setBuffer:ly->w13_sc offset:0 atIndex:2];
                    [enc setBuffer:eng->b_act_i8 offset:0 atIndex:3];
                    [enc setBuffer:eng->b_act_sc offset:0 atIndex:4];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                    uint32_t tg_sz = (HID >= 1024u && HID <= 16384u && (HID & 3u) == 0u) ? 1024u : 128u;
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_sz, 1, 1)];
                }

                /* Down projection (int8 x int8 -> int32) */
                enc_gemm_m4_i8(eng, enc, eng->b_act_i8, ly->w2_i8, eng->b_i32_out, T, T_pad, D, HID);

                /* Fused residual add (Down_i32) + next layer input RMSNorm -> int8 (or final norm -> f32) */
                if (l + 1 < eng->desc.layers) {
                    enc_res_rmsnorm_i8(eng, enc, eng->layers[l + 1].attn_norm, ly->w2_sc, T, D, ISF32, 1u, 0u);
                } else {
                    enc_res_rmsnorm_i8(eng, enc, eng->b_final_norm, ly->w2_sc, T, D, ISF32, 1u, 1u);
                }
            }
        } else {
        for (int l = 0; l < eng->desc.layers; l++) {
            NdMetalLayerBufs *ly = &eng->layers[l];

            /* Input RMSNorm */
            {
                NdNormParams np = { T, D, eng->desc.rms_eps, ISF32, act_bf16 };
                [enc setComputePipelineState:eng->p_rmsnorm];
                [enc setBuffer:eng->b_x offset:0 atIndex:0];
                [enc setBuffer:ly->attn_norm offset:0 atIndex:1];
                [enc setBuffer:ly->attn_norm offset:0 atIndex:2];
                [enc setBuffer:eng->b_norm offset:0 atIndex:3];
                [enc setBuffer:eng->b_norm_bf16 offset:0 atIndex:4];
                [enc setBytes:&np length:sizeof(np) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            /* Q, K, V projections */
            enc_gemm(eng, enc, eng->b_norm, eng->b_norm_bf16, ly->wq, eng->b_q, T, QDIM, D, 0, LFMT, use_m4_gemm);
            enc_gemm(eng, enc, eng->b_norm, eng->b_norm_bf16, ly->wk, eng->b_k, T, KVDIM, D, 0, LFMT, use_m4_gemm);
            enc_gemm(eng, enc, eng->b_norm, eng->b_norm_bf16, ly->wv, eng->b_v, T, KVDIM, D, 0, LFMT, use_m4_gemm);

            if (use_m4_flash) {
                /* Fused RoPE Q -> head-major half [H, T_pad, HD], RoPE K + cast V -> head-major half [KVH, T_pad, HD] */
                NdRopeParams rq = { T, T_pad, H, HD, 1, (uint32_t)eng->desc.orig_max_pos, eng->desc.llama4_beta, q_attn_scale_log2 };
                [enc setComputePipelineState:eng->p_rope_q_f16];
                [enc setBuffer:eng->b_q offset:0 atIndex:0];
                [enc setBuffer:eng->b_q_h offset:0 atIndex:1];
                [enc setBuffer:eng->b_pos offset:0 atIndex:2];
                [enc setBuffer:eng->b_freqs offset:0 atIndex:3];
                [enc setBytes:&rq length:sizeof(rq) atIndex:4];
                uint32_t tot = T_pad * H * (HD / 2);
                [enc dispatchThreads:MTLSizeMake(tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(tot < 256 ? tot : 256, 1, 1)];

                NdRopeParams rk = { T, T_pad, KVH, HD, 0, (uint32_t)eng->desc.orig_max_pos, eng->desc.llama4_beta, 1.0f };
                [enc setComputePipelineState:eng->p_rope_kv_f16];
                [enc setBuffer:eng->b_k offset:0 atIndex:0];
                [enc setBuffer:eng->b_v offset:0 atIndex:1];
                [enc setBuffer:eng->b_k_h offset:0 atIndex:2];
                [enc setBuffer:eng->b_v_h offset:0 atIndex:3];
                [enc setBuffer:eng->b_pos offset:0 atIndex:4];
                [enc setBuffer:eng->b_freqs offset:0 atIndex:5];
                [enc setBytes:&rk length:sizeof(rk) atIndex:6];
                tot = T_pad * KVH * (HD / 2);
                [enc dispatchThreads:MTLSizeMake(tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(tot < 256 ? tot : 256, 1, 1)];

                /* Metal 4 High-Throughput Head-Major FlashAttention (Br=32, Bc=128, single P@V) */
                NdAttnParams ap = { T, T_pad, H, KVH, HD, (uint32_t)layout, state_len, attn_scale, act_bf16 };
                [enc setComputePipelineState:eng->p_attn_flash_m4];
                [enc setBuffer:eng->b_q_h offset:0 atIndex:0];
                [enc setBuffer:eng->b_k_h offset:0 atIndex:1];
                [enc setBuffer:eng->b_v_h offset:0 atIndex:2];
                [enc setBuffer:eng->b_seg offset:0 atIndex:3];
                [enc setBuffer:eng->b_attn_o offset:0 atIndex:4];
                [enc setBuffer:eng->b_attn_o_bf16 offset:0 atIndex:5];
                [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(H, (T + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                /* Split-half YaRN RoPE (+ Llama 4 query scaling on Q) */
                NdRopeParams rq = { T, T_pad, H, HD, 1, (uint32_t)eng->desc.orig_max_pos, eng->desc.llama4_beta, 1.0f };
                [enc setComputePipelineState:eng->p_rope];
                [enc setBuffer:eng->b_q offset:0 atIndex:0];
                [enc setBuffer:eng->b_pos offset:0 atIndex:1];
                [enc setBuffer:eng->b_freqs offset:0 atIndex:2];
                [enc setBytes:&rq length:sizeof(rq) atIndex:3];
                uint32_t tot = T * H * (HD / 2);
                [enc dispatchThreads:MTLSizeMake(tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(tot < 256 ? tot : 256, 1, 1)];

                NdRopeParams rk = { T, T_pad, KVH, HD, 0, (uint32_t)eng->desc.orig_max_pos, eng->desc.llama4_beta, 1.0f };
                [enc setBuffer:eng->b_k offset:0 atIndex:0];
                [enc setBytes:&rk length:sizeof(rk) atIndex:3];
                tot = T * KVH * (HD / 2);
                [enc dispatchThreads:MTLSizeMake(tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(tot < 256 ? tot : 256, 1, 1)];

                /* General fallback attention */
                NdAttnParams ap = { T, T_pad, H, KVH, HD, (uint32_t)layout, state_len, attn_scale, act_bf16 };
                [enc setComputePipelineState:eng->p_attn];
                [enc setBuffer:eng->b_q offset:0 atIndex:0];
                [enc setBuffer:eng->b_k offset:0 atIndex:1];
                [enc setBuffer:eng->b_v offset:0 atIndex:2];
                [enc setBuffer:eng->b_seg offset:0 atIndex:3];
                [enc setBuffer:eng->b_attn_o offset:0 atIndex:4];
                [enc setBuffer:eng->b_attn_o_bf16 offset:0 atIndex:5];
                [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(H, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            /* O projection + residual */
            enc_gemm(eng, enc, eng->b_attn_o, eng->b_attn_o_bf16, ly->wo, eng->b_x, T, D, QDIM, 1, LFMT, use_m4_gemm);

            /* Post-attention RMSNorm */
            {
                NdNormParams np = { T, D, eng->desc.rms_eps, ISF32, act_bf16 };
                [enc setComputePipelineState:eng->p_rmsnorm];
                [enc setBuffer:eng->b_x offset:0 atIndex:0];
                [enc setBuffer:ly->ffn_norm offset:0 atIndex:1];
                [enc setBuffer:ly->ffn_norm offset:0 atIndex:2];
                [enc setBuffer:eng->b_norm offset:0 atIndex:3];
                [enc setBuffer:eng->b_norm_bf16 offset:0 atIndex:4];
                [enc setBytes:&np length:sizeof(np) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            /* SwiGLU MLP: gate, up, silu(gate)*up, down + residual */
            enc_gemm(eng, enc, eng->b_norm, eng->b_norm_bf16, ly->w1, eng->b_gate, T, HID, D, 0, LFMT, use_m4_gemm);
            enc_gemm(eng, enc, eng->b_norm, eng->b_norm_bf16, ly->w3, eng->b_up,   T, HID, D, 0, LFMT, use_m4_gemm);
            {
                NdSwigluParams sp = { T * HID, act_bf16 };
                [enc setComputePipelineState:eng->p_swiglu];
                [enc setBuffer:eng->b_gate offset:0 atIndex:0];
                [enc setBuffer:eng->b_up offset:0 atIndex:1];
                [enc setBuffer:eng->b_gate_bf16 offset:0 atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                uint32_t tot = T * HID;
                [enc dispatchThreads:MTLSizeMake(tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(tot < 256 ? tot : 256, 1, 1)];
            }
            enc_gemm(eng, enc, eng->b_gate, eng->b_gate_bf16, ly->w2, eng->b_x, T, D, HID, 1, LFMT, use_m4_gemm);
        }

        /* 3. Final RMSNorm (always write float b_norm for sparse candidate readout) */
        {
            NdNormParams np = { T, D, eng->desc.rms_eps, ISF32, 0u };
            [enc setComputePipelineState:eng->p_rmsnorm];
            [enc setBuffer:eng->b_x offset:0 atIndex:0];
            [enc setBuffer:eng->b_final_norm offset:0 atIndex:1];
            [enc setBuffer:eng->b_final_norm offset:0 atIndex:2];
            [enc setBuffer:eng->b_norm offset:0 atIndex:3];
            [enc setBuffer:eng->b_norm_bf16 offset:0 atIndex:4];
            [enc setBytes:&np length:sizeof(np) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        }

        /* 4. Sparse candidate-only LM head readout */
        {
            NdReadoutParams rp = { (uint32_t)total_cands, D, VOC, ISF32 };
            [enc setComputePipelineState:eng->p_readout];
            [enc setBuffer:eng->b_norm offset:0 atIndex:0];
            [enc setBuffer:eng->b_lm_head offset:0 atIndex:1];
            [enc setBuffer:eng->b_lm_head offset:0 atIndex:2];
            [enc setBuffer:eng->b_rrows offset:0 atIndex:3];
            [enc setBuffer:eng->b_cids offset:0 atIndex:4];
            [enc setBuffer:eng->b_logits offset:0 atIndex:5];
            [enc setBytes:&rp length:sizeof(rp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)total_cands, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] == MTLCommandBufferStatusError) {
            NSError *nsErr = [cb error];
            set_err(err, errcap, nsErr ? [[nsErr localizedDescription] UTF8String] : "Metal execution failed");
            return -1;
        }
        memcpy(out_logits, [eng->b_logits contents], (size_t)total_cands * sizeof(float));
        return 0;
    }
}
