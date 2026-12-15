/* Firm reason: 5 (Apple Silicon Metal compute host for psionic-decision-serve). */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "decision-metal-host.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint32_t T, N, K, add_residual, fmt; } NdGemmParams;
typedef struct { uint32_t T, D; float eps; uint32_t fmt; } NdNormParams;
typedef struct { uint32_t T, heads, head_dim, apply_q_scale, orig_max_pos; float llama4_beta; } NdRopeParams;
typedef struct { uint32_t T, heads, kv_heads, head_dim, layout; float scale; } NdAttnParams;
typedef struct { uint32_t total; } NdSwigluParams;
typedef struct { uint32_t T, D, vocab, fmt; } NdEmbedParams;
typedef struct { uint32_t total_cands, D, vocab, fmt; } NdReadoutParams;

typedef struct {
    id<MTLBuffer> attn_norm, wq, wk, wv, wo, ffn_norm, w1, w2, w3;
} NdMetalLayerBufs;

struct NdMetalEngine {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> p_embed;
    id<MTLComputePipelineState> p_rmsnorm;
    id<MTLComputePipelineState> p_gemm;
    id<MTLComputePipelineState> p_gemm_tiled;
    id<MTLComputePipelineState> p_rope;
    id<MTLComputePipelineState> p_attn;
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
    id<MTLBuffer> b_x, b_norm, b_q, b_k, b_v, b_attn_o, b_gate, b_up;
    id<MTLBuffer> b_rrows, b_cids, b_logits;
};

static void set_err(char *err, size_t cap, const char *msg) {
    if (err && cap > 0) snprintf(err, cap, "%s", msg ? msg : "metal error");
}

static id<MTLComputePipelineState> make_pipe(
    id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name, char *err, size_t errcap
) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        set_err(err, errcap, [[NSString stringWithFormat:@"missing Metal function %@", name] UTF8String]);
        return nil;
    }
    NSError *nsErr = nil;
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&nsErr];
    if (!ps) {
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
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&nsErr];
        if (!lib) {
            set_err(err, errcap, nsErr ? [[nsErr localizedDescription] UTF8String] : "Metal shader compile failed");
            return NULL;
        }

        NdMetalEngine *eng = (NdMetalEngine *)calloc(1, sizeof(NdMetalEngine));
        if (!eng) { set_err(err, errcap, "oom"); return NULL; }
        eng->device = dev;
        eng->queue = q;
        eng->lib = lib;
        snprintf(eng->dev_name, sizeof(eng->dev_name), "%s", [[dev name] UTF8String]);

        eng->p_embed      = make_pipe(dev, lib, @"nd_embed", err, errcap);
        eng->p_rmsnorm    = make_pipe(dev, lib, @"nd_rmsnorm", err, errcap);
        eng->p_gemm       = make_pipe(dev, lib, @"nd_gemm", err, errcap);
        eng->p_gemm_tiled = make_pipe(dev, lib, @"nd_gemm_tiled", err, errcap);
        eng->p_rope       = make_pipe(dev, lib, @"nd_rope_half", err, errcap);
        eng->p_attn       = make_pipe(dev, lib, @"nd_attn_decision", err, errcap);
        eng->p_swiglu     = make_pipe(dev, lib, @"nd_swiglu", err, errcap);
        eng->p_readout    = make_pipe(dev, lib, @"nd_readout_cand", err, errcap);
        if (!eng->p_embed || !eng->p_rmsnorm || !eng->p_gemm || !eng->p_gemm_tiled || !eng->p_rope ||
            !eng->p_attn || !eng->p_swiglu || !eng->p_readout) {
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
            }
            free(eng->layers);
        }
        eng->b_embed = nil; eng->b_final_norm = nil; eng->b_lm_head = nil; eng->b_freqs = nil;
        eng->b_tok = nil; eng->b_pos = nil; eng->b_seg = nil;
        eng->b_x = nil; eng->b_norm = nil; eng->b_q = nil; eng->b_k = nil;
        eng->b_v = nil; eng->b_attn_o = nil; eng->b_gate = nil; eng->b_up = nil;
        eng->b_rrows = nil; eng->b_cids = nil; eng->b_logits = nil;
        eng->p_embed = nil; eng->p_rmsnorm = nil; eng->p_gemm = nil; eng->p_gemm_tiled = nil; eng->p_rope = nil;
        eng->p_attn = nil; eng->p_swiglu = nil; eng->p_readout = nil;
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
        for (int l = 0; l < desc->layers; l++) {
            eng->layers[l].attn_norm = upload_buf(eng->device, layers[l].attn_norm, d * eb);
            eng->layers[l].wq        = upload_buf(eng->device, layers[l].wq, linear_matrix_bytes(qdim, d, lfmt));
            eng->layers[l].wk        = upload_buf(eng->device, layers[l].wk, linear_matrix_bytes(kvdim, d, lfmt));
            eng->layers[l].wv        = upload_buf(eng->device, layers[l].wv, linear_matrix_bytes(kvdim, d, lfmt));
            eng->layers[l].wo        = upload_buf(eng->device, layers[l].wo, linear_matrix_bytes(d, qdim, lfmt));
            eng->layers[l].ffn_norm  = upload_buf(eng->device, layers[l].ffn_norm, d * eb);
            eng->layers[l].w1        = upload_buf(eng->device, layers[l].w1, linear_matrix_bytes(h, d, lfmt));
            eng->layers[l].w2        = upload_buf(eng->device, layers[l].w2, linear_matrix_bytes(d, h, lfmt));
            eng->layers[l].w3        = upload_buf(eng->device, layers[l].w3, linear_matrix_bytes(h, d, lfmt));
            if (!eng->layers[l].attn_norm || !eng->layers[l].wq || !eng->layers[l].wk ||
                !eng->layers[l].wv || !eng->layers[l].wo || !eng->layers[l].ffn_norm ||
                !eng->layers[l].w1 || !eng->layers[l].w2 || !eng->layers[l].w3) {
                set_err(err, errcap, "Metal layer weight buffer allocation failed");
                return -1;
            }
        }
        return 0;
    }
}

static int ensure_scratch(NdMetalEngine *eng, int n_tokens, int total_cands, char *err, size_t errcap) {
    if (n_tokens > eng->scratch_tokens) {
        int cap = n_tokens < 256 ? 256 : n_tokens;
        size_t d = (size_t)eng->desc.width;
        size_t qdim = (size_t)eng->desc.heads * (size_t)eng->desc.head_dim;
        size_t kvdim = (size_t)eng->desc.kv_heads * (size_t)eng->desc.head_dim;
        size_t h = (size_t)eng->desc.hidden;
        MTLResourceOptions opt = MTLResourceStorageModeShared;
        eng->b_tok    = [eng->device newBufferWithLength:(size_t)cap * sizeof(int32_t) options:opt];
        eng->b_pos    = [eng->device newBufferWithLength:(size_t)cap * sizeof(int32_t) options:opt];
        eng->b_seg    = [eng->device newBufferWithLength:(size_t)cap * sizeof(int32_t) options:opt];
        eng->b_x      = [eng->device newBufferWithLength:(size_t)cap * d * sizeof(float) options:opt];
        eng->b_norm   = [eng->device newBufferWithLength:(size_t)cap * d * sizeof(float) options:opt];
        eng->b_q      = [eng->device newBufferWithLength:(size_t)cap * qdim * sizeof(float) options:opt];
        eng->b_k      = [eng->device newBufferWithLength:(size_t)cap * kvdim * sizeof(float) options:opt];
        eng->b_v      = [eng->device newBufferWithLength:(size_t)cap * kvdim * sizeof(float) options:opt];
        eng->b_attn_o = [eng->device newBufferWithLength:(size_t)cap * qdim * sizeof(float) options:opt];
        eng->b_gate   = [eng->device newBufferWithLength:(size_t)cap * h * sizeof(float) options:opt];
        eng->b_up     = [eng->device newBufferWithLength:(size_t)cap * h * sizeof(float) options:opt];
        if (!eng->b_tok || !eng->b_pos || !eng->b_seg || !eng->b_x || !eng->b_norm ||
            !eng->b_q || !eng->b_k || !eng->b_v || !eng->b_attn_o || !eng->b_gate || !eng->b_up) {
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
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pipe_gemv,
    id<MTLComputePipelineState> pipe_tiled,
    id<MTLBuffer> X, id<MTLBuffer> W, id<MTLBuffer> Y,
    uint32_t T, uint32_t N, uint32_t K, uint32_t add_res, uint32_t fmt
) {
    NdGemmParams p = { T, N, K, add_res, fmt };
    int use_tiled = (T >= 8 && N >= 32 && K >= 32);
    [enc setComputePipelineState:(use_tiled ? pipe_tiled : pipe_gemv)];
    [enc setBuffer:X offset:0 atIndex:0];
    [enc setBuffer:W offset:0 atIndex:1];
    [enc setBuffer:W offset:0 atIndex:2];
    [enc setBuffer:Y offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    MTLSize tg = MTLSizeMake(128, 1, 1); /* 4 simdgroups */
    MTLSize grid = use_tiled
        ? MTLSizeMake((N + 31) / 32, (T + 31) / 32, 1)
        : MTLSizeMake((N + 3) / 4, T, 1);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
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

        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        /* 1. Embedding gather */
        {
            NdEmbedParams ep = { T, D, VOC, ISF32 };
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
        for (int l = 0; l < eng->desc.layers; l++) {
            NdMetalLayerBufs *ly = &eng->layers[l];

            /* Input RMSNorm */
            {
                NdNormParams np = { T, D, eng->desc.rms_eps, ISF32 };
                [enc setComputePipelineState:eng->p_rmsnorm];
                [enc setBuffer:eng->b_x offset:0 atIndex:0];
                [enc setBuffer:ly->attn_norm offset:0 atIndex:1];
                [enc setBuffer:ly->attn_norm offset:0 atIndex:2];
                [enc setBuffer:eng->b_norm offset:0 atIndex:3];
                [enc setBytes:&np length:sizeof(np) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            /* Q, K, V projections */
            enc_gemm(enc, eng->p_gemm, eng->p_gemm_tiled, eng->b_norm, ly->wq, eng->b_q, T, QDIM, D, 0, LFMT);
            enc_gemm(enc, eng->p_gemm, eng->p_gemm_tiled, eng->b_norm, ly->wk, eng->b_k, T, KVDIM, D, 0, LFMT);
            enc_gemm(enc, eng->p_gemm, eng->p_gemm_tiled, eng->b_norm, ly->wv, eng->b_v, T, KVDIM, D, 0, LFMT);

            /* Split-half YaRN RoPE (+ Llama 4 query scaling on Q) */
            {
                NdRopeParams rq = { T, H, HD, 1, (uint32_t)eng->desc.orig_max_pos, eng->desc.llama4_beta };
                [enc setComputePipelineState:eng->p_rope];
                [enc setBuffer:eng->b_q offset:0 atIndex:0];
                [enc setBuffer:eng->b_pos offset:0 atIndex:1];
                [enc setBuffer:eng->b_freqs offset:0 atIndex:2];
                [enc setBytes:&rq length:sizeof(rq) atIndex:3];
                uint32_t tot = T * H * (HD / 2);
                [enc dispatchThreads:MTLSizeMake(tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(tot < 256 ? tot : 256, 1, 1)];

                NdRopeParams rk = { T, KVH, HD, 0, (uint32_t)eng->desc.orig_max_pos, eng->desc.llama4_beta };
                [enc setBuffer:eng->b_k offset:0 atIndex:0];
                [enc setBytes:&rk length:sizeof(rk) atIndex:3];
                tot = T * KVH * (HD / 2);
                [enc dispatchThreads:MTLSizeMake(tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(tot < 256 ? tot : 256, 1, 1)];
            }

            /* Bidirectional / packed decision attention */
            {
                NdAttnParams ap = { T, H, KVH, HD, (uint32_t)layout, 1.0f / sqrtf((float)HD) };
                [enc setComputePipelineState:eng->p_attn];
                [enc setBuffer:eng->b_q offset:0 atIndex:0];
                [enc setBuffer:eng->b_k offset:0 atIndex:1];
                [enc setBuffer:eng->b_v offset:0 atIndex:2];
                [enc setBuffer:eng->b_seg offset:0 atIndex:3];
                [enc setBuffer:eng->b_attn_o offset:0 atIndex:4];
                [enc setBytes:&ap length:sizeof(ap) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(H, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            /* O projection + residual */
            enc_gemm(enc, eng->p_gemm, eng->p_gemm_tiled, eng->b_attn_o, ly->wo, eng->b_x, T, D, QDIM, 1, LFMT);

            /* Post-attention RMSNorm */
            {
                NdNormParams np = { T, D, eng->desc.rms_eps, ISF32 };
                [enc setComputePipelineState:eng->p_rmsnorm];
                [enc setBuffer:eng->b_x offset:0 atIndex:0];
                [enc setBuffer:ly->ffn_norm offset:0 atIndex:1];
                [enc setBuffer:ly->ffn_norm offset:0 atIndex:2];
                [enc setBuffer:eng->b_norm offset:0 atIndex:3];
                [enc setBytes:&np length:sizeof(np) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            /* SwiGLU MLP: gate, up, silu(gate)*up, down + residual */
            enc_gemm(enc, eng->p_gemm, eng->p_gemm_tiled, eng->b_norm, ly->w1, eng->b_gate, T, HID, D, 0, LFMT);
            enc_gemm(enc, eng->p_gemm, eng->p_gemm_tiled, eng->b_norm, ly->w3, eng->b_up,   T, HID, D, 0, LFMT);
            {
                NdSwigluParams sp = { T * HID };
                [enc setComputePipelineState:eng->p_swiglu];
                [enc setBuffer:eng->b_gate offset:0 atIndex:0];
                [enc setBuffer:eng->b_up offset:0 atIndex:1];
                [enc setBytes:&sp length:sizeof(sp) atIndex:2];
                uint32_t tot = T * HID;
                [enc dispatchThreads:MTLSizeMake(tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(tot < 256 ? tot : 256, 1, 1)];
            }
            enc_gemm(enc, eng->p_gemm, eng->p_gemm_tiled, eng->b_gate, ly->w2, eng->b_x, T, D, HID, 1, LFMT);
        }

        /* 3. Final RMSNorm */
        {
            NdNormParams np = { T, D, eng->desc.rms_eps, ISF32 };
            [enc setComputePipelineState:eng->p_rmsnorm];
            [enc setBuffer:eng->b_x offset:0 atIndex:0];
            [enc setBuffer:eng->b_final_norm offset:0 atIndex:1];
            [enc setBuffer:eng->b_final_norm offset:0 atIndex:2];
            [enc setBuffer:eng->b_norm offset:0 atIndex:3];
            [enc setBytes:&np length:sizeof(np) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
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
