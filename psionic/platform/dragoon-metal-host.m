/* Firm reason: 5 (Apple Silicon Metal 4 / 3.1 W8A8 compute host for psionic-dragoon-serve;
   single-command-buffer 24-layer MatFormer {1408, 2816} prefill + decode engine). */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "dragoon-metal-host.h"
#include "dragoon-metal-gen.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DGM_VOCAB        32768
#define DGM_D_MODEL      1024
#define DGM_N_LAYERS     24
#define DGM_KV_DIM       256
#define DGM_HEAD_DIM     64
#define DGM_D_FF_HALF    1408
#define DGM_D_FF_FULL    2816
#define DGM_MAX_SEQ      2048
#define DGM_PREFILL_TILE 64

typedef struct { uint32_t n_toks, tok_off; } DgmEmbedParams;
typedef struct { uint32_t total_blks; float eps; } DgmQuantQkvParams;
typedef struct { uint32_t total_blks, nb, in_stride, in_col_off, use_wscale; } DgmQuantVecParams;
typedef struct { uint32_t rows, n_toks, nb, out_stride, accum, use_row_scale; } DgmGemmParams;
typedef struct { uint32_t ffn_width, n_toks; } DgmGemmGuParams;
typedef struct { uint32_t n_toks, pos0, kv_layer_off; float eps; } DgmQkRopeParams;
typedef struct { uint32_t n_toks, pos0, kv_layer_off; float attn_scale; } DgmAttnParams;
typedef struct { uint32_t total_blks, nb, col_off; } DgmSwigluQuantParams;
typedef struct { float eps; uint32_t last_off_f32; } DgmLmQuantParams;

typedef struct {
    id<MTLBuffer> rms_a, rms_f, rms_q, rms_k;
    id<MTLBuffer> sc_q, sc_k, sc_v, sc_o, sc_g, sc_u, sc_d;
    id<MTLBuffer> wt_q, wt_k, wt_v, wt_o, wt_g, wt_u, wt_d_lo, wt_d_hi;
} DgmLayerBufs;

struct DgMetalModel {
    float         rms_eps;
    id<MTLBuffer> emb_scales;
    id<MTLBuffer> emb_codes;
    id<MTLBuffer> final_norm;
    DgmLayerBufs  layers[DGM_N_LAYERS];
};

struct DgMetalEngine {
    id<MTLDevice>       device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary>      lib;
    int                 has_metal4;
    char                dev_name[128];

    id<MTLComputePipelineState> p_embed;
    id<MTLComputePipelineState> p_quant_qkv;
    id<MTLComputePipelineState> p_quant_gu;
    id<MTLComputePipelineState> p_quant_vec;
    id<MTLComputePipelineState> p_swiglu_quant;
    id<MTLComputePipelineState> p_rmsnorm_quant_lm;
    id<MTLComputePipelineState> p_gemv_q8_1r;
    id<MTLComputePipelineState> p_gemv_q8_4r;
    id<MTLComputePipelineState> p_gemv_qkv_4r;
    id<MTLComputePipelineState> p_gemv_gu_4r;
    id<MTLComputePipelineState> p_gemm_q8_4t;
    id<MTLComputePipelineState> p_gemm_m4_32x64;
    id<MTLComputePipelineState> p_qk_rope_kv;
    id<MTLComputePipelineState> p_gqa_attn;
    id<MTLComputePipelineState> p_gqa_splitk;
    id<MTLComputePipelineState> p_gqa_reduce;
    id<MTLComputePipelineState> p_argmax_chunks;
    id<MTLComputePipelineState> p_argmax_final;

    id<MTLBuffer> b_cos;
    id<MTLBuffer> b_sin;
    id<MTLBuffer> b_tok_ids;      /* [DGM_MAX_SEQ] shared */
    id<MTLBuffer> b_k_cache;      /* [24 * 2048 * 256] uint16 private */
    id<MTLBuffer> b_v_cache;      /* [24 * 2048 * 256] uint16 private */
    id<MTLBuffer> b_h;            /* [64 * 1024] f32 private */
    id<MTLBuffer> b_q_buf;        /* [64 * 1024] f32 private */
    id<MTLBuffer> b_k_buf;        /* [64 * 256] f32 private */
    id<MTLBuffer> b_v_buf;        /* [64 * 256] f32 private */
    id<MTLBuffer> b_att;          /* [64 * 1024] f32 private */
    id<MTLBuffer> b_ff_g;         /* [64 * 2816] f32 private */
    id<MTLBuffer> b_ff_u;         /* [64 * 2816] f32 private */
    id<MTLBuffer> b_q_i8;         /* [64 * 2816] i8 private */
    id<MTLBuffer> b_q_sx;         /* [64 * 44] f32 private */
    id<MTLBuffer> b_q2_i8;        /* [64 * 1024] i8 private */
    id<MTLBuffer> b_q2_sx;        /* [64 * 16] f32 private */
    id<MTLBuffer> b_q3_i8;        /* [64 * 1024] i8 private */
    id<MTLBuffer> b_q3_sx;        /* [64 * 16] f32 private */
    id<MTLBuffer> b_part_ml;      /* [512] f32 private */
    id<MTLBuffer> b_part_o;       /* [256 * 64] f32 private */
    id<MTLBuffer> b_logits;       /* [32768] f32 shared (for parity inspect) */
    id<MTLBuffer> b_chunk_vals;   /* [32] f32 private */
    id<MTLBuffer> b_chunk_ids;    /* [32] i32 private */
    id<MTLBuffer> b_out_id;       /* [1] i32 shared */
};

static void dgm_set_err(char *err, size_t cap, const char *msg) {
    if (err && cap > 0) snprintf(err, cap, "%s", msg ? msg : "metal error");
}

static id<MTLComputePipelineState> dgm_make_pipe(
    id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name, int req, char *err, size_t cap
) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        if (req) dgm_set_err(err, cap, [[NSString stringWithFormat:@"missing Metal kernel %@", name] UTF8String]);
        return nil;
    }
    NSError *nsErr = nil;
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&nsErr];
    if (!ps && req) {
        dgm_set_err(err, cap, nsErr ? [[nsErr localizedDescription] UTF8String] : "pipeline build failed");
    }
    return ps;
}

static id<MTLBuffer> dgm_buf_priv(id<MTLDevice> dev, size_t bytes) {
    return [dev newBufferWithLength:(bytes ? bytes : 4) options:MTLResourceStorageModePrivate];
}

static id<MTLBuffer> dgm_buf_shared(id<MTLDevice> dev, size_t bytes) {
    return [dev newBufferWithLength:(bytes ? bytes : 4) options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> dgm_buf_upload(
    id<MTLDevice> dev, id<MTLBlitCommandEncoder> blit, const void *src, size_t bytes
) {
    size_t sz = bytes ? bytes : 4;
    id<MTLBuffer> stg = [dev newBufferWithBytes:src length:sz options:MTLResourceStorageModeShared];
    id<MTLBuffer> dst = [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
    if (!stg || !dst) return nil;
    [blit copyFromBuffer:stg sourceOffset:0 toBuffer:dst destinationOffset:0 size:sz];
    return dst;
}

static inline void dgm_dispatch_sgs(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> ps,
    uint32_t total_sgs,
    uint32_t sgs_per_tg
) {
    if (total_sgs == 0) return;
    uint32_t tgs = (total_sgs + sgs_per_tg - 1u) / sgs_per_tg;
    [enc setComputePipelineState:ps];
    [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(sgs_per_tg * 32u, 1, 1)];
}

static inline void dgm_encode_gemm_prefill(
    id<MTLComputeCommandEncoder> enc,
    const DgMetalEngine *eng,
    id<MTLBuffer> q_i8,
    id<MTLBuffer> q_sx,
    id<MTLBuffer> wt_i8,
    id<MTLBuffer> row_scale,
    id<MTLBuffer> out_buf,
    uint32_t rows,
    uint32_t T,
    uint32_t nb,
    uint32_t out_stride,
    uint32_t accum,
    uint32_t use_row_scale
) {
    DgmGemmParams gp = { rows, T, nb, out_stride, accum, use_row_scale };
    if (eng->has_metal4 && eng->p_gemm_m4_32x64 && T >= 8u) {
        [enc setComputePipelineState:eng->p_gemm_m4_32x64];
        [enc setBuffer:q_i8 offset:0 atIndex:0];
        [enc setBuffer:q_sx offset:0 atIndex:1];
        [enc setBuffer:wt_i8 offset:0 atIndex:2];
        [enc setBuffer:row_scale offset:0 atIndex:3];
        [enc setBuffer:out_buf offset:0 atIndex:4];
        [enc setBytes:&gp length:sizeof(gp) atIndex:5];
        uint32_t gx = (rows + 63u) / 64u;
        uint32_t gy = (T + 31u) / 32u;
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        uint32_t t_groups = (T + 3u) >> 2u;
        [enc setBuffer:q_i8 offset:0 atIndex:0];
        [enc setBuffer:q_sx offset:0 atIndex:1];
        [enc setBuffer:wt_i8 offset:0 atIndex:2];
        [enc setBuffer:row_scale offset:0 atIndex:3];
        [enc setBuffer:out_buf offset:0 atIndex:4];
        [enc setBytes:&gp length:sizeof(gp) atIndex:5];
        dgm_dispatch_sgs(enc, eng->p_gemm_q8_4t, rows * t_groups, 4u);
    }
}

DgMetalEngine *dg_metal_open(
    const float *cos_tab,
    const float *sin_tab,
    char *err,
    size_t errcap
) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { dgm_set_err(err, errcap, "no Metal GPU device"); return NULL; }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) { dgm_set_err(err, errcap, "cannot create Metal command queue"); return NULL; }

        NSString *src = [[NSString alloc] initWithBytes:DG_METAL_KERNEL_SRC
                                                 length:DG_METAL_KERNEL_SRC_LEN
                                               encoding:NSUTF8StringEncoding];
        if (!src) { dgm_set_err(err, errcap, "embedded Metal source decode failed"); return NULL; }

        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        int has_m4 = 0;
        const char *force_m3 = getenv("DRAGOON_FORCE_METAL3");
        int allow_m4 = !(force_m3 && force_m3[0] == '1');
        if (allow_m4) {
            if (@available(macOS 26.0, *)) {
                opts.languageVersion = MTLLanguageVersion4_0;
                has_m4 = 1;
            }
        }
        if (!has_m4) {
            opts.languageVersion = MTLLanguageVersion3_1;
        }

        NSError *nsErr = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&nsErr];
        if (!lib && has_m4) {
            fprintf(stderr, "[dragoon-metal] Metal 4 compile error (falling back to 3.1): %s\n",
                    nsErr ? [[nsErr localizedDescription] UTF8String] : "unknown");
            has_m4 = 0;
            opts.languageVersion = MTLLanguageVersion3_1;
            nsErr = nil;
            lib = [dev newLibraryWithSource:src options:opts error:&nsErr];
        }
        if (!lib) {
            dgm_set_err(err, errcap, nsErr ? [[nsErr localizedDescription] UTF8String] : "Metal compile failed");
            return NULL;
        }

        DgMetalEngine *eng = (DgMetalEngine *)calloc(1, sizeof(DgMetalEngine));
        if (!eng) { dgm_set_err(err, errcap, "oom"); return NULL; }
        eng->device = dev;
        eng->queue = q;
        eng->lib = lib;
        eng->has_metal4 = has_m4;

        eng->p_embed            = dgm_make_pipe(dev, lib, @"dg_m_embed", 1, err, errcap);
        eng->p_quant_qkv        = dgm_make_pipe(dev, lib, @"dg_m_quant_qkv", 1, err, errcap);
        eng->p_quant_gu         = dgm_make_pipe(dev, lib, @"dg_m_quant_gu", 1, err, errcap);
        eng->p_quant_vec        = dgm_make_pipe(dev, lib, @"dg_m_quant_vec", 1, err, errcap);
        eng->p_swiglu_quant     = dgm_make_pipe(dev, lib, @"dg_m_swiglu_quant", 1, err, errcap);
        eng->p_rmsnorm_quant_lm = dgm_make_pipe(dev, lib, @"dg_m_rmsnorm_quant_lm", 1, err, errcap);
        eng->p_gemv_q8_1r       = dgm_make_pipe(dev, lib, @"dg_m_gemv_q8_1r", 1, err, errcap);
        eng->p_gemv_q8_4r       = dgm_make_pipe(dev, lib, @"dg_m_gemv_q8_4r", 1, err, errcap);
        eng->p_gemv_qkv_4r      = dgm_make_pipe(dev, lib, @"dg_m_gemv_qkv_4r", 1, err, errcap);
        eng->p_gemv_gu_4r       = dgm_make_pipe(dev, lib, @"dg_m_gemv_gu_4r", 1, err, errcap);
        eng->p_gemm_q8_4t       = dgm_make_pipe(dev, lib, @"dg_m_gemm_q8_4t", 1, err, errcap);
        eng->p_qk_rope_kv       = dgm_make_pipe(dev, lib, @"dg_m_qk_norm_rope_kv", 1, err, errcap);
        eng->p_gqa_attn         = dgm_make_pipe(dev, lib, @"dg_m_gqa_attn", 1, err, errcap);
        eng->p_gqa_splitk       = dgm_make_pipe(dev, lib, @"dg_m_gqa_splitk", 1, err, errcap);
        eng->p_gqa_reduce       = dgm_make_pipe(dev, lib, @"dg_m_gqa_reduce", 1, err, errcap);
        eng->p_argmax_chunks    = dgm_make_pipe(dev, lib, @"dg_m_argmax_chunks", 1, err, errcap);
        eng->p_argmax_final     = dgm_make_pipe(dev, lib, @"dg_m_argmax_final", 1, err, errcap);

        if (has_m4) {
            char m4err[256] = {0};
            eng->p_gemm_m4_32x64 = dgm_make_pipe(dev, lib, @"dg_m4_gemm_q8_32x64", 1, m4err, sizeof(m4err));
            if (!eng->p_gemm_m4_32x64) {
                fprintf(stderr, "[dragoon-metal] Metal 4 matmul2d pipeline error: %s\n", m4err);
                eng->has_metal4 = 0;
            }
        }

        if (!eng->p_embed || !eng->p_quant_qkv || !eng->p_quant_gu || !eng->p_quant_vec ||
            !eng->p_swiglu_quant || !eng->p_rmsnorm_quant_lm || !eng->p_gemv_q8_1r || !eng->p_gemv_q8_4r ||
            !eng->p_gemv_qkv_4r || !eng->p_gemv_gu_4r || !eng->p_gemm_q8_4t ||
            !eng->p_qk_rope_kv || !eng->p_gqa_attn || !eng->p_gqa_splitk ||
            !eng->p_gqa_reduce || !eng->p_argmax_chunks || !eng->p_argmax_final) {
            dg_metal_close(eng);
            return NULL;
        }

        snprintf(eng->dev_name, sizeof(eng->dev_name), "%s%s",
                 [[dev name] UTF8String],
                 eng->has_metal4 ? " (Metal 4 W8A8)" : " (Metal 3.1 W8A8)");

        size_t cs_bytes = (size_t)DGM_MAX_SEQ * (DGM_HEAD_DIM / 2) * sizeof(float);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        eng->b_cos = dgm_buf_upload(dev, blit, cos_tab, cs_bytes);
        eng->b_sin = dgm_buf_upload(dev, blit, sin_tab, cs_bytes);
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        eng->b_tok_ids    = dgm_buf_shared(dev, (size_t)DGM_MAX_SEQ * sizeof(int32_t));
        eng->b_k_cache    = dgm_buf_priv(dev, (size_t)DGM_N_LAYERS * DGM_MAX_SEQ * DGM_KV_DIM * sizeof(uint16_t));
        eng->b_v_cache    = dgm_buf_priv(dev, (size_t)DGM_N_LAYERS * DGM_MAX_SEQ * DGM_KV_DIM * sizeof(uint16_t));
        eng->b_h          = dgm_buf_priv(dev, (size_t)DGM_PREFILL_TILE * DGM_D_MODEL * sizeof(float));
        eng->b_q_buf      = dgm_buf_priv(dev, (size_t)DGM_PREFILL_TILE * DGM_D_MODEL * sizeof(float));
        eng->b_k_buf      = dgm_buf_priv(dev, (size_t)DGM_PREFILL_TILE * DGM_KV_DIM * sizeof(float));
        eng->b_v_buf      = dgm_buf_priv(dev, (size_t)DGM_PREFILL_TILE * DGM_KV_DIM * sizeof(float));
        eng->b_att        = dgm_buf_priv(dev, (size_t)DGM_PREFILL_TILE * DGM_D_MODEL * sizeof(float));
        eng->b_ff_g       = dgm_buf_priv(dev, (size_t)DGM_PREFILL_TILE * DGM_D_FF_FULL * sizeof(float));
        eng->b_ff_u       = dgm_buf_priv(dev, (size_t)DGM_PREFILL_TILE * DGM_D_FF_FULL * sizeof(float));
        eng->b_q_i8       = dgm_buf_priv(dev, (size_t)DGM_PREFILL_TILE * DGM_D_FF_FULL);
        eng->b_q_sx       = dgm_buf_priv(dev, (size_t)DGM_PREFILL_TILE * (DGM_D_FF_FULL / 64) * sizeof(float));
        eng->b_q2_i8      = dgm_buf_priv(dev, (size_t)DGM_PREFILL_TILE * DGM_D_MODEL);
        eng->b_q2_sx      = dgm_buf_priv(dev, (size_t)DGM_PREFILL_TILE * (DGM_D_MODEL / 64) * sizeof(float));
        eng->b_q3_i8      = dgm_buf_priv(dev, (size_t)DGM_PREFILL_TILE * DGM_D_MODEL);
        eng->b_q3_sx      = dgm_buf_priv(dev, (size_t)DGM_PREFILL_TILE * (DGM_D_MODEL / 64) * sizeof(float));
        eng->b_part_ml    = dgm_buf_priv(dev, 512 * sizeof(float));
        eng->b_part_o     = dgm_buf_priv(dev, 256 * 64 * sizeof(float));
        eng->b_logits     = dgm_buf_shared(dev, (size_t)DGM_VOCAB * sizeof(float));
        eng->b_chunk_vals = dgm_buf_priv(dev, 32 * sizeof(float));
        eng->b_chunk_ids  = dgm_buf_priv(dev, 32 * sizeof(int32_t));
        eng->b_out_id     = dgm_buf_shared(dev, sizeof(int32_t));

        if (!eng->b_cos || !eng->b_sin || !eng->b_tok_ids || !eng->b_k_cache || !eng->b_v_cache ||
            !eng->b_h || !eng->b_q_buf || !eng->b_k_buf || !eng->b_v_buf || !eng->b_att ||
            !eng->b_ff_g || !eng->b_ff_u || !eng->b_q_i8 || !eng->b_q_sx || !eng->b_q2_i8 ||
            !eng->b_q2_sx || !eng->b_q3_i8 || !eng->b_q3_sx || !eng->b_part_ml || !eng->b_part_o ||
            !eng->b_logits || !eng->b_chunk_vals || !eng->b_chunk_ids || !eng->b_out_id) {
            dgm_set_err(err, errcap, "Metal scratch buffer allocation failed");
            dg_metal_close(eng);
            return NULL;
        }
        return eng;
    }
}

void dg_metal_close(DgMetalEngine *eng) {
    if (!eng) return;
    @autoreleasepool {
        eng->b_cos = nil; eng->b_sin = nil; eng->b_tok_ids = nil;
        eng->b_k_cache = nil; eng->b_v_cache = nil;
        eng->b_h = nil; eng->b_q_buf = nil; eng->b_k_buf = nil; eng->b_v_buf = nil;
        eng->b_att = nil; eng->b_ff_g = nil; eng->b_ff_u = nil;
        eng->b_q_i8 = nil; eng->b_q_sx = nil; eng->b_q2_i8 = nil; eng->b_q2_sx = nil;
        eng->b_q3_i8 = nil; eng->b_q3_sx = nil;
        eng->b_part_ml = nil; eng->b_part_o = nil;
        eng->b_logits = nil; eng->b_chunk_vals = nil; eng->b_chunk_ids = nil; eng->b_out_id = nil;
        eng->p_embed = nil; eng->p_quant_qkv = nil; eng->p_quant_gu = nil;
        eng->p_quant_vec = nil; eng->p_swiglu_quant = nil; eng->p_rmsnorm_quant_lm = nil;
        eng->p_gemv_q8_1r = nil; eng->p_gemv_q8_4r = nil; eng->p_gemv_qkv_4r = nil; eng->p_gemv_gu_4r = nil;
        eng->p_gemm_q8_4t = nil; eng->p_gemm_m4_32x64 = nil;
        eng->p_qk_rope_kv = nil; eng->p_gqa_attn = nil; eng->p_gqa_splitk = nil;
        eng->p_gqa_reduce = nil; eng->p_argmax_chunks = nil; eng->p_argmax_final = nil;
        eng->lib = nil; eng->queue = nil; eng->device = nil;
        free(eng);
    }
}

int dg_metal_has_metal4(const DgMetalEngine *eng) {
    return (eng && eng->has_metal4) ? 1 : 0;
}

const char *dg_metal_device_name(const DgMetalEngine *eng) {
    return eng ? eng->dev_name : "none";
}

DgMetalModel *dg_metal_model_upload(
    DgMetalEngine *eng,
    const DgMetalModelDesc *desc,
    char *err,
    size_t errcap
) {
    if (!eng || !desc) return NULL;
    @autoreleasepool {
        DgMetalModel *mm = (DgMetalModel *)calloc(1, sizeof(DgMetalModel));
        if (!mm) { dgm_set_err(err, errcap, "oom"); return NULL; }
        mm->rms_eps = desc->rms_eps;

        id<MTLDevice> dev = eng->device;
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];

        mm->emb_scales = dgm_buf_upload(dev, blit, desc->emb_scales, (size_t)DGM_VOCAB * sizeof(float));
        mm->emb_codes  = dgm_buf_upload(dev, blit, desc->emb_codes,  (size_t)DGM_VOCAB * DGM_D_MODEL);
        mm->final_norm = dgm_buf_upload(dev, blit, desc->final_norm, (size_t)DGM_D_MODEL * sizeof(float));
        if (!mm->emb_scales || !mm->emb_codes || !mm->final_norm) {
            [blit endEncoding];
            dgm_set_err(err, errcap, "failed to upload Dragoon embeddings to Metal");
            dg_metal_model_free(mm);
            return NULL;
        }

        for (int l = 0; l < DGM_N_LAYERS; l++) {
            const DgMetalLayerDesc *dl = &desc->layers[l];
            DgmLayerBufs *ml = &mm->layers[l];
            ml->rms_a   = dgm_buf_upload(dev, blit, dl->rms_a,   1024 * sizeof(float));
            ml->rms_f   = dgm_buf_upload(dev, blit, dl->rms_f,   1024 * sizeof(float));
            ml->rms_q   = dgm_buf_upload(dev, blit, dl->rms_q,     64 * sizeof(float));
            ml->rms_k   = dgm_buf_upload(dev, blit, dl->rms_k,     64 * sizeof(float));
            ml->sc_q    = dgm_buf_upload(dev, blit, dl->sc_q,    1024 * sizeof(float));
            ml->sc_k    = dgm_buf_upload(dev, blit, dl->sc_k,    1024 * sizeof(float));
            ml->sc_v    = dgm_buf_upload(dev, blit, dl->sc_v,    1024 * sizeof(float));
            ml->sc_o    = dgm_buf_upload(dev, blit, dl->sc_o,    1024 * sizeof(float));
            ml->sc_g    = dgm_buf_upload(dev, blit, dl->sc_g,    1024 * sizeof(float));
            ml->sc_u    = dgm_buf_upload(dev, blit, dl->sc_u,    1024 * sizeof(float));
            ml->sc_d    = dgm_buf_upload(dev, blit, dl->sc_d,    2816 * sizeof(float));
            ml->wt_q    = dgm_buf_upload(dev, blit, dl->wt_q,    1024ULL * 1024);
            ml->wt_k    = dgm_buf_upload(dev, blit, dl->wt_k,     256ULL * 1024);
            ml->wt_v    = dgm_buf_upload(dev, blit, dl->wt_v,     256ULL * 1024);
            ml->wt_o    = dgm_buf_upload(dev, blit, dl->wt_o,    1024ULL * 1024);
            ml->wt_g    = dgm_buf_upload(dev, blit, dl->wt_g,    2816ULL * 1024);
            ml->wt_u    = dgm_buf_upload(dev, blit, dl->wt_u,    2816ULL * 1024);
            ml->wt_d_lo = dgm_buf_upload(dev, blit, dl->wt_d_lo, 1024ULL * 1408);
            ml->wt_d_hi = dgm_buf_upload(dev, blit, dl->wt_d_hi, 1024ULL * 1408);
            if (!ml->rms_a || !ml->rms_f || !ml->rms_q || !ml->rms_k ||
                !ml->sc_q || !ml->sc_k || !ml->sc_v || !ml->sc_o || !ml->sc_g || !ml->sc_u || !ml->sc_d ||
                !ml->wt_q || !ml->wt_k || !ml->wt_v || !ml->wt_o || !ml->wt_g || !ml->wt_u ||
                !ml->wt_d_lo || !ml->wt_d_hi) {
                [blit endEncoding];
                dgm_set_err(err, errcap, "failed to upload Dragoon layer weights to Metal");
                dg_metal_model_free(mm);
                return NULL;
            }
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return mm;
    }
}

void dg_metal_model_free(DgMetalModel *mm) {
    if (!mm) return;
    @autoreleasepool {
        mm->emb_scales = nil;
        mm->emb_codes  = nil;
        mm->final_norm = nil;
        for (int l = 0; l < DGM_N_LAYERS; l++) {
            DgmLayerBufs *ml = &mm->layers[l];
            ml->rms_a = nil; ml->rms_f = nil; ml->rms_q = nil; ml->rms_k = nil;
            ml->sc_q = nil; ml->sc_k = nil; ml->sc_v = nil; ml->sc_o = nil;
            ml->sc_g = nil; ml->sc_u = nil; ml->sc_d = nil;
            ml->wt_q = nil; ml->wt_k = nil; ml->wt_v = nil; ml->wt_o = nil;
            ml->wt_g = nil; ml->wt_u = nil; ml->wt_d_lo = nil; ml->wt_d_hi = nil;
        }
        free(mm);
    }
}

int32_t dg_metal_forward_tile(
    DgMetalEngine *eng,
    const DgMetalModel *mm,
    const int32_t *toks,
    int T,
    int pos0,
    int ffn_width,
    int want_next_tok
) {
    if (!eng || !mm || !toks || T <= 0 || T > DGM_PREFILL_TILE || pos0 < 0 || pos0 + T > DGM_MAX_SEQ) {
        return -1;
    }
    @autoreleasepool {
        int32_t *tok_dst = (int32_t *)[eng->b_tok_ids contents];
        memcpy(tok_dst + pos0, toks, (size_t)T * sizeof(int32_t));

        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        /* 1. Embedding lookup */
        {
            DgmEmbedParams ep = { (uint32_t)T, (uint32_t)pos0 };
            [enc setComputePipelineState:eng->p_embed];
            [enc setBuffer:eng->b_tok_ids offset:0 atIndex:0];
            [enc setBuffer:mm->emb_scales offset:0 atIndex:1];
            [enc setBuffer:mm->emb_codes offset:0 atIndex:2];
            [enc setBuffer:eng->b_h offset:0 atIndex:3];
            [enc setBytes:&ep length:sizeof(ep) atIndex:4];
            uint32_t total = (uint32_t)T * 256u;
            [enc dispatchThreadgroups:MTLSizeMake((total + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        const float attn_sc = 1.0f / sqrtf((float)DGM_HEAD_DIM);
        const uint32_t uT = (uint32_t)T;
        const uint32_t uFF = (uint32_t)ffn_width;
        const uint32_t q16_blks = uT * 16u;

        /* 2. 24 Causal Transformer Layers */
        for (int l = 0; l < DGM_N_LAYERS; l++) {
            const DgmLayerBufs *ml = &mm->layers[l];
            uint32_t kv_loff = (uint32_t)l * (uint32_t)DGM_MAX_SEQ * (uint32_t)DGM_KV_DIM;

            /* 2a. Fused Pre-Attn RMSNorm + 3x Q/K/V SmoothQuant */
            {
                DgmQuantQkvParams qp = { q16_blks, mm->rms_eps };
                [enc setBuffer:eng->b_h offset:0 atIndex:0];
                [enc setBuffer:ml->rms_a offset:0 atIndex:1];
                [enc setBuffer:ml->sc_q offset:0 atIndex:2];
                [enc setBuffer:ml->sc_k offset:0 atIndex:3];
                [enc setBuffer:ml->sc_v offset:0 atIndex:4];
                [enc setBuffer:eng->b_q_i8 offset:0 atIndex:5];
                [enc setBuffer:eng->b_q_sx offset:0 atIndex:6];
                [enc setBuffer:eng->b_q2_i8 offset:0 atIndex:7];
                [enc setBuffer:eng->b_q2_sx offset:0 atIndex:8];
                [enc setBuffer:eng->b_q3_i8 offset:0 atIndex:9];
                [enc setBuffer:eng->b_q3_sx offset:0 atIndex:10];
                [enc setBytes:&qp length:sizeof(qp) atIndex:11];
                dgm_dispatch_sgs(enc, eng->p_quant_qkv, q16_blks, 4u);
            }

            /* 2b. Q/K/V Projections */
            if (T == 1) {
                [enc setBuffer:eng->b_q_i8 offset:0 atIndex:0];
                [enc setBuffer:eng->b_q_sx offset:0 atIndex:1];
                [enc setBuffer:eng->b_q2_i8 offset:0 atIndex:2];
                [enc setBuffer:eng->b_q2_sx offset:0 atIndex:3];
                [enc setBuffer:eng->b_q3_i8 offset:0 atIndex:4];
                [enc setBuffer:eng->b_q3_sx offset:0 atIndex:5];
                [enc setBuffer:ml->wt_q offset:0 atIndex:6];
                [enc setBuffer:ml->wt_k offset:0 atIndex:7];
                [enc setBuffer:ml->wt_v offset:0 atIndex:8];
                [enc setBuffer:eng->b_q_buf offset:0 atIndex:9];
                [enc setBuffer:eng->b_k_buf offset:0 atIndex:10];
                [enc setBuffer:eng->b_v_buf offset:0 atIndex:11];
                dgm_dispatch_sgs(enc, eng->p_gemv_qkv_4r, 1536u, 8u);
            } else {
                dgm_encode_gemm_prefill(enc, eng, eng->b_q_i8, eng->b_q_sx, ml->wt_q, mm->final_norm,
                                        eng->b_q_buf, 1024u, uT, 16u, 1024u, 0u, 0u);
                dgm_encode_gemm_prefill(enc, eng, eng->b_q2_i8, eng->b_q2_sx, ml->wt_k, mm->final_norm,
                                        eng->b_k_buf, 256u, uT, 16u, 256u, 0u, 0u);
                dgm_encode_gemm_prefill(enc, eng, eng->b_q3_i8, eng->b_q3_sx, ml->wt_v, mm->final_norm,
                                        eng->b_v_buf, 256u, uT, 16u, 256u, 0u, 0u);
            }

            /* 2c. Q/K RMSNorm + Split-Half RoPE + BF16 KV cache write */
            {
                DgmQkRopeParams rp = { uT, (uint32_t)pos0, kv_loff, mm->rms_eps };
                [enc setBuffer:eng->b_q_buf offset:0 atIndex:0];
                [enc setBuffer:eng->b_k_buf offset:0 atIndex:1];
                [enc setBuffer:eng->b_v_buf offset:0 atIndex:2];
                [enc setBuffer:ml->rms_q offset:0 atIndex:3];
                [enc setBuffer:ml->rms_k offset:0 atIndex:4];
                [enc setBuffer:eng->b_cos offset:0 atIndex:5];
                [enc setBuffer:eng->b_sin offset:0 atIndex:6];
                [enc setBuffer:eng->b_k_cache offset:0 atIndex:7];
                [enc setBuffer:eng->b_v_cache offset:0 atIndex:8];
                [enc setBytes:&rp length:sizeof(rp) atIndex:9];
                dgm_dispatch_sgs(enc, eng->p_qk_rope_kv, uT * 20u, 4u);
            }

            /* 2d + 2e. Causal GQA Attention + O projection + residual (fused O-quant on T == 1!) */
            if (T == 1) {
                DgmAttnParams ap = { 1u, (uint32_t)pos0, kv_loff, attn_sc };
                [enc setBuffer:eng->b_q_buf offset:0 atIndex:0];
                [enc setBuffer:eng->b_k_cache offset:0 atIndex:1];
                [enc setBuffer:eng->b_v_cache offset:0 atIndex:2];
                [enc setBuffer:eng->b_part_ml offset:0 atIndex:3];
                [enc setBuffer:eng->b_part_o offset:0 atIndex:4];
                [enc setBytes:&ap length:sizeof(ap) atIndex:5];
                dgm_dispatch_sgs(enc, eng->p_gqa_splitk, 256u, 4u);

                [enc setBuffer:eng->b_part_ml offset:0 atIndex:0];
                [enc setBuffer:eng->b_part_o offset:0 atIndex:1];
                [enc setBuffer:ml->sc_o offset:0 atIndex:2];
                [enc setBuffer:eng->b_q_i8 offset:0 atIndex:3];
                [enc setBuffer:eng->b_q_sx offset:0 atIndex:4];
                dgm_dispatch_sgs(enc, eng->p_gqa_reduce, 16u, 4u);

                DgmGemmParams gp = { 1024u, 1u, 16u, 1024u, 1u, 0u };
                [enc setBuffer:eng->b_q_i8 offset:0 atIndex:0];
                [enc setBuffer:eng->b_q_sx offset:0 atIndex:1];
                [enc setBuffer:ml->wt_o offset:0 atIndex:2];
                [enc setBuffer:mm->final_norm offset:0 atIndex:3];
                [enc setBuffer:eng->b_h offset:0 atIndex:4];
                [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                dgm_dispatch_sgs(enc, eng->p_gemv_q8_1r, 1024u, 8u);
            } else {
                DgmAttnParams ap = { uT, (uint32_t)pos0, kv_loff, attn_sc };
                [enc setBuffer:eng->b_q_buf offset:0 atIndex:0];
                [enc setBuffer:eng->b_k_cache offset:0 atIndex:1];
                [enc setBuffer:eng->b_v_cache offset:0 atIndex:2];
                [enc setBuffer:eng->b_att offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                dgm_dispatch_sgs(enc, eng->p_gqa_attn, uT * 16u, 4u);

                DgmQuantVecParams qvp = { q16_blks, 16u, 1024u, 0u, 1u };
                [enc setBuffer:eng->b_att offset:0 atIndex:0];
                [enc setBuffer:ml->sc_o offset:0 atIndex:1];
                [enc setBuffer:eng->b_q_i8 offset:0 atIndex:2];
                [enc setBuffer:eng->b_q_sx offset:0 atIndex:3];
                [enc setBytes:&qvp length:sizeof(qvp) atIndex:4];
                dgm_dispatch_sgs(enc, eng->p_quant_vec, q16_blks, 4u);

                dgm_encode_gemm_prefill(enc, eng, eng->b_q_i8, eng->b_q_sx, ml->wt_o, mm->final_norm,
                                        eng->b_h, 1024u, uT, 16u, 1024u, 1u, 0u);
            }

            /* 2f. Fused Pre-FFN RMSNorm + 2x Gate/Up SmoothQuant */
            {
                DgmQuantQkvParams qp = { q16_blks, mm->rms_eps };
                [enc setBuffer:eng->b_h offset:0 atIndex:0];
                [enc setBuffer:ml->rms_f offset:0 atIndex:1];
                [enc setBuffer:ml->sc_g offset:0 atIndex:2];
                [enc setBuffer:ml->sc_u offset:0 atIndex:3];
                [enc setBuffer:eng->b_q_i8 offset:0 atIndex:4];
                [enc setBuffer:eng->b_q_sx offset:0 atIndex:5];
                [enc setBuffer:eng->b_q2_i8 offset:0 atIndex:6];
                [enc setBuffer:eng->b_q2_sx offset:0 atIndex:7];
                [enc setBytes:&qp length:sizeof(qp) atIndex:8];
                dgm_dispatch_sgs(enc, eng->p_quant_gu, q16_blks, 4u);
            }

            /* 2g. Gate + Up Projections */
            if (T == 1) {
                DgmGemmGuParams gup = { uFF, 1u };
                [enc setBuffer:eng->b_q_i8 offset:0 atIndex:0];
                [enc setBuffer:eng->b_q_sx offset:0 atIndex:1];
                [enc setBuffer:eng->b_q2_i8 offset:0 atIndex:2];
                [enc setBuffer:eng->b_q2_sx offset:0 atIndex:3];
                [enc setBuffer:ml->wt_g offset:0 atIndex:4];
                [enc setBuffer:ml->wt_u offset:0 atIndex:5];
                [enc setBuffer:eng->b_ff_g offset:0 atIndex:6];
                [enc setBuffer:eng->b_ff_u offset:0 atIndex:7];
                [enc setBytes:&gup length:sizeof(gup) atIndex:8];
                dgm_dispatch_sgs(enc, eng->p_gemv_gu_4r, uFF * 2u, 8u);
            } else {
                dgm_encode_gemm_prefill(enc, eng, eng->b_q_i8, eng->b_q_sx, ml->wt_g, mm->final_norm,
                                        eng->b_ff_g, uFF, uT, 16u, 2816u, 0u, 0u);
                dgm_encode_gemm_prefill(enc, eng, eng->b_q2_i8, eng->b_q2_sx, ml->wt_u, mm->final_norm,
                                        eng->b_ff_u, uFF, uT, 16u, 2816u, 0u, 0u);
            }

            /* 2h. Fused SwiGLU + W_down SmoothQuant + W_down Projection (lo + optional hi) */
            {
                uint32_t tb22 = uT * 22u;
                DgmSwigluQuantParams sq0 = { tb22, 22u, 0u };
                [enc setBuffer:eng->b_ff_g offset:0 atIndex:0];
                [enc setBuffer:eng->b_ff_u offset:0 atIndex:1];
                [enc setBuffer:ml->sc_d offset:0 atIndex:2];
                [enc setBuffer:eng->b_q_i8 offset:0 atIndex:3];
                [enc setBuffer:eng->b_q_sx offset:0 atIndex:4];
                [enc setBytes:&sq0 length:sizeof(sq0) atIndex:5];
                dgm_dispatch_sgs(enc, eng->p_swiglu_quant, tb22, 4u);

                if (T == 1) {
                    DgmGemmParams gp = { 1024u, 1u, 22u, 1024u, 1u, 0u };
                    [enc setBuffer:eng->b_q_i8 offset:0 atIndex:0];
                    [enc setBuffer:eng->b_q_sx offset:0 atIndex:1];
                    [enc setBuffer:ml->wt_d_lo offset:0 atIndex:2];
                    [enc setBuffer:mm->final_norm offset:0 atIndex:3];
                    [enc setBuffer:eng->b_h offset:0 atIndex:4];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                    dgm_dispatch_sgs(enc, eng->p_gemv_q8_1r, 1024u, 8u);
                } else {
                    dgm_encode_gemm_prefill(enc, eng, eng->b_q_i8, eng->b_q_sx, ml->wt_d_lo, mm->final_norm,
                                            eng->b_h, 1024u, uT, 22u, 1024u, 1u, 0u);
                }

                if (ffn_width == DGM_D_FF_FULL) {
                    DgmSwigluQuantParams sq1 = { tb22, 22u, DGM_D_FF_HALF };
                    [enc setBuffer:eng->b_ff_g offset:0 atIndex:0];
                    [enc setBuffer:eng->b_ff_u offset:0 atIndex:1];
                    [enc setBuffer:ml->sc_d offset:0 atIndex:2];
                    [enc setBuffer:eng->b_q_i8 offset:0 atIndex:3];
                    [enc setBuffer:eng->b_q_sx offset:0 atIndex:4];
                    [enc setBytes:&sq1 length:sizeof(sq1) atIndex:5];
                    dgm_dispatch_sgs(enc, eng->p_swiglu_quant, tb22, 4u);

                    if (T == 1) {
                        DgmGemmParams gp = { 1024u, 1u, 22u, 1024u, 1u, 0u };
                        [enc setBuffer:eng->b_q_i8 offset:0 atIndex:0];
                        [enc setBuffer:eng->b_q_sx offset:0 atIndex:1];
                        [enc setBuffer:ml->wt_d_hi offset:0 atIndex:2];
                        [enc setBuffer:mm->final_norm offset:0 atIndex:3];
                        [enc setBuffer:eng->b_h offset:0 atIndex:4];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                        dgm_dispatch_sgs(enc, eng->p_gemv_q8_1r, 1024u, 8u);
                    } else {
                        dgm_encode_gemm_prefill(enc, eng, eng->b_q_i8, eng->b_q_sx, ml->wt_d_hi, mm->final_norm,
                                                eng->b_h, 1024u, uT, 22u, 1024u, 1u, 0u);
                    }
                }
            }
        }

        if (!want_next_tok) {
            [enc endEncoding];
            [cb commit];
            return -1;
        }

        /* 3. Fused Final RMSNorm + Tied LM Head + Greedy Argmax */
        {
            DgmLmQuantParams lqp = { mm->rms_eps, (uint32_t)(T - 1) * 1024u };
            [enc setBuffer:eng->b_h offset:0 atIndex:0];
            [enc setBuffer:mm->final_norm offset:0 atIndex:1];
            [enc setBuffer:eng->b_q_i8 offset:0 atIndex:2];
            [enc setBuffer:eng->b_q_sx offset:0 atIndex:3];
            [enc setBytes:&lqp length:sizeof(lqp) atIndex:4];
            dgm_dispatch_sgs(enc, eng->p_rmsnorm_quant_lm, 16u, 4u);

            DgmGemmParams lmp = { DGM_VOCAB, 1u, 16u, DGM_VOCAB, 0u, 1u };
            [enc setBuffer:eng->b_q_i8 offset:0 atIndex:0];
            [enc setBuffer:eng->b_q_sx offset:0 atIndex:1];
            [enc setBuffer:mm->emb_codes offset:0 atIndex:2];
            [enc setBuffer:mm->emb_scales offset:0 atIndex:3];
            [enc setBuffer:eng->b_logits offset:0 atIndex:4];
            [enc setBytes:&lmp length:sizeof(lmp) atIndex:5];
            dgm_dispatch_sgs(enc, eng->p_gemv_q8_4r, DGM_VOCAB / 4u, 4u);

            [enc setBuffer:eng->b_logits offset:0 atIndex:0];
            [enc setBuffer:eng->b_chunk_vals offset:0 atIndex:1];
            [enc setBuffer:eng->b_chunk_ids offset:0 atIndex:2];
            dgm_dispatch_sgs(enc, eng->p_argmax_chunks, 32u, 4u);

            [enc setBuffer:eng->b_chunk_vals offset:0 atIndex:0];
            [enc setBuffer:eng->b_chunk_ids offset:0 atIndex:1];
            [enc setBuffer:eng->b_out_id offset:0 atIndex:2];
            dgm_dispatch_sgs(enc, eng->p_argmax_final, 1u, 1u);
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return ((const int32_t *)[eng->b_out_id contents])[0];
    }
}

int dg_metal_copy_last_logits(const DgMetalEngine *eng, float *out_logits32k) {
    if (!eng || !out_logits32k || !eng->b_logits) return -1;
    memcpy(out_logits32k, [eng->b_logits contents], (size_t)DGM_VOCAB * sizeof(float));
    return 0;
}
