/* Firm reason: 5 (Apple Silicon Metal 4 / 3.1 W8A8 compute host + public CoreML availability probe
   for psionic-zealot-gate-serve, Issue #1295 / ZL-04; zero private AppleNeuralEngine.framework). */
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "zealot-gate-metal-host.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint32_t T, T_pad; float eps; } ZgEmbedParams;
typedef struct { uint32_t T, T_pad; float eps, loop_scale; uint32_t has_res, out_f32_only; } ZgNormI8Params;
typedef struct { uint32_t T_pad, N, K, K_stride; } ZgGemmParams;
typedef struct { uint32_t T, T_pad; float eps, x0_alpha, q_attn_scale; } ZgQkvRopeParams;
typedef struct { uint32_t T, T_pad, state_len, window, is_global; } ZgAttnParams;
typedef struct { uint32_t T, T_pad, ffn_dim; } ZgSwigluParams;
typedef struct { uint32_t T, rank, accumulate, d_out, out_stride, _pad; } ZgLoraParams;

typedef struct {
    id<MTLBuffer> rms_a, rms_f, rms_q, rms_k;
    id<MTLBuffer> wqkv_sc, wo_sc, wgate_sc, wffgu_sc, wfd_sc;
    id<MTLBuffer> wqkv_i8, wo_i8, wgate_i8, wffgu_i8, wfd_i8, wfd640_i8;
    float x0_alpha;
    float alpha_loop;
} ZgLayerBufs;

struct ZgMetalEngine {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    int has_metal4;
    char dev_name[128];

    id<MTLComputePipelineState> p_embed;
    id<MTLComputePipelineState> p_embed_norm_i8;
    id<MTLComputePipelineState> p_res_norm_i8;
    id<MTLComputePipelineState> p_gemm_m4;
    id<MTLComputePipelineState> p_gemm_m4_qkvg_rope;
    id<MTLComputePipelineState> p_gemm_m4_qkvg_rope_16x64;
    id<MTLComputePipelineState> p_gemm_m4_64x32;
    id<MTLComputePipelineState> p_gemm_m4_64x16;
    id<MTLComputePipelineState> p_gemm_m4_32x16;
    id<MTLComputePipelineState> p_gemm_m4_32x32;
    id<MTLComputePipelineState> p_gemm_m4_16x16;
    id<MTLComputePipelineState> p_gemm_m4_16x32;
    id<MTLComputePipelineState> p_gemm_m3;
    id<MTLComputePipelineState> p_gemm_m3_64x64;
    id<MTLComputePipelineState> p_gate12;
    id<MTLComputePipelineState> p_qkv_rope;
    id<MTLComputePipelineState> p_attn_m4;
    id<MTLComputePipelineState> p_attn_m3;
    id<MTLComputePipelineState> p_attn_m3_quant_i8;
    id<MTLComputePipelineState> p_quant_h768;
    id<MTLComputePipelineState> p_swiglu_i8;
    id<MTLComputePipelineState> p_heads26;
    id<MTLComputePipelineState> p_final_norm_heads26;
    id<MTLComputePipelineState> p_lora_delta;
    id<MTLComputePipelineState> p_qkv_rope_lora;
    id<MTLComputePipelineState> p_add_f32;

    /* ZQ8L0001 (350M D=1024, L=24, H=16, HKV=4, F={1408, 2816}) pipelines & buffers */
    id<MTLComputePipelineState> p_l_embed_norm_i8;
    id<MTLComputePipelineState> p_l_res_norm_i8;
    id<MTLComputePipelineState> p_l_qkv_rope;
    id<MTLComputePipelineState> p_l_attn_m4;
    id<MTLComputePipelineState> p_l_attn_m3;
    id<MTLComputePipelineState> p_l_quant_h1024;
    id<MTLComputePipelineState> p_l_swiglu_i8;
    id<MTLComputePipelineState> p_l_final_norm_heads26;
    int is_large;

    uint32_t window;
    float rope_theta;
    float eps;

    id<MTLBuffer> b_emb_c, b_emb_s, b_inv_freq, b_fnorm, b_wheads, b_bheads;
    ZgLayerBufs layers[16];
    ZgLayerBufs layers_l[24];

    /* Optional frozen zealot-base-96m-q8-v1 trunk for ZCT1 cartridges */
    int has_base_trunk;
    uint32_t base_window;
    float base_eps;
    id<MTLBuffer> base_emb_c, base_emb_s, base_inv_freq, base_fnorm;
    ZgLayerBufs base_layers[16];

    /* Cached ZCT1 LoRA weight arena (zero-copy steady-state Metal 4 cartridge calls!) */
    uint64_t cached_lora_hash;
    int cached_lora_nslices;
    size_t cached_lora_cap;
    id<MTLBuffer> b_lora_arena;
    size_t cached_a_off[512];
    size_t cached_b_off[512];
    int cached_layer[512];
    int cached_is_o[512];
    int cached_rank[512];
    int cached_d_out[512];

    int cap_tpad;
    id<MTLBuffer> b_tok, b_doc, b_cnd, b_pos;
    id<MTLBuffer> b_xh, b_x0_f32, b_x0kv, b_act768_i8, b_act1280_i8, b_act_sc;
    id<MTLBuffer> b_qkv_i32, b_res_i32, b_ffgu_i32;
    id<MTLBuffer> b_gate_sig, b_q_h, b_k_h, b_v_h, b_ogated_h;
    id<MTLBuffer> b_norm_f32, b_lora_delta, b_logits;
};

static void zg_set_err(char *err, size_t cap, const char *msg) {
    if (err && cap > 0) snprintf(err, cap, "%s", msg ? msg : "metal error");
}

int zg_coreml_probe_available(void) {
    @autoreleasepool {
        return ([MLModel class] != Nil) ? 1 : 0;
    }
}

static id<MTLComputePipelineState> zg_make_pipe(
    id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name, int req, char *err, size_t cap
) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        if (req) zg_set_err(err, cap, [[NSString stringWithFormat:@"missing Metal kernel %@", name] UTF8String]);
        return nil;
    }
    NSError *nsErr = nil;
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&nsErr];
    if (!ps && req) {
        zg_set_err(err, cap, nsErr ? [[nsErr localizedDescription] UTF8String] : "pipeline build failed");
    }
    return ps;
}

static id<MTLBuffer> zg_buf_shared_alloc(id<MTLDevice> dev, size_t bytes) {
    return [dev newBufferWithLength:(bytes ? bytes : 4) options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> zg_buf_priv_alloc(id<MTLDevice> dev, size_t bytes) {
    return [dev newBufferWithLength:(bytes ? bytes : 4) options:MTLResourceStorageModePrivate];
}

static id<MTLBuffer> zg_buf_priv_copy(id<MTLDevice> dev, id<MTLBlitCommandEncoder> blit, const void *src, size_t bytes) {
    size_t sz = bytes ? bytes : 4;
    id<MTLBuffer> stg = [dev newBufferWithBytes:src length:sz options:MTLResourceStorageModeShared];
    id<MTLBuffer> dst = [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
    [blit copyFromBuffer:stg sourceOffset:0 toBuffer:dst destinationOffset:0 size:sz];
    return dst;
}

ZgMetalEngine *zg_metal_open(const char *shader_path, char *err, size_t errcap) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { zg_set_err(err, errcap, "no Metal GPU device"); return NULL; }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) { zg_set_err(err, errcap, "cannot create Metal command queue"); return NULL; }

        NSError *nsErr = nil;
        NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:shader_path]
                                                  encoding:NSUTF8StringEncoding error:&nsErr];
        if (!src) {
            zg_set_err(err, errcap, nsErr ? [[nsErr localizedDescription] UTF8String] : "cannot read zealot-gate-metal.metal");
            return NULL;
        }

        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        int has_m4 = 0;
        const char *force_m3 = getenv("ZEALOT_FORCE_METAL3");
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
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&nsErr];
        if (!lib && has_m4) {
            fprintf(stderr, "[metal] Metal 4 source compile error (falling back to 3.1): %s\n",
                    nsErr ? [[nsErr localizedDescription] UTF8String] : "unknown");
            has_m4 = 0;
            opts.languageVersion = MTLLanguageVersion3_1;
            nsErr = nil;
            lib = [dev newLibraryWithSource:src options:opts error:&nsErr];
        }
        if (!lib) {
            zg_set_err(err, errcap, nsErr ? [[nsErr localizedDescription] UTF8String] : "Metal compile failed");
            return NULL;
        }

        ZgMetalEngine *eng = (ZgMetalEngine *)calloc(1, sizeof(ZgMetalEngine));
        if (!eng) { zg_set_err(err, errcap, "oom"); return NULL; }
        eng->device = dev;
        eng->queue = q;
        eng->lib = lib;
        eng->has_metal4 = has_m4;

        eng->p_embed            = zg_make_pipe(dev, lib, @"zg_embed", 1, err, errcap);
        eng->p_embed_norm_i8    = zg_make_pipe(dev, lib, @"zg_embed_norm_i8", 1, err, errcap);
        eng->p_res_norm_i8      = zg_make_pipe(dev, lib, @"zg_res_rmsnorm_i8", 1, err, errcap);
        eng->p_gemm_m3          = zg_make_pipe(dev, lib, @"zg_gemm_m3_i8_tiled", 1, err, errcap);
        eng->p_gemm_m3_64x64    = zg_make_pipe(dev, lib, @"zg_gemm_m3_i8_64x64", 0, err, errcap);
        eng->p_gate12           = zg_make_pipe(dev, lib, @"zg_gate12_i8", 1, err, errcap);
        eng->p_qkv_rope         = zg_make_pipe(dev, lib, @"zg_qkv_rmsnorm_rope", 1, err, errcap);
        eng->p_attn_m3          = zg_make_pipe(dev, lib, @"zg_attn_m3_hd64", 1, err, errcap);
        eng->p_attn_m3_quant_i8 = zg_make_pipe(dev, lib, @"zg_attn_m3_quant_i8", 1, err, errcap);
        eng->p_quant_h768       = zg_make_pipe(dev, lib, @"zg_quant_h768_i8", 1, err, errcap);
        eng->p_swiglu_i8   = zg_make_pipe(dev, lib, @"zg_swiglu_i32_i8", 1, err, errcap);
        eng->p_heads26     = zg_make_pipe(dev, lib, @"zg_heads26", 1, err, errcap);
        eng->p_final_norm_heads26 = zg_make_pipe(dev, lib, @"zg_final_norm_heads26", 1, err, errcap);
        eng->p_lora_delta  = zg_make_pipe(dev, lib, @"zg_lora_delta_i8_f32", 0, err, errcap);
        eng->p_qkv_rope_lora = zg_make_pipe(dev, lib, @"zg_qkv_rmsnorm_rope_lora", 0, err, errcap);
        eng->p_add_f32     = zg_make_pipe(dev, lib, @"zg_add_f32", 0, err, errcap);
        eng->p_l_embed_norm_i8      = zg_make_pipe(dev, lib, @"zgl_embed_norm_i8", 0, err, errcap);
        eng->p_l_res_norm_i8        = zg_make_pipe(dev, lib, @"zgl_res_rmsnorm_i8", 0, err, errcap);
        eng->p_l_qkv_rope           = zg_make_pipe(dev, lib, @"zgl_qkv_rmsnorm_rope", 0, err, errcap);
        eng->p_l_attn_m3            = zg_make_pipe(dev, lib, @"zgl_attn_m3_hd64", 0, err, errcap);
        eng->p_l_quant_h1024        = zg_make_pipe(dev, lib, @"zgl_quant_h1024_i8", 0, err, errcap);
        eng->p_l_swiglu_i8          = zg_make_pipe(dev, lib, @"zgl_swiglu_i32_i8", 0, err, errcap);
        eng->p_l_final_norm_heads26 = zg_make_pipe(dev, lib, @"zgl_final_norm_heads26", 0, err, errcap);
        if (has_m4) {
            char m4err[256] = {0};
            eng->p_gemm_m4                 = zg_make_pipe(dev, lib, @"zg_gemm_m4_i8_64x64", 1, m4err, sizeof(m4err));
            eng->p_gemm_m4_qkvg_rope       = zg_make_pipe(dev, lib, @"zg_gemm_m4_qkvg_rope_32x64", 0, m4err, sizeof(m4err));
            eng->p_gemm_m4_qkvg_rope_16x64 = zg_make_pipe(dev, lib, @"zg_gemm_m4_qkvg_rope_16x64", 0, m4err, sizeof(m4err));
            eng->p_gemm_m4_64x32     = zg_make_pipe(dev, lib, @"zg_gemm_m4_i8_64x32", 0, m4err, sizeof(m4err));
            eng->p_gemm_m4_64x16     = zg_make_pipe(dev, lib, @"zg_gemm_m4_i8_64x16", 0, m4err, sizeof(m4err));
            eng->p_gemm_m4_32x16           = zg_make_pipe(dev, lib, @"zg_gemm_m4_i8_32x16", 0, m4err, sizeof(m4err));
            eng->p_gemm_m4_32x32           = zg_make_pipe(dev, lib, @"zg_gemm_m4_i8_32x32", 0, m4err, sizeof(m4err));
            eng->p_gemm_m4_16x16           = zg_make_pipe(dev, lib, @"zg_gemm_m4_i8_16x16", 0, m4err, sizeof(m4err));
            eng->p_gemm_m4_16x32           = zg_make_pipe(dev, lib, @"zg_gemm_m4_i8_16x32", 0, m4err, sizeof(m4err));
            eng->p_attn_m4       = zg_make_pipe(dev, lib, @"zg_attn_flash_m4_hd64", 1, m4err, sizeof(m4err));
            eng->p_l_attn_m4     = zg_make_pipe(dev, lib, @"zgl_attn_flash_m4_hd64", 0, m4err, sizeof(m4err));
            if (!eng->p_gemm_m4 || !eng->p_attn_m4) {
                fprintf(stderr, "[metal] Metal 4 pipeline error: %s\n", m4err);
                eng->has_metal4 = 0;
            }
        }
        snprintf(eng->dev_name, sizeof(eng->dev_name), "%s%s",
                 [[dev name] UTF8String], eng->has_metal4 ? " (Metal 4 W8A8)" : " (Metal 3.1 W8A8)");

        if (!eng->p_embed || !eng->p_embed_norm_i8 || !eng->p_res_norm_i8 || !eng->p_gemm_m3 || !eng->p_gate12 ||
            !eng->p_qkv_rope || !eng->p_attn_m3 || !eng->p_attn_m3_quant_i8 || !eng->p_quant_h768 || !eng->p_swiglu_i8 || !eng->p_heads26) {
            zg_metal_close(eng);
            return NULL;
        }
        return eng;
    }
}

void zg_metal_close(ZgMetalEngine *eng) {
    if (!eng) return;
    @autoreleasepool {
        for (int l = 0; l < 16; l++) {
            eng->layers[l].rms_a = nil; eng->layers[l].rms_f = nil;
            eng->layers[l].rms_q = nil; eng->layers[l].rms_k = nil;
            eng->layers[l].wqkv_sc = nil; eng->layers[l].wo_sc = nil;
            eng->layers[l].wgate_sc = nil; eng->layers[l].wffgu_sc = nil; eng->layers[l].wfd_sc = nil;
            eng->layers[l].wqkv_i8 = nil; eng->layers[l].wo_i8 = nil;
            eng->layers[l].wgate_i8 = nil; eng->layers[l].wffgu_i8 = nil; eng->layers[l].wfd_i8 = nil; eng->layers[l].wfd640_i8 = nil;
        }
        eng->b_emb_c = nil; eng->b_emb_s = nil; eng->b_inv_freq = nil;
        eng->b_fnorm = nil; eng->b_wheads = nil; eng->b_bheads = nil;
        eng->b_tok = nil; eng->b_doc = nil; eng->b_cnd = nil; eng->b_pos = nil;
        eng->b_xh = nil; eng->b_x0_f32 = nil; eng->b_x0kv = nil; eng->b_act768_i8 = nil; eng->b_act1280_i8 = nil; eng->b_act_sc = nil;
        eng->b_qkv_i32 = nil; eng->b_res_i32 = nil; eng->b_ffgu_i32 = nil;
        eng->b_gate_sig = nil; eng->b_q_h = nil; eng->b_k_h = nil; eng->b_v_h = nil; eng->b_ogated_h = nil;
        eng->b_norm_f32 = nil; eng->b_logits = nil;
        eng->p_embed = nil; eng->p_embed_norm_i8 = nil; eng->p_res_norm_i8 = nil;
        eng->p_gemm_m4 = nil; eng->p_gemm_m4_qkvg_rope = nil; eng->p_gemm_m4_qkvg_rope_16x64 = nil; eng->p_gemm_m4_64x32 = nil; eng->p_gemm_m4_64x16 = nil; eng->p_gemm_m4_32x16 = nil; eng->p_gemm_m4_32x32 = nil; eng->p_gemm_m4_16x16 = nil; eng->p_gemm_m4_16x32 = nil;
        eng->p_gemm_m3 = nil; eng->p_gemm_m3_64x64 = nil;
        eng->p_gate12 = nil; eng->p_qkv_rope = nil; eng->p_attn_m4 = nil; eng->p_attn_m3 = nil; eng->p_attn_m3_quant_i8 = nil;
        eng->p_quant_h768 = nil; eng->p_swiglu_i8 = nil; eng->p_heads26 = nil; eng->p_final_norm_heads26 = nil;
        for (int l = 0; l < 24; l++) {
            eng->layers_l[l].rms_a = nil; eng->layers_l[l].rms_f = nil;
            eng->layers_l[l].rms_q = nil; eng->layers_l[l].rms_k = nil;
            eng->layers_l[l].wqkv_sc = nil; eng->layers_l[l].wo_sc = nil;
            eng->layers_l[l].wgate_sc = nil; eng->layers_l[l].wffgu_sc = nil; eng->layers_l[l].wfd_sc = nil;
            eng->layers_l[l].wqkv_i8 = nil; eng->layers_l[l].wo_i8 = nil;
            eng->layers_l[l].wgate_i8 = nil; eng->layers_l[l].wffgu_i8 = nil; eng->layers_l[l].wfd_i8 = nil; eng->layers_l[l].wfd640_i8 = nil;
        }
        eng->p_l_embed_norm_i8 = nil; eng->p_l_res_norm_i8 = nil; eng->p_l_qkv_rope = nil;
        eng->p_l_attn_m4 = nil; eng->p_l_attn_m3 = nil; eng->p_l_quant_h1024 = nil;
        eng->p_l_swiglu_i8 = nil; eng->p_l_final_norm_heads26 = nil;
        for (int l = 0; l < 16; l++) {
            eng->base_layers[l].rms_a = nil; eng->base_layers[l].rms_f = nil;
            eng->base_layers[l].rms_q = nil; eng->base_layers[l].rms_k = nil;
            eng->base_layers[l].wqkv_sc = nil; eng->base_layers[l].wo_sc = nil;
            eng->base_layers[l].wgate_sc = nil; eng->base_layers[l].wffgu_sc = nil; eng->base_layers[l].wfd_sc = nil;
            eng->base_layers[l].wqkv_i8 = nil; eng->base_layers[l].wo_i8 = nil;
            eng->base_layers[l].wgate_i8 = nil; eng->base_layers[l].wffgu_i8 = nil; eng->base_layers[l].wfd_i8 = nil; eng->base_layers[l].wfd640_i8 = nil;
        }
        eng->base_emb_c = nil; eng->base_emb_s = nil; eng->base_inv_freq = nil; eng->base_fnorm = nil;
        eng->b_lora_arena = nil; eng->b_lora_delta = nil;
        eng->p_lora_delta = nil; eng->p_qkv_rope_lora = nil; eng->p_add_f32 = nil;
        eng->lib = nil; eng->queue = nil; eng->device = nil;
        free(eng);
    }
}

const char *zg_metal_device_name(const ZgMetalEngine *eng) {
    return eng ? eng->dev_name : "none";
}

static int zg_ensure_scratch(ZgMetalEngine *eng, int T_pad) {
    if (T_pad <= eng->cap_tpad) return 0;
    int cap = 4096;
    if (T_pad > cap) cap = (T_pad + 127) & ~127;
    id<MTLDevice> d = eng->device;
    eng->b_tok        = zg_buf_shared_alloc(d, (size_t)cap * sizeof(int32_t));
    eng->b_doc        = zg_buf_shared_alloc(d, (size_t)cap * sizeof(int32_t));
    eng->b_cnd        = zg_buf_shared_alloc(d, (size_t)cap * sizeof(int32_t));
    eng->b_pos        = zg_buf_shared_alloc(d, (size_t)cap * sizeof(int32_t));
    if (eng->is_large) {
        eng->b_xh         = zg_buf_priv_alloc(d, (size_t)cap * 1024 * sizeof(float));
        eng->b_act768_i8  = zg_buf_priv_alloc(d, (size_t)cap * 1024);
        eng->b_act1280_i8 = zg_buf_priv_alloc(d, (size_t)cap * 2816);
        eng->b_act_sc     = zg_buf_priv_alloc(d, (size_t)cap * sizeof(float));
        eng->b_qkv_i32    = zg_buf_priv_alloc(d, (size_t)cap * 1600 * sizeof(int32_t));
        eng->b_res_i32    = zg_buf_priv_alloc(d, (size_t)cap * 1024 * sizeof(int32_t));
        eng->b_ffgu_i32   = zg_buf_priv_alloc(d, (size_t)cap * 5632 * sizeof(int32_t));
        eng->b_gate_sig   = zg_buf_priv_alloc(d, (size_t)cap * 16 * sizeof(uint16_t));
        eng->b_q_h        = zg_buf_priv_alloc(d, (size_t)16 * cap * 64 * sizeof(uint16_t));
        eng->b_k_h        = zg_buf_priv_alloc(d, (size_t)(4 * cap + 128) * 64 * sizeof(uint16_t));
        eng->b_v_h        = zg_buf_priv_alloc(d, (size_t)(4 * cap + 128) * 64 * sizeof(uint16_t));
        eng->b_ogated_h   = zg_buf_priv_alloc(d, (size_t)cap * 1024 * sizeof(uint16_t));
        eng->b_logits     = zg_buf_shared_alloc(d, (size_t)cap * 26 * sizeof(float));
        eng->cap_tpad = cap;
        return 0;
    }
    eng->b_xh         = zg_buf_priv_alloc(d, (size_t)cap * 768 * sizeof(float));
    eng->b_x0_f32     = zg_buf_priv_alloc(d, (size_t)cap * 768 * sizeof(float));
    eng->b_x0kv       = zg_buf_priv_alloc(d, (size_t)cap * 128 * sizeof(uint16_t));
    eng->b_act768_i8  = zg_buf_priv_alloc(d, (size_t)cap * 768);
    eng->b_act1280_i8 = zg_buf_priv_alloc(d, (size_t)cap * 1280);
    eng->b_act_sc     = zg_buf_priv_alloc(d, (size_t)cap * sizeof(float));
    eng->b_qkv_i32    = zg_buf_priv_alloc(d, (size_t)cap * 1088 * sizeof(int32_t));
    eng->b_res_i32    = zg_buf_priv_alloc(d, (size_t)cap * 768 * sizeof(int32_t));
    eng->b_ffgu_i32   = zg_buf_priv_alloc(d, (size_t)cap * 2560 * sizeof(int32_t));
    eng->b_gate_sig   = zg_buf_priv_alloc(d, (size_t)cap * 12 * sizeof(uint16_t));
    eng->b_q_h        = zg_buf_priv_alloc(d, (size_t)12 * cap * 64 * sizeof(uint16_t));
    eng->b_k_h        = zg_buf_priv_alloc(d, (size_t)(2 * cap + 128) * 64 * sizeof(uint16_t));
    eng->b_v_h        = zg_buf_priv_alloc(d, (size_t)(2 * cap + 128) * 64 * sizeof(uint16_t));
    eng->b_ogated_h   = zg_buf_priv_alloc(d, (size_t)cap * 768 * sizeof(uint16_t));
        eng->b_norm_f32   = zg_buf_shared_alloc(d, (size_t)cap * 768 * sizeof(float));
        eng->b_lora_delta = zg_buf_priv_alloc(d, (size_t)cap * 1024ULL * sizeof(float));
        eng->b_logits     = zg_buf_shared_alloc(d, (size_t)cap * 26 * sizeof(float));
    eng->cap_tpad = cap;
    return 0;
}

int zg_metal_bind_zq8(
    ZgMetalEngine *eng,
    uint32_t window,
    float rope_theta,
    float eps,
    const int8_t *emb_codes,
    const float  *emb_scales,
    const ZgMetalLayerView *layers,
    const float  *final_norm,
    const float  *w_heads,
    const float  *b_heads,
    char *err,
    size_t errcap
) {
    @autoreleasepool {
        if (!eng) { zg_set_err(err, errcap, "null engine"); return -1; }
        eng->window = window;
        eng->rope_theta = rope_theta;
        eng->eps = eps;

        float inv_f[32];
        for (int k = 0; k < 32; k++) {
            inv_f[k] = 1.0f / powf(rope_theta, (float)(2 * k) / 64.0f);
        }
        id<MTLDevice> d = eng->device;
        id<MTLCommandBuffer> bcmd = [eng->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [bcmd blitCommandEncoder];
        eng->b_emb_c    = zg_buf_priv_copy(d, blit, emb_codes,  32768ULL * 768ULL);
        eng->b_emb_s    = zg_buf_priv_copy(d, blit, emb_scales, 32768ULL * sizeof(float));
        eng->b_inv_freq = zg_buf_priv_copy(d, blit, inv_f,      sizeof(inv_f));
        eng->b_fnorm    = zg_buf_priv_copy(d, blit, final_norm, 768ULL * sizeof(float));
        eng->b_wheads   = zg_buf_priv_copy(d, blit, w_heads,    26ULL * 768ULL * sizeof(float));
        eng->b_bheads   = zg_buf_priv_copy(d, blit, b_heads,    26ULL * sizeof(float));

        for (int l = 0; l < 16; l++) {
            const float *nm = layers[l].norms;
            const float *sc = layers[l].scales;
            eng->layers[l].rms_a    = zg_buf_priv_copy(d, blit, nm + 0,    768 * sizeof(float));
            eng->layers[l].rms_f    = zg_buf_priv_copy(d, blit, nm + 768,  768 * sizeof(float));
            eng->layers[l].rms_q    = zg_buf_priv_copy(d, blit, nm + 1536, 64 * sizeof(float));
            eng->layers[l].rms_k    = zg_buf_priv_copy(d, blit, nm + 1600, 64 * sizeof(float));
            eng->layers[l].x0_alpha   = nm[1664];
            eng->layers[l].alpha_loop = nm[1665];

            float qkvg_sc[1036];
            memcpy(qkvg_sc, sc + 0, 1024 * sizeof(float));
            memcpy(qkvg_sc + 1024, sc + 1792, 12 * sizeof(float));
            eng->layers[l].wqkv_sc  = zg_buf_priv_copy(d, blit, qkvg_sc,   1036 * sizeof(float));
            eng->layers[l].wo_sc    = zg_buf_priv_copy(d, blit, sc + 1024, 768 * sizeof(float));
            eng->layers[l].wgate_sc = zg_buf_priv_copy(d, blit, sc + 1792, 12 * sizeof(float));
            /* Pack wffgu into MatFormer prefix-first layout (0 extra VRAM):
               [0..639]=gate[0..639], [640..1279]=up[0..639], [1280..1919]=gate[640..1279], [1920..2559]=up[640..1279] */
            float ffgu_sc_mf[2560];
            memcpy(ffgu_sc_mf + 0,    sc + 1804 + 0,    640 * sizeof(float));
            memcpy(ffgu_sc_mf + 640,  sc + 1804 + 1280, 640 * sizeof(float));
            memcpy(ffgu_sc_mf + 1280, sc + 1804 + 640,  640 * sizeof(float));
            memcpy(ffgu_sc_mf + 1920, sc + 1804 + 1920, 640 * sizeof(float));
            eng->layers[l].wffgu_sc = zg_buf_priv_copy(d, blit, ffgu_sc_mf, 2560 * sizeof(float));
            eng->layers[l].wfd_sc   = zg_buf_priv_copy(d, blit, sc + 4364, 768 * sizeof(float));

            int8_t *qkvg_i8 = (int8_t *)calloc(1088ULL * 768ULL, 1);
            memcpy(qkvg_i8, layers[l].wqkv_i8, 1024ULL * 768ULL);
            memcpy(qkvg_i8 + 1024ULL * 768ULL, layers[l].wgate_i8, 12ULL * 768ULL);
            eng->layers[l].wqkv_i8  = zg_buf_priv_copy(d, blit, qkvg_i8, 1088ULL * 768ULL);
            free(qkvg_i8);
            eng->layers[l].wo_i8    = zg_buf_priv_copy(d, blit, layers[l].wo_i8,    768ULL * 768ULL);
            eng->layers[l].wgate_i8 = zg_buf_priv_copy(d, blit, layers[l].wgate_i8, 12ULL * 768ULL);
            int8_t *ffgu_i8_mf = (int8_t *)malloc(2560ULL * 768ULL);
            memcpy(ffgu_i8_mf + 0ULL * 768ULL,    layers[l].wffgu_i8 + 0ULL * 768ULL,    640ULL * 768ULL);
            memcpy(ffgu_i8_mf + 640ULL * 768ULL,  layers[l].wffgu_i8 + 1280ULL * 768ULL, 640ULL * 768ULL);
            memcpy(ffgu_i8_mf + 1280ULL * 768ULL, layers[l].wffgu_i8 + 640ULL * 768ULL,  640ULL * 768ULL);
            memcpy(ffgu_i8_mf + 1920ULL * 768ULL, layers[l].wffgu_i8 + 1920ULL * 768ULL, 640ULL * 768ULL);
            eng->layers[l].wffgu_i8 = zg_buf_priv_copy(d, blit, ffgu_i8_mf, 2560ULL * 768ULL);
            free(ffgu_i8_mf);
            eng->layers[l].wfd_i8   = zg_buf_priv_copy(d, blit, layers[l].wfd_i8,   768ULL * 1280ULL);
            int8_t *wfd640 = (int8_t *)malloc(768ULL * 640ULL);
            for (size_t r = 0; r < 768ULL; r++) {
                memcpy(wfd640 + r * 640ULL, layers[l].wfd_i8 + r * 1280ULL, 640ULL);
            }
            eng->layers[l].wfd640_i8 = zg_buf_priv_copy(d, blit, wfd640, 768ULL * 640ULL);
            free(wfd640);
        }
        [blit endEncoding];
        [bcmd commit];
        [bcmd waitUntilCompleted];
        return zg_ensure_scratch(eng, 4096);
    }
}

static void zg_encode_gemm_i8(
    ZgMetalEngine *eng,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> x_i8,
    id<MTLBuffer> w_i8,
    id<MTLBuffer> y_i32,
    uint32_t T_pad,
    uint32_t N,
    uint32_t K,
    uint32_t K_stride
) {
    ZgGemmParams gp = {T_pad, N, K, K_stride};
    if (eng->has_metal4) {
        if (T_pad <= 16u && N <= 1280u && eng->p_gemm_m4_16x16) {
            [enc setComputePipelineState:eng->p_gemm_m4_16x16];
            [enc setBuffer:x_i8  offset:0 atIndex:0];
            [enc setBuffer:w_i8  offset:0 atIndex:1];
            [enc setBuffer:y_i32 offset:0 atIndex:2];
            [enc setBytes:&gp    length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 4, T_pad >> 4, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else if (T_pad <= 16u && eng->p_gemm_m4_16x32) {
            [enc setComputePipelineState:eng->p_gemm_m4_16x32];
            [enc setBuffer:x_i8  offset:0 atIndex:0];
            [enc setBuffer:w_i8  offset:0 atIndex:1];
            [enc setBuffer:y_i32 offset:0 atIndex:2];
            [enc setBytes:&gp    length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 5, T_pad >> 4, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else if (T_pad <= 64u && N <= 1280u && eng->p_gemm_m4_32x16) {
            [enc setComputePipelineState:eng->p_gemm_m4_32x16];
            [enc setBuffer:x_i8  offset:0 atIndex:0];
            [enc setBuffer:w_i8  offset:0 atIndex:1];
            [enc setBuffer:y_i32 offset:0 atIndex:2];
            [enc setBytes:&gp    length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 4, T_pad >> 5, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else if (T_pad <= 64u && eng->p_gemm_m4_32x32) {
            [enc setComputePipelineState:eng->p_gemm_m4_32x32];
            [enc setBuffer:x_i8  offset:0 atIndex:0];
            [enc setBuffer:w_i8  offset:0 atIndex:1];
            [enc setBuffer:y_i32 offset:0 atIndex:2];
            [enc setBytes:&gp    length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 5, T_pad >> 5, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else if (T_pad <= 64u && N <= 1280u && eng->p_gemm_m4_64x16) {
            [enc setComputePipelineState:eng->p_gemm_m4_64x16];
            [enc setBuffer:x_i8  offset:0 atIndex:0];
            [enc setBuffer:w_i8  offset:0 atIndex:1];
            [enc setBuffer:y_i32 offset:0 atIndex:2];
            [enc setBytes:&gp    length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 4, T_pad >> 6, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else if (T_pad <= 64u && eng->p_gemm_m4_64x32) {
            [enc setComputePipelineState:eng->p_gemm_m4_64x32];
            [enc setBuffer:x_i8  offset:0 atIndex:0];
            [enc setBuffer:w_i8  offset:0 atIndex:1];
            [enc setBuffer:y_i32 offset:0 atIndex:2];
            [enc setBytes:&gp    length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 5, T_pad >> 6, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            [enc setComputePipelineState:eng->p_gemm_m4];
            [enc setBuffer:x_i8  offset:0 atIndex:0];
            [enc setBuffer:w_i8  offset:0 atIndex:1];
            [enc setBuffer:y_i32 offset:0 atIndex:2];
            [enc setBytes:&gp    length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 6, T_pad >> 6, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    } else {
        if (T_pad >= 128u && (T_pad & 63u) == 0u && eng->p_gemm_m3_64x64) {
            [enc setComputePipelineState:eng->p_gemm_m3_64x64];
            [enc setBuffer:x_i8  offset:0 atIndex:0];
            [enc setBuffer:w_i8  offset:0 atIndex:1];
            [enc setBuffer:y_i32 offset:0 atIndex:2];
            [enc setBytes:&gp    length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 6, T_pad >> 6, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:eng->p_gemm_m3];
            [enc setBuffer:x_i8  offset:0 atIndex:0];
            [enc setBuffer:w_i8  offset:0 atIndex:1];
            [enc setBuffer:y_i32 offset:0 atIndex:2];
            [enc setBytes:&gp    length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 6, T_pad >> 5, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }
}

void zg_metal_set_loop_alpha(ZgMetalEngine *eng, float alpha_loop) {
    if (eng) eng->layers[6].alpha_loop = alpha_loop;
}

int zg_metal_forward_loop_ex(
    ZgMetalEngine *eng,
    const int32_t *token_ids,
    const int32_t *doc_ids,
    const int32_t *cand_ids,
    const int32_t *rope_pos,
    int n_tokens,
    int state_len,
    int ffn_dim,
    int k_loop,
    float *out_logits,
    double *out_gpu_ms,
    char *err,
    size_t errcap
) {
    if (!eng || eng->is_large || n_tokens < 1 || n_tokens > 4096) {
        zg_set_err(err, errcap, "invalid token count for single-chunk Metal forward");
        return -1;
    }
    uint32_t f_dim = (ffn_dim == 640) ? 640u : 1280u;
    int k_lp = (k_loop == 2) ? 2 : 1;
    int eff_layers = (k_lp == 2) ? 20 : 16;
    float depth_scale = 1.0f / (float)eff_layers;
    @autoreleasepool {
        /* Tight tile padding: 32 for T<=32 (32x32 M4 / 32x64 M3), 64 for M4, 32 for M3 (cuts 2x waste at T=58..64!) */
        uint32_t T = (uint32_t)n_tokens;
        uint32_t T_pad;
        if (eng->has_metal4) {
            T_pad = (T <= 16u && eng->p_gemm_m4_16x16) ? 16u
                  : ((T <= 32u && eng->p_gemm_m4_32x32) ? 32u : ((T + 63u) & ~63u));
        } else {
            T_pad = (T >= 128u && eng->p_gemm_m3_64x64) ? ((T + 63u) & ~63u) : ((T + 31u) & ~31u);
        }
        zg_ensure_scratch(eng, (int)T_pad);

        int32_t *p_tok = (int32_t *)[eng->b_tok contents];
        int32_t *p_doc = (int32_t *)[eng->b_doc contents];
        int32_t *p_cnd = (int32_t *)[eng->b_cnd contents];
        int32_t *p_pos = (int32_t *)[eng->b_pos contents];
        memcpy(p_tok, token_ids, T * sizeof(int32_t));
        memcpy(p_doc, doc_ids,   T * sizeof(int32_t));
        memcpy(p_cnd, cand_ids,  T * sizeof(int32_t));
        memcpy(p_pos, rope_pos,  T * sizeof(int32_t));
        if (T_pad > T) {
            memset(p_tok + T, 0, (T_pad - T) * sizeof(int32_t));
            memset(p_doc + T, 0, (T_pad - T) * sizeof(int32_t));
            memset(p_cnd + T, 0, (T_pad - T) * sizeof(int32_t));
            memset(p_pos + T, 0, (T_pad - T) * sizeof(int32_t));
        }

        id<MTLCommandBuffer> cmd = [eng->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        /* 0. Fused Embed + Layer-0 RMSNorm(768) + symmetric int8 quant */
        ZgEmbedParams ep = {T, T_pad, eng->eps};
        [enc setComputePipelineState:eng->p_embed_norm_i8];
        [enc setBuffer:eng->b_emb_c          offset:0 atIndex:0];
        [enc setBuffer:eng->b_emb_s          offset:0 atIndex:1];
        [enc setBuffer:eng->b_tok            offset:0 atIndex:2];
        [enc setBuffer:eng->layers[0].rms_a  offset:0 atIndex:3];
        [enc setBuffer:eng->b_xh             offset:0 atIndex:4];
        [enc setBuffer:eng->b_x0kv           offset:0 atIndex:5];
        [enc setBuffer:eng->b_x0_f32         offset:0 atIndex:6];
        [enc setBuffer:eng->b_act768_i8      offset:0 atIndex:7];
        [enc setBuffer:eng->b_act_sc         offset:0 atIndex:8];
        [enc setBytes:&ep length:sizeof(ep)  atIndex:9];
        [enc setBuffer:eng->b_act1280_i8     offset:0 atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(T_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];

        const int use_m4_attn = eng->has_metal4 && (n_tokens >= 128);
        const float q_scale = use_m4_attn ? (0.125f * 1.4426950408889634f) : 0.125f;
        const uint32_t qkv_rows = use_m4_attn ? T_pad : T;

        int prev_l = -1;
        for (int step_i = 0; step_i < eff_layers; step_i++) {
            int l = (k_lp == 2 && step_i >= 10) ? (step_i - 4) : step_i;
            float loop_sc = (k_lp == 2 && step_i == 10) ? (eng->layers[6].alpha_loop * depth_scale) : 0.0f;
            const ZgLayerBufs *lb = &eng->layers[l];
            /* 1. Fused (prev FFN residual add + optional L6..L9 loop x0 injection) + rms_a + int8 quant (step_i == 0 already done in p_embed_norm_i8!) */
            if (step_i > 0) {
                ZgNormI8Params np1 = {T, T_pad, eng->eps, loop_sc, 1u, 0u};
                [enc setComputePipelineState:eng->p_res_norm_i8];
                [enc setBuffer:eng->b_xh        offset:0 atIndex:0];
                [enc setBuffer:eng->b_res_i32   offset:0 atIndex:1];
                [enc setBuffer:eng->b_act_sc    offset:0 atIndex:2];
                [enc setBuffer:eng->layers[prev_l].wfd_sc offset:0 atIndex:3];
                [enc setBuffer:lb->rms_a        offset:0 atIndex:4];
                [enc setBuffer:eng->b_norm_f32  offset:0 atIndex:5];
                [enc setBuffer:eng->b_act768_i8 offset:0 atIndex:6];
                [enc setBuffer:eng->b_act_sc    offset:0 atIndex:7];
                [enc setBuffer:eng->b_x0_f32    offset:0 atIndex:8];
                [enc setBytes:&np1 length:sizeof(np1) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
            }

            /* 2+3. Fused QKVG [T_pad, 1088] INT8 GEMM + QK-RMSNorm + 1D RoPE + x0 V-skip + Sigmoid gate12 (Metal 4 SRAM-fused!) */
            ZgQkvRopeParams rp = {T, T_pad, eng->eps, lb->x0_alpha, q_scale};
            if (eng->has_metal4 && eng->p_gemm_m4_qkvg_rope_16x64 && T_pad <= 64u && (T_pad & 15u) == 0u) {
                [enc setComputePipelineState:eng->p_gemm_m4_qkvg_rope_16x64];
                [enc setBuffer:eng->b_act768_i8 offset:0 atIndex:0];
                [enc setBuffer:lb->wqkv_i8      offset:0 atIndex:1];
                [enc setBuffer:eng->b_act_sc    offset:0 atIndex:2];
                [enc setBuffer:lb->wqkv_sc      offset:0 atIndex:3];
                [enc setBuffer:lb->rms_q        offset:0 atIndex:4];
                [enc setBuffer:lb->rms_k        offset:0 atIndex:5];
                [enc setBuffer:eng->b_x0kv      offset:0 atIndex:6];
                [enc setBuffer:eng->b_pos       offset:0 atIndex:7];
                [enc setBuffer:eng->b_inv_freq  offset:0 atIndex:8];
                [enc setBuffer:eng->b_q_h       offset:0 atIndex:9];
                [enc setBuffer:eng->b_k_h       offset:0 atIndex:10];
                [enc setBuffer:eng->b_v_h       offset:0 atIndex:11];
                [enc setBuffer:eng->b_gate_sig  offset:0 atIndex:12];
                [enc setBytes:&rp length:sizeof(rp) atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake(17, T_pad >> 4, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else if (eng->has_metal4 && eng->p_gemm_m4_qkvg_rope && T_pad >= 128u && (T_pad & 31u) == 0u) {
                [enc setComputePipelineState:eng->p_gemm_m4_qkvg_rope];
                [enc setBuffer:eng->b_act768_i8 offset:0 atIndex:0];
                [enc setBuffer:lb->wqkv_i8      offset:0 atIndex:1];
                [enc setBuffer:eng->b_act_sc    offset:0 atIndex:2];
                [enc setBuffer:lb->wqkv_sc      offset:0 atIndex:3];
                [enc setBuffer:lb->rms_q        offset:0 atIndex:4];
                [enc setBuffer:lb->rms_k        offset:0 atIndex:5];
                [enc setBuffer:eng->b_x0kv      offset:0 atIndex:6];
                [enc setBuffer:eng->b_pos       offset:0 atIndex:7];
                [enc setBuffer:eng->b_inv_freq  offset:0 atIndex:8];
                [enc setBuffer:eng->b_q_h       offset:0 atIndex:9];
                [enc setBuffer:eng->b_k_h       offset:0 atIndex:10];
                [enc setBuffer:eng->b_v_h       offset:0 atIndex:11];
                [enc setBuffer:eng->b_gate_sig  offset:0 atIndex:12];
                [enc setBytes:&rp length:sizeof(rp) atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake(17, T_pad >> 5, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                zg_encode_gemm_i8(eng, enc, eng->b_act768_i8, lb->wqkv_i8, eng->b_qkv_i32, T_pad, 1088u, 768u, 768u);
                [enc setComputePipelineState:eng->p_qkv_rope];
                [enc setBuffer:eng->b_qkv_i32  offset:0 atIndex:0];
                [enc setBuffer:eng->b_act_sc   offset:0 atIndex:1];
                [enc setBuffer:lb->wqkv_sc     offset:0 atIndex:2];
                [enc setBuffer:lb->rms_q       offset:0 atIndex:3];
                [enc setBuffer:lb->rms_k       offset:0 atIndex:4];
                [enc setBuffer:eng->b_x0kv     offset:0 atIndex:5];
                [enc setBuffer:eng->b_pos      offset:0 atIndex:6];
                [enc setBuffer:eng->b_inv_freq offset:0 atIndex:7];
                [enc setBuffer:eng->b_q_h      offset:0 atIndex:8];
                [enc setBuffer:eng->b_k_h      offset:0 atIndex:9];
                [enc setBuffer:eng->b_v_h      offset:0 atIndex:10];
                [enc setBuffer:eng->b_gate_sig offset:0 atIndex:11];
                [enc setBytes:&rp length:sizeof(rp) atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(2, qkv_rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            /* 4. FlashAttention + Sigmoid Attention Output Gate */
            uint32_t is_glb = (l >= 3 && (l % 4) == 3) ? 1u : 0u;
            ZgAttnParams ap = {T, T_pad, (uint32_t)(state_len > 0 ? state_len : 0), eng->window, is_glb};
            if (use_m4_attn) {
                [enc setComputePipelineState:eng->p_attn_m4];
                [enc setBuffer:eng->b_q_h      offset:0 atIndex:0];
                [enc setBuffer:eng->b_k_h      offset:0 atIndex:1];
                [enc setBuffer:eng->b_v_h      offset:0 atIndex:2];
                [enc setBuffer:eng->b_gate_sig offset:0 atIndex:3];
                [enc setBuffer:eng->b_doc      offset:0 atIndex:4];
                [enc setBuffer:eng->b_cnd      offset:0 atIndex:5];
                [enc setBuffer:eng->b_pos      offset:0 atIndex:6];
                [enc setBuffer:eng->b_ogated_h offset:0 atIndex:7];
                [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(12, (T + 31u) >> 5, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:eng->p_quant_h768];
                [enc setBuffer:eng->b_ogated_h  offset:0 atIndex:0];
                [enc setBuffer:eng->b_act768_i8 offset:0 atIndex:1];
                [enc setBuffer:eng->b_act_sc    offset:0 atIndex:2];
                [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
            } else {
                [enc setComputePipelineState:eng->p_attn_m3_quant_i8];
                [enc setBuffer:eng->b_q_h       offset:0 atIndex:0];
                [enc setBuffer:eng->b_k_h       offset:0 atIndex:1];
                [enc setBuffer:eng->b_v_h       offset:0 atIndex:2];
                [enc setBuffer:eng->b_gate_sig  offset:0 atIndex:3];
                [enc setBuffer:eng->b_doc       offset:0 atIndex:4];
                [enc setBuffer:eng->b_cnd       offset:0 atIndex:5];
                [enc setBuffer:eng->b_pos       offset:0 atIndex:6];
                [enc setBuffer:eng->b_act768_i8 offset:0 atIndex:7];
                [enc setBuffer:eng->b_act_sc    offset:0 atIndex:8];
                [enc setBytes:&ap length:sizeof(ap) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
            }

            zg_encode_gemm_i8(eng, enc, eng->b_act768_i8, lb->wo_i8, eng->b_res_i32, T_pad, 768u, 768u, 768u);

            /* 6. Fused wo residual add + rms_f + int8 quant -> wffgu_i8 INT8 GEMM */
            ZgNormI8Params np2 = {T, T_pad, eng->eps, 0.0f, 1u, 0u};
            [enc setComputePipelineState:eng->p_res_norm_i8];
            [enc setBuffer:eng->b_xh        offset:0 atIndex:0];
            [enc setBuffer:eng->b_res_i32   offset:0 atIndex:1];
            [enc setBuffer:eng->b_act_sc    offset:0 atIndex:2];
            [enc setBuffer:lb->wo_sc        offset:0 atIndex:3];
            [enc setBuffer:lb->rms_f        offset:0 atIndex:4];
            [enc setBuffer:eng->b_norm_f32  offset:0 atIndex:5];
            [enc setBuffer:eng->b_act768_i8 offset:0 atIndex:6];
            [enc setBuffer:eng->b_act_sc    offset:0 atIndex:7];
            [enc setBuffer:eng->b_x0_f32    offset:0 atIndex:8];
            [enc setBytes:&np2 length:sizeof(np2) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];

            zg_encode_gemm_i8(eng, enc, eng->b_act768_i8, lb->wffgu_i8, eng->b_ffgu_i32, T_pad, f_dim * 2u, 768u, 768u);

            /* 7. Fused SwiGLU + int8 quant -> wfd_i8 INT8 GEMM (zero-copy strided K=640, K_stride=1280 for MatFormer!) */
            ZgSwigluParams sp = {T, T_pad, f_dim};
            [enc setComputePipelineState:eng->p_swiglu_i8];
            [enc setBuffer:eng->b_ffgu_i32   offset:0 atIndex:0];
            [enc setBuffer:eng->b_act_sc     offset:0 atIndex:1];
            [enc setBuffer:lb->wffgu_sc      offset:0 atIndex:2];
            [enc setBuffer:eng->b_act1280_i8 offset:0 atIndex:3];
            [enc setBuffer:eng->b_act_sc     offset:0 atIndex:4];
            [enc setBytes:&sp length:sizeof(sp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(f_dim == 640u ? 160u : 256u, 1, 1)];

            if (f_dim == 640u && lb->wfd640_i8) {
                zg_encode_gemm_i8(eng, enc, eng->b_act1280_i8, lb->wfd640_i8, eng->b_res_i32, T_pad, 768u, 640u, 640u);
            } else {
                zg_encode_gemm_i8(eng, enc, eng->b_act1280_i8, lb->wfd_i8, eng->b_res_i32, T_pad, 768u, f_dim, 1280u);
            }
            prev_l = l;
        }

        /* Fused final layer FFN residual add + final_norm + 26-row FP32 task heads in 3 KB SRAM! */
        ZgNormI8Params np_fin = {T, T_pad, eng->eps, 0.0f, 1u, 1u};
        [enc setComputePipelineState:eng->p_final_norm_heads26];
        [enc setBuffer:eng->b_xh             offset:0 atIndex:0];
        [enc setBuffer:eng->b_res_i32        offset:0 atIndex:1];
        [enc setBuffer:eng->b_act_sc         offset:0 atIndex:2];
        [enc setBuffer:eng->layers[15].wfd_sc offset:0 atIndex:3];
        [enc setBuffer:eng->b_fnorm          offset:0 atIndex:4];
        [enc setBuffer:eng->b_wheads         offset:0 atIndex:5];
        [enc setBuffer:eng->b_bheads         offset:0 atIndex:6];
        [enc setBuffer:eng->b_logits         offset:0 atIndex:7];
        [enc setBytes:&np_fin length:sizeof(np_fin) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) {
            zg_set_err(err, errcap, [[cmd error] localizedDescription] ? [[[cmd error] localizedDescription] UTF8String] : "Metal command failed");
            return -1;
        }
        if (out_gpu_ms) {
            double gs = [cmd GPUStartTime], ge = [cmd GPUEndTime];
            *out_gpu_ms = (ge > gs && gs > 0.0) ? ((ge - gs) * 1000.0) : 0.0;
        }
        memcpy(out_logits, [eng->b_logits contents], (size_t)T * 26ULL * sizeof(float));
        return 0;
    }
}

int zg_metal_forward_ex(
    ZgMetalEngine *eng,
    const int32_t *token_ids,
    const int32_t *doc_ids,
    const int32_t *cand_ids,
    const int32_t *rope_pos,
    int n_tokens,
    int state_len,
    int ffn_dim,
    float *out_logits,
    double *out_gpu_ms,
    char *err,
    size_t errcap
) {
    return zg_metal_forward_loop_ex(
        eng, token_ids, doc_ids, cand_ids, rope_pos,
        n_tokens, state_len, ffn_dim, 1, out_logits, out_gpu_ms, err, errcap
    );
}

int zg_metal_forward(
    ZgMetalEngine *eng,
    const int32_t *token_ids,
    const int32_t *doc_ids,
    const int32_t *cand_ids,
    const int32_t *rope_pos,
    int n_tokens,
    int state_len,
    float *out_logits,
    double *out_gpu_ms,
    char *err,
    size_t errcap
) {
    return zg_metal_forward_ex(
        eng, token_ids, doc_ids, cand_ids, rope_pos,
        n_tokens, state_len, 1280, out_logits, out_gpu_ms, err, errcap
    );
}

int zg_metal_has_base_trunk(const ZgMetalEngine *eng) {
    return (eng && eng->has_base_trunk) ? 1 : 0;
}

int zg_metal_bind_base_trunk(
    ZgMetalEngine *eng,
    uint32_t window,
    float rope_theta,
    float eps,
    const int8_t *emb_codes,
    const float  *emb_scales,
    const ZgMetalLayerView *layers,
    const float  *final_norm,
    char *err,
    size_t errcap
) {
    @autoreleasepool {
        if (!eng) { zg_set_err(err, errcap, "null engine"); return -1; }
        eng->base_window = window;
        eng->base_eps = eps;
        float inv_f[32];
        for (int k = 0; k < 32; k++) inv_f[k] = 1.0f / powf(rope_theta, (float)(2 * k) / 64.0f);
        id<MTLDevice> d = eng->device;
        id<MTLCommandBuffer> bcmd = [eng->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [bcmd blitCommandEncoder];
        eng->base_emb_c    = zg_buf_priv_copy(d, blit, emb_codes,  32768ULL * 768ULL);
        eng->base_emb_s    = zg_buf_priv_copy(d, blit, emb_scales, 32768ULL * sizeof(float));
        eng->base_inv_freq = zg_buf_priv_copy(d, blit, inv_f,      32ULL * sizeof(float));
        eng->base_fnorm    = zg_buf_priv_copy(d, blit, final_norm, 768ULL * sizeof(float));
        for (int l = 0; l < 16; l++) {
            const float *n = layers[l].norms;
            const float *s = layers[l].scales;
            eng->base_layers[l].rms_a    = zg_buf_priv_copy(d, blit, n + 0,    768ULL * sizeof(float));
            eng->base_layers[l].rms_f    = zg_buf_priv_copy(d, blit, n + 768,  768ULL * sizeof(float));
            eng->base_layers[l].rms_q    = zg_buf_priv_copy(d, blit, n + 1536, 64ULL * sizeof(float));
            eng->base_layers[l].rms_k    = zg_buf_priv_copy(d, blit, n + 1600, 64ULL * sizeof(float));
            eng->base_layers[l].x0_alpha = n[1664];
            float qkvg_sc[1036];
            memcpy(qkvg_sc, s + 0, 1024ULL * sizeof(float));
            memcpy(qkvg_sc + 1024, s + 1792, 12ULL * sizeof(float));
            eng->base_layers[l].wqkv_sc  = zg_buf_priv_copy(d, blit, qkvg_sc, 1036ULL * sizeof(float));
            eng->base_layers[l].wo_sc    = zg_buf_priv_copy(d, blit, s + 1024, 768ULL * sizeof(float));
            eng->base_layers[l].wgate_sc = zg_buf_priv_copy(d, blit, s + 1792, 12ULL * sizeof(float));
            float ffgu_sc_mf[2560];
            memcpy(ffgu_sc_mf + 0,    s + 1804 + 0,    640ULL * sizeof(float));
            memcpy(ffgu_sc_mf + 640,  s + 1804 + 1280, 640ULL * sizeof(float));
            memcpy(ffgu_sc_mf + 1280, s + 1804 + 640,  640ULL * sizeof(float));
            memcpy(ffgu_sc_mf + 1920, s + 1804 + 1920, 640ULL * sizeof(float));
            eng->base_layers[l].wffgu_sc = zg_buf_priv_copy(d, blit, ffgu_sc_mf, 2560ULL * sizeof(float));
            eng->base_layers[l].wfd_sc   = zg_buf_priv_copy(d, blit, s + 4364, 768ULL * sizeof(float));

            int8_t *qkvg_i8 = (int8_t *)calloc(1088ULL * 768ULL, 1);
            memcpy(qkvg_i8, layers[l].wqkv_i8, 1024ULL * 768ULL);
            memcpy(qkvg_i8 + 1024ULL * 768ULL, layers[l].wgate_i8, 12ULL * 768ULL);
            eng->base_layers[l].wqkv_i8  = zg_buf_priv_copy(d, blit, qkvg_i8, 1088ULL * 768ULL);
            free(qkvg_i8);
            eng->base_layers[l].wo_i8    = zg_buf_priv_copy(d, blit, layers[l].wo_i8, 768ULL * 768ULL);
            eng->base_layers[l].wgate_i8 = zg_buf_priv_copy(d, blit, layers[l].wgate_i8, 12ULL * 768ULL);
            int8_t *ffgu_i8_mf = (int8_t *)malloc(2560ULL * 768ULL);
            memcpy(ffgu_i8_mf + 0ULL * 768ULL,    layers[l].wffgu_i8 + 0ULL * 768ULL,    640ULL * 768ULL);
            memcpy(ffgu_i8_mf + 640ULL * 768ULL,  layers[l].wffgu_i8 + 1280ULL * 768ULL, 640ULL * 768ULL);
            memcpy(ffgu_i8_mf + 1280ULL * 768ULL, layers[l].wffgu_i8 + 640ULL * 768ULL,  640ULL * 768ULL);
            memcpy(ffgu_i8_mf + 1920ULL * 768ULL, layers[l].wffgu_i8 + 1920ULL * 768ULL, 640ULL * 768ULL);
            eng->base_layers[l].wffgu_i8 = zg_buf_priv_copy(d, blit, ffgu_i8_mf, 2560ULL * 768ULL);
            free(ffgu_i8_mf);
            eng->base_layers[l].wfd_i8   = zg_buf_priv_copy(d, blit, layers[l].wfd_i8, 768ULL * 1280ULL);
            int8_t *wfd640 = (int8_t *)malloc(768ULL * 640ULL);
            for (size_t r = 0; r < 768ULL; r++) memcpy(wfd640 + r * 640ULL, layers[l].wfd_i8 + r * 1280ULL, 640ULL);
            eng->base_layers[l].wfd640_i8 = zg_buf_priv_copy(d, blit, wfd640, 768ULL * 640ULL);
            free(wfd640);
        }
        [blit endEncoding];
        [bcmd commit];
        [bcmd waitUntilCompleted];
        eng->has_base_trunk = 1;
        return 0;
    }
}

int zg_metal_forward_cartridge_xn(
    ZgMetalEngine *eng,
    int use_base_trunk,
    const ZgMetalLoraSlice *slices,
    int n_slices,
    const int32_t *token_ids,
    const int32_t *doc_ids,
    const int32_t *cand_ids,
    const int32_t *rope_pos,
    int n_tokens,
    int state_len,
    int ffn_dim,
    float *out_xn,
    double *out_gpu_ms,
    char *err,
    size_t errcap
) {
    if (!eng || !eng->p_lora_delta || !eng->p_qkv_rope_lora || !eng->p_add_f32 || n_tokens < 1 || n_tokens > 4096 || n_slices > 512) {
        zg_set_err(err, errcap, "cartridge Metal forward unavailable");
        return -1;
    }
    int use_b = (use_base_trunk && eng->has_base_trunk);
    if (!use_b && eng->is_large) {
        fprintf(stderr, "[metal] cartridge Metal forward requires bound 96M base trunk when ZQ8L0001 large trunk is active\n");
        zg_set_err(err, errcap, "cartridge Metal forward requires 96M base trunk when ZQ8L0001 large trunk is active");
        return -1;
    }
    id<MTLBuffer> b_emb_c    = use_b ? eng->base_emb_c    : eng->b_emb_c;
    id<MTLBuffer> b_emb_s    = use_b ? eng->base_emb_s    : eng->b_emb_s;
    id<MTLBuffer> b_inv_freq = use_b ? eng->base_inv_freq : eng->b_inv_freq;
    id<MTLBuffer> b_fnorm    = use_b ? eng->base_fnorm    : eng->b_fnorm;
    const ZgLayerBufs *larr  = use_b ? eng->base_layers   : eng->layers;
    uint32_t win             = use_b ? eng->base_window   : eng->window;
    float eps                = use_b ? eng->base_eps      : eng->eps;
    uint32_t f_dim           = (ffn_dim == 640) ? 640u : 1280u;

    @autoreleasepool {
        /* Upload LoRA weights once into shared/cached arena when cartridge selection changes */
        uint64_t lora_hash = 14695981039346656037ULL;
        for (int i = 0; i < n_slices; i++) {
            int d_out = slices[i].d_out > 0 ? slices[i].d_out : (slices[i].is_o ? 768 : 1024);
            uint64_t h0 = (uint64_t)(uintptr_t)slices[i].a_mat;
            uint64_t h1 = (uint64_t)(uintptr_t)slices[i].b_mat;
            uint64_t h2 = ((uint64_t)(uint32_t)slices[i].layer << 32)
                        | ((uint64_t)(uint32_t)slices[i].is_o << 24)
                        | ((uint64_t)(uint32_t)slices[i].rank << 16)
                        | (uint64_t)(uint32_t)d_out;
            lora_hash = (lora_hash ^ h0) * 1099511628211ULL;
            lora_hash = (lora_hash ^ h1) * 1099511628211ULL;
            lora_hash = (lora_hash ^ h2) * 1099511628211ULL;
        }
        if (lora_hash != eng->cached_lora_hash || n_slices != eng->cached_lora_nslices || !eng->b_lora_arena) {
            size_t total_bytes = 0;
            for (int i = 0; i < n_slices; i++) {
                int d_out = slices[i].d_out > 0 ? slices[i].d_out : (slices[i].is_o ? 768 : 1024);
                int max_out = slices[i].is_o ? 768 : 1024;
                if (slices[i].rank <= 0 || slices[i].rank > 32 || d_out <= 0 || d_out > max_out || (d_out & 3) != 0) {
                    zg_set_err(err, errcap, "invalid Metal LoRA slice dimensions");
                    return -1;
                }
                total_bytes += (size_t)slices[i].rank * (768ULL + (size_t)d_out) * sizeof(float);
            }
            if (total_bytes < 64) total_bytes = 64;
            if (total_bytes > eng->cached_lora_cap || !eng->b_lora_arena) {
                eng->b_lora_arena = zg_buf_shared_alloc(eng->device, total_bytes);
                if (!eng->b_lora_arena) {
                    eng->cached_lora_cap = 0;
                    zg_set_err(err, errcap, "failed to allocate Metal LoRA weight arena");
                    return -1;
                }
                eng->cached_lora_cap = total_bytes;
            }
            uint8_t *dst = (uint8_t *)[eng->b_lora_arena contents];
            size_t off = 0;
            for (int i = 0; i < n_slices; i++) {
                int d_out = slices[i].d_out > 0 ? slices[i].d_out : (slices[i].is_o ? 768 : 1024);
                size_t na = (size_t)slices[i].rank * 768ULL * sizeof(float);
                size_t nb = (size_t)slices[i].rank * (size_t)d_out * sizeof(float);
                eng->cached_a_off[i] = off;
                memcpy(dst + off, slices[i].a_mat, na);
                off += na;
                eng->cached_b_off[i] = off;
                memcpy(dst + off, slices[i].b_mat, nb);
                off += nb;
                eng->cached_layer[i] = slices[i].layer;
                eng->cached_is_o[i]  = slices[i].is_o;
                eng->cached_rank[i]  = slices[i].rank;
                eng->cached_d_out[i] = d_out;
            }
            eng->cached_lora_hash = lora_hash;
            eng->cached_lora_nslices = n_slices;
        }

        uint32_t T = (uint32_t)n_tokens;
        uint32_t T_pad;
        if (eng->has_metal4) {
            T_pad = (T <= 16u && eng->p_gemm_m4_16x16) ? 16u
                  : ((T <= 32u && eng->p_gemm_m4_32x32) ? 32u : ((T + 63u) & ~63u));
        } else {
            T_pad = (T >= 128u && eng->p_gemm_m3_64x64) ? ((T + 63u) & ~63u) : ((T + 31u) & ~31u);
        }
        zg_ensure_scratch(eng, (int)T_pad);
        size_t need_f32 = (size_t)eng->cap_tpad * 768ULL * sizeof(float);
        size_t need_kv  = (size_t)eng->cap_tpad * 128ULL * sizeof(uint16_t);
        if (!eng->b_x0_f32 || [eng->b_x0_f32 length] < need_f32) {
            eng->b_x0_f32 = zg_buf_priv_alloc(eng->device, need_f32);
        }
        if (!eng->b_x0kv || [eng->b_x0kv length] < need_kv) {
            eng->b_x0kv = zg_buf_priv_alloc(eng->device, need_kv);
        }
        if (!eng->b_norm_f32 || [eng->b_norm_f32 length] < need_f32) {
            eng->b_norm_f32 = zg_buf_shared_alloc(eng->device, need_f32);
        }
        size_t need_lora_delta = (size_t)eng->cap_tpad * 1024ULL * sizeof(float);
        if (!eng->b_lora_delta || [eng->b_lora_delta length] < need_lora_delta) {
            eng->b_lora_delta = zg_buf_priv_alloc(eng->device, need_lora_delta);
        }
        if (!eng->b_x0_f32 || !eng->b_x0kv || !eng->b_norm_f32 || !eng->b_lora_delta) {
            zg_set_err(err, errcap, "failed to allocate cartridge Metal scratch buffers");
            return -1;
        }

        int32_t *p_tok = (int32_t *)[eng->b_tok contents];
        int32_t *p_doc = (int32_t *)[eng->b_doc contents];
        int32_t *p_cnd = (int32_t *)[eng->b_cnd contents];
        int32_t *p_pos = (int32_t *)[eng->b_pos contents];
        memcpy(p_tok, token_ids, T * sizeof(int32_t));
        memcpy(p_doc, doc_ids,   T * sizeof(int32_t));
        memcpy(p_cnd, cand_ids,  T * sizeof(int32_t));
        memcpy(p_pos, rope_pos,  T * sizeof(int32_t));
        if (T_pad > T) {
            memset(p_tok + T, 0, (T_pad - T) * sizeof(int32_t));
            memset(p_doc + T, 0, (T_pad - T) * sizeof(int32_t));
            memset(p_cnd + T, 0, (T_pad - T) * sizeof(int32_t));
            memset(p_pos + T, 0, (T_pad - T) * sizeof(int32_t));
        }

        id<MTLCommandBuffer> cmd = [eng->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        ZgEmbedParams ep = {T, T_pad, eps};
        [enc setComputePipelineState:eng->p_embed_norm_i8];
        [enc setBuffer:b_emb_c          offset:0 atIndex:0];
        [enc setBuffer:b_emb_s          offset:0 atIndex:1];
        [enc setBuffer:eng->b_tok       offset:0 atIndex:2];
        [enc setBuffer:larr[0].rms_a    offset:0 atIndex:3];
        [enc setBuffer:eng->b_xh        offset:0 atIndex:4];
        [enc setBuffer:eng->b_x0kv      offset:0 atIndex:5];
        [enc setBuffer:eng->b_x0_f32    offset:0 atIndex:6];
        [enc setBuffer:eng->b_act768_i8 offset:0 atIndex:7];
        [enc setBuffer:eng->b_act_sc    offset:0 atIndex:8];
        [enc setBytes:&ep length:sizeof(ep) atIndex:9];
        [enc setBuffer:eng->b_act1280_i8 offset:0 atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(T_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];

        const int use_m4_attn = eng->has_metal4 && (n_tokens >= 128);
        const float q_scale = use_m4_attn ? (0.125f * 1.4426950408889634f) : 0.125f;
        const uint32_t qkv_rows = use_m4_attn ? T_pad : T;

        for (int l = 0; l < 16; l++) {
            const ZgLayerBufs *lb = &larr[l];
            if (l > 0) {
                ZgNormI8Params np1 = {T, T_pad, eps, 0.0f, 1u, 0u};
                [enc setComputePipelineState:eng->p_res_norm_i8];
                [enc setBuffer:eng->b_xh        offset:0 atIndex:0];
                [enc setBuffer:eng->b_res_i32   offset:0 atIndex:1];
                [enc setBuffer:eng->b_act_sc    offset:0 atIndex:2];
                [enc setBuffer:larr[l - 1].wfd_sc offset:0 atIndex:3];
                [enc setBuffer:lb->rms_a        offset:0 atIndex:4];
                [enc setBuffer:eng->b_norm_f32  offset:0 atIndex:5];
                [enc setBuffer:eng->b_act768_i8 offset:0 atIndex:6];
                [enc setBuffer:eng->b_act_sc    offset:0 atIndex:7];
                [enc setBuffer:eng->b_x0_f32    offset:0 atIndex:8];
                [enc setBytes:&np1 length:sizeof(np1) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
            }

            /* Check QKV-LoRA slices on this layer (full 1024-row Q+K+V delta) */
            uint32_t q_acc = 0u;
            for (int si = 0; si < eng->cached_lora_nslices; si++) {
                if (eng->cached_layer[si] == l && eng->cached_is_o[si] == 0) {
                    ZgLoraParams lp = {T, (uint32_t)eng->cached_rank[si], q_acc, (uint32_t)eng->cached_d_out[si], 1024u, 0u};
                    [enc setComputePipelineState:eng->p_lora_delta];
                    [enc setBuffer:eng->b_act768_i8  offset:0 atIndex:0];
                    [enc setBuffer:eng->b_act_sc     offset:0 atIndex:1];
                    [enc setBuffer:eng->b_lora_arena offset:eng->cached_a_off[si] atIndex:2];
                    [enc setBuffer:eng->b_lora_arena offset:eng->cached_b_off[si] atIndex:3];
                    [enc setBuffer:eng->b_lora_delta offset:0 atIndex:4];
                    [enc setBytes:&lp length:sizeof(lp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    q_acc = 1u;
                }
            }

            ZgQkvRopeParams rp = {T, T_pad, eps, lb->x0_alpha, q_scale};
            if (q_acc != 0u) {
                zg_encode_gemm_i8(eng, enc, eng->b_act768_i8, lb->wqkv_i8, eng->b_qkv_i32, T_pad, 1088u, 768u, 768u);
                [enc setComputePipelineState:eng->p_qkv_rope_lora];
                [enc setBuffer:eng->b_qkv_i32    offset:0 atIndex:0];
                [enc setBuffer:eng->b_act_sc     offset:0 atIndex:1];
                [enc setBuffer:lb->wqkv_sc       offset:0 atIndex:2];
                [enc setBuffer:lb->rms_q         offset:0 atIndex:3];
                [enc setBuffer:lb->rms_k         offset:0 atIndex:4];
                [enc setBuffer:eng->b_x0kv       offset:0 atIndex:5];
                [enc setBuffer:eng->b_pos        offset:0 atIndex:6];
                [enc setBuffer:b_inv_freq        offset:0 atIndex:7];
                [enc setBuffer:eng->b_q_h        offset:0 atIndex:8];
                [enc setBuffer:eng->b_k_h        offset:0 atIndex:9];
                [enc setBuffer:eng->b_v_h        offset:0 atIndex:10];
                [enc setBuffer:eng->b_gate_sig   offset:0 atIndex:11];
                [enc setBytes:&rp length:sizeof(rp) atIndex:12];
                [enc setBuffer:eng->b_lora_delta offset:0 atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake(2, qkv_rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (eng->has_metal4 && eng->p_gemm_m4_qkvg_rope_16x64 && T_pad <= 64u && (T_pad & 15u) == 0u) {
                [enc setComputePipelineState:eng->p_gemm_m4_qkvg_rope_16x64];
                [enc setBuffer:eng->b_act768_i8 offset:0 atIndex:0];
                [enc setBuffer:lb->wqkv_i8      offset:0 atIndex:1];
                [enc setBuffer:eng->b_act_sc    offset:0 atIndex:2];
                [enc setBuffer:lb->wqkv_sc      offset:0 atIndex:3];
                [enc setBuffer:lb->rms_q        offset:0 atIndex:4];
                [enc setBuffer:lb->rms_k        offset:0 atIndex:5];
                [enc setBuffer:eng->b_x0kv      offset:0 atIndex:6];
                [enc setBuffer:eng->b_pos       offset:0 atIndex:7];
                [enc setBuffer:b_inv_freq       offset:0 atIndex:8];
                [enc setBuffer:eng->b_q_h       offset:0 atIndex:9];
                [enc setBuffer:eng->b_k_h       offset:0 atIndex:10];
                [enc setBuffer:eng->b_v_h       offset:0 atIndex:11];
                [enc setBuffer:eng->b_gate_sig  offset:0 atIndex:12];
                [enc setBytes:&rp length:sizeof(rp) atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake(17, T_pad >> 4, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                zg_encode_gemm_i8(eng, enc, eng->b_act768_i8, lb->wqkv_i8, eng->b_qkv_i32, T_pad, 1088u, 768u, 768u);
                [enc setComputePipelineState:eng->p_qkv_rope];
                [enc setBuffer:eng->b_qkv_i32  offset:0 atIndex:0];
                [enc setBuffer:eng->b_act_sc   offset:0 atIndex:1];
                [enc setBuffer:lb->wqkv_sc     offset:0 atIndex:2];
                [enc setBuffer:lb->rms_q       offset:0 atIndex:3];
                [enc setBuffer:lb->rms_k       offset:0 atIndex:4];
                [enc setBuffer:eng->b_x0kv     offset:0 atIndex:5];
                [enc setBuffer:eng->b_pos      offset:0 atIndex:6];
                [enc setBuffer:b_inv_freq      offset:0 atIndex:7];
                [enc setBuffer:eng->b_q_h      offset:0 atIndex:8];
                [enc setBuffer:eng->b_k_h      offset:0 atIndex:9];
                [enc setBuffer:eng->b_v_h      offset:0 atIndex:10];
                [enc setBuffer:eng->b_gate_sig offset:0 atIndex:11];
                [enc setBytes:&rp length:sizeof(rp) atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(2, qkv_rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            uint32_t is_glb = (l >= 3 && (l % 4) == 3) ? 1u : 0u;
            ZgAttnParams ap = {T, T_pad, (uint32_t)(state_len > 0 ? state_len : 0), win, is_glb};
            if (use_m4_attn) {
                [enc setComputePipelineState:eng->p_attn_m4];
                [enc setBuffer:eng->b_q_h      offset:0 atIndex:0];
                [enc setBuffer:eng->b_k_h      offset:0 atIndex:1];
                [enc setBuffer:eng->b_v_h      offset:0 atIndex:2];
                [enc setBuffer:eng->b_gate_sig offset:0 atIndex:3];
                [enc setBuffer:eng->b_doc      offset:0 atIndex:4];
                [enc setBuffer:eng->b_cnd      offset:0 atIndex:5];
                [enc setBuffer:eng->b_pos      offset:0 atIndex:6];
                [enc setBuffer:eng->b_ogated_h offset:0 atIndex:7];
                [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(12, (T + 31u) >> 5, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:eng->p_quant_h768];
                [enc setBuffer:eng->b_ogated_h  offset:0 atIndex:0];
                [enc setBuffer:eng->b_act768_i8 offset:0 atIndex:1];
                [enc setBuffer:eng->b_act_sc    offset:0 atIndex:2];
                [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
            } else {
                [enc setComputePipelineState:eng->p_attn_m3_quant_i8];
                [enc setBuffer:eng->b_q_h       offset:0 atIndex:0];
                [enc setBuffer:eng->b_k_h       offset:0 atIndex:1];
                [enc setBuffer:eng->b_v_h       offset:0 atIndex:2];
                [enc setBuffer:eng->b_gate_sig  offset:0 atIndex:3];
                [enc setBuffer:eng->b_doc       offset:0 atIndex:4];
                [enc setBuffer:eng->b_cnd       offset:0 atIndex:5];
                [enc setBuffer:eng->b_pos       offset:0 atIndex:6];
                [enc setBuffer:eng->b_act768_i8 offset:0 atIndex:7];
                [enc setBuffer:eng->b_act_sc    offset:0 atIndex:8];
                [enc setBytes:&ap length:sizeof(ap) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
            }

            /* Check O-LoRA slices on this layer (using quantized att_o right before wo_i8) */
            uint32_t o_acc = 0u;
            for (int si = 0; si < eng->cached_lora_nslices; si++) {
                if (eng->cached_layer[si] == l && eng->cached_is_o[si] == 1) {
                    ZgLoraParams lp = {T, (uint32_t)eng->cached_rank[si], o_acc, (uint32_t)eng->cached_d_out[si], 768u, 0u};
                    [enc setComputePipelineState:eng->p_lora_delta];
                    [enc setBuffer:eng->b_act768_i8  offset:0 atIndex:0];
                    [enc setBuffer:eng->b_act_sc     offset:0 atIndex:1];
                    [enc setBuffer:eng->b_lora_arena offset:eng->cached_a_off[si] atIndex:2];
                    [enc setBuffer:eng->b_lora_arena offset:eng->cached_b_off[si] atIndex:3];
                    [enc setBuffer:eng->b_lora_delta offset:0 atIndex:4];
                    [enc setBytes:&lp length:sizeof(lp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
                    o_acc = 1u;
                }
            }
            if (o_acc != 0u) {
                [enc setComputePipelineState:eng->p_add_f32];
                [enc setBuffer:eng->b_xh         offset:0 atIndex:0];
                [enc setBuffer:eng->b_lora_delta offset:0 atIndex:1];
                [enc setBytes:&T length:sizeof(T) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
            }

            zg_encode_gemm_i8(eng, enc, eng->b_act768_i8, lb->wo_i8, eng->b_res_i32, T_pad, 768u, 768u, 768u);

            ZgNormI8Params np2 = {T, T_pad, eps, 0.0f, 1u, 0u};
            [enc setComputePipelineState:eng->p_res_norm_i8];
            [enc setBuffer:eng->b_xh        offset:0 atIndex:0];
            [enc setBuffer:eng->b_res_i32   offset:0 atIndex:1];
            [enc setBuffer:eng->b_act_sc    offset:0 atIndex:2];
            [enc setBuffer:lb->wo_sc        offset:0 atIndex:3];
            [enc setBuffer:lb->rms_f        offset:0 atIndex:4];
            [enc setBuffer:eng->b_norm_f32  offset:0 atIndex:5];
            [enc setBuffer:eng->b_act768_i8 offset:0 atIndex:6];
            [enc setBuffer:eng->b_act_sc    offset:0 atIndex:7];
            [enc setBuffer:eng->b_x0_f32    offset:0 atIndex:8];
            [enc setBytes:&np2 length:sizeof(np2) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];

            zg_encode_gemm_i8(eng, enc, eng->b_act768_i8, lb->wffgu_i8, eng->b_ffgu_i32, T_pad, f_dim * 2u, 768u, 768u);

            ZgSwigluParams sp = {T, T_pad, f_dim};
            [enc setComputePipelineState:eng->p_swiglu_i8];
            [enc setBuffer:eng->b_ffgu_i32   offset:0 atIndex:0];
            [enc setBuffer:eng->b_act_sc     offset:0 atIndex:1];
            [enc setBuffer:lb->wffgu_sc      offset:0 atIndex:2];
            [enc setBuffer:eng->b_act1280_i8 offset:0 atIndex:3];
            [enc setBuffer:eng->b_act_sc     offset:0 atIndex:4];
            [enc setBytes:&sp length:sizeof(sp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(f_dim == 640u ? 160u : 256u, 1, 1)];

            if (f_dim == 640u && lb->wfd640_i8) {
                zg_encode_gemm_i8(eng, enc, eng->b_act1280_i8, lb->wfd640_i8, eng->b_res_i32, T_pad, 768u, 640u, 640u);
            } else {
                zg_encode_gemm_i8(eng, enc, eng->b_act1280_i8, lb->wfd_i8, eng->b_res_i32, T_pad, 768u, f_dim, 1280u);
            }
        }

        /* Final FFN residual add + final_norm -> shared b_norm_f32 [T, 768] */
        ZgNormI8Params np_fin = {T, T_pad, eps, 0.0f, 1u, 1u};
        [enc setComputePipelineState:eng->p_res_norm_i8];
        [enc setBuffer:eng->b_xh         offset:0 atIndex:0];
        [enc setBuffer:eng->b_res_i32    offset:0 atIndex:1];
        [enc setBuffer:eng->b_act_sc     offset:0 atIndex:2];
        [enc setBuffer:larr[15].wfd_sc   offset:0 atIndex:3];
        [enc setBuffer:b_fnorm           offset:0 atIndex:4];
        [enc setBuffer:eng->b_norm_f32   offset:0 atIndex:5];
        [enc setBuffer:eng->b_act768_i8  offset:0 atIndex:6];
        [enc setBuffer:eng->b_act_sc     offset:0 atIndex:7];
        [enc setBuffer:eng->b_x0_f32     offset:0 atIndex:8];
        [enc setBytes:&np_fin length:sizeof(np_fin) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) {
            zg_set_err(err, errcap, [[cmd error] localizedDescription] ? [[[cmd error] localizedDescription] UTF8String] : "Metal cartridge command failed");
            return -1;
        }
        if (out_gpu_ms) {
            double gs = [cmd GPUStartTime], ge = [cmd GPUEndTime];
            *out_gpu_ms = (ge > gs && gs > 0.0) ? ((ge - gs) * 1000.0) : 0.0;
        }
        memcpy(out_xn, [eng->b_norm_f32 contents], (size_t)T * 768ULL * sizeof(float));
        return 0;
    }
}

int zg_metal_bind_zq8l(
    ZgMetalEngine *eng,
    uint32_t window,
    float rope_theta,
    float eps,
    const int8_t *emb_codes,
    const float  *emb_scales,
    const ZgMetalLargeLayerView *layers,
    const float  *final_norm,
    const float  *w_heads,
    const float  *b_heads,
    char *err,
    size_t errcap
) {
    @autoreleasepool {
        if (!eng) { zg_set_err(err, errcap, "null engine"); return -1; }
        if (!eng->p_l_embed_norm_i8 || !eng->p_l_res_norm_i8 || !eng->p_l_qkv_rope ||
            !eng->p_l_attn_m3 || !eng->p_l_quant_h1024 || !eng->p_l_swiglu_i8 || !eng->p_l_final_norm_heads26) {
            zg_set_err(err, errcap, "missing ZQ8L0001 Metal kernels");
            return -1;
        }
        eng->is_large = 1;
        eng->window = window;
        eng->rope_theta = rope_theta;
        eng->eps = eps;

        float inv_f[32];
        for (int k = 0; k < 32; k++) {
            inv_f[k] = 1.0f / powf(rope_theta, (float)(2 * k) / 64.0f);
        }
        id<MTLDevice> d = eng->device;
        id<MTLCommandBuffer> bcmd = [eng->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [bcmd blitCommandEncoder];
        eng->b_emb_c    = zg_buf_priv_copy(d, blit, emb_codes,  32768ULL * 1024ULL);
        eng->b_emb_s    = zg_buf_priv_copy(d, blit, emb_scales, 32768ULL * sizeof(float));
        eng->b_inv_freq = zg_buf_priv_copy(d, blit, inv_f,      sizeof(inv_f));
        eng->b_fnorm    = zg_buf_priv_copy(d, blit, final_norm, 1024ULL * sizeof(float));
        eng->b_wheads   = zg_buf_priv_copy(d, blit, w_heads,    26ULL * 1024ULL * sizeof(float));
        eng->b_bheads   = zg_buf_priv_copy(d, blit, b_heads,    26ULL * sizeof(float));

        for (int l = 0; l < 24; l++) {
            eng->layers_l[l].rms_a     = zg_buf_priv_copy(d, blit, layers[l].rms_a,      1024 * sizeof(float));
            eng->layers_l[l].rms_f     = zg_buf_priv_copy(d, blit, layers[l].rms_f,      1024 * sizeof(float));
            eng->layers_l[l].rms_q     = zg_buf_priv_copy(d, blit, layers[l].rms_q,      64 * sizeof(float));
            eng->layers_l[l].rms_k     = zg_buf_priv_copy(d, blit, layers[l].rms_k,      64 * sizeof(float));
            eng->layers_l[l].wqkv_sc   = zg_buf_priv_copy(d, blit, layers[l].wqkvg_sc,   1552 * sizeof(float));
            eng->layers_l[l].wqkv_i8   = zg_buf_priv_copy(d, blit, layers[l].wqkvg_i8,   1600ULL * 1024ULL);
            eng->layers_l[l].wo_sc     = zg_buf_priv_copy(d, blit, layers[l].wo_sc,      1024 * sizeof(float));
            eng->layers_l[l].wo_i8     = zg_buf_priv_copy(d, blit, layers[l].wo_i8,      1024ULL * 1024ULL);
            eng->layers_l[l].wffgu_sc  = zg_buf_priv_copy(d, blit, layers[l].wffgu_sc,   5632 * sizeof(float));
            eng->layers_l[l].wffgu_i8  = zg_buf_priv_copy(d, blit, layers[l].wffgu_i8,   5632ULL * 1024ULL);
            eng->layers_l[l].wfd_sc    = zg_buf_priv_copy(d, blit, layers[l].wfd_sc,     1024 * sizeof(float));
            eng->layers_l[l].wfd_i8    = zg_buf_priv_copy(d, blit, layers[l].wfd_i8,     1024ULL * 2816ULL);
            eng->layers_l[l].wfd640_i8 = zg_buf_priv_copy(d, blit, layers[l].wfd1408_i8, 1024ULL * 1408ULL);
        }
        [blit endEncoding];
        [bcmd commit];
        [bcmd waitUntilCompleted];
        eng->cap_tpad = 0;
        return zg_ensure_scratch(eng, 2048);
    }
}

int zg_metal_forward_large_ex(
    ZgMetalEngine *eng,
    const int32_t *token_ids,
    const int32_t *doc_ids,
    const int32_t *cand_ids,
    const int32_t *rope_pos,
    int n_tokens,
    int state_len,
    int ffn_dim,
    float *out_logits,
    double *out_gpu_ms,
    char *err,
    size_t errcap
) {
    if (!eng || !eng->is_large || n_tokens < 1 || n_tokens > 4096) {
        zg_set_err(err, errcap, "invalid token count for ZQ8L0001 Metal forward");
        return -1;
    }
    uint32_t f_dim = (ffn_dim == 1408) ? 1408u : 2816u;
    @autoreleasepool {
        uint32_t T = (uint32_t)n_tokens;
        uint32_t T_pad;
        if (eng->has_metal4) {
            T_pad = (T <= 16u && eng->p_gemm_m4_16x16) ? 16u
                  : ((T <= 32u && eng->p_gemm_m4_32x32) ? 32u : ((T + 63u) & ~63u));
        } else {
            T_pad = (T >= 128u && eng->p_gemm_m3_64x64) ? ((T + 63u) & ~63u) : ((T + 31u) & ~31u);
        }
        zg_ensure_scratch(eng, (int)T_pad);

        int32_t *p_tok = (int32_t *)[eng->b_tok contents];
        int32_t *p_doc = (int32_t *)[eng->b_doc contents];
        int32_t *p_cnd = (int32_t *)[eng->b_cnd contents];
        int32_t *p_pos = (int32_t *)[eng->b_pos contents];
        memcpy(p_tok, token_ids, T * sizeof(int32_t));
        memcpy(p_doc, doc_ids,   T * sizeof(int32_t));
        memcpy(p_cnd, cand_ids,  T * sizeof(int32_t));
        memcpy(p_pos, rope_pos,  T * sizeof(int32_t));
        if (T_pad > T) {
            memset(p_tok + T, 0, (T_pad - T) * sizeof(int32_t));
            memset(p_doc + T, 0, (T_pad - T) * sizeof(int32_t));
            memset(p_cnd + T, 0, (T_pad - T) * sizeof(int32_t));
            memset(p_pos + T, 0, (T_pad - T) * sizeof(int32_t));
        }

        id<MTLCommandBuffer> cmd = [eng->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        ZgEmbedParams ep = {T, T_pad, eng->eps};
        [enc setComputePipelineState:eng->p_l_embed_norm_i8];
        [enc setBuffer:eng->b_emb_c            offset:0 atIndex:0];
        [enc setBuffer:eng->b_emb_s            offset:0 atIndex:1];
        [enc setBuffer:eng->b_tok              offset:0 atIndex:2];
        [enc setBuffer:eng->layers_l[0].rms_a  offset:0 atIndex:3];
        [enc setBuffer:eng->b_xh               offset:0 atIndex:4];
        [enc setBuffer:eng->b_act768_i8        offset:0 atIndex:5];
        [enc setBuffer:eng->b_act_sc           offset:0 atIndex:6];
        [enc setBytes:&ep length:sizeof(ep)    atIndex:7];
        [enc setBuffer:eng->b_act1280_i8       offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(T_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        const int use_m4_attn = eng->has_metal4 && (eng->p_l_attn_m4 != nil) && (n_tokens >= 64);
        const float q_scale = use_m4_attn ? (0.125f * 1.4426950408889634f) : 0.125f;
        const uint32_t qkv_rows = use_m4_attn ? T_pad : T;

        for (int l = 0; l < 24; l++) {
            const ZgLayerBufs *lb = &eng->layers_l[l];
            if (l > 0) {
                ZgNormI8Params np1 = {T, T_pad, eng->eps, 0.0f, 1u, 0u};
                [enc setComputePipelineState:eng->p_l_res_norm_i8];
                [enc setBuffer:eng->b_xh                 offset:0 atIndex:0];
                [enc setBuffer:eng->b_res_i32            offset:0 atIndex:1];
                [enc setBuffer:eng->b_act_sc             offset:0 atIndex:2];
                [enc setBuffer:eng->layers_l[l-1].wfd_sc offset:0 atIndex:3];
                [enc setBuffer:lb->rms_a                 offset:0 atIndex:4];
                [enc setBuffer:eng->b_act768_i8          offset:0 atIndex:5];
                [enc setBuffer:eng->b_act_sc             offset:0 atIndex:6];
                [enc setBytes:&np1 length:sizeof(np1)    atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            zg_encode_gemm_i8(eng, enc, eng->b_act768_i8, lb->wqkv_i8, eng->b_qkv_i32, T_pad, 1600u, 1024u, 1024u);

            ZgQkvRopeParams rp = {T, T_pad, eng->eps, 0.0f, q_scale};
            [enc setComputePipelineState:eng->p_l_qkv_rope];
            [enc setBuffer:eng->b_qkv_i32  offset:0 atIndex:0];
            [enc setBuffer:eng->b_act_sc   offset:0 atIndex:1];
            [enc setBuffer:lb->wqkv_sc     offset:0 atIndex:2];
            [enc setBuffer:lb->rms_q       offset:0 atIndex:3];
            [enc setBuffer:lb->rms_k       offset:0 atIndex:4];
            [enc setBuffer:eng->b_pos      offset:0 atIndex:5];
            [enc setBuffer:eng->b_inv_freq offset:0 atIndex:6];
            [enc setBuffer:eng->b_q_h      offset:0 atIndex:7];
            [enc setBuffer:eng->b_k_h      offset:0 atIndex:8];
            [enc setBuffer:eng->b_v_h      offset:0 atIndex:9];
            [enc setBuffer:eng->b_gate_sig offset:0 atIndex:10];
            [enc setBytes:&rp length:sizeof(rp) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(3, qkv_rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ZgAttnParams ap = {T, T_pad, (uint32_t)(state_len > 0 ? state_len : 0), eng->window, 1u};
            if (use_m4_attn) {
                [enc setComputePipelineState:eng->p_l_attn_m4];
                [enc setBuffer:eng->b_q_h      offset:0 atIndex:0];
                [enc setBuffer:eng->b_k_h      offset:0 atIndex:1];
                [enc setBuffer:eng->b_v_h      offset:0 atIndex:2];
                [enc setBuffer:eng->b_gate_sig offset:0 atIndex:3];
                [enc setBuffer:eng->b_doc      offset:0 atIndex:4];
                [enc setBuffer:eng->b_cnd      offset:0 atIndex:5];
                [enc setBuffer:eng->b_pos      offset:0 atIndex:6];
                [enc setBuffer:eng->b_ogated_h offset:0 atIndex:7];
                [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(16, (T + 31u) >> 5, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:eng->p_l_attn_m3];
                [enc setBuffer:eng->b_q_h      offset:0 atIndex:0];
                [enc setBuffer:eng->b_k_h      offset:0 atIndex:1];
                [enc setBuffer:eng->b_v_h      offset:0 atIndex:2];
                [enc setBuffer:eng->b_gate_sig offset:0 atIndex:3];
                [enc setBuffer:eng->b_doc      offset:0 atIndex:4];
                [enc setBuffer:eng->b_cnd      offset:0 atIndex:5];
                [enc setBuffer:eng->b_pos      offset:0 atIndex:6];
                [enc setBuffer:eng->b_ogated_h offset:0 atIndex:7];
                [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(16, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            [enc setComputePipelineState:eng->p_l_quant_h1024];
            [enc setBuffer:eng->b_ogated_h  offset:0 atIndex:0];
            [enc setBuffer:eng->b_act768_i8 offset:0 atIndex:1];
            [enc setBuffer:eng->b_act_sc    offset:0 atIndex:2];
            [enc setBytes:&ep length:sizeof(ep) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            zg_encode_gemm_i8(eng, enc, eng->b_act768_i8, lb->wo_i8, eng->b_res_i32, T_pad, 1024u, 1024u, 1024u);

            ZgNormI8Params np2 = {T, T_pad, eng->eps, 0.0f, 1u, 0u};
            [enc setComputePipelineState:eng->p_l_res_norm_i8];
            [enc setBuffer:eng->b_xh        offset:0 atIndex:0];
            [enc setBuffer:eng->b_res_i32   offset:0 atIndex:1];
            [enc setBuffer:eng->b_act_sc    offset:0 atIndex:2];
            [enc setBuffer:lb->wo_sc        offset:0 atIndex:3];
            [enc setBuffer:lb->rms_f        offset:0 atIndex:4];
            [enc setBuffer:eng->b_act768_i8 offset:0 atIndex:5];
            [enc setBuffer:eng->b_act_sc    offset:0 atIndex:6];
            [enc setBytes:&np2 length:sizeof(np2) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            zg_encode_gemm_i8(eng, enc, eng->b_act768_i8, lb->wffgu_i8, eng->b_ffgu_i32, T_pad, f_dim * 2u, 1024u, 1024u);

            ZgSwigluParams sp = {T, T_pad, f_dim};
            [enc setComputePipelineState:eng->p_l_swiglu_i8];
            [enc setBuffer:eng->b_ffgu_i32   offset:0 atIndex:0];
            [enc setBuffer:eng->b_act_sc     offset:0 atIndex:1];
            [enc setBuffer:lb->wffgu_sc      offset:0 atIndex:2];
            [enc setBuffer:eng->b_act1280_i8 offset:0 atIndex:3];
            [enc setBuffer:eng->b_act_sc     offset:0 atIndex:4];
            [enc setBytes:&sp length:sizeof(sp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (f_dim == 1408u && lb->wfd640_i8) {
                zg_encode_gemm_i8(eng, enc, eng->b_act1280_i8, lb->wfd640_i8, eng->b_res_i32, T_pad, 1024u, 1408u, 1408u);
            } else {
                zg_encode_gemm_i8(eng, enc, eng->b_act1280_i8, lb->wfd_i8, eng->b_res_i32, T_pad, 1024u, 2816u, 2816u);
            }
        }

        ZgNormI8Params np_fin = {T, T_pad, eng->eps, 0.0f, 1u, 1u};
        [enc setComputePipelineState:eng->p_l_final_norm_heads26];
        [enc setBuffer:eng->b_xh                offset:0 atIndex:0];
        [enc setBuffer:eng->b_res_i32           offset:0 atIndex:1];
        [enc setBuffer:eng->b_act_sc            offset:0 atIndex:2];
        [enc setBuffer:eng->layers_l[23].wfd_sc offset:0 atIndex:3];
        [enc setBuffer:eng->b_fnorm             offset:0 atIndex:4];
        [enc setBuffer:eng->b_wheads            offset:0 atIndex:5];
        [enc setBuffer:eng->b_bheads            offset:0 atIndex:6];
        [enc setBuffer:eng->b_logits            offset:0 atIndex:7];
        [enc setBytes:&np_fin length:sizeof(np_fin) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) {
            zg_set_err(err, errcap, [[cmd error] localizedDescription] ? [[[cmd error] localizedDescription] UTF8String] : "Metal command failed");
            return -1;
        }
        if (out_gpu_ms) {
            double gs = [cmd GPUStartTime], ge = [cmd GPUEndTime];
            *out_gpu_ms = (ge > gs && gs > 0.0) ? ((ge - gs) * 1000.0) : 0.0;
        }
        memcpy(out_logits, [eng->b_logits contents], (size_t)T * 26ULL * sizeof(float));
        return 0;
    }
}
