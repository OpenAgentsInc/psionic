/* Shared 50-Layer ViT-G/14 (`use_ij_pos_encoding = true`, `merge_size = 2`, `Conv3d(kt=2)` slab sum /
 * `4x` video compression) + 3-Layer `GELU_ERF` Adapter (`6144 -> 4096 -> 4096 -> 6656`) + Unweighted
 * `perception_emb_norm` (`RMSNorm(6656, 1e-5)`) for Meta Muse Glimmer 1.5 across Apple Metal 4 & CUDA.
 *
 * Supports all 4 checkpoint sources with zero idle VRAM overhead:
 *   1. `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (`Q4_1` / `Q8_0` / `BF16` / `F32`)
 *   2. `Muse-Glimmer-1.5-30B-NVFP4` safetensors `vision_tower` (`MXFP8` / `NVFP4` / `BF16`)
 *   3. `Muse-Glimmer-1.5-30B-INT4` safetensors `vision_tower` (`int4_affine` / `int8_symmetric` / `BF16`)
 *   4. `Muse-Glimmer-1.5-30B` safetensors `vision_tower` (`BF16`)
 */
#ifndef PSIONIC_GLIMMER_VISION_H
#define PSIONIC_GLIMMER_VISION_H

#include "psionic-image-io.h"
#include "glimmer-safetensors.h"

#define GL_VIS_LAYERS    50
#define GL_VIS_DIM       1536
#define GL_VIS_FFN       8960
#define GL_VIS_HEADS     16
#define GL_VIS_HDIM      96
#define GL_VIS_PATCH     14
#define GL_VIS_MERGE     2
#define GL_VIS_POS_SIDE  32
#define GL_VIS_ADAPT_H   4096
#define GL_VIS_PROJ_DIM  6656

enum {
    GL_VT_NONE         = 0,
    GL_VT_F32          = 1,
    GL_VT_BF16         = 2,
    GL_VT_GGUF_Q4_1    = 3,
    GL_VT_GGUF_Q8_0    = 4,
    GL_VT_ST_INT4_AFF  = 5,
    GL_VT_ST_INT8_SYM  = 6,
    GL_VT_ST_MXFP8     = 7,
    GL_VT_ST_NVFP4     = 8
};

typedef struct {
    int            kind;
    int            rows;
    int            cols;
    int            unperm_heads; /* >0 if safetensors Q/K needs (H,2,48)->(H,48,2) unpermute */
    const uint8_t *w_ptr;
    const uint8_t *sc_ptr;
    const uint8_t *mn_ptr;
    float          scale2;
} GlVisWeight;

typedef struct {
    float       ln1_w[GL_VIS_DIM];
    float       ln1_b[GL_VIS_DIM];
    GlVisWeight q_w;
    float       q_b[GL_VIS_DIM];
    GlVisWeight k_w;
    float       k_b[GL_VIS_DIM];
    GlVisWeight v_w;
    float       v_b[GL_VIS_DIM];
    GlVisWeight out_w;
    float       out_b[GL_VIS_DIM];
    float       ln2_w[GL_VIS_DIM];
    float       ln2_b[GL_VIS_DIM];
    GlVisWeight fc1_w;
    float       fc1_b[GL_VIS_FFN];
    GlVisWeight fc2_w;
    float       fc2_b[GL_VIS_DIM];
} GlVisLayer;

typedef int (*GlVisGemmFn)(void *backend_ctx, const void *w_key, int rows, int cols, int n_tok,
                           const uint16_t *w_bf16_host, const float *x_f32, float *out_f32);

typedef struct {
    int         ready;
    uint8_t    *gguf_map;
    size_t      gguf_file_size;
    size_t      gguf_map_size;
    int         owns_st;
    GlStArchive st_ar;

    float      *patch_w0; /* [1536, 588] in [out_c, rgb_c=3, py=14, px=14] */
    float      *patch_w1; /* [1536, 588] optional temporal t=1 slab */
    float      *pos_emb;  /* [1024, 1536] */
    float       pre_ln_w[GL_VIS_DIM];
    float       pre_ln_b[GL_VIS_DIM];
    float       post_ln_w[GL_VIS_DIM];
    float       post_ln_b[GL_VIS_DIM];
    GlVisLayer  layers[GL_VIS_LAYERS];
    GlVisWeight mm0_w;    /* [4096, 6144] */
    GlVisWeight mm1_w;    /* [4096, 4096] */
    GlVisWeight mm2_w;    /* [6656, 4096] */
} GlVisionEncoder;

static inline uint16_t gl_vis_f32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)(u >> 16);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static inline float gl_vis_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline float gl_vis_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t sign = (b & 0x80u) ? 0x80000000u : 0u;
    uint32_t e = (b >> 3) & 15u;
    uint32_t m = b & 7u;
    if (e == 15u && m == 7u) return 0.0f;
    float mag;
    if (e == 0u) {
        mag = (float)m * (1.0f / 512.0f);
    } else {
        uint32_t bits = ((e + 120u) << 23) | (m << 20);
        memcpy(&mag, &bits, 4);
    }
    return sign ? -mag : mag;
}

static inline float gl_vis_e2m1_to_f32(uint8_t nib) {
    static const float kLut[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    float v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

static inline float gl_vis_ue8m0_to_f32(uint8_t e) {
    if (e == 0u) { uint32_t b = 0x00400000u; float f; memcpy(&f, &b, 4); return f; }
    if (e == 255u) return 0.0f;
    uint32_t c = (e > 246u) ? 246u : (uint32_t)e;
    uint32_t b = c << 23;
    float f;
    memcpy(&f, &b, 4);
    return f;
}

static inline float gl_vis_gelu_erf(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}

static void gl_vision_close(GlVisionEncoder *v) {
    if (!v) return;
    if (v->gguf_map && v->gguf_map != MAP_FAILED) {
        munmap(v->gguf_map, v->gguf_map_size);
    }
    if (v->owns_st) {
        gl_st_close(&v->st_ar);
    }
    free(v->patch_w0);
    free(v->patch_w1);
    free(v->pos_emb);
    memset(v, 0, sizeof(*v));
}

static void gl_vis_copy_vec_f32(float *dst, const void *src, int dtype_is_bf16, int n, int unperm_heads) {
    float *tmp = unperm_heads > 0 ? (float *)malloc((size_t)n * sizeof(float)) : dst;
    if (!tmp) tmp = dst;
    if (dtype_is_bf16) {
        const uint16_t *u = (const uint16_t *)src;
        for (int i = 0; i < n; i++) tmp[i] = gl_vis_bf16_to_f32(u[i]);
    } else {
        memcpy(tmp, src, (size_t)n * sizeof(float));
    }
    if (tmp != dst) {
        gl_unpermute_qk_rows(dst, tmp, unperm_heads, n / unperm_heads, sizeof(float));
        free(tmp);
    }
}

/* Load 50-layer ViT-G/14 from `mmproj-*.gguf`. */
static int gl_vision_open_gguf(GlVisionEncoder *v, const char *path, char *err, size_t err_cap) {
    memset(v, 0, sizeof(*v));
    if (gl_map_file(path, &v->gguf_map, &v->gguf_file_size, &v->gguf_map_size, err, err_cap) != 0) return -1;

#if defined(GL_HAS_COAX_CONFIG)
    coax_t_GlVisionConfig vc = gl_default_vision_config();
    if (gl_admit_vision_config(vc, GL_VIS_PROJ_DIM) != COAX_GlStatus_ok) {
        if (err) snprintf(err, err_cap, "ViT-G/14 config rejected by #authority gl_admit_vision_config");
        gl_vision_close(v);
        return -1;
    }
#endif

    GlReader r = { v->gguf_map, v->gguf_map + v->gguf_file_size };
    uint32_t magic = 0, ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (rd_u32(&r, &magic) || magic != GL_GGUF_MAGIC || rd_u32(&r, &ver) || (ver != 2 && ver != 3) ||
        rd_u64(&r, &n_tensors) || rd_u64(&r, &n_kv)) {
        if (err) snprintf(err, err_cap, "invalid mmproj GGUF header in %s", path);
        gl_vision_close(v);
        return -1;
    }
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; i++) {
        const char *k; uint64_t kl; uint32_t vt;
        if (rd_str_view(&r, &k, &kl) || rd_u32(&r, &vt)) { gl_vision_close(v); return -1; }
        if (key_eq(k, kl, "general.alignment")) {
            int64_t a = 32;
            if (rd_scalar_i64(&r, vt, &a)) { gl_vision_close(v); return -1; }
            if (a > 0) alignment = (uint64_t)a;
        } else {
            if (skip_val(&r, vt)) { gl_vision_close(v); return -1; }
        }
    }

    typedef struct { char name[96]; uint32_t nd; uint64_t ne[4]; uint32_t gt; uint64_t off; } MmT;
    MmT *raw = (MmT *)calloc((size_t)n_tensors, sizeof(MmT));
    if (!raw) { gl_vision_close(v); return -1; }
    for (uint64_t i = 0; i < n_tensors; i++) {
        const char *nm; uint64_t nl; uint32_t nd = 0, gt = 0; uint64_t off = 0;
        if (rd_str_view(&r, &nm, &nl) || rd_u32(&r, &nd) || nd > 4) { free(raw); gl_vision_close(v); return -1; }
        size_t cl = nl < sizeof(raw[i].name) - 1 ? (size_t)nl : sizeof(raw[i].name) - 1;
        memcpy(raw[i].name, nm, cl); raw[i].name[cl] = '\0';
        raw[i].nd = nd;
        for (uint32_t d = 0; d < nd; d++) if (rd_u64(&r, &raw[i].ne[d])) { free(raw); gl_vision_close(v); return -1; }
        if (rd_u32(&r, &gt) || rd_u64(&r, &off)) { free(raw); gl_vision_close(v); return -1; }
        raw[i].gt = gt; raw[i].off = off;
    }
    uint64_t data_base = (((uint64_t)(r.p - v->gguf_map)) + alignment - 1ull) & ~(alignment - 1ull);

    v->patch_w0 = (float *)calloc(GL_VIS_DIM * 588, sizeof(float));
    v->pos_emb  = (float *)calloc(1024 * GL_VIS_DIM, sizeof(float));
    if (!v->patch_w0 || !v->pos_emb) { free(raw); gl_vision_close(v); return -1; }

    for (uint64_t i = 0; i < n_tensors; i++) {
        const char *nm = raw[i].name;
        const uint8_t *ptr = v->gguf_map + data_base + raw[i].off;
        uint32_t gt = raw[i].gt;
        int wkind = (gt == 0) ? GL_VT_F32 : (gt == 30) ? GL_VT_BF16 : (gt == 3) ? GL_VT_GGUF_Q4_1 : (gt == 8) ? GL_VT_GGUF_Q8_0 : 0;

        if (!strcmp(nm, "v.patch_embd.weight")) {
            /* GGUF ne=[14, 14, 3, 1536] -> C memory is [1536][3][14][14] = [1536, 588]! */
            gl_vis_copy_vec_f32(v->patch_w0, ptr, gt == 30, GL_VIS_DIM * 588, 0);
        } else if (!strcmp(nm, "v.patch_embd.weight.1")) {
            v->patch_w1 = (float *)calloc(GL_VIS_DIM * 588, sizeof(float));
            if (v->patch_w1) gl_vis_copy_vec_f32(v->patch_w1, ptr, gt == 30, GL_VIS_DIM * 588, 0);
        } else if (!strcmp(nm, "v.position_embd.weight")) {
            gl_vis_copy_vec_f32(v->pos_emb, ptr, gt == 30, 1024 * GL_VIS_DIM, 0);
        } else if (!strcmp(nm, "v.pre_ln.weight"))  gl_vis_copy_vec_f32(v->pre_ln_w,  ptr, gt == 30, GL_VIS_DIM, 0);
        else if (!strcmp(nm, "v.pre_ln.bias"))      gl_vis_copy_vec_f32(v->pre_ln_b,  ptr, gt == 30, GL_VIS_DIM, 0);
        else if (!strcmp(nm, "v.post_ln.weight"))   gl_vis_copy_vec_f32(v->post_ln_w, ptr, gt == 30, GL_VIS_DIM, 0);
        else if (!strcmp(nm, "v.post_ln.bias"))     gl_vis_copy_vec_f32(v->post_ln_b, ptr, gt == 30, GL_VIS_DIM, 0);
        else if (!strcmp(nm, "mm.0.weight"))        v->mm0_w = (GlVisWeight){ wkind, (int)raw[i].ne[1], (int)raw[i].ne[0], 0, ptr, NULL, NULL, 1.0f };
        else if (!strcmp(nm, "mm.1.weight"))        v->mm1_w = (GlVisWeight){ wkind, (int)raw[i].ne[1], (int)raw[i].ne[0], 0, ptr, NULL, NULL, 1.0f };
        else if (!strcmp(nm, "mm.2.weight"))        v->mm2_w = (GlVisWeight){ wkind, (int)raw[i].ne[1], (int)raw[i].ne[0], 0, ptr, NULL, NULL, 1.0f };
        else if (strncmp(nm, "v.blk.", 6) == 0) {
            char *dot = strchr((char *)nm + 6, '.');
            if (!dot) continue;
            int il = atoi(nm + 6);
            if (il < 0 || il >= GL_VIS_LAYERS) continue;
            const char *s = dot + 1;
            GlVisLayer *L = &v->layers[il];
            if (!strcmp(s, "ln1.weight"))           gl_vis_copy_vec_f32(L->ln1_w, ptr, gt == 30, GL_VIS_DIM, 0);
            else if (!strcmp(s, "ln1.bias"))        gl_vis_copy_vec_f32(L->ln1_b, ptr, gt == 30, GL_VIS_DIM, 0);
            else if (!strcmp(s, "ln2.weight"))      gl_vis_copy_vec_f32(L->ln2_w, ptr, gt == 30, GL_VIS_DIM, 0);
            else if (!strcmp(s, "ln2.bias"))        gl_vis_copy_vec_f32(L->ln2_b, ptr, gt == 30, GL_VIS_DIM, 0);
            else if (!strcmp(s, "attn_q.weight"))   L->q_w   = (GlVisWeight){ wkind, (int)raw[i].ne[1], (int)raw[i].ne[0], 0, ptr, NULL, NULL, 1.0f };
            else if (!strcmp(s, "attn_q.bias"))     gl_vis_copy_vec_f32(L->q_b, ptr, gt == 30, GL_VIS_DIM, 0);
            else if (!strcmp(s, "attn_k.weight"))   L->k_w   = (GlVisWeight){ wkind, (int)raw[i].ne[1], (int)raw[i].ne[0], 0, ptr, NULL, NULL, 1.0f };
            else if (!strcmp(s, "attn_k.bias"))     gl_vis_copy_vec_f32(L->k_b, ptr, gt == 30, GL_VIS_DIM, 0);
            else if (!strcmp(s, "attn_v.weight"))   L->v_w   = (GlVisWeight){ wkind, (int)raw[i].ne[1], (int)raw[i].ne[0], 0, ptr, NULL, NULL, 1.0f };
            else if (!strcmp(s, "attn_v.bias"))     gl_vis_copy_vec_f32(L->v_b, ptr, gt == 30, GL_VIS_DIM, 0);
            else if (!strcmp(s, "attn_out.weight")) L->out_w = (GlVisWeight){ wkind, (int)raw[i].ne[1], (int)raw[i].ne[0], 0, ptr, NULL, NULL, 1.0f };
            else if (!strcmp(s, "attn_out.bias"))   gl_vis_copy_vec_f32(L->out_b, ptr, gt == 30, GL_VIS_DIM, 0);
            else if (!strcmp(s, "ffn_up.weight"))   L->fc1_w = (GlVisWeight){ wkind, (int)raw[i].ne[1], (int)raw[i].ne[0], 0, ptr, NULL, NULL, 1.0f };
            else if (!strcmp(s, "ffn_up.bias"))     gl_vis_copy_vec_f32(L->fc1_b, ptr, gt == 30, GL_VIS_FFN, 0);
            else if (!strcmp(s, "ffn_down.weight")) L->fc2_w = (GlVisWeight){ wkind, (int)raw[i].ne[1], (int)raw[i].ne[0], 0, ptr, NULL, NULL, 1.0f };
            else if (!strcmp(s, "ffn_down.bias"))   gl_vis_copy_vec_f32(L->fc2_b, ptr, gt == 30, GL_VIS_DIM, 0);
        }
    }
    free(raw);
    if (!v->mm2_w.w_ptr || !v->layers[0].q_w.w_ptr) {
        if (err) snprintf(err, err_cap, "incomplete ViT-G/14 tensors in %s", path);
        gl_vision_close(v);
        return -1;
    }
    v->ready = 1;
    return 0;
}

static int gl_vis_bind_st_linear(const GlStArchive *ar, const char *prefix, int rows, int cols,
                                 int unperm_heads, GlVisWeight *out) {
    char k_w[160], k_wp[160], k_sc[160], k_si[160], k_mn[160], k_s2[160];
    snprintf(k_w,  sizeof(k_w),  "%s.weight", prefix);
    snprintf(k_wp, sizeof(k_wp), "%s.weight_packed", prefix);
    snprintf(k_sc, sizeof(k_sc), "%s.weight_scale", prefix);
    snprintf(k_si, sizeof(k_si), "%s.weight_scale_inv", prefix);
    snprintf(k_mn, sizeof(k_mn), "%s.weight_min", prefix);
    snprintf(k_s2, sizeof(k_s2), "%s.weight_scale_2", prefix);

    const GlStEntry *ew  = gl_st_find(ar, k_w);
    const GlStEntry *ewp = gl_st_find(ar, k_wp);
    const GlStEntry *esc = gl_st_find(ar, k_sc);
    const GlStEntry *esi = gl_st_find(ar, k_si);
    const GlStEntry *emn = gl_st_find(ar, k_mn);
    const GlStEntry *es2 = gl_st_find(ar, k_s2);

    memset(out, 0, sizeof(*out));
    out->rows = rows;
    out->cols = cols;
    out->unperm_heads = unperm_heads;
    out->scale2 = 1.0f;

    if (ewp && esc && emn) {
        out->kind = GL_VT_ST_INT4_AFF;
        out->w_ptr  = gl_st_ptr(ar, ewp, NULL);
        out->sc_ptr = gl_st_ptr(ar, esc, NULL);
        out->mn_ptr = gl_st_ptr(ar, emn, NULL);
        return (out->w_ptr && out->sc_ptr && out->mn_ptr) ? 0 : -1;
    }
    if (ew && ew->dtype == GL_ST_I8 && esc) {
        out->kind = GL_VT_ST_INT8_SYM;
        out->w_ptr  = gl_st_ptr(ar, ew, NULL);
        out->sc_ptr = gl_st_ptr(ar, esc, NULL);
        return (out->w_ptr && out->sc_ptr) ? 0 : -1;
    }
    if (ew && ew->dtype == GL_ST_F8_E4M3 && esi) {
        out->kind = GL_VT_ST_MXFP8;
        out->w_ptr  = gl_st_ptr(ar, ew, NULL);
        out->sc_ptr = gl_st_ptr(ar, esi, NULL);
        return (out->w_ptr && out->sc_ptr) ? 0 : -1;
    }
    if (ew && ew->dtype == GL_ST_U8 && esc && es2) {
        out->kind = GL_VT_ST_NVFP4;
        out->w_ptr  = gl_st_ptr(ar, ew, NULL);
        out->sc_ptr = gl_st_ptr(ar, esc, NULL);
        const uint8_t *s2p = gl_st_ptr(ar, es2, NULL);
        if (s2p) memcpy(&out->scale2, s2p, 4);
        return (out->w_ptr && out->sc_ptr) ? 0 : -1;
    }
    if (ew && (ew->dtype == GL_ST_BF16 || ew->dtype == GL_ST_F32)) {
        out->kind = (ew->dtype == GL_ST_BF16) ? GL_VT_BF16 : GL_VT_F32;
        out->w_ptr = gl_st_ptr(ar, ew, NULL);
        return out->w_ptr ? 0 : -1;
    }
    return -1;
}

static int gl_vis_copy_st_vec(const GlStArchive *ar, const char *name, float *dst, int n, int unperm_heads) {
    const GlStEntry *e = gl_st_find(ar, name);
    if (!e) return -1;
    const uint8_t *p = gl_st_ptr(ar, e, NULL);
    if (!p) return -1;
    gl_vis_copy_vec_f32(dst, p, e->dtype == GL_ST_BF16, n, unperm_heads);
    return 0;
}

/* Load 50-layer ViT-G/14 directly from Safetensors archive (`NVFP4`, `INT4`, or `BF16`). */
static int gl_vision_open_safetensors(GlVisionEncoder *v, const GlStArchive *shared_ar,
                                      const char *st_path, char *err, size_t err_cap) {
    memset(v, 0, sizeof(*v));
#if defined(GL_HAS_COAX_CONFIG)
    coax_t_GlVisionConfig vc = gl_default_vision_config();
    if (gl_admit_vision_config(vc, GL_VIS_PROJ_DIM) != COAX_GlStatus_ok) return -1;
#endif
    const GlStArchive *ar = shared_ar;
    if (!ar) {
        if (gl_st_open_path(&v->st_ar, st_path, err, err_cap) != 0) return -1;
        v->owns_st = 1;
        ar = &v->st_ar;
    }
    const GlStEntry *epatch = gl_st_find(ar, "model.vision_tower.patch_embedder.patch_embedding.weight");
    const GlStEntry *epos   = gl_st_find(ar, "model.vision_tower.patch_embedder.position_embedding_table.weight");
    if (!epatch || !epos) {
        if (v->owns_st) gl_st_close(&v->st_ar);
        return -1;
    }
    v->patch_w0 = (float *)calloc(GL_VIS_DIM * 588, sizeof(float));
    v->patch_w1 = (float *)calloc(GL_VIS_DIM * 588, sizeof(float));
    v->pos_emb  = (float *)calloc(1024 * GL_VIS_DIM, sizeof(float));
    if (!v->patch_w0 || !v->patch_w1 || !v->pos_emb) { gl_vision_close(v); return -1; }

    /* Safetensors `patch_embedding.weight` is `[1536, 1176]` where `1176 = [T=2, C=3, H=14, W=14]`:
       `0..587` = `t=0`, `588..1175` = `t=1`! */
    const uint8_t *pp = gl_st_ptr(ar, epatch, NULL);
    for (int o = 0; o < GL_VIS_DIM; o++) {
        if (epatch->dtype == GL_ST_BF16) {
            const uint16_t *row = (const uint16_t *)pp + (size_t)o * 1176u;
            for (int k = 0; k < 588; k++) {
                v->patch_w0[o * 588 + k] = gl_vis_bf16_to_f32(row[k]);
                v->patch_w1[o * 588 + k] = gl_vis_bf16_to_f32(row[588 + k]);
            }
        } else {
            const float *row = (const float *)pp + (size_t)o * 1176u;
            memcpy(&v->patch_w0[o * 588], row,       588 * sizeof(float));
            memcpy(&v->patch_w1[o * 588], row + 588, 588 * sizeof(float));
        }
    }
    gl_vis_copy_st_vec(ar, "model.vision_tower.patch_embedder.position_embedding_table.weight", v->pos_emb, 1024 * GL_VIS_DIM, 0);
    gl_vis_copy_st_vec(ar, "model.vision_tower.ln_pre.weight",  v->pre_ln_w,  GL_VIS_DIM, 0);
    gl_vis_copy_st_vec(ar, "model.vision_tower.ln_pre.bias",    v->pre_ln_b,  GL_VIS_DIM, 0);
    gl_vis_copy_st_vec(ar, "model.vision_tower.ln_post.weight", v->post_ln_w, GL_VIS_DIM, 0);
    gl_vis_copy_st_vec(ar, "model.vision_tower.ln_post.bias",   v->post_ln_b, GL_VIS_DIM, 0);

    if (gl_vis_bind_st_linear(ar, "model.vision_adapter.fc1",    GL_VIS_ADAPT_H,  GL_VIS_DIM * 4, 0, &v->mm0_w) != 0 ||
        gl_vis_bind_st_linear(ar, "model.vision_adapter.fc2",    GL_VIS_ADAPT_H,  GL_VIS_ADAPT_H, 0, &v->mm1_w) != 0 ||
        gl_vis_bind_st_linear(ar, "model.vision_projection",     GL_VIS_PROJ_DIM, GL_VIS_ADAPT_H, 0, &v->mm2_w) != 0) {
        if (err) snprintf(err, err_cap, "missing vision_adapter/vision_projection in safetensors");
        gl_vision_close(v);
        return -1;
    }

    for (int il = 0; il < GL_VIS_LAYERS; il++) {
        GlVisLayer *L = &v->layers[il];
        char k[160];
        snprintf(k, sizeof(k), "model.vision_tower.layers.%d.norm1.weight", il); gl_vis_copy_st_vec(ar, k, L->ln1_w, GL_VIS_DIM, 0);
        snprintf(k, sizeof(k), "model.vision_tower.layers.%d.norm1.bias",   il); gl_vis_copy_st_vec(ar, k, L->ln1_b, GL_VIS_DIM, 0);
        snprintf(k, sizeof(k), "model.vision_tower.layers.%d.norm2.weight", il); gl_vis_copy_st_vec(ar, k, L->ln2_w, GL_VIS_DIM, 0);
        snprintf(k, sizeof(k), "model.vision_tower.layers.%d.norm2.bias",   il); gl_vis_copy_st_vec(ar, k, L->ln2_b, GL_VIS_DIM, 0);
        snprintf(k, sizeof(k), "model.vision_tower.layers.%d.attn.q_proj.bias", il); gl_vis_copy_st_vec(ar, k, L->q_b,   GL_VIS_DIM, GL_VIS_HEADS);
        snprintf(k, sizeof(k), "model.vision_tower.layers.%d.attn.k_proj.bias", il); gl_vis_copy_st_vec(ar, k, L->k_b,   GL_VIS_DIM, GL_VIS_HEADS);
        snprintf(k, sizeof(k), "model.vision_tower.layers.%d.attn.v_proj.bias", il); gl_vis_copy_st_vec(ar, k, L->v_b,   GL_VIS_DIM, 0);
        snprintf(k, sizeof(k), "model.vision_tower.layers.%d.attn.proj.bias",   il); gl_vis_copy_st_vec(ar, k, L->out_b, GL_VIS_DIM, 0);
        snprintf(k, sizeof(k), "model.vision_tower.layers.%d.mlp.fc1.bias",     il); gl_vis_copy_st_vec(ar, k, L->fc1_b, GL_VIS_FFN, 0);
        snprintf(k, sizeof(k), "model.vision_tower.layers.%d.mlp.fc2.bias",     il); gl_vis_copy_st_vec(ar, k, L->fc2_b, GL_VIS_DIM, 0);

        snprintf(k, sizeof(k), "model.vision_tower.layers.%d.attn.q_proj", il);
        if (gl_vis_bind_st_linear(ar, k, GL_VIS_DIM, GL_VIS_DIM, GL_VIS_HEADS, &L->q_w) != 0) { gl_vision_close(v); return -1; }
        snprintf(k, sizeof(k), "model.vision_tower.layers.%d.attn.k_proj", il);
        if (gl_vis_bind_st_linear(ar, k, GL_VIS_DIM, GL_VIS_DIM, GL_VIS_HEADS, &L->k_w) != 0) { gl_vision_close(v); return -1; }
        snprintf(k, sizeof(k), "model.vision_tower.layers.%d.attn.v_proj", il);
        if (gl_vis_bind_st_linear(ar, k, GL_VIS_DIM, GL_VIS_DIM, 0, &L->v_w) != 0) { gl_vision_close(v); return -1; }
        snprintf(k, sizeof(k), "model.vision_tower.layers.%d.attn.proj", il);
        if (gl_vis_bind_st_linear(ar, k, GL_VIS_DIM, GL_VIS_DIM, 0, &L->out_w) != 0) { gl_vision_close(v); return -1; }
        snprintf(k, sizeof(k), "model.vision_tower.layers.%d.mlp.fc1", il);
        if (gl_vis_bind_st_linear(ar, k, GL_VIS_FFN, GL_VIS_DIM, 0, &L->fc1_w) != 0) { gl_vision_close(v); return -1; }
        snprintf(k, sizeof(k), "model.vision_tower.layers.%d.mlp.fc2", il);
        if (gl_vis_bind_st_linear(ar, k, GL_VIS_DIM, GL_VIS_FFN, 0, &L->fc2_w) != 0) { gl_vision_close(v); return -1; }
    }
    v->ready = 1;
    return 0;
}

typedef struct {
    const GlVisWeight *w;
    uint16_t          *dst;
    int                r0;
    int                r1;
} GlVisUnpackTask;

static void *gl_vis_unpack_worker(void *arg) {
    GlVisUnpackTask *t = (GlVisUnpackTask *)arg;
    const GlVisWeight *w = t->w;
    const int cols = w->cols;
    for (int r = t->r0; r < t->r1; r++) {
        int src_r = r;
        if (w->unperm_heads > 0) {
            int hd = w->rows / w->unperm_heads;
            int half = hd / 2;
            int h = r / hd;
            int rem = r - h * hd;
            src_r = h * hd + (rem & 1) * half + (rem >> 1);
        }
        uint16_t *out = t->dst + (size_t)r * (size_t)cols;
        switch (w->kind) {
            case GL_VT_BF16:
                memcpy(out, (const uint16_t *)w->w_ptr + (size_t)src_r * (size_t)cols, (size_t)cols * 2u);
                break;
            case GL_VT_F32: {
                const float *fp = (const float *)w->w_ptr + (size_t)src_r * (size_t)cols;
                for (int c = 0; c < cols; c++) out[c] = gl_vis_f32_to_bf16(fp[c]);
                break;
            }
            case GL_VT_GGUF_Q4_1: {
                int nb = cols / 32;
                const uint8_t *bp = w->w_ptr + (size_t)src_r * (size_t)nb * 20u;
                for (int b = 0; b < nb; b++) {
                    uint16_t dh, mh;
                    memcpy(&dh, bp + b * 20, 2);
                    memcpy(&mh, bp + b * 20 + 2, 2);
                    float d = gl_st_f16_to_f32(dh), m = gl_st_f16_to_f32(mh);
                    const uint8_t *qs = bp + b * 20 + 4;
                    for (int j = 0; j < 16; j++) {
                        out[b * 32 + j]      = gl_vis_f32_to_bf16((float)(qs[j] & 15u) * d + m);
                        out[b * 32 + 16 + j] = gl_vis_f32_to_bf16((float)(qs[j] >> 4)  * d + m);
                    }
                }
                break;
            }
            case GL_VT_GGUF_Q8_0: {
                int nb = cols / 32;
                const uint8_t *bp = w->w_ptr + (size_t)src_r * (size_t)nb * 34u;
                for (int b = 0; b < nb; b++) {
                    uint16_t dh;
                    memcpy(&dh, bp + b * 34, 2);
                    float d = gl_st_f16_to_f32(dh);
                    const int8_t *qs = (const int8_t *)(bp + b * 34 + 2);
                    for (int j = 0; j < 32; j++) out[b * 32 + j] = gl_vis_f32_to_bf16((float)qs[j] * d);
                }
                break;
            }
            case GL_VT_ST_INT4_AFF: {
                int nb = cols / 32;
                const uint8_t  *qp = w->w_ptr + (size_t)src_r * (size_t)(cols / 2);
                const uint16_t *sp = (const uint16_t *)w->sc_ptr + (size_t)src_r * (size_t)nb;
                const uint16_t *mp = (const uint16_t *)w->mn_ptr + (size_t)src_r * (size_t)nb;
                for (int b = 0; b < nb; b++) {
                    float sc = gl_st_f16_to_f32(sp[b]), mn = gl_st_f16_to_f32(mp[b]);
                    for (int j = 0; j < 16; j++) {
                        uint8_t byte = qp[b * 16 + j];
                        out[b * 32 + j * 2 + 0] = gl_vis_f32_to_bf16((float)(byte & 15u) * sc + mn);
                        out[b * 32 + j * 2 + 1] = gl_vis_f32_to_bf16((float)(byte >> 4)  * sc + mn);
                    }
                }
                break;
            }
            case GL_VT_ST_INT8_SYM: {
                int nb = cols / 32;
                const int8_t   *qp = (const int8_t *)w->w_ptr + (size_t)src_r * (size_t)cols;
                const uint16_t *sp = (const uint16_t *)w->sc_ptr + (size_t)src_r * (size_t)nb;
                for (int b = 0; b < nb; b++) {
                    float sc = gl_st_f16_to_f32(sp[b]);
                    for (int j = 0; j < 32; j++) out[b * 32 + j] = gl_vis_f32_to_bf16((float)qp[b * 32 + j] * sc);
                }
                break;
            }
            case GL_VT_ST_MXFP8: {
                int nb = cols / 32;
                const uint8_t *qp = w->w_ptr  + (size_t)src_r * (size_t)cols;
                const uint8_t *sp = w->sc_ptr + (size_t)src_r * (size_t)nb;
                for (int b = 0; b < nb; b++) {
                    float sc = gl_vis_ue8m0_to_f32(sp[b]);
                    for (int j = 0; j < 32; j++) out[b * 32 + j] = gl_vis_f32_to_bf16(gl_vis_fp8_e4m3_to_f32(qp[b * 32 + j]) * sc);
                }
                break;
            }
            case GL_VT_ST_NVFP4: {
                int nb = cols / 16;
                const uint8_t *qp = w->w_ptr  + (size_t)src_r * (size_t)(cols / 2);
                const uint8_t *sp = w->sc_ptr + (size_t)src_r * (size_t)nb;
                float s2 = w->scale2;
                for (int b = 0; b < nb; b++) {
                    float sc = gl_vis_fp8_e4m3_to_f32(sp[b]) * s2;
                    for (int j = 0; j < 8; j++) {
                        uint8_t byte = qp[b * 8 + j];
                        out[b * 16 + j * 2 + 0] = gl_vis_f32_to_bf16(gl_vis_e2m1_to_f32(byte & 15u) * sc);
                        out[b * 16 + j * 2 + 1] = gl_vis_f32_to_bf16(gl_vis_e2m1_to_f32(byte >> 4)  * sc);
                    }
                }
                break;
            }
            default:
                memset(out, 0, (size_t)cols * 2u);
                break;
        }
    }
    return NULL;
}

static int gl_vis_linear_run(const GlVisWeight *w, const float *bias, int n_tok,
                             const float *x_f32, float *out_f32, uint16_t *w_stage,
                             GlVisGemmFn gemm_fn, void *backend_ctx) {
    if (gemm_fn && w->w_ptr &&
        gemm_fn(backend_ctx, w->w_ptr, w->rows, w->cols, n_tok, NULL, x_f32, out_f32) == 0) {
        if (bias) {
            for (int t = 0; t < n_tok; t++) {
                float *yt = out_f32 + (size_t)t * (size_t)w->rows;
                for (int r = 0; r < w->rows; r++) yt[r] += bias[r];
            }
        }
        return 0;
    }
    const uint16_t *w_bf16 = w_stage;
    if (w->kind == GL_VT_BF16 && w->unperm_heads == 0) {
        w_bf16 = (const uint16_t *)w->w_ptr;
    } else {
        GlVisUnpackTask tasks[4];
        pthread_t th[4];
        int nth = (w->rows >= 256) ? 4 : 1;
        int chunk = (w->rows + nth - 1) / nth;
        for (int i = 0; i < nth; i++) {
            tasks[i].w = w;
            tasks[i].dst = w_stage;
            tasks[i].r0 = i * chunk;
            tasks[i].r1 = (i + 1) * chunk < w->rows ? (i + 1) * chunk : w->rows;
            if (i > 0) pthread_create(&th[i], NULL, gl_vis_unpack_worker, &tasks[i]);
        }
        gl_vis_unpack_worker(&tasks[0]);
        for (int i = 1; i < nth; i++) pthread_join(th[i], NULL);
    }
    if (gemm_fn && gemm_fn(backend_ctx, w->w_ptr, w->rows, w->cols, n_tok, w_bf16, x_f32, out_f32) == 0) {
        /* GPU/AMX GEMM succeeded */
    } else {
        for (int t = 0; t < n_tok; t++) {
            const float *xt = x_f32 + (size_t)t * (size_t)w->cols;
            float *yt = out_f32 + (size_t)t * (size_t)w->rows;
            for (int r = 0; r < w->rows; r++) {
                const uint16_t *wr = w_bf16 + (size_t)r * (size_t)w->cols;
                float s = 0.0f;
                for (int c = 0; c < w->cols; c++) s += gl_vis_bf16_to_f32(wr[c]) * xt[c];
                yt[r] = s;
            }
        }
    }
    if (bias) {
        for (int t = 0; t < n_tok; t++) {
            float *yt = out_f32 + (size_t)t * (size_t)w->rows;
            for (int r = 0; r < w->rows; r++) yt[r] += bias[r];
        }
    }
    return 0;
}

/* Exact `muse_glimmer_grid_size` aspect-ratio-preserving target dimensions. */
static void gl_vis_grid_size(int img_w, int img_h, int patch_hw, int max_tokens, int *out_w, int *out_h) {
    double i_nph = (double)img_h / (double)patch_hw;
    double i_npw = (double)img_w / (double)patch_hw;
    double ratio = i_nph > 0.0 ? i_npw / i_nph : 1.0;
    if (i_nph * i_npw > (double)max_tokens) {
        i_nph = sqrt((double)max_tokens / ratio);
        i_npw = i_nph * ratio;
    }
    int hs[2] = { (int)floor(i_nph), (int)ceil(i_nph) };
    int ws[2] = { (int)floor(i_npw), (int)ceil(i_npw) };
    double target_ar = (double)img_h / (double)(img_w > 0 ? img_w : 1);
    int best_nph = -1, best_npw = -1;
    double best_d = 0.0;
    for (int a = 0; a < 2; a++) {
        for (int b = 0; b < 2; b++) {
            int nph = hs[a], npw = ws[b];
            if (nph < 1 || npw < 1 || nph * npw > max_tokens) continue;
            double d = fabs((double)nph / (double)npw - target_ar);
            int nt = nph * npw, bnt = best_nph * best_npw;
            if (best_nph < 0 || d < best_d || (d == best_d && nt > bnt)) {
                best_nph = nph; best_npw = npw; best_d = d;
            }
        }
    }
    if (best_nph < 0) {
        best_nph = (int)lround(i_nph); if (best_nph < 1) best_nph = 1;
        best_npw = (int)lround(i_npw); if (best_npw < 1) best_npw = 1;
    }
    *out_w = best_npw * patch_hw;
    *out_h = best_nph * patch_hw;
}

static void gl_vis_layernorm(float *y, const float *x, const float *w, const float *b, int n_tok, int dim, float eps) {
    for (int t = 0; t < n_tok; t++) {
        const float *xt = x + (size_t)t * (size_t)dim;
        float *yt = y + (size_t)t * (size_t)dim;
        double mean = 0.0;
        for (int c = 0; c < dim; c++) mean += xt[c];
        mean /= (double)dim;
        double var = 0.0;
        for (int c = 0; c < dim; c++) {
            double dv = (double)xt[c] - mean;
            var += dv * dv;
        }
        float inv = 1.0f / sqrtf((float)(var / (double)dim) + eps);
        float mf = (float)mean;
        for (int c = 0; c < dim; c++) yt[c] = (xt[c] - mf) * inv * w[c] + b[c];
    }
}

static void gl_vis_rope_2d(float *qk, int n_tok, const int *pos_x, const int *pos_y, float theta) {
    /* First 48 dims (`24` interleaved pairs) use 1-indexed width `pos_x`, second 48 dims use 1-indexed height `pos_y`. */
    float inv_freq[24];
    for (int j = 0; j < 24; j++) inv_freq[j] = powf(theta, -(float)(2 * j) / 48.0f);
    for (int t = 0; t < n_tok; t++) {
        float px = (float)pos_x[t];
        float py = (float)pos_y[t];
        for (int h = 0; h < GL_VIS_HEADS; h++) {
            float *hv = qk + ((size_t)t * GL_VIS_HEADS + (size_t)h) * GL_VIS_HDIM;
            for (int j = 0; j < 24; j++) {
                float ax = px * inv_freq[j];
                float cx = cosf(ax), sx = sinf(ax);
                float x0 = hv[2 * j], x1 = hv[2 * j + 1];
                hv[2 * j]     = x0 * cx - x1 * sx;
                hv[2 * j + 1] = x0 * sx + x1 * cx;

                float ay = py * inv_freq[j];
                float cy = cosf(ay), sy = sinf(ay);
                float y0 = hv[48 + 2 * j], y1 = hv[48 + 2 * j + 1];
                hv[48 + 2 * j]     = y0 * cy - y1 * sy;
                hv[48 + 2 * j + 1] = y0 * sy + y1 * cy;
            }
        }
    }
}

/* Encode one temporal slab (`frame0_rgb` and optional `frame1_rgb`; if `frame1_rgb == NULL` -> still image,
   otherwise video frame pair with `is_video != 0`) into `out_embeds [n_out_tokens, 6656]`. */
static int gl_vision_encode_pair(const GlVisionEncoder *v,
                                 const PsImageRGB *f0, const PsImageRGB *f1, int is_video,
                                 GlVisGemmFn gemm_fn, void *backend_ctx,
                                 float **out_embeds, int *out_n_tokens,
                                 char *err, size_t err_cap) {
    if (!v || !v->ready || !f0 || !f0->rgb) {
        if (err) snprintf(err, err_cap, "vision encoder not loaded");
        return -1;
    }
    const int pf = is_video ? 2 : 1;
    const int patch_hw = GL_VIS_PATCH * GL_VIS_MERGE * pf; /* 28 for image, 56 for video */
    const int max_tok  = is_video ? 256 : 4096;
    int tw = 0, th = 0;
    gl_vis_grid_size(f0->width, f0->height, patch_hw, max_tok, &tw, &th);
    const int npx = tw / GL_VIS_PATCH;
    const int npy = th / GL_VIS_PATCH;
    const int n_patches = npx * npy;
    const int pooled_x = npx / pf, pooled_y = npy / pf;
    const int n_pooled = pooled_x * pooled_y;
    const int out_x = pooled_x / GL_VIS_MERGE, out_y = pooled_y / GL_VIS_MERGE;
    const int n_out = out_x * out_y;

    float *rgb0 = (float *)malloc((size_t)tw * (size_t)th * 3u * sizeof(float));
    float *rgb1 = is_video ? (float *)malloc((size_t)tw * (size_t)th * 3u * sizeof(float)) : NULL;
    if (!rgb0 || (is_video && !rgb1)) { free(rgb0); free(rgb1); return -1; }
    ps_image_resize_bilinear_rgb_f32(f0->rgb, f0->width, f0->height, tw, th, NULL, NULL, rgb0);
    if (is_video) {
        const PsImageRGB *src1 = (f1 && f1->rgb) ? f1 : f0;
        ps_image_resize_bilinear_rgb_f32(src1->rgb, src1->width, src1->height, tw, th, NULL, NULL, rgb1);
    }

    /* 1. Extract `[n_patches, 588]` patches in `[C=3, py=14, px=14]` order & run `Conv3d(kt=2)` + `use_ij_pos_encoding` */
    size_t max_w_elems = (size_t)GL_VIS_PROJ_DIM * GL_VIS_ADAPT_H;
    if ((size_t)GL_VIS_ADAPT_H * (GL_VIS_DIM * 4) > max_w_elems) max_w_elems = (size_t)GL_VIS_ADAPT_H * (GL_VIS_DIM * 4);
    if ((size_t)GL_VIS_FFN * GL_VIS_DIM > max_w_elems) max_w_elems = (size_t)GL_VIS_FFN * GL_VIS_DIM;
    float *h_cur = (float *)calloc((size_t)n_patches * GL_VIS_DIM, sizeof(float));
    float *p_in0 = (float *)malloc((size_t)n_patches * 588u * sizeof(float));
    uint16_t *w_stage = (uint16_t *)malloc(max_w_elems * sizeof(uint16_t));
    if (!h_cur || !p_in0 || !w_stage) {
        free(rgb0); free(rgb1); free(h_cur); free(p_in0); free(w_stage);
        return -1;
    }

    for (int gy = 0; gy < npy; gy++) {
        for (int gx = 0; gx < npx; gx++) {
            float *dst = p_in0 + (size_t)(gy * npx + gx) * 588u;
            for (int c = 0; c < 3; c++) {
                for (int py = 0; py < 14; py++) {
                    for (int px = 0; px < 14; px++) {
                        dst[c * 196 + py * 14 + px] = rgb0[((gy * 14 + py) * tw + (gx * 14 + px)) * 3 + c];
                    }
                }
            }
        }
    }

    if (!is_video || !v->patch_w1) {
        /* Still image: `Conv3d` with repeated frame == `(patch_w0 + patch_w1) @ p_in0` (or `patch_w0 @ avg` if folded) */
        if (is_video && !v->patch_w1) {
            for (int gy = 0; gy < npy; gy++) {
                for (int gx = 0; gx < npx; gx++) {
                    float *dst = p_in0 + (size_t)(gy * npx + gx) * 588u;
                    for (int c = 0; c < 3; c++)
                        for (int py = 0; py < 14; py++)
                            for (int px = 0; px < 14; px++)
                                dst[c * 196 + py * 14 + px] = 0.5f * (dst[c * 196 + py * 14 + px] + rgb1[((gy * 14 + py) * tw + (gx * 14 + px)) * 3 + c]);
                }
            }
        }
        for (int p = 0; p < n_patches; p++) {
            const float *xp = p_in0 + (size_t)p * 588u;
            float *yp = h_cur + (size_t)p * GL_VIS_DIM;
            for (int o = 0; o < GL_VIS_DIM; o++) {
                const float *w0 = v->patch_w0 + (size_t)o * 588u;
                const float *w1 = v->patch_w1 ? (v->patch_w1 + (size_t)o * 588u) : NULL;
                float s = 0.0f;
                if (w1 && !is_video) {
                    for (int k = 0; k < 588; k++) s += (w0[k] + w1[k]) * xp[k];
                } else {
                    for (int k = 0; k < 588; k++) s += w0[k] * xp[k];
                }
                yp[o] = s;
            }
        }
    } else {
        float *p_in1 = (float *)malloc((size_t)n_patches * 588u * sizeof(float));
        for (int gy = 0; gy < npy; gy++) {
            for (int gx = 0; gx < npx; gx++) {
                float *dst = p_in1 + (size_t)(gy * npx + gx) * 588u;
                for (int c = 0; c < 3; c++)
                    for (int py = 0; py < 14; py++)
                        for (int px = 0; px < 14; px++)
                            dst[c * 196 + py * 14 + px] = rgb1[((gy * 14 + py) * tw + (gx * 14 + px)) * 3 + c];
            }
        }
        for (int p = 0; p < n_patches; p++) {
            const float *xp0 = p_in0 + (size_t)p * 588u;
            const float *xp1 = p_in1 + (size_t)p * 588u;
            float *yp = h_cur + (size_t)p * GL_VIS_DIM;
            for (int o = 0; o < GL_VIS_DIM; o++) {
                const float *w0 = v->patch_w0 + (size_t)o * 588u;
                const float *w1 = v->patch_w1 + (size_t)o * 588u;
                float s = 0.0f;
                for (int k = 0; k < 588; k++) s += w0[k] * xp0[k] + w1[k] * xp1[k];
                yp[o] = s;
            }
        }
        free(p_in1);
    }
    free(rgb0); free(rgb1); free(p_in0);

    /* 2. Add `use_ij_pos_encoding = true` bilinear-resampled `32x32` learned position embedding (zero-padded out-of-bounds) */
    for (int gy = 0; gy < npy; gy++) {
        float hg = ((float)gy + 0.5f) * ((float)GL_VIS_POS_SIDE / (float)npy) - 0.5f;
        int h0 = (int)floorf(hg), h1 = h0 + 1;
        float wh1 = hg - (float)h0, wh0 = 1.0f - wh1;
        for (int gx = 0; gx < npx; gx++) {
            float wg = ((float)gx + 0.5f) * ((float)GL_VIS_POS_SIDE / (float)npx) - 0.5f;
            int w0 = (int)floorf(wg), w1 = w0 + 1;
            float ww1 = wg - (float)w0, ww0 = 1.0f - ww1;
            float *yp = h_cur + (size_t)(gy * npx + gx) * GL_VIS_DIM;
            int hs[2] = { h0, h1 }, ws[2] = { w0, w1 };
            float hws[2] = { wh0, wh1 }, wws[2] = { ww0, ww1 };
            for (int a = 0; a < 2; a++) {
                if (hs[a] < 0 || hs[a] >= GL_VIS_POS_SIDE) continue;
                for (int b = 0; b < 2; b++) {
                    if (ws[b] < 0 || ws[b] >= GL_VIS_POS_SIDE) continue;
                    float wt = hws[a] * wws[b];
                    const float *pe = v->pos_emb + (size_t)(hs[a] * GL_VIS_POS_SIDE + ws[b]) * GL_VIS_DIM;
                    for (int d = 0; d < GL_VIS_DIM; d++) yp[d] += wt * pe[d];
                }
            }
        }
    }

    /* 3. Group patches into `32x32` windows + `pre_ln` */
    int *pos_x   = (int *)malloc((size_t)n_patches * sizeof(int));
    int *pos_y   = (int *)malloc((size_t)n_patches * sizeof(int));
    int *win_id  = (int *)malloc((size_t)n_patches * sizeof(int));
    int *sp_perm = (int *)malloc((size_t)n_patches * sizeof(int));
    float *x_win = (float *)malloc((size_t)n_patches * GL_VIS_DIM * sizeof(float));
    int n_wx = (npx + 31) / 32, n_wy = (npy + 31) / 32;
    int cur_i = 0;
    for (int wy = 0; wy < n_wy; wy++) {
        for (int wx = 0; wx < n_wx; wx++) {
            int wid = wy * n_wx + wx;
            for (int ly = 0; ly < 32; ly++) {
                int gy = wy * 32 + ly;
                if (gy >= npy) continue;
                for (int lx = 0; lx < 32; lx++) {
                    int gx = wx * 32 + lx;
                    if (gx >= npx) continue;
                    int orig = gy * npx + gx;
                    sp_perm[cur_i] = orig;
                    pos_x[cur_i]   = gx + 1;
                    pos_y[cur_i]   = gy + 1;
                    win_id[cur_i]  = wid;
                    memcpy(x_win + (size_t)cur_i * GL_VIS_DIM, h_cur + (size_t)orig * GL_VIS_DIM, GL_VIS_DIM * sizeof(float));
                    cur_i++;
                }
            }
        }
    }
    gl_vis_layernorm(x_win, x_win, v->pre_ln_w, v->pre_ln_b, n_patches, GL_VIS_DIM, 1e-5f);

    /* 4. 50-layer ViT-G/14 Transformer */
    float *ln_buf  = (float *)malloc((size_t)n_patches * GL_VIS_DIM * sizeof(float));
    float *q_buf   = (float *)malloc((size_t)n_patches * GL_VIS_DIM * sizeof(float));
    float *k_buf   = (float *)malloc((size_t)n_patches * GL_VIS_DIM * sizeof(float));
    float *v_buf   = (float *)malloc((size_t)n_patches * GL_VIS_DIM * sizeof(float));
    float *att_buf = (float *)malloc((size_t)n_patches * GL_VIS_DIM * sizeof(float));
    float *ffn_buf = (float *)malloc((size_t)n_patches * GL_VIS_FFN * sizeof(float));
    float *scores  = (float *)malloc((size_t)n_patches * sizeof(float));
    const float q_scale = 1.0f / sqrtf((float)GL_VIS_HDIM);

    for (int il = 0; il < GL_VIS_LAYERS; il++) {
        const GlVisLayer *L = &v->layers[il];
#if defined(GL_HAS_COAX_CONFIG)
        int is_global = (gl_vision_layer_kind(il, GL_VIS_LAYERS, 4) == 1) ? 1 : 0;
#else
        int is_global = (il == GL_VIS_LAYERS - 1 || ((il + 1) % 4) == 0) ? 1 : 0;
#endif
        gl_vis_layernorm(ln_buf, x_win, L->ln1_w, L->ln1_b, n_patches, GL_VIS_DIM, 1e-5f);
        gl_vis_linear_run(&L->q_w, L->q_b, n_patches, ln_buf, q_buf, w_stage, gemm_fn, backend_ctx);
        gl_vis_linear_run(&L->k_w, L->k_b, n_patches, ln_buf, k_buf, w_stage, gemm_fn, backend_ctx);
        gl_vis_linear_run(&L->v_w, L->v_b, n_patches, ln_buf, v_buf, w_stage, gemm_fn, backend_ctx);
        gl_vis_rope_2d(q_buf, n_patches, pos_x, pos_y, 10000.0f);
        gl_vis_rope_2d(k_buf, n_patches, pos_x, pos_y, 10000.0f);

        memset(att_buf, 0, (size_t)n_patches * GL_VIS_DIM * sizeof(float));
        int s0 = 0;
        while (s0 < n_patches) {
            int s1 = n_patches;
            if (!is_global) {
                s1 = s0 + 1;
                while (s1 < n_patches && win_id[s1] == win_id[s0]) s1++;
            }
            for (int h = 0; h < GL_VIS_HEADS; h++) {
                for (int qi = s0; qi < s1; qi++) {
                    const float *qv = q_buf + ((size_t)qi * GL_VIS_HEADS + (size_t)h) * GL_VIS_HDIM;
                    float mx = -1e30f;
                    for (int ki = s0; ki < s1; ki++) {
                        const float *kv = k_buf + ((size_t)ki * GL_VIS_HEADS + (size_t)h) * GL_VIS_HDIM;
                        float dot = 0.0f;
                        for (int d = 0; d < GL_VIS_HDIM; d++) dot += qv[d] * kv[d];
                        float sc = dot * q_scale;
                        scores[ki] = sc;
                        if (sc > mx) mx = sc;
                    }
                    float lsum = 0.0f;
                    for (int ki = s0; ki < s1; ki++) {
                        float w = expf(scores[ki] - mx);
                        scores[ki] = w;
                        lsum += w;
                    }
                    float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
                    float *ov = att_buf + ((size_t)qi * GL_VIS_HEADS + (size_t)h) * GL_VIS_HDIM;
                    for (int ki = s0; ki < s1; ki++) {
                        float pw = scores[ki] * inv_l;
                        const float *vv = v_buf + ((size_t)ki * GL_VIS_HEADS + (size_t)h) * GL_VIS_HDIM;
                        for (int d = 0; d < GL_VIS_HDIM; d++) ov[d] += pw * vv[d];
                    }
                }
            }
            s0 = s1;
        }
        gl_vis_linear_run(&L->out_w, L->out_b, n_patches, att_buf, ln_buf, w_stage, gemm_fn, backend_ctx);
        for (int i = 0; i < n_patches * GL_VIS_DIM; i++) x_win[i] += ln_buf[i];

        gl_vis_layernorm(ln_buf, x_win, L->ln2_w, L->ln2_b, n_patches, GL_VIS_DIM, 1e-5f);
        gl_vis_linear_run(&L->fc1_w, L->fc1_b, n_patches, ln_buf, ffn_buf, w_stage, gemm_fn, backend_ctx);
        for (int i = 0; i < n_patches * GL_VIS_FFN; i++) ffn_buf[i] = gl_vis_gelu_erf(ffn_buf[i]);
        gl_vis_linear_run(&L->fc2_w, L->fc2_b, n_patches, ffn_buf, ln_buf, w_stage, gemm_fn, backend_ctx);
        for (int i = 0; i < n_patches * GL_VIS_DIM; i++) x_win[i] += ln_buf[i];
    }

    /* 5. `post_ln` + inverse window permutation back to raster order */
    gl_vis_layernorm(x_win, x_win, v->post_ln_w, v->post_ln_b, n_patches, GL_VIS_DIM, 1e-5f);
    for (int i = 0; i < n_patches; i++) {
        memcpy(h_cur + (size_t)sp_perm[i] * GL_VIS_DIM, x_win + (size_t)i * GL_VIS_DIM, GL_VIS_DIM * sizeof(float));
    }
    free(pos_x); free(pos_y); free(win_id); free(sp_perm);
    free(x_win); free(ln_buf); free(q_buf); free(k_buf); free(v_buf); free(att_buf); free(ffn_buf); free(scores);

    /* 6. Optional `2x2` video spatial average pool + channel-outer `2x2` pixel-shuffle -> `[n_out, 6144]` */
    float *pooled = h_cur;
    if (pf > 1) {
        pooled = (float *)calloc((size_t)n_pooled * GL_VIS_DIM, sizeof(float));
        for (int py = 0; py < pooled_y; py++) {
            for (int px = 0; px < pooled_x; px++) {
                float *dst = pooled + (size_t)(py * pooled_x + px) * GL_VIS_DIM;
                for (int dy = 0; dy < pf; dy++) {
                    for (int dx = 0; dx < pf; dx++) {
                        const float *src = h_cur + (size_t)((py * pf + dy) * npx + (px * pf + dx)) * GL_VIS_DIM;
                        for (int c = 0; c < GL_VIS_DIM; c++) dst[c] += 0.25f * src[c];
                    }
                }
            }
        }
    }

    float *shuf = (float *)malloc((size_t)n_out * (GL_VIS_DIM * 4) * sizeof(float));
    for (int oy = 0; oy < out_y; oy++) {
        for (int ox = 0; ox < out_x; ox++) {
            float *dst = shuf + (size_t)(oy * out_x + ox) * (GL_VIS_DIM * 4);
            const float *s00 = pooled + (size_t)((oy * 2 + 0) * pooled_x + (ox * 2 + 0)) * GL_VIS_DIM;
            const float *s01 = pooled + (size_t)((oy * 2 + 0) * pooled_x + (ox * 2 + 1)) * GL_VIS_DIM;
            const float *s10 = pooled + (size_t)((oy * 2 + 1) * pooled_x + (ox * 2 + 0)) * GL_VIS_DIM;
            const float *s11 = pooled + (size_t)((oy * 2 + 1) * pooled_x + (ox * 2 + 1)) * GL_VIS_DIM;
            /* Channel-outer pixel-shuffle: `out[o, c * 4 + s]` */
            for (int c = 0; c < GL_VIS_DIM; c++) {
                dst[c * 4 + 0] = s00[c];
                dst[c * 4 + 1] = s01[c];
                dst[c * 4 + 2] = s10[c];
                dst[c * 4 + 3] = s11[c];
            }
        }
    }
    if (pooled != h_cur) free(pooled);
    free(h_cur);

    /* 7. 3-Layer Adapter (`mm.0 -> gelu_erf -> mm.1 -> gelu_erf -> mm.2`) + Unweighted `perception_emb_norm` */
    float *ad0 = (float *)malloc((size_t)n_out * GL_VIS_ADAPT_H * sizeof(float));
    float *ad1 = (float *)malloc((size_t)n_out * GL_VIS_ADAPT_H * sizeof(float));
    float *proj = (float *)malloc((size_t)n_out * GL_VIS_PROJ_DIM * sizeof(float));
    gl_vis_linear_run(&v->mm0_w, NULL, n_out, shuf, ad0, w_stage, gemm_fn, backend_ctx);
    for (int i = 0; i < n_out * GL_VIS_ADAPT_H; i++) ad0[i] = gl_vis_gelu_erf(ad0[i]);
    gl_vis_linear_run(&v->mm1_w, NULL, n_out, ad0, ad1, w_stage, gemm_fn, backend_ctx);
    for (int i = 0; i < n_out * GL_VIS_ADAPT_H; i++) ad1[i] = gl_vis_gelu_erf(ad1[i]);
    gl_vis_linear_run(&v->mm2_w, NULL, n_out, ad1, proj, w_stage, gemm_fn, backend_ctx);

    for (int o = 0; o < n_out; o++) {
        float *row = proj + (size_t)o * GL_VIS_PROJ_DIM;
        double ss = 0.0;
        for (int c = 0; c < GL_VIS_PROJ_DIM; c++) ss += (double)row[c] * (double)row[c];
        float inv = 1.0f / sqrtf((float)(ss / (double)GL_VIS_PROJ_DIM) + 1e-5f);
        for (int c = 0; c < GL_VIS_PROJ_DIM; c++) row[c] *= inv;
    }

    free(shuf); free(ad0); free(ad1); free(w_stage);
    *out_embeds = proj;
    *out_n_tokens = n_out;
    return 0;
}

/* Pure in-memory YUV4MPEG2 (`YUV4MPEG2 W... H... F...` 4:2:0 / 4:4:4) + MJPEG stream video decoder (seccomp-safe). */
static int gl_vis_decode_video_uri(const char *uri, size_t uri_len,
                                   PsImageRGB **out_frames, int *out_n_frames, double *out_fps,
                                   char *err, size_t err_cap) {
    *out_frames = NULL;
    *out_n_frames = 0;
    *out_fps = 2.0;
    const char *comma = (const char *)memchr(uri, ',', uri_len);
    if (!comma || strncmp(uri, "data:", 5) != 0) {
        if (err) snprintf(err, err_cap, "video_url must be a base64 data: URI");
        return -1;
    }
    uint8_t *raw = NULL;
    size_t raw_len = 0;
    if (ps_base64_decode(comma + 1, uri_len - (size_t)((comma + 1) - uri), &raw, &raw_len) != 0 || !raw || raw_len < 16) {
        free(raw);
        if (err) snprintf(err, err_cap, "failed decoding base64 video payload");
        return -1;
    }

    if (raw_len >= 10 && memcmp(raw, "YUV4MPEG2 ", 10) == 0) {
        const uint8_t *nl = (const uint8_t *)memchr(raw, '\n', raw_len);
        if (!nl) { free(raw); return -1; }
        int w = 0, h = 0, fn = 2, fd = 1, c444 = 0;
        const char *hp = (const char *)raw + 10;
        while (hp < (const char *)nl) {
            while (hp < (const char *)nl && *hp == ' ') hp++;
            if (hp >= (const char *)nl) break;
            if (*hp == 'W') w = atoi(hp + 1);
            else if (*hp == 'H') h = atoi(hp + 1);
            else if (*hp == 'F') { sscanf(hp + 1, "%d:%d", &fn, &fd); }
            else if (*hp == 'C' && strncmp(hp + 1, "444", 3) == 0) c444 = 1;
            while (hp < (const char *)nl && *hp != ' ') hp++;
        }
        if (w <= 0 || h <= 0 || w > 4096 || h > 4096) { free(raw); return -1; }
        if (fd > 0 && fn > 0) *out_fps = (double)fn / (double)fd;
        size_t y_sz = (size_t)w * (size_t)h;
        size_t uv_sz = c444 ? y_sz : ((size_t)((w + 1) / 2) * (size_t)((h + 1) / 2));
        size_t f_bytes = y_sz + 2 * uv_sz;
        PsImageRGB *frames = NULL;
        int nf = 0, cap = 0;
        const uint8_t *p = nl + 1, *end = raw + raw_len;
        while (p + 6 <= end && nf < 128) {
            if (memcmp(p, "FRAME", 5) != 0) break;
            const uint8_t *fnl = (const uint8_t *)memchr(p, '\n', (size_t)(end - p));
            if (!fnl || (size_t)(end - (fnl + 1)) < f_bytes) break;
            p = fnl + 1;
            const uint8_t *Y = p, *U = p + y_sz, *V = p + y_sz + uv_sz;
            uint8_t *rgb = (uint8_t *)malloc(y_sz * 3u);
            if (!rgb) break;
            int uvw = c444 ? w : (w + 1) / 2;
            for (int y = 0; y < h; y++) {
                for (int x = 0; x < w; x++) {
                    int yv = (int)Y[y * w + x];
                    int uv_i = c444 ? (y * w + x) : ((y / 2) * uvw + (x / 2));
                    int u = (int)U[uv_i] - 128;
                    int vv = (int)V[uv_i] - 128;
                    int r = yv + ((359 * vv) >> 8);
                    int g = yv - ((88 * u + 183 * vv) >> 8);
                    int b = yv + ((454 * u) >> 8);
                    rgb[(y * w + x) * 3 + 0] = (uint8_t)(r < 0 ? 0 : (r > 255 ? 255 : r));
                    rgb[(y * w + x) * 3 + 1] = (uint8_t)(g < 0 ? 0 : (g > 255 ? 255 : g));
                    rgb[(y * w + x) * 3 + 2] = (uint8_t)(b < 0 ? 0 : (b > 255 ? 255 : b));
                }
            }
            if (nf == cap) {
                cap = cap ? cap * 2 : 16;
                frames = (PsImageRGB *)realloc(frames, (size_t)cap * sizeof(PsImageRGB));
            }
            frames[nf++] = (PsImageRGB){ rgb, w, h };
            p += f_bytes;
        }
        free(raw);
        if (nf == 0) { free(frames); return -1; }
        *out_frames = frames;
        *out_n_frames = nf;
        return 0;
    }

    /* Concatenated MJPEG / AVI-MJPEG stream (`FF D8 ... FF D9` frames) */
    PsImageRGB *frames = NULL;
    int nf = 0, cap = 0;
    size_t i = 0;
    while (i + 4 <= raw_len && nf < 128) {
        if (raw[i] == 0xFF && raw[i + 1] == 0xD8 && raw[i + 2] == 0xFF) {
            size_t j = i + 2;
            int found_eoi = 0;
            while (j + 1 < raw_len) {
                if (raw[j] == 0xFF && raw[j + 1] == 0xD9) { j += 2; found_eoi = 1; break; }
                j++;
            }
            if (!found_eoi) break;
            PsImageRGB img = { NULL, 0, 0 };
            if (ps_image_decode_bytes_rgb(raw + i, j - i, 4096, &img, NULL, 0) == 0 && img.rgb) {
                if (nf == cap) {
                    cap = cap ? cap * 2 : 16;
                    frames = (PsImageRGB *)realloc(frames, (size_t)cap * sizeof(PsImageRGB));
                }
                frames[nf++] = img;
            }
            i = j;
        } else {
            i++;
        }
    }
    free(raw);
    if (nf == 0) {
        free(frames);
        if (err) snprintf(err, err_cap, "unsupported video format in data: URI (use YUV4MPEG2 or MJPEG)");
        return -1;
    }
    *out_frames = frames;
    *out_n_frames = nf;
    return 0;
}

#endif /* PSIONIC_GLIMMER_VISION_H */
