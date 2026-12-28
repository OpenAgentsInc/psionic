/* Firm reason: 5 (C/ObjC Metal 4 / 3.1 W8A8 compute bridge header for psionic-dragoon-serve). */
#ifndef PSIONIC_DRAGOON_METAL_HOST_H
#define PSIONIC_DRAGOON_METAL_HOST_H

#include <stddef.h>
#include <stdint.h>

typedef struct DgMetalEngine DgMetalEngine;
typedef struct DgMetalModel  DgMetalModel;

typedef struct {
    const float  *rms_a;     /* [1024] */
    const float  *rms_f;     /* [1024] */
    const float  *rms_q;     /* [64] */
    const float  *rms_k;     /* [64] */
    const float  *sc_q;      /* [1024] */
    const float  *sc_k;      /* [1024] */
    const float  *sc_v;      /* [1024] */
    const float  *sc_o;      /* [1024] */
    const float  *sc_g;      /* [1024] */
    const float  *sc_u;      /* [1024] */
    const float  *sc_d;      /* [2816] */
    const int8_t *wt_q;      /* [1024, 1024] */
    const int8_t *wt_k;      /* [256, 1024] */
    const int8_t *wt_v;      /* [256, 1024] */
    const int8_t *wt_o;      /* [1024, 1024] */
    const int8_t *wt_g;      /* [2816, 1024] */
    const int8_t *wt_u;      /* [2816, 1024] */
    const int8_t *wt_d_lo;   /* [1024, 1408] */
    const int8_t *wt_d_hi;   /* [1024, 1408] */
} DgMetalLayerDesc;

typedef struct {
    float         rms_eps;
    const float  *emb_scales;  /* [32768] */
    const int8_t *emb_codes;   /* [32768, 1024] */
    const float  *final_norm;  /* [1024] */
    DgMetalLayerDesc layers[24];
} DgMetalModelDesc;

DgMetalEngine *dg_metal_open(
    const float *cos_tab, /* [2048 * 32] */
    const float *sin_tab, /* [2048 * 32] */
    char *err,
    size_t errcap
);
void dg_metal_close(DgMetalEngine *eng);
int dg_metal_has_metal4(const DgMetalEngine *eng);
const char *dg_metal_device_name(const DgMetalEngine *eng);

DgMetalModel *dg_metal_model_upload(
    DgMetalEngine *eng,
    const DgMetalModelDesc *desc,
    char *err,
    size_t errcap
);
void dg_metal_model_free(DgMetalModel *mm);

/* Forward T tokens (1 <= T <= 64) at pos0. When want_next_tok != 0, syncs and returns greedy argmax token ID. */
int32_t dg_metal_forward_tile(
    DgMetalEngine *eng,
    const DgMetalModel *mm,
    const int32_t *toks,
    int T,
    int pos0,
    int ffn_width,
    int want_next_tok
);

/* Copy last computed 32,768 logits (valid after a call with want_next_tok != 0). */
int dg_metal_copy_last_logits(const DgMetalEngine *eng, float *out_logits32k);

#endif /* PSIONIC_DRAGOON_METAL_HOST_H */
