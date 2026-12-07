/* Firm reason: 5 (pure-C11 POSIX mmap / Win32 safetensors & config.json reader for RadixArk/Qwen4-35B-A3B-Dflash2; config admission, ring indexing, supplement tracking, and acceptance logic live in #authority psionic/lib/qwen4/dflash.coax) */
#ifndef PSIONIC_QWEN4_DFLASH_H
#define PSIONIC_QWEN4_DFLASH_H

#include <stddef.h>
#include <stdint.h>
#include "qwen4-gguf.h"

#ifdef __cplusplus
extern "C" {
#endif

#define QWEN4_DFLASH_LAYERS        5
#define QWEN4_DFLASH_NUM_TAPS      5
#define QWEN4_DFLASH_HIDDEN        2048
#define QWEN4_DFLASH_INTERMEDIATE  6144
#define QWEN4_DFLASH_Q_HEADS       16
#define QWEN4_DFLASH_KV_HEADS      2
#define QWEN4_DFLASH_HEAD_DIM      128
#define QWEN4_DFLASH_KV_DIM        256
#define QWEN4_DFLASH_QKV_ROWS      2560
#define QWEN4_DFLASH_FC_COLS       10240
#define QWEN4_DFLASH_RING_CAP      2048
#define QWEN4_DFLASH_BLOCK_SIZE    8
#define QWEN4_DFLASH_DRAFT_SLOTS   7
#define QWEN4_DFLASH_CONV_PROJ     512
#define QWEN4_DFLASH_SEL_RANK      256
#define QWEN4_DFLASH_SEL_TOPK      16
#define QWEN4_DFLASH_MAX_SUPP      512
#define QWEN4_DFLASH_SWA_SPLITS    32
#define QWEN4_DFLASH_SWA_STRIDE    132

typedef struct {
    const uint16_t *input_layernorm;          /* [2048] BF16 */
    const uint16_t *post_attention_layernorm; /* [2048] BF16 */
    const uint16_t *q_norm;                   /* [128]  BF16 */
    const uint16_t *k_norm;                   /* [128]  BF16 */
    const uint16_t *q_proj;                   /* [2048, 2048] BF16 */
    const uint16_t *k_proj;                   /* [256,  2048] BF16 */
    const uint16_t *v_proj;                   /* [256,  2048] BF16 */
    const uint16_t *o_proj;                   /* [2048, 2048] BF16 */
    const uint16_t *attn_conv_base_kernel;    /* [2, 2, 2048] BF16 */
    const uint16_t *attn_conv_proj;           /* [512,  2048] BF16 */
    const uint16_t *mlp_conv_base_kernel;     /* [2, 2, 2048] BF16 */
    const uint16_t *mlp_conv_proj;            /* [512,  2048] BF16 */
    const uint16_t *gate_proj;                /* [6144, 2048] BF16 */
    const uint16_t *up_proj;                  /* [6144, 2048] BF16 */
    const uint16_t *down_proj;                /* [2048, 6144] BF16 */
} Qwen4DFlashLayerTensors;

typedef struct {
    int      loaded;
    char     dir_path[1024];
    uint8_t *mapped_base;
    size_t   mapped_bytes;
    int      used_mmap;

    /* Parsed & #authority-admitted hyperparameters */
    int      hidden_size;
    int      num_layers;
    int      intermediate_size;
    int      num_q_heads;
    int      num_kv_heads;
    int      head_dim;
    int      sliding_window;
    int      ring_capacity;
    int      block_size;
    int      mask_token_id;
    int      conv_kernel_size;
    int      conv_group_size;
    int      selector_rank;
    int      selector_top_k;
    int      is_causal;
    float    rms_norm_eps;
    double   rope_theta;
    int32_t  target_layer_ids[QWEN4_DFLASH_NUM_TAPS]; /* [19, 23, 27, 31, 35] */
    int32_t  tap_trunk_layers[QWEN4_DFLASH_NUM_TAPS]; /* [20, 24, 28, 32, 36] */

    /* Root & selector BF16 weight views into model.safetensors */
    const uint16_t         *fc_weight;           /* [2048, 10240] BF16 */
    const uint16_t         *hidden_norm_weight;  /* [2048] BF16 */
    const uint16_t         *norm_weight;         /* [2048] BF16 */
    const uint16_t         *sel_hidden_proj;     /* [256, 2048] BF16 */
    const uint16_t         *sel_pred_codebook;   /* [n_vocab, 256] BF16 */
    const uint16_t         *sel_succ_codebook;   /* [n_vocab, 256] BF16 */
    Qwen4DFlashLayerTensors layers[QWEN4_DFLASH_LAYERS];
} Qwen4DFlashCheckpoint;

/* Resolves `<dflash_dir>` if explicitly set, or `<dirname(gguf_path)>/dflash2` if `config.json`
   and `model.safetensors` exist there. Returns 1 if found and writes resolved dir to `out_dir`, else 0. */
int  qwen4_dflash_resolve_dir(const char *gguf_path, const char *dflash_dir, int no_dflash,
                              char *out_dir, size_t out_bytes);

/* Loads and validates `config.json` + all 81 BF16 tensors in `model.safetensors` via #authority `q4_dflash_admit_config`. */
int  qwen4_dflash_open(const char *dir_or_file, int trunk_layers, int vocab_size,
                       Qwen4DFlashCheckpoint *out, char *err, size_t err_bytes);

void qwen4_dflash_close(Qwen4DFlashCheckpoint *ck);

/* Precomputes 64 Dekker-split `(hi, lo)` f32 inverse-frequency pairs (`128` floats) for NeoX 1D RoPE (`theta = 1e7`). */
void qwen4_dflash_build_inv_freq(double rope_theta, float out_inv_freq_128[128]);

/* Quantizes a single `output.weight` row `[2048]` from host GGUF mmap into Q8S (`512` u32 qs + `64` u16 FP16 scales)
   for incremental `< 2 us` `DfSupplement` slot updates across all 20 GGML quantization types. */
void qwen4_dflash_quantize_output_row_q8s(const Qwen4Tensor *t_output, int row,
                                          uint32_t *out_qs_512, uint16_t *out_ds_64);

/* Dequantizes a single `tok_embd` row `[2048]` (e.g. `mask_token_id = 248077`) into BF16 `[2048]`. */
void qwen4_dflash_dequant_embd_row_bf16(const Qwen4Tensor *t_embd, int row,
                                        uint16_t *out_bf16_2048);

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_QWEN4_DFLASH_H */
