/* Firm reason: 5 (pure-C11 unit, ABI parity, sanitizer, and real-mmproj test for
   psionic/platform/qwen4-vision.{h,c}: verifies exact C <-> Coax #authority ABI
   parity across smart_resize / 3D M-RoPE / Layer-1 PLE stand-in hashing, Darwin
   ImageIO & pure-C PNG/JPEG/PPM/BMP/base64 decoders, Pillow 22-bit bicubic
   resizing, synthetic GGUF v3 ViT + qwen3vl_merger image/video Metal & CPU double
   reference parity, and real mmproj-Qwen4-35B-A3B-BF16.gguf >0.9999 cosine parity
   plus <150 ms 512x512 encoding latency). */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#else
#define _DEFAULT_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "qwen4-vision.h"

#ifdef QWEN4_LINK_COAX_VISION
#include "qwen4-vision-coax.h"
#endif

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            return 1;                                                             \
        }                                                                         \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                     \
    do {                                                                          \
        double _va = (double)(a), _vb = (double)(b);                              \
        if (!isfinite(_va) || fabs(_va - _vb) > (tol)) {                          \
            fprintf(stderr, "FAIL %s:%d: %.8f != %.8f (tol=%.8f)\n",              \
                    __FILE__, __LINE__, _va, _vb, (double)(tol));                 \
            return 1;                                                             \
        }                                                                         \
    } while (0)

static double test_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static double cosine_similarity_f32(const float *a, const float *b, size_t n, double *out_max_abs) {
    double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < n; i++) {
        double va = (double)a[i], vb = (double)b[i];
        if (!isfinite(va) || !isfinite(vb)) return -1.0;
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        double d = fabs(va - vb);
        if (d > max_abs) max_abs = d;
    }
    if (out_max_abs) *out_max_abs = max_abs;
    if (na <= 0.0 || nb <= 0.0) return -1.0;
    return dot / (sqrt(na) * sqrt(nb));
}

/* ==========================================================================
   1. C <-> Coax #authority ABI Parity (smart_resize, 3D M-RoPE, Layer-1 PLE)
   ========================================================================== */

static int test_authority_abi_and_math_parity(void) {
    CHECK(strcmp(qwen4_vision_code_name(QWEN4_VISION_OK), "ok") == 0);
    CHECK(strcmp(qwen4_vision_code_name(QWEN4_VISION_BAD_MMPROJ), "bad_mmproj") == 0);
    CHECK(strcmp(qwen4_vision_code_name((Qwen4VisionCode)999), "unknown") == 0);

    /* Smart-resize across ties, upscale, downscale, video odd-frame padding, and refusals. */
    typedef struct {
        int64_t h, w, nf, ps, tp, sm, min_px, max_px;
    } ResizeCase;
    const ResizeCase cases[] = {
        { 512,  512, 1, 16, 2, 2, QWEN4_VIS_IMAGE_MIN_PIXELS, QWEN4_VIS_IMAGE_MAX_PIXELS },
        { 320,  256, 1, 16, 2, 2, QWEN4_VIS_IMAGE_MIN_PIXELS, QWEN4_VIS_IMAGE_MAX_PIXELS },
        { 300,  210, 1, 16, 2, 2, QWEN4_VIS_IMAGE_MIN_PIXELS, QWEN4_VIS_IMAGE_MAX_PIXELS },
        {  48,   80, 1, 16, 2, 2, 1024,                       QWEN4_VIS_IMAGE_MAX_PIXELS },
        { 112,  144, 1, 16, 2, 2, 1024,                       QWEN4_VIS_IMAGE_MAX_PIXELS },
        {  64,   64, 1, 16, 2, 2, QWEN4_VIS_IMAGE_MIN_PIXELS, QWEN4_VIS_IMAGE_MAX_PIXELS },
        { 1024, 1024, 1, 16, 2, 2, 65536,                     262144                     },
        {  20,   40, 2, 16, 2, 2, 1024,                       QWEN4_VIS_VIDEO_MAX_PIXELS },
        {  64,   64, 5, 16, 2, 2, QWEN4_VIS_VIDEO_MIN_PIXELS, QWEN4_VIS_VIDEO_MAX_PIXELS },
        {  10, 2001, 1, 16, 2, 2, 1024,                       QWEN4_VIS_IMAGE_MAX_PIXELS },
        {   0,  512, 1, 16, 2, 2, 65536,                      16777216                   },
        { 512,  512, 1,  0, 2, 2, 65536,                      16777216                   },
        { 512,  512, 1, 16, 2, 2, 512,                        16777216                   },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        Qwen4VisionGrid cg;
        int crc = qwen4_vision_smart_resize(cases[i].h, cases[i].w, cases[i].nf,
                                            cases[i].ps, cases[i].tp, cases[i].sm,
                                            cases[i].min_px, cases[i].max_px, &cg);
#ifdef QWEN4_LINK_COAX_VISION
        coax_t_Q4VisionResizeSpec cs = {
            cases[i].h, cases[i].w, cases[i].nf,
            cases[i].ps, cases[i].tp, cases[i].sm,
            cases[i].min_px, cases[i].max_px
        };
        coax_t_Q4VisionGrid ag = q4_vision_smart_resize(cs);
        CHECK(crc == (int)ag.status);
        if (crc == QWEN4_VISION_OK) {
            CHECK(cg.resized_height == ag.resized_height);
            CHECK(cg.resized_width  == ag.resized_width);
            CHECK(cg.padded_frames  == ag.padded_frames);
            CHECK(cg.grid_t         == ag.grid_t);
            CHECK(cg.grid_h         == ag.grid_h);
            CHECK(cg.grid_w         == ag.grid_w);
            CHECK(cg.merged_h       == ag.merged_h);
            CHECK(cg.merged_w       == ag.merged_w);
            CHECK(cg.n_patches      == ag.n_patches);
            CHECK(cg.n_vis_tokens   == ag.n_vis_tokens);
        }
#else
        if (i == 0) CHECK(crc == QWEN4_VISION_OK && cg.n_vis_tokens == 256);
#endif
    }

#ifdef QWEN4_LINK_COAX_VISION
    coax_t_Q4VisionHparams vhp = q4_vision_hparams_35b_a3b();
    CHECK(q4_vision_admit_mmproj(vhp, 2048) == COAX_Q4VisionStatus_ok);
    CHECK(q4_vision_admit_mmproj(vhp, 4096) == COAX_Q4VisionStatus_bad_mmproj);
#endif

    /* Interleaved M-RoPE axis assignment [11, 11, 10, 0]. */
    const int64_t sec[4] = { 11, 11, 10, 0 };
    for (int64_t s = -2; s <= 34; s++) {
        int c_ax = qwen4_vision_imrope_axis(s, sec);
#ifdef QWEN4_LINK_COAX_VISION
        coax_a4_s64 a_sec = { { 11, 11, 10, 0 } };
        int64_t a_ax = q4_vision_imrope_axis(s, a_sec);
        CHECK((int64_t)c_ax == a_ax);
#endif
        if (s >= 0 && s < 30) CHECK(c_ax == (int)(s % 3));
        else if (s == 30) CHECK(c_ax == 0);
        else if (s == 31) CHECK(c_ax == 1);
        else CHECK(c_ax == -1);
    }

    /* 3D M-RoPE position planner across text + image (1x2x3) + text + video (2x2x2) + text. */
    int32_t toks[25] = {
        100, 101,
        QWEN4_VISION_START_TOKEN,
        QWEN4_IMAGE_PAD_TOKEN, QWEN4_IMAGE_PAD_TOKEN, QWEN4_IMAGE_PAD_TOKEN,
        QWEN4_IMAGE_PAD_TOKEN, QWEN4_IMAGE_PAD_TOKEN, QWEN4_IMAGE_PAD_TOKEN,
        QWEN4_VISION_END_TOKEN,
        102,
        QWEN4_VISION_START_TOKEN,
        QWEN4_VIDEO_PAD_TOKEN, QWEN4_VIDEO_PAD_TOKEN, QWEN4_VIDEO_PAD_TOKEN, QWEN4_VIDEO_PAD_TOKEN,
        QWEN4_VIDEO_PAD_TOKEN, QWEN4_VIDEO_PAD_TOKEN, QWEN4_VIDEO_PAD_TOKEN, QWEN4_VIDEO_PAD_TOKEN,
        QWEN4_VISION_END_TOKEN,
        103, 104, 105, 106
    };
    const Qwen4VisionSpan spans[2] = {
        { 1, 2, 3, 0 },
        { 2, 2, 2, 1 }
    };
    int32_t pt_c[25], ph_c[25], pw_c[25];
    Qwen4MropePlan plan_c;
    int mrc = qwen4_vision_mrope_positions(toks, 25, spans, 2, 10, pt_c, ph_c, pw_c, &plan_c);
    CHECK(mrc == QWEN4_VISION_OK);
    CHECK(plan_c.n_tokens == 25 && plan_c.n_visual_spans == 2 && plan_c.n_visual_tokens == 14);
    /* Start=10: [10,11], vstart=12, image base=13 + max(1,2,3)=3 -> vend=16, 102=17,
       vstart=18, video base=19 + max(2,2,2)=2 -> vend=21, [22,23,24,25] -> next_pos=26. */
    CHECK(plan_c.next_pos == 26 && plan_c.position_delta == (26 - 35));

#ifdef QWEN4_LINK_COAX_VISION
    int32_t pt_a[25], ph_a[25], pw_a[25];
    coax_t_Q4VisionSpan a_spans[2] = {
        { 1, 2, 3, 0 },
        { 2, 2, 2, 1 }
    };
    coax_v_s32 v_toks = { toks, 25 };
    coax_v_t_Q4VisionSpan v_spans = { a_spans, 2 };
    coax_v_s32 v_pt = { pt_a, 25 }, v_ph = { ph_a, 25 }, v_pw = { pw_a, 25 };
    coax_t_Q4MropePlan plan_a = q4_vision_mrope_positions(v_toks, v_spans, 10, v_pt, v_ph, v_pw);
    CHECK((int)plan_a.status == mrc);
    CHECK(plan_a.next_pos == plan_c.next_pos && plan_a.position_delta == plan_c.position_delta);
    for (int i = 0; i < 25; i++) {
        CHECK(pt_c[i] == pt_a[i] && ph_c[i] == ph_a[i] && pw_c[i] == pw_a[i]);
    }
#endif

    /* Atomic refusal leaves caller buffers untouched. */
    pt_c[0] = 777;
    int32_t bad_toks[3] = { QWEN4_VISION_START_TOKEN, QWEN4_IMAGE_PAD_TOKEN, 99 };
    const Qwen4VisionSpan bad_span[1] = { { 1, 1, 1, 0 } };
    CHECK(qwen4_vision_mrope_positions(bad_toks, 3, bad_span, 1, 0, pt_c, ph_c, pw_c, &plan_c) ==
          QWEN4_VISION_BAD_TOKEN_STREAM);
    CHECK(pt_c[0] == 777);

    /* Layer-1 (`blk.1`) 20B PLE stand-in token stream preparation + n-gram hash verification. */
    Qwen4GGUF mock_g;
    memset(&mock_g, 0, sizeof mock_g);
    Qwen4GGUFHParams *hp = &mock_g.hp;
    hp->n_vocab = 248320;
    hp->n_ple = 1;
    hp->ple_layer = 1;
    hp->ple_ngram_size = 3;
    hp->ple_heads_per_ngram = 8;
    hp->ple_n_heads = 16;
    hp->ple_conv_kernel = 2;
    hp->ple_head_dim = 64;
    hp->ple_eos_token_id = 248044;
    hp->ple_image_token_id = QWEN4_IMAGE_PAD_TOKEN;
    hp->ple_embd_token = QWEN4_IMAGE_PAD_TOKEN;
    hp->ple_layer_multipliers[0] = 31ULL;
    hp->ple_layer_multipliers[1] = 131ULL;
    hp->ple_layer_multipliers[2] = 1313ULL;
    for (int h = 0; h < 16; h++) {
        hp->ple_head_offsets[h] = (uint32_t)h * 1024u;
        hp->ple_head_vocab_sizes[h] = 1021u;
    }

    CHECK(qwen4_vision_is_visual_pad(QWEN4_IMAGE_PAD_TOKEN) == 1);
    CHECK(qwen4_vision_is_visual_pad(QWEN4_VIDEO_PAD_TOKEN) == 1);
    CHECK(qwen4_vision_is_visual_pad(QWEN4_VISION_START_TOKEN) == 0);
    CHECK(qwen4_vision_ple_standin_token(hp, 42, 0) == 42);
    CHECK(qwen4_vision_ple_standin_token(hp, 42, 1) == QWEN4_IMAGE_PAD_TOKEN);
    CHECK(qwen4_vision_ple_standin_token(hp, QWEN4_VIDEO_PAD_TOKEN, 0) == QWEN4_IMAGE_PAD_TOKEN);

    uint8_t is_embd_c[25];
    int32_t ple_toks_c[25];
    CHECK(qwen4_vision_prepare_ple_stream(hp, toks, 25, is_embd_c, ple_toks_c) == QWEN4_VISION_OK);
#ifdef QWEN4_LINK_COAX_VISION
    coax_t_Qwen4Hparams chp;
    memset(&chp, 0, sizeof chp);
    chp.n_vocab = 248320;
    chp.n_ple = 1;
    chp.ple_eos_token_id = 248044;
    chp.ple_image_token_id = QWEN4_IMAGE_PAD_TOKEN;
    uint8_t is_embd_a[25];
    int32_t ple_toks_a[25];
    coax_v_u8 v_embd = { is_embd_a, 25 };
    coax_v_s32 v_ple = { ple_toks_a, 25 };
    CHECK(q4_vision_prepare_ple_stream(chp, v_toks, v_embd, v_ple) == COAX_Q4VisionStatus_ok);
    for (int i = 0; i < 25; i++) {
        CHECK(is_embd_c[i] == is_embd_a[i] && ple_toks_c[i] == ple_toks_a[i]);
    }
#endif

    int32_t prev_toks[25 * 2];
    for (int i = 0; i < 25; i++) {
        for (int k = 0; k < 2; k++) {
            int src_i = i - 2 + k;
            prev_toks[i * 2 + k] = (src_i >= 0) ? ple_toks_c[src_i] : -1;
        }
    }
    int32_t rows_from_pad[25 * 16];
    int32_t rows_from_embd_flag[25 * 16];
    CHECK(qwen4_ple_hash_ngram_rows(&mock_g, ple_toks_c, NULL, 25, prev_toks, rows_from_pad) == 0);
    CHECK(qwen4_ple_hash_ngram_rows(&mock_g, toks, is_embd_c, 25, prev_toks, rows_from_embd_flag) == 0);
    CHECK(memcmp(rows_from_pad, rows_from_embd_flag, sizeof rows_from_pad) == 0);
    return 0;
}

/* ==========================================================================
   2. Image Decoders (PNG, JPEG, PPM, BMP, Base64 Data URLs) & Bicubic Resize
   ========================================================================== */

static const uint8_t k_png_16x16[92] = {
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x10, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x91, 0x68,
    0x36, 0x00, 0x00, 0x00, 0x23, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x64, 0x60, 0x60, 0xe0,
    0x67, 0xe0, 0x20, 0x1e, 0xb1, 0x30, 0x08, 0x72, 0x30, 0x30, 0x90, 0x80, 0x58, 0x46, 0x35, 0x30,
    0x8c, 0x86, 0x12, 0xc3, 0x10, 0x49, 0x1a, 0x00, 0xa2, 0x19, 0x0a, 0x16, 0xb7, 0xe0, 0xc1, 0x86,
    0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82
};

static const char *const k_png_16x16_data_url =
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAAI0lEQVR4nGNkYGDgZ+AgHrEwCHIwMJCAWEY1MIyGEsMQSRoAohkKFrfgwYYAAAAASUVORK5CYII=";

static const uint8_t k_jpeg_16x16[651] = {
    0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01,
    0x00, 0x01, 0x00, 0x00, 0xff, 0xdb, 0x00, 0x43, 0x00, 0x03, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03,
    0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x04, 0x06, 0x04, 0x04, 0x04, 0x04, 0x04, 0x08, 0x06,
    0x06, 0x05, 0x06, 0x09, 0x08, 0x0a, 0x0a, 0x09, 0x08, 0x09, 0x09, 0x0a, 0x0c, 0x0f, 0x0c, 0x0a,
    0x0b, 0x0e, 0x0b, 0x09, 0x09, 0x0d, 0x11, 0x0d, 0x0e, 0x0f, 0x10, 0x10, 0x11, 0x10, 0x0a, 0x0c,
    0x12, 0x13, 0x12, 0x10, 0x13, 0x0f, 0x10, 0x10, 0x10, 0xff, 0xdb, 0x00, 0x43, 0x01, 0x03, 0x03,
    0x03, 0x04, 0x03, 0x04, 0x08, 0x04, 0x04, 0x08, 0x10, 0x0b, 0x09, 0x0b, 0x10, 0x10, 0x10, 0x10,
    0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10,
    0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10,
    0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0xff, 0xc0,
    0x00, 0x11, 0x08, 0x00, 0x10, 0x00, 0x10, 0x03, 0x01, 0x11, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11,
    0x01, 0xff, 0xc4, 0x00, 0x1f, 0x00, 0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09,
    0x0a, 0x0b, 0xff, 0xc4, 0x00, 0xb5, 0x10, 0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03, 0x05,
    0x05, 0x04, 0x04, 0x00, 0x00, 0x01, 0x7d, 0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21,
    0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23,
    0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17,
    0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a,
    0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a,
    0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a,
    0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99,
    0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7,
    0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5,
    0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1,
    0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa, 0xff, 0xc4, 0x00, 0x1f, 0x01, 0x00, 0x03,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
    0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0xff, 0xc4, 0x00, 0xb5, 0x11, 0x00,
    0x02, 0x01, 0x02, 0x04, 0x04, 0x03, 0x04, 0x07, 0x05, 0x04, 0x04, 0x00, 0x01, 0x02, 0x77, 0x00,
    0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71, 0x13,
    0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0, 0x15,
    0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26, 0x27,
    0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88,
    0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6,
    0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4,
    0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9,
    0xfa, 0xff, 0xda, 0x00, 0x0c, 0x03, 0x01, 0x00, 0x02, 0x11, 0x03, 0x11, 0x00, 0x3f, 0x00, 0xf3,
    0xca, 0xf6, 0xcf, 0xeb, 0x83, 0xe7, 0xfa, 0xfd, 0x20, 0xfe, 0x2a, 0x3f, 0x5e, 0xeb, 0xf8, 0xa4,
    0xfa, 0x23, 0xe7, 0xfa, 0xfd, 0x20, 0xfe, 0x2a, 0x3f, 0xff, 0xd9
};

static int test_image_decoders_and_bicubic_resizer(void) {
    char err[256];

    /* 1. PNG decode: platform decoder AND pure-C DEFLATE + filter decoder must match bit-for-bit! */
    Qwen4ImageRGB png_plat, png_c;
    CHECK(qwen4_vision_decode_image_bytes(k_png_16x16, sizeof k_png_16x16, &png_plat, err, sizeof err) == QWEN4_VISION_OK);
    CHECK(qwen4_vision_decode_image_bytes_ex(k_png_16x16, sizeof k_png_16x16, 1, 1024, &png_c, err, sizeof err) == QWEN4_VISION_OK);
    CHECK(png_plat.width == 16 && png_plat.height == 16);
    CHECK(png_c.width == 16 && png_c.height == 16);
    CHECK(memcmp(png_plat.rgb, png_c.rgb, 16u * 16u * 3u) == 0);
    for (int y = 0; y < 16; y++) {
        for (int x = 0; x < 16; x++) {
            const uint8_t *p = png_c.rgb + (size_t)(y * 16 + x) * 3u;
            CHECK(p[0] == (uint8_t)((x * 15) & 255));
            CHECK(p[1] == (uint8_t)((y * 17) & 255));
            CHECK(p[2] == (uint8_t)(((x + y) * 8) & 255));
        }
    }

    /* 2. Base64 data URL decode + qwen4_vision_load_image(data_url) + local file load! */
    uint8_t *raw_b64 = NULL;
    size_t raw_b64_len = 0;
    char mime[64];
    CHECK(qwen4_vision_decode_base64_data_url(k_png_16x16_data_url, &raw_b64, &raw_b64_len,
                                              mime, sizeof mime, err, sizeof err) == QWEN4_VISION_OK);
    CHECK(strcmp(mime, "image/png") == 0 && raw_b64_len == sizeof k_png_16x16);
    CHECK(memcmp(raw_b64, k_png_16x16, sizeof k_png_16x16) == 0);
    free(raw_b64);

    Qwen4ImageRGB png_url;
    CHECK(qwen4_vision_load_image(k_png_16x16_data_url, &png_url, err, sizeof err) == QWEN4_VISION_OK);
    CHECK(memcmp(png_url.rgb, png_c.rgb, 16u * 16u * 3u) == 0);
    qwen4_image_free(&png_url);

    char tmp_path[] = "/tmp/qwen4_vis_test_XXXXXX";
    int fd = mkstemp(tmp_path);
    CHECK(fd >= 0);
    CHECK(write(fd, k_png_16x16, sizeof k_png_16x16) == (ssize_t)(sizeof k_png_16x16));
    close(fd);
    Qwen4ImageRGB png_file;
    CHECK(qwen4_vision_load_image(tmp_path, &png_file, err, sizeof err) == QWEN4_VISION_OK);
    unlink(tmp_path);
    CHECK(memcmp(png_file.rgb, png_c.rgb, 16u * 16u * 3u) == 0);
    qwen4_image_free(&png_file);
    qwen4_image_free(&png_plat);
    qwen4_image_free(&png_c);

    /* 3. Baseline JPEG decode: platform decoder AND pure-C IDCT/Huffman decoder! */
    Qwen4ImageRGB jpg_plat, jpg_c;
    CHECK(qwen4_vision_decode_image_bytes(k_jpeg_16x16, sizeof k_jpeg_16x16, &jpg_plat, err, sizeof err) == QWEN4_VISION_OK);
    CHECK(qwen4_vision_decode_image_bytes_ex(k_jpeg_16x16, sizeof k_jpeg_16x16, 1, 1024, &jpg_c, err, sizeof err) == QWEN4_VISION_OK);
    CHECK(jpg_plat.width == 16 && jpg_plat.height == 16);
    CHECK(jpg_c.width == 16 && jpg_c.height == 16);
    /* Top-left (2,2) was encoded as ~(200, 50, 120); bottom-right (13,13) as ~(40, 210, 120). */
    const uint8_t *tl = jpg_c.rgb + (2 * 16 + 2) * 3;
    const uint8_t *br = jpg_c.rgb + (13 * 16 + 13) * 3;
    CHECK(abs((int)tl[0] - 200) <= 6 && abs((int)tl[1] - 50) <= 6 && abs((int)tl[2] - 120) <= 6);
    CHECK(abs((int)br[0] - 40) <= 6 && abs((int)br[1] - 210) <= 6 && abs((int)br[2] - 120) <= 6);
    for (size_t i = 0; i < 16u * 16u * 3u; i++) {
        CHECK(abs((int)jpg_plat.rgb[i] - (int)jpg_c.rgb[i]) <= 3);
    }
    qwen4_image_free(&jpg_plat);
    qwen4_image_free(&jpg_c);

    /* 4. PPM (P6 binary + P3 ASCII) and BMP (24-bit bottom-up). */
    const uint8_t ppm_p6[] = {
        'P', '6', '\n', '2', ' ', '2', '\n', '2', '5', '5', '\n',
        10, 20, 30,  40, 50, 60,
        70, 80, 90, 100, 110, 120
    };
    Qwen4ImageRGB ppm_img;
    CHECK(qwen4_vision_decode_image_bytes_ex(ppm_p6, sizeof ppm_p6, 1, 1024, &ppm_img, err, sizeof err) == QWEN4_VISION_OK);
    CHECK(ppm_img.width == 2 && ppm_img.height == 2 && ppm_img.rgb[0] == 10 && ppm_img.rgb[11] == 120);
    qwen4_image_free(&ppm_img);

    const char *ppm_p3 = "P3\n# comment line\n2 1\n255\n255 128 0  12 34 56\n";
    CHECK(qwen4_vision_decode_image_bytes_ex((const uint8_t *)ppm_p3, strlen(ppm_p3), 1, 1024, &ppm_img, err, sizeof err) == QWEN4_VISION_OK);
    CHECK(ppm_img.width == 2 && ppm_img.height == 1 && ppm_img.rgb[0] == 255 && ppm_img.rgb[5] == 56);
    qwen4_image_free(&ppm_img);

    uint8_t bmp_2x2[70];
    memset(bmp_2x2, 0, sizeof bmp_2x2);
    bmp_2x2[0] = 'B'; bmp_2x2[1] = 'M';
    bmp_2x2[2] = 70;  /* file size */
    bmp_2x2[10] = 54; /* pixel offset */
    bmp_2x2[14] = 40; /* BITMAPINFOHEADER */
    bmp_2x2[18] = 2;  /* width = 2 */
    bmp_2x2[22] = 2;  /* height = 2 (bottom-up) */
    bmp_2x2[26] = 1;  /* planes */
    bmp_2x2[28] = 24; /* 24-bit BGR */
    /* Row 1 (bottom row y=1): BGR=(3,2,1), (6,5,4) + 2 pad bytes */
    bmp_2x2[54] = 3; bmp_2x2[55] = 2; bmp_2x2[56] = 1;
    bmp_2x2[57] = 6; bmp_2x2[58] = 5; bmp_2x2[59] = 4;
    /* Row 0 (top row y=0): BGR=(9,8,7), (12,11,10) + 2 pad bytes */
    bmp_2x2[62] = 9;  bmp_2x2[63] = 8;  bmp_2x2[64] = 7;
    bmp_2x2[65] = 12; bmp_2x2[66] = 11; bmp_2x2[67] = 10;
    Qwen4ImageRGB bmp_img;
    CHECK(qwen4_vision_decode_image_bytes_ex(bmp_2x2, sizeof bmp_2x2, 1, 1024, &bmp_img, err, sizeof err) == QWEN4_VISION_OK);
    CHECK(bmp_img.width == 2 && bmp_img.height == 2);
    CHECK(bmp_img.rgb[0] == 7 && bmp_img.rgb[1] == 8 && bmp_img.rgb[2] == 9);
    CHECK(bmp_img.rgb[9] == 4 && bmp_img.rgb[10] == 5 && bmp_img.rgb[11] == 6);
    qwen4_image_free(&bmp_img);

    /* 5. Safety & corruption refusals. */
    CHECK(qwen4_vision_decode_image_bytes_ex(k_png_16x16, sizeof k_png_16x16, 1, 8, &png_c, err, sizeof err) ==
          QWEN4_VISION_LIMIT_EXCEEDED);
    const uint8_t garbage[16] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    CHECK(qwen4_vision_decode_image_bytes_ex(garbage, sizeof garbage, 1, 1024, &png_c, err, sizeof err) ==
          QWEN4_VISION_BAD_IMAGE);
    CHECK(qwen4_vision_decode_base64_data_url("http://example.com/x.png", &raw_b64, &raw_b64_len,
                                              mime, sizeof mime, err, sizeof err) == QWEN4_VISION_BAD_BASE64);
    CHECK(qwen4_vision_decode_base64_data_url("data:image/png;base64,@@@", &raw_b64, &raw_b64_len,
                                              mime, sizeof mime, err, sizeof err) == QWEN4_VISION_BAD_BASE64);

    /* 6. Pillow-exact 22-bit fixed-point bicubic resizer & RGB normalizer. */
    uint8_t solid_in[12 * 10 * 3];
    for (size_t i = 0; i < 12u * 10u; i++) {
        solid_in[i * 3 + 0] = 64;
        solid_in[i * 3 + 1] = 128;
        solid_in[i * 3 + 2] = 240;
    }
    uint8_t solid_out[32 * 32 * 3];
    CHECK(qwen4_vision_resize_bicubic_rgb(solid_in, 12, 10, 32, 32, solid_out) == QWEN4_VISION_OK);
    for (size_t i = 0; i < 32u * 32u; i++) {
        CHECK(solid_out[i * 3 + 0] == 64 && solid_out[i * 3 + 1] == 128 && solid_out[i * 3 + 2] == 240);
    }
    CHECK(qwen4_vision_resize_bicubic_rgb(solid_in, 0, 10, 32, 32, solid_out) == QWEN4_VISION_BAD_DIMS);

    const uint8_t norm_rgb[6] = { 0, 255, 128, 255, 0, 64 };
    const float mean[3] = { 0.5f, 0.5f, 0.5f };
    const float std_v[3] = { 0.5f, 0.5f, 0.5f };
    float chw[6];
    qwen4_vision_normalize_planar_f32(norm_rgb, 2, 1, mean, std_v, chw);
    CHECK_NEAR(chw[0], -1.0f, 1e-6);
    CHECK_NEAR(chw[1],  1.0f, 1e-6);
    CHECK_NEAR(chw[2],  1.0f, 1e-6);
    CHECK_NEAR(chw[3], -1.0f, 1e-6);
    CHECK_NEAR(chw[4], (128.0f / 255.0f - 0.5f) / 0.5f, 1e-6);
    CHECK_NEAR(chw[5], ( 64.0f / 255.0f - 0.5f) / 0.5f, 1e-6);
    return 0;
}

/* ==========================================================================
   3. Synthetic GGUF v3 `qwen3vl_merger` ViT + Merger Reference Parity
   ========================================================================== */

typedef struct {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
} ByteBuf;

static void bb_init(ByteBuf *b) {
    b->cap = 65536;
    b->len = 0;
    b->buf = (uint8_t *)calloc(b->cap, 1);
}

static void bb_free(ByteBuf *b) {
    free(b->buf);
    b->buf = NULL;
    b->len = b->cap = 0;
}

static void bb_bytes(ByteBuf *b, const void *src, size_t n) {
    if (b->len + n > b->cap) {
        size_t ncap = b->cap ? b->cap : 4096;
        while (ncap < b->len + n) ncap *= 2;
        b->buf = (uint8_t *)realloc(b->buf, ncap);
        memset(b->buf + b->cap, 0, ncap - b->cap);
        b->cap = ncap;
    }
    if (src) memcpy(b->buf + b->len, src, n);
    else memset(b->buf + b->len, 0, n);
    b->len += n;
}

static void bb_u8(ByteBuf *b, uint8_t v) { bb_bytes(b, &v, 1); }

static void bb_u16(ByteBuf *b, uint16_t v) {
    uint8_t a[2] = { (uint8_t)(v & 0xffu), (uint8_t)((v >> 8) & 0xffu) };
    bb_bytes(b, a, 2);
}

static void bb_u32(ByteBuf *b, uint32_t v) {
    uint8_t a[4] = {
        (uint8_t)(v & 0xffu), (uint8_t)((v >> 8) & 0xffu),
        (uint8_t)((v >> 16) & 0xffu), (uint8_t)((v >> 24) & 0xffu)
    };
    bb_bytes(b, a, 4);
}

static void bb_u64(ByteBuf *b, uint64_t v) {
    bb_u32(b, (uint32_t)(v & 0xffffffffULL));
    bb_u32(b, (uint32_t)(v >> 32));
}

static void bb_f32(ByteBuf *b, float v) {
    uint32_t u = 0;
    memcpy(&u, &v, 4);
    bb_u32(b, u);
}

static void bb_str(ByteBuf *b, const char *s) {
    uint64_t l = (uint64_t)strlen(s);
    bb_u64(b, l);
    bb_bytes(b, s, (size_t)l);
}

static void kv_str(ByteBuf *b, const char *k, const char *v) {
    bb_str(b, k); bb_u32(b, 8u); bb_str(b, v);
}

static void kv_u32(ByteBuf *b, const char *k, uint32_t v) {
    bb_str(b, k); bb_u32(b, 4u); bb_u32(b, v);
}

static void kv_f32(ByteBuf *b, const char *k, float v) {
    bb_str(b, k); bb_u32(b, 6u); bb_f32(b, v);
}

static void kv_bool(ByteBuf *b, const char *k, int v) {
    bb_str(b, k); bb_u32(b, 7u); bb_u8(b, v ? 1u : 0u);
}

static void kv_arr_f32(ByteBuf *b, const char *k, const float *vals, size_t n) {
    bb_str(b, k); bb_u32(b, 9u); bb_u32(b, 6u); bb_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) bb_f32(b, vals[i]);
}

static void kv_arr_bool(ByteBuf *b, const char *k, const uint8_t *vals, size_t n) {
    bb_str(b, k); bb_u32(b, 9u); bb_u32(b, 7u); bb_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) bb_u8(b, vals[i]);
}

static uint16_t f32_to_bf16_trunc(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}

static float bf16_to_f32_exact(uint16_t bf) {
    uint32_t u = ((uint32_t)bf) << 16;
    float f = 0.0f;
    memcpy(&f, &u, 4);
    return f;
}

typedef struct {
    char     name[64];
    int      n_dims;
    uint64_t dims[4];
    uint32_t ggml_type; /* 0 = F32, 30 = BF16 */
    size_t   nelems;
    float   *vals;
    uint64_t rel_off;
} SynthTensor;

static void add_synth_tensor(SynthTensor *list, int *cnt, const char *name,
                             int n_dims, uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3,
                             uint32_t ggml_type, int seed) {
    SynthTensor *t = &list[(*cnt)++];
    memset(t, 0, sizeof *t);
    snprintf(t->name, sizeof t->name, "%s", name);
    t->n_dims = n_dims;
    t->dims[0] = d0; t->dims[1] = d1; t->dims[2] = d2; t->dims[3] = d3;
    t->ggml_type = ggml_type;
    size_t n = 1;
    for (int i = 0; i < n_dims; i++) n *= (size_t)t->dims[i];
    t->nelems = n;
    t->vals = (float *)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        float v = 0.08f * sinf((float)(seed * 37 + (int)i * 13) * 0.17f) +
                  0.04f * cosf((float)(seed * 11 + (int)i * 7) * 0.29f);
        if (strstr(name, "ln") && strstr(name, "weight")) v = 0.85f + 0.25f * sinf((float)(seed + (int)i));
        if (ggml_type == QWEN4_GGML_BF16) v = bf16_to_f32_exact(f32_to_bf16_trunc(v));
        t->vals[i] = v;
    }
}

/* Independent double-precision reference forward pass for synthetic ViT + qwen3vl_merger. */
static void ref_qwen3vl_forward_f64(const Qwen4VisionEncoder *enc,
                                    const float *f0,
                                    const float *f1,
                                    int width,
                                    int height,
                                    float *out) {
    int d = (int)enc->hp.embedding_length;
    int ff = (int)enc->hp.feed_forward_length;
    int nh = (int)enc->hp.head_count;
    int hd = (int)enc->head_dim;
    int ps = (int)enc->hp.patch_size;
    int nl = (int)enc->hp.block_count;
    int pd = (int)enc->hp.projection_dim;
    int side = (int)enc->pos_grid_side;
    int gw = width / ps, gh = height / ps;
    int n_pos = gw * gh, n_merged = n_pos / 4;
    int patch_in = 3 * ps * ps;
    int dm = 4 * d;
    double eps = (double)enc->hp.ln_eps;

    double *hid = (double *)calloc((size_t)n_pos * (size_t)d, sizeof(double));
    int *py_arr = (int *)calloc((size_t)n_pos, sizeof(int));
    int *px_arr = (int *)calloc((size_t)n_pos, sizeof(int));

    float sf_x = (float)(gw - 1) / (float)(side - 1);
    float sf_y = (float)(gh - 1) / (float)(side - 1);

    int ptr = 0;
    for (int ty = 0; ty < gh / 2; ty++) {
        for (int tx = 0; tx < gw / 2; tx++) {
            for (int dy = 0; dy < 2; dy++) {
                for (int dx = 0; dx < 2; dx++) {
                    int py = 2 * ty + dy, px = 2 * tx + dx;
                    py_arr[ptr] = py;
                    px_arr[ptr] = px;
                    float patch0[3 * 16 * 16], patch1[3 * 16 * 16];
                    int k = 0;
                    for (int ic = 0; ic < 3; ic++) {
                        for (int ky = 0; ky < ps; ky++) {
                            for (int kx = 0; kx < ps; kx++) {
                                size_t idx = ((size_t)ic * (size_t)height + (size_t)(py * ps + ky)) * (size_t)width +
                                             (size_t)(px * ps + kx);
                                patch0[k] = f0[idx];
                                patch1[k] = f1[idx];
                                k++;
                            }
                        }
                    }
                    float fy = (float)py / sf_y, fx = (float)px / sf_x;
                    int y0 = (int)floorf(fy), x0 = (int)floorf(fx);
                    int y1 = y0 + 1 < side ? y0 + 1 : side - 1;
                    int x1 = x0 + 1 < side ? x0 + 1 : side - 1;
                    double wy = (double)(fy - (float)y0), wx = (double)(fx - (float)x0);
                    for (int c = 0; c < d; c++) {
                        double sum = (double)enc->patch_b[c];
                        for (int j = 0; j < patch_in; j++) {
                            sum += (double)patch0[j] * (double)enc->patch_w0[(size_t)c * (size_t)patch_in + (size_t)j] +
                                   (double)patch1[j] * (double)enc->patch_w1[(size_t)c * (size_t)patch_in + (size_t)j];
                        }
                        double pe = (1.0 - wx) * (1.0 - wy) * enc->pos_embd[(y0 * side + x0) * d + c] +
                                    wx * (1.0 - wy)         * enc->pos_embd[(y0 * side + x1) * d + c] +
                                    (1.0 - wx) * wy         * enc->pos_embd[(y1 * side + x0) * d + c] +
                                    wx * wy                 * enc->pos_embd[(y1 * side + x1) * d + c];
                        hid[ptr * d + c] = sum + pe;
                    }
                    ptr++;
                }
            }
        }
    }

    double *ln = (double *)calloc((size_t)n_pos * (size_t)d, sizeof(double));
    double *qkv = (double *)calloc((size_t)n_pos * (size_t)(3 * d), sizeof(double));
    double *attn_cat = (double *)calloc((size_t)n_pos * (size_t)d, sizeof(double));
    double *ff_mid = (double *)calloc((size_t)n_pos * (size_t)ff, sizeof(double));

    for (int il = 0; il < nl; il++) {
        const Qwen4VisionLayerF32 *L = &enc->layers[il];
        for (int p = 0; p < n_pos; p++) {
            double m = 0.0, v = 0.0;
            for (int c = 0; c < d; c++) m += hid[p * d + c];
            m /= (double)d;
            for (int c = 0; c < d; c++) { double df = hid[p * d + c] - m; v += df * df; }
            double inv = 1.0 / sqrt(v / (double)d + eps);
            for (int c = 0; c < d; c++) ln[p * d + c] = (hid[p * d + c] - m) * inv * L->ln1_w[c] + L->ln1_b[c];
            for (int o = 0; o < 3 * d; o++) {
                double s = L->qkv_b[o];
                for (int c = 0; c < d; c++) s += ln[p * d + c] * L->qkv_w[o * d + c];
                qkv[p * 3 * d + o] = s;
            }
            /* Apply 2D axial Vision RoPE in-place on Q and K */
            int half = hd / 2, quart = hd / 4;
            for (int h = 0; h < nh; h++) {
                double *qh = qkv + p * 3 * d + h * hd;
                double *kh = qkv + p * 3 * d + d + h * hd;
                for (int i = 0; i < half; i++) {
                    double coord = (i < quart) ? (double)py_arr[p] : (double)px_arr[p];
                    int ii = (i < quart) ? i : (i - quart);
                    double th = coord * pow(10000.0, -2.0 * (double)ii / (double)half);
                    double cs = cos(th), sn = sin(th);
                    double q0 = qh[i], q1 = qh[i + half];
                    double k0 = kh[i], k1 = kh[i + half];
                    qh[i] = q0 * cs - q1 * sn; qh[i + half] = q0 * sn + q1 * cs;
                    kh[i] = k0 * cs - k1 * sn; kh[i + half] = k0 * sn + k1 * cs;
                }
            }
        }
        double scale = 1.0 / sqrt((double)hd);
        for (int h = 0; h < nh; h++) {
            for (int p = 0; p < n_pos; p++) {
                double scores[64];
                double hi = -1e30;
                for (int q = 0; q < n_pos; q++) {
                    double dot = 0.0;
                    for (int i = 0; i < hd; i++) {
                        dot += qkv[p * 3 * d + h * hd + i] * qkv[q * 3 * d + d + h * hd + i];
                    }
                    scores[q] = dot * scale;
                    if (scores[q] > hi) hi = scores[q];
                }
                double sm = 0.0;
                for (int q = 0; q < n_pos; q++) { scores[q] = exp(scores[q] - hi); sm += scores[q]; }
                for (int q = 0; q < n_pos; q++) scores[q] /= sm;
                for (int i = 0; i < hd; i++) {
                    double cv = 0.0;
                    for (int q = 0; q < n_pos; q++) cv += scores[q] * qkv[q * 3 * d + 2 * d + h * hd + i];
                    attn_cat[p * d + h * hd + i] = cv;
                }
            }
        }
        for (int p = 0; p < n_pos; p++) {
            for (int o = 0; o < d; o++) {
                double s = L->out_b[o];
                for (int c = 0; c < d; c++) s += attn_cat[p * d + c] * L->out_w[o * d + c];
                hid[p * d + o] += s;
            }
            double m = 0.0, v = 0.0;
            for (int c = 0; c < d; c++) m += hid[p * d + c];
            m /= (double)d;
            for (int c = 0; c < d; c++) { double df = hid[p * d + c] - m; v += df * df; }
            double inv = 1.0 / sqrt(v / (double)d + eps);
            for (int c = 0; c < d; c++) ln[p * d + c] = (hid[p * d + c] - m) * inv * L->ln2_w[c] + L->ln2_b[c];
            for (int o = 0; o < ff; o++) {
                double s = L->ffn_up_b[o];
                for (int c = 0; c < d; c++) s += ln[p * d + c] * L->ffn_up_w[o * d + c];
                ff_mid[p * ff + o] = 0.5 * s * (1.0 + tanh(0.7978845608028654 * s * (1.0 + 0.044715 * s * s)));
            }
            for (int o = 0; o < d; o++) {
                double s = L->ffn_down_b[o];
                for (int c = 0; c < ff; c++) s += ff_mid[p * ff + c] * L->ffn_down_w[o * ff + c];
                hid[p * d + o] += s;
            }
        }
    }

    for (int p = 0; p < n_pos; p++) {
        double m = 0.0, v = 0.0;
        for (int c = 0; c < d; c++) m += hid[p * d + c];
        m /= (double)d;
        for (int c = 0; c < d; c++) { double df = hid[p * d + c] - m; v += df * df; }
        double inv = 1.0 / sqrt(v / (double)d + eps);
        for (int c = 0; c < d; c++) ln[p * d + c] = (hid[p * d + c] - m) * inv * enc->post_ln_w[c] + enc->post_ln_b[c];
    }
    for (int mg = 0; mg < n_merged; mg++) {
        const double *in4 = ln + (size_t)mg * (size_t)dm;
        double mid[256];
        for (int o = 0; o < dm; o++) {
            double s = enc->mm_0_b[o];
            for (int c = 0; c < dm; c++) s += in4[c] * enc->mm_0_w[o * dm + c];
            mid[o] = 0.5 * s * (1.0 + tanh(0.7978845608028654 * s * (1.0 + 0.044715 * s * s)));
        }
        for (int o = 0; o < pd; o++) {
            double s = enc->mm_2_b[o];
            for (int c = 0; c < dm; c++) s += mid[c] * enc->mm_2_w[o * dm + c];
            out[mg * pd + o] = (float)s;
        }
    }

    free(hid); free(py_arr); free(px_arr);
    free(ln); free(qkv); free(attn_cat); free(ff_mid);
}

static int test_synthetic_mmproj_vit_and_merger(void) {
    /* Synthetic 2-layer qwen3vl_merger GGUF v3 with BF16 weights + F32 biases:
       d=16, n_head=2 (head_dim=8), ff=32, pd=12, patch_size=4, merge=2, pos_embd=16 (4x4). */
    const uint32_t d = 16, nh = 2, ff = 32, pd = 12, ps = 4, nl = 2, pos_n = 16;
    SynthTensor tensors[64];
    int nt = 0;
    add_synth_tensor(tensors, &nt, "v.patch_embd.weight",   4, ps, ps, 3, d, QWEN4_GGML_F32, 1);
    add_synth_tensor(tensors, &nt, "v.patch_embd.weight.1", 4, ps, ps, 3, d, QWEN4_GGML_F32, 2);
    add_synth_tensor(tensors, &nt, "v.patch_embd.bias",     1, d, 1, 1, 1,   QWEN4_GGML_F32, 3);
    add_synth_tensor(tensors, &nt, "v.position_embd.weight",2, d, pos_n, 1, 1, QWEN4_GGML_F32, 4);
    add_synth_tensor(tensors, &nt, "v.post_ln.weight",      1, d, 1, 1, 1,   QWEN4_GGML_F32, 5);
    add_synth_tensor(tensors, &nt, "v.post_ln.bias",        1, d, 1, 1, 1,   QWEN4_GGML_F32, 6);
    add_synth_tensor(tensors, &nt, "mm.0.weight",           2, 4 * d, 4 * d, 1, 1, QWEN4_GGML_BF16, 7);
    add_synth_tensor(tensors, &nt, "mm.0.bias",             1, 4 * d, 1, 1, 1,     QWEN4_GGML_F32,  8);
    add_synth_tensor(tensors, &nt, "mm.2.weight",           2, 4 * d, pd, 1, 1,    QWEN4_GGML_BF16, 9);
    add_synth_tensor(tensors, &nt, "mm.2.bias",             1, pd, 1, 1, 1,        QWEN4_GGML_F32, 10);

    for (uint32_t il = 0; il < nl; il++) {
        char nm[64];
        int bs = 20 + (int)il * 20;
        snprintf(nm, sizeof nm, "v.blk.%u.ln1.weight", il);      add_synth_tensor(tensors, &nt, nm, 1, d, 1, 1, 1, QWEN4_GGML_F32, bs + 1);
        snprintf(nm, sizeof nm, "v.blk.%u.ln1.bias", il);        add_synth_tensor(tensors, &nt, nm, 1, d, 1, 1, 1, QWEN4_GGML_F32, bs + 2);
        snprintf(nm, sizeof nm, "v.blk.%u.attn_qkv.weight", il); add_synth_tensor(tensors, &nt, nm, 2, d, 3 * d, 1, 1, QWEN4_GGML_BF16, bs + 3);
        snprintf(nm, sizeof nm, "v.blk.%u.attn_qkv.bias", il);   add_synth_tensor(tensors, &nt, nm, 1, 3 * d, 1, 1, 1, QWEN4_GGML_F32,  bs + 4);
        snprintf(nm, sizeof nm, "v.blk.%u.attn_out.weight", il); add_synth_tensor(tensors, &nt, nm, 2, d, d, 1, 1, QWEN4_GGML_BF16, bs + 5);
        snprintf(nm, sizeof nm, "v.blk.%u.attn_out.bias", il);   add_synth_tensor(tensors, &nt, nm, 1, d, 1, 1, 1, QWEN4_GGML_F32,  bs + 6);
        snprintf(nm, sizeof nm, "v.blk.%u.ln2.weight", il);      add_synth_tensor(tensors, &nt, nm, 1, d, 1, 1, 1, QWEN4_GGML_F32, bs + 7);
        snprintf(nm, sizeof nm, "v.blk.%u.ln2.bias", il);        add_synth_tensor(tensors, &nt, nm, 1, d, 1, 1, 1, QWEN4_GGML_F32, bs + 8);
        snprintf(nm, sizeof nm, "v.blk.%u.ffn_up.weight", il);   add_synth_tensor(tensors, &nt, nm, 2, d, ff, 1, 1, QWEN4_GGML_BF16, bs + 9);
        snprintf(nm, sizeof nm, "v.blk.%u.ffn_up.bias", il);     add_synth_tensor(tensors, &nt, nm, 1, ff, 1, 1, 1, QWEN4_GGML_F32,  bs + 10);
        snprintf(nm, sizeof nm, "v.blk.%u.ffn_down.weight", il); add_synth_tensor(tensors, &nt, nm, 2, ff, d, 1, 1, QWEN4_GGML_BF16, bs + 11);
        snprintf(nm, sizeof nm, "v.blk.%u.ffn_down.bias", il);   add_synth_tensor(tensors, &nt, nm, 1, d, 1, 1, 1, QWEN4_GGML_F32,  bs + 12);
    }

    ByteBuf b;
    bb_init(&b);
    bb_bytes(&b, "GGUF", 4);
    bb_u32(&b, 3u);
    bb_u64(&b, (uint64_t)nt);
    bb_u64(&b, 16ULL);

    const float mean3[3] = { 0.5f, 0.5f, 0.5f };
    const float std3[3]  = { 0.5f, 0.5f, 0.5f };
    const uint8_t ds[2]  = { 0u, 0u };
    kv_str(&b, "general.architecture", "clip");
    kv_bool(&b, "clip.has_vision_encoder", 1);
    kv_bool(&b, "clip.use_gelu", 1);
    kv_str(&b, "clip.projector_type", "qwen3vl_merger");
    kv_u32(&b, "clip.vision.block_count", nl);
    kv_u32(&b, "clip.vision.embedding_length", d);
    kv_u32(&b, "clip.vision.attention.head_count", nh);
    kv_u32(&b, "clip.vision.feed_forward_length", ff);
    kv_u32(&b, "clip.vision.projection_dim", pd);
    kv_u32(&b, "clip.vision.image_size", 32u);
    kv_u32(&b, "clip.vision.patch_size", ps);
    kv_u32(&b, "clip.vision.spatial_merge_size", 2u);
    kv_f32(&b, "clip.vision.attention.layer_norm_epsilon", 1e-6f);
    kv_arr_f32(&b, "clip.vision.image_mean", mean3, 3);
    kv_arr_f32(&b, "clip.vision.image_std", std3, 3);
    kv_arr_bool(&b, "clip.vision.is_deepstack_layers", ds, 2);

    uint64_t rel = 0;
    for (int i = 0; i < nt; i++) {
        rel = (rel + 31ULL) & ~31ULL;
        tensors[i].rel_off = rel;
        size_t elem_sz = (tensors[i].ggml_type == QWEN4_GGML_BF16) ? 2u : 4u;
        rel += (uint64_t)(tensors[i].nelems * elem_sz);

        bb_str(&b, tensors[i].name);
        bb_u32(&b, (uint32_t)tensors[i].n_dims);
        for (int k = 0; k < tensors[i].n_dims; k++) bb_u64(&b, tensors[i].dims[k]);
        bb_u32(&b, tensors[i].ggml_type);
        bb_u64(&b, tensors[i].rel_off);
    }

    size_t data_base = (b.len + 31u) & ~(size_t)31u;
    bb_bytes(&b, NULL, data_base - b.len);
    for (int i = 0; i < nt; i++) {
        size_t want = data_base + (size_t)tensors[i].rel_off;
        if (want > b.len) bb_bytes(&b, NULL, want - b.len);
        if (tensors[i].ggml_type == QWEN4_GGML_BF16) {
            for (size_t e = 0; e < tensors[i].nelems; e++) {
                bb_u16(&b, f32_to_bf16_trunc(tensors[i].vals[e]));
            }
        } else {
            for (size_t e = 0; e < tensors[i].nelems; e++) {
                bb_f32(&b, tensors[i].vals[e]);
            }
        }
        free(tensors[i].vals);
    }

    char tmp_mm[] = "/tmp/qwen4_synth_mmproj_XXXXXX";
    int fd = mkstemp(tmp_mm);
    CHECK(fd >= 0);
    CHECK(write(fd, b.buf, b.len) == (ssize_t)b.len);
    close(fd);
    bb_free(&b);

    char err[256];
    /* Verify header_only=1 mmproj is refused cleanly by qwen4_vision_init. */
    Qwen4MMProj mm_hdr;
    CHECK(qwen4_mmproj_open(tmp_mm, 1, &mm_hdr, err, sizeof err) == QWEN4_ADMIT_OK);
    Qwen4VisionEncoder enc_bad;
    CHECK(qwen4_vision_init(&mm_hdr, &enc_bad, err, sizeof err) == QWEN4_VISION_BAD_MMPROJ);
    qwen4_mmproj_close(&mm_hdr);

    /* Open full synthetic mmproj on BOTH default (Metal MPS on macOS) and CPU! */
    Qwen4VisionEncoder enc_def, enc_cpu;
    CHECK(qwen4_vision_init_from_file(tmp_mm, &enc_def, err, sizeof err) == QWEN4_VISION_OK);
    setenv("QWEN4_VISION_FORCE_CPU", "1", 1);
    CHECK(qwen4_vision_init_from_file(tmp_mm, &enc_cpu, err, sizeof err) == QWEN4_VISION_OK);
    unsetenv("QWEN4_VISION_FORCE_CPU");
    unlink(tmp_mm);
    CHECK(enc_cpu.backend_ctx == NULL);

    /* Non-square 24x16 image (`grid_w=6, grid_h=4 -> n_pos=24, n_merged=6`), exercising
       align_corners=true pos_embed interpolation + 2D RoPE + 2x2 merger. */
    const int W = 24, H = 16;
    float f_img[3 * 16 * 24];
    for (size_t i = 0; i < 3u * 16u * 24u; i++) {
        f_img[i] = sinf((float)(i * 5 + 3) * 0.11f);
    }
    float out_def[6 * 12], out_cpu[6 * 12], out_ref[6 * 12];
    int64_t n_vis = 0;
    CHECK(qwen4_vision_encode_planar_f32(&enc_def, f_img, 1, W, H, out_def, &n_vis, err, sizeof err) == QWEN4_VISION_OK);
    CHECK(n_vis == 6);
    CHECK(qwen4_vision_encode_planar_f32(&enc_cpu, f_img, 1, W, H, out_cpu, &n_vis, err, sizeof err) == QWEN4_VISION_OK);
    CHECK(n_vis == 6);
    ref_qwen3vl_forward_f64(&enc_cpu, f_img, f_img, W, H, out_ref);

    double max_abs_dc = 0.0, max_abs_dr = 0.0, max_abs_cr = 0.0;
    CHECK(cosine_similarity_f32(out_def, out_cpu, 6 * 12, &max_abs_dc) > 0.999999 && max_abs_dc < 1e-5);
    CHECK(cosine_similarity_f32(out_def, out_ref, 6 * 12, &max_abs_dr) > 0.999999 && max_abs_dr < 1e-5);
    CHECK(cosine_similarity_f32(out_cpu, out_ref, 6 * 12, &max_abs_cr) > 0.999999 && max_abs_cr < 1e-5);

    /* 3-frame video (`n_frames=3 -> padded_frames=4 -> grid_t=2 -> n_vis=12`), exercising
       distinct frame0 != frame1 Conv3D temporal weights + odd-frame tail duplication! */
    float f_vid[3 * 3 * 16 * 24];
    for (size_t i = 0; i < 3u * 3u * 16u * 24u; i++) {
        f_vid[i] = cosf((float)(i * 7 + 1) * 0.09f);
    }
    float v_def[12 * 12], v_cpu[12 * 12], v_ref[12 * 12];
    CHECK(qwen4_vision_encode_planar_f32(&enc_def, f_vid, 3, W, H, v_def, &n_vis, err, sizeof err) == QWEN4_VISION_OK);
    CHECK(n_vis == 12);
    CHECK(qwen4_vision_encode_planar_f32(&enc_cpu, f_vid, 3, W, H, v_cpu, &n_vis, err, sizeof err) == QWEN4_VISION_OK);
    ref_qwen3vl_forward_f64(&enc_cpu, f_vid, f_vid + 3 * 16 * 24, W, H, v_ref);
    ref_qwen3vl_forward_f64(&enc_cpu, f_vid + 2 * 3 * 16 * 24, f_vid + 2 * 3 * 16 * 24, W, H, v_ref + 6 * 12);
    CHECK(cosine_similarity_f32(v_def, v_ref, 12 * 12, &max_abs_dr) > 0.999999 && max_abs_dr < 1e-5);
    CHECK(cosine_similarity_f32(v_cpu, v_ref, 12 * 12, &max_abs_cr) > 0.999999 && max_abs_cr < 1e-5);

    /* Unaligned planar frame dimensions refused. */
    CHECK(qwen4_vision_encode_planar_f32(&enc_def, f_img, 1, 20, 16, out_def, &n_vis, err, sizeof err) ==
          QWEN4_VISION_BAD_DIMS);

    qwen4_vision_free(&enc_def);
    qwen4_vision_free(&enc_cpu);
    return 0;
}

/* ==========================================================================
   4. Real `mmproj-Qwen4-35B-A3B-BF16.gguf` Parity (> 0.9999) & < 150 ms Gate
   ========================================================================== */

/* 64 strided reference samples (`out[::2560]` across `[80, 2048]`) computed
   independently by Python/NumPy from `mmproj-Qwen4-35B-A3B-BF16.gguf`. */
static const float k_real_320x256_stride2560_ref[64] = {
    0.0847799f, -0.0384324f, -0.0753368f, 0.1055707f, 0.0740569f, -0.0336191f, -0.0218296f, -0.0353892f,
    0.0527873f, -0.0476100f, -0.0172857f, -0.0100658f, 0.0353439f, 0.0000431f, -0.0564035f, -0.0067943f,
    0.0133887f, -0.0123983f, -0.0640737f, -0.0153989f, 0.0066277f, -0.0274156f, -0.0847031f, 0.0003136f,
    -0.0028739f, -0.0204493f, -0.0197679f, -0.0176906f, 0.0881953f, -0.0123156f, -0.0513267f, 0.0836825f,
    0.0520756f, 0.0254819f, -0.0074304f, -0.0044322f, 0.0103627f, 0.0584374f, 0.0063715f, 0.0098779f,
    0.0673188f, -0.0512173f, -0.0525438f, -0.0166134f, 0.0417950f, -0.0052975f, -0.0148532f, -0.0098403f,
    0.0016689f, -0.0001941f, -0.1014614f, 0.0424058f, 0.0945341f, -0.0143922f, -0.0062139f, 0.0920722f,
    0.0203913f, 0.0176100f, -0.0000554f, -0.0149610f, 0.0514752f, -0.0083125f, 0.0097226f, -0.0028158f
};

static int test_real_qwen4_mmproj(const char *mmproj_path) {
    char err[512];
    Qwen4VisionEncoder enc_gpu, enc_cpu;
    CHECK(qwen4_vision_init_from_file(mmproj_path, &enc_gpu, err, sizeof err) == QWEN4_VISION_OK);
    setenv("QWEN4_VISION_FORCE_CPU", "1", 1);
    CHECK(qwen4_vision_init_from_file(mmproj_path, &enc_cpu, err, sizeof err) == QWEN4_VISION_OK);
    unsetenv("QWEN4_VISION_FORCE_CPU");

    CHECK(enc_gpu.hp.block_count == 27 && enc_gpu.hp.embedding_length == 1152);
    CHECK(enc_gpu.hp.head_count == 16 && enc_gpu.head_dim == 72);
    CHECK(enc_gpu.hp.feed_forward_length == 4304 && enc_gpu.hp.projection_dim == 2048);
    CHECK(enc_gpu.hp.patch_size == 16 && enc_gpu.temporal_patch_size == 2 && enc_gpu.pos_grid_side == 48);

    const int w1 = 320, h1 = 256;
    uint8_t *rgb1 = (uint8_t *)malloc((size_t)w1 * (size_t)h1 * 3u);
    CHECK(rgb1 != NULL);
    for (int y = 0; y < h1; y++) {
        for (int x = 0; x < w1; x++) {
            size_t idx = ((size_t)y * (size_t)w1 + (size_t)x) * 3u;
            rgb1[idx + 0] = (uint8_t)((x * 7 + y * 13) & 255);
            rgb1[idx + 1] = (uint8_t)((x * 11 + y * 5 + 64) & 255);
            rgb1[idx + 2] = (uint8_t)(255 - ((x * 3 + y * 17) & 255));
        }
    }

    float *embd_gpu = NULL, *embd_cpu = NULL;
    Qwen4VisionGrid g1;
    CHECK(qwen4_vision_encode_rgb(&enc_gpu, rgb1, w1, h1, 0, 0, &embd_gpu, &g1, err, sizeof err) == QWEN4_VISION_OK);
    CHECK(qwen4_vision_encode_rgb(&enc_cpu, rgb1, w1, h1, 0, 0, &embd_cpu, &g1, err, sizeof err) == QWEN4_VISION_OK);
    CHECK(g1.grid_t == 1 && g1.grid_h == 16 && g1.grid_w == 20 && g1.n_vis_tokens == 80);

    double max_abs_gc = 0.0, max_abs_py = 0.0;
    double cos_gc = cosine_similarity_f32(embd_gpu, embd_cpu, 80u * 2048u, &max_abs_gc);
    float gpu_samp[64];
    for (int i = 0; i < 64; i++) gpu_samp[i] = embd_gpu[(size_t)i * 2560u];
    double cos_py = cosine_similarity_f32(gpu_samp, k_real_320x256_stride2560_ref, 64u, &max_abs_py);
    CHECK(cos_gc > 0.99999 && max_abs_gc < 1e-4);
    CHECK(cos_py > 0.99999 && max_abs_py < 1e-4);

    /* 512x512 latency gate (< 150 ms) */
    const int w2 = 512, h2 = 512;
    uint8_t *rgb2 = (uint8_t *)malloc((size_t)w2 * (size_t)h2 * 3u);
    CHECK(rgb2 != NULL);
    for (size_t i = 0; i < (size_t)w2 * (size_t)h2 * 3u; i++) rgb2[i] = (uint8_t)((i * 29u) & 255u);

    float *embd512 = NULL;
    Qwen4VisionGrid g512;
    CHECK(qwen4_vision_encode_rgb(&enc_gpu, rgb2, w2, h2, 0, 0, &embd512, &g512, err, sizeof err) == QWEN4_VISION_OK);
    CHECK(g512.n_vis_tokens == 256);
    free(embd512);

    double best_ms = 1e9;
    for (int it = 0; it < 3; it++) {
        double t0 = test_now_ms();
        CHECK(qwen4_vision_encode_rgb(&enc_gpu, rgb2, w2, h2, 0, 0, &embd512, &g512, err, sizeof err) == QWEN4_VISION_OK);
        double dt = test_now_ms() - t0;
        if (dt < best_ms) best_ms = dt;
        free(embd512);
    }
    printf("qwen4_vision real mmproj: gpu_vs_cpu_cos=%.10f, gpu_vs_numpy_cos=%.10f, 512x512_best=%.2f ms\n",
           cos_gc, cos_py, best_ms);
#ifdef __APPLE__
    CHECK(enc_gpu.backend_ctx != NULL && best_ms < 150.0);
#endif

    free(rgb1);
    free(rgb2);
    free(embd_gpu);
    free(embd_cpu);
    qwen4_vision_free(&enc_gpu);
    qwen4_vision_free(&enc_cpu);
    return 0;
}

int main(int argc, char **argv) {
    const char *real_mmproj = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--real-mmproj") == 0 && i + 1 < argc) {
            real_mmproj = argv[++i];
        }
    }

    if (test_authority_abi_and_math_parity() != 0) return 1;
    if (test_image_decoders_and_bicubic_resizer() != 0) return 1;
    if (test_synthetic_mmproj_vit_and_merger() != 0) return 1;
    if (real_mmproj && test_real_qwen4_mmproj(real_mmproj) != 0) return 1;

    printf("qwen4_vision_test: ALL CHECKS PASSED\n");
    return 0;
}
