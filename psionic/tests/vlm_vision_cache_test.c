/* Firm reason: 5 (C11 verification suite for IE-15 VLM tile-hash screenshot prefix cache:
   Coax #authority <-> C HMAC-SHA256 parity, 10-step agent browser screenshot >=4x ViT speedup,
   bit-exact clean/dirty embedding parity, cross-tenant isolation, --zdr zeroing, and prefill override layout). */
#include "../platform/inkling-vision.h"
#include "vlm-vision-cache-coax.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fill_deterministic_weights(InkVisionEncoder *enc) {
    const InkVisionConfig *c = &enc->cfg;
    size_t d = (size_t)c->hidden_size;
    size_t ff = (size_t)c->intermediate_size;
    size_t pdim = (size_t)c->native_patch_size * (size_t)c->native_patch_size * 3u;
    size_t pgrid = (size_t)c->posemb_grid_size * (size_t)c->posemb_grid_size;
    size_t mdim = (size_t)c->adapter_merge_size * (size_t)c->adapter_merge_size * d;
    size_t proj_h = (size_t)c->projection_hidden_dim;
    size_t text_d = (size_t)c->text_hidden_size;

    uint32_t s = 0x13579BDFu;
    #define NEXT_F() ((s = s * 1664525u + 1013904223u), ((float)((int32_t)(s >> 16) - 32768) * (0.02f / 32768.0f)))

    for (size_t i = 0; i < d * pdim; i++) enc->patch_w[i] = NEXT_F();
    for (size_t i = 0; i < d; i++) enc->patch_b[i] = NEXT_F();
    for (size_t i = 0; i < pgrid * d; i++) enc->pos_embd[i] = NEXT_F();
    for (size_t i = 0; i < proj_h * mdim; i++) enc->proj_fc1_w[i] = NEXT_F();
    for (size_t i = 0; i < proj_h; i++) enc->proj_fc1_b[i] = NEXT_F();
    for (size_t i = 0; i < text_d * proj_h; i++) enc->proj_fc2_w[i] = NEXT_F();
    for (size_t i = 0; i < text_d; i++) enc->proj_fc2_b[i] = NEXT_F();
    for (int l = 0; l < c->num_hidden_layers; l++) {
        InkVisionLayer *L = &enc->layers[l];
        for (size_t i = 0; i < 3u * d * d; i++) L->qkv_w[i] = NEXT_F();
        for (size_t i = 0; i < 3u * d; i++) L->qkv_b[i] = NEXT_F();
        for (size_t i = 0; i < d * d; i++) L->out_w[i] = NEXT_F();
        for (size_t i = 0; i < ff * d; i++) L->fc1_w[i] = NEXT_F();
        for (size_t i = 0; i < d * ff; i++) L->fc2_w[i] = NEXT_F();
    }
    #undef NEXT_F
}

static void make_browser_screenshot(uint8_t *rgb, int w, int h) {
    /* Realistic static browser chrome (header bar, sidebar, address bar, content panel) */
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            size_t off = ((size_t)y * (size_t)w + (size_t)x) * 3u;
            if (y < 40) {
                /* Top toolbar */
                rgb[off + 0] = 24; rgb[off + 1] = 28; rgb[off + 2] = 36;
            } else if (x < 80) {
                /* Left navigation rail */
                rgb[off + 0] = 18; rgb[off + 1] = 20; rgb[off + 2] = 26;
            } else {
                /* Main page background with subtle deterministic grid */
                rgb[off + 0] = (uint8_t)(230 - ((x / 40) % 5) * 4);
                rgb[off + 1] = (uint8_t)(234 - ((y / 40) % 5) * 3);
                rgb[off + 2] = 242;
            }
        }
    }
}

/* Mutate a single 40x40 merged tile (ty, tx) to simulate cursor click / button hover / modal update. */
static void mutate_tile(uint8_t *rgb, int w, int tile_size, int ty, int tx, uint8_t step) {
    int y0 = ty * tile_size;
    int x0 = tx * tile_size;
    for (int dy = 0; dy < tile_size; dy++) {
        for (int dx = 0; dx < tile_size; dx++) {
            size_t off = ((size_t)(y0 + dy) * (size_t)w + (size_t)(x0 + dx)) * 3u;
            rgb[off + 0] = (uint8_t)((step * 37u + (unsigned)dx * 3u) & 0xffu);
            rgb[off + 1] = (uint8_t)((step * 59u + (unsigned)dy * 5u) & 0xffu);
            rgb[off + 2] = (uint8_t)((120u + step * 17u) & 0xffu);
        }
    }
}

static void test_coax_c_hmac_parity(void) {
    uint8_t salt[16];
    for (int i = 0; i < 16; i++) salt[i] = (uint8_t)(0x21 + i);

    uint8_t patch_sha[32];
    for (int i = 0; i < 32; i++) patch_sha[i] = (uint8_t)(0xA5 ^ (i * 7));

    uint8_t coax_out[32] = {0};
    uint8_t c_out[32] = {0};
    coax_v_u8 v_salt = { salt, 16 };
    coax_v_u8 v_sha  = { patch_sha, 32 };
    coax_v_u8 v_out  = { coax_out, 32 };

    assert(vc_compute_patch_hmac(v_salt, v_sha, v_out) == 0);
    assert(ink_vision_compute_patch_hmac(salt, sizeof salt, patch_sha, c_out) == 0);
    assert(memcmp(coax_out, c_out, 32) == 0);

    /* Also verify position-bound tile key matches Coax vc_compute_tile_hmac_key bit-for-bit
       using the official NIST FIPS 180-4 SHA-256("abc") test vector. */
    const uint8_t abc[3] = { 'a', 'b', 'c' };
    const uint8_t abc_sha[32] = {
        0xba,0x78,0x16,0xbf, 0x8f,0x01,0xcf,0xea, 0x41,0x41,0x40,0xde, 0x5d,0xae,0x22,0x23,
        0xb0,0x03,0x61,0xa3, 0x96,0x17,0x7a,0x9c, 0xb4,0x10,0xff,0x61, 0xf2,0x00,0x15,0xad
    };
    uint8_t c_tile_key[32] = {0};
    uint8_t coax_tile_key[32] = {0};
    uint8_t abc_sha_mut[32];
    memcpy(abc_sha_mut, abc_sha, 32);
    coax_v_u8 v_raw_sha = { abc_sha_mut, 32 };
    coax_v_u8 v_tk = { coax_tile_key, 32 };
    assert(vc_compute_tile_hmac_key(v_salt, v_raw_sha, 3, 5, 8, 8, v_tk) == 0);
    assert(ink_vision_compute_tile_key(salt, sizeof salt, abc, sizeof abc, 3, 5, 8, 8, c_tile_key) == 0);
    assert(memcmp(coax_tile_key, c_tile_key, 32) == 0);

    fprintf(stderr, "[PASS] Coax #authority vision-cache.coax <-> C inkling-vision.c HMAC-SHA256 bit-exact parity\n");
}

static void test_10_step_agent_browser_sequence_and_zdr(void) {
    InkVisionConfig cfg;
    ink_vision_default_config(&cfg);
    /* Compact CPU-fast dims while preserving real 20x20 patch + 2x2 merger + 6 ViT layers + 2-layer projector */
    cfg.hidden_size           = 64;
    cfg.num_hidden_layers     = 6;
    cfg.num_attention_heads   = 4;
    cfg.intermediate_size     = 192;
    cfg.native_patch_size     = 20;
    cfg.adapter_merge_size    = 2;
    cfg.projection_hidden_dim = 128;
    cfg.text_hidden_size      = 96;
    cfg.posemb_grid_size      = 16;

    InkVisionEncoder enc;
    char err[256] = {0};
    assert(ink_vision_init_empty(&cfg, &enc, err, sizeof err) == 0);
    fill_deterministic_weights(&enc);

    const int W = 320, H = 320; /* 16x16 native 20x20 patches -> 8x8 = 64 merged 2x2 tiles */
    uint8_t *rgb = (uint8_t *)malloc((size_t)W * (size_t)H * 3u);
    assert(rgb != NULL);
    make_browser_screenshot(rgb, W, H);

    InkVisionTileCache cache;
    assert(ink_vision_tile_cache_init(&cache, 512, 8u * 1024u * 1024u, 1 /* zdr_mode */, 5000 /* ttl_ms */) == 0);

    const uint8_t salt_a[16] = "tenant-alpha-01";
    const uint8_t salt_b[16] = "tenant-bravo-02";

    /* Step 0 (cold): all 64 tiles computed */
    float *cold_embd = NULL;
    int cold_n = 0;
    InkVisionCacheStats st0;
    assert(ink_vision_encode_rgb_cached(&enc, &cache, salt_a, 16, 1000, 1,
                                        rgb, W, H, &cold_embd, &cold_n, &st0, err, sizeof err) == 0);
    assert(cold_n == 64);
    assert(st0.n_tiles == 64 && st0.hit_tiles == 0 && st0.dirty_tiles == 64 && st0.reuse_bps == 0);

    /* Compare Step 0 against cache_prompt=0 uncached oracle */
    float *ref0 = NULL;
    int ref0_n = 0;
    assert(ink_vision_encode_rgb_cached(&enc, NULL, NULL, 0, 1000, 0,
                                        rgb, W, H, &ref0, &ref0_n, NULL, err, sizeof err) == 0);
    assert(ref0_n == cold_n);
    assert(memcmp(cold_embd, ref0, (size_t)cold_n * (size_t)cfg.text_hidden_size * sizeof(float)) == 0);
    free(cold_embd);
    free(ref0);

    /* Steps 1..9: 10-step agent browser sequence (mutating 3 dirty tiles = 4.7% dirty, 95.3% static chrome) */
    double warm_total_ms = 0.0;
    double ref_total_ms = 0.0;
    for (int step = 1; step <= 9; step++) {
        /* Mutate 3 tiles per step (e.g. cursor/button/status badge) */
        mutate_tile(rgb, W, 40, 2 + (step % 5), 3 + (step % 4), (uint8_t)step);
        mutate_tile(rgb, W, 40, 4, 5, (uint8_t)(step + 10));
        mutate_tile(rgb, W, 40, 6, 6, (uint8_t)(step + 20));

        float *cached_embd = NULL;
        int cached_n = 0;
        InkVisionCacheStats st;
        assert(ink_vision_encode_rgb_cached(&enc, &cache, salt_a, 16, 1000 + step * 100, 1,
                                            rgb, W, H, &cached_embd, &cached_n, &st, err, sizeof err) == 0);
        assert(cached_n == 64);
        assert(st.dirty_tiles <= 3 && st.hit_tiles >= 61);
        assert(st.reuse_bps >= 8500); /* >= 85% cached visual tokens on turn 2+ */
        warm_total_ms += st.elapsed_ms;

        /* Verify bit-exact parity on clean/dirty mix vs full uncached recompute */
        float *uncached_embd = NULL;
        int uncached_n = 0;
        InkVisionCacheStats ref_st;
        assert(ink_vision_encode_rgb_cached(&enc, NULL, NULL, 0, 1000 + step * 100, 0,
                                            rgb, W, H, &uncached_embd, &uncached_n, &ref_st, err, sizeof err) == 0);
        assert(uncached_n == cached_n);
        assert(memcmp(cached_embd, uncached_embd, (size_t)cached_n * (size_t)cfg.text_hidden_size * sizeof(float)) == 0);
        ref_total_ms += ref_st.elapsed_ms;

        /* Verify ink_vision_build_prefill_override splices visual embeddings cleanly for ink_prefill_embd_override */
        if (step == 9) {
            int total_toks = 80;
            int img_off = 8;
            uint8_t *mask = (uint8_t *)malloc((size_t)total_toks);
            float *ovr = (float *)malloc((size_t)total_toks * (size_t)cfg.text_hidden_size * sizeof(float));
            assert(mask && ovr);
            assert(ink_vision_build_prefill_override(total_toks, img_off, cached_embd, cached_n,
                                                     cfg.text_hidden_size, mask, ovr) == 0);
            for (int t = 0; t < total_toks; t++) {
                int expect = (t >= img_off && t < img_off + cached_n) ? 1 : 0;
                assert(mask[t] == (uint8_t)expect);
            }
            assert(memcmp(ovr + (size_t)img_off * (size_t)cfg.text_hidden_size,
                          cached_embd,
                          (size_t)cached_n * (size_t)cfg.text_hidden_size * sizeof(float)) == 0);
            free(mask);
            free(ovr);
        }

        free(cached_embd);
        free(uncached_embd);
    }

    double speedup = ref_total_ms / (warm_total_ms > 1e-6 ? warm_total_ms : 1e-6);
    fprintf(stderr, "[PASS] 10-step agent browser sequence: uncached=%.2f ms, tile-cached=%.2f ms, speedup=%.2fx (>= 4.0x), bit-exact parity=0.0 ULP\n",
            ref_total_ms, warm_total_ms, speedup);
    assert(speedup >= 4.0);

    /* Cross-tenant isolation: Tenant B on identical screenshot must see 0 hits */
    float *b_embd = NULL;
    int b_n = 0;
    InkVisionCacheStats stb;
    assert(ink_vision_encode_rgb_cached(&enc, &cache, salt_b, 16, 2000, 1,
                                        rgb, W, H, &b_embd, &b_n, &stb, err, sizeof err) == 0);
    assert(stb.hit_tiles == 0 && stb.dirty_tiles == 64 && stb.reuse_bps == 0);
    free(b_embd);

    /* --zdr TTL expiry + explicit zeroing */
    int swept = ink_vision_tile_cache_sweep_expired(&cache, 10000 /* > created_ms + 5000 */);
    assert(swept > 0);
    assert(cache.used_bytes == 0);
    assert(cache.total_zdr_zeroes >= (uint64_t)swept);

    ink_vision_tile_cache_zero_and_free(&cache);
    ink_vision_free(&enc);
    free(rgb);
    fprintf(stderr, "[PASS] Cross-tenant HMAC-SHA256 isolation & --zdr TTL zeroing (%d entries zeroed)\n", swept);
}

int main(void) {
    test_coax_c_hmac_parity();
    test_10_step_agent_browser_sequence_and_zdr();
    return 0;
}
