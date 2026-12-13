/* Firm reason: 5 (ASan/UBSan unit test for pure-C11 PNG/BMP/PPM data-URI decoding, mmproj GGUF vision loading, CLS+pre_ln+LayerScale ViT forward, and 15/16 spatial tile cache reuse). */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "../platform/psionic-image-io.h"
#include "../platform/inkling-vision.h"
#include "../platform/inkling-vision-serve.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void wr_be32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)v;
}

static void wr_le32_f(FILE *f, uint32_t v) {
    uint8_t b[4] = { (uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24) };
    assert(fwrite(b, 1, 4, f) == 4);
}
static void wr_le64_f(FILE *f, uint64_t v) {
    wr_le32_f(f, (uint32_t)(v & 0xffffffffu));
    wr_le32_f(f, (uint32_t)(v >> 32));
}
static void wr_gguf_s(FILE *f, const char *s) {
    uint64_t n = (uint64_t)strlen(s);
    wr_le64_f(f, n);
    if (n) assert(fwrite(s, 1, (size_t)n, f) == (size_t)n);
}

static uint32_t crc32_png(const uint8_t *buf, size_t len) {
    uint32_t c = 0xffffffffu;
    for (size_t i = 0; i < len; i++) {
        c ^= buf[i];
        for (int k = 0; k < 8; k++) c = (c & 1u) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
    }
    return c ^ 0xffffffffu;
}

static uint32_t adler32_calc(const uint8_t *data, size_t len) {
    uint32_t s1 = 1u, s2 = 0u;
    for (size_t i = 0; i < len; i++) {
        s1 = (s1 + data[i]) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    return (s2 << 16) | s1;
}

/* Emit a valid PNG (with Paeth filter on odd rows, Sub filter on even rows, stored zlib blocks) */
static uint8_t *encode_test_png(const uint8_t *rgb, int w, int h, size_t *out_len) {
    size_t row_bytes = (size_t)w * 3u;
    size_t raw_len = (row_bytes + 1u) * (size_t)h;
    uint8_t *raw = (uint8_t *)malloc(raw_len);
    assert(raw != NULL);
    for (int y = 0; y < h; y++) {
        uint8_t *dst = raw + (size_t)y * (row_bytes + 1u);
        const uint8_t *cur = rgb + (size_t)y * row_bytes;
        const uint8_t *prev = (y > 0) ? (rgb + (size_t)(y - 1) * row_bytes) : NULL;
        if ((y & 1) == 0) {
            dst[0] = 1; /* Sub */
            for (size_t i = 0; i < row_bytes; i++) {
                uint8_t a = (i >= 3) ? cur[i - 3] : 0;
                dst[1 + i] = (uint8_t)(cur[i] - a);
            }
        } else {
            dst[0] = 4; /* Paeth */
            for (size_t i = 0; i < row_bytes; i++) {
                int a = (i >= 3) ? cur[i - 3] : 0;
                int b = prev ? prev[i] : 0;
                int c = (prev && i >= 3) ? prev[i - 3] : 0;
                int p = a + b - c;
                int pa = abs(p - a), pb = abs(p - b), pc = abs(p - c);
                int pr = (pa <= pb && pa <= pc) ? a : ((pb <= pc) ? b : c);
                dst[1 + i] = (uint8_t)(cur[i] - pr);
            }
        }
    }

    /* Zlib stream with stored blocks (max 65535 per block) */
    size_t n_blocks = (raw_len + 65534u) / 65535u;
    if (n_blocks == 0) n_blocks = 1;
    size_t zlen = 2u + n_blocks * 5u + raw_len + 4u;
    uint8_t *zbuf = (uint8_t *)malloc(zlen);
    assert(zbuf != NULL);
    zbuf[0] = 0x78u; zbuf[1] = 0x01u;
    size_t zp = 2u, rp = 0u;
    for (size_t bi = 0; bi < n_blocks; bi++) {
        size_t bl = (raw_len - rp > 65535u) ? 65535u : (raw_len - rp);
        uint16_t u16 = (uint16_t)bl;
        uint16_t n16 = (uint16_t)~u16;
        zbuf[zp++] = (bi + 1 == n_blocks) ? 0x01u : 0x00u;
        zbuf[zp++] = (uint8_t)(u16 & 0xffu); zbuf[zp++] = (uint8_t)(u16 >> 8);
        zbuf[zp++] = (uint8_t)(n16 & 0xffu); zbuf[zp++] = (uint8_t)(n16 >> 8);
        memcpy(zbuf + zp, raw + rp, bl);
        zp += bl; rp += bl;
    }
    wr_be32(zbuf + zp, adler32_calc(raw, raw_len));
    zp += 4u;
    assert(zp == zlen);
    free(raw);

    size_t png_len = 8u + (12u + 13u) + (12u + zlen) + 12u;
    uint8_t *png = (uint8_t *)malloc(png_len);
    assert(png != NULL);
    static const uint8_t sig[8] = { 137, 80, 78, 71, 13, 10, 26, 10 };
    memcpy(png, sig, 8);
    size_t p = 8;

    /* IHDR */
    wr_be32(png + p, 13);
    memcpy(png + p + 4, "IHDR", 4);
    wr_be32(png + p + 8, (uint32_t)w);
    wr_be32(png + p + 12, (uint32_t)h);
    png[p + 16] = 8; png[p + 17] = 2; png[p + 18] = 0; png[p + 19] = 0; png[p + 20] = 0;
    wr_be32(png + p + 21, crc32_png(png + p + 4, 17));
    p += 25;

    /* IDAT */
    wr_be32(png + p, (uint32_t)zlen);
    memcpy(png + p + 4, "IDAT", 4);
    memcpy(png + p + 8, zbuf, zlen);
    wr_be32(png + p + 8 + zlen, crc32_png(png + p + 4, 4 + zlen));
    p += 12 + zlen;
    free(zbuf);

    /* IEND */
    wr_be32(png + p, 0);
    memcpy(png + p + 4, "IEND", 4);
    wr_be32(png + p + 8, crc32_png(png + p + 4, 4));
    p += 12;
    assert(p == png_len);
    *out_len = png_len;
    return png;
}

static char *encode_b64_data_uri(const char *mime, const uint8_t *bytes, size_t len) {
    static const char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t b64_cap = ((len + 2u) / 3u) * 4u;
    size_t prefix_len = strlen("data:;base64,") + strlen(mime);
    char *uri = (char *)malloc(prefix_len + b64_cap + 1u);
    assert(uri != NULL);
    int n = snprintf(uri, prefix_len + 1u, "data:%s;base64,", mime);
    size_t p = (size_t)n;
    for (size_t i = 0; i < len; i += 3u) {
        uint32_t v = ((uint32_t)bytes[i] << 16) |
                     ((i + 1u < len ? (uint32_t)bytes[i + 1u] : 0u) << 8) |
                     (i + 2u < len ? (uint32_t)bytes[i + 2u] : 0u);
        uri[p++] = tbl[(v >> 18) & 63u];
        uri[p++] = tbl[(v >> 12) & 63u];
        uri[p++] = (i + 1u < len) ? tbl[(v >> 6) & 63u] : '=';
        uri[p++] = (i + 2u < len) ? tbl[v & 63u] : '=';
    }
    uri[p] = '\0';
    return uri;
}

static void test_png_data_uri_and_tile_cache_15_of_16(void) {
    enum { W = 160, H = 160 };
    uint8_t *rgb1 = (uint8_t *)malloc(W * H * 3);
    uint8_t *rgb2 = (uint8_t *)malloc(W * H * 3);
    assert(rgb1 && rgb2);
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            int i = (y * W + x) * 3;
            rgb1[i + 0] = (uint8_t)((x * 7 + y * 3) & 0xff);
            rgb1[i + 1] = (uint8_t)((x * 5 + y * 11 + 40) & 0xff);
            rgb1[i + 2] = (uint8_t)((x * 13 + y * 2 + 90) & 0xff);
        }
    }
    memcpy(rgb2, rgb1, W * H * 3);
    /* Modify ONLY bottom-right 40x40 tile (tile (3,3) = x in [120..159], y in [120..159]) */
    for (int y = 120; y < 160; y++) {
        for (int x = 120; x < 160; x++) {
            int i = (y * W + x) * 3;
            rgb2[i + 0] ^= 0xaa;
            rgb2[i + 1] ^= 0x55;
            rgb2[i + 2] ^= 0x33;
        }
    }

    size_t png1_len = 0, png2_len = 0;
    uint8_t *png1 = encode_test_png(rgb1, W, H, &png1_len);
    uint8_t *png2 = encode_test_png(rgb2, W, H, &png2_len);
    char *uri1 = encode_b64_data_uri("image/png", png1, png1_len);
    char *uri2 = encode_b64_data_uri("image/png", png2, png2_len);

    PsImageRGB dec1 = {0}, dec2 = {0};
    char err[256] = "";
    assert(ps_image_decode_data_uri_rgb(uri1, strlen(uri1), 4096, &dec1, err, sizeof err) == 0);
    assert(ps_image_decode_data_uri_rgb(uri2, strlen(uri2), 4096, &dec2, err, sizeof err) == 0);
    assert(dec1.width == W && dec1.height == H);
    assert(memcmp(dec1.rgb, rgb1, W * H * 3) == 0);
    assert(memcmp(dec2.rgb, rgb2, W * H * 3) == 0);

    /* Build compact 2-layer Inkling2-style encoder (with CLS + pre_ln + LayerScale) */
    InkVisionConfig cfg;
    ink_vision_default_config(&cfg);
    cfg.hidden_size = 32;
    cfg.num_hidden_layers = 2;
    cfg.num_attention_heads = 4;
    cfg.intermediate_size = 64;
    cfg.projection_hidden_dim = 64;
    cfg.text_hidden_size = 48;
    cfg.posemb_grid_size = 8;

    InkVisionEncoder enc;
    assert(ink_vision_init_empty(&cfg, &enc, err, sizeof err) == 0);
    enc.has_cls_token = 1;
    enc.has_pre_ln = 1;
    enc.has_post_ln = 0;
    for (int i = 0; i < 32; i++) {
        enc.cls_embd[i] = 0.05f * (float)((i % 5) - 2);
        enc.cls_pos_embd[i] = 0.02f * (float)(i & 3);
        enc.layers[0].ls1_gamma[i] = 0.5f;
        enc.layers[0].ls2_gamma[i] = 0.7f;
    }
    for (size_t i = 0; i < 32u * 1200u; i++) enc.patch_w[i] = ((float)((int)(i % 13) - 6)) * 0.005f;
    for (size_t i = 0; i < 64u * 128u; i++) enc.proj_fc1_w[i] = ((float)((int)(i % 11) - 5)) * 0.01f;
    for (size_t i = 0; i < 48u * 64u; i++)  enc.proj_fc2_w[i] = ((float)((int)(i % 9) - 4)) * 0.02f;

    InkVisionTileCache cache;
    assert(ink_vision_tile_cache_init(&cache, 128, 16u * 1024u * 1024u, 1, 300000) == 0);
    const uint8_t salt[16] = { 't','e','n','a','n','t','_','s','a','l','t','_','0','0','0','1' };

    float *e1 = NULL, *e2 = NULL;
    int n1 = 0, n2 = 0;
    InkVisionCacheStats st1, st2;
    assert(ink_vision_encode_rgb_cached(&enc, &cache, salt, sizeof salt, 1000, 1,
                                        dec1.rgb, dec1.width, dec1.height,
                                        &e1, &n1, &st1, err, sizeof err) == 0);
    assert(n1 == 16 && st1.n_tiles == 16 && st1.hit_tiles == 0 && st1.dirty_tiles == 16);

    assert(ink_vision_encode_rgb_cached(&enc, &cache, salt, sizeof salt, 1050, 1,
                                        dec2.rgb, dec2.width, dec2.height,
                                        &e2, &n2, &st2, err, sizeof err) == 0);
    assert(n2 == 16 && st2.n_tiles == 16);
    assert(st2.hit_tiles == 15 && st2.dirty_tiles == 1 && st2.reuse_bps == 9375);

    /* First 15 tiles must match bit-for-bit; tile 15 must differ */
    assert(memcmp(e1, e2, 15u * 48u * sizeof(float)) == 0);
    assert(memcmp(e1 + 15 * 48, e2 + 15 * 48, 48u * sizeof(float)) != 0);

    free(e1); free(e2);
    ink_vision_tile_cache_zero_and_free(&cache);
    ink_vision_free(&enc);
    ps_image_rgb_free(&dec1);
    ps_image_rgb_free(&dec2);
    free(uri1); free(uri2);
    free(png1); free(png2);
    free(rgb1); free(rgb2);
    printf("PASS test_png_data_uri_and_tile_cache_15_of_16 (15/16 = 93.75%% reuse)\n");
}

static void test_mmproj_gguf_loader(void) {
    const char *path = "/tmp/test_inkling_mmproj_min.gguf";
    FILE *f = fopen(path, "wb");
    assert(f != NULL);
    /* Tiny 1-layer d=32, ff=64, patch=20, merge=2, grid=2, proj_h=4096? Keep proj_h=4096 default, text_d=48 */
    const int D = 32, FF = 64, PGRID = 32, PDIM = 1200, MDIM = 4 * D, PROJ_H = 4096, TEXT_D = 48;
    const uint64_t n_tensors = 6 + 18;
    const uint64_t n_kv = 6;
    assert(fwrite("GGUF", 1, 4, f) == 4);
    wr_le32_f(f, 3);
    wr_le64_f(f, n_tensors);
    wr_le64_f(f, n_kv);

    struct { const char *k; uint32_t v; } kvs[6] = {
        { "clip.vision.embedding_length", D },
        { "clip.vision.feed_forward_length", FF },
        { "clip.vision.block_count", 1 },
        { "clip.vision.attention.head_count", 4 },
        { "clip.vision.patch_size", 20 },
        { "clip.vision.spatial_merge_size", 2 }
    };
    for (int i = 0; i < 6; i++) {
        wr_gguf_s(f, kvs[i].k);
        wr_le32_f(f, 4); /* UINT32 */
        wr_le32_f(f, kvs[i].v);
    }

    struct { const char *name; uint64_t d0; uint64_t d1; int nd; } ts[24] = {
        { "v.class_embd", D, 1, 1 },
        { "v.class_position_embd.weight", D, 1, 1 },
        { "v.patch_embd.weight", PDIM, D, 2 },
        { "v.position_embd.weight", D, PGRID * PGRID, 2 },
        { "v.pre_ln.weight", D, 1, 1 },
        { "v.pre_ln.bias", D, 1, 1 },
        { "mm.1.weight", MDIM, PROJ_H, 2 },
        { "mm.2.weight", PROJ_H, TEXT_D, 2 },
        { "v.blk.0.ln1.weight", D, 1, 1 },
        { "v.blk.0.ln1.bias", D, 1, 1 },
        { "v.blk.0.attn_q.weight", D, D, 2 },
        { "v.blk.0.attn_q.bias", D, 1, 1 },
        { "v.blk.0.attn_k.weight", D, D, 2 },
        { "v.blk.0.attn_k.bias", D, 1, 1 },
        { "v.blk.0.attn_v.weight", D, D, 2 },
        { "v.blk.0.attn_v.bias", D, 1, 1 },
        { "v.blk.0.attn_out.weight", D, D, 2 },
        { "v.blk.0.attn_out.bias", D, 1, 1 },
        { "v.blk.0.ls1.weight", D, 1, 1 },
        { "v.blk.0.ln2.weight", D, 1, 1 },
        { "v.blk.0.ln2.bias", D, 1, 1 },
        { "v.blk.0.ffn_up.weight", D, FF, 2 },
        { "v.blk.0.ffn_up.bias", FF, 1, 1 },
        { "v.blk.0.ffn_down.weight", FF, D, 2 }
    };
    /* Note: also need ffn_down.bias and ls2.weight -> make 26 tensors */
    fclose(f);

    f = fopen(path, "wb");
    assert(f != NULL);
    assert(fwrite("GGUF", 1, 4, f) == 4);
    wr_le32_f(f, 3);
    wr_le64_f(f, 26);
    wr_le64_f(f, n_kv);
    for (int i = 0; i < 6; i++) {
        wr_gguf_s(f, kvs[i].k);
        wr_le32_f(f, 4);
        wr_le32_f(f, kvs[i].v);
    }
    struct { const char *name; uint64_t d0; uint64_t d1; int nd; } ts26[26];
    memcpy(ts26, ts, sizeof ts);
    ts26[24].name = "v.blk.0.ffn_down.bias"; ts26[24].d0 = D; ts26[24].d1 = 1; ts26[24].nd = 1;
    ts26[25].name = "v.blk.0.ls2.weight";    ts26[25].d0 = D; ts26[25].d1 = 1; ts26[25].nd = 1;

    uint64_t cur_off = 0;
    for (int i = 0; i < 26; i++) {
        wr_gguf_s(f, ts26[i].name);
        wr_le32_f(f, (uint32_t)ts26[i].nd);
        wr_le64_f(f, ts26[i].d0);
        if (ts26[i].nd == 2) wr_le64_f(f, ts26[i].d1);
        wr_le32_f(f, 0); /* F32 */
        wr_le64_f(f, cur_off);
        uint64_t elems = ts26[i].d0 * (ts26[i].nd == 2 ? ts26[i].d1 : 1u);
        cur_off += elems * 4u;
    }
    long pos = ftell(f);
    size_t pad = ((32u - ((size_t)pos % 32u)) % 32u);
    for (size_t i = 0; i < pad; i++) fputc(0, f);

    size_t total_f32 = (size_t)(cur_off / 4u);
    float *wbuf = (float *)malloc(total_f32 * sizeof(float));
    assert(wbuf != NULL);
    for (size_t i = 0; i < total_f32; i++) wbuf[i] = 0.01f * (float)((int)(i % 7) - 3);
    assert(fwrite(wbuf, sizeof(float), total_f32, f) == total_f32);
    free(wbuf);
    fclose(f);

    InkVisionEncoder enc;
    char err[256] = "";
    assert(ink_vision_init_from_mmproj_gguf(path, TEXT_D, &enc, err, sizeof err) == 0);
    assert(enc.has_cls_token == 1 && enc.has_pre_ln == 1 && enc.has_post_ln == 0);
    uint8_t rgb[40 * 40 * 3];
    memset(rgb, 128, sizeof rgb);
    float *embd = NULL;
    int n_tok = 0;
    assert(ink_vision_encode_rgb(&enc, rgb, 40, 40, &embd, &n_tok, err, sizeof err) == 0);
    assert(n_tok == 1 && embd != NULL);
    free(embd);
    ink_vision_free(&enc);
    unlink(path);
    printf("PASS test_mmproj_gguf_loader (CLS + pre_ln + LayerScale GGUF OK)\n");
}

static void test_inkling_vision_serve_json_and_token_expand(void) {
    /* Create a tiny mmproj GGUF on disk and initialize InkServeVision */
    const char *mm_path = "/tmp/test_inkling_serve_mmproj.gguf";
    const int D = 32, FF = 64, PGRID = 32, PDIM = 1200, MDIM = 4 * D, PROJ_H = 4096, TEXT_D = 48;
    FILE *f = fopen(mm_path, "wb");
    assert(f != NULL);
    assert(fwrite("GGUF", 1, 4, f) == 4);
    wr_le32_f(f, 3);
    wr_le64_f(f, 26);
    wr_le64_f(f, 6);
    struct { const char *k; uint32_t v; } kvs[6] = {
        { "clip.vision.embedding_length", D },
        { "clip.vision.feed_forward_length", FF },
        { "clip.vision.block_count", 1 },
        { "clip.vision.attention.head_count", 4 },
        { "clip.vision.patch_size", 20 },
        { "clip.vision.spatial_merge_size", 2 }
    };
    for (int i = 0; i < 6; i++) { wr_gguf_s(f, kvs[i].k); wr_le32_f(f, 4); wr_le32_f(f, kvs[i].v); }
    struct { const char *name; uint64_t d0; uint64_t d1; int nd; } ts26[26] = {
        { "v.class_embd", D, 1, 1 }, { "v.class_position_embd.weight", D, 1, 1 },
        { "v.patch_embd.weight", PDIM, D, 2 }, { "v.position_embd.weight", D, PGRID * PGRID, 2 },
        { "v.pre_ln.weight", D, 1, 1 }, { "v.pre_ln.bias", D, 1, 1 },
        { "mm.1.weight", MDIM, PROJ_H, 2 }, { "mm.2.weight", PROJ_H, TEXT_D, 2 },
        { "v.blk.0.ln1.weight", D, 1, 1 }, { "v.blk.0.ln1.bias", D, 1, 1 },
        { "v.blk.0.attn_q.weight", D, D, 2 }, { "v.blk.0.attn_q.bias", D, 1, 1 },
        { "v.blk.0.attn_k.weight", D, D, 2 }, { "v.blk.0.attn_k.bias", D, 1, 1 },
        { "v.blk.0.attn_v.weight", D, D, 2 }, { "v.blk.0.attn_v.bias", D, 1, 1 },
        { "v.blk.0.attn_out.weight", D, D, 2 }, { "v.blk.0.attn_out.bias", D, 1, 1 },
        { "v.blk.0.ls1.weight", D, 1, 1 }, { "v.blk.0.ln2.weight", D, 1, 1 },
        { "v.blk.0.ln2.bias", D, 1, 1 }, { "v.blk.0.ffn_up.weight", D, FF, 2 },
        { "v.blk.0.ffn_up.bias", FF, 1, 1 }, { "v.blk.0.ffn_down.weight", FF, D, 2 },
        { "v.blk.0.ffn_down.bias", D, 1, 1 }, { "v.blk.0.ls2.weight", D, 1, 1 }
    };
    uint64_t cur_off = 0;
    for (int i = 0; i < 26; i++) {
        wr_gguf_s(f, ts26[i].name);
        wr_le32_f(f, (uint32_t)ts26[i].nd);
        wr_le64_f(f, ts26[i].d0);
        if (ts26[i].nd == 2) wr_le64_f(f, ts26[i].d1);
        wr_le32_f(f, 0);
        wr_le64_f(f, cur_off);
        cur_off += ts26[i].d0 * (ts26[i].nd == 2 ? ts26[i].d1 : 1u) * 4u;
    }
    long pos = ftell(f);
    size_t pad = ((32u - ((size_t)pos % 32u)) % 32u);
    for (size_t i = 0; i < pad; i++) fputc(0, f);
    size_t total_f32 = (size_t)(cur_off / 4u);
    float *wbuf = (float *)malloc(total_f32 * sizeof(float));
    for (size_t i = 0; i < total_f32; i++) wbuf[i] = 0.01f * (float)((int)(i % 7) - 3);
    assert(fwrite(wbuf, sizeof(float), total_f32, f) == total_f32);
    free(wbuf);
    fclose(f);

    InkServeVision sv_vis;
    char err[256] = "";
    assert(ink_serve_vision_init(&sv_vis, mm_path, NULL, TEXT_D, 1, 300000, err, sizeof err) == 0);
    assert(sv_vis.loaded == 1);

    uint8_t rgb[80 * 80 * 3];
    for (int i = 0; i < 80 * 80 * 3; i++) rgb[i] = (uint8_t)(i * 17);
    size_t png_len = 0;
    uint8_t *png = encode_test_png(rgb, 80, 80, &png_len);
    char *uri = encode_b64_data_uri("image/png", png, png_len);

    size_t jcap = strlen(uri) + 512u;
    char *jbody = (char *)malloc(jcap);
    snprintf(jbody, jcap,
             "{\"model\":\"inkling-2-mini\",\"messages\":[{\"role\":\"user\",\"content\":["
             "{\"type\":\"image_url\",\"image_url\":{\"url\":\"%s\"}},"
             "{\"type\":\"text\",\"text\":\"Describe this UI.\"}"
             "]}]}", uri);

    const uint8_t salt[16] = { 's','e','r','v','e','_','t','e','s','t','_','s','a','l','t','1' };
    InkServeVisionPlan plan1, plan2;
    assert(ink_serve_vision_prepare_json(&sv_vis, jbody, strlen(jbody), salt, sizeof salt, 1000, 1, &plan1, err, sizeof err) == 0);
    assert(plan1.n_images == 1 && plan1.total_vis_tokens == 4 && plan1.total_dirty_tiles == 4 && plan1.total_hit_tiles == 0);

    assert(ink_serve_vision_prepare_json(&sv_vis, jbody, strlen(jbody), salt, sizeof salt, 1010, 1, &plan2, err, sizeof err) == 0);
    assert(plan2.n_images == 1 && plan2.total_vis_tokens == 4 && plan2.total_hit_tiles == 4 && plan2.total_dirty_tiles == 0);

    /* Expand prompt tokens around <|unused_200054|> (id=200054) */
    int32_t in_toks[6] = { 200001, 200009, 200054, 200008, 101, 102 };
    int32_t *out_toks = NULL;
    int out_n = 0;
    float *ov = NULL;
    uint8_t *mask = NULL;
    assert(ink_serve_vision_expand_tokens(&plan2, TEXT_D, 200054, 4096, in_toks, 6,
                                          &out_toks, &out_n, &ov, &mask, err, sizeof err) == 0);
    assert(out_n == 9); /* 6 - 1 + 4 = 9 */
    assert(mask[0] == 0 && mask[1] == 0);
    assert(mask[2] == 1 && mask[3] == 1 && mask[4] == 1 && mask[5] == 1);
    assert(mask[6] == 0 && mask[7] == 0 && mask[8] == 0);
    assert(memcmp(ov + 2 * TEXT_D, plan2.embds[0], 4 * TEXT_D * sizeof(float)) == 0);

    /* Reject audio content parts cleanly (-3) */
    const char *audio_json = "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"input_audio\",\"input_audio\":{\"data\":\"AA==\"}}]}]}";
    InkServeVisionPlan plan_av;
    assert(ink_serve_vision_prepare_json(&sv_vis, audio_json, strlen(audio_json), salt, sizeof salt, 1020, 1, &plan_av, err, sizeof err) == -3);

    free(out_toks); free(ov); free(mask);
    ink_serve_vision_plan_free(&plan1);
    ink_serve_vision_plan_free(&plan2);
    ink_serve_vision_free(&sv_vis);
    free(jbody); free(uri); free(png);
    unlink(mm_path);
    printf("PASS test_inkling_vision_serve_json_and_token_expand (JSON + 4/4 hit + token expand OK)\n");
}

int main(void) {
    test_png_data_uri_and_tile_cache_15_of_16();
    test_mmproj_gguf_loader();
    test_inkling_vision_serve_json_and_token_expand();
    return 0;
}
