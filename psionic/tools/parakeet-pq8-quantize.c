/* Firm reason: 5 (zero-Python C11 CLI wrapping #authority pq8.coax, incremental/pq8.coax, and sha256-kernel.coax to mmap raw F32 .safetensors checkpoints, quantize block-32 symmetric INT8 + FP16 .pq8 packs across pthreads, re-admit under #authority, and emit chunked SHA-256 JSON manifests) */
#define _POSIX_C_SOURCE 200809L
#ifdef __APPLE__
#define _DARWIN_C_SOURCE 1
#endif
#include "parakeet-pq8-lib.h"
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef O_CLOEXEC
#define O_CLOEXEC 0
#endif

typedef struct {
    const float *src;
    int64_t dst_blk;
    int64_t n_blocks;
} q8_span;

typedef struct {
    const q8_span *spans;
    int n_spans;
    int8_t *out_codes;
    uint16_t *out_scales;
    int next_idx;
    int failed;
    pthread_mutex_t mu;
} q8_work_queue;

static void *quant_worker(void *arg) {
    q8_work_queue *q = (q8_work_queue *)arg;
    for (;;) {
        pthread_mutex_lock(&q->mu);
        int idx = q->next_idx++;
        pthread_mutex_unlock(&q->mu);
        if (idx >= q->n_spans) break;
        const q8_span *s = &q->spans[idx];
        coax_t_Pq8Status st = pq8_quantize_blocks(
            (coax_rv_f32){ s->src, s->n_blocks * 32 },
            (coax_v_s8){ q->out_codes + s->dst_blk * 32, s->n_blocks * 32 },
            (coax_v_u16){ q->out_scales + s->dst_blk, s->n_blocks }
        );
        if (st != COAX_Pq8Status_ok) {
            pthread_mutex_lock(&q->mu);
            q->failed = (int)st;
            pthread_mutex_unlock(&q->mu);
            break;
        }
    }
    return NULL;
}

static int run_quant_spans(const q8_span *spans, int n_spans, int8_t *out_codes, uint16_t *out_scales) {
    q8_work_queue q = {
        .spans = spans, .n_spans = n_spans,
        .out_codes = out_codes, .out_scales = out_scales,
        .next_idx = 0, .failed = 0
    };
    pthread_mutex_init(&q.mu, NULL);
    long cores = 8;
#ifdef _SC_NPROCESSORS_ONLN
    cores = sysconf(_SC_NPROCESSORS_ONLN);
#endif
    int nth = cores < 1 ? 1 : (cores > 16 ? 16 : (int)cores);
    pthread_t th[16];
    int started = 0;
    for (int i = 0; i < nth - 1; i++) {
        if (pthread_create(&th[started], NULL, quant_worker, &q) == 0) started++;
    }
    quant_worker(&q);
    for (int i = 0; i < started; i++) pthread_join(th[i], NULL);
    pthread_mutex_destroy(&q.mu);
    return q.failed == 0;
}

static int map_ro(const char *path, uint8_t **out_ptr, size_t *out_len) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
        close(fd);
        return 0;
    }
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return 0;
    *out_ptr = (uint8_t *)p;
    *out_len = (size_t)st.st_size;
    return 1;
}

static const float *lookup_f32(
    const coax_t_Jv *doc,
    const uint8_t *payload,
    int64_t payload_bytes,
    const char *name1,
    const char *name2,
    int64_t count
) {
    int64_t off = pq8_safetensor_byte_offset(
        (coax_v_t_Jv){ (coax_t_Jv *)doc, 1 }, payload_bytes,
        (coax_rv_u8){ (const uint8_t *)name1, (int64_t)strlen(name1) }, count
    );
    if (off < 0 && name2) {
        off = pq8_safetensor_byte_offset(
            (coax_v_t_Jv){ (coax_t_Jv *)doc, 1 }, payload_bytes,
            (coax_rv_u8){ (const uint8_t *)name2, (int64_t)strlen(name2) }, count
        );
    }
    return off >= 0 ? (const float *)(payload + off) : NULL;
}

static void print_manifest_json(const char *path, const uint8_t *bytes, size_t len) {
    uint8_t full_hex[64];
    pq8_sha256_hex((coax_rv_u8){ bytes, (int64_t)len }, (coax_v_u8){ full_hex, 64 });

    printf("{\n");
    printf("  \"path\": \"%s\",\n", path);
    printf("  \"total_bytes\": %zu,\n", len);
    printf("  \"sha256\": \"%.*s\",\n", 64, (const char *)full_hex);

    int64_t c64 = pq8_chunk_count((int64_t)len, 67108864);
    printf("  \"chunk_size_64mib\": 67108864,\n");
    printf("  \"chunks_64mib\": [");
    for (int64_t i = 0; i < c64; i++) {
        int64_t end = pq8_chunk_end(i, (int64_t)len, 67108864);
        int64_t start = i * 67108864;
        uint8_t ch[64];
        pq8_sha256_hex((coax_rv_u8){ bytes + start, end - start }, (coax_v_u8){ ch, 64 });
        printf("%s\"%.*s\"", i ? ", " : "", 64, (const char *)ch);
    }
    printf("],\n");

    int64_t c16 = pq8_chunk_count((int64_t)len, 16777216);
    printf("  \"chunk_size_16mib\": 16777216,\n");
    printf("  \"chunks_16mib\": [");
    for (int64_t i = 0; i < c16; i++) {
        int64_t end = pq8_chunk_end(i, (int64_t)len, 16777216);
        int64_t start = i * 16777216;
        uint8_t ch[64];
        pq8_sha256_hex((coax_rv_u8){ bytes + start, end - start }, (coax_v_u8){ ch, 64 });
        printf("%s\"%.*s\"", i ? ", " : "", 64, (const char *)ch);
    }
    printf("]\n}\n");
}

static int cmd_digest(const char *path) {
    uint8_t *ptr = NULL;
    size_t len = 0;
    if (!map_ro(path, &ptr, &len)) {
        fprintf(stderr, "error: cannot map %s\n", path);
        return 1;
    }
    print_manifest_json(path, ptr, len);
    munmap(ptr, len);
    return 0;
}

static int copy_req_f32(
    float *dst_wf, int64_t dst_off, int64_t count,
    const coax_t_Jv *doc, const uint8_t *payload, int64_t payload_bytes,
    const char *n1, const char *n2
) {
    const float *src = lookup_f32(doc, payload, payload_bytes, n1, n2, count);
    if (!src) {
        fprintf(stderr, "error: missing or shape-mismatched tensor %s\n", n1);
        return 0;
    }
    memcpy(dst_wf + dst_off, src, (size_t)count * sizeof(float));
    return 1;
}

static int copy_opt_f32(
    float *dst_wf, int64_t dst_off, int64_t count, int required,
    const coax_t_Jv *doc, const uint8_t *payload, int64_t payload_bytes,
    const char *n1, const char *n2
) {
    const float *src = lookup_f32(doc, payload, payload_bytes, n1, n2, count);
    if (!src) {
        if (required) {
            fprintf(stderr, "error: missing required bias tensor %s\n", n1);
            return 0;
        }
        memset(dst_wf + dst_off, 0, (size_t)count * sizeof(float));
        return 1;
    }
    memcpy(dst_wf + dst_off, src, (size_t)count * sizeof(float));
    return 1;
}

static int add_q8_req(
    q8_span *spans, int *n_spans, int64_t dst_blk, int64_t count,
    const coax_t_Jv *doc, const uint8_t *payload, int64_t payload_bytes,
    const char *n1, const char *n2
) {
    const float *src = lookup_f32(doc, payload, payload_bytes, n1, n2, count);
    if (!src) {
        fprintf(stderr, "error: missing Q8 weight tensor %s\n", n1);
        return 0;
    }
    spans[(*n_spans)++] = (q8_span){ .src = src, .dst_blk = dst_blk, .n_blocks = count / 32 };
    return 1;
}

static int cmd_quantize(const char *arch_str, const char *model_dir, const char *out_path) {
    int64_t arch_id = 0;
    if (strcmp(arch_str, "110m") == 0) arch_id = 1;
    else if (strcmp(arch_str, "0.6b-v3") == 0) arch_id = 2;
    else if (strcmp(arch_str, "nemotron-0.6b") == 0) arch_id = 3;
    else {
        fprintf(stderr, "error: unknown arch '%s' (expected 110m | 0.6b-v3 | nemotron-0.6b)\n", arch_str);
        return 2;
    }

    char mpath[4096], tpath[4096];
    if (snprintf(mpath, sizeof mpath, "%s/model.safetensors", model_dir) >= (int)sizeof mpath ||
        snprintf(tpath, sizeof tpath, "%s/tokenizer.json", model_dir) >= (int)sizeof tpath) {
        return 2;
    }

    uint8_t *m_ptr = NULL, *t_ptr = NULL;
    size_t m_len = 0, t_len = 0;
    if (!map_ro(mpath, &m_ptr, &m_len) || !map_ro(tpath, &t_ptr, &t_len)) {
        fprintf(stderr, "error: cannot map model.safetensors / tokenizer.json in %s\n", model_dir);
        if (m_ptr) munmap(m_ptr, m_len);
        return 1;
    }

    coax_t_Pq8Arch arch = pq8_arch_of(arch_id);
    coax_t_JvNode *jnodes = calloc(131072, sizeof(coax_t_JvNode));
    uint8_t *v_str_buf = calloc(524288, 1);
    coax_string *pieces = calloc((size_t)arch.vocab_size, sizeof(coax_string));
    if (!jnodes || !v_str_buf || !pieces) {
        fprintf(stderr, "error: out of memory\n");
        return 1;
    }

    int64_t piece_bytes = pq8_vocab_from_json(
        (coax_rv_u8){ t_ptr, (int64_t)t_len },
        arch.vocab_size,
        (coax_v_t_JvNode){ jnodes, 131072 },
        (coax_v_u8){ v_str_buf, 524288 },
        (coax_v_string){ pieces, arch.vocab_size }
    );
    if (piece_bytes < 0) {
        fprintf(stderr, "error: tokenizer.json rejected by pk_vocab\n");
        return 1;
    }

    int64_t vocab_bytes = 2 * arch.vocab_size + piece_bytes;
    coax_t_Pq8Header hdr = pq8_plan_file(arch_id, vocab_bytes);
    if (hdr.arch.arch_id != arch_id) {
        fprintf(stderr, "error: pq8_plan_file refused vocab_bytes=%lld\n", (long long)vocab_bytes);
        return 1;
    }

    uint8_t *out_buf = calloc((size_t)hdr.total_bytes, 1);
    if (!out_buf) {
        fprintf(stderr, "error: cannot allocate %lld bytes for .pq8 build\n", (long long)hdr.total_bytes);
        return 1;
    }

    if (pq8_write_header(hdr, (coax_v_u8){ out_buf, hdr.total_bytes }) != COAX_Pq8Status_ok) {
        fprintf(stderr, "error: pq8_write_header failed\n");
        return 1;
    }

    /* Pack zero-copy vocab table: u16 lengths + raw UTF-8 piece bytes */
    uint8_t *v_dst = out_buf + hdr.vocab_off;
    int64_t cur = 2 * arch.vocab_size;
    for (int64_t i = 0; i < arch.vocab_size; i++) {
        int64_t plen = pieces[i].count;
        v_dst[2 * i]     = (uint8_t)(plen & 0xff);
        v_dst[2 * i + 1] = (uint8_t)((plen >> 8) & 0xff);
        if (plen > 0) memcpy(v_dst + cur, pieces[i].data, (size_t)plen);
        cur += plen;
    }

    float *dst_wf = (float *)(out_buf + hdr.f32_off);
    int8_t *dst_wc = (int8_t *)(out_buf + hdr.q8_off);
    uint16_t *dst_ws = (uint16_t *)(out_buf + hdr.scale_off);
    q8_span *spans = calloc(512, sizeof(q8_span));
    int n_spans = 0;

    if (arch_id == 3) {
        /* Nemotron-0.6B: verify exact pinned SHA-256 identity via Coax model.coax */
        if (!ias_model_identity((coax_v_u8){ m_ptr, (int64_t)m_len }, (coax_v_u8){ t_ptr, (int64_t)t_len })) {
            fprintf(stderr, "error: Nemotron model/tokenizer failed ias_model_identity SHA-256 check\n");
            return 1;
        }
        const float *src_w = (const float *)(m_ptr + 74144);
        coax_t_IasPq8SubAt sub = ias_pq8_sub_at();
        memcpy(dst_wf + sub.conv0_w, src_w + ias_sub_offset(0), 2304 * 4);
        memcpy(dst_wf + sub.conv0_b, src_w + ias_sub_offset(1), 256 * 4);
        memcpy(dst_wf + sub.dw1_w,   src_w + ias_sub_offset(2), 2304 * 4);
        memcpy(dst_wf + sub.dw1_b,   src_w + ias_sub_offset(3), 256 * 4);
        memcpy(dst_wf + sub.pw1_w,   src_w + ias_sub_offset(4), 65536 * 4);
        memcpy(dst_wf + sub.pw1_b,   src_w + ias_sub_offset(5), 256 * 4);
        memcpy(dst_wf + sub.dw2_w,   src_w + ias_sub_offset(6), 2304 * 4);
        memcpy(dst_wf + sub.dw2_b,   src_w + ias_sub_offset(7), 256 * 4);
        memcpy(dst_wf + sub.pw2_w,   src_w + ias_sub_offset(8), 65536 * 4);
        memcpy(dst_wf + sub.pw2_b,   src_w + ias_sub_offset(9), 256 * 4);
        memcpy(dst_wf + sub.out_b,   src_w + ias_sub_offset(11), 1024 * 4);
        spans[n_spans++] = (q8_span){ src_w + ias_sub_offset(10), sub.out_q8_blk, (1024 * 4352) / 32 };

        for (int64_t l = 0; l < 24; l++) {
            coax_t_IasPq8LayerAt la = ias_pq8_layer_at(l);
            memcpy(dst_wf + la.dw_w,        src_w + ias_layer_offset(l, 0),  9216 * 4);
            memcpy(dst_wf + la.conv_bn_b,   src_w + ias_layer_offset(l, 1),  1024 * 4);
            memcpy(dst_wf + la.conv_bn_g,   src_w + ias_layer_offset(l, 2),  1024 * 4);
            memcpy(dst_wf + la.conv_norm_b, src_w + ias_layer_offset(l, 9),  1024 * 4);
            memcpy(dst_wf + la.conv_norm_g, src_w + ias_layer_offset(l, 10), 1024 * 4);
            memcpy(dst_wf + la.ff1_norm_b,  src_w + ias_layer_offset(l, 11), 1024 * 4);
            memcpy(dst_wf + la.ff1_norm_g,  src_w + ias_layer_offset(l, 12), 1024 * 4);
            memcpy(dst_wf + la.ff2_norm_b,  src_w + ias_layer_offset(l, 13), 1024 * 4);
            memcpy(dst_wf + la.ff2_norm_g,  src_w + ias_layer_offset(l, 14), 1024 * 4);
            memcpy(dst_wf + la.out_norm_b,  src_w + ias_layer_offset(l, 15), 1024 * 4);
            memcpy(dst_wf + la.out_norm_g,  src_w + ias_layer_offset(l, 16), 1024 * 4);
            memcpy(dst_wf + la.att_norm_b,  src_w + ias_layer_offset(l, 17), 1024 * 4);
            memcpy(dst_wf + la.att_norm_g,  src_w + ias_layer_offset(l, 18), 1024 * 4);
            memcpy(dst_wf + la.pos_bias_uv, src_w + ias_layer_offset(l, 19), 2048 * 4);

            spans[n_spans++] = (q8_span){ src_w + ias_layer_offset(l, 3),  la.conv_pw1_blk, (2048 * 1024) / 32 };
            spans[n_spans++] = (q8_span){ src_w + ias_layer_offset(l, 4),  la.conv_pw2_blk, (1024 * 1024) / 32 };
            spans[n_spans++] = (q8_span){ src_w + ias_layer_offset(l, 5),  la.ff1_w1_blk,   (4096 * 1024) / 32 };
            spans[n_spans++] = (q8_span){ src_w + ias_layer_offset(l, 6),  la.ff1_w2_blk,   (1024 * 4096) / 32 };
            spans[n_spans++] = (q8_span){ src_w + ias_layer_offset(l, 7),  la.ff2_w1_blk,   (4096 * 1024) / 32 };
            spans[n_spans++] = (q8_span){ src_w + ias_layer_offset(l, 8),  la.ff2_w2_blk,   (1024 * 4096) / 32 };
            spans[n_spans++] = (q8_span){ src_w + ias_layer_offset(l, 21), la.att_k_blk,    (1024 * 1024) / 32 };
            spans[n_spans++] = (q8_span){ src_w + ias_layer_offset(l, 22), la.att_o_blk,    (1024 * 1024) / 32 };
            spans[n_spans++] = (q8_span){ src_w + ias_layer_offset(l, 23), la.att_q_blk,    (1024 * 1024) / 32 };
            spans[n_spans++] = (q8_span){ src_w + ias_layer_offset(l, 24), la.att_pos_blk,  (1024 * 1024) / 32 };
            spans[n_spans++] = (q8_span){ src_w + ias_layer_offset(l, 25), la.att_v_blk,    (1024 * 1024) / 32 };
        }

        coax_t_IasPq8DecAt dec = ias_pq8_dec_at();
        memcpy(dst_wf + dec.enc_b,      src_w + ias_dec_offset(1),  640 * 4);
        memcpy(dst_wf + dec.lstm0_b_ih, src_w + ias_dec_offset(4),  2560 * 4);
        memcpy(dst_wf + dec.lstm0_b_hh, src_w + ias_dec_offset(6),  2560 * 4);
        memcpy(dst_wf + dec.lstm1_b_ih, src_w + ias_dec_offset(8),  2560 * 4);
        memcpy(dst_wf + dec.lstm1_b_hh, src_w + ias_dec_offset(10), 2560 * 4);
        memcpy(dst_wf + dec.pred_b,     src_w + ias_dec_offset(12), 640 * 4);
        memcpy(dst_wf + dec.head_b,     src_w + ias_dec_offset(14), 1025 * 4);

        spans[n_spans++] = (q8_span){ src_w + ias_dec_offset(0),  dec.enc_w_blk,      (640 * 1024) / 32 };
        spans[n_spans++] = (q8_span){ src_w + ias_dec_offset(2),  dec.embed_blk,      (1025 * 640) / 32 };
        spans[n_spans++] = (q8_span){ src_w + ias_dec_offset(3),  dec.lstm0_w_ih_blk, (2560 * 640) / 32 };
        spans[n_spans++] = (q8_span){ src_w + ias_dec_offset(5),  dec.lstm0_w_hh_blk, (2560 * 640) / 32 };
        spans[n_spans++] = (q8_span){ src_w + ias_dec_offset(7),  dec.lstm1_w_ih_blk, (2560 * 640) / 32 };
        spans[n_spans++] = (q8_span){ src_w + ias_dec_offset(9),  dec.lstm1_w_hh_blk, (2560 * 640) / 32 };
        spans[n_spans++] = (q8_span){ src_w + ias_dec_offset(11), dec.pred_w_blk,     (640 * 640) / 32 };
        spans[n_spans++] = (q8_span){ src_w + ias_dec_offset(13), dec.head_w_blk,     (1025 * 640) / 32 };
    } else {
        /* Parakeet 110m or 0.6b-v3 */
        int64_t hdr_end = pq8_safetensors_header_end((coax_rv_u8){ m_ptr, (int64_t)m_len });
        if (hdr_end < 0) {
            fprintf(stderr, "error: invalid safetensors header\n");
            return 1;
        }
        coax_t_Jv doc = {0};
        if (!pq8_safetensors_parse((coax_rv_u8){ m_ptr + 8, hdr_end - 8 }, (coax_v_t_Jv){ &doc, 1 }, (coax_v_t_JvNode){ jnodes, 131072 })) {
            fprintf(stderr, "error: cannot parse safetensors JSON header\n");
            return 1;
        }
        const uint8_t *payload = m_ptr + hdr_end;
        int64_t payload_bytes = (int64_t)m_len - hdr_end;

        int64_t D = arch.enc_dim, H = arch.ff_hidden, C = arch.channels, K = arch.conv_kernel;
        int64_t f3 = (arch.mels + 7) / 8;
        int req_b = arch.use_bias != 0;
        coax_t_Pq8SubAt sub = pq8_parakeet_sub_at(arch);

        int ok = 1;
        ok = ok && copy_req_f32(dst_wf, sub.conv0_w, C * 9, &doc, payload, payload_bytes, "encoder.subsampling.layers.0.weight", "encoder.pre_encode.conv.0.weight");
        ok = ok && copy_req_f32(dst_wf, sub.conv0_b, C,     &doc, payload, payload_bytes, "encoder.subsampling.layers.0.bias",   "encoder.pre_encode.conv.0.bias");
        ok = ok && copy_req_f32(dst_wf, sub.dw1_w,   C * 9, &doc, payload, payload_bytes, "encoder.subsampling.layers.2.weight", "encoder.pre_encode.conv.2.weight");
        ok = ok && copy_req_f32(dst_wf, sub.dw1_b,   C,     &doc, payload, payload_bytes, "encoder.subsampling.layers.2.bias",   "encoder.pre_encode.conv.2.bias");
        ok = ok && copy_req_f32(dst_wf, sub.pw1_w,   C * C, &doc, payload, payload_bytes, "encoder.subsampling.layers.3.weight", "encoder.pre_encode.conv.3.weight");
        ok = ok && copy_req_f32(dst_wf, sub.pw1_b,   C,     &doc, payload, payload_bytes, "encoder.subsampling.layers.3.bias",   "encoder.pre_encode.conv.3.bias");
        ok = ok && copy_req_f32(dst_wf, sub.dw2_w,   C * 9, &doc, payload, payload_bytes, "encoder.subsampling.layers.5.weight", "encoder.pre_encode.conv.5.weight");
        ok = ok && copy_req_f32(dst_wf, sub.dw2_b,   C,     &doc, payload, payload_bytes, "encoder.subsampling.layers.5.bias",   "encoder.pre_encode.conv.5.bias");
        ok = ok && copy_req_f32(dst_wf, sub.pw2_w,   C * C, &doc, payload, payload_bytes, "encoder.subsampling.layers.6.weight", "encoder.pre_encode.conv.6.weight");
        ok = ok && copy_req_f32(dst_wf, sub.pw2_b,   C,     &doc, payload, payload_bytes, "encoder.subsampling.layers.6.bias",   "encoder.pre_encode.conv.6.bias");
        ok = ok && copy_req_f32(dst_wf, sub.out_b,   D,     &doc, payload, payload_bytes, "encoder.subsampling.linear.bias",     "encoder.pre_encode.out.bias");
        ok = ok && add_q8_req(spans, &n_spans, sub.out_q8_blk, D * C * f3, &doc, payload, payload_bytes, "encoder.subsampling.linear.weight", "encoder.pre_encode.out.weight");

        for (int64_t l = 0; l < arch.enc_layers && ok; l++) {
            coax_t_Pq8LayerAt la = pq8_parakeet_layer_at(arch, l);
            char k1[160], k2[160];
            #define K1(fmt) (snprintf(k1, sizeof k1, fmt, (long long)l), k1)
            #define K2(fmt) (snprintf(k2, sizeof k2, fmt, (long long)l), k2)

            ok = ok && copy_req_f32(dst_wf, la.ff1_norm,     D, &doc, payload, payload_bytes, K1("encoder.layers.%lld.norm_feed_forward1.weight"), NULL);
            ok = ok && copy_req_f32(dst_wf, la.ff1_norm + D, D, &doc, payload, payload_bytes, K1("encoder.layers.%lld.norm_feed_forward1.bias"),   NULL);
            ok = ok && add_q8_req(spans, &n_spans, la.ff1_w1_blk, H * D, &doc, payload, payload_bytes, K1("encoder.layers.%lld.feed_forward1.linear1.weight"), NULL);
            ok = ok && copy_opt_f32(dst_wf, la.ff1_b1, H, req_b, &doc, payload, payload_bytes, K1("encoder.layers.%lld.feed_forward1.linear1.bias"), NULL);
            ok = ok && add_q8_req(spans, &n_spans, la.ff1_w2_blk, D * H, &doc, payload, payload_bytes, K1("encoder.layers.%lld.feed_forward1.linear2.weight"), NULL);
            ok = ok && copy_opt_f32(dst_wf, la.ff1_b2, D, req_b, &doc, payload, payload_bytes, K1("encoder.layers.%lld.feed_forward1.linear2.bias"), NULL);

            ok = ok && copy_req_f32(dst_wf, la.att_norm,     D, &doc, payload, payload_bytes, K1("encoder.layers.%lld.norm_self_att.weight"), NULL);
            ok = ok && copy_req_f32(dst_wf, la.att_norm + D, D, &doc, payload, payload_bytes, K1("encoder.layers.%lld.norm_self_att.bias"),   NULL);
            ok = ok && add_q8_req(spans, &n_spans, la.att_q_blk, D * D, &doc, payload, payload_bytes, K1("encoder.layers.%lld.self_attn.q_proj.weight"), K2("encoder.layers.%lld.self_attn.linear_q.weight"));
            ok = ok && copy_opt_f32(dst_wf, la.att_bq, D, req_b, &doc, payload, payload_bytes, K1("encoder.layers.%lld.self_attn.linear_q.bias"), NULL);
            ok = ok && add_q8_req(spans, &n_spans, la.att_k_blk, D * D, &doc, payload, payload_bytes, K1("encoder.layers.%lld.self_attn.k_proj.weight"), K2("encoder.layers.%lld.self_attn.linear_k.weight"));
            ok = ok && copy_opt_f32(dst_wf, la.att_bk, D, req_b, &doc, payload, payload_bytes, K1("encoder.layers.%lld.self_attn.linear_k.bias"), NULL);
            ok = ok && add_q8_req(spans, &n_spans, la.att_v_blk, D * D, &doc, payload, payload_bytes, K1("encoder.layers.%lld.self_attn.v_proj.weight"), K2("encoder.layers.%lld.self_attn.linear_v.weight"));
            ok = ok && copy_opt_f32(dst_wf, la.att_bv, D, req_b, &doc, payload, payload_bytes, K1("encoder.layers.%lld.self_attn.linear_v.bias"), NULL);
            ok = ok && add_q8_req(spans, &n_spans, la.att_o_blk, D * D, &doc, payload, payload_bytes, K1("encoder.layers.%lld.self_attn.o_proj.weight"), K2("encoder.layers.%lld.self_attn.linear_out.weight"));
            ok = ok && copy_opt_f32(dst_wf, la.att_bo, D, req_b, &doc, payload, payload_bytes, K1("encoder.layers.%lld.self_attn.linear_out.bias"), NULL);
            ok = ok && add_q8_req(spans, &n_spans, la.att_pos_blk, D * D, &doc, payload, payload_bytes, K1("encoder.layers.%lld.self_attn.relative_k_proj.weight"), K2("encoder.layers.%lld.self_attn.linear_pos.weight"));
            ok = ok && copy_req_f32(dst_wf, la.att_u, D, &doc, payload, payload_bytes, K1("encoder.layers.%lld.self_attn.bias_u"), K2("encoder.layers.%lld.self_attn.pos_bias_u"));
            ok = ok && copy_req_f32(dst_wf, la.att_v, D, &doc, payload, payload_bytes, K1("encoder.layers.%lld.self_attn.bias_v"), K2("encoder.layers.%lld.self_attn.pos_bias_v"));

            ok = ok && copy_req_f32(dst_wf, la.conv_norm,     D, &doc, payload, payload_bytes, K1("encoder.layers.%lld.norm_conv.weight"), NULL);
            ok = ok && copy_req_f32(dst_wf, la.conv_norm + D, D, &doc, payload, payload_bytes, K1("encoder.layers.%lld.norm_conv.bias"),   NULL);
            ok = ok && add_q8_req(spans, &n_spans, la.conv_pw1_blk, 2 * D * D, &doc, payload, payload_bytes, K1("encoder.layers.%lld.conv.pointwise_conv1.weight"), NULL);
            ok = ok && copy_opt_f32(dst_wf, la.conv_bpw1, 2 * D, req_b, &doc, payload, payload_bytes, K1("encoder.layers.%lld.conv.pointwise_conv1.bias"), NULL);
            ok = ok && copy_req_f32(dst_wf, la.conv_dw_w, D * K, &doc, payload, payload_bytes, K1("encoder.layers.%lld.conv.depthwise_conv.weight"), NULL);
            ok = ok && copy_opt_f32(dst_wf, la.conv_dw_b, D, req_b, &doc, payload, payload_bytes, K1("encoder.layers.%lld.conv.depthwise_conv.bias"), NULL);

            ok = ok && copy_req_f32(dst_wf, la.conv_bn + 0 * D, D, &doc, payload, payload_bytes, K1("encoder.layers.%lld.conv.norm.running_mean"), K2("encoder.layers.%lld.conv.batch_norm.running_mean"));
            ok = ok && copy_req_f32(dst_wf, la.conv_bn + 1 * D, D, &doc, payload, payload_bytes, K1("encoder.layers.%lld.conv.norm.running_var"),  K2("encoder.layers.%lld.conv.batch_norm.running_var"));
            ok = ok && copy_req_f32(dst_wf, la.conv_bn + 2 * D, D, &doc, payload, payload_bytes, K1("encoder.layers.%lld.conv.norm.weight"),       K2("encoder.layers.%lld.conv.batch_norm.weight"));
            ok = ok && copy_req_f32(dst_wf, la.conv_bn + 3 * D, D, &doc, payload, payload_bytes, K1("encoder.layers.%lld.conv.norm.bias"),         K2("encoder.layers.%lld.conv.batch_norm.bias"));

            ok = ok && add_q8_req(spans, &n_spans, la.conv_pw2_blk, D * D, &doc, payload, payload_bytes, K1("encoder.layers.%lld.conv.pointwise_conv2.weight"), NULL);
            ok = ok && copy_opt_f32(dst_wf, la.conv_bpw2, D, req_b, &doc, payload, payload_bytes, K1("encoder.layers.%lld.conv.pointwise_conv2.bias"), NULL);

            ok = ok && copy_req_f32(dst_wf, la.ff2_norm,     D, &doc, payload, payload_bytes, K1("encoder.layers.%lld.norm_feed_forward2.weight"), NULL);
            ok = ok && copy_req_f32(dst_wf, la.ff2_norm + D, D, &doc, payload, payload_bytes, K1("encoder.layers.%lld.norm_feed_forward2.bias"),   NULL);
            ok = ok && add_q8_req(spans, &n_spans, la.ff2_w1_blk, H * D, &doc, payload, payload_bytes, K1("encoder.layers.%lld.feed_forward2.linear1.weight"), NULL);
            ok = ok && copy_opt_f32(dst_wf, la.ff2_b1, H, req_b, &doc, payload, payload_bytes, K1("encoder.layers.%lld.feed_forward2.linear1.bias"), NULL);
            ok = ok && add_q8_req(spans, &n_spans, la.ff2_w2_blk, D * H, &doc, payload, payload_bytes, K1("encoder.layers.%lld.feed_forward2.linear2.weight"), NULL);
            ok = ok && copy_opt_f32(dst_wf, la.ff2_b2, D, req_b, &doc, payload, payload_bytes, K1("encoder.layers.%lld.feed_forward2.linear2.bias"), NULL);

            ok = ok && copy_req_f32(dst_wf, la.out_norm,     D, &doc, payload, payload_bytes, K1("encoder.layers.%lld.norm_out.weight"), NULL);
            ok = ok && copy_req_f32(dst_wf, la.out_norm + D, D, &doc, payload, payload_bytes, K1("encoder.layers.%lld.norm_out.bias"),   NULL);
            #undef K1
            #undef K2
        }

        coax_t_Pq8DecAt dec = pq8_parakeet_dec_at(arch);
        int64_t P = arch.pred_dim, J = arch.joint_dim, V = arch.vocab_size;
        ok = ok && add_q8_req(spans, &n_spans, dec.embed_blk, (V + 1) * P, &doc, payload, payload_bytes, "decoder.embedding.weight", "decoder.prediction.embed.weight");
        for (int64_t pl = 0; pl < arch.pred_layers && ok; pl++) {
            char k1[160], k2[160];
            int64_t wb = dec.lstm_w_base_blk + pl * (2 * dec.lstm_gate_blocks);
            int64_t bb = dec.lstm_b_base + pl * (8 * P);
            snprintf(k1, sizeof k1, "decoder.lstm.weight_ih_l%lld", (long long)pl);
            snprintf(k2, sizeof k2, "decoder.prediction.dec_rnn.lstm.weight_ih_l%lld", (long long)pl);
            ok = ok && add_q8_req(spans, &n_spans, wb, 4 * P * P, &doc, payload, payload_bytes, k1, k2);
            snprintf(k1, sizeof k1, "decoder.lstm.weight_hh_l%lld", (long long)pl);
            snprintf(k2, sizeof k2, "decoder.prediction.dec_rnn.lstm.weight_hh_l%lld", (long long)pl);
            ok = ok && add_q8_req(spans, &n_spans, wb + dec.lstm_gate_blocks, 4 * P * P, &doc, payload, payload_bytes, k1, k2);
            snprintf(k1, sizeof k1, "decoder.lstm.bias_ih_l%lld", (long long)pl);
            snprintf(k2, sizeof k2, "decoder.prediction.dec_rnn.lstm.bias_ih_l%lld", (long long)pl);
            ok = ok && copy_req_f32(dst_wf, bb, 4 * P, &doc, payload, payload_bytes, k1, k2);
            snprintf(k1, sizeof k1, "decoder.lstm.bias_hh_l%lld", (long long)pl);
            snprintf(k2, sizeof k2, "decoder.prediction.dec_rnn.lstm.bias_hh_l%lld", (long long)pl);
            ok = ok && copy_req_f32(dst_wf, bb + 4 * P, 4 * P, &doc, payload, payload_bytes, k1, k2);
        }
        ok = ok && add_q8_req(spans, &n_spans, dec.pred_w_blk, J * P,          &doc, payload, payload_bytes, "decoder.decoder_projector.weight", "joint.pred.weight");
        ok = ok && copy_req_f32(dst_wf, dec.pred_b, J,                         &doc, payload, payload_bytes, "decoder.decoder_projector.bias",   "joint.pred.bias");
        ok = ok && add_q8_req(spans, &n_spans, dec.enc_w_blk,  J * D,          &doc, payload, payload_bytes, "encoder_projector.weight",         "joint.enc.weight");
        ok = ok && copy_req_f32(dst_wf, dec.enc_b,  J,                         &doc, payload, payload_bytes, "encoder_projector.bias",           "joint.enc.bias");
        ok = ok && add_q8_req(spans, &n_spans, dec.head_w_blk, dec.outputs * J, &doc, payload, payload_bytes, "joint.head.weight",                "joint.joint_net.2.weight");
        ok = ok && copy_req_f32(dst_wf, dec.head_b, dec.outputs,               &doc, payload, payload_bytes, "joint.head.bias",                  "joint.joint_net.2.bias");
        if (!ok) return 1;
    }

    if (!run_quant_spans(spans, n_spans, dst_wc, dst_ws)) {
        fprintf(stderr, "error: block-32 symmetric INT8 quantization failed\n");
        return 1;
    }

    /* Re-admit complete .pq8 image under #authority before writing to disk! */
    coax_t_Pq8Header check_hdr = {0};
    if (pq8_admit_header((coax_rv_u8){ out_buf, 128 }, hdr.total_bytes, (coax_v_t_Pq8Header){ &check_hdr, 1 }) != COAX_Pq8Status_ok ||
        pq8_admit_vocab_table((coax_rv_u8){ out_buf + hdr.vocab_off, hdr.vocab_bytes }, arch.vocab_size, (coax_v_string){ pieces, arch.vocab_size }) != COAX_Pq8Status_ok ||
        pq8_validate_blocks((coax_rv_s8){ dst_wc, hdr.q8_blocks * 32 }, (coax_rv_u16){ dst_ws, hdr.q8_blocks }) != COAX_Pq8Status_ok) {
        fprintf(stderr, "error: #authority self-admission failed on quantized .pq8 image\n");
        return 1;
    }

    FILE *fp = fopen(out_path, "wb");
    if (!fp || fwrite(out_buf, 1, (size_t)hdr.total_bytes, fp) != (size_t)hdr.total_bytes || fclose(fp) != 0) {
        fprintf(stderr, "error: failed writing %s\n", out_path);
        return 1;
    }

    print_manifest_json(out_path, out_buf, (size_t)hdr.total_bytes);

    free(spans);
    free(out_buf);
    free(pieces);
    free(v_str_buf);
    free(jnodes);
    munmap(m_ptr, m_len);
    munmap(t_ptr, t_len);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 3 && strcmp(argv[1], "digest") == 0) {
        return cmd_digest(argv[2]);
    }
    if (argc == 5 && strcmp(argv[1], "quantize") == 0) {
        return cmd_quantize(argv[2], argv[3], argv[4]);
    }
    fprintf(stderr, "usage:\n  %s quantize <110m|0.6b-v3|nemotron-0.6b> <model_dir> <out.pq8>\n  %s digest <file>\n", argv[0], argv[0]);
    return 2;
}
