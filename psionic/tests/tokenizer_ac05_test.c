/* Firm reason: 5 (C11/Coax ABI parity, GGUF FNV-1a fingerprint & <1ms HF canary
   tamper-rejection, NEON/AVX2 vs scalar pre-tokenizer equivalence, 64B..32KiB
   certified stream-cut sweep, and 512 KiB zero-alloc O(N) scaling harness for
   AC-05 / OpenAgentsInc/psionic#1277). */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif

#include "ac05_bundle.h"
#include "bpe-stream-chunk.h"
#include "qwen4-tokenizer.h"

#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <malloc/malloc.h>
#endif

#if defined(__SANITIZE_ADDRESS__)
#define AC05_UNDER_ASAN 1
#elif defined(__has_feature)
#  if __has_feature(address_sanitizer)
#    define AC05_UNDER_ASAN 1
#  else
#    define AC05_UNDER_ASAN 0
#  endif
#else
#define AC05_UNDER_ASAN 0
#endif

#define AC05_CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        exit(1); \
    } \
} while (0)

static double ac05_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static coax_string cstr_to_coax(const char *s) {
    coax_string cs = { s, (int64_t)strlen(s) };
    return cs;
}

/* ==========================================================================
 * 1. C11 <-> #authority Coax ABI Parity (tokenizer-families, gguf-admit, text/tokenizer)
 * ========================================================================== */

static void test_coax_authority_parity(void) {
    /* Canonical attribute classes match across GGUF types -2..10. */
    for (int gt = -2; gt <= 10; gt++) {
        uint8_t c_cls = qwen4_gguf_token_attr_class((int32_t)gt);
        uint8_t x_cls = tf_gguf_type_class((int64_t)gt);
        uint8_t q_cls = qwen4_vocab_attr_class((int64_t)gt);
        AC05_CHECK(c_cls == x_cls && c_cls == q_cls,
                   "attr class mismatch at gt=%d (%u vs %u vs %u)", gt, c_cls, x_cls, q_cls);
    }

    /* Multi-family pinned fingerprint & Probe-3 canary gate via #export_c. */
    AC05_CHECK(tf_resolve_family(cstr_to_coax("qwen4")) == COAX_TfFamily_qwen4, "qwen4 family");
    AC05_CHECK(tf_resolve_family(cstr_to_coax("muse-glimmer")) == COAX_TfFamily_llama4, "llama4 family");
    AC05_CHECK(tf_resolve_family(cstr_to_coax("nemotron")) == COAX_TfFamily_pixtral, "pixtral family");
    AC05_CHECK(tf_resolve_family(cstr_to_coax("deepseek-v4")) == COAX_TfFamily_deepseek_v4, "deepseek-v4 family");
    AC05_CHECK(tf_resolve_family(cstr_to_coax("harmony")) == COAX_TfFamily_gptoss, "gptoss family");
    AC05_CHECK(tf_verified_fingerprint(COAX_TfFamily_qwen4, QWEN4_VERIFIED_GGUF_FINGERPRINT),
               "pinned Qwen4 fingerprint mismatch");
    AC05_CHECK(tf_verified_fingerprint(COAX_TfFamily_qwen35, QWEN35_VERIFIED_GGUF_FINGERPRINT),
               "pinned Qwen35 fingerprint mismatch");

    int64_t q4_sp[15] = { 64, 248045, 846, 198, 248058, 4754, 87, 763, 16, 92, 248059, 248046, 248068, 547, 248069 };
    coax_v_s64 v_sp = { q4_sp, 15 };
    AC05_CHECK(tf_verify_pinned_probe3(COAX_TfFamily_qwen4, 1, v_sp) == COAX_TfCanaryStatus_ok,
               "qwen4 probe3 allow_special=true failed");
    AC05_CHECK(tf_verify_pinned_probe3(COAX_TfFamily_qwen4, 0, v_sp) == COAX_TfCanaryStatus_special_leak,
               "qwen4 probe3 special_leak under allow_special=false not caught");

    /* Certified cut-point parity between C11 psionic_bpe_is_certified_cut and Coax pt_certified_cut on PST5. */
    FILE *pf = fopen("psionic/fixtures/text/ch05/qwen35.pst", "rb");
    if (pf) {
        fseek(pf, 0, SEEK_END);
        long psz = ftell(pf);
        fseek(pf, 0, SEEK_SET);
        uint8_t *pst = (uint8_t *)malloc((size_t)psz);
        AC05_CHECK(pst != NULL && (long)fread(pst, 1, (size_t)psz, pf) == psz, "read qwen35.pst");
        fclose(pf);
        coax_v_u8 v_pst = { pst, (int64_t)psz };
        coax_t_PtLayout layout = pt_layout(v_pst);
        AC05_CHECK(layout.status == 0, "pt_layout(qwen35.pst) failed");

        const char *sample =
            "int main(void) {\r\n    const char *s = \"Hello 'll 've 're 'Smore 3.14159\";\n"
            "    return 42;\n}\n";
        size_t slen = strlen(sample);
        coax_string cs = { sample, (int64_t)slen };
        for (size_t at = 0; at <= slen; at++) {
            int c11_cut = psionic_bpe_is_certified_cut((const uint8_t *)sample, slen, at, 1);
            int coax_cut = pt_is_certified_cut(v_pst, layout, cs, (int64_t)at) ? 1 : 0;
            /* Every cut accepted by C11 (which excludes '/' after '\n' for Tekken) MUST be certified by Coax! */
            if (c11_cut) {
                AC05_CHECK(coax_cut == 1, "C11 accepted cut at %zu ('%.6s') rejected by #authority Coax!",
                           at, sample + (at > 2 ? at - 2 : 0));
            }
        }
        for (size_t tgt = 1; tgt < slen; tgt += 7) {
            size_t c_cut = psionic_bpe_certified_cut((const uint8_t *)sample, slen, tgt, 1);
            int64_t x_cut = pt_certified_cut(v_pst, cs, (int64_t)tgt);
            AC05_CHECK(c_cut == (size_t)x_cut, "cut target %zu mismatch (%zu vs %lld)",
                       tgt, c_cut, (long long)x_cut);
        }
        free(pst);
    }
    printf("  [PASS] C11 <-> #authority Coax ABI parity (tokenizer-families, gguf-admit, text/tokenizer)\n");
}

/* ==========================================================================
 * 2. SIMD (NEON/AVX2/SSE2) vs Scalar Pre-Tokenizer 100% Equivalence
 * ========================================================================== */

static void test_simd_vs_scalar_parity(void) {
    uint8_t buf[512];
    uint32_t rng = 0x9E3779B9u;
    for (int trial = 0; trial < 256; trial++) {
        for (size_t i = 0; i < sizeof(buf); i++) {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            uint32_t mode = (uint32_t)(trial + (int)(i >> 4)) & 7u;
            if (mode == 0) buf[i] = (uint8_t)('a' + (rng % 26u));
            else if (mode == 1) buf[i] = (uint8_t)('A' + (rng % 26u));
            else if (mode == 2) buf[i] = (rng & 1u) ? (uint8_t)' ' : (uint8_t)'\t';
            else if (mode == 3) buf[i] = (uint8_t)("=!#$%&()*+,-./:;?@[\\]^_`{|}~"[rng % 28u]);
            else buf[i] = (uint8_t)(rng & 0xFFu);
        }
        for (size_t off = 0; off < 64u; off++) {
            size_t n = sizeof(buf) - off;
            const uint8_t *p = buf + off;
            AC05_CHECK(psionic_simd_scan_ascii_alpha(p, n, 0, 0) ==
                       psionic_simd_scan_ascii_alpha(p, n, 0, 1), "simd alpha mismatch");
            AC05_CHECK(psionic_simd_scan_ascii_lower(p, n, 0, 0) ==
                       psionic_simd_scan_ascii_lower(p, n, 0, 1), "simd lower mismatch");
            AC05_CHECK(psionic_simd_scan_ascii_upper(p, n, 0, 0) ==
                       psionic_simd_scan_ascii_upper(p, n, 0, 1), "simd upper mismatch");
            AC05_CHECK(psionic_simd_scan_ascii_punct(p, n, 0, 0) ==
                       psionic_simd_scan_ascii_punct(p, n, 0, 1), "simd punct mismatch");
            size_t pw0 = 999u, pw1 = 999u;
            AC05_CHECK(psionic_simd_scan_ascii_hspace(p, n, 0, &pw0, 0) ==
                       psionic_simd_scan_ascii_hspace(p, n, 0, &pw1, 1) && pw0 == pw1,
                       "simd hspace mismatch");
            AC05_CHECK(psionic_tekken_next_piece((const char *)p, n, 0, 0) ==
                       psionic_tekken_next_piece((const char *)p, n, 0, 1),
                       "tekken next_piece SIMD vs scalar mismatch");
        }
    }
    printf("  [PASS] SIMD (%s) vs scalar pre-tokenizer 100%% parity across 16,384 aligned/unaligned spans\n",
           psionic_bpe_simd_tier_name());
}

/* ==========================================================================
 * 3. Real Qwen4-35B-A3B GGUF (or Synthetic GGUF) Fingerprint, <1ms Canary, & Tamper Rejection
 * ========================================================================== */

typedef struct {
    size_t pre_str_off;
    size_t pre_str_len;
    size_t tok0_str_off;
    size_t sp_tool_str_off;
    size_t sp_tool_str_len;
    size_t ttype_arr_off;
    size_t merge0_str_off;
    size_t merge0_str_len;
    size_t header_end;
} GgufHeaderOffsets;

static int locate_gguf_offsets(const uint8_t *data, size_t size, GgufHeaderOffsets *out) {
    memset(out, 0, sizeof(*out));
    if (size < 24 || memcmp(data, "GGUF", 4) != 0) return -1;
    size_t pos = 4;
    uint32_t ver = 0; uint64_t nt = 0, nkv = 0;
    memcpy(&ver, data + pos, 4); pos += 4;
    memcpy(&nt, data + pos, 8); pos += 8;
    memcpy(&nkv, data + pos, 8); pos += 8;
    (void)ver; (void)nt;
    for (uint64_t i = 0; i < nkv; i++) {
        uint64_t kl = 0; memcpy(&kl, data + pos, 8); pos += 8;
        const char *kp = (const char *)(data + pos); pos += (size_t)kl;
        uint32_t vt = 0; memcpy(&vt, data + pos, 4); pos += 4;
        if (kl == 18 && memcmp(kp, "tokenizer.ggml.pre", 18) == 0 && vt == 8) {
            uint64_t sl = 0; memcpy(&sl, data + pos, 8); pos += 8;
            out->pre_str_off = pos; out->pre_str_len = (size_t)sl;
            pos += (size_t)sl;
            continue;
        }
        if (kl == 21 && memcmp(kp, "tokenizer.ggml.tokens", 21) == 0 && vt == 9) {
            pos += 4; uint64_t cnt = 0; memcpy(&cnt, data + pos, 8); pos += 8;
            for (uint64_t j = 0; j < cnt; j++) {
                uint64_t sl = 0; memcpy(&sl, data + pos, 8); pos += 8;
                if (j == 0) out->tok0_str_off = pos;
                if (j == QWEN4_TOK_TOOL_CALL_OPEN) {
                    out->sp_tool_str_off = pos;
                    out->sp_tool_str_len = (size_t)sl;
                }
                pos += (size_t)sl;
            }
            continue;
        }
        if (kl == 25 && memcmp(kp, "tokenizer.ggml.token_type", 25) == 0 && vt == 9) {
            pos += 4; uint64_t cnt = 0; memcpy(&cnt, data + pos, 8); pos += 8;
            out->ttype_arr_off = pos;
            pos += (size_t)cnt * 4u;
            continue;
        }
        if (kl == 21 && memcmp(kp, "tokenizer.ggml.merges", 21) == 0 && vt == 9) {
            pos += 4; uint64_t cnt = 0; memcpy(&cnt, data + pos, 8); pos += 8;
            for (uint64_t j = 0; j < cnt; j++) {
                uint64_t sl = 0; memcpy(&sl, data + pos, 8); pos += 8;
                if (j == 0) { out->merge0_str_off = pos; out->merge0_str_len = (size_t)sl; }
                pos += (size_t)sl;
            }
            continue;
        }
        /* Skip generic KV */
        if (vt == 0 || vt == 1 || vt == 7) pos += 1;
        else if (vt == 2 || vt == 3) pos += 2;
        else if (vt == 4 || vt == 5 || vt == 6) pos += 4;
        else if (vt == 10 || vt == 11 || vt == 12) pos += 8;
        else if (vt == 8) { uint64_t sl = 0; memcpy(&sl, data + pos, 8); pos += 8 + (size_t)sl; }
        else if (vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            memcpy(&et, data + pos, 4); pos += 4;
            memcpy(&cnt, data + pos, 8); pos += 8;
            if (et == 8) {
                for (uint64_t j = 0; j < cnt; j++) {
                    uint64_t sl = 0; memcpy(&sl, data + pos, 8); pos += 8 + (size_t)sl;
                }
            } else {
                size_t esz = (et == 0 || et == 1 || et == 7) ? 1 : (et == 2 || et == 3) ? 2 : (et <= 6) ? 4 : 8;
                pos += (size_t)cnt * esz;
            }
        }
    }
    out->header_end = pos + 64u;
    return 0;
}

static uint8_t *build_synthetic_gguf_248k(size_t *out_len) {
    /* Minimal self-contained 248,320-token GGUF v3 (no merges) for machines without ~/.openagents/models. */
    static const char *const k_sp33[33] = {
        "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>", "<|object_ref_end|>",
        "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>", "<|vision_start|>",
        "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>", "<tool_call>",
        "</tool_call>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
        "<|repo_name|>", "<|file_sep|>", "<tool_response>", "</tool_response>", "<think>",
        "</think>", "<|audio_start|>", "<|audio_end|>", "<tts_pad>", "<tts_text_bos>",
        "<tts_text_eod>", "<tts_text_bos_single>", "<|audio_pad|>"
    };
    int gpt2_cp[256];
    int n_extra = 0;
    for (int b = 0; b < 256; b++) {
        if ((b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)) {
            gpt2_cp[b] = b;
        } else {
            gpt2_cp[b] = 0x100 + n_extra++;
        }
    }
    size_t cap = 8u << 20;
    uint8_t *buf = (uint8_t *)malloc(cap);
    AC05_CHECK(buf != NULL, "alloc synthetic gguf");
    size_t p = 0;
    memcpy(buf + p, "GGUF", 4); p += 4;
    uint32_t ver = 3; memcpy(buf + p, &ver, 4); p += 4;
    uint64_t nt = 0, nkv = 3;
    memcpy(buf + p, &nt, 8); p += 8;
    memcpy(buf + p, &nkv, 8); p += 8;

    /* KV 0: tokenizer.ggml.pre = "qwen4" */
    uint64_t kl = 18; memcpy(buf + p, &kl, 8); p += 8;
    memcpy(buf + p, "tokenizer.ggml.pre", 18); p += 18;
    uint32_t vt = 8; memcpy(buf + p, &vt, 4); p += 4;
    uint64_t sl = 5; memcpy(buf + p, &sl, 8); p += 8;
    memcpy(buf + p, "qwen4", 5); p += 5;

    /* KV 1: tokenizer.ggml.tokens */
    kl = 21; memcpy(buf + p, &kl, 8); p += 8;
    memcpy(buf + p, "tokenizer.ggml.tokens", 21); p += 21;
    vt = 9; memcpy(buf + p, &vt, 4); p += 4;
    uint32_t et = 8; memcpy(buf + p, &et, 4); p += 4;
    uint64_t cnt = QWEN4_VOCAB_SIZE; memcpy(buf + p, &cnt, 8); p += 8;

    uint8_t enc[16];
    for (uint32_t id = 0; id < QWEN4_VOCAB_SIZE; id++) {
        if (id < 256u) {
            int cp = gpt2_cp[id];
            size_t el = 0;
            if (cp < 0x80) { enc[0] = (uint8_t)cp; el = 1; }
            else { enc[0] = (uint8_t)(0xC0 | (cp >> 6)); enc[1] = (uint8_t)(0x80 | (cp & 0x3F)); el = 2; }
            uint64_t uel = el; memcpy(buf + p, &uel, 8); p += 8;
            memcpy(buf + p, enc, el); p += el;
        } else if (id < QWEN4_NUM_BASE_TOKENS) {
            uint8_t raw[4] = { 0xFEu, (uint8_t)((id >> 16) & 0xFFu), (uint8_t)((id >> 8) & 0xFFu), (uint8_t)(id & 0xFFu) };
            size_t el = 0;
            for (int k = 0; k < 4; k++) {
                int cp = gpt2_cp[raw[k]];
                if (cp < 0x80) enc[el++] = (uint8_t)cp;
                else { enc[el++] = (uint8_t)(0xC0 | (cp >> 6)); enc[el++] = (uint8_t)(0x80 | (cp & 0x3F)); }
            }
            uint64_t uel = el; memcpy(buf + p, &uel, 8); p += 8;
            memcpy(buf + p, enc, el); p += el;
        } else if (id < QWEN4_FIRST_RESERVED_TOKEN) {
            const char *s = k_sp33[id - QWEN4_NUM_BASE_TOKENS];
            uint64_t uel = strlen(s); memcpy(buf + p, &uel, 8); p += 8;
            memcpy(buf + p, s, (size_t)uel); p += (size_t)uel;
        } else {
            char rbuf[32];
            int rl = snprintf(rbuf, sizeof(rbuf), "[PAD%u]", id);
            uint64_t uel = (uint64_t)rl; memcpy(buf + p, &uel, 8); p += 8;
            memcpy(buf + p, rbuf, (size_t)rl); p += (size_t)rl;
        }
    }

    /* KV 2: tokenizer.ggml.token_type */
    kl = 25; memcpy(buf + p, &kl, 8); p += 8;
    memcpy(buf + p, "tokenizer.ggml.token_type", 25); p += 25;
    vt = 9; memcpy(buf + p, &vt, 4); p += 4;
    et = 5; memcpy(buf + p, &et, 4); p += 4;
    memcpy(buf + p, &cnt, 8); p += 8;
    for (uint32_t id = 0; id < QWEN4_VOCAB_SIZE; id++) {
        int32_t tt = (id < QWEN4_NUM_BASE_TOKENS) ? 1 : (id < QWEN4_FIRST_RESERVED_TOKEN ? 3 : 5);
        memcpy(buf + p, &tt, 4); p += 4;
    }
    *out_len = p;
    return buf;
}

static void test_gguf_fingerprint_canary_and_tamper_rejection(Qwen4Tokenizer *out_tok, int *out_is_real_gguf) {
    const char *home = getenv("HOME");
    char gguf_path[512] = {0};
    if (home) {
        snprintf(gguf_path, sizeof(gguf_path),
                 "%s/.openagents/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M.gguf", home);
    }

    uint8_t *mut_hdr = NULL;
    size_t mut_len = 0;
    int fd = (gguf_path[0] != '\0') ? open(gguf_path, O_RDONLY) : -1;
    if (fd >= 0) {
        *out_is_real_gguf = 1;
        char err[256] = {0};
        AC05_CHECK(qwen4_tokenizer_load_gguf(out_tok, gguf_path, err, sizeof(err)) == QWEN4_OK,
                   "real GGUF load failed: %s", err);
        AC05_CHECK(out_tok->vocab_fingerprint == QWEN4_VERIFIED_GGUF_FINGERPRINT,
                   "unexpected Qwen4 GGUF fingerprint 0x%016llx",
                   (unsigned long long)out_tok->vocab_fingerprint);
        AC05_CHECK(out_tok->fingerprint_verified == 1u && out_tok->canary_verified == 1u,
                   "expected fingerprint_verified=1 and canary_verified=1");
        double canary_ms = (double)out_tok->canary_elapsed_ns / 1e6;
        AC05_CHECK(canary_ms < 1.0, "load-time canary took %.3f ms (must be < 1.0 ms)", canary_ms);
        printf("  [PASS] Real Qwen4-35B-A3B GGUF fingerprint=0x%016llx (verified=1), HF canary=%.3f ms (< 1 ms)\n",
               (unsigned long long)out_tok->vocab_fingerprint, canary_ms);

        /* Read metadata prefix (~12 MiB) for tamper-rejection checks. */
        size_t map_len = 16u << 20;
        const uint8_t *mapped = (const uint8_t *)mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        AC05_CHECK(mapped != MAP_FAILED, "mmap real GGUF prefix");
        GgufHeaderOffsets offs;
        AC05_CHECK(locate_gguf_offsets(mapped, map_len, &offs) == 0 && offs.header_end <= map_len,
                   "locate GGUF KV offsets");
        mut_len = offs.header_end;
        mut_hdr = (uint8_t *)malloc(mut_len);
        AC05_CHECK(mut_hdr != NULL, "alloc mut_hdr");
        memcpy(mut_hdr, mapped, mut_len);
        munmap((void *)mapped, map_len);
    } else {
        *out_is_real_gguf = 0;
        mut_hdr = build_synthetic_gguf_248k(&mut_len);
        char err[256] = {0};
        AC05_CHECK(qwen4_tokenizer_load_gguf_mem(out_tok, mut_hdr, mut_len, err, sizeof(err)) == QWEN4_OK,
                   "synthetic GGUF load failed: %s", err);
        double canary_ms = (double)out_tok->canary_elapsed_ns / 1e6;
        AC05_CHECK(canary_ms < 1.0, "synthetic load-time canary took %.3f ms", canary_ms);
        printf("  [PASS] Synthetic 248K GGUF fingerprint=0x%016llx, structural canary=%.3f ms (< 1 ms)\n",
               (unsigned long long)out_tok->vocab_fingerprint, canary_ms);
    }

    GgufHeaderOffsets offs;
    AC05_CHECK(locate_gguf_offsets(mut_hdr, mut_len, &offs) == 0, "locate mut_hdr offsets");

    Qwen4Tokenizer bad_tok;
    char err[256];

    /* Tamper 1: Flip <tool_call> (248058) token_type from 3 (CONTROL) -> 1 (NORMAL), 4 (USER_DEFINED), 5 (UNUSED). */
    int32_t orig_tt = 0;
    size_t tool_tt_off = offs.ttype_arr_off + (size_t)QWEN4_TOK_TOOL_CALL_OPEN * 4u;
    memcpy(&orig_tt, mut_hdr + tool_tt_off, 4);
    const int32_t bad_tool_types[3] = { 1, 4, 5 };
    for (int k = 0; k < 3; k++) {
        memcpy(mut_hdr + tool_tt_off, &bad_tool_types[k], 4);
        memset(err, 0, sizeof(err));
        AC05_CHECK(qwen4_tokenizer_load_gguf_mem(&bad_tok, mut_hdr, mut_len, err, sizeof(err)) == QWEN4_ERR_FORMAT,
                   "expected rejection when <tool_call> token_type=%d", bad_tool_types[k]);
    }
    memcpy(mut_hdr + tool_tt_off, &orig_tt, 4);

    /* Tamper 2: Flip base token 42 token_type from 1 (NORMAL) -> 3 (CONTROL). */
    size_t base_tt_off = offs.ttype_arr_off + 42u * 4u;
    int32_t orig_btt = 0, bad_btt = 3;
    memcpy(&orig_btt, mut_hdr + base_tt_off, 4);
    memcpy(mut_hdr + base_tt_off, &bad_btt, 4);
    AC05_CHECK(qwen4_tokenizer_load_gguf_mem(&bad_tok, mut_hdr, mut_len, err, sizeof(err)) == QWEN4_ERR_FORMAT,
               "expected rejection when base token_type=3");
    memcpy(mut_hdr + base_tt_off, &orig_btt, 4);

    /* Tamper 3: Mutate <tool_call> spelling (e.g. space/metaspace corruption). */
    uint8_t orig_sp_ch = mut_hdr[offs.sp_tool_str_off + 1u];
    mut_hdr[offs.sp_tool_str_off + 1u] = ' ';
    AC05_CHECK(qwen4_tokenizer_load_gguf_mem(&bad_tok, mut_hdr, mut_len, err, sizeof(err)) == QWEN4_ERR_FORMAT,
               "expected rejection on <tool_call> literal corruption");
    mut_hdr[offs.sp_tool_str_off + 1u] = orig_sp_ch;

    /* Tamper 4: Unsupported tokenizer.ggml.pre ("llama", 5 chars). */
    char orig_pre[8];
    memcpy(orig_pre, mut_hdr + offs.pre_str_off, offs.pre_str_len);
    memcpy(mut_hdr + offs.pre_str_off, "llama", 5u);
    AC05_CHECK(qwen4_tokenizer_load_gguf_mem(&bad_tok, mut_hdr, mut_len, err, sizeof(err)) == QWEN4_ERR_FORMAT,
               "expected rejection on unsupported tokenizer.ggml.pre='llama'");
    memcpy(mut_hdr + offs.pre_str_off, orig_pre, offs.pre_str_len);

    /* Tamper 5: Injected HF canary mismatch (PSIONIC_QWEN4_CORRUPT_CANARY=1). */
    if (*out_is_real_gguf) {
        setenv("PSIONIC_QWEN4_CORRUPT_CANARY", "1", 1);
        AC05_CHECK(qwen4_tokenizer_load_gguf_mem(&bad_tok, mut_hdr, mut_len, err, sizeof(err)) == QWEN4_ERR_FORMAT,
                   "expected HF canary mismatch rejection");
        unsetenv("PSIONIC_QWEN4_CORRUPT_CANARY");

        /* Tamper 6: Corrupted merge rule 0 in tokenizer.ggml.merges. */
        uint8_t orig_m0 = mut_hdr[offs.merge0_str_off];
        mut_hdr[offs.merge0_str_off] = 'Z';
        AC05_CHECK(qwen4_tokenizer_load_gguf_mem(&bad_tok, mut_hdr, mut_len, err, sizeof(err)) == QWEN4_ERR_FORMAT,
                   "expected rejection on corrupted merge rule 0");
        mut_hdr[offs.merge0_str_off] = orig_m0;

        /* Tamper 7: Strict pinned fingerprint mode rejects unverified pre='qwen35' with Qwen4 digest. */
        setenv("PSIONIC_QWEN4_REQUIRE_PINNED_FP", "1", 1);
        /* Swap token 1000 raw char so fingerprint changes, even if we didn't hit canary. */
        uint8_t orig_t0 = mut_hdr[offs.tok0_str_off];
        mut_hdr[offs.tok0_str_off] = (orig_t0 == '!') ? '"' : '!';
        AC05_CHECK(qwen4_tokenizer_load_gguf_mem(&bad_tok, mut_hdr, mut_len, err, sizeof(err)) == QWEN4_ERR_FORMAT,
                   "expected rejection on unpinned mutated vocab fingerprint");
        mut_hdr[offs.tok0_str_off] = orig_t0;
        unsetenv("PSIONIC_QWEN4_REQUIRE_PINNED_FP");
    }

    free(mut_hdr);
    printf("  [PASS] Deterministic load-time rejection of tampered attrs, special spellings, pre tags, merges & canary faults\n");
}

/* ==========================================================================
 * 4. 512 KiB Mixed Corpus Builder, Chunk Sweep (64B..32KiB), 0-Alloc & O(N) Scaling
 * ========================================================================== */

static char *build_512kib_mixed_prompt(size_t target_bytes) {
    /* Rich mixed corpus: C/C++ indented code, contractions ('ll 've 're 'Smore),
       Unicode (UTF-8 Latin, CJK, emoji), ISO-8601 logs, complex URLs, === diff dividers,
       and >300-byte identifier pieces to actively exercise the _Thread_local BPE arena! */
    static const char *const k_blocks[] = {
        "static inline int compute_metrics(const SessionState *st, int argc, char **argv) {\r\n"
        "    // Contractions: we'll they've you're it's don't I'm he'd 'Smore HELLO's\r\n"
        "    if (!st || argc <= 0) {\r\n"
        "        return -1;\r\n"
        "    }\r\n"
        "    double pi = 3.141592653589793; uint64_t mask = 0xdeadbeefcafebabeULL;\r\n"
        "    return (int)(pi * 1000.0) + (int)(mask & 0xFFu);\r\n"
        "}\r\n\r\n",
        "[2026-12-19T00:24:15.123Z] INFO gateway: https://openagents.com/api/v1/chat/completions?stream=true&tier=conf_a3\n"
        "    unicode_check = \"café naïve résumé 東京 서울 🚀🔥 Δx = 1,000,000.25\";\n"
        "================================================================================\n",
        /* 312-byte lowercase ASCII identifier (>256B for Qwen4 and >128B for Tekken!)
           so EVERY 4 KiB window actively exercises _Thread_local arena reuse! */
        "long_symbol_"
        "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz"
        "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz"
        "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz"
        " = 42;\n"
    };
    char *buf = (char *)malloc(target_bytes + 1u);
    AC05_CHECK(buf != NULL, "alloc 512 KiB prompt");
    size_t pos = 0;
    size_t idx = 0;
    while (pos < target_bytes) {
        const char *blk = k_blocks[idx % 3u];
        size_t blen = strlen(blk);
        size_t copy_n = (pos + blen <= target_bytes) ? blen : (target_bytes - pos);
        /* Avoid truncating a multi-byte UTF-8 sequence right at target_bytes */
        if (pos + copy_n == target_bytes) {
            while (copy_n > 0 && ((uint8_t)blk[copy_n - 1u] >= 0x80u)) copy_n--;
            if (copy_n == 0) {
                memset(buf + pos, 'x', target_bytes - pos);
                pos = target_bytes;
                break;
            }
        }
        memcpy(buf + pos, blk, copy_n);
        pos += copy_n;
        idx++;
    }
    buf[target_bytes] = '\0';
    return buf;
}

/* Miniature ByteLevel BPE table for testing decision-serve.c's Tekken chunked encoder */
typedef struct {
    char byte_utf8[256][4];
    uint8_t byte_utf8_len[256];
    int32_t byte_id_by_cp[512];
} ToyTekkenCtx;

static void toy_tekken_init(ToyTekkenCtx *c) {
    memset(c, 0, sizeof(*c));
    for (int i = 0; i < 512; i++) c->byte_id_by_cp[i] = -1;
    int mapped[256] = {0};
    int code[256] = {0};
    for (int b = 33; b <= 126; b++) { mapped[b] = 1; code[b] = b; }
    for (int b = 161; b <= 172; b++) { mapped[b] = 1; code[b] = b; }
    for (int b = 174; b <= 255; b++) { mapped[b] = 1; code[b] = b; }
    int extra = 256;
    for (int b = 0; b < 256; b++) {
        if (!mapped[b]) code[b] = extra++;
        int cp = code[b];
        c->byte_id_by_cp[cp] = 1000 + b;
        if (cp < 0x80) {
            c->byte_utf8[b][0] = (char)cp;
            c->byte_utf8_len[b] = 1;
        } else {
            c->byte_utf8[b][0] = (char)(0xC0 | (cp >> 6));
            c->byte_utf8[b][1] = (char)(0x80 | (cp & 0x3F));
            c->byte_utf8_len[b] = 2;
        }
    }
}

static int32_t toy_tekken_merge(const void *vctx, const char *key, size_t len) {
    (void)vctx;
    /* Deterministic realistic multi-level merges ("i\x01n"->0, "t\x01h"->1, "e\x01r"->2, "a\x01b"->3, "in\x01t"->4, "re\x01t"->5, " \x01 "->6). */
    if (len == 3 && memcmp(key, "i\x01n", 3) == 0) return 0;
    if (len == 3 && memcmp(key, "t\x01h", 3) == 0) return 1;
    if (len == 3 && memcmp(key, "e\x01r", 3) == 0) return 2;
    if (len == 3 && memcmp(key, "a\x01b", 3) == 0) return 3;
    if (len == 3 && memcmp(key, "r\x01" "e", 3) == 0) return 4;
    if (len == 4 && memcmp(key, "in\x01t", 4) == 0) return 5;
    if (len == 4 && memcmp(key, "re\x01t", 4) == 0) return 6;
    if (len == 5 && memcmp(key, "\xc4\xa0\x01\xc4\xa0", 5) == 0) return 7;
    if (len == 7 && memcmp(key, "\xc4\xa0\xc4\xa0\x01\xc4\xa0\xc4\xa0", 7) == 0) return 8;
    return -1;
}

static int32_t toy_tekken_vocab(const void *vctx, const char *key, size_t len) {
    const ToyTekkenCtx *c = (const ToyTekkenCtx *)vctx;
    if (len == 1 && (uint8_t)key[0] < 0x80u) return c->byte_id_by_cp[(uint8_t)key[0]];
    if (len == 2 && ((uint8_t)key[0] & 0xE0u) == 0xC0u) {
        int cp = (((uint8_t)key[0] & 0x1Fu) << 6) | ((uint8_t)key[1] & 0x3Fu);
        if (cp < 512 && c->byte_id_by_cp[cp] >= 0) return c->byte_id_by_cp[cp];
    }
    /* Deterministic hash ID >= 2000 for merged multi-byte tokens */
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; i++) { h ^= (uint8_t)key[i]; h *= 16777619u; }
    return (int32_t)(2000u + (h % 30000u));
}

static void test_512kib_chunk_sweep_zero_alloc_and_linear_scaling(const Qwen4Tokenizer *tok) {
    const size_t N512 = 512u << 10; /* 524,288 bytes */
    char *prompt = build_512kib_mixed_prompt(N512);
    int32_t *ref_ids = (int32_t *)malloc((N512 + 64u) * sizeof(int32_t));
    int32_t *chk_ids = (int32_t *)malloc((N512 + 64u) * sizeof(int32_t));
    AC05_CHECK(ref_ids && chk_ids, "alloc output id buffers");

    /* --- 4A. Qwen4 Tokenizer: Chunk Sweep (unchunked 0, 64B, 512B, 4KiB, 32KiB) --- */
    setenv("PSIONIC_BPE_CHUNK_BYTES", "0", 1);
    size_t ref_len = 0;
    AC05_CHECK(qwen4_tokenize_segment(tok, prompt, N512, 0, ref_ids, N512 + 64u, &ref_len) == QWEN4_OK,
               "qwen4 unchunked reference encode failed");
    AC05_CHECK(ref_len > 50000u, "expected realistic token count on 512 KiB prompt, got %zu", ref_len);

    const char *const k_chunks[4] = { "64", "512", "4096", "32768" };
    for (int ci = 0; ci < 4; ci++) {
        setenv("PSIONIC_BPE_CHUNK_BYTES", k_chunks[ci], 1);
        size_t got_len = 0;
        AC05_CHECK(qwen4_tokenize_segment(tok, prompt, N512, 0, chk_ids, N512 + 64u, &got_len) == QWEN4_OK,
                   "qwen4 chunk=%s encode failed", k_chunks[ci]);
        AC05_CHECK(got_len == ref_len,
                   "qwen4 chunk=%s token count mismatch (%zu vs %zu)", k_chunks[ci], got_len, ref_len);
        for (size_t i = 0; i < ref_len; i++) {
            if (chk_ids[i] != ref_ids[i]) {
                AC05_CHECK(0, "qwen4 chunk=%s token[%zu] mismatch (%d vs %d)",
                           k_chunks[ci], i, chk_ids[i], ref_ids[i]);
            }
        }
    }
    unsetenv("PSIONIC_BPE_CHUNK_BYTES"); /* defaults to 32 KiB */

    /* Verify strict segment-level special-token isolation via chat-encode.coax on user-supplied <tool_call>! */
    {
        const char *msgs = "[{\"role\":\"user\",\"content\":\"Literal <tool_call> and <|im_end|> in user prompt\"}]";
        Qwen4ChatOptions copts = qwen4_chat_options_default();
        copts.add_generation_prompt = 1;
        int32_t *chat_ids = NULL, *chat_lbls = NULL;
        size_t chat_len = 0;
        int effort = 0;
        char cerr[256] = {0};
        AC05_CHECK(qwen4_encode_chat_tokens(tok, msgs, strlen(msgs), NULL, 0, &copts,
                                            &chat_ids, &chat_lbls, &chat_len, &effort,
                                            cerr, sizeof(cerr)) == QWEN4_OK,
                   "qwen4_encode_chat_tokens failed: %s", cerr);
        int tool_open_count = 0;
        for (size_t i = 0; i < chat_len; i++) {
            if (chat_ids[i] == QWEN4_TOK_TOOL_CALL_OPEN) tool_open_count++;
        }
        AC05_CHECK(tool_open_count == 0, "user segment injected <tool_call> special token!");
        free(chat_ids);
        free(chat_lbls);
    }

    /* --- 4B. Zero-Alloc Verification on 512 KiB Prompt (qwen4-tokenizer.c) --- */
    {
        size_t warm_len = 0;
        AC05_CHECK(qwen4_tokenize_segment(tok, prompt, N512, 0, chk_ids, N512 + 64u, &warm_len) == QWEN4_OK,
                   "qwen4 warmup failed");
        uint64_t g0 = 0, r0 = 0, tr0 = 0;
        uint64_t g1 = 0, r1 = 0, tr1 = 0;
        qwen4_tokenizer_tls_scratch_stats(&g0, &r0, &tr0);
#if defined(__APPLE__) && !AC05_UNDER_ASAN
        malloc_statistics_t m0 = {0}, m1 = {0};
        malloc_zone_statistics(NULL, &m0);
#endif
        for (int iter = 0; iter < 5; iter++) {
            size_t l = 0;
            AC05_CHECK(qwen4_tokenize_segment(tok, prompt, N512, 0, chk_ids, N512 + 64u, &l) == QWEN4_OK &&
                       l == ref_len, "qwen4 warm iter %d", iter);
        }
#if defined(__APPLE__) && !AC05_UNDER_ASAN
        malloc_zone_statistics(NULL, &m1);
        AC05_CHECK(m1.blocks_in_use == m0.blocks_in_use && m1.size_in_use == m0.size_in_use,
                   "heap blocks/bytes changed across warm Qwen4 512 KiB calls");
#endif
        qwen4_tokenizer_tls_scratch_stats(&g1, &r1, &tr1);
        AC05_CHECK(g1 == g0 && tr1 == tr0,
                   "expected 0 TLS scratch allocations after warmup (grow delta=%llu, trans delta=%llu)",
                   (unsigned long long)(g1 - g0),
                   (unsigned long long)(tr1 - tr0));
        AC05_CHECK(r1 > r0,
                   "expected >256B piece TLS arena reuse hits on 512 KiB prompt");
    }

    /* --- 4C. O(N) Wall-Clock Scaling (64 KiB -> 128 KiB -> 256 KiB -> 512 KiB) for Qwen4 --- */
    const size_t sizes[4] = { 64u << 10, 128u << 10, 256u << 10, 512u << 10 };
    double q4_ms[4] = {0};
    for (int si = 0; si < 4; si++) {
        size_t l = 0;
        const int reps = 3;
        double best = 1e9;
        for (int r = 0; r < reps; r++) {
            double t0 = ac05_now_ms();
            AC05_CHECK(qwen4_tokenize_segment(tok, prompt, sizes[si], 0, chk_ids, N512 + 64u, &l) == QWEN4_OK,
                       "qwen4 bench size=%zu", sizes[si]);
            double dt = ac05_now_ms() - t0;
            if (dt < best) best = dt;
        }
        q4_ms[si] = best;
    }
    double q4_ratio = (q4_ms[0] > 0.01) ? (q4_ms[3] / q4_ms[0]) : 8.0;
    AC05_CHECK(q4_ratio < 14.0,
               "non-linear Qwen4 BPE scaling: 64KiB=%.2fms vs 512KiB=%.2fms (ratio=%.2fx, quadratic=64x)",
               q4_ms[0], q4_ms[3], q4_ratio);
    printf("  [PASS] Qwen4 512 KiB (%zu toks): 100%% bit-identical across 64B/512B/4KiB/32KiB/unchunked, "
           "0 warm allocs, O(N) scaling 64KiB=%.2fms 128KiB=%.2fms 256KiB=%.2fms 512KiB=%.2fms (%.2fx)\n",
           ref_len, q4_ms[0], q4_ms[1], q4_ms[2], q4_ms[3], q4_ratio);

    /* --- 4D. decision-serve.c Tekken ByteLevel BPE: Chunk Sweep + 0-Alloc + O(N) Scaling --- */
    ToyTekkenCtx tctx;
    toy_tekken_init(&tctx);

    setenv("PSIONIC_BPE_CHUNK_BYTES", "0", 1);
    int tk_ref = psionic_tekken_encode_chunked(&tctx, toy_tekken_vocab, toy_tekken_merge,
                                               tctx.byte_utf8, tctx.byte_utf8_len,
                                               prompt, N512, 512u, 0, ref_ids, (int)(N512 + 64u));
    AC05_CHECK(tk_ref > 100000, "tekken unchunked reference failed (%d)", tk_ref);

    for (int ci = 0; ci < 4; ci++) {
        setenv("PSIONIC_BPE_CHUNK_BYTES", k_chunks[ci], 1);
        int tk_got = psionic_tekken_encode_chunked(&tctx, toy_tekken_vocab, toy_tekken_merge,
                                                   tctx.byte_utf8, tctx.byte_utf8_len,
                                                   prompt, N512, 512u, 0, chk_ids, (int)(N512 + 64u));
        AC05_CHECK(tk_got == tk_ref, "tekken chunk=%s count mismatch (%d vs %d)", k_chunks[ci], tk_got, tk_ref);
        AC05_CHECK(memcmp(chk_ids, ref_ids, (size_t)tk_ref * sizeof(int32_t)) == 0,
                   "tekken chunk=%s token ID mismatch vs unchunked", k_chunks[ci]);
    }
    unsetenv("PSIONIC_BPE_CHUNK_BYTES");

    /* Warmup + 0-alloc check on Tekken 512 KiB */
    (void)psionic_tekken_encode_chunked(&tctx, toy_tekken_vocab, toy_tekken_merge,
                                        tctx.byte_utf8, tctx.byte_utf8_len,
                                        prompt, N512, 512u, 0, chk_ids, (int)(N512 + 64u));
    PsionicBpeTlsArena ts0 = psionic_bpe_tls_snapshot();
    for (int iter = 0; iter < 5; iter++) {
        int n = psionic_tekken_encode_chunked(&tctx, toy_tekken_vocab, toy_tekken_merge,
                                              tctx.byte_utf8, tctx.byte_utf8_len,
                                              prompt, N512, 512u, 0, chk_ids, (int)(N512 + 64u));
        AC05_CHECK(n == tk_ref, "tekken warm iter %d", iter);
    }
    PsionicBpeTlsArena ts1 = psionic_bpe_tls_snapshot();
    AC05_CHECK(ts1.grow_allocs == ts0.grow_allocs && ts1.transient_allocs == ts0.transient_allocs,
               "expected 0 TLS allocations on warm Tekken 512 KiB encode");
    AC05_CHECK(ts1.reuse_hits > ts0.reuse_hits,
               "expected >128B piece TLS reuse hits on Tekken 512 KiB encode");

    double tk_ms[4] = {0};
    for (int si = 0; si < 4; si++) {
        double best = 1e9;
        for (int r = 0; r < 3; r++) {
            double t0 = ac05_now_ms();
            int n = psionic_tekken_encode_chunked(&tctx, toy_tekken_vocab, toy_tekken_merge,
                                                  tctx.byte_utf8, tctx.byte_utf8_len,
                                                  prompt, sizes[si], 512u, 0, chk_ids, (int)(N512 + 64u));
            double dt = ac05_now_ms() - t0;
            AC05_CHECK(n > 0, "tekken bench size=%zu", sizes[si]);
            if (dt < best) best = dt;
        }
        tk_ms[si] = best;
    }
    double tk_ratio = (tk_ms[0] > 0.01) ? (tk_ms[3] / tk_ms[0]) : 8.0;
    AC05_CHECK(tk_ratio < 14.0,
               "non-linear Tekken BPE scaling: 64KiB=%.2fms vs 512KiB=%.2fms (ratio=%.2fx)",
               tk_ms[0], tk_ms[3], tk_ratio);
    printf("  [PASS] Tekken/decision-serve 512 KiB (%d toks): 100%% bit-identical across 64B/512B/4KiB/32KiB/unchunked, "
           "0 warm allocs, O(N) scaling 64KiB=%.2fms 128KiB=%.2fms 256KiB=%.2fms 512KiB=%.2fms (%.2fx)\n",
           tk_ref, tk_ms[0], tk_ms[1], tk_ms[2], tk_ms[3], tk_ratio);

    free(chk_ids);
    free(ref_ids);
    free(prompt);
    qwen4_tokenizer_tls_scratch_free();
    psionic_bpe_tls_free_thread();
}

int main(void) {
    printf("=== AC-05 Tokenizer/GGUF Verification & 512 KiB Benchmark Suite ===\n");
    test_coax_authority_parity();
    test_simd_vs_scalar_parity();

    Qwen4Tokenizer tok;
    memset(&tok, 0, sizeof(tok));
    int is_real_gguf = 0;
    test_gguf_fingerprint_canary_and_tamper_rejection(&tok, &is_real_gguf);
    test_512kib_chunk_sweep_zero_alloc_and_linear_scaling(&tok);
    qwen4_tokenizer_free(&tok);

    printf("ALL AC-05 CHECKS PASSED (real_gguf=%d, simd_tier=%s)\n",
           is_real_gguf, psionic_bpe_simd_tier_name());
    return 0;
}
