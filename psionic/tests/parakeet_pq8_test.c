/* Firm reason: 2 (native C11/Metal/NEON end-to-end verification and benchmark harness for psionic_parakeet_open_pq8 and psionic_incremental_open_pq8) */
#define _POSIX_C_SOURCE 200809L
#ifdef __APPLE__
#define _DARWIN_C_SOURCE 1
#endif
#include "psionic-parakeet.h"
#include "parakeet-runtime.h"
#include <ctype.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef struct psionic_incremental psionic_incremental;
typedef struct {
    void *handle;
    psionic_incremental *(*open_pq8)(const char *, int, char *, int64_t);
    int (*reset)(psionic_incremental *, uint64_t);
    int (*push)(psionic_incremental *, uint64_t, uint64_t, const float *, int64_t, int);
    int (*push_features)(psionic_incremental *, uint64_t, uint64_t, const float *, int64_t, int);
    int64_t (*text)(psionic_incremental *, uint64_t, uint8_t *, int64_t);
    int (*info)(psionic_incremental *, int64_t[6]);
    int (*drain)(psionic_incremental *, double);
    int (*resume)(psionic_incremental *);
    int64_t (*bg_drain_count)(psionic_incremental *);
    int64_t (*clean_mmap_bytes)(psionic_incremental *);
    const char *(*error)(psionic_incremental *);
    void (*close_fn)(psionic_incremental *);
} inc_api;

static double mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double percentile_sorted(const double *sorted, int n, double p) {
    if (n <= 0) return 0.0;
    int idx = (int)ceil((p / 100.0) * (double)n) - 1;
    if (idx < 0) idx = 0;
    if (idx >= n) idx = n - 1;
    return sorted[idx];
}

static int write_file_all(const char *path, const void *buf, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    int ok = fwrite(buf, 1, n, f) == n;
    return fclose(f) == 0 && ok;
}

static uint8_t *read_file_all(const char *path, size_t *out_n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    uint8_t *buf = malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return NULL;
    }
    buf[sz] = 0;
    fclose(f);
    if (out_n) *out_n = (size_t)sz;
    return buf;
}

static float *load_pcm16le(const char *path, int64_t *out_samples) {
    size_t n = 0;
    uint8_t *raw = read_file_all(path, &n);
    if (!raw || (n % 2) != 0) { free(raw); return NULL; }
    int64_t samples = (int64_t)(n / 2);
    float *pcm = malloc((size_t)samples * sizeof(float));
    if (!pcm) { free(raw); return NULL; }
    for (int64_t i = 0; i < samples; i++) {
        int16_t s = (int16_t)((uint16_t)raw[2 * i] | ((uint16_t)raw[2 * i + 1] << 8));
        pcm[i] = (float)s / 32768.0f;
    }
    free(raw);
    *out_samples = samples;
    return pcm;
}

/* UTF-8 codepoint decode + basic Latin/Cyrillic/Greek casefold for multilingual WER/CER */
static uint32_t next_cp(const char **p) {
    const unsigned char *s = (const unsigned char *)*p;
    if (!*s) return 0;
    uint32_t cp = 0;
    if (s[0] < 0x80) { cp = s[0]; *p += 1; }
    else if ((s[0] & 0xe0) == 0xc0 && (s[1] & 0xc0) == 0x80) {
        cp = ((uint32_t)(s[0] & 0x1f) << 6) | (uint32_t)(s[1] & 0x3f);
        *p += 2;
    } else if ((s[0] & 0xf0) == 0xe0 && (s[1] & 0xc0) == 0x80 && (s[2] & 0xc0) == 0x80) {
        cp = ((uint32_t)(s[0] & 0x0f) << 12) | ((uint32_t)(s[1] & 0x3f) << 6) | (uint32_t)(s[2] & 0x3f);
        *p += 3;
    } else if ((s[0] & 0xf8) == 0xf0 && (s[1] & 0xc0) == 0x80 && (s[2] & 0xc0) == 0x80 && (s[3] & 0xc0) == 0x80) {
        cp = ((uint32_t)(s[0] & 0x07) << 18) | ((uint32_t)(s[1] & 0x3f) << 12) | ((uint32_t)(s[2] & 0x3f) << 6) | (uint32_t)(s[3] & 0x3f);
        *p += 4;
    } else {
        cp = s[0];
        *p += 1;
    }
    if (cp >= 'A' && cp <= 'Z') cp += 32;
    else if (cp >= 0x00C0 && cp <= 0x00DE && cp != 0x00D7) cp += 32;
    else if (cp >= 0x0100 && cp <= 0x017E && (cp % 2) == 0 && cp != 0x0130) cp += 1;
    else if (cp >= 0x0391 && cp <= 0x03AB && cp != 0x03A2) cp += 32;
    else if (cp >= 0x0410 && cp <= 0x042F) cp += 32;
    else if (cp == 0x0401) cp = 0x0451;
    else if (cp == 0x0404) cp = 0x0454;
    else if (cp == 0x0406) cp = 0x0456;
    else if (cp == 0x0407) cp = 0x0457;
    else if (cp == 0x2019) cp = '\'';
    return cp;
}

static int is_word_cp(uint32_t cp) {
    if ((cp >= 'a' && cp <= 'z') || (cp >= '0' && cp <= '9') || cp == '\'') return 1;
    if (cp >= 0x00C0 && cp <= 0x02AF) return 1;
    if (cp >= 0x0370 && cp <= 0x052F) return 1;
    return 0;
}

static int norm_cps(const char *s, uint32_t *out, int cap) {
    int n = 0;
    int in_space = 1;
    const char *p = s;
    while (*p) {
        uint32_t cp = next_cp(&p);
        if (!cp) break;
        if (is_word_cp(cp)) {
            if (n < cap) out[n++] = cp;
            in_space = 0;
        } else if (!in_space) {
            if (n < cap) out[n++] = ' ';
            in_space = 1;
        }
    }
    if (n > 0 && out[n - 1] == ' ') n--;
    return n;
}

static int edit_dist_u32(const uint32_t *a, int na, const uint32_t *b, int nb) {
    int *dp = malloc((size_t)(nb + 1) * sizeof(int));
    int *nx = malloc((size_t)(nb + 1) * sizeof(int));
    for (int j = 0; j <= nb; j++) dp[j] = j;
    for (int i = 1; i <= na; i++) {
        nx[0] = i;
        for (int j = 1; j <= nb; j++) {
            int cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
            int del = dp[j] + 1;
            int ins = nx[j - 1] + 1;
            int sub = dp[j - 1] + cost;
            int m = del < ins ? del : ins;
            nx[j] = sub < m ? sub : m;
        }
        int *tmp = dp; dp = nx; nx = tmp;
    }
    int ans = dp[nb];
    free(dp);
    free(nx);
    return ans;
}

static void score_utterance(
    const char *ref, const char *hyp,
    int *out_ref_words, int *out_word_errs,
    int *out_ref_chars, int *out_char_errs
) {
    uint32_t rc[4096], hc[4096];
    int nr = norm_cps(ref, rc, 4096);
    int nh = norm_cps(hyp, hc, 4096);
    *out_ref_chars = nr;
    *out_char_errs = edit_dist_u32(rc, nr, hc, nh);

    /* Hash normalized words to uint32_t IDs for exact word-level Levenshtein */
    uint32_t rw[1024], hw[1024];
    int nw_r = 0, nw_h = 0;
    for (int pass = 0; pass < 2; pass++) {
        const uint32_t *src = pass == 0 ? rc : hc;
        int n = pass == 0 ? nr : nh;
        uint32_t *dst = pass == 0 ? rw : hw;
        int *cnt = pass == 0 ? &nw_r : &nw_h;
        int i = 0;
        while (i < n) {
            while (i < n && src[i] == ' ') i++;
            if (i >= n) break;
            uint32_t h1 = 2166136261u, h2 = 16777619u;
            while (i < n && src[i] != ' ') {
                h1 = (h1 ^ src[i]) * 16777619u;
                h2 = (h2 + src[i] * 2654435761u);
                i++;
            }
            if (*cnt < 1024) dst[(*cnt)++] = h1 ^ (h2 << 1);
        }
    }
    *out_ref_words = nw_r;
    *out_word_errs = edit_dist_u32(rw, nw_r, hw, nw_h);
}

static int load_inc_api(const char *dylib_path, inc_api *api) {
    memset(api, 0, sizeof *api);
    api->handle = dlopen(dylib_path, RTLD_NOW | RTLD_LOCAL);
    if (!api->handle) {
        fprintf(stderr, "dlopen(%s) failed: %s\n", dylib_path, dlerror());
        return 0;
    }
    #define SYM(field, name) do { \
        *(void **)(&api->field) = dlsym(api->handle, name); \
        if (!api->field) { fprintf(stderr, "missing symbol %s in %s\n", name, dylib_path); dlclose(api->handle); return 0; } \
    } while (0)
    SYM(open_pq8, "psionic_incremental_open_pq8");
    SYM(reset, "psionic_incremental_reset");
    SYM(push, "psionic_incremental_push");
    SYM(push_features, "psionic_incremental_push_features");
    SYM(text, "psionic_incremental_text");
    SYM(info, "psionic_incremental_info");
    SYM(drain, "psionic_incremental_notify_background_drain");
    SYM(resume, "psionic_incremental_notify_foreground_resume");
    SYM(bg_drain_count, "psionic_incremental_bg_drain_count");
    SYM(clean_mmap_bytes, "psionic_incremental_clean_mmap_bytes");
    SYM(error, "psionic_incremental_error");
    SYM(close_fn, "psionic_incremental_close");
    #undef SYM
    return 1;
}

/* Build a valid 16KB-aligned PQ8_ARCH_PARAKEET_MICRO (.pq8) image in memory.
 * When favor_bm == 1, joint head biases favor token 5 ("▁Bm") over 6 ("▁bi");
 * when favor_bm == -1, biases penalize "Bm" and "▁Bm" so rescoring rejects it. */
static uint8_t *build_micro_pq8(int favor_bm, size_t *out_len) {
    static const char *pieces[8] = {
        "<unk>", "\xe2\x96\x81", "B", "m", "Bm", "\xe2\x96\x81""Bm", "\xe2\x96\x81""bi", "z"
    };
    coax_t_Pq8Arch arch = pq8_arch_of(4);
    int64_t pbytes = 0;
    for (int i = 0; i < 8; i++) pbytes += (int64_t)strlen(pieces[i]);
    int64_t vbytes = 2 * 8 + pbytes;
    coax_t_Pq8Header hdr = pq8_plan_file(4, vbytes);
    if (hdr.arch.arch_id != 4) return NULL;

    uint8_t *buf = calloc((size_t)hdr.total_bytes, 1);
    if (!buf) return NULL;
    if (pq8_write_header(hdr, (coax_v_u8){ buf, hdr.total_bytes }) != COAX_Pq8Status_ok) {
        free(buf);
        return NULL;
    }

    uint8_t *vd = buf + hdr.vocab_off;
    int64_t cur = 16;
    for (int i = 0; i < 8; i++) {
        size_t l = strlen(pieces[i]);
        vd[2 * i] = (uint8_t)(l & 0xff);
        vd[2 * i + 1] = (uint8_t)((l >> 8) & 0xff);
        memcpy(vd + cur, pieces[i], l);
        cur += (int64_t)l;
    }

    float *wf = (float *)(buf + hdr.f32_off);
    int8_t *wc = (int8_t *)(buf + hdr.q8_off);
    uint16_t *ws = (uint16_t *)(buf + hdr.scale_off);

    /* Non-zero valid LayerNorm / BatchNorm weights so encoder activations stay finite */
    coax_t_Pq8LayerAt la = pq8_parakeet_layer_at(arch, 0);
    for (int i = 0; i < arch.enc_dim; i++) {
        wf[la.ff1_norm + i]  = 1.0f;
        wf[la.att_norm + i]  = 1.0f;
        wf[la.conv_norm + i] = 1.0f;
        wf[la.conv_bn + arch.enc_dim + i] = 1.0f; /* running_var = 1 */
        wf[la.conv_bn + 2 * arch.enc_dim + i] = 1.0f; /* gamma = 1 */
        wf[la.ff2_norm + i]  = 1.0f;
        wf[la.out_norm + i]  = 1.0f;
    }

    /* Small deterministic symmetric Q8 weights in [-15..+15] * 2^-6 */
    float *tmp = calloc((size_t)(hdr.q8_blocks * 32), sizeof(float));
    for (int64_t i = 0; i < hdr.q8_blocks * 32; i++) {
        tmp[i] = (float)((i * 7 + 3) % 13 - 6) * 0.002f;
    }
    coax_t_Pq8DecAt dec = pq8_parakeet_dec_at(arch);
    /* Zero decoder projection weights so head_b controls micro token selection deterministically */
    memset(tmp + dec.head_w_blk * 32, 0, (size_t)(dec.outputs * arch.joint_dim) * sizeof(float));
    if (pq8_quantize_blocks(
            (coax_rv_f32){ tmp, hdr.q8_blocks * 32 },
            (coax_v_s8){ wc, hdr.q8_blocks * 32 },
            (coax_v_u16){ ws, hdr.q8_blocks }) != COAX_Pq8Status_ok) {
        free(tmp);
        free(buf);
        return NULL;
    }
    free(tmp);

    /* Configure head_b: blank is token 8; duration 4 is index 8 + 1 + 4 = 13 (advance 4 frames) */
    for (int i = 0; i < dec.outputs; i++) wf[dec.head_b + i] = -10.0f;
    wf[dec.head_b + 6]  = 1.0f; /* greedy picks token 6 ("▁bi") if blank loses, wait: keep greedy finite! */
    wf[dec.head_b + 8]  = 0.5f; /* blank */
    wf[dec.head_b + 12] = 5.0f; /* duration step 3 -> advances frame deterministically */
    if (favor_bm > 0) {
        wf[dec.head_b + 5] = 0.9f;  /* "▁Bm" slightly below "▁bi" (1.0) so greedy emits "▁bi", then +4-nat bias flips to "▁Bm"! */
        wf[dec.head_b + 4] = 0.9f;
    } else if (favor_bm < 0) {
        wf[dec.head_b + 5] = -25.0f; /* "▁Bm" strongly disfavored acoustically: +4-nat bias MUST NOT false-replace! */
        wf[dec.head_b + 4] = -25.0f;
    }

    *out_len = (size_t)hdr.total_bytes;
    return buf;
}

static int run_ci_selftest(void) {
    char tmp_tpl[] = "/tmp/psionic-pq8-selftest-XXXXXX";
    char *dir = mkdtemp(tmp_tpl);
    if (!dir) { perror("mkdtemp"); return 1; }

    char p_pos[512], p_neg[512], p_bad[512];
    snprintf(p_pos, sizeof p_pos, "%s/micro_pos.pq8", dir);
    snprintf(p_neg, sizeof p_neg, "%s/micro_neg.pq8", dir);
    snprintf(p_bad, sizeof p_bad, "%s/micro_bad.pq8", dir);

    size_t len = 0;
    uint8_t *img_pos = build_micro_pq8(1, &len);
    uint8_t *img_neg = build_micro_pq8(-1, &len);
    if (!img_pos || !img_neg || !write_file_all(p_pos, img_pos, len) || !write_file_all(p_neg, img_neg, len)) {
        fprintf(stderr, "selftest: failed building micro .pq8 images\n");
        return 1;
    }

    coax_t_Pq8Header hdr = {0};
    if (pq8_admit_header((coax_rv_u8){ img_pos, 128 }, (int64_t)len, (coax_v_t_Pq8Header){ &hdr, 1 }) != COAX_Pq8Status_ok) {
        fprintf(stderr, "selftest: pq8_admit_header failed on micro_pos.pq8\n");
        return 1;
    }

    char err[256] = {0};
    uint8_t *corrupt = malloc(len);

    /* 1a. Corrupt magic -> fail closed */
    memcpy(corrupt, img_pos, len);
    corrupt[0] = 'X';
    write_file_all(p_bad, corrupt, len);
    if (psionic_parakeet_open_pq8(p_bad, 0, err, sizeof err) != NULL) {
        fprintf(stderr, "selftest: accepted corrupted magic!\n");
        return 1;
    }

    /* 1b. Corrupt one Q8 code to -128 (0x80) -> fail closed */
    memcpy(corrupt, img_pos, len);
    corrupt[hdr.q8_off + 17] = 0x80;
    write_file_all(p_bad, corrupt, len);
    if (psionic_parakeet_open_pq8(p_bad, 0, err, sizeof err) != NULL) {
        fprintf(stderr, "selftest: accepted forbidden INT8 code -128!\n");
        return 1;
    }

    /* 1c. Corrupt one FP16 scale to -0.0 (0x8000) and +Inf (0x7c00) -> fail closed */
    memcpy(corrupt, img_pos, len);
    corrupt[hdr.scale_off] = 0x00;
    corrupt[hdr.scale_off + 1] = 0x80;
    write_file_all(p_bad, corrupt, len);
    if (psionic_parakeet_open_pq8(p_bad, 0, err, sizeof err) != NULL) {
        fprintf(stderr, "selftest: accepted negative-zero FP16 scale!\n");
        return 1;
    }
    corrupt[hdr.scale_off] = 0x00;
    corrupt[hdr.scale_off + 1] = 0x7c;
    write_file_all(p_bad, corrupt, len);
    if (psionic_parakeet_open_pq8(p_bad, 0, err, sizeof err) != NULL) {
        fprintf(stderr, "selftest: accepted non-finite Inf FP16 scale!\n");
        return 1;
    }
    free(corrupt);

    /* Synthetic 1.0s 16kHz sine mixture in [-0.5, 0.5] */
    float wave[16000];
    for (int i = 0; i < 16000; i++) {
        wave[i] = 0.25f * sinf((float)i * 0.11f) + 0.15f * cosf((float)i * 0.037f);
    }

    /* 2. CPU / ARM64 +dotprod NEON run + clean mmap verification */
    psionic_parakeet *eng_cpu = psionic_parakeet_open_pq8(p_pos, 0, err, sizeof err);
    if (!eng_cpu) {
        fprintf(stderr, "selftest: open_pq8(CPU) failed: %s\n", err);
        return 1;
    }
    if (psionic_parakeet_device(eng_cpu) != 0 ||
        psionic_parakeet_clean_mmap_bytes(eng_cpu) != (int64_t)len ||
        psionic_parakeet_dirty_arena_bytes(eng_cpu) != 0) {
        fprintf(stderr, "selftest: unexpected device/mmap metrics on CPU handle\n");
        return 1;
    }
    char text_cpu[1024] = {0};
    if (!psionic_parakeet_text(eng_cpu, wave, 16000, text_cpu, sizeof text_cpu, err, sizeof err) ||
        psionic_parakeet_dirty_arena_bytes(eng_cpu) <= 0) {
        fprintf(stderr, "selftest: CPU transcribe failed: %s\n", err);
        return 1;
    }

    /* 3. Workspace vocabulary filtering + positive 4-nat rescore */
    const char *ws_tsv = "Bm\tbi\r\nsym_123\tsym\n_unspellable_\tunspellable\n";
    int dropped = 0;
    int admitted = psionic_parakeet_vocabulary_workspace(eng_cpu, ws_tsv, strlen(ws_tsv), &dropped, err, sizeof err);
    if (admitted != 1 || dropped != 2) {
        fprintf(stderr, "selftest: workspace vocab expected admitted=1 dropped=2, got %d/%d (%s)\n", admitted, dropped, err);
        return 1;
    }
    char text_res[1024] = {0}, raw_res[1024] = {0};
    int64_t rinfo[6] = {0};
    if (!psionic_parakeet_text(eng_cpu, wave, 16000, text_res, sizeof text_res, err, sizeof err) ||
        !psionic_parakeet_raw_text(eng_cpu, raw_res, sizeof raw_res) ||
        !psionic_parakeet_vocabulary_info(eng_cpu, rinfo)) {
        fprintf(stderr, "selftest: rescored transcribe failed: %s\n", err);
        return 1;
    }
    if (rinfo[3] < 1 || strstr(text_res, "Bm") == NULL || strcmp(raw_res, text_cpu) != 0) {
        fprintf(stderr, "selftest: expected positive 4-nat replacement to 'Bm', got raw='%s' text='%s' replaced=%lld\n",
                raw_res, text_res, (long long)rinfo[3]);
        return 1;
    }
    psionic_parakeet_close(eng_cpu);

    /* 3b. Negative prose guard: 0 false replacements when acoustic evidence opposes term */
    psionic_parakeet *eng_neg = psionic_parakeet_open_pq8(p_neg, 0, err, sizeof err);
    if (!eng_neg) { fprintf(stderr, "selftest: open_pq8(neg) failed: %s\n", err); return 1; }
    if (psionic_parakeet_vocabulary_workspace(eng_neg, ws_tsv, strlen(ws_tsv), &dropped, err, sizeof err) != 1 ||
        !psionic_parakeet_text(eng_neg, wave, 16000, text_res, sizeof text_res, err, sizeof err) ||
        !psionic_parakeet_vocabulary_info(eng_neg, rinfo) ||
        rinfo[3] != 0 || strstr(text_res, "Bm") != NULL) {
        fprintf(stderr, "selftest: false replacement occurred on negative fixture (replaced=%lld, text='%s')!\n",
                (long long)rinfo[3], text_res);
        return 1;
    }
    psionic_parakeet_close(eng_neg);

#ifdef __APPLE__
    /* 4. Apple Metal parity + 10x load/unload + <=150 ms background Metal drain & foreground resume */
    for (int iter = 0; iter < 10; iter++) {
        psionic_parakeet *eng_m = psionic_parakeet_open_pq8(p_pos, 1, err, sizeof err);
        if (!eng_m) {
            fprintf(stderr, "selftest: Metal open iter %d failed: %s\n", iter, err);
            return 1;
        }
        if (psionic_parakeet_device(eng_m) != 1) {
            fprintf(stderr, "selftest: expected Metal device=1\n");
            return 1;
        }
        char text_m[1024] = {0};
        if (!psionic_parakeet_text(eng_m, wave, 16000, text_m, sizeof text_m, err, sizeof err)) {
            fprintf(stderr, "selftest: Metal transcribe failed: %s\n", err);
            return 1;
        }
        if (strcmp(text_m, text_cpu) != 0) {
            fprintf(stderr, "selftest: Metal vs NEON mismatch ('%s' vs '%s')\n", text_m, text_cpu);
            return 1;
        }
        if (iter == 0) {
            /* Also verify GPU TDT decode-only path (device-tdt-metal.coax) matches directly */
            float enc_snap[256 * 32];
            int64_t enc_cnt = psionic_parakeet_stage(eng_m, 1, enc_snap, 256 * 32);
            char text_gdec[1024] = {0};
            if (enc_cnt <= 0 || !psionic_parakeet_decode(eng_m, enc_snap, enc_cnt / 32, text_gdec, sizeof text_gdec, err, sizeof err) ||
                strcmp(text_gdec, text_cpu) != 0) {
                fprintf(stderr, "selftest: GPU TDT decode-only mismatch ('%s' vs '%s')\n", text_gdec, text_cpu);
                return 1;
            }
            double t0 = mono_ms();
            if (!psionic_parakeet_notify_background_drain(eng_m, 150.0)) {
                fprintf(stderr, "selftest: background drain failed\n");
                return 1;
            }
            double drain_ms = mono_ms() - t0;
            if (drain_ms > 150.0 || psionic_parakeet_bg_drain_count(eng_m) != 1 || psionic_parakeet_device(eng_m) != 0) {
                fprintf(stderr, "selftest: drain contract violated (ms=%.2f count=%lld dev=%d)\n",
                        drain_ms, (long long)psionic_parakeet_bg_drain_count(eng_m), psionic_parakeet_device(eng_m));
                return 1;
            }
            /* Background decode runs cleanly on ARM64 +dotprod NEON with 0 Metal command submissions */
            char text_bg[1024] = {0};
            if (!psionic_parakeet_text(eng_m, wave, 16000, text_bg, sizeof text_bg, err, sizeof err) ||
                strcmp(text_bg, text_cpu) != 0) {
                fprintf(stderr, "selftest: background NEON transcribe failed\n");
                return 1;
            }
            if (!psionic_parakeet_notify_foreground_resume(eng_m) || psionic_parakeet_device(eng_m) != 1) {
                fprintf(stderr, "selftest: foreground Metal resume failed\n");
                return 1;
            }
            if (!psionic_parakeet_text(eng_m, wave, 16000, text_m, sizeof text_m, err, sizeof err) ||
                strcmp(text_m, text_cpu) != 0) {
                fprintf(stderr, "selftest: post-resume Metal transcribe failed\n");
                return 1;
            }
        }
        psionic_parakeet_close(eng_m);
    }
#endif

    unlink(p_pos);
    unlink(p_neg);
    unlink(p_bad);
    rmdir(dir);
    free(img_pos);
    free(img_neg);
    printf("PARAKEET_PQ8_SELFTEST_OK (fail-closed -128/FP16, clean mmap, 4-nat rescore, 10x Metal/NEON + bg drain)\n");
    return 0;
}

static const char *TOP64_WORKSPACE_TSV =
    "Coax\tcoax|cokes|coaks\n"
    "Psionic\tpsionic|bionic|psychic\n"
    "Parakeet\tparakeet|parakeets\n"
    "Aethyr\taethyr|ether|either\n"
    "Zeron\tzeron|zero on\n"
    "Schnorr\tschnorr|snore\n"
    "Nostr\tnostr|nostril\n"
    "CUDA\tcuda|could a\n"
    "JSON\tjson|jason\n"
    "NixOS\tnixos|nix os\n"
    "Kubernetes\tkubernetes|cooper nettie\n"
    "WebGPU\twebgpu|web gpu\n"
    "OpenAgents\topenagents|open agents\n"
    "Breez\tbreez|breeze\n"
    "Taproot\ttaproot|tap root\n"
    "FastConformer\tfastconformer|fast conformer\n"
    "SentencePiece\tsentencepiece|sentence piece\n"
    "Zeratul\tzeratul|zera tool\n"
    "Nemotron\tnemotron|nemo tron\n"
    "Coalesce\tcoalesce|coal less\n"
    "Dragoon\tdragoon|dragon\n"
    "Zealot\tzealot|zell it\n"
    "Spark\tspark\n"
    "WorkOS\tworkos|work os\n"
    "Convex\tconvex\n"
    "Effect\teffect\n"
    "Vitest\tvitest|vie test\n"
    "WebKit\twebkit|web kit\n"
    "GrapheneOS\tgrapheneos|graphene os\n"
    "Metal\tmetal\n"
    "Safetensors\tsafetensors|safe tensors\n"
    "BPE\tbpe\n"
    "RNNT\trnnt\n"
    "TDT\ttdt\n"
    "Jetsam\tjetsam\n"
    "id_with_digits_99\tid99\n";

typedef struct {
    const char *slug;
    int is_en;
    const char *ref_f32;
} clip29_entry;

static const clip29_entry CLIPS_29[29] = {
    { "6930-75918-0000", 1, "Concord returned to its place amidst the tents," },
    { "6930-75918-0002", 1, "Congratulations were poured in upon the Princess everywhere during her journey." },
    { "6930-75918-0006", 1, "This has indeed been a harassing day, continued the young man, his eyes fixed upon his friend." },
    { "6930-75918-0011", 1, "I am convinced of what I say, said the Count." },
    { "en", 1, NULL },
    { "bg", 0, NULL }, { "cs", 0, NULL }, { "da", 0, NULL }, { "de", 0, NULL }, { "el", 0, NULL },
    { "es", 0, NULL }, { "et", 0, NULL }, { "fi", 0, NULL }, { "fr", 0, NULL }, { "hr", 0, NULL },
    { "hu", 0, NULL }, { "it", 0, NULL }, { "lt", 0, NULL }, { "lv", 0, NULL }, { "mt", 0, NULL },
    { "nl", 0, NULL }, { "pl", 0, NULL }, { "pt", 0, NULL }, { "ro", 0, NULL }, { "ru", 0, NULL },
    { "sk", 0, NULL }, { "sl", 0, NULL }, { "sv", 0, NULL }, { "uk", 0, NULL }
};

/* Extract "text":"..." from nemo-record/<slug>/tokens.json */
static int extract_json_text_field(const char *json, char *out, size_t cap) {
    const char *k = strstr(json, "\"text\"");
    if (!k) return 0;
    const char *colon = strchr(k + 6, ':');
    if (!colon) return 0;
    const char *q = strchr(colon + 1, '"');
    if (!q) return 0;
    q++;
    size_t n = 0;
    while (*q && *q != '"') {
        if (*q == '\\' && q[1]) {
            q++;
            if (*q == 'n') { if (n + 1 < cap) out[n++] = '\n'; q++; continue; }
            if (*q == 't') { if (n + 1 < cap) out[n++] = '\t'; q++; continue; }
            if (*q == '"' || *q == '\\' || *q == '/') { if (n + 1 < cap) out[n++] = *q; q++; continue; }
            if (*q == 'u' && isxdigit((unsigned char)q[1]) && isxdigit((unsigned char)q[2]) &&
                isxdigit((unsigned char)q[3]) && isxdigit((unsigned char)q[4])) {
                char hex[5] = { q[1], q[2], q[3], q[4], 0 };
                uint32_t cp = (uint32_t)strtoul(hex, NULL, 16);
                q += 5;
                if (cp < 0x80) { if (n + 1 < cap) out[n++] = (char)cp; }
                else if (cp < 0x800) {
                    if (n + 2 < cap) { out[n++] = (char)(0xc0 | (cp >> 6)); out[n++] = (char)(0x80 | (cp & 0x3f)); }
                } else {
                    if (n + 3 < cap) {
                        out[n++] = (char)(0xe0 | (cp >> 12));
                        out[n++] = (char)(0x80 | ((cp >> 6) & 0x3f));
                        out[n++] = (char)(0x80 | (cp & 0x3f));
                    }
                }
                continue;
            }
        }
        if (n + 1 < cap) out[n++] = *q;
        q++;
    }
    out[n] = 0;
    return 1;
}

static int bench_parakeet_06b(const char *pq8_path, const char *fixtures_dir, const char *nemo_record_dir) {
    char err[256] = {0};
    char clip5s_path[1024];
    snprintf(clip5s_path, sizeof clip5s_path, "%s/parakeet/6930-75918-0002.pcm", fixtures_dir);
    int64_t n5s = 0;
    float *pcm5s = load_pcm16le(clip5s_path, &n5s);
    if (!pcm5s || n5s != 80400) {
        fprintf(stderr, "06b: failed loading 5.025s clip %s (n=%lld)\n", clip5s_path, (long long)n5s);
        return 1;
    }

    for (int backend = 1; backend >= 0; backend--) {
#ifndef __APPLE__
        if (backend == 1) continue;
#endif
        const char *bname = backend == 1 ? "Apple_Metal" : "ARM64_NEON_dotprod";
        psionic_parakeet *eng = psionic_parakeet_open_pq8(pq8_path, backend, err, sizeof err);
        if (!eng) {
            fprintf(stderr, "06b: open(%s) failed: %s\n", bname, err);
            return 1;
        }
        int64_t clean_b = psionic_parakeet_clean_mmap_bytes(eng);
        int64_t dirty_b = psionic_parakeet_dirty_arena_bytes(eng);

        /* 1. 29-clip WER/CER parity against frozen F32 reference */
        int en_words = 0, en_werr = 0, en_chars = 0, en_cerr = 0;
        int ml_words = 0, ml_werr = 0, ml_chars = 0, ml_cerr = 0;
        for (int i = 0; i < 29; i++) {
            char fpath[1024], tpath[1024];
            snprintf(fpath, sizeof fpath, "%s/%s/features.f32", nemo_record_dir, CLIPS_29[i].slug);
            snprintf(tpath, sizeof tpath, "%s/%s/tokens.json", nemo_record_dir, CLIPS_29[i].slug);
            size_t fn = 0, tn = 0;
            uint8_t *fbytes = read_file_all(fpath, &fn);
            uint8_t *tbytes = read_file_all(tpath, &tn);
            if (!fbytes || !tbytes || (fn % (128 * 4)) != 0) {
                fprintf(stderr, "06b: missing reference %s\n", fpath);
                return 1;
            }
            char ref_txt[4096] = {0}, hyp_txt[4096] = {0};
            if (!extract_json_text_field((const char *)tbytes, ref_txt, sizeof ref_txt)) {
                fprintf(stderr, "06b: cannot parse reference text in %s\n", tpath);
                return 1;
            }
            int64_t frames = (int64_t)(fn / (128 * 4));
            if (!psionic_parakeet_text_features(eng, (const float *)fbytes, frames, hyp_txt, sizeof hyp_txt, err, sizeof err)) {
                fprintf(stderr, "06b: %s transcribe_features(%s) failed: %s\n", bname, CLIPS_29[i].slug, err);
                return 1;
            }
            int rw = 0, we = 0, rc = 0, ce = 0;
            score_utterance(ref_txt, hyp_txt, &rw, &we, &rc, &ce);
            if (CLIPS_29[i].is_en) { en_words += rw; en_werr += we; en_chars += rc; en_cerr += ce; }
            else { ml_words += rw; ml_werr += we; ml_chars += rc; ml_cerr += ce; }
            free(fbytes);
            free(tbytes);
        }

        /* 2. Full raw PCM -> 512-FFT mel -> FastConformer -> TDT + top-64 vocab 0-false-replacement check on all 12 .pcm clips */
        int dropped = 0;
        int adm = psionic_parakeet_vocabulary_workspace(eng, TOP64_WORKSPACE_TSV, strlen(TOP64_WORKSPACE_TSV), &dropped, err, sizeof err);
        if (adm < 30 || dropped != 1) {
            fprintf(stderr, "06b: workspace vocab unexpected admitted=%d dropped=%d (%s)\n", adm, dropped, err);
            return 1;
        }
        static const char *en_pcms[4] = { "6930-75918-0000", "6930-75918-0002", "6930-75918-0006", "6930-75918-0011" };
        static const char *en_gt[4] = {
            "CONCORD RETURNED TO ITS PLACE AMIDST THE TENTS",
            "CONGRATULATIONS WERE POURED IN UPON THE PRINCESS EVERYWHERE DURING HER JOURNEY",
            "THIS HAS INDEED BEEN A HARASSING DAY CONTINUED THE YOUNG MAN HIS EYES FIXED UPON HIS FRIEND",
            "I AM CONVINCED OF WHAT I SAY SAID THE COUNT"
        };
        int pcm_words = 0, pcm_werr = 0, pcm_chars = 0, pcm_cerr = 0;
        int64_t false_replacements = 0;
        for (int i = 0; i < 4; i++) {
            char p[1024], hyp[4096];
            snprintf(p, sizeof p, "%s/parakeet/%s.pcm", fixtures_dir, en_pcms[i]);
            int64_t ns = 0;
            float *pcm = load_pcm16le(p, &ns);
            if (!pcm || !psionic_parakeet_text(eng, pcm, ns, hyp, sizeof hyp, err, sizeof err)) {
                fprintf(stderr, "06b: PCM transcribe failed on %s: %s\n", p, err);
                return 1;
            }
            int64_t rinfo[6] = {0};
            psionic_parakeet_vocabulary_info(eng, rinfo);
            false_replacements += rinfo[3];
            int rw = 0, we = 0, rc = 0, ce = 0;
            score_utterance(en_gt[i], hyp, &rw, &we, &rc, &ce);
            pcm_words += rw; pcm_werr += we; pcm_chars += rc; pcm_cerr += ce;
            free(pcm);
        }
        static const char *ml_pcms[8] = { "da", "hr", "lt", "nl", "ro", "sl", "sv", "uk" };
        for (int i = 0; i < 8; i++) {
            char p[1024], hyp[4096];
            snprintf(p, sizeof p, "%s/parakeet-reference/%s.pcm", fixtures_dir, ml_pcms[i]);
            int64_t ns = 0;
            float *pcm = load_pcm16le(p, &ns);
            if (!pcm || !psionic_parakeet_text(eng, pcm, ns, hyp, sizeof hyp, err, sizeof err)) {
                fprintf(stderr, "06b: ML PCM transcribe failed on %s: %s\n", p, err);
                return 1;
            }
            int64_t rinfo[6] = {0};
            psionic_parakeet_vocabulary_info(eng, rinfo);
            false_replacements += rinfo[3];
            free(pcm);
        }

        /* Remove vocab before pure 5.025s latency benchmark */
        psionic_parakeet_vocabulary(eng, NULL, 0, err, sizeof err);
        char hyp5s[4096] = {0};
        /* 2 warmup runs (clear mel cache before each so full mel + encoder + decoder is timed honestly!) */
        for (int w = 0; w < 2; w++) {
            psionic_parakeet_clear(eng);
            psionic_parakeet_text(eng, pcm5s, n5s, hyp5s, sizeof hyp5s, err, sizeof err);
        }
        double times[15];
        int n_runs = backend == 1 ? 15 : 9;
        for (int r = 0; r < n_runs; r++) {
            psionic_parakeet_clear(eng);
            double t0 = mono_ms();
            if (!psionic_parakeet_text(eng, pcm5s, n5s, hyp5s, sizeof hyp5s, err, sizeof err)) {
                fprintf(stderr, "06b: timed run failed: %s\n", err);
                return 1;
            }
            times[r] = mono_ms() - t0;
        }
        qsort(times, (size_t)n_runs, sizeof(double), cmp_double);
        double p50 = percentile_sorted(times, n_runs, 50.0);
        double p95 = percentile_sorted(times, n_runs, 95.0);

        double drain_ms = 0.0;
        if (backend == 1) {
            double t0 = mono_ms();
            psionic_parakeet_notify_background_drain(eng, 150.0);
            drain_ms = mono_ms() - t0;
            psionic_parakeet_notify_foreground_resume(eng);
        }

        double en_wer_pp = en_words ? (100.0 * (double)en_werr / (double)en_words) : 0.0;
        double en_cer_pp = en_chars ? (100.0 * (double)en_cerr / (double)en_chars) : 0.0;
        double ml_wer_pp = ml_words ? (100.0 * (double)ml_werr / (double)ml_words) : 0.0;
        double ml_cer_pp = ml_chars ? (100.0 * (double)ml_cerr / (double)ml_chars) : 0.0;
        double gt_wer_pp = pcm_words ? (100.0 * (double)pcm_werr / (double)pcm_words) : 0.0;
        double gt_cer_pp = pcm_chars ? (100.0 * (double)pcm_cerr / (double)pcm_chars) : 0.0;

        printf("BENCH_06B_V3_Q8 backend=%s clean_mmap=%lld dirty_arena=%lld "
               "en5_vs_f32_wer=%.2f%%(%d/%d) en5_vs_f32_cer=%.2f%% ml24_vs_f32_wer=%.2f%%(%d/%d) ml24_vs_f32_cer=%.2f%% "
               "en4_gt_wer=%.2f%%(%d/%d) en4_gt_cer=%.2f%% false_prose_replacements=%lld "
               "clip5s_p50_ms=%.2f clip5s_p95_ms=%.2f bg_drain_ms=%.2f hyp5s=\"%s\"\n",
               bname, (long long)clean_b, (long long)dirty_b,
               en_wer_pp, en_werr, en_words, en_cer_pp,
               ml_wer_pp, ml_werr, ml_words, ml_cer_pp,
               gt_wer_pp, pcm_werr, pcm_words, gt_cer_pp, (long long)false_replacements,
               p50, p95, drain_ms, hyp5s);

        psionic_parakeet_close(eng);
        if (false_replacements != 0) {
            fprintf(stderr, "06b: FAIL false_prose_replacements=%lld (expected 0)\n", (long long)false_replacements);
            return 1;
        }
    }

    /* 10x sequential load/unload loop on Metal */
#ifdef __APPLE__
    for (int i = 0; i < 10; i++) {
        psionic_parakeet *e = psionic_parakeet_open_pq8(pq8_path, 1, err, sizeof err);
        if (!e) { fprintf(stderr, "06b: 10x open iter %d failed: %s\n", i, err); return 1; }
        char h[512];
        if (!psionic_parakeet_text(e, pcm5s, 16000, h, sizeof h, err, sizeof err)) return 1;
        psionic_parakeet_close(e);
    }
    printf("BENCH_06B_V3_Q8_10X_LOAD_UNLOAD_OK\n");
#endif
    free(pcm5s);
    return 0;
}

static int bench_parakeet_110m(const char *pq8_path, const char *fixtures_dir) {
    char err[256] = {0};
    static const char *en_pcms[4] = { "6930-75918-0000", "6930-75918-0002", "6930-75918-0006", "6930-75918-0011" };
    static const char *en_gt[4] = {
        "CONCORD RETURNED TO ITS PLACE AMIDST THE TENTS",
        "CONGRATULATIONS WERE POURED IN UPON THE PRINCESS EVERYWHERE DURING HER JOURNEY",
        "THIS HAS INDEED BEEN A HARASSING DAY CONTINUED THE YOUNG MAN HIS EYES FIXED UPON HIS FRIEND",
        "I AM CONVINCED OF WHAT I SAY SAID THE COUNT"
    };

    char clip5s_path[1024];
    snprintf(clip5s_path, sizeof clip5s_path, "%s/parakeet/6930-75918-0002.pcm", fixtures_dir);
    int64_t n5s = 0;
    float *pcm5s = load_pcm16le(clip5s_path, &n5s);
    if (!pcm5s || n5s != 80400) return 1;

    for (int backend = 1; backend >= 0; backend--) {
#ifndef __APPLE__
        if (backend == 1) continue;
#endif
        const char *bname = backend == 1 ? "Apple_Metal" : "ARM64_NEON_dotprod";
        psionic_parakeet *eng = psionic_parakeet_open_pq8(pq8_path, backend, err, sizeof err);
        if (!eng) {
            fprintf(stderr, "110m: open(%s) failed: %s\n", bname, err);
            return 1;
        }
        int64_t clean_b = psionic_parakeet_clean_mmap_bytes(eng);
        int64_t dirty_b = psionic_parakeet_dirty_arena_bytes(eng);

        int dropped = 0;
        int adm = psionic_parakeet_vocabulary_workspace(eng, TOP64_WORKSPACE_TSV, strlen(TOP64_WORKSPACE_TSV), &dropped, err, sizeof err);
        if (adm < 30) {
            fprintf(stderr, "110m: workspace vocab admitted=%d (%s)\n", adm, err);
            return 1;
        }

        int words = 0, werr = 0, chars = 0, cerr = 0;
        int64_t false_replacements = 0;
        for (int i = 0; i < 4; i++) {
            char p[1024], hyp[4096];
            snprintf(p, sizeof p, "%s/parakeet/%s.pcm", fixtures_dir, en_pcms[i]);
            int64_t ns = 0;
            float *pcm = load_pcm16le(p, &ns);
            if (!pcm || !psionic_parakeet_text(eng, pcm, ns, hyp, sizeof hyp, err, sizeof err)) {
                fprintf(stderr, "110m: transcribe failed on %s: %s\n", p, err);
                return 1;
            }
            int64_t rinfo[6] = {0};
            psionic_parakeet_vocabulary_info(eng, rinfo);
            false_replacements += rinfo[3];
            int rw = 0, we = 0, rc = 0, ce = 0;
            score_utterance(en_gt[i], hyp, &rw, &we, &rc, &ce);
            words += rw; werr += we; chars += rc; cerr += ce;
            free(pcm);
        }

        psionic_parakeet_vocabulary(eng, NULL, 0, err, sizeof err);
        char hyp5s[4096] = {0};
        for (int w = 0; w < 2; w++) {
            psionic_parakeet_clear(eng);
            psionic_parakeet_text(eng, pcm5s, n5s, hyp5s, sizeof hyp5s, err, sizeof err);
        }
        double times[21];
        for (int r = 0; r < 21; r++) {
            psionic_parakeet_clear(eng);
            double t0 = mono_ms();
            if (!psionic_parakeet_text(eng, pcm5s, n5s, hyp5s, sizeof hyp5s, err, sizeof err)) return 1;
            times[r] = mono_ms() - t0;
        }
        qsort(times, 21, sizeof(double), cmp_double);
        double p50 = percentile_sorted(times, 21, 50.0);
        double p95 = percentile_sorted(times, 21, 95.0);

        double drain_ms = 0.0;
        if (backend == 1) {
            double t0 = mono_ms();
            psionic_parakeet_notify_background_drain(eng, 150.0);
            drain_ms = mono_ms() - t0;
            psionic_parakeet_notify_foreground_resume(eng);
        }

        printf("BENCH_110M_Q8 backend=%s clean_mmap=%lld dirty_arena=%lld "
               "en4_gt_wer=%.2f%%(%d/%d) en4_gt_cer=%.2f%%(%d/%d) false_prose_replacements=%lld "
               "clip5s_p50_ms=%.2f clip5s_p95_ms=%.2f bg_drain_ms=%.2f hyp5s=\"%s\"\n",
               bname, (long long)clean_b, (long long)dirty_b,
               100.0 * (double)werr / (double)words, werr, words,
               100.0 * (double)cerr / (double)chars, cerr, chars,
               (long long)false_replacements, p50, p95, drain_ms, hyp5s);

        psionic_parakeet_close(eng);
        if (false_replacements != 0) return 1;
    }

#ifdef __APPLE__
    for (int i = 0; i < 10; i++) {
        psionic_parakeet *e = psionic_parakeet_open_pq8(pq8_path, 1, err, sizeof err);
        if (!e) return 1;
        char h[512];
        if (!psionic_parakeet_text(e, pcm5s, 16000, h, sizeof h, err, sizeof err)) return 1;
        psionic_parakeet_close(e);
    }
    printf("BENCH_110M_Q8_10X_LOAD_UNLOAD_OK\n");
#endif
    free(pcm5s);
    return 0;
}

static int bench_nemotron(const char *dylib_path, const char *pq8_path, const char *fixtures_dir, const char *stages_dir) {
    inc_api api;
    if (!load_inc_api(dylib_path, &api)) return 1;

    static const char *cases_13[13] = {
        "original/6930-75918-0000",
        "original/6930-75918-0002",
        "original/6930-75918-0006",
        "original/6930-75918-0011",
        "expanded/clean-78",
        "expanded/clean-137",
        "expanded/other-0",
        "expanded/other-135",
        "expanded/clean-55",
        "expanded/clean-180",
        "expanded/long",
        "expanded/silence-1s",
        "expanded/noise-1s"
    };

    for (int backend = 1; backend >= 0; backend--) {
        const char *bname = backend == 1
#ifdef __APPLE__
            ? "Apple_Metal" : "ARM64_NEON_dotprod";
#else
            ? "NVIDIA_CUDA" : "CPU_SIMD";
#endif
        char err[256] = {0};
        psionic_incremental *inc = api.open_pq8(pq8_path, backend, err, sizeof err);
        if (!inc) {
            fprintf(stderr, "nemotron: open_pq8(%s) failed: %s\n", bname, err);
            return 1;
        }
        int64_t clean_b = api.clean_mmap_bytes(inc);

        double chunk_lat[2048];
        int n_chunk_lat = 0;
        int total_words = 0, total_werr = 0, total_chars = 0, total_cerr = 0;
        int exact_matches = 0;

        /* Warmup 1 utterance before recording per-chunk latency */
        {
            char fp[1024];
            snprintf(fp, sizeof fp, "%s/%s/features.f32", stages_dir, cases_13[3]);
            size_t fn = 0;
            uint8_t *fb = read_file_all(fp, &fn);
            if (fb) {
                int64_t frames = (int64_t)(fn / 512);
                api.reset(inc, 1);
                uint64_t seq = 0;
                int64_t pos = 0;
                while (pos < frames) {
                    int64_t step = (pos == 0) ? 9 : 16;
                    if (pos + step > frames) step = frames - pos;
                    int fin = (pos + step >= frames) ? 1 : 0;
                    api.push_features(inc, 1, seq++, (const float *)fb + pos * 128, step, fin);
                    pos += step;
                }
                free(fb);
            }
        }

        for (int c = 0; c < 13; c++) {
            char fp[1024], rp[1024];
            snprintf(fp, sizeof fp, "%s/%s/features.f32", stages_dir, cases_13[c]);
            snprintf(rp, sizeof rp, "%s/%s/result.json", stages_dir, cases_13[c]);
            size_t fn = 0, rn = 0;
            uint8_t *fb = read_file_all(fp, &fn);
            uint8_t *rb = read_file_all(rp, &rn);
            if (!fb || !rb || (fn % 512) != 0) {
                fprintf(stderr, "nemotron: missing stage fixture %s\n", fp);
                return 1;
            }
            char ref_txt[4096] = {0};
            extract_json_text_field((const char *)rb, ref_txt, sizeof ref_txt);

            uint64_t epoch = (uint64_t)(c + 10);
            if (!api.reset(inc, epoch)) {
                fprintf(stderr, "nemotron: reset failed on %s: %s\n", cases_13[c], api.error(inc));
                return 1;
            }
            int64_t frames = (int64_t)(fn / 512);
            int64_t pos = 0;
            uint64_t seq = 0;
            while (pos < frames) {
                int64_t step = (pos == 0) ? 9 : 16;
                if (pos + step > frames) step = frames - pos;
                int fin = (pos + step >= frames) ? 1 : 0;
                double t0 = mono_ms();
                int rc = api.push_features(inc, epoch, seq++, (const float *)fb + pos * 128, step, fin);
                double dt = mono_ms() - t0;
                if (rc != 0) {
                    fprintf(stderr, "nemotron: push_features failed on %s (rc=%d): %s\n", cases_13[c], rc, api.error(inc));
                    return 1;
                }
                if (n_chunk_lat < 2048) chunk_lat[n_chunk_lat++] = dt;
                pos += step;
            }
            uint8_t hyp_u8[4096] = {0};
            int64_t hn = api.text(inc, epoch, hyp_u8, 4095);
            if (hn < 0) { fprintf(stderr, "nemotron: text failed on %s\n", cases_13[c]); return 1; }
            hyp_u8[hn] = 0;

            int rw = 0, we = 0, rc_n = 0, ce = 0;
            score_utterance(ref_txt, (const char *)hyp_u8, &rw, &we, &rc_n, &ce);
            if (we == 0 && ce == 0) exact_matches++;
            total_words += rw; total_werr += we;
            total_chars += rc_n; total_cerr += ce;
            free(fb);
            free(rb);
        }

        /* Also exercise raw 16kHz PCM 160ms (2,560-sample) streaming + mid-utterance Metal->NEON->Metal drain! */
        char p5s[1024];
        snprintf(p5s, sizeof p5s, "%s/parakeet/6930-75918-0002.pcm", fixtures_dir);
        int64_t n5s = 0;
        float *pcm5s = load_pcm16le(p5s, &n5s);
        if (!pcm5s) return 1;

        api.reset(inc, 100);
        uint64_t seq = 0;
        for (int64_t off = 0; off < n5s; off += 2560) {
            int64_t cnt = (off + 2560 <= n5s) ? 2560 : (n5s - off);
            int fin = (off + cnt >= n5s) ? 1 : 0;
            if (api.push(inc, 100, seq++, pcm5s + off, cnt, fin) != 0) return 1;
        }
        uint8_t base_hyp[4096] = {0};
        int64_t bn = api.text(inc, 100, base_hyp, 4095);
        base_hyp[bn > 0 ? bn : 0] = 0;

        double drain_ms = 0.0;
        if (backend == 1) {
            api.reset(inc, 101);
            seq = 0;
            int chunk_idx = 0;
            for (int64_t off = 0; off < n5s; off += 2560, chunk_idx++) {
                if (chunk_idx == 10) {
                    double t0 = mono_ms();
                    if (!api.drain(inc, 150.0)) { fprintf(stderr, "nemotron: mid-stream drain failed\n"); return 1; }
                    drain_ms = mono_ms() - t0;
                }
                if (chunk_idx == 20) {
                    if (!api.resume(inc)) { fprintf(stderr, "nemotron: mid-stream resume failed\n"); return 1; }
                }
                int64_t cnt = (off + 2560 <= n5s) ? 2560 : (n5s - off);
                int fin = (off + cnt >= n5s) ? 1 : 0;
                if (api.push(inc, 101, seq++, pcm5s + off, cnt, fin) != 0) {
                    fprintf(stderr, "nemotron: hybrid Metal->NEON->Metal push failed\n");
                    return 1;
                }
            }
            uint8_t mix_hyp[4096] = {0};
            int64_t mn = api.text(inc, 101, mix_hyp, 4095);
            mix_hyp[mn > 0 ? mn : 0] = 0;
            if (api.bg_drain_count(inc) != 1 || strcmp((char *)base_hyp, (char *)mix_hyp) != 0) {
                fprintf(stderr, "nemotron: mid-stream drain transcript mismatch ('%s' vs '%s')\n", base_hyp, mix_hyp);
                return 1;
            }
        }
        free(pcm5s);

        qsort(chunk_lat, (size_t)n_chunk_lat, sizeof(double), cmp_double);
        double p50 = percentile_sorted(chunk_lat, n_chunk_lat, 50.0);
        double p95 = percentile_sorted(chunk_lat, n_chunk_lat, 95.0);
        double wer_pp = total_words ? (100.0 * (double)total_werr / (double)total_words) : 0.0;
        double cer_pp = total_chars ? (100.0 * (double)total_cerr / (double)total_chars) : 0.0;

        printf("BENCH_NEMOTRON_Q8 backend=%s clean_mmap=%lld cases=13 exact_cases=%d/13 "
               "vs_f32_wer=%.2f%%(%d/%d) vs_f32_cer=%.2f%%(%d/%d) "
               "chunks=%d chunk160ms_p50_ms=%.2f chunk160ms_p95_ms=%.2f bg_drain_ms=%.2f pcm5s_hyp=\"%s\"\n",
               bname, (long long)clean_b, exact_matches,
               wer_pp, total_werr, total_words, cer_pp, total_cerr, total_chars,
               n_chunk_lat, p50, p95, drain_ms, (char *)base_hyp);

        api.close_fn(inc);
    }

    dlclose(api.handle);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 1) {
        return run_ci_selftest();
    }
    if (argc == 5 && strcmp(argv[1], "--bench-06b") == 0) {
        return bench_parakeet_06b(argv[2], argv[3], argv[4]);
    }
    if (argc == 4 && strcmp(argv[1], "--bench-110m") == 0) {
        return bench_parakeet_110m(argv[2], argv[3]);
    }
    if (argc == 6 && strcmp(argv[1], "--bench-nemotron") == 0) {
        return bench_nemotron(argv[2], argv[3], argv[4], argv[5]);
    }
    fprintf(stderr, "usage:\n"
            "  %s                                                        (fast CI self-test)\n"
            "  %s --bench-06b <06b.pq8> <fixtures_dir> <nemo_record_dir>\n"
            "  %s --bench-110m <110m.pq8> <fixtures_dir>\n"
            "  %s --bench-nemotron <libpsionic-incremental.dylib> <nemotron.pq8> <fixtures_dir> <stages_dir>\n",
            argv[0], argv[0], argv[0], argv[0]);
    return 2;
}
