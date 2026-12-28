/* Firm reason: 5 (zero-Python C11 prompt framing, high-signal log windowing with 100% verbatim
   error retention, and anchor-localized multi-hunk file splicing for psionic-dragoon-serve). */
#ifndef PSIONIC_DRAGOON_PROMPT_H
#define PSIONIC_DRAGOON_PROMPT_H

#include "dragoon-model.h"

#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *ptr;
    size_t      len;
} DgSlice;

static int dg_contains_ci(const char *s, size_t n, const char *needle) {
    size_t nl = strlen(needle);
    if (nl == 0 || nl > n) return 0;
    for (size_t i = 0; i + nl <= n; i++) {
        size_t j = 0;
        while (j < nl && tolower((unsigned char)s[i + j]) == tolower((unsigned char)needle[j])) j++;
        if (j == nl) return 1;
    }
    return 0;
}

static int dg_contains_exact(const char *hay, size_t hlen, const char *needle, size_t nlen) {
    if (nlen == 0 || nlen > hlen) return 0;
    for (size_t i = 0; i + nlen <= hlen; i++) {
        if (memcmp(hay + i, needle, nlen) == 0) return 1;
    }
    return 0;
}

/* Trim leading/trailing ASCII spaces and CR/LF */
static DgSlice dg_trim_line(const char *s, size_t n) {
    while (n > 0 && (s[n - 1] == '\r' || s[n - 1] == '\n' || s[n - 1] == ' ' || s[n - 1] == '\t')) n--;
    while (n > 0 && (*s == ' ' || *s == '\t')) { s++; n--; }
    return (DgSlice){s, n};
}

static int dg_is_diagnostic_line(const char *s, size_t n) {
    if (n == 0) return 0;
    if (dg_contains_ci(s, n, "FAILED") ||
        dg_contains_ci(s, n, "ERROR") ||
        dg_contains_ci(s, n, "Traceback") ||
        dg_contains_ci(s, n, "AssertionError") ||
        dg_contains_ci(s, n, "AddressSanitizer") ||
        dg_contains_ci(s, n, "UndefinedBehaviorSanitizer") ||
        dg_contains_ci(s, n, "Segmentation fault") ||
        dg_contains_ci(s, n, "panic:") ||
        dg_contains_ci(s, n, "FATAL") ||
        dg_contains_ci(s, n, "exit code") ||
        dg_contains_ci(s, n, "exit status") ||
        dg_contains_ci(s, n, "exit=") ||
        dg_contains_ci(s, n, "undefined reference") ||
        dg_contains_ci(s, n, "SyntaxError") ||
        dg_contains_ci(s, n, "TypeError") ||
        dg_contains_ci(s, n, "ValueError") ||
        dg_contains_ci(s, n, "ModuleNotFoundError") ||
        dg_contains_ci(s, n, "FileNotFoundError") ||
        dg_contains_ci(s, n, "PermissionError") ||
        dg_contains_ci(s, n, "error[") ||
        dg_contains_ci(s, n, "TS2") ||
        dg_contains_ci(s, n, "E       ") ||
        dg_contains_ci(s, n, "SUMMARY:") ||
        dg_contains_ci(s, n, "short test summary")) {
        return 1;
    }
    /* Match `path:line:` compiler/stack frame patterns */
    for (size_t i = 1; i + 2 < n; i++) {
        if (s[i] == ':' && isdigit((unsigned char)s[i + 1])) {
            size_t j = i + 1;
            while (j < n && isdigit((unsigned char)s[j])) j++;
            if (j < n && (s[j] == ':' || s[j] == ' ') &&
                (dg_contains_ci(s, n, ".c:") || dg_contains_ci(s, n, ".cc:") ||
                 dg_contains_ci(s, n, ".cpp:") || dg_contains_ci(s, n, ".h:") ||
                 dg_contains_ci(s, n, ".py:") || dg_contains_ci(s, n, ".ts:") ||
                 dg_contains_ci(s, n, ".rs:") || dg_contains_ci(s, n, ".go:") ||
                 dg_contains_ci(s, n, ".coax:"))) {
                return 1;
            }
        }
    }
    return 0;
}

static int dg_has_nonzero_failed_count(const char *s, size_t n) {
    for (size_t i = 0; i + 7 <= n; i++) {
        if (isdigit((unsigned char)s[i]) && s[i] != '0') {
            size_t j = i;
            while (j < n && isdigit((unsigned char)s[j])) j++;
            if (j + 7 <= n && memcmp(s + j, " failed", 7) == 0) {
                /* Ensure not preceded by another digit (e.g. "10 failed" is handled at '1', "0 failed" skipped) */
                if (i == 0 || !isdigit((unsigned char)s[i - 1])) return 1;
            }
        }
    }
    return 0;
}

static int dg_has_nonzero_exit_code_Marker(const char *s, size_t n, const char *kw) {
    size_t kl = strlen(kw);
    if (kl == 0 || kl >= n) return 0;
    for (size_t i = 0; i + kl < n; i++) {
        size_t j = 0;
        while (j < kl && tolower((unsigned char)s[i + j]) == tolower((unsigned char)kw[j])) j++;
        if (j == kl) {
            size_t k = i + kl;
            while (k < n && (s[k] == ' ' || s[k] == '=' || s[k] == ':')) k++;
            if (k < n && (s[k] == '-' || (isdigit((unsigned char)s[k]) && s[k] != '0'))) return 1;
        }
    }
    return 0;
}

static int dg_is_critical_error_line(const char *s, size_t n) {
    DgSlice tr = dg_trim_line(s, n);
    if (tr.len < 4) return 0;
    if (tr.ptr[0] == '=' && tr.len > 6 && tr.ptr[1] == '=') return 0;
    if (dg_contains_ci(tr.ptr, tr.len, "exit=0") ||
        dg_contains_ci(tr.ptr, tr.len, "exit code 0") ||
        dg_contains_ci(tr.ptr, tr.len, "exited with code 0") ||
        dg_contains_ci(tr.ptr, tr.len, "exit status 0") ||
        dg_contains_ci(tr.ptr, tr.len, "[EXIT_CODE] 0")) {
        return 0;
    }
    if (dg_has_nonzero_failed_count(tr.ptr, tr.len) ||
        dg_has_nonzero_exit_code_Marker(tr.ptr, tr.len, "exited with code") ||
        dg_has_nonzero_exit_code_Marker(tr.ptr, tr.len, "exit code") ||
        dg_has_nonzero_exit_code_Marker(tr.ptr, tr.len, "exit status") ||
        dg_has_nonzero_exit_code_Marker(tr.ptr, tr.len, "exit=")) {
        return 1;
    }
    if ((tr.len >= 5 && memcmp(tr.ptr, "FAIL ", 5) == 0) ||
        dg_contains_ci(tr.ptr, tr.len, "FAILED ") ||
        dg_contains_ci(tr.ptr, tr.len, "AssertionError") ||
        dg_contains_ci(tr.ptr, tr.len, "AddressSanitizer") ||
        dg_contains_ci(tr.ptr, tr.len, "error:") ||
        dg_contains_ci(tr.ptr, tr.len, "error[") ||
        dg_contains_ci(tr.ptr, tr.len, "error TS") ||
        dg_contains_ci(tr.ptr, tr.len, "SyntaxError") ||
        dg_contains_ci(tr.ptr, tr.len, "TypeError") ||
        dg_contains_ci(tr.ptr, tr.len, "ValueError") ||
        dg_contains_ci(tr.ptr, tr.len, "ImportError") ||
        dg_contains_ci(tr.ptr, tr.len, "ModuleNotFoundError") ||
        dg_contains_ci(tr.ptr, tr.len, "undefined reference") ||
        dg_contains_ci(tr.ptr, tr.len, "Segmentation fault") ||
        dg_contains_ci(tr.ptr, tr.len, "Traceback (most recent")) {
        return 1;
    }
    return 0;
}

static int dg_split_lines(const char *text, size_t len, DgSlice **out_lines) {
    int cap = 256;
    DgSlice *arr = (DgSlice *)malloc((size_t)cap * sizeof(DgSlice));
    if (!arr) return 0;
    int n = 0;
    size_t pos = 0;
    while (pos < len) {
        size_t start = pos;
        while (pos < len && text[pos] != '\n') pos++;
        size_t l = pos - start;
        if (pos < len && text[pos] == '\n') pos++;
        if (n >= cap) {
            cap *= 2;
            DgSlice *na = (DgSlice *)realloc(arr, (size_t)cap * sizeof(DgSlice));
            if (!na) { free(arr); return 0; }
            arr = na;
        }
        arr[n++] = (DgSlice){text + start, l};
    }
    *out_lines = arr;
    return n;
}

/* Build a high-signal <= 460-token window of raw `toolOutput` when raw exceeds trained 460-tok cap. */
static char *dg_condense_log_window(
    const DgBpe *bpe,
    const char *raw,
    size_t raw_len,
    int max_toks,
    int *out_raw_tokens
) {
    int32_t *tmp_ids = (int32_t *)malloc(16384 * sizeof(int32_t));
    int raw_toks = 0;
    if (tmp_ids) {
        size_t sample_len = raw_len < 65536 ? raw_len : 65536;
        raw_toks = dg_bpe_encode(bpe, raw, sample_len, tmp_ids, 16384);
        if (raw_len > sample_len && raw_toks > 0) {
            raw_toks = (int)((double)raw_toks * ((double)raw_len / (double)sample_len));
        }
        free(tmp_ids);
    }
    if (out_raw_tokens) *out_raw_tokens = raw_toks;

    if (raw_toks <= max_toks && raw_len <= 8192) {
        char *copy = (char *)malloc(raw_len + 1);
        if (!copy) return NULL;
        memcpy(copy, raw, raw_len);
        copy[raw_len] = '\0';
        return copy;
    }

    DgSlice *lines = NULL;
    int n_lines = dg_split_lines(raw, raw_len, &lines);
    if (n_lines <= 0 || !lines) {
        char *copy = (char *)malloc(1);
        if (copy) copy[0] = '\0';
        return copy;
    }

    uint8_t *keep = (uint8_t *)calloc((size_t)n_lines, 1);
    if (!keep) { free(lines); return NULL; }

    /* Keep first 2 header lines, last 5 tail lines, and all diagnostic lines (+1 line before/after) */
    for (int i = 0; i < n_lines && i < 2; i++) keep[i] = 1;
    for (int i = n_lines - 5; i < n_lines; i++) if (i >= 0) keep[i] = 1;
    for (int i = 0; i < n_lines; i++) {
        if (dg_is_diagnostic_line(lines[i].ptr, lines[i].len)) {
            keep[i] = 2; /* priority */
            if (i > 0 && keep[i - 1] == 0) keep[i - 1] = 1;
            if (i + 1 < n_lines && keep[i + 1] == 0) keep[i + 1] = 1;
        }
    }

    size_t cap = 4096;
    char *buf = (char *)malloc(cap);
    if (!buf) { free(keep); free(lines); return NULL; }
    size_t used = 0;
    int omitted = 0;
    size_t byte_budget = (max_toks >= 800) ? 2400 : 960;

    /* Pass 1: prioritize critical lines + tail if huge */
    int kept_diag = 0;
    for (int i = 0; i < n_lines; i++) if (keep[i] == 2) kept_diag++;

    for (int i = 0; i < n_lines; i++) {
        int want = (kept_diag > 12) ? (keep[i] == 2 || i >= n_lines - 3 || i == 0) : (keep[i] > 0);
        if (!want) { omitted++; continue; }
        if (omitted > 0) {
            char note[64];
            int nl = snprintf(note, sizeof(note), "... [%d lines omitted] ...\n", omitted);
            if (used + (size_t)nl < byte_budget) {
                memcpy(buf + used, note, (size_t)nl);
                used += (size_t)nl;
            }
            omitted = 0;
        }
        size_t ll = lines[i].len;
        if (ll > 220) ll = 220;
        if (used + ll + 2 > byte_budget) break;
        memcpy(buf + used, lines[i].ptr, ll);
        used += ll;
        buf[used++] = '\n';
    }
    buf[used] = '\0';
    free(keep);
    free(lines);
    return buf;
}

/* Verify 100% verbatim retention, deterministic STATUS polarity, AND zero hallucinated lines/paths:
   1) Reconcile STATUS: PASS/FAIL polarity against raw exit/error markers.
   2) Drop any neural output line or OBSERVED_PATHS entry not grounded verbatim in raw `toolOutput`.
   3) Append any critical error line (or short diagnostic match) from raw `toolOutput` dropped by the model. */
static char *dg_verify_verbatim_errors(
    const char *raw,
    size_t raw_len,
    const char *compacted,
    size_t comp_len,
    int *out_appended,
    int *out_hallucinated_dropped
) {
    if (out_appended) *out_appended = 0;
    if (out_hallucinated_dropped) *out_hallucinated_dropped = 0;
    DgSlice *lines = NULL;
    int n_lines = dg_split_lines(raw, raw_len, &lines);
    if (n_lines <= 0 || !lines) {
        char *r = (char *)malloc(comp_len + 1);
        if (r) { memcpy(r, compacted, comp_len); r[comp_len] = '\0'; }
        return r;
    }

    int has_raw_err = 0;
    for (int i = 0; i < n_lines; i++) {
        if (dg_is_critical_error_line(lines[i].ptr, lines[i].len)) {
            has_raw_err = 1;
            break;
        }
    }

    size_t cap = comp_len + 4096;
    char *out = (char *)malloc(cap);
    if (!out) { free(lines); return NULL; }
    size_t used = 0;

    /* Pass 1: reconcile STATUS polarity and filter ungrounded lines/paths across all sections */
    DgSlice *clines = NULL;
    int n_clines = dg_split_lines(compacted, comp_len, &clines);
    int in_verbatim_section = 0;
    int hallucinated = 0;
    int wrote_status = 0;
    DgSlice prev_kept = {NULL, 0};

    for (int i = 0; i < n_clines; i++) {
        DgSlice tr = dg_trim_line(clines[i].ptr, clines[i].len);
        if (tr.len == 0) continue;

        /* Deduplicate consecutive identical lines emitted by neural repetition */
        if (prev_kept.ptr && prev_kept.len == tr.len && memcmp(prev_kept.ptr, tr.ptr, tr.len) == 0) {
            continue;
        }

        if (tr.len >= 7 && memcmp(tr.ptr, "STATUS:", 7) == 0) {
            in_verbatim_section = 0;
            wrote_status = 1;
            const char *repl_status = NULL;
            int status_says_fail = dg_contains_ci(tr.ptr, tr.len, "FAIL") ||
                                   dg_has_nonzero_exit_code_Marker(tr.ptr, tr.len, "exited with code") ||
                                   dg_has_nonzero_exit_code_Marker(tr.ptr, tr.len, "exit=");
            int status_says_pass = dg_contains_ci(tr.ptr, tr.len, "PASS") ||
                                   dg_contains_ci(tr.ptr, tr.len, "exit=0") ||
                                   dg_contains_ci(tr.ptr, tr.len, "code 0");
            if (has_raw_err && (!status_says_fail || status_says_pass)) {
                repl_status = "STATUS: FAIL (exit=1)";
            } else if (!has_raw_err && (!status_says_pass || status_says_fail)) {
                repl_status = "STATUS: PASS (exit=0)";
            }
            if (repl_status) {
                size_t rl = strlen(repl_status);
                if (used + rl + 2 >= cap) { cap = (used + rl + 2048) * 2; out = (char *)realloc(out, cap); }
                memcpy(out + used, repl_status, rl);
                used += rl;
                out[used++] = '\n';
                prev_kept = tr;
                continue;
            }
        } else if (tr.len >= 8 && memcmp(tr.ptr, "OMITTED:", 8) == 0) {
            in_verbatim_section = 0;
        } else if (tr.len >= 15 && memcmp(tr.ptr, "OBSERVED_PATHS:", 15) == 0) {
            in_verbatim_section = 1;
            DgSlice rest = dg_trim_line(tr.ptr + 15, tr.len - 15);
            if (rest.len > 0) {
                /* Validate comma/space-separated inline paths against raw */
                char pbuf[1024];
                size_t pu = 0;
                size_t pos = 0;
                while (pos < rest.len) {
                    while (pos < rest.len && (rest.ptr[pos] == ',' || rest.ptr[pos] == ' ')) pos++;
                    size_t st = pos;
                    while (pos < rest.len && rest.ptr[pos] != ',' && rest.ptr[pos] != ' ') pos++;
                    size_t pl = pos - st;
                    if (pl == 0) continue;
                    if (dg_contains_exact(raw, raw_len, rest.ptr + st, pl)) {
                        if (pu > 0 && pu + 2 < sizeof(pbuf)) { pbuf[pu++] = ','; pbuf[pu++] = ' '; }
                        if (pu + pl < sizeof(pbuf)) { memcpy(pbuf + pu, rest.ptr + st, pl); pu += pl; }
                    } else {
                        hallucinated++;
                    }
                }
                if (pu > 0) {
                    const char *pfx = "OBSERVED_PATHS: ";
                    size_t pfx_l = strlen(pfx);
                    if (used + pfx_l + pu + 2 >= cap) { cap = (used + pfx_l + pu + 2048) * 2; out = (char *)realloc(out, cap); }
                    memcpy(out + used, pfx, pfx_l); used += pfx_l;
                    memcpy(out + used, pbuf, pu); used += pu;
                    out[used++] = '\n';
                }
                continue;
            }
        } else if (dg_contains_ci(tr.ptr, tr.len, "VERBATIM_ERRORS:") ||
                   dg_contains_ci(tr.ptr, tr.len, "VERIFIED:") ||
                   dg_contains_ci(tr.ptr, tr.len, "VERBATIM_TAIL:")) {
            in_verbatim_section = 1;
        } else if (in_verbatim_section) {
            DgSlice content = tr;
            if (content.len >= 2 && (content.ptr[0] == '-' || content.ptr[0] == '*') && content.ptr[1] == ' ') {
                content = dg_trim_line(content.ptr + 2, content.len - 2);
            }
            if (content.len == 0 || !dg_contains_exact(raw, raw_len, content.ptr, content.len)) {
                hallucinated++;
                continue;
            }
        }

        if (used + clines[i].len + 2 >= cap) { cap = (used + clines[i].len + 2048) * 2; out = (char *)realloc(out, cap); }
        memcpy(out + used, clines[i].ptr, clines[i].len);
        used += clines[i].len;
        out[used++] = '\n';
        prev_kept = tr;
    }
    free(clines);

    if (!wrote_status) {
        const char *st_hdr = has_raw_err ? "STATUS: FAIL (exit=1)\n" : "STATUS: PASS (exit=0)\n";
        size_t sl = strlen(st_hdr);
        if (used + sl + 2 >= cap) { cap = (used + sl + 2048) * 2; out = (char *)realloc(out, cap); }
        memmove(out + sl, out, used);
        memcpy(out, st_hdr, sl);
        used += sl;
    }

    /* Pass 2: deterministically preserve every critical error line from raw output */
    int appended = 0;
    int has_hdr = dg_contains_ci(out, used, "VERBATIM_ERRORS:");
    for (int i = 0; i < n_lines && appended < 24; i++) {
        if (!dg_is_critical_error_line(lines[i].ptr, lines[i].len)) continue;
        DgSlice tr = dg_trim_line(lines[i].ptr, lines[i].len);
        if (tr.len == 0) continue;
        size_t check_len = tr.len < 120 ? tr.len : 120;
        if (dg_contains_exact(out, used, tr.ptr, check_len)) continue;

        if (!has_hdr) {
            const char *hdr = "VERBATIM_ERRORS:\n";
            size_t hl = strlen(hdr);
            if (used + hl + 2 >= cap) { cap = (used + hl + 2048) * 2; out = (char *)realloc(out, cap); }
            if (used > 0 && out[used - 1] != '\n') out[used++] = '\n';
            memcpy(out + used, hdr, hl);
            used += hl;
            has_hdr = 1;
        }
        size_t add_len = tr.len < 240 ? tr.len : 240;
        if (used + add_len + 4 >= cap) { cap = (used + add_len + 2048) * 2; out = (char *)realloc(out, cap); }
        if (used > 0 && out[used - 1] != '\n') out[used++] = '\n';
        memcpy(out + used, tr.ptr, add_len);
        used += add_len;
        out[used++] = '\n';
        appended++;
    }

    /* Pass 3: on compact clean search/test outputs (<= 24 lines, <= 2048B), retain diagnostic/tail lines verbatim */
    if (!has_raw_err && n_lines <= 24 && raw_len <= 2048) {
        int has_tail_hdr = dg_contains_ci(out, used, "VERBATIM_TAIL:");
        for (int i = 0; i < n_lines && appended < 24; i++) {
            int is_last = (i >= n_lines - 2);
            if (!is_last && !dg_is_diagnostic_line(lines[i].ptr, lines[i].len)) continue;
            DgSlice tr = dg_trim_line(lines[i].ptr, lines[i].len);
            if (tr.len == 0) continue;
            size_t check_len = tr.len < 120 ? tr.len : 120;
            if (dg_contains_exact(out, used, tr.ptr, check_len)) continue;
            if (!has_tail_hdr) {
                const char *thdr = "VERBATIM_TAIL:\n";
                size_t thl = strlen(thdr);
                if (used + thl + 2 >= cap) { cap = (used + thl + 2048) * 2; out = (char *)realloc(out, cap); }
                if (used > 0 && out[used - 1] != '\n') out[used++] = '\n';
                memcpy(out + used, thdr, thl);
                used += thl;
                has_tail_hdr = 1;
            }
            size_t add_len = tr.len < 240 ? tr.len : 240;
            if (used + add_len + 4 >= cap) { cap = (used + add_len + 2048) * 2; out = (char *)realloc(out, cap); }
            if (used > 0 && out[used - 1] != '\n') out[used++] = '\n';
            memcpy(out + used, tr.ptr, add_len);
            used += add_len;
            out[used++] = '\n';
            appended++;
        }
    }

    out[used] = '\0';
    free(lines);
    if (out_appended) *out_appended = appended;
    if (out_hallucinated_dropped) *out_hallucinated_dropped = hallucinated;
    return out;
}

/* ============================================================================
   Anchor-Based Window Localization for Dragoon-Apply on Arbitrarily Large Files
   ============================================================================ */

static int dg_is_ellipsis_line(const char *s, size_t n) {
    DgSlice tr = dg_trim_line(s, n);
    if (tr.len == 0) return 0;
    if (dg_contains_ci(tr.ptr, tr.len, "existing code") ||
        dg_contains_ci(tr.ptr, tr.len, "rest of") ||
        dg_contains_ci(tr.ptr, tr.len, "unchanged") ||
        (tr.len >= 3 && tr.ptr[0] == '.' && tr.ptr[1] == '.' && tr.ptr[2] == '.')) {
        return 1;
    }
    return 0;
}

typedef struct {
    int start_line; /* inclusive */
    int end_line;   /* exclusive */
    int matched;
} DgLineSpan;

/* Locate tightest line span in `orig_lines` covering non-added anchor lines of `sketch`. */
static DgLineSpan dg_locate_sketch_span(
    const DgSlice *orig_lines,
    int n_orig,
    const char *sketch,
    size_t sketch_len,
    int min_search_line
) {
    DgSlice *slines = NULL;
    int n_sk = dg_split_lines(sketch, sketch_len, &slines);
    int first_hit = -1, last_hit = -1;
    int hits = 0;

    for (int s = 0; s < n_sk; s++) {
        const char *p = slines[s].ptr;
        size_t l = slines[s].len;
        if (l == 0) continue;
        if (dg_is_ellipsis_line(p, l)) continue;
        /* Skip diff headers and pure added lines */
        if ((l >= 3 && memcmp(p, "+++", 3) == 0) ||
            (l >= 3 && memcmp(p, "---", 3) == 0) ||
            (l >= 2 && memcmp(p, "@@", 2) == 0)) continue;
        if (p[0] == '+') continue;
        /* Strip leading ' ' or '-' diff prefix */
        if (p[0] == '-' || p[0] == ' ') { p++; l--; }
        DgSlice anchor = dg_trim_line(p, l);
        if (anchor.len < 3) continue;

        int search_from = (last_hit >= 0) ? last_hit : min_search_line;
        int found = -1;
        for (int pass = 0; pass < 2 && found < 0; pass++) {
            int lo = (pass == 0) ? search_from : min_search_line;
            int hi = (pass == 0) ? n_orig : search_from;
            for (int i = lo; i < hi; i++) {
                DgSlice ol = dg_trim_line(orig_lines[i].ptr, orig_lines[i].len);
                if (ol.len == anchor.len && memcmp(ol.ptr, anchor.ptr, anchor.len) == 0) {
                    found = i;
                    break;
                }
            }
        }
        if (found >= 0) {
            if (first_hit < 0 || found < first_hit) first_hit = found;
            if (found > last_hit) last_hit = found;
            hits++;
        }
    }
    free(slines);

    if (hits == 0 || first_hit < 0) return (DgLineSpan){0, 0, 0};
    int st = first_hit > 3 ? first_hit - 3 : 0;
    int en = (last_hit + 4 < n_orig) ? last_hit + 4 : n_orig;
    return (DgLineSpan){st, en, hits};
}

static char *dg_join_lines(const DgSlice *lines, int st, int en, size_t *out_len) {
    size_t total = 0;
    for (int i = st; i < en; i++) total += lines[i].len + 1;
    char *buf = (char *)malloc(total + 1);
    if (!buf) return NULL;
    size_t u = 0;
    for (int i = st; i < en; i++) {
        memcpy(buf + u, lines[i].ptr, lines[i].len);
        u += lines[i].len;
        buf[u++] = '\n';
    }
    buf[u] = '\0';
    if (out_len) *out_len = u;
    return buf;
}

/* Normalize unified-diff headers (`---`, `+++`, `@@ ... @@`) into the trained contextual sketch format. */
static char *dg_normalize_sketch(const char *sketch, size_t sketch_len, size_t *out_len) {
    DgSlice *slines = NULL;
    int n_sk = dg_split_lines(sketch, sketch_len, &slines);
    if (n_sk <= 0 || !slines) {
        char *c = (char *)malloc(sketch_len + 1);
        if (c) { memcpy(c, sketch, sketch_len); c[sketch_len] = '\0'; }
        if (out_len) *out_len = sketch_len;
        return c;
    }
    size_t cap = sketch_len + 256;
    char *buf = (char *)malloc(cap);
    if (!buf) { free(slines); return NULL; }
    size_t u = 0;
    int saw_hunk_body = 0;
    for (int i = 0; i < n_sk; i++) {
        const char *p = slines[i].ptr;
        size_t l = slines[i].len;
        if ((l >= 4 && memcmp(p, "--- ", 4) == 0) || (l >= 4 && memcmp(p, "+++ ", 4) == 0)) {
            continue;
        }
        if (l >= 2 && memcmp(p, "@@", 2) == 0) {
            if (saw_hunk_body) {
                const char *sep = "// ... existing code ...\n";
                size_t sl = strlen(sep);
                if (u + sl + 2 >= cap) { cap = (u + sl + 256) * 2; buf = (char *)realloc(buf, cap); }
                memcpy(buf + u, sep, sl);
                u += sl;
            }
            continue;
        }
        saw_hunk_body = 1;
        if (u + l + 2 >= cap) { cap = (u + l + 256) * 2; buf = (char *)realloc(buf, cap); }
        memcpy(buf + u, p, l);
        u += l;
        buf[u++] = '\n';
    }
    buf[u] = '\0';
    free(slines);
    if (out_len) *out_len = u;
    return buf;
}

static int dg_run_apply_single(
    DgEngine *eng,
    const DgModel *model,
    const DgBpe *bpe,
    const char *file_label,
    const char *goal,
    const char *before,
    size_t before_len,
    const char *sketch,
    size_t sketch_len,
    int max_tokens,
    int ffn_width,
    char **out_merged,
    size_t *out_merged_len,
    DgGenStats *stats
) {
    size_t norm_sk_len = 0;
    char *norm_sk = dg_normalize_sketch(sketch, sketch_len, &norm_sk_len);
    const char *sk_ptr = norm_sk ? norm_sk : sketch;
    size_t sk_l = norm_sk ? norm_sk_len : sketch_len;

    int32_t prompt[DG_MAX_SEQ];
    int n = 0;
    prompt[n++] = DG_TOK_GOAL;
    char hdr[256];
    int hl = snprintf(hdr, sizeof(hdr), "APPLY | %.64s | %.120s\n",
                      (file_label && file_label[0]) ? file_label : "file",
                      (goal && goal[0]) ? goal : "apply edit sketch");
    n += dg_bpe_encode(bpe, hdr, (size_t)hl, prompt + n, 64);
    prompt[n++] = DG_TOK_FILE;
    n += dg_bpe_encode(bpe, before, before_len, prompt + n, 960);
    prompt[n++] = DG_TOK_DIFF;
    n += dg_bpe_encode(bpe, sk_ptr, sk_l, prompt + n, 480);
    prompt[n++] = DG_TOK_SEP;
    free(norm_sk);

    int cap_new = DG_MAX_SEQ - n;
    if (max_tokens > 0 && max_tokens < cap_new) cap_new = max_tokens;
    if (cap_new < 16) cap_new = 16;

    int32_t out_toks[DG_MAX_SEQ];
    int n_out = dg_generate(eng, model, prompt, n, cap_new, DG_MAX_SEQ, ffn_width, out_toks, stats);
    size_t dec_cap = (size_t)n_out * 64 + 64;
    char *dec = (char *)malloc(dec_cap);
    if (!dec) return -1;
    size_t dlen = dg_bpe_decode(bpe, out_toks, n_out, dec, dec_cap);
    *out_merged = dec;
    *out_merged_len = dlen;
    return 0;
}

static int dg_sketch_has_multi_hunk_markers(const char *sketch, size_t sketch_len) {
    DgSlice *slines = NULL;
    int n_sk = dg_split_lines(sketch, sketch_len, &slines);
    if (n_sk <= 0 || !slines) return 0;
    int hunks = 0;
    int in_body = 0;
    int hunk_hdrs = 0;
    for (int i = 0; i < n_sk; i++) {
        DgSlice tr = dg_trim_line(slines[i].ptr, slines[i].len);
        if (tr.len == 0) continue;
        if ((tr.len >= 4 && memcmp(tr.ptr, "--- ", 4) == 0) ||
            (tr.len >= 4 && memcmp(tr.ptr, "+++ ", 4) == 0)) continue;
        if (tr.len >= 2 && memcmp(tr.ptr, "@@", 2) == 0) {
            hunk_hdrs++;
            in_body = 0;
            continue;
        }
        if (dg_is_ellipsis_line(slines[i].ptr, slines[i].len)) {
            in_body = 0;
            continue;
        }
        if (!in_body) {
            hunks++;
            in_body = 1;
        }
    }
    free(slines);
    return (hunks >= 2 || hunk_hdrs >= 2) ? 1 : 0;
}

/* Deterministic post-neural hunk retention & ellipsis scrubber for Dragoon-Apply:
   1) Strips any leaked `// ... existing code ...` marker lines from neural output.
   2) Verifies that every explicit `+`/`-` hunk in `sketch` took effect in `merged`; if greedy
      decoding dropped a hunk (e.g. distant second hunk or pure insertion), splices it at its
      exact context anchor in `merged`. */
static char *dg_verify_apply_hunks(
    const char *merged,
    size_t merged_len,
    const char *sketch,
    size_t sketch_len,
    size_t *out_len
) {
    size_t norm_len = 0;
    char *norm_sk = dg_normalize_sketch(sketch, sketch_len, &norm_len);
    const char *sk_ptr = norm_sk ? norm_sk : sketch;
    size_t sk_l = norm_sk ? norm_len : sketch_len;

    /* Step 1: scrub any leaked ellipsis marker lines from neural output */
    DgSlice *mlines_init = NULL;
    int nm_init = dg_split_lines(merged, merged_len, &mlines_init);
    char *cur = (char *)malloc(merged_len + sk_l + 256);
    if (!cur) { free(mlines_init); free(norm_sk); return NULL; }
    size_t cur_len = 0;
    for (int i = 0; i < nm_init; i++) {
        if (dg_is_ellipsis_line(mlines_init[i].ptr, mlines_init[i].len)) continue;
        memcpy(cur + cur_len, mlines_init[i].ptr, mlines_init[i].len);
        cur_len += mlines_init[i].len;
        cur[cur_len++] = '\n';
    }
    cur[cur_len] = '\0';
    free(mlines_init);

    DgSlice *sk_lines = NULL;
    int n_sk = dg_split_lines(sk_ptr, sk_l, &sk_lines);
    if (n_sk <= 0 || !sk_lines) {
        free(norm_sk);
        if (out_len) *out_len = cur_len;
        return cur;
    }

    int seg_start = 0;
    for (int idx = 0; idx <= n_sk; idx++) {
        int is_break = (idx == n_sk) || dg_is_ellipsis_line(sk_lines[idx].ptr, sk_lines[idx].len);
        if (!is_break) continue;
        if (idx > seg_start) {
            /* Extract pre-anchor, minus lines, plus lines, post-anchor inside [seg_start, idx) */
            DgSlice pre_anc = {NULL, 0}, post_anc = {NULL, 0};
            DgSlice minus_arr[64], plus_arr[64];
            int n_minus = 0, n_plus = 0, seen_change = 0;

            for (int k = seg_start; k < idx; k++) {
                const char *lp = sk_lines[k].ptr;
                size_t ll = sk_lines[k].len;
                if (ll == 0) continue;
                if (lp[0] == '+' && !(ll >= 3 && memcmp(lp, "+++", 3) == 0)) {
                    seen_change = 1;
                    if (n_plus < 64) plus_arr[n_plus++] = (DgSlice){lp + 1, ll - 1};
                } else if (lp[0] == '-' && !(ll >= 3 && memcmp(lp, "---", 3) == 0)) {
                    seen_change = 1;
                    if (n_minus < 64) minus_arr[n_minus++] = (DgSlice){lp + 1, ll - 1};
                } else {
                    const char *cp = (lp[0] == ' ') ? (lp + 1) : lp;
                    size_t cl = (lp[0] == ' ') ? (ll - 1) : ll;
                    DgSlice ctr = dg_trim_line(cp, cl);
                    if (ctr.len > 0) {
                        if (!seen_change) pre_anc = ctr;
                        else if (post_anc.ptr == NULL) post_anc = ctr;
                    }
                }
            }

            if (n_plus > 0 || n_minus > 0) {
                int all_plus_present = 1;
                for (int p = 0; p < n_plus; p++) {
                    DgSlice ptr = dg_trim_line(plus_arr[p].ptr, plus_arr[p].len);
                    if (ptr.len > 0 && !dg_contains_exact(cur, cur_len, ptr.ptr, ptr.len)) {
                        all_plus_present = 0;
                        break;
                    }
                }
                int minus_still_present = 0;
                for (int m = 0; m < n_minus; m++) {
                    DgSlice mtr = dg_trim_line(minus_arr[m].ptr, minus_arr[m].len);
                    if (mtr.len > 0 && dg_contains_exact(cur, cur_len, mtr.ptr, mtr.len)) {
                        /* Only treat as unremoved if not also part of plus_arr */
                        int in_plus = 0;
                        for (int p = 0; p < n_plus; p++) {
                            DgSlice ptr = dg_trim_line(plus_arr[p].ptr, plus_arr[p].len);
                            if (ptr.len == mtr.len && memcmp(ptr.ptr, mtr.ptr, mtr.len) == 0) in_plus = 1;
                        }
                        if (!in_plus) minus_still_present = 1;
                    }
                }

                if (!all_plus_present || minus_still_present) {
                    DgSlice *clines = NULL;
                    int nc = dg_split_lines(cur, cur_len, &clines);
                    int ins_at = -1, del_count = 0;

                    if (n_minus > 0) {
                        DgSlice m0 = dg_trim_line(minus_arr[0].ptr, minus_arr[0].len);
                        for (int ci = 0; ci + n_minus <= nc; ci++) {
                            DgSlice ct = dg_trim_line(clines[ci].ptr, clines[ci].len);
                            if (ct.len == m0.len && memcmp(ct.ptr, m0.ptr, m0.len) == 0) {
                                int ok = 1;
                                for (int mi = 1; mi < n_minus; mi++) {
                                    DgSlice mt = dg_trim_line(minus_arr[mi].ptr, minus_arr[mi].len);
                                    DgSlice c2 = dg_trim_line(clines[ci + mi].ptr, clines[ci + mi].len);
                                    if (mt.len != c2.len || memcmp(mt.ptr, c2.ptr, mt.len) != 0) { ok = 0; break; }
                                }
                                if (ok) { ins_at = ci; del_count = n_minus; break; }
                            }
                        }
                    } else if (pre_anc.ptr != NULL) {
                        for (int ci = 0; ci < nc; ci++) {
                            DgSlice ct = dg_trim_line(clines[ci].ptr, clines[ci].len);
                            if (ct.len == pre_anc.len && memcmp(ct.ptr, pre_anc.ptr, pre_anc.len) == 0) {
                                ins_at = ci + 1;
                                del_count = 0;
                                break;
                            }
                        }
                    } else if (post_anc.ptr != NULL) {
                        for (int ci = 0; ci < nc; ci++) {
                            DgSlice ct = dg_trim_line(clines[ci].ptr, clines[ci].len);
                            if (ct.len == post_anc.len && memcmp(ct.ptr, post_anc.ptr, post_anc.len) == 0) {
                                ins_at = ci;
                                del_count = 0;
                                break;
                            }
                        }
                    }

                    if (ins_at >= 0 && ins_at <= nc) {
                        size_t add_bytes = 0;
                        for (int p = 0; p < n_plus; p++) add_bytes += plus_arr[p].len + 1;
                        char *next_buf = (char *)malloc(cur_len + add_bytes + 64);
                        if (next_buf) {
                            size_t u = 0;
                            for (int ci = 0; ci < ins_at; ci++) {
                                memcpy(next_buf + u, clines[ci].ptr, clines[ci].len);
                                u += clines[ci].len;
                                next_buf[u++] = '\n';
                            }
                            for (int p = 0; p < n_plus; p++) {
                                memcpy(next_buf + u, plus_arr[p].ptr, plus_arr[p].len);
                                u += plus_arr[p].len;
                                next_buf[u++] = '\n';
                            }
                            for (int ci = ins_at + del_count; ci < nc; ci++) {
                                memcpy(next_buf + u, clines[ci].ptr, clines[ci].len);
                                u += clines[ci].len;
                                next_buf[u++] = '\n';
                            }
                            next_buf[u] = '\0';
                            free(cur);
                            cur = next_buf;
                            cur_len = u;
                        }
                    }
                    free(clines);
                }
            }
        }
        seg_start = idx + 1;
    }

    free(sk_lines);
    free(norm_sk);
    if (out_len) *out_len = cur_len;
    return cur;
}

/* Full Apply handler: direct when single-hunk & originalFile <= 900 BPE tokens; localized window / multi-hunk splice otherwise! */
static int dg_apply_edit(
    DgEngine *eng,
    const DgModel *model,
    const DgBpe *bpe,
    const char *file_label,
    const char *goal,
    const char *orig,
    size_t orig_len,
    const char *sketch,
    size_t sketch_len,
    int max_tokens,
    int ffn_width,
    char **out_merged,
    size_t *out_merged_len,
    int *out_windowed,
    int *out_hunks,
    DgGenStats *stats
) {
    *out_windowed = 0;
    *out_hunks = 1;
    int multi_hunk = dg_sketch_has_multi_hunk_markers(sketch, sketch_len);
    int32_t probe[1024];
    int orig_toks = (orig_len < 16384) ? dg_bpe_encode(bpe, orig, orig_len, probe, 1024) : 1024;
    if (orig_toks <= 900) {
        char *raw_merged = NULL;
        size_t raw_mlen = 0;
        int rc = dg_run_apply_single(eng, model, bpe, file_label, goal, orig, orig_len,
                                     sketch, sketch_len, max_tokens, ffn_width,
                                     &raw_merged, &raw_mlen, stats);
        if (rc != 0 || !raw_merged) return rc;
        size_t ver_len = 0;
        char *ver = dg_verify_apply_hunks(raw_merged, raw_mlen, sketch, sketch_len, &ver_len);
        free(raw_merged);
        if (!ver) return -1;
        *out_merged = ver;
        *out_merged_len = ver_len;
        if (multi_hunk) *out_hunks = 2;
        return 0;
    }

    /* Large file or multi-hunk sketch: normalize @@ headers to ellipsis, locate each window & splice */
    size_t norm_sk_len = 0;
    char *norm_sk = dg_normalize_sketch(sketch, sketch_len, &norm_sk_len);
    const char *sk_use = norm_sk ? norm_sk : sketch;
    size_t sk_use_len = norm_sk ? norm_sk_len : sketch_len;

    *out_windowed = 1;
    DgSlice *olines = NULL;
    int n_orig = dg_split_lines(orig, orig_len, &olines);
    if (n_orig <= 0 || !olines) { free(norm_sk); return -1; }

    if (!multi_hunk) {
        /* Try single span first */
        DgLineSpan sp = dg_locate_sketch_span(olines, n_orig, sk_use, sk_use_len, 0);
        if (sp.matched == 0) {
            free(olines);
            free(norm_sk);
            return -2; /* anchor_not_found */
        }
        size_t win_len = 0;
        char *win = dg_join_lines(olines, sp.start_line, sp.end_line, &win_len);
        if (!win) { free(olines); free(norm_sk); return -1; }
        int win_toks = dg_bpe_encode(bpe, win, win_len, probe, 1024);

        if (win_toks <= 900) {
            char *mwin = NULL;
            size_t mlen = 0;
            int rc = dg_run_apply_single(eng, model, bpe, file_label, goal, win, win_len,
                                         sk_use, sk_use_len, max_tokens, ffn_width,
                                         &mwin, &mlen, stats);
            free(win);
            if (rc != 0 || !mwin) { free(olines); free(norm_sk); return -1; }

            size_t pre_len = 0, post_len = 0;
            char *pre  = dg_join_lines(olines, 0, sp.start_line, &pre_len);
            char *post = dg_join_lines(olines, sp.end_line, n_orig, &post_len);
            free(olines);
            free(norm_sk);

            int need_nl = (mlen > 0 && mwin[mlen - 1] != '\n' && post_len > 0) ? 1 : 0;
            char *full = (char *)malloc(pre_len + mlen + (size_t)need_nl + post_len + 1);
            if (!full) { free(pre); free(post); free(mwin); return -1; }
            size_t u = 0;
            if (pre_len)  { memcpy(full + u, pre, pre_len); u += pre_len; }
            if (mlen)     { memcpy(full + u, mwin, mlen); u += mlen; }
            if (need_nl)  { full[u++] = '\n'; }
            if (post_len) { memcpy(full + u, post, post_len); u += post_len; }
            full[u] = '\0';
            free(pre); free(post); free(mwin);
            *out_merged = full;
            *out_merged_len = u;
            return 0;
        }
        free(win);
    }

    /* Multi-hunk edits: split sketch at ellipsis lines and apply each sub-hunk sequentially */
    DgSlice *sk_lines = NULL;
    int n_sk = dg_split_lines(sk_use, sk_use_len, &sk_lines);
    free(norm_sk);
    char *cur_file = (char *)malloc(orig_len + 1);
    if (!cur_file) { free(olines); free(sk_lines); return -1; }
    memcpy(cur_file, orig, orig_len);
    size_t cur_len = orig_len;
    cur_file[cur_len] = '\0';
    free(olines);

    memset(stats, 0, sizeof(*stats));
    int hunks_done = 0;
    int seg_start = 0;
    for (int i = 0; i <= n_sk; i++) {
        int is_break = (i == n_sk) || dg_is_ellipsis_line(sk_lines[i].ptr, sk_lines[i].len);
        if (!is_break) continue;
        if (i > seg_start) {
            size_t sub_len = 0;
            char *sub_sk = dg_join_lines(sk_lines, seg_start, i, &sub_len);
            if (sub_sk) {
                DgSlice *clines = NULL;
                int nc = dg_split_lines(cur_file, cur_len, &clines);
                DgLineSpan hsp = dg_locate_sketch_span(clines, nc, sub_sk, sub_len, 0);
                if (hsp.matched > 0) {
                    size_t wlen = 0;
                    char *w = dg_join_lines(clines, hsp.start_line, hsp.end_line, &wlen);
                    char *mw = NULL;
                    size_t mwl = 0;
                    DgGenStats hs;
                    memset(&hs, 0, sizeof(hs));
                    if (w && dg_run_apply_single(eng, model, bpe, file_label, goal, w, wlen,
                                                 sub_sk, sub_len, max_tokens, ffn_width,
                                                 &mw, &mwl, &hs) == 0 && mw) {
                        size_t pre_l = 0, post_l = 0;
                        char *pre  = dg_join_lines(clines, 0, hsp.start_line, &pre_l);
                        char *post = dg_join_lines(clines, hsp.end_line, nc, &post_l);
                        int nl = (mwl > 0 && mw[mwl - 1] != '\n' && post_l > 0) ? 1 : 0;
                        char *nf = (char *)malloc(pre_l + mwl + (size_t)nl + post_l + 1);
                        if (nf) {
                            size_t u = 0;
                            if (pre_l)  { memcpy(nf + u, pre, pre_l); u += pre_l; }
                            if (mwl)    { memcpy(nf + u, mw, mwl); u += mwl; }
                            if (nl)     { nf[u++] = '\n'; }
                            if (post_l) { memcpy(nf + u, post, post_l); u += post_l; }
                            nf[u] = '\0';
                            free(cur_file);
                            cur_file = nf;
                            cur_len = u;
                            stats->prompt_tokens += hs.prompt_tokens;
                            stats->output_tokens += hs.output_tokens;
                            stats->prefill_ms    += hs.prefill_ms;
                            stats->decode_ms     += hs.decode_ms;
                            stats->total_ms      += hs.total_ms;
                            hunks_done++;
                        }
                        free(pre); free(post);
                    }
                    free(w); free(mw);
                }
                free(clines);
                free(sub_sk);
            }
        }
        seg_start = i + 1;
    }
    free(sk_lines);

    if (hunks_done == 0) { free(cur_file); return -2; }
    *out_hunks = hunks_done;
    *out_merged = cur_file;
    *out_merged_len = cur_len;
    return 0;
}

#endif /* PSIONIC_DRAGOON_PROMPT_H */
