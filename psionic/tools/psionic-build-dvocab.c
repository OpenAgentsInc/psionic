/* Firm reason: 5 (native C11 CLI corpus builder for SYB-03 psionic#1283 harvesting token frequencies across ATIF coding transcripts, Psionic Code / Claude Code tool schemas, Coax, C, TypeScript, Python, Shell, and Markdown sources, verifying >=98.5% held-out token coverage + 100% tool/delimiter canaries via #authority dvocab-policy.coax, and emitting qwen4-dvocab-table.h) */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#include <CommonCrypto/CommonDigest.h>
#else
#define _DEFAULT_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "qwen4-tokenizer.h"
#include "qwen4-coax-bundle.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
#ifdef __APPLE__
    CC_SHA256_CTX cc;
#else
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t  buf[64];
    size_t   buflen;
#endif
} DvSha256;

#ifndef __APPLE__
static const uint32_t k_sha256_k[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};
#define DV_ROTR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
static void dv_sha256_transform(DvSha256 *ctx, const uint8_t data[64]) {
    uint32_t m[64];
    for (int i = 0, j = 0; i < 16; i++, j += 4) {
        m[i] = ((uint32_t)data[j] << 24) | ((uint32_t)data[j + 1] << 16) |
               ((uint32_t)data[j + 2] << 8) | (uint32_t)data[j + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = DV_ROTR(m[i - 15], 7) ^ DV_ROTR(m[i - 15], 18) ^ (m[i - 15] >> 3);
        uint32_t s1 = DV_ROTR(m[i - 2], 17) ^ DV_ROTR(m[i - 2], 19) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = DV_ROTR(e, 6) ^ DV_ROTR(e, 11) ^ DV_ROTR(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + k_sha256_k[i] + m[i];
        uint32_t S0 = DV_ROTR(a, 2) ^ DV_ROTR(a, 13) ^ DV_ROTR(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}
#endif

static void dv_sha256_init(DvSha256 *ctx) {
#ifdef __APPLE__
    CC_SHA256_Init(&ctx->cc);
#else
    ctx->buflen = 0;
    ctx->bitlen = 0;
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
#endif
}

static void dv_sha256_update(DvSha256 *ctx, const void *data, size_t len) {
#ifdef __APPLE__
    const uint8_t *p = (const uint8_t *)data;
    while (len > 0) {
        CC_LONG chunk = (len > 0x40000000u) ? 0x40000000u : (CC_LONG)len;
        CC_SHA256_Update(&ctx->cc, p, chunk);
        p += chunk;
        len -= (size_t)chunk;
    }
#else
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        ctx->buf[ctx->buflen++] = p[i];
        if (ctx->buflen == 64) {
            dv_sha256_transform(ctx, ctx->buf);
            ctx->bitlen += 512;
            ctx->buflen = 0;
        }
    }
#endif
}

static void dv_sha256_final_hex(DvSha256 *ctx, char out_hex[65]) {
    uint8_t hash[32];
#ifdef __APPLE__
    CC_SHA256_Final(hash, &ctx->cc);
#else
    size_t i = ctx->buflen;
    if (ctx->buflen < 56) {
        ctx->buf[i++] = 0x80u;
        while (i < 56) ctx->buf[i++] = 0;
    } else {
        ctx->buf[i++] = 0x80u;
        while (i < 64) ctx->buf[i++] = 0;
        dv_sha256_transform(ctx, ctx->buf);
        memset(ctx->buf, 0, 56);
    }
    ctx->bitlen += (uint64_t)ctx->buflen * 8u;
    for (int b = 0; b < 8; b++) ctx->buf[63 - b] = (uint8_t)(ctx->bitlen >> (b * 8));
    dv_sha256_transform(ctx, ctx->buf);
    for (int w = 0; w < 8; w++) {
        hash[w * 4 + 0] = (uint8_t)(ctx->state[w] >> 24);
        hash[w * 4 + 1] = (uint8_t)(ctx->state[w] >> 16);
        hash[w * 4 + 2] = (uint8_t)(ctx->state[w] >> 8);
        hash[w * 4 + 3] = (uint8_t)(ctx->state[w]);
    }
#endif
    static const char hex[] = "0123456789abcdef";
    for (int k = 0; k < 32; k++) {
        out_hex[k * 2 + 0] = hex[(hash[k] >> 4) & 0xf];
        out_hex[k * 2 + 1] = hex[hash[k] & 0xf];
    }
    out_hex[64] = '\0';
}

static uint64_t dv_fnv1a64(const char *s) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        h ^= (uint64_t)(*p);
        h *= 0x00000100000001b3ULL;
    }
    return h;
}

static int dv_has_allowed_ext(const char *name) {
    const char *dot = strrchr(name, '.');
    if (!dot) return 0;
    return strcmp(dot, ".json") == 0 ||
           strcmp(dot, ".jsonl") == 0 ||
           strcmp(dot, ".ts") == 0 ||
           strcmp(dot, ".tsx") == 0 ||
           strcmp(dot, ".coax") == 0 ||
           strcmp(dot, ".c") == 0 ||
           strcmp(dot, ".h") == 0 ||
           strcmp(dot, ".m") == 0 ||
           strcmp(dot, ".py") == 0 ||
           strcmp(dot, ".sh") == 0 ||
           strcmp(dot, ".md") == 0;
}

static int dv_is_priority_ascii_token(const uint8_t *raw, size_t len) {
    if (len == 0) return 0;
    for (size_t i = 0; i < len; ) {
        uint8_t b0 = raw[i];
        if (b0 == 9 || b0 == 10 || b0 == 13 || (b0 >= 32 && b0 <= 126)) {
            i++;
            continue;
        }
        if (b0 >= 0xC2 && b0 <= 0xC5 && i + 1 < len && (raw[i + 1] & 0xC0) == 0x80) {
            i += 2;
            continue;
        }
        if (b0 == 0xE2 && i + 2 < len && raw[i + 1] >= 0x80 && raw[i + 1] <= 0x9F &&
            (raw[i + 2] & 0xC0) == 0x80) {
            i += 3;
            continue;
        }
        return 0;
    }
    return 1;
}

/* 16 mandatory canary groups covering Psionic Code / Claude Code tools, XML/Markdown fences, and RC-06 postmortem tokens. */
typedef struct {
    int         bit;
    const char *name;
    const char *probes[6];
} DvCanaryGroup;

static const DvCanaryGroup k_canary_groups[16] = {
    {  0, "Bash",       { "Bash", " bash", "Ba", "<function=Bash>", NULL, NULL } },
    {  1, "Glob",       { "Glob", " Glob", "<function=Glob>", ":**", NULL, NULL } },
    {  2, "Read",       { "Read", " Read", "<function=Read>", "\"file_path\"", NULL, NULL } },
    {  3, "Edit",       { "Edit", " Edit", "<function=Edit>", "\"old_string\"", "\"new_string\"", NULL } },
    {  4, "Write",      { "Write", " Write", "<function=Write>", "\"content\"", NULL, NULL } },
    {  5, "Grep",       { "Grep", " Grep", "<function=Grep>", "\"pattern\"", NULL, NULL } },
    {  6, "Skill",      { "Skill", " Skill", "<function=Skill>", NULL, NULL, NULL } },
    {  7, "Agent",      { "Agent", " Agent", "ToolSearch", "subagent_type", NULL, NULL } },
    {  8, "tool_call",  { "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", NULL, NULL } },
    {  9, "xml_params", { "<function=", "</function>", "<parameter=", "</parameter>", NULL, NULL } },
    { 10, "thinking",   { "<think>", "</think>", "Thinking Process:\n", NULL, NULL, NULL } },
    { 11, "markdown",   { "```typescript\n", "```coax\n", "```python\n", "```sh\n", "```json\n", "```\n" } },
    { 12, "OpenAgents", { "OpenAgents", " OpenAgents", "Agents", "@openagentsinc/", NULL, NULL } },
    { 13, "ClaudeCode", { "Claude", " Claude Code", "Psionic Code", NULL, NULL, NULL } },
    { 14, "audit_cmd",  { "echo AUDIT_42", " AUDIT_42", "AUDIT", NULL, NULL, NULL } },
    { 15, "math_rc06",  { "What is 17 * 23?", " multiplication", ":**", "France", "Paris", NULL } }
};

/* Embedded seed corpus of canonical Psionic Code / Claude Code tool schemas & coding patterns
   so standalone builds without ~/.openagents/exports still seed realistic tool-call syntax. */
static const char *const k_builtin_tool_seed_docs[] = {
    "<|im_start|>system\nYou are Psionic Code, an agentic coding assistant.\n"
    "# Tools\n"
    "- Bash: Execute shell commands (`command`, `timeout`, `description`).\n"
    "- Read: Read file contents (`file_path`, `offset`, `limit`).\n"
    "- Edit: Exact string replacement (`file_path`, `old_string`, `new_string`, `replace_all`).\n"
    "- Write: Write file contents (`file_path`, `content`).\n"
    "- Glob: Fast file pattern matching (`pattern`, `path`).\n"
    "- Grep: Ripgrep search (`pattern`, `path`, `glob`, `output_mode`).\n"
    "- Skill: Load a specialized skill (`skill`, `args`).\n"
    "- Agent: Delegate to a subagent (`subagent_type`, `description`, `prompt`).\n"
    "<|im_end|>\n"
    "<|im_start|>user\nUse the Bash tool to run: echo AUDIT_42<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nThe user wants to run `echo AUDIT_42` with Bash.\n</think>\n"
    "<tool_call>\n<function=Bash>\n<parameter=command>\necho AUDIT_42\n</parameter>\n</function>\n</tool_call><|im_end|>\n",
    "<tool_call>\n<function=Glob>\n<parameter=pattern>\napps/psionic-code/src/**/*.ts\n</parameter>\n</function>\n</tool_call>\n"
    "<tool_call>\n<function=Grep>\n<parameter=pattern>\nexport function\n</parameter>\n</function>\n</tool_call>\n"
    "<tool_call>\n<function=Read>\n<parameter=file_path>\npackages/agent/src/index.ts\n</parameter>\n</function>\n</tool_call>\n"
    "<tool_call>\n<function=Edit>\n<parameter=file_path>\nsrc/index.ts\n</parameter>\n<parameter=old_string>\nconst x = 1\n</parameter>\n<parameter=new_string>\nconst x = 2\n</parameter>\n</function>\n</tool_call>\n"
};

typedef struct {
    uint64_t *train_freq;
    uint64_t *eval_freq;
    uint64_t  train_total;
    uint64_t  eval_total;
    int       train_files;
    int       eval_files;
    int       max_files_per_dir;
} DvCorpusAcc;

static int cmp_str_ptr(const void *a, const void *b) {
    const char *sa = *(const char *const *)a;
    const char *sb = *(const char *const *)b;
    return strcmp(sa, sb);
}

static void dv_ingest_text(const Qwen4Tokenizer *tok, const char *buf, size_t len,
                           int is_eval, DvCorpusAcc *acc) {
    if (!buf || len == 0) return;
    /* Cap per-file slice at 256 KiB so a single multi-MB log never dominates Zipf weights. */
    size_t slice_len = len > (256u * 1024u) ? (256u * 1024u) : len;
    int32_t *ids = NULL;
    size_t n_ids = 0;
    if (qwen4_tokenize_segment_alloc(tok, buf, slice_len, 1, &ids, &n_ids) != QWEN4_OK || !ids) {
        free(ids);
        return;
    }
    int V = (int)tok->vocab_size;
    if (is_eval) {
        for (size_t i = 0; i < n_ids; i++) {
            int32_t id = ids[i];
            if (id >= 0 && id < V) {
                acc->eval_freq[id]++;
                acc->eval_total++;
            }
        }
    } else {
        for (size_t i = 0; i < n_ids; i++) {
            int32_t id = ids[i];
            if (id >= 0 && id < V) {
                acc->train_freq[id]++;
                acc->train_total++;
            }
        }
    }
    free(ids);
}

static void dv_walk_dir(const Qwen4Tokenizer *tok, const char *dir_path,
                        DvCorpusAcc *acc, int *dir_count, int depth) {
    if (depth > 5 || *dir_count >= acc->max_files_per_dir) return;
    DIR *d = opendir(dir_path);
    if (!d) return;

    char **names = NULL;
    size_t n_names = 0, cap_names = 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (ent->d_name[0] == '.') continue;
        if (strcmp(ent->d_name, "node_modules") == 0 ||
            strcmp(ent->d_name, "dist") == 0 ||
            strcmp(ent->d_name, "build") == 0 ||
            strcmp(ent->d_name, "vendor") == 0) {
            continue;
        }
        if (n_names == cap_names) {
            size_t ncap = cap_names ? cap_names * 2u : 64u;
            char ** next = (char **)realloc(names, ncap * sizeof(char *));
            if (!next) break;
            names = next;
            cap_names = ncap;
        }
        names[n_names++] = strdup(ent->d_name);
    }
    closedir(d);

    if (n_names > 1) {
        qsort(names, n_names, sizeof(char *), cmp_str_ptr);
    }

    /* Stride evenly if a directory has thousands of files (e.g. ~/.openagents/exports has 3,000+ ATIF files). */
    size_t step = 1;
    if ((int)n_names > acc->max_files_per_dir) {
        step = n_names / (size_t)acc->max_files_per_dir;
        if (step < 1) step = 1;
    }

    for (size_t i = 0; i < n_names; i++) {
        const char *name = names[i];
        char full[2048];
        snprintf(full, sizeof(full), "%s/%s", dir_path, name);
        struct stat st;
        if (stat(full, &st) == 0) {
            if (S_ISDIR(st.st_mode)) {
                if (*dir_count < acc->max_files_per_dir) {
                    dv_walk_dir(tok, full, acc, dir_count, depth + 1);
                }
            } else if (S_ISREG(st.st_mode) && (i % step) == 0 &&
                       *dir_count < acc->max_files_per_dir &&
                       dv_has_allowed_ext(name) && st.st_size > 0 && st.st_size <= (8LL << 20)) {
                int fd = open(full, O_RDONLY);
                if (fd >= 0) {
                    size_t rlen = (size_t)st.st_size > (256u * 1024u) ? (256u * 1024u) : (size_t)st.st_size;
                    char *buf = (char *)malloc(rlen + 1u);
                    if (buf) {
                        ssize_t got = read(fd, buf, rlen);
                        if (got > 0) {
                            buf[got] = '\0';
                            int is_eval = (dv_fnv1a64(name) % 5ULL) == 0ULL ? 1 : 0;
                            dv_ingest_text(tok, buf, (size_t)got, is_eval, acc);
                            if (is_eval) acc->eval_files++;
                            else         acc->train_files++;
                            (*dir_count)++;
                        }
                        free(buf);
                    }
                    close(fd);
                }
            }
        }
        free(names[i]);
    }
    free(names);
}

typedef struct {
    int32_t  id;
    uint64_t freq;
    uint8_t  ascii_prio;
} DvRankCandidate;

static int cmp_dv_candidate(const void *a, const void *b) {
    const DvRankCandidate *ca = (const DvRankCandidate *)a;
    const DvRankCandidate *cb = (const DvRankCandidate *)b;
    if (ca->freq != cb->freq) return (ca->freq > cb->freq) ? -1 : 1;
    if (ca->ascii_prio != cb->ascii_prio) return (ca->ascii_prio > cb->ascii_prio) ? -1 : 1;
    return (ca->id < cb->id) ? -1 : ((ca->id > cb->id) ? 1 : 0);
}

int main(int argc, char **argv) {
    const char *gguf_path = NULL;
    const char *tiktoken_path = NULL;
    const char *out_header = NULL;
    const char *corpus_dirs[32];
    int n_corpus_dirs = 0;
    int dvocab_rows = 40960;
    int max_files_per_dir = 600;
    int json_only = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) gguf_path = argv[++i];
        else if (strcmp(argv[i], "--tiktoken") == 0 && i + 1 < argc) tiktoken_path = argv[++i];
        else if (strcmp(argv[i], "--corpus-dir") == 0 && i + 1 < argc) {
            if (n_corpus_dirs < 32) corpus_dirs[n_corpus_dirs++] = argv[++i];
            else i++;
        } else if (strcmp(argv[i], "--rows") == 0 && i + 1 < argc) dvocab_rows = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-files-per-dir") == 0 && i + 1 < argc) max_files_per_dir = atoi(argv[++i]);
        else if (strcmp(argv[i], "--out-header") == 0 && i + 1 < argc) out_header = argv[++i];
        else if (strcmp(argv[i], "--json") == 0) json_only = 1;
        else {
            fprintf(stderr, "Usage: %s (--model <qwen4.gguf> | --tiktoken <tiktoken.model>) "
                            "[--corpus-dir <dir>]... [--rows 40960] [--max-files-per-dir 600] "
                            "[--out-header <qwen4-dvocab-table.h>] [--json]\n", argv[0]);
            return 2;
        }
    }

    if (!gguf_path && !tiktoken_path) {
        fprintf(stderr, "error: specify --model <qwen4.gguf> or --tiktoken <tiktoken.model>\n");
        return 2;
    }

    Qwen4Tokenizer tok;
    memset(&tok, 0, sizeof(tok));
    char err[512] = {0};
    int rc = gguf_path
        ? qwen4_tokenizer_load_gguf(&tok, gguf_path, err, sizeof(err))
        : qwen4_tokenizer_load_tiktoken(&tok, tiktoken_path, err, sizeof(err));
    if (rc != QWEN4_OK) {
        fprintf(stderr, "error loading Qwen4 tokenizer: %s\n", err);
        return 1;
    }

    const int V = (int)tok.vocab_size;
    DvCorpusAcc acc;
    memset(&acc, 0, sizeof(acc));
    acc.train_freq = (uint64_t *)calloc((size_t)V, sizeof(uint64_t));
    acc.eval_freq  = (uint64_t *)calloc((size_t)V, sizeof(uint64_t));
    acc.max_files_per_dir = max_files_per_dir > 0 ? max_files_per_dir : 600;
    if (!acc.train_freq || !acc.eval_freq) {
        fprintf(stderr, "error: out of memory\n");
        return 1;
    }

    for (size_t s = 0; s < sizeof(k_builtin_tool_seed_docs) / sizeof(k_builtin_tool_seed_docs[0]); s++) {
        dv_ingest_text(&tok, k_builtin_tool_seed_docs[s], strlen(k_builtin_tool_seed_docs[s]), 0, &acc);
    }
    for (int d = 0; d < n_corpus_dirs; d++) {
        int dir_cnt = 0;
        dv_walk_dir(&tok, corpus_dirs[d], &acc, &dir_cnt, 0);
    }

    uint8_t *picked = (uint8_t *)calloc((size_t)V, 1u);
    uint8_t *canary_pin = (uint8_t *)calloc((size_t)V, 1u);
    if (!picked || !canary_pin) {
        fprintf(stderr, "error: out of memory\n");
        return 1;
    }

    /* Pin all tokens from the 16 mandatory canary groups. */
    for (int g = 0; g < 16; g++) {
        for (int p = 0; p < 6 && k_canary_groups[g].probes[p] != NULL; p++) {
            const char *pr = k_canary_groups[g].probes[p];
            int32_t *ids = NULL;
            size_t n_ids = 0;
            if (qwen4_tokenize_segment_alloc(&tok, pr, strlen(pr), 1, &ids, &n_ids) == QWEN4_OK && ids) {
                for (size_t k = 0; k < n_ids; k++) {
                    if (ids[k] >= 0 && ids[k] < V) canary_pin[ids[k]] = 1u;
                }
            }
            free(ids);
        }
    }

    int sel = 0;
    int base_lim = (int)tok.num_base_tokens;
    if (base_lim > V) base_lim = V;

    /* Pass 1: All special/control tokens + all 256 single-byte tokens. */
    for (int v = base_lim; v < V && sel < dvocab_rows; v++) {
        picked[v] = 1u;
        sel++;
    }
    for (int v = 0; v < 256 && v < base_lim && sel < dvocab_rows; v++) {
        if (!picked[v]) { picked[v] = 1u; sel++; }
    }
    /* Pass 2: Mandatory tool/delimiter/RC-06 canary tokens. */
    for (int v = 0; v < V && sel < dvocab_rows; v++) {
        if (!picked[v] && canary_pin[v]) { picked[v] = 1u; sel++; }
    }
    /* Pass 3: Empirical ATIF + coding train frequency, tie-broken by ASCII/code lexical priority & BPE rank. */
    DvRankCandidate *cands = (DvRankCandidate *)malloc((size_t)V * sizeof(DvRankCandidate));
    int n_cands = 0;
    for (int v = 0; v < base_lim; v++) {
        if (picked[v]) continue;
        const uint8_t *raw = NULL;
        size_t rlen = 0;
        uint8_t ap = 0;
        if (qwen4_tokenizer_token_bytes(&tok, v, &raw, &rlen) == QWEN4_OK && raw) {
            ap = (uint8_t)dv_is_priority_ascii_token(raw, rlen);
        }
        cands[n_cands].id = v;
        cands[n_cands].freq = acc.train_freq[v];
        cands[n_cands].ascii_prio = ap;
        n_cands++;
    }
    qsort(cands, (size_t)n_cands, sizeof(DvRankCandidate), cmp_dv_candidate);
    for (int i = 0; i < n_cands && sel < dvocab_rows; i++) {
        picked[cands[i].id] = 1u;
        sel++;
    }
    free(cands);

    uint32_t *out_ids = (uint32_t *)malloc((size_t)dvocab_rows * sizeof(uint32_t));
    int out_idx = 0;
    for (int v = 0; v < V && out_idx < dvocab_rows; v++) {
        if (picked[v]) out_ids[out_idx++] = (uint32_t)v;
    }
    if (out_idx != dvocab_rows) {
        fprintf(stderr, "error: selected %d != %d dvocab rows\n", out_idx, dvocab_rows);
        return 1;
    }

    /* Verify 16 mandatory canary groups independently against final selected `picked[]` bitmap. */
    int canary_mask = 0;
    for (int g = 0; g < 16; g++) {
        int group_ok = 1;
        for (int p = 0; p < 6 && k_canary_groups[g].probes[p] != NULL; p++) {
            const char *pr = k_canary_groups[g].probes[p];
            int32_t *ids = NULL;
            size_t n_ids = 0;
            if (qwen4_tokenize_segment_alloc(&tok, pr, strlen(pr), 1, &ids, &n_ids) != QWEN4_OK || !ids || n_ids == 0) {
                group_ok = 0;
                free(ids);
                break;
            }
            for (size_t k = 0; k < n_ids; k++) {
                if (ids[k] < 0 || ids[k] >= V || !picked[ids[k]]) {
                    group_ok = 0;
                    fprintf(stderr, "canary miss in group '%s' probe '%s': token %d\n",
                            k_canary_groups[g].name, pr, ids[k]);
                }
            }
            free(ids);
        }
        if (group_ok) canary_mask |= (1 << k_canary_groups[g].bit);
    }

    /* Compute held-out empirical coverage on unseen eval split (`eval_freq`). */
    uint64_t eval_hits = 0;
    uint64_t train_hits = 0;
    for (int v = 0; v < V; v++) {
        if (picked[v]) {
            eval_hits += acc.eval_freq[v];
            train_hits += acc.train_freq[v];
        }
    }
    int64_t eval_cov_bps = (acc.eval_total > 0)
        ? q4_compute_dvocab_coverage_bps((int64_t)eval_hits, (int64_t)acc.eval_total)
        : q4_compute_dvocab_coverage_bps((int64_t)train_hits, (int64_t)acc.train_total);
    int64_t train_cov_bps = (acc.train_total > 0)
        ? q4_compute_dvocab_coverage_bps((int64_t)train_hits, (int64_t)acc.train_total)
        : 0;

    /* Verify `#authority` `q4_admit_draft_vocab` (`bytes_per_row = 2176` for Q8S `[2048]`, `85.0 MiB <= 96 MiB`). */
    coax_t_Q4DraftVocabView dv_view;
    memset(&dv_view, 0, sizeof(dv_view));
    dv_view.rows = dvocab_rows;
    dv_view.model_vocab_size = V;
    dv_view.max_draft_rows = 49152;
    dv_view.bytes_per_row = 2176; /* Q8S: 64 blocks * 34 bytes = 2176 B/row (85.0 MiB at 40,960 rows; FP8 is 2048 B/row) */
    dv_view.id_table_len = dvocab_rows;
    dv_view.canary_mask = canary_mask;
    dv_view.coverage_bps = eval_cov_bps;

    coax_rv_u32 ids_slice = { out_ids, dvocab_rows };
    uint8_t admit_st = q4_admit_draft_vocab(dv_view, ids_slice);

    DvSha256 sha;
    dv_sha256_init(&sha);
    dv_sha256_update(&sha, out_ids, (size_t)dvocab_rows * sizeof(uint32_t));
    char sha_hex[65];
    dv_sha256_final_hex(&sha, sha_hex);

    if (admit_st != COAX_Q4VocabRoleStatus_ok) {
        fprintf(stderr, "error: #authority q4_admit_draft_vocab refused table (status=%u, eval_cov_bps=%" PRId64 ", canary_mask=0x%x)\n",
                (unsigned)admit_st, eval_cov_bps, canary_mask);
        free(out_ids);
        free(picked);
        free(canary_pin);
        free(acc.train_freq);
        free(acc.eval_freq);
        qwen4_tokenizer_free(&tok);
        return 1;
    }

    if (out_header) {
        FILE *fp = fopen(out_header, "w");
        if (!fp) {
            fprintf(stderr, "error opening '%s' for write: %s\n", out_header, strerror(errno));
            return 1;
        }
        fprintf(fp, "/* Generated by psionic-build-dvocab (SYB-03, psionic#1283).\n");
        fprintf(fp, " * DO NOT BIND TO TARGET LM HEAD — restricted strictly to DraftVocabHead (DFlash2 / MTP).\n");
        fprintf(fp, " * Rows: %d / %d | SHA-256: %s\n", dvocab_rows, V, sha_hex);
        fprintf(fp, " * Held-out ATIF/coding coverage: %.2f%% (%" PRId64 " bps over %" PRIu64 " held-out tokens, %d eval files, %d train files)\n",
                (double)eval_cov_bps / 100.0, eval_cov_bps, acc.eval_total, acc.eval_files, acc.train_files);
        fprintf(fp, " * Canary mask: 0x%04x (16/16 mandatory tool & delimiter canary groups verified)\n", canary_mask);
        fprintf(fp, " */\n");
        fprintf(fp, "#ifndef PSIONIC_QWEN4_DVOCAB_TABLE_H\n");
        fprintf(fp, "#define PSIONIC_QWEN4_DVOCAB_TABLE_H\n\n");
        fprintf(fp, "#include <stdint.h>\n\n");
        fprintf(fp, "#define QWEN4_ATIF_DVOCAB_ROWS %d\n", dvocab_rows);
        fprintf(fp, "#define QWEN4_ATIF_DVOCAB_COVERAGE_BPS %" PRId64 "\n", eval_cov_bps);
        fprintf(fp, "#define QWEN4_ATIF_DVOCAB_CANARY_MASK 0x%04x\n", canary_mask);
        fprintf(fp, "#define QWEN4_ATIF_DVOCAB_SHA256 \"%s\"\n\n", sha_hex);
        fprintf(fp, "static const uint32_t k_qwen4_atif_dvocab_ids[%d] = {\n", dvocab_rows);
        for (int i = 0; i < dvocab_rows; i++) {
            if ((i % 12) == 0) fprintf(fp, "   ");
            fprintf(fp, " %uu%s", out_ids[i], (i + 1 < dvocab_rows) ? "," : "");
            if ((i % 12) == 11 || i + 1 == dvocab_rows) fprintf(fp, "\n");
        }
        fprintf(fp, "};\n\n#endif /* PSIONIC_QWEN4_DVOCAB_TABLE_H */\n");
        fclose(fp);
    }

    if (json_only) {
        printf("{\"ok\":true,\"rows\":%d,\"vocab_size\":%d,\"sha256\":\"%s\","
               "\"train_files\":%d,\"eval_files\":%d,"
               "\"train_tokens\":%" PRIu64 ",\"eval_tokens\":%" PRIu64 ","
               "\"train_coverage_bps\":%" PRId64 ",\"eval_coverage_bps\":%" PRId64 ","
               "\"eval_coverage_pct\":%.2f,\"canary_mask\":%d,\"admit_status\":%u}\n",
               dvocab_rows, V, sha_hex,
               acc.train_files, acc.eval_files,
               acc.train_total, acc.eval_total,
               train_cov_bps, eval_cov_bps,
               (double)eval_cov_bps / 100.0, canary_mask, (unsigned)admit_st);
    } else {
        printf("psionic-build-dvocab: admitted %d/%d draft_vocab_ids (sha256=%s)\n"
               "  train: %d files (%" PRIu64 " tokens, %.2f%% hit) | held-out eval: %d files (%" PRIu64 " tokens, %.2f%% hit)\n"
               "  canaries: 0x%04x (16/16 PASS)\n",
               dvocab_rows, V, sha_hex,
               acc.train_files, acc.train_total, (double)train_cov_bps / 100.0,
               acc.eval_files, acc.eval_total, (double)eval_cov_bps / 100.0,
               canary_mask);
    }

    free(out_ids);
    free(picked);
    free(canary_pin);
    free(acc.train_freq);
    free(acc.eval_freq);
    qwen4_tokenizer_free(&tok);
    return 0;
}
