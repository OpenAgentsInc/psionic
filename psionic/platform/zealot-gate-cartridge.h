/* Firm reason: 5 (native zero-Python C11 ZCT1 v2 Cartridge loader, #authority admission via
   zc_admit_cartridge, surgical L04..L14 Q/O LoRA solo & superposed forward pass, and
   /v1/cartridges + /v1/zealot/cartridge HTTP handlers for psionic-zealot-gate-serve). */
#ifndef PSIONIC_ZEALOT_GATE_CARTRIDGE_H
#define PSIONIC_ZEALOT_GATE_CARTRIDGE_H

#include <dirent.h>

#define ZG_MAX_CARTRIDGES 16
#define ZG_MAX_SLOTS      128

static const char *ZG_ROUTE_LABELS[3] = {
    "FAST_LOCAL", "MEDIUM_EDIT", "DEEP_FRONTIER"
};
static const char *ZG_ROUTE_AGY_LABELS[4] = {
    "S1_LOCAL_FAST", "S1_SURVEY_THEN_S2_NEON", "S2_CARBON_DEEP", "S2_MULTI_WORKTREE_EPIC"
};
static const char *ZG_VERIFY_LABELS[3] = {
    "VERIFIED", "UNVERIFIED", "FAILED"
};
static const char *ZG_META_ATTN_LABELS[4] = {
    "OMIT", "SUMMARIZE", "KEEP_HEADER", "VERBATIM"
};
static const char *ZG_FLAG_SEC_LABELS[7] = {
    "CLEAN", "SQLI", "CMDI", "PATH_TRAV", "SECRET", "SSRF", "AUTH_BYPASS"
};
static const char *ZG_UI_NAV_LABELS[4] = {
    "UI_COMMAND", "CONFIG_QUERY", "DESTRUCTIVE_UI_CONFIRM", "PASSTHROUGH_CODING"
};

/* Default canonical SHA-256 of frozen OpenAgents/zealot-base-96m-v1 EMA trunk weights */
static const char *ZG_DEFAULT_BASE_TRUNK_SHA256_HEX =
    "47da13a849d5fa112ad43d65ac15fa838997f98d35872ebe944f4a7b19e5c78b";

typedef struct {
    const uint8_t *mmap_base;
    size_t         mmap_bytes;
    int            mmap_fd;
    Zq8Hdr         hdr;
    const int8_t  *emb_codes;
    const float   *emb_scales;
    ZgLayerPtrs    layers[16];
    const float   *final_norm;
    float          inv_freq[32];
    int            loaded;
    char           path[4096];
} ZgBaseTrunk;

typedef struct {
    int    has_q;
    int    has_o;
    int    rank_q;
    int    rank_o;
    int    d_out_q; /* 1024 for w_qkv (768 Q + 128 K + 128 V) or 768 for legacy Q-only */
    int    d_out_o; /* 768 for w_o */
    float *aq; /* [rank_q, 768] */
    float *bq; /* [d_out_q, rank_q] (lora_scale pre-folded in ZCT1) */
    float *ao; /* [rank_o, 768] */
    float *bo; /* [d_out_o, rank_o] (lora_scale pre-folded in ZCT1) */
} ZgCartLoraLayer;

typedef struct {
    char            id[65];
    char            path[4096];
    char            sha256_hex[65];
    char            head_topo[32];
    int             head_rows;
    int             n_lora_slices;
    int             lora_rank;
    double          t_cal;
    double          q_alpha;
    size_t          zct1_bytes;
    int             admitted;
    ZgCartLoraLayer lora[16];
    float          *w_head; /* [head_rows, 768] */
    float          *b_head; /* [head_rows] */
} ZgCartridge;

typedef struct {
    ZgBaseTrunk base_trunk;
    uint8_t     bpe_sha256[32];
    uint8_t     expected_trunk_sha256[32];
    ZgCartridge items[ZG_MAX_CARTRIDGES];
    int         count;
} ZgCartridgeBank;

static int zg_hex64_to_bytes32(const char *hex, uint8_t out[32]) {
    if (!hex || strlen(hex) != 64) return 0;
    for (int i = 0; i < 32; i++) {
        int hi = -1, lo = -1;
        char c0 = hex[2 * i], c1 = hex[2 * i + 1];
        if (c0 >= '0' && c0 <= '9') hi = c0 - '0';
        else if (c0 >= 'a' && c0 <= 'f') hi = 10 + (c0 - 'a');
        else if (c0 >= 'A' && c0 <= 'F') hi = 10 + (c0 - 'A');
        if (c1 >= '0' && c1 <= '9') lo = c1 - '0';
        else if (c1 >= 'a' && c1 <= 'f') lo = 10 + (c1 - 'a');
        else if (c1 >= 'A' && c1 <= 'F') lo = 10 + (c1 - 'A');
        if (hi < 0 || lo < 0) return 0;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return 1;
}

static void zg_bytes32_to_hex64(const uint8_t in[32], char out[65]) {
    static const char *H = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out[2 * i]     = H[(in[i] >> 4) & 0xF];
        out[2 * i + 1] = H[in[i] & 0xF];
    }
    out[64] = '\0';
}

static float *zg_dequant_q8_matrix(const uint8_t *blob, int64_t sc_off, int64_t cd_off, int rows, int cols) {
    float *out = (float *)malloc((size_t)rows * (size_t)cols * sizeof(float));
    if (!out) return NULL;
    const float  *scales = (const float *)(blob + sc_off);
    const int8_t *codes  = (const int8_t *)(blob + cd_off);
    for (int r = 0; r < rows; r++) {
        float sc = scales[r];
        const int8_t *cr = codes + (size_t)r * (size_t)cols;
        float *dr = out + (size_t)r * (size_t)cols;
        for (int c = 0; c < cols; c++) dr[c] = (float)cr[c] * sc;
    }
    return out;
}

static int zg_load_base_trunk(ZgBaseTrunk *bt, const char *zq8_path) {
    memset(bt, 0, sizeof(*bt));
    bt->mmap_fd = -1;
    if (!zq8_path || !zq8_path[0]) return -1;

    struct stat st;
    int fd = open(zq8_path, O_RDONLY);
    if (fd < 0 || fstat(fd, &st) != 0) { if (fd >= 0) close(fd); return -1; }
    coax_t_FeZealotSpec sp;
    coax_default_t_FeZealotSpec(&sp);
    if ((int64_t)st.st_size != fe_zealot_q8_bytes(sp, 27)) { close(fd); return -1; }

    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) { close(fd); return -1; }
    bt->mmap_base  = (const uint8_t *)p;
    bt->mmap_bytes = (size_t)st.st_size;
    bt->mmap_fd    = fd;

    memcpy(&bt->hdr, bt->mmap_base, 64);
    if (memcmp(bt->hdr.magic, "ZQ8V0001", 8) != 0 || bt->hdr.vocab_size != 32768 ||
        bt->hdr.d_model != 768 || bt->hdr.n_layers != 16 || bt->hdr.head_rows != 27) {
        munmap((void *)bt->mmap_base, bt->mmap_bytes);
        close(bt->mmap_fd);
        memset(bt, 0, sizeof(*bt));
        bt->mmap_fd = -1;
        return -1;
    }

    size_t cur = 64;
    bt->emb_codes  = (const int8_t *)(bt->mmap_base + cur); cur += 32768ULL * 768ULL;
    bt->emb_scales = (const float  *)(bt->mmap_base + cur); cur += 32768ULL * sizeof(float);
    for (int l = 0; l < 16; l++) {
        bt->layers[l].norms    = (const float  *)(bt->mmap_base + cur); cur += 1666ULL * sizeof(float);
        bt->layers[l].scales   = (const float  *)(bt->mmap_base + cur); cur += 5132ULL * sizeof(float);
        const int8_t *cd       = (const int8_t *)(bt->mmap_base + cur); cur += 4334592ULL;
        bt->layers[l].wqkv_i8  = cd;
        bt->layers[l].wo_i8    = cd + 1024ULL * 768ULL;
        bt->layers[l].wgate_i8 = cd + 1792ULL * 768ULL;
        bt->layers[l].wffgu_i8 = cd + 1804ULL * 768ULL;
        bt->layers[l].wfd_i8   = cd + 4364ULL * 768ULL;
    }
    bt->final_norm = (const float *)(bt->mmap_base + cur);
    for (int k = 0; k < 32; k++) {
        bt->inv_freq[k] = 1.0f / powf(bt->hdr.rope_theta, (float)(2 * k) / 64.0f);
    }
    snprintf(bt->path, sizeof(bt->path), "%s", zq8_path);
    bt->loaded = 1;
    return 0;
}

static void zg_cartridge_free(ZgCartridge *c) {
    for (int l = 0; l < 16; l++) {
        free(c->lora[l].aq);
        free(c->lora[l].bq);
        free(c->lora[l].ao);
        free(c->lora[l].bo);
    }
    free(c->w_head);
    free(c->b_head);
    memset(c, 0, sizeof(*c));
}

static void zg_cartridge_bank_free(ZgCartridgeBank *bank) {
    for (int i = 0; i < bank->count; i++) zg_cartridge_free(&bank->items[i]);
    bank->count = 0;
    if (bank->base_trunk.mmap_base) munmap((void *)bank->base_trunk.mmap_base, bank->base_trunk.mmap_bytes);
    if (bank->base_trunk.mmap_fd >= 0) close(bank->base_trunk.mmap_fd);
    memset(&bank->base_trunk, 0, sizeof(bank->base_trunk));
    bank->base_trunk.mmap_fd = -1;
}

static void zg_cartridge_bank_init(ZgCartridgeBank *bank, const uint8_t bpe_sha[32], const char *trunk_sha_hex) {
    memset(bank, 0, sizeof(*bank));
    bank->base_trunk.mmap_fd = -1;
    memcpy(bank->bpe_sha256, bpe_sha, 32);
    if (!trunk_sha_hex || !zg_hex64_to_bytes32(trunk_sha_hex, bank->expected_trunk_sha256)) {
        zg_hex64_to_bytes32(ZG_DEFAULT_BASE_TRUNK_SHA256_HEX, bank->expected_trunk_sha256);
    }
}

static int zg_cartridge_mount_file(ZgCartridgeBank *bank, const char *zct1_path) {
    if (bank->count >= ZG_MAX_CARTRIDGES) return -1;
    FILE *fp = fopen(zct1_path, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz < 256 || sz > 16 * 1024 * 1024) { fclose(fp); return -1; }
    uint8_t *blob = (uint8_t *)malloc((size_t)sz);
    if (!blob || fread(blob, 1, (size_t)sz, fp) != (size_t)sz) { fclose(fp); free(blob); return -1; }
    fclose(fp);

    coax_t_FeZealotSpec sp;
    coax_default_t_FeZealotSpec(&sp);
    coax_a32_u8 exp_trunk, exp_bpe;
    memcpy(exp_trunk.e, bank->expected_trunk_sha256, 32);
    memcpy(exp_bpe.e, bank->bpe_sha256, 32);

    coax_t_ZealotCartridgeV1 vc;
    memset(&vc, 0, sizeof(vc));
    coax_t_ZcStatus st = zc_admit_cartridge(
        (coax_rv_u8){blob, (int64_t)sz},
        sp,
        exp_trunk,
        exp_bpe,
        (coax_v_t_ZealotCartridgeV1){&vc, 1}
    );
    /* Legacy exporter compat: some early zero-prefix ZCT1 exports (e.g. oa.zealot.route-agy.v2)
       wrote non-zero k_prefix in header offset 204 while packing an exact k_prefix=0 payload.
       Re-validate a temporary header-normalized copy through the exact same #authority
       zc_admit_cartridge gate while preserving the unmodified file bytes for SHA-256 pinning. */
    if (st == COAX_ZcStatus_storage && sz >= 256 && memcmp(blob, "ZCT1\0\0\0\0", 8) == 0) {
        uint32_t hdr_kp = (uint32_t)blob[204]
                        | ((uint32_t)blob[205] << 8)
                        | ((uint32_t)blob[206] << 16)
                        | ((uint32_t)blob[207] << 24);
        uint64_t hdr_tot = (uint64_t)blob[248]
                         | ((uint64_t)blob[249] << 8)
                         | ((uint64_t)blob[250] << 16)
                         | ((uint64_t)blob[251] << 24)
                         | ((uint64_t)blob[252] << 32)
                         | ((uint64_t)blob[253] << 40)
                         | ((uint64_t)blob[254] << 48)
                         | ((uint64_t)blob[255] << 56);
        if (hdr_kp > 0 && hdr_tot == (uint64_t)sz) {
            uint8_t *norm = (uint8_t *)malloc((size_t)sz);
            if (norm) {
                memcpy(norm, blob, (size_t)sz);
                norm[204] = 0; norm[205] = 0; norm[206] = 0; norm[207] = 0;
                memset(&vc, 0, sizeof(vc));
                st = zc_admit_cartridge(
                    (coax_rv_u8){norm, (int64_t)sz},
                    sp,
                    exp_trunk,
                    exp_bpe,
                    (coax_v_t_ZealotCartridgeV1){&vc, 1}
                );
                free(norm);
            }
        }
    }
    if (st != COAX_ZcStatus_ok) {
        coax_string sn = zc_status_name(st);
        fprintf(stderr, "[zealot-cartridge] REFUSED '%s': %.*s\n", zct1_path, (int)sn.count, sn.data);
        free(blob);
        return -1;
    }

    /* Deduplicate by cartridge_id */
    char cid[65];
    memset(cid, 0, sizeof(cid));
    int clen = (int)vc.cartridge_id_len;
    if (clen > 64) clen = 64;
    memcpy(cid, vc.cartridge_id.e, (size_t)clen);
    for (int i = 0; i < bank->count; i++) {
        if (strcmp(bank->items[i].id, cid) == 0) { free(blob); return 0; }
    }

    ZgCartridge *dst = &bank->items[bank->count];
    memset(dst, 0, sizeof(*dst));
    snprintf(dst->id, sizeof(dst->id), "%s", cid);
    snprintf(dst->path, sizeof(dst->path), "%s", zct1_path);
    dst->head_rows     = (int)vc.head_rows;
    dst->n_lora_slices = (int)vc.n_lora_slices;
    dst->t_cal         = vc.calibration.t_cal > 0.05 ? vc.calibration.t_cal : 1.0;
    dst->q_alpha       = vc.calibration.q_alpha;
    dst->zct1_bytes    = (size_t)sz;
    dst->admitted      = 1;

    uint8_t sha[32] = {0};
    zc_sha256_bytes((coax_rv_u8){blob, (int64_t)sz}, (coax_v_u8){sha, 32});
    zg_bytes32_to_hex64(sha, dst->sha256_hex);

    if (dst->head_rows == 1) snprintf(dst->head_topo, sizeof(dst->head_topo), "cand_binary");
    else if (dst->head_rows == 7) snprintf(dst->head_topo, sizeof(dst->head_topo), "line_7class");
    else if (dst->head_rows == 4 && strstr(dst->id, "route-agy") != NULL) snprintf(dst->head_topo, sizeof(dst->head_topo), "cls_4class");
    else if (dst->head_rows == 4) snprintf(dst->head_topo, sizeof(dst->head_topo), "line_4class");
    else snprintf(dst->head_topo, sizeof(dst->head_topo), "cls_3class");

    for (int s = 0; s < (int)vc.n_lora_slices; s++) {
        coax_t_ZcLoraSliceDesc sd = vc.lora_slices.e[s];
        int l = (int)sd.layer;
        int rk = (int)sd.rank;
        if (l < 0 || l >= 16 || rk <= 0) continue;
        if (dst->lora_rank == 0) dst->lora_rank = rk;
        if (sd.target == COAX_ZcLoraTarget_w_qkv) {
            int d_out = (int)sd.d_out;
            if (d_out <= 0 || d_out > 1024) continue;
            dst->lora[l].has_q   = 1;
            dst->lora[l].rank_q  = rk;
            dst->lora[l].d_out_q = d_out;
            dst->lora[l].aq      = zg_dequant_q8_matrix(blob, sd.a_scales_off, sd.a_codes_off, rk, 768);
            /* Load all d_out rows of B_qkv (1024 = 768 Q + 128 K + 128 V; legacy Q-only cartridges have 0s in 768..1023) */
            dst->lora[l].bq      = zg_dequant_q8_matrix(blob, sd.b_scales_off, sd.b_codes_off, d_out, rk);
        } else if (sd.target == COAX_ZcLoraTarget_w_o) {
            int d_out = (int)sd.d_out;
            if (d_out <= 0 || d_out > 768) continue;
            dst->lora[l].has_o   = 1;
            dst->lora[l].rank_o  = rk;
            dst->lora[l].d_out_o = d_out;
            dst->lora[l].ao      = zg_dequant_q8_matrix(blob, sd.a_scales_off, sd.a_codes_off, rk, 768);
            dst->lora[l].bo      = zg_dequant_q8_matrix(blob, sd.b_scales_off, sd.b_codes_off, d_out, rk);
        }
    }

    dst->w_head = zg_dequant_q8_matrix(blob, vc.head_scales1_off, vc.head_codes1_off, dst->head_rows, 768);
    dst->b_head = (float *)malloc((size_t)dst->head_rows * sizeof(float));
    if (dst->b_head) {
        memcpy(dst->b_head, blob + vc.head_bias_off, (size_t)dst->head_rows * sizeof(float));
    }

    free(blob);
    bank->count++;
    fprintf(stderr, "[zealot-cartridge] Mounted %s (topo=%s, K=%d, slices=%d, rank=%d, bytes=%zu, sha256=%.16s...)\n",
            dst->id, dst->head_topo, dst->head_rows, dst->n_lora_slices, dst->lora_rank, dst->zct1_bytes, dst->sha256_hex);
    return 0;
}

static int zg_str_ends_with(const char *s, const char *suf) {
    size_t sl = strlen(s), fl = strlen(suf);
    return sl >= fl && strcmp(s + sl - fl, suf) == 0;
}

static int zg_cmp_path_str(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static int zg_cartridge_mount_dir(ZgCartridgeBank *bank, const char *dir_path) {
    DIR *dp = opendir(dir_path);
    if (!dp) return 0;
    char *paths[64];
    int n_paths = 0;

    struct dirent *de;
    while ((de = readdir(dp)) != NULL && n_paths < 64) {
        if (de->d_name[0] == '.') continue;
        char full[4096];
        snprintf(full, sizeof(full), "%s/%s", dir_path, de->d_name);
        struct stat st;
        if (stat(full, &st) != 0) continue;
        if (S_ISREG(st.st_mode) && zg_str_ends_with(de->d_name, ".zct1")) {
            paths[n_paths++] = strdup(full);
        } else if (S_ISDIR(st.st_mode)) {
            DIR *sub = opendir(full);
            if (!sub) continue;
            struct dirent *sde;
            while ((sde = readdir(sub)) != NULL && n_paths < 64) {
                if (sde->d_name[0] == '.') continue;
                if (!zg_str_ends_with(sde->d_name, ".zct1")) continue;
                char sfull[4096];
                snprintf(sfull, sizeof(sfull), "%.3800s/%.255s", full, sde->d_name);
                paths[n_paths++] = strdup(sfull);
            }
            closedir(sub);
        }
    }
    closedir(dp);

    qsort(paths, (size_t)n_paths, sizeof(char *), zg_cmp_path_str);
    int mounted = 0;
    for (int i = 0; i < n_paths; i++) {
        if (zg_cartridge_mount_file(bank, paths[i]) == 0) mounted++;
        free(paths[i]);
    }
    return mounted;
}

static const ZgCartridge *zg_cartridge_find(const ZgCartridgeBank *bank, const char *name) {
    if (!bank || !name || !name[0]) return NULL;
    size_t nlen = strlen(name);
    /* 1. Exact full-ID match */
    for (int i = 0; i < bank->count; i++) {
        if (strcmp(bank->items[i].id, name) == 0) return &bank->items[i];
    }
    /* 2. Canonical `oa.zealot.<short>[.v...]` alias match ONLY (no raw substring fallback):
          matches exact `<short>` (e.g. "route"), exact `<short>.<ver>` ("route.v3.4c"),
          or dot-bounded prefix `<short>.<major>` ("route.v3"). Rejects namespace/version
          tokens ("oa", "zealot", "v3") and partial stems ("flag", "out", "e"). */
    const char *prefix = "oa.zealot.";
    const size_t plen = 10;
    for (int i = 0; i < bank->count; i++) {
        const char *id = bank->items[i].id;
        if (strncmp(id, prefix, plen) != 0) continue;
        const char *rest = id + plen;
        const char *dot = strchr(rest, '.');
        size_t short_len = dot ? (size_t)(dot - rest) : strlen(rest);
        if (nlen == short_len && memcmp(rest, name, short_len) == 0) {
            return &bank->items[i];
        }
        if (strcmp(rest, name) == 0) {
            return &bank->items[i];
        }
        if (nlen > short_len && strncmp(rest, name, nlen) == 0 && rest[nlen] == '.') {
            return &bank->items[i];
        }
    }
    /* 3. Explicit underscore/legacy alias table */
    if (strcmp(name, "flag_sec") == 0) return zg_cartridge_find(bank, "flag-sec");
    if (strcmp(name, "flag_bug") == 0) return zg_cartridge_find(bank, "flag-bug");
    if (strcmp(name, "exec_route") == 0) return zg_cartridge_find(bank, "exec-route");
    if (strcmp(name, "meta_attn") == 0) return zg_cartridge_find(bank, "meta-attn");
    if (strcmp(name, "turn_route") == 0) return zg_cartridge_find(bank, "route");
    if (strcmp(name, "verification") == 0) return zg_cartridge_find(bank, "verify");
    return NULL;
}

static const char *const *zg_cartridge_labels(const ZgCartridge *c, int *out_n) {
    if (strstr(c->id, "ui-nav"))    { *out_n = 4; return ZG_UI_NAV_LABELS; }
    if (strstr(c->id, "route-agy")) { *out_n = 4; return ZG_ROUTE_AGY_LABELS; }
    if (strstr(c->id, "route"))     { *out_n = 3; return ZG_ROUTE_LABELS; }
    if (strstr(c->id, "verify"))    { *out_n = 3; return ZG_VERIFY_LABELS; }
    if (strstr(c->id, "meta-attn")) { *out_n = 4; return ZG_META_ATTN_LABELS; }
    if (strstr(c->id, "flag-sec"))  { *out_n = 7; return ZG_FLAG_SEC_LABELS; }
    *out_n = 0;
    return NULL;
}

/* Canonical cls_3class / cls_4class position-1 query token IDs (zealot-bpe.coax):
   - route / exec-route / route-agy -> <|q:route|> (32752)
   - verify (v2..v3.5) and other non-route cls_3class -> <|q:watchdog|> (32754) */
static int32_t zg_cls_query_token(const char *cart_id) {
    return (cart_id && strstr(cart_id, "route") != NULL) ? 32752 : 32754;
}

/* Apply surgical rank-R LoRA delta: out[t, 0..d_out-1] += (in[t] @ A^T) @ B^T
   where A is [R, 768], B is [d_out, R] (lora_scale pre-folded in ZCT1).
   For w_qkv, d_out = 1024 (Q 0..767, K 768..895, V 896..1023); for w_o, d_out = 768. */
static void zg_apply_lora_delta_f32(
    const float *in, int in_stride,
    float *out, int out_stride,
    const float *a_mat, const float *b_mat,
    int T, int R, int d_out
) {
    const int D_IN = 768;
    if (T <= 0 || R <= 0 || R > 32 || d_out <= 0 || d_out > out_stride) return;
#if defined(PSIONIC_ZEALOT_METAL)
    if (T >= 24) {
        dispatch_apply((size_t)((T + 7) / 8), dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t blk) {
            int t0 = (int)(blk * 8), t1 = (t0 + 8 < T) ? (t0 + 8) : T;
            float u[32];
            for (int t = t0; t < t1; t++) {
                const float *xr = in + (size_t)t * (size_t)in_stride;
                float *yr = out + (size_t)t * (size_t)out_stride;
                for (int r = 0; r < R; r++) {
                    const float *ar = a_mat + (size_t)r * D_IN;
                    float s = 0.0f;
                    for (int d = 0; d < D_IN; d++) s += xr[d] * ar[d];
                    u[r] = s;
                }
                for (int d = 0; d < d_out; d++) {
                    const float *br = b_mat + (size_t)d * R;
                    float s = 0.0f;
                    for (int r = 0; r < R; r++) s += u[r] * br[r];
                    yr[d] += s;
                }
            }
        });
        return;
    }
#endif
    float u[32];
    for (int t = 0; t < T; t++) {
        const float *xr = in + (size_t)t * (size_t)in_stride;
        float *yr = out + (size_t)t * (size_t)out_stride;
        for (int r = 0; r < R; r++) {
            const float *ar = a_mat + (size_t)r * D_IN;
            float s = 0.0f;
            for (int d = 0; d < D_IN; d++) s += xr[d] * ar[d];
            u[r] = s;
        }
        for (int d = 0; d < d_out; d++) {
            const float *br = b_mat + (size_t)d * R;
            float s = 0.0f;
            for (int r = 0; r < R; r++) s += u[r] * br[r];
            yr[d] += s;
        }
    }
}

/* Forward pass over frozen zealot-base-96m-q8-v1 trunk (or fallback gate trunk) with
   1..N superposed ZCT1 LoRAs applied at L04..L14. Writes final RMSNorm states `out_xn[T, 768]`. */
static int zg_forward_cartridges_xn(
    const ZgModel *m,
    const ZgCartridgeBank *bank,
    const ZgCartridge *const *active_carts,
    int n_active,
    const int32_t *toks,
    const int32_t *docs,
    const int32_t *cnds,
    const int32_t *pos,
    int T,
    int state_len,
    float *out_xn /* [T, 768] */
) {
    const int D = 768, KV = 128, F = 1280;
    const int use_base = (bank && bank->base_trunk.loaded);

#if defined(PSIONIC_ZEALOT_METAL)
    if (m && m->metal) {
        if (use_base && !zg_metal_has_base_trunk(m->metal)) {
            ZgMetalLayerView ml[16];
            for (int l = 0; l < 16; l++) {
                ml[l].norms    = bank->base_trunk.layers[l].norms;
                ml[l].scales   = bank->base_trunk.layers[l].scales;
                ml[l].wqkv_i8  = bank->base_trunk.layers[l].wqkv_i8;
                ml[l].wo_i8    = bank->base_trunk.layers[l].wo_i8;
                ml[l].wgate_i8 = bank->base_trunk.layers[l].wgate_i8;
                ml[l].wffgu_i8 = bank->base_trunk.layers[l].wffgu_i8;
                ml[l].wfd_i8   = bank->base_trunk.layers[l].wfd_i8;
            }
            char berr[256] = {0};
            if (zg_metal_bind_base_trunk(
                    m->metal, bank->base_trunk.hdr.window, bank->base_trunk.hdr.rope_theta,
                    bank->base_trunk.hdr.eps, bank->base_trunk.emb_codes, bank->base_trunk.emb_scales,
                    ml, bank->base_trunk.final_norm, berr, sizeof(berr)) == 0) {
                fprintf(stderr, "[zealot-cartridge] Bound base trunk to Metal 4 GPU engine\n");
            }
        }
        ZgMetalLoraSlice slices[512];
        int ns = 0;
        for (int ci = 0; ci < n_active; ci++) {
            for (int l = 0; l < 16; l++) {
                const ZgCartLoraLayer *ll = &active_carts[ci]->lora[l];
                if (ll->has_q && ll->aq && ll->bq && ns < 512) {
                    int d_out = ll->d_out_q > 0 ? ll->d_out_q : 1024;
                    slices[ns++] = (ZgMetalLoraSlice){l, 0, ll->rank_q, d_out, ll->aq, ll->bq};
                }
                if (ll->has_o && ll->ao && ll->bo && ns < 512) {
                    int d_out = ll->d_out_o > 0 ? ll->d_out_o : 768;
                    slices[ns++] = (ZgMetalLoraSlice){l, 1, ll->rank_o, d_out, ll->ao, ll->bo};
                }
            }
        }
        char merr[256] = {0};
        if (zg_metal_forward_cartridge_xn(
                m->metal, use_base, slices, ns,
                toks, docs, cnds, pos, T, state_len,
                m->default_ffn_dim == 640 ? 640 : 1280,
                out_xn, NULL, merr, sizeof(merr)) == 0) {
            return 0;
        }
    }
#endif

    if (!use_base && (!m || m->is_large)) return -1;

    const Zq8Hdr *hdr          = use_base ? &bank->base_trunk.hdr : &m->hdr;
    const int8_t *emb_codes    = use_base ? bank->base_trunk.emb_codes : m->emb_codes;
    const float  *emb_scales   = use_base ? bank->base_trunk.emb_scales : m->emb_scales;
    const ZgLayerPtrs *layers  = use_base ? bank->base_trunk.layers : m->layers;
    const float  *final_norm   = use_base ? bank->base_trunk.final_norm : m->final_norm;
    const float  *inv_freq     = use_base ? bank->base_trunk.inv_freq : m->inv_freq;

    float  *x      = (float *)malloc((size_t)T * D * sizeof(float));
    float  *hn_f32 = (float *)malloc((size_t)T * D * sizeof(float));
    float  *x0_kv  = (float *)malloc((size_t)T * KV * sizeof(float));
    float  *qkv    = (float *)malloc((size_t)T * 1024 * sizeof(float));
    float  *gate12 = (float *)malloc((size_t)T * 12 * sizeof(float));
    float  *att_o  = (float *)malloc((size_t)T * D * sizeof(float));
    float  *ffgu   = (float *)malloc((size_t)T * 2560 * sizeof(float));
    float  *ff_act = (float *)malloc((size_t)T * F * sizeof(float));
    int8_t *act_i8 = (int8_t *)malloc((size_t)T * 1280);
    float  *act_sc = (float *)malloc((size_t)T * sizeof(float));
    float  *cs_tab = (float *)malloc((size_t)T * 32 * sizeof(float));
    float  *sn_tab = (float *)malloc((size_t)T * 32 * sizeof(float));
    if (!x || !hn_f32 || !x0_kv || !qkv || !gate12 || !att_o || !ffgu || !ff_act || !act_i8 || !act_sc || !cs_tab || !sn_tab) {
        free(x); free(hn_f32); free(x0_kv); free(qkv); free(gate12); free(att_o);
        free(ffgu); free(ff_act); free(act_i8); free(act_sc); free(cs_tab); free(sn_tab);
        return -1;
    }

    for (int t = 0; t < T; t++) {
        int32_t id = toks[t];
        float sc = (id >= 0 && id < 32768) ? emb_scales[id] : 0.0f;
        const int8_t *ec = (id >= 0 && id < 32768) ? (emb_codes + (size_t)id * D) : emb_codes;
        for (int d = 0; d < D; d++) {
            float v = (id >= 0 && id < 32768) ? ((float)ec[d] * sc) : 0.0f;
            x[(size_t)t * D + d] = v;
            if (d < KV) x0_kv[(size_t)t * KV + d] = v;
        }
        for (int k = 0; k < 32; k++) {
            float ang = (float)pos[t] * inv_freq[k];
            cs_tab[t * 32 + k] = cosf(ang);
            sn_tab[t * 32 + k] = sinf(ang);
        }
    }

    int single_state_doc = (state_len > 0 && docs[0] > 0 && docs[0] == docs[state_len - 1] && cnds[0] == 0 && cnds[state_len - 1] == 0);

    for (int l = 0; l < 16; l++) {
        const ZgLayerPtrs *lp = &layers[l];
        const float *rms_a = lp->norms + 0, *rms_f = lp->norms + 768;
        const float *rms_q = lp->norms + 1536, *rms_k = lp->norms + 1600;
        float x0_alpha = lp->norms[1664];
        int is_glb = (l >= 3 && (l % 4) == 3) ? 1 : 0;

        int any_q_lora = 0, any_o_lora = 0;
        for (int ci = 0; ci < n_active; ci++) {
            if (active_carts[ci]->lora[l].has_q) any_q_lora = 1;
            if (active_carts[ci]->lora[l].has_o) any_o_lora = 1;
        }

        if (any_q_lora) {
            for (int t = 0; t < T; t++) {
                const float *xr = x + (size_t)t * D;
                float *hr = hn_f32 + (size_t)t * D;
                float sq = 0.0f;
                for (int i = 0; i < D; i++) sq += xr[i] * xr[i];
                float inv = 1.0f / sqrtf(sq * (1.0f / (float)D) + hdr->eps);
                for (int i = 0; i < D; i++) hr[i] = xr[i] * inv * rms_a[i];
                zg_quant_row_i8(hr, D, act_i8 + (size_t)t * D, act_sc + t);
            }
        } else {
            zg_rmsnorm_quant_i8(x, rms_a, hdr->eps, T, D, act_i8, act_sc);
        }

        zg_cpu_gemm_i8(act_i8, act_sc, lp->wqkv_i8,  lp->scales + 0,    qkv,    T, 1024, D, 0);
        zg_cpu_gemm_i8(act_i8, act_sc, lp->wgate_i8, lp->scales + 1792, gate12, T, 12,   D, 0);

        if (any_q_lora) {
            for (int ci = 0; ci < n_active; ci++) {
                const ZgCartLoraLayer *ll = &active_carts[ci]->lora[l];
                if (ll->has_q && ll->aq && ll->bq) {
                    int d_out = ll->d_out_q > 0 ? ll->d_out_q : 1024;
                    zg_apply_lora_delta_f32(hn_f32, D, qkv, 1024, ll->aq, ll->bq, T, ll->rank_q, d_out);
                }
            }
        }

        for (int t = 0; t < T; t++) {
            float *row = qkv + (size_t)t * 1024;
            const float *cs = cs_tab + t * 32;
            const float *sn = sn_tab + t * 32;
            for (int h = 0; h < 14; h++) {
                float *hv = row + h * 64;
                const float *gn = (h < 12) ? rms_q : rms_k;
                float sq = 0.0f;
                for (int d = 0; d < 64; d++) sq += hv[d] * hv[d];
                float inv = 1.0f / sqrtf(sq * (1.0f / 64.0f) + hdr->eps);
                for (int k = 0; k < 32; k++) {
                    float v0 = hv[2 * k] * inv * gn[2 * k];
                    float v1 = hv[2 * k + 1] * inv * gn[2 * k + 1];
                    hv[2 * k]     = v0 * cs[k] - v1 * sn[k];
                    hv[2 * k + 1] = v0 * sn[k] + v1 * cs[k];
                }
            }
            float *vv = row + 896;
            const float *x0r = x0_kv + (size_t)t * KV;
            for (int d = 0; d < KV; d++) vv[d] += x0_alpha * x0r[d];
        }

#if defined(PSIONIC_ZEALOT_METAL)
        dispatch_apply(12, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t h) {
#else
        for (int h = 0; h < 12; h++) {
#endif
            size_t kvh = h / 6;
            int win = (int)hdr->window;
            for (int ti = 0; ti < T; ti++) {
                const float *qp = qkv + (size_t)ti * 1024 + h * 64;
                int j_lim = (cnds[ti] == 0 && state_len > 0) ? state_len : T;
                int j_beg = 0, j_end = j_lim;
                if (!is_glb && single_state_doc && ti < state_len && pos[ti] == ti) {
                    j_beg = (ti > win) ? (ti - win) : 0;
                    j_end = (ti + win + 1 < j_lim) ? (ti + win + 1) : j_lim;
                }
                float m_i = -1e30f, l_i = 0.0f;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
                float32x4_t q0 = vld1q_f32(qp +  0), q1 = vld1q_f32(qp +  4), q2 = vld1q_f32(qp +  8), q3 = vld1q_f32(qp + 12);
                float32x4_t q4 = vld1q_f32(qp + 16), q5 = vld1q_f32(qp + 20), q6 = vld1q_f32(qp + 24), q7 = vld1q_f32(qp + 28);
                float32x4_t q8 = vld1q_f32(qp + 32), q9 = vld1q_f32(qp + 36), qa = vld1q_f32(qp + 40), qb = vld1q_f32(qp + 44);
                float32x4_t qc = vld1q_f32(qp + 48), qd = vld1q_f32(qp + 52), qe = vld1q_f32(qp + 56), qf = vld1q_f32(qp + 60);
                float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
                float32x4_t a4 = vdupq_n_f32(0), a5 = vdupq_n_f32(0), a6 = vdupq_n_f32(0), a7 = vdupq_n_f32(0);
                float32x4_t a8 = vdupq_n_f32(0), a9 = vdupq_n_f32(0), aa = vdupq_n_f32(0), ab = vdupq_n_f32(0);
                float32x4_t ac = vdupq_n_f32(0), ad = vdupq_n_f32(0), ae = vdupq_n_f32(0), af = vdupq_n_f32(0);
#else
                float acc[64] = {0};
#endif
                for (int tj = j_beg; tj < j_end; tj++) {
                    if (!(!is_glb && single_state_doc && ti < state_len && pos[ti] == ti) && ti != tj) {
                        if (docs[ti] != docs[tj] || docs[ti] <= 0) continue;
                        if (cnds[tj] != 0 && cnds[tj] != cnds[ti]) continue;
                        if (!is_glb && !(cnds[ti] > 0 && cnds[tj] == 0 && pos[tj] < 5)) {
                            int df = pos[ti] >= pos[tj] ? (pos[ti] - pos[tj]) : (pos[tj] - pos[ti]);
                            if (df > win) continue;
                        }
                    }
                    const float *kp = qkv + (size_t)tj * 1024 + 768 + kvh * 64;
                    const float *vp = qkv + (size_t)tj * 1024 + 896 + kvh * 64;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
                    float32x4_t s0 = vmulq_f32(q0, vld1q_f32(kp +  0));
                    float32x4_t s1 = vmulq_f32(q1, vld1q_f32(kp +  4));
                    float32x4_t s2 = vmulq_f32(q2, vld1q_f32(kp +  8));
                    float32x4_t s3 = vmulq_f32(q3, vld1q_f32(kp + 12));
                    s0 = vfmaq_f32(s0, q4, vld1q_f32(kp + 16)); s1 = vfmaq_f32(s1, q5, vld1q_f32(kp + 20));
                    s2 = vfmaq_f32(s2, q6, vld1q_f32(kp + 24)); s3 = vfmaq_f32(s3, q7, vld1q_f32(kp + 28));
                    s0 = vfmaq_f32(s0, q8, vld1q_f32(kp + 32)); s1 = vfmaq_f32(s1, q9, vld1q_f32(kp + 36));
                    s2 = vfmaq_f32(s2, qa, vld1q_f32(kp + 40)); s3 = vfmaq_f32(s3, qb, vld1q_f32(kp + 44));
                    s0 = vfmaq_f32(s0, qc, vld1q_f32(kp + 48)); s1 = vfmaq_f32(s1, qd, vld1q_f32(kp + 52));
                    s2 = vfmaq_f32(s2, qe, vld1q_f32(kp + 56)); s3 = vfmaq_f32(s3, qf, vld1q_f32(kp + 60));
                    float sc = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3))) * 0.125f;
                    float nm = sc > m_i ? sc : m_i;
                    float al = l_i > 0.0f ? expf(m_i - nm) : 0.0f;
                    float bt = expf(sc - nm);
                    l_i = l_i * al + bt;
                    m_i = nm;
                    float32x4_t val = vdupq_n_f32(al), vbt = vdupq_n_f32(bt);
                    a0 = vfmaq_f32(vmulq_f32(a0, val), vbt, vld1q_f32(vp +  0)); a1 = vfmaq_f32(vmulq_f32(a1, val), vbt, vld1q_f32(vp +  4));
                    a2 = vfmaq_f32(vmulq_f32(a2, val), vbt, vld1q_f32(vp +  8)); a3 = vfmaq_f32(vmulq_f32(a3, val), vbt, vld1q_f32(vp + 12));
                    a4 = vfmaq_f32(vmulq_f32(a4, val), vbt, vld1q_f32(vp + 16)); a5 = vfmaq_f32(vmulq_f32(a5, val), vbt, vld1q_f32(vp + 20));
                    a6 = vfmaq_f32(vmulq_f32(a6, val), vbt, vld1q_f32(vp + 24)); a7 = vfmaq_f32(vmulq_f32(a7, val), vbt, vld1q_f32(vp + 28));
                    a8 = vfmaq_f32(vmulq_f32(a8, val), vbt, vld1q_f32(vp + 32)); a9 = vfmaq_f32(vmulq_f32(a9, val), vbt, vld1q_f32(vp + 36));
                    aa = vfmaq_f32(vmulq_f32(aa, val), vbt, vld1q_f32(vp + 40)); ab = vfmaq_f32(vmulq_f32(ab, val), vbt, vld1q_f32(vp + 44));
                    ac = vfmaq_f32(vmulq_f32(ac, val), vbt, vld1q_f32(vp + 48)); ad = vfmaq_f32(vmulq_f32(ad, val), vbt, vld1q_f32(vp + 52));
                    ae = vfmaq_f32(vmulq_f32(ae, val), vbt, vld1q_f32(vp + 56)); af = vfmaq_f32(vmulq_f32(af, val), vbt, vld1q_f32(vp + 60));
#else
                    float dot = 0.0f;
                    for (int d = 0; d < 64; d++) dot += qp[d] * kp[d];
                    float sc = dot * 0.125f;
                    float nm = sc > m_i ? sc : m_i;
                    float al = l_i > 0.0f ? expf(m_i - nm) : 0.0f;
                    float bt = expf(sc - nm);
                    l_i = l_i * al + bt;
                    m_i = nm;
                    for (int d = 0; d < 64; d++) acc[d] = acc[d] * al + bt * vp[d];
#endif
                }
                float g = 1.0f / (1.0f + expf(-gate12[(size_t)ti * 12 + h]));
                float inv_l = (l_i > 0.0f) ? (g / l_i) : 0.0f;
                float *dst = att_o + (size_t)ti * D + h * 64;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
                float32x4_t vi = vdupq_n_f32(inv_l);
                vst1q_f32(dst +  0, vmulq_f32(a0, vi)); vst1q_f32(dst +  4, vmulq_f32(a1, vi));
                vst1q_f32(dst +  8, vmulq_f32(a2, vi)); vst1q_f32(dst + 12, vmulq_f32(a3, vi));
                vst1q_f32(dst + 16, vmulq_f32(a4, vi)); vst1q_f32(dst + 20, vmulq_f32(a5, vi));
                vst1q_f32(dst + 24, vmulq_f32(a6, vi)); vst1q_f32(dst + 28, vmulq_f32(a7, vi));
                vst1q_f32(dst + 32, vmulq_f32(a8, vi)); vst1q_f32(dst + 36, vmulq_f32(a9, vi));
                vst1q_f32(dst + 40, vmulq_f32(aa, vi)); vst1q_f32(dst + 44, vmulq_f32(ab, vi));
                vst1q_f32(dst + 48, vmulq_f32(ac, vi)); vst1q_f32(dst + 52, vmulq_f32(ad, vi));
                vst1q_f32(dst + 56, vmulq_f32(ae, vi)); vst1q_f32(dst + 60, vmulq_f32(af, vi));
#else
                for (int d = 0; d < 64; d++) dst[d] = acc[d] * inv_l;
#endif
            }
#if defined(PSIONIC_ZEALOT_METAL)
        });
#else
        }
#endif

        zg_quant_rows_i8(att_o, T, D, act_i8, act_sc);
        zg_cpu_gemm_i8(act_i8, act_sc, lp->wo_i8, lp->scales + 1024, x, T, D, D, 1);

        if (any_o_lora) {
            for (int ci = 0; ci < n_active; ci++) {
                const ZgCartLoraLayer *ll = &active_carts[ci]->lora[l];
                if (ll->has_o && ll->ao && ll->bo) {
                    int d_out = ll->d_out_o > 0 ? ll->d_out_o : 768;
                    zg_apply_lora_delta_f32(att_o, D, x, D, ll->ao, ll->bo, T, ll->rank_o, d_out);
                }
            }
        }

        zg_rmsnorm_quant_i8(x, rms_f, hdr->eps, T, D, act_i8, act_sc);
        zg_cpu_gemm_i8(act_i8, act_sc, lp->wffgu_i8, lp->scales + 1804, ffgu, T, 2560, D, 0);
#if defined(PSIONIC_ZEALOT_METAL)
        dispatch_apply((size_t)((T + 31) / 32), dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t c) {
            int t0 = (int)(c * 32), t1 = (t0 + 32 < T) ? (t0 + 32) : T;
            for (int t = t0; t < t1; t++) {
                const float *gr = ffgu + (size_t)t * 2560;
                const float *ur = gr + 1280;
                float *ar = ff_act + (size_t)t * F;
                for (int i = 0; i < F; i++) {
                    float g = gr[i];
                    ar[i] = (g / (1.0f + expf(-g))) * ur[i];
                }
                zg_quant_row_i8(ar, F, act_i8 + (size_t)t * F, act_sc + t);
            }
        });
#else
        for (int t = 0; t < T; t++) {
            const float *gr = ffgu + (size_t)t * 2560;
            const float *ur = gr + 1280;
            float *ar = ff_act + (size_t)t * F;
            for (int i = 0; i < F; i++) {
                float g = gr[i];
                ar[i] = (g / (1.0f + expf(-g))) * ur[i];
            }
            zg_quant_row_i8(ar, F, act_i8 + (size_t)t * F, act_sc + t);
        }
#endif
        zg_cpu_gemm_i8_strided(act_i8, act_sc, lp->wfd_i8, lp->scales + 4364, x, T, D, F, 1280, 1);
    }

    for (int t = 0; t < T; t++) {
        const float *xr = x + (size_t)t * D;
        float *dst = out_xn + (size_t)t * D;
        float sq = 0.0f;
        for (int i = 0; i < D; i++) sq += xr[i] * xr[i];
        float inv = 1.0f / sqrtf(sq * (1.0f / (float)D) + hdr->eps);
        for (int i = 0; i < D; i++) dst[i] = xr[i] * inv * final_norm[i];
    }

    free(x); free(hn_f32); free(x0_kv); free(qkv); free(gate12); free(att_o);
    free(ffgu); free(ff_act); free(act_i8); free(act_sc); free(cs_tab); free(sn_tab);
    return 0;
}

static void zg_eval_cartridge_head_at(const ZgCartridge *c, const float *h768, double *out_logits, double *out_probs, int *out_best) {
    int K = c->head_rows;
    double mx = -1e30;
    int best = 0;
    for (int k = 0; k < K; k++) {
        const float *wr = c->w_head + (size_t)k * 768;
        double s = (double)c->b_head[k];
        for (int d = 0; d < 768; d++) s += (double)h768[d] * (double)wr[d];
        out_logits[k] = s;
        if (s > mx) { mx = s; best = k; }
    }
    if (K == 1) {
        double z = out_logits[0] / c->t_cal;
        out_probs[0] = 1.0 / (1.0 + exp(-z));
        if (out_best) *out_best = (out_probs[0] >= 0.5) ? 1 : 0;
    } else {
        double denom = 0.0;
        for (int k = 0; k < K; k++) {
            out_probs[k] = exp((out_logits[k] - mx) / c->t_cal);
            denom += out_probs[k];
        }
        if (denom > 0.0) {
            for (int k = 0; k < K; k++) out_probs[k] /= denom;
        }
        if (out_best) *out_best = best;
    }
}

/* Parse a JSON string array `["a", "b", ...]` into heap buffers */
static int zg_parse_json_str_array(const char *arr_start, const char *end, char **out_strs, size_t *out_lens, int max_items) {
    if (!arr_start || arr_start >= end || *arr_start != '[') return 0;
    const char *ae = j_skip_val(arr_start, end);
    const char *p = arr_start + 1;
    int n = 0;
    while (p < ae && n < max_items) {
        p = j_skip_ws(p, ae);
        if (p >= ae || *p == ']') break;
        if (*p == ',') { p++; continue; }
        if (*p != '"') { p = j_skip_val(p, ae); continue; }
        const char *se = j_skip_val(p, ae);
        size_t cap = (size_t)(se - p) + 4;
        char *buf = (char *)malloc(cap);
        if (!buf) break;
        const char *aft = NULL;
        int len = j_unescape_str(p, ae, buf, cap, &aft);
        if (len < 0) { free(buf); break; }
        out_strs[n] = buf;
        out_lens[n] = (size_t)len;
        n++;
        p = aft ? aft : se;
    }
    return n;
}

static void zg_format_cartridges_list_json(const ZgCartridgeBank *bank, StrBuf *resp) {
    sb_addf(resp, "{\"ok\":true,\"base_trunk_loaded\":%s,\"cartridge_count\":%d,\"cartridges\":[",
            bank->base_trunk.loaded ? "true" : "false", bank->count);
    for (int i = 0; i < bank->count; i++) {
        const ZgCartridge *c = &bank->items[i];
        int nl = 0;
        const char *const *labs = zg_cartridge_labels(c, &nl);
        sb_addf(resp, "%s{\"id\":\"%s\",\"head_topo\":\"%s\",\"head_rows\":%d,\"n_lora_slices\":%d,\"lora_rank\":%d,\"t_cal\":%.6f,\"q_alpha\":%.6f,\"bytes\":%zu,\"sha256\":\"%s\",\"admitted\":%s,\"labels\":[",
                i ? "," : "", c->id, c->head_topo, c->head_rows, c->n_lora_slices, c->lora_rank,
                c->t_cal, c->q_alpha, c->zct1_bytes, c->sha256_hex, c->admitted ? "true" : "false");
        for (int k = 0; k < nl; k++) sb_addf(resp, "%s\"%s\"", k ? "," : "", labs[k]);
        sb_append(resp, "]}", 2);
    }
    sb_append(resp, "]}", 2);
}

/* Generic `POST /v1/zealot/cartridge` handler supporting all 5 Wave-1 v2 cartridges
   in both solo and superposed (`"superpose": true`) modes. */
static void zg_handle_cartridge_http(const ZgModel *m, const ZgCartridgeBank *bank, const char *body, size_t blen, StrBuf *resp) {
    double t0 = now_ms();
    const char *bend = body + blen;
    char cname[128] = {0};
    const char *cv = j_find_key(body, bend, "cartridge");
    if (!cv) cv = j_find_key(body, bend, "cartridge_id");
    if (!cv) cv = j_find_key(body, bend, "id");
    if (cv && *cv == '"') j_unescape_str(cv, bend, cname, sizeof(cname), NULL);

    const ZgCartridge *cart = zg_cartridge_find(bank, cname);
    if (!cart) {
        sb_addf(resp, "{\"ok\":false,\"error\":\"cartridge_not_mounted\",\"requested\":\"%s\",\"mounted_count\":%d}", cname, bank->count);
        return;
    }

    int superpose = zg_json_bool(body, bend, "superpose", 0);

    char *text_buf = (char *)malloc(blen + 16);
    size_t text_len = 0;
    const char *tv = j_find_key(body, bend, "text");
    if (!tv) tv = j_find_key(body, bend, "prompt");
    if (!tv) tv = j_find_key(body, bend, "code");
    if (tv && *tv == '"') {
        int n = j_unescape_str(tv, bend, text_buf, blen + 16, NULL);
        if (n > 0) text_len = (size_t)n;
    }

    char *query_buf = (char *)malloc(blen + 16);
    size_t query_len = 0;
    const char *qv = j_find_key(body, bend, "query");
    if (!qv) qv = j_find_key(body, bend, "task");
    if (qv && *qv == '"') {
        int n = j_unescape_str(qv, bend, query_buf, blen + 16, NULL);
        if (n > 0) query_len = (size_t)n;
    }

    int32_t *toks = (int32_t *)malloc(ZG_MAX_SEQ * sizeof(int32_t));
    int32_t *docs = (int32_t *)malloc(ZG_MAX_SEQ * sizeof(int32_t));
    int32_t *cnds = (int32_t *)malloc(ZG_MAX_SEQ * sizeof(int32_t));
    int32_t *pos  = (int32_t *)malloc(ZG_MAX_SEQ * sizeof(int32_t));
    int32_t  slot_pos[ZG_MAX_SLOTS];
    int      n_slots = 0;
    int      T = 0;
    int      state_len = 0;

    char   *arr_strs[ZG_MAX_SLOTS];
    size_t  arr_lens[ZG_MAX_SLOTS];
    int     n_arr = 0;

    if (strcmp(cart->head_topo, "cand_binary") == 0) {
        const char *av = j_find_key(body, bend, "candidates");
        if (av && *av == '[') n_arr = zg_parse_json_str_array(av, bend, arr_strs, arr_lens, ZG_MAX_SLOTS);

        toks[T] = 32736; docs[T] = 1; cnds[T] = 0; pos[T] = T; T++; /* [CLS] */
        const char *qsrc = query_len > 0 ? query_buf : text_buf;
        size_t qlen = query_len > 0 ? query_len : text_len;
        if (qlen > 0) {
            int n = zg_bpe_encode_spans(m, qsrc, qlen, toks + T, NULL, NULL, 768);
            for (int i = 0; i < n; i++) { docs[T + i] = 1; cnds[T + i] = 0; pos[T + i] = T + i; }
            if (n > 0) T += n;
        }
        toks[T] = 32737; docs[T] = 1; cnds[T] = 0; pos[T] = T; T++; /* [SEP] */
        state_len = T;

        int per_cand_budget = (n_arr > 0) ? ((2048 - state_len) / n_arr) : 128;
        if (per_cand_budget > 256) per_cand_budget = 256;
        if (per_cand_budget < 8) per_cand_budget = 8;

        for (int ci = 0; ci < n_arr && T + 4 < 2048 && n_slots < ZG_MAX_SLOTS; ci++) {
            slot_pos[n_slots++] = T;
            int p_local = state_len;
            toks[T] = 32757; docs[T] = 1; cnds[T] = ci + 1; pos[T] = p_local++; T++; /* <|cand|> */
            int avail = 2048 - T - 2;
            if (avail > per_cand_budget - 2) avail = per_cand_budget - 2;
            if (avail > 0 && arr_lens[ci] > 0) {
                int n = zg_bpe_encode_spans(m, arr_strs[ci], arr_lens[ci], toks + T, NULL, NULL, avail);
                for (int i = 0; i < n; i++) { docs[T + i] = 1; cnds[T + i] = ci + 1; pos[T + i] = p_local++; }
                if (n > 0) T += n;
            }
            toks[T] = 32758; docs[T] = 1; cnds[T] = ci + 1; pos[T] = p_local++; T++; /* <|cand_end|> */
        }
    } else if (strstr(cart->id, "ui-nav") != NULL && strcmp(cart->head_topo, "line_4class") == 0) {
        /* Exact #15092 zcs1-route framing:
           [CLS (32736), <|line|> (32764, slot 0), <|q:route|> (32752), BPE(text, <=280), [SEP] (32737),
            optional <|cand|>..BPE(<=12)..<|cand_end|> spans] */
        const char *av = j_find_key(body, bend, "candidates");
        if (av && *av == '[') {
            n_arr = zg_parse_json_str_array(av, bend, arr_strs, arr_lens, 16);
        }
        toks[T] = 32736; docs[T] = 1; cnds[T] = 0; pos[T] = T; T++; /* [CLS] */
        slot_pos[n_slots++] = T;
        toks[T] = 32764; docs[T] = 1; cnds[T] = 0; pos[T] = T; T++; /* <|line|> */
        toks[T] = 32752; docs[T] = 1; cnds[T] = 0; pos[T] = T; T++; /* <|q:route|> */
        if (text_len > 0) {
            int n = zg_bpe_encode_spans(m, text_buf, text_len, toks + T, NULL, NULL, 280);
            for (int i = 0; i < n; i++) { docs[T + i] = 1; cnds[T + i] = 0; pos[T + i] = T + i; }
            if (n > 0) T += n;
        }
        toks[T] = 32737; docs[T] = 1; cnds[T] = 0; pos[T] = T; T++; /* [SEP] */
        state_len = T;
        for (int ci = 0; ci < n_arr && T + 4 < 512; ci++) {
            toks[T] = 32757; docs[T] = 1; cnds[T] = ci + 1; pos[T] = T; T++; /* <|cand|> */
            if (arr_lens[ci] > 0) {
                int avail = 512 - T - 2;
                if (avail > 12) avail = 12;
                if (avail > 0) {
                    int n = zg_bpe_encode_spans(m, arr_strs[ci], arr_lens[ci], toks + T, NULL, NULL, avail);
                    for (int i = 0; i < n; i++) { docs[T + i] = 1; cnds[T + i] = ci + 1; pos[T + i] = T + i; }
                    if (n > 0) T += n;
                }
            }
            if (T < 512) {
                toks[T] = 32758; docs[T] = 1; cnds[T] = ci + 1; pos[T] = T; T++; /* <|cand_end|> */
            }
        }
    } else if (strcmp(cart->head_topo, "line_7class") == 0 || strcmp(cart->head_topo, "line_4class") == 0) {
        const char *av = j_find_key(body, bend, "lines");
        if (av && *av == '[') {
            n_arr = zg_parse_json_str_array(av, bend, arr_strs, arr_lens, ZG_MAX_SLOTS);
        } else if (text_len > 0) {
            /* Split `text` on '\n' */
            size_t s0 = 0;
            while (s0 <= text_len && n_arr < ZG_MAX_SLOTS) {
                size_t s1 = s0;
                while (s1 < text_len && text_buf[s1] != '\n') s1++;
                size_t ll = s1 - s0;
                if (ll > 0 && text_buf[s0 + ll - 1] == '\r') ll--;
                arr_strs[n_arr] = (char *)malloc(ll + 1);
                if (ll > 0) memcpy(arr_strs[n_arr], text_buf + s0, ll);
                arr_strs[n_arr][ll] = '\0';
                arr_lens[n_arr] = ll;
                n_arr++;
                if (s1 >= text_len) break;
                s0 = s1 + 1;
            }
        }

        toks[T] = 32736; docs[T] = 1; cnds[T] = 0; pos[T] = T; T++; /* [CLS] */
        if (strcmp(cart->head_topo, "line_7class") == 0) {
            toks[T] = 32753; docs[T] = 1; cnds[T] = 0; pos[T] = T; T++; /* <|q:safety|> */
        }
        if (query_len > 0) {
            int n = zg_bpe_encode_spans(m, query_buf, query_len, toks + T, NULL, NULL, 256);
            for (int i = 0; i < n; i++) { docs[T + i] = 1; cnds[T + i] = 0; pos[T + i] = T + i; }
            if (n > 0) T += n;
            toks[T] = 32737; docs[T] = 1; cnds[T] = 0; pos[T] = T; T++; /* [SEP] */
        }
        for (int li = 0; li < n_arr && T + 3 < 2048 && n_slots < ZG_MAX_SLOTS; li++) {
            slot_pos[n_slots++] = T;
            toks[T] = 32764; docs[T] = 1; cnds[T] = 0; pos[T] = T; T++; /* <|line|> */
            int avail = 2048 - T - 2;
            if (avail > 96) avail = 96;
            if (avail > 0 && arr_lens[li] > 0) {
                int n = zg_bpe_encode_spans(m, arr_strs[li], arr_lens[li], toks + T, NULL, NULL, avail);
                for (int i = 0; i < n; i++) { docs[T + i] = 1; cnds[T + i] = 0; pos[T + i] = T + i; }
                if (n > 0) T += n;
            }
        }
        toks[T] = 32737; docs[T] = 1; cnds[T] = 0; pos[T] = T; T++; /* [SEP] */
        state_len = T;
    } else {
        /* cls_3class / cls_4class (`route`, `route-agy`, `exec-route`, `verify`):
           [CLS] (pos 0) + <|q:route|> (32752) / <|q:watchdog|> (32754) (pos 1) */
        toks[T] = 32736; docs[T] = 1; cnds[T] = 0; pos[T] = T; T++; /* [CLS] */
        int32_t q_tok = zg_cls_query_token(cart->id);
        toks[T] = q_tok; docs[T] = 1; cnds[T] = 0; pos[T] = T; T++; /* <|q:route|> / <|q:watchdog|> */
        slot_pos[n_slots++] = 0;
        if (query_len > 0) {
            int n = zg_bpe_encode_spans(m, query_buf, query_len, toks + T, NULL, NULL, 512);
            for (int i = 0; i < n; i++) { docs[T + i] = 1; cnds[T + i] = 0; pos[T + i] = T + i; }
            if (n > 0) T += n;
            if (text_len > 0) { toks[T] = 32737; docs[T] = 1; cnds[T] = 0; pos[T] = T; T++; }
        }
        if (text_len > 0) {
            int avail = 2048 - T - 1;
            int n = zg_bpe_encode_spans(m, text_buf, text_len, toks + T, NULL, NULL, avail);
            for (int i = 0; i < n; i++) { docs[T + i] = 1; cnds[T + i] = 0; pos[T + i] = T + i; }
            if (n > 0) T += n;
        }
        toks[T] = 32737; docs[T] = 1; cnds[T] = 0; pos[T] = T; T++; /* [SEP] */
        state_len = T;
    }

    /* Select active LoRAs: solo by default, or superposed bundle if requested */
    const ZgCartridge *active[ZG_MAX_CARTRIDGES];
    int n_active = 0;
    if (superpose && strcmp(cart->head_topo, "cand_binary") != 0 && strcmp(cart->head_topo, "cls_4class") != 0) {
        for (int i = 0; i < bank->count; i++) {
            if (strcmp(bank->items[i].head_topo, "cand_binary") != 0 &&
                strcmp(bank->items[i].head_topo, "cls_4class") != 0) {
                active[n_active++] = &bank->items[i];
            }
        }
    }
    if (n_active == 0) {
        active[0] = cart;
        n_active = 1;
    }

    float *xn = (float *)malloc((size_t)T * 768 * sizeof(float));
    zg_forward_cartridges_xn(m, bank, active, n_active, toks, docs, cnds, pos, T, state_len, xn);

    double elapsed_ms = now_ms() - t0;
    int nl = 0;
    const char *const *labs = zg_cartridge_labels(cart, &nl);

    sb_addf(resp, "{\"ok\":true,\"cartridge\":\"%s\",\"head_topo\":\"%s\",\"trunk\":\"%s\",\"superposed_count\":%d,\"tokens\":%d,\"latency_ms\":%.3f",
            cart->id, cart->head_topo, bank->base_trunk.loaded ? "zealot-base-96m-q8-v1" : "zealot-gate-96m-q8-v1",
            n_active, T, elapsed_ms);

    if (strcmp(cart->head_topo, "cls_3class") == 0 || strcmp(cart->head_topo, "cls_4class") == 0) {
        double logits[8] = {0}, probs[8] = {0};
        int best = 0;
        float h_pool[768];
        if (T >= 2) {
            const float *h0 = xn + 0;
            const float *h1 = xn + 768;
            for (int d = 0; d < 768; d++) h_pool[d] = 0.5f * (h0[d] + h1[d]);
        } else {
            memcpy(h_pool, xn, 768 * sizeof(float));
        }
        zg_eval_cartridge_head_at(cart, h_pool, logits, probs, &best);
        const char *blab = (best >= 0 && best < nl) ? labs[best] : "UNKNOWN";
        sb_addf(resp, ",\"label\":\"%s\",\"class_index\":%d,\"confidence\":%.6f,\"probabilities\":{", blab, best, probs[best]);
        for (int k = 0; k < cart->head_rows; k++) {
            const char *kl = (k < nl) ? labs[k] : "CLS";
            sb_addf(resp, "%s\"%s\":%.6f", k ? "," : "", kl, probs[k]);
        }
        sb_append(resp, "},\"logits\":[", 12);
        for (int k = 0; k < cart->head_rows; k++) sb_addf(resp, "%s%.6f", k ? "," : "", logits[k]);
        sb_append(resp, "]}", 2);
    } else if (strcmp(cart->head_topo, "cand_binary") == 0) {
        double scores[ZG_MAX_SLOTS];
        double raw_l[ZG_MAX_SLOTS];
        int order[ZG_MAX_SLOTS];
        for (int s = 0; s < n_slots; s++) {
            double lg[2] = {0}, pr[2] = {0};
            zg_eval_cartridge_head_at(cart, xn + (size_t)slot_pos[s] * 768, lg, pr, NULL);
            raw_l[s] = lg[0];
            scores[s] = pr[0];
            order[s] = s;
        }
        for (int i = 0; i < n_slots; i++) {
            for (int j = i + 1; j < n_slots; j++) {
                if (scores[order[j]] > scores[order[i]]) { int tmp = order[i]; order[i] = order[j]; order[j] = tmp; }
            }
        }
        sb_append(resp, ",\"scores\":[", 11);
        for (int s = 0; s < n_slots; s++) {
            sb_addf(resp, "%s{\"index\":%d,\"score\":%.6f,\"logit\":%.6f}", s ? "," : "", s, scores[s], raw_l[s]);
        }
        sb_append(resp, "],\"ranked_indices\":[", 20);
        for (int s = 0; s < n_slots; s++) sb_addf(resp, "%s%d", s ? "," : "", order[s]);
        sb_append(resp, "]}", 2);
    } else {
        /* line_7class / line_4class */
        int flagged = 0;
        double top_lg[8] = {0}, top_pr[8] = {0};
        int top_best = 0;
        if (n_slots == 1) {
            zg_eval_cartridge_head_at(cart, xn + (size_t)slot_pos[0] * 768, top_lg, top_pr, &top_best);
            const char *top_lab = (top_best >= 0 && top_best < nl) ? labs[top_best] : "UNKNOWN";
            sb_addf(resp, ",\"label\":\"%s\",\"class_index\":%d,\"confidence\":%.6f",
                    top_lab, top_best, top_pr[top_best]);
        }
        sb_append(resp, ",\"lines\":[", 10);
        for (int s = 0; s < n_slots; s++) {
            double lg[8] = {0}, pr[8] = {0};
            int best = 0;
            zg_eval_cartridge_head_at(cart, xn + (size_t)slot_pos[s] * 768, lg, pr, &best);
            if (best != 0) flagged++;
            const char *blab = (best >= 0 && best < nl) ? labs[best] : "UNKNOWN";
            sb_addf(resp, "%s{\"index\":%d,\"label\":\"%s\",\"class_index\":%d,\"confidence\":%.6f,\"probabilities\":{",
                    s ? "," : "", s, blab, best, pr[best]);
            for (int k = 0; k < cart->head_rows; k++) {
                const char *kl = (k < nl) ? labs[k] : "CLS";
                sb_addf(resp, "%s\"%s\":%.6f", k ? "," : "", kl, pr[k]);
            }
            sb_append(resp, "}}", 2);
        }
        sb_addf(resp, "],\"flagged_count\":%d}", flagged);
    }

    for (int i = 0; i < n_arr; i++) free(arr_strs[i]);
    free(xn); free(toks); free(docs); free(cnds); free(pos); free(text_buf); free(query_buf);
}

#endif /* PSIONIC_ZEALOT_GATE_CARTRIDGE_H */
