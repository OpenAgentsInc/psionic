/* Firm reason: 5 (C11 host DMA/mmap loader and CUDA launch helpers for RC-01..RC-06 Phase 2 and RC-11:
   verifies psionic-tensor-manifest-v1-bundle Ed25519 + ML-DSA-65 signatures via Coax #authority
   tensor-manifest-pq.coax, zero-copy mmaps 128-shard PLE tables, DMAs pre-swizzled SWIZZLE_64B
   Hopper-FP8 and Blackwell-NVFP4 shards straight into HBM with zero GPU repack kernels, and
   dispatches RC-03 2D batched multi-slot GDN/QSA decode and RC-05 GPU Philox Gumbel-Max rejection). */
#ifndef PSIONIC_QWEN4_CUDA_RC06_H
#define PSIONIC_QWEN4_CUDA_RC06_H

typedef enum {
    Q4_ST_DT_NONE    = 0,
    Q4_ST_DT_BF16    = 1,
    Q4_ST_DT_F32     = 2,
    Q4_ST_DT_F8_E4M3 = 3,
    Q4_ST_DT_U8      = 4,
    Q4_ST_DT_U32     = 5,
    Q4_ST_DT_I64     = 6
} Q4StDtype;

typedef struct {
    char           name[192];
    const uint8_t *data;
    uint64_t       nbytes;
    int64_t        dims[8];
    int            ndims;
    Q4StDtype      dtype;
    int            occupied;
} Q4Rc06TensorSlot;

#define Q4_RC06_HASH_CAP 8192
#define Q4_RC06_MAX_SHARDS 40

typedef struct {
    Q4Rc06TensorSlot slots[Q4_RC06_HASH_CAP];
    int              is_blackwell_nvfp4;
    int              is_hopper_fp8;
    int              n_shards;
    uint8_t          merkle_root[32];
} Q4Rc06Index;

static uint64_t q4_rc06_fnv1a(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        h ^= (uint64_t)(*p);
        h *= 1099511628211ULL;
    }
    return h;
}

static int q4_rc06_hex_decode(const char *hex, size_t hex_len, uint8_t *out, size_t out_len) {
    if (!hex || !out || hex_len != out_len * 2u) return -1;
    for (size_t i = 0; i < out_len; i++) {
        int hi = psionic_hex_nibble(hex[2u * i]);
        int lo = psionic_hex_nibble(hex[2u * i + 1u]);
        if (hi < 0 || lo < 0) return -1;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return 0;
}

static int q4_rc06_read_small_file(const char *path, char **out_buf, size_t *out_len) {
    *out_buf = NULL;
    if (out_len) *out_len = 0;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long sz = ftell(f);
    if (sz <= 0 || sz > (16L << 20) || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return -1; }
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return -1; }
    if (fread(buf, 1u, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return -1; }
    fclose(f);
    buf[sz] = '\0';
    *out_buf = buf;
    if (out_len) *out_len = (size_t)sz;
    return 0;
}

static int q4_rc06_json_find_str(const char *json, const char *key, char *out, size_t out_cap) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return -1;
    p += strlen(pat);
    while (*p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ':')) p++;
    if (*p != '"') return -1;
    p++;
    size_t w = 0;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) p++;
        if (w + 1u >= out_cap) return -1;
        out[w++] = *p++;
    }
    if (*p != '"') return -1;
    out[w] = '\0';
    return 0;
}

static int q4_rc06_json_find_i64(const char *json, const char *key, int64_t *out_val) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return -1;
    p += strlen(pat);
    while (*p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ':')) p++;
    char *endp = NULL;
    long long v = strtoll(p, &endp, 10);
    if (endp == p) return -1;
    *out_val = (int64_t)v;
    return 0;
}

static int q4_rc06_is_bundle_dir(const char *path) {
    if (!path || !path[0]) return 0;
    struct stat st;
    if (stat(path, &st) != 0 || !S_ISDIR(st.st_mode)) return 0;
    char mpath[1200];
    snprintf(mpath, sizeof(mpath), "%s/bundle-manifest.json", path);
    return (stat(mpath, &st) == 0 && S_ISREG(st.st_mode)) ? 1 : 0;
}

static int q4_rc06_index_insert(Q4Rc06Index *idx, const char *name, const uint8_t *data,
                                uint64_t nbytes, Q4StDtype dt, int ndims, const int64_t dims[4]) {
    uint64_t h = q4_rc06_fnv1a(name);
    for (uint32_t probe = 0; probe < Q4_RC06_HASH_CAP; probe++) {
        uint32_t slot = (uint32_t)((h + probe) & (Q4_RC06_HASH_CAP - 1u));
        Q4Rc06TensorSlot *e = &idx->slots[slot];
        if (!e->occupied) {
            snprintf(e->name, sizeof(e->name), "%s", name);
            e->data     = data;
            e->nbytes   = nbytes;
            e->dtype    = dt;
            e->ndims    = ndims;
            for (int d = 0; d < 8; d++) e->dims[d] = dims[d];
            e->occupied = 1;
            return 0;
        }
        if (strcmp(e->name, name) == 0) return -1;
    }
    return -1;
}

static const Q4Rc06TensorSlot *q4_rc06_find(const Q4Rc06Index *idx, const char *name) {
    uint64_t h = q4_rc06_fnv1a(name);
    for (uint32_t probe = 0; probe < Q4_RC06_HASH_CAP; probe++) {
        uint32_t slot = (uint32_t)((h + probe) & (Q4_RC06_HASH_CAP - 1u));
        const Q4Rc06TensorSlot *e = &idx->slots[slot];
        if (!e->occupied) return NULL;
        if (strcmp(e->name, name) == 0) return e;
    }
    return NULL;
}

static Q4StDtype q4_rc06_parse_dtype(const char *dt) {
    if (strcmp(dt, "BF16") == 0)    return Q4_ST_DT_BF16;
    if (strcmp(dt, "F32") == 0)     return Q4_ST_DT_F32;
    if (strcmp(dt, "F8_E4M3") == 0) return Q4_ST_DT_F8_E4M3;
    if (strcmp(dt, "U8") == 0)      return Q4_ST_DT_U8;
    if (strcmp(dt, "U32") == 0)     return Q4_ST_DT_U32;
    if (strcmp(dt, "I64") == 0)     return Q4_ST_DT_I64;
    return Q4_ST_DT_NONE;
}

static int q4_rc06_parse_safetensors_header(Q4Rc06Index *idx, const uint8_t *base, size_t file_size,
                                            char *err, size_t err_bytes) {
    if (file_size < 16u) {
        q4_set_err(err, err_bytes, "safetensors shard truncated (< 16 B)");
        return -1;
    }
    uint64_t hdr_len = 0;
    for (int b = 0; b < 8; b++) hdr_len |= ((uint64_t)base[b]) << (b * 8);
    if (hdr_len == 0 || hdr_len > (64ULL << 20) || 8ULL + hdr_len > (uint64_t)file_size) {
        q4_set_err(err, err_bytes, "invalid safetensors header length %llu", (unsigned long long)hdr_len);
        return -1;
    }
    uint64_t data_off = 8ULL + hdr_len;
    if ((data_off & 4095ULL) != 0ULL) {
        q4_set_err(err, err_bytes, "RC-06 safetensors shard data_offset %llu not 4096-byte page aligned",
                   (unsigned long long)data_off);
        return -1;
    }
    const char *p = (const char *)(base + 8);
    const char *end = p + hdr_len;
    while (p < end && *p != '{') p++;
    if (p >= end) return -1;
    p++;
    while (p < end) {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',')) p++;
        if (p >= end || *p == '}') break;
        if (*p != '"') return -1;
        p++;
        char tname[192];
        size_t nw = 0;
        while (p < end && *p != '"') {
            if (*p == '\\' && p + 1 < end) p++;
            if (nw + 1u < sizeof(tname)) tname[nw++] = *p;
            p++;
        }
        tname[nw] = '\0';
        if (p >= end || *p != '"') return -1;
        p++;
        while (p < end && *p != '{') p++;
        if (p >= end) return -1;
        int depth = 1;
        const char *obj_start = p++;
        while (p < end && depth > 0) {
            if (*p == '"') {
                p++;
                while (p < end && *p != '"') {
                    if (*p == '\\' && p + 1 < end) p++;
                    p++;
                }
            } else if (*p == '{') {
                depth++;
            } else if (*p == '}') {
                depth--;
            }
            if (p < end) p++;
        }
        if (depth != 0) return -1;
        size_t obj_len = (size_t)(p - obj_start);
        if (strcmp(tname, "__metadata__") == 0) continue;
        char obj_buf[1024];
        if (obj_len >= sizeof(obj_buf)) {
            q4_set_err(err, err_bytes, "tensor entry too large for %s", tname);
            return -1;
        }
        memcpy(obj_buf, obj_start, obj_len);
        obj_buf[obj_len] = '\0';

        char dt_str[32] = {0};
        if (q4_rc06_json_find_str(obj_buf, "dtype", dt_str, sizeof(dt_str)) != 0) return -1;
        Q4StDtype dt = q4_rc06_parse_dtype(dt_str);
        if (dt == Q4_ST_DT_NONE) {
            q4_set_err(err, err_bytes, "unsupported safetensors dtype %s on %s", dt_str, tname);
            return -1;
        }

        const char *sp = strstr(obj_buf, "\"shape\"");
        if (!sp) return -1;
        sp = strchr(sp, '[');
        if (!sp) return -1;
        sp++;
        int64_t dims[8] = {1, 1, 1, 1, 1, 1, 1, 1};
        int ndims = 0;
        while (*sp && *sp != ']') {
            while (*sp == ' ' || *sp == '\t' || *sp == '\r' || *sp == '\n' || *sp == ',') sp++;
            if (*sp == ']') break;
            char *ep = NULL;
            long long dv = strtoll(sp, &ep, 10);
            if (ep == sp || ndims >= 8 || dv < 0) {
                q4_set_err(err, err_bytes, "invalid shape on tensor %s (ndims=%d)", tname, ndims);
                return -1;
            }
            dims[ndims++] = (int64_t)dv;
            sp = ep;
        }

        const char *op = strstr(obj_buf, "\"data_offsets\"");
        if (!op) return -1;
        op = strchr(op, '[');
        if (!op) return -1;
        op++;
        char *ep1 = NULL, *ep2 = NULL;
        unsigned long long o0 = strtoull(op, &ep1, 10);
        if (ep1 == op) return -1;
        while (*ep1 == ' ' || *ep1 == ',' || *ep1 == '\t' || *ep1 == '\n' || *ep1 == '\r') ep1++;
        unsigned long long o1 = strtoull(ep1, &ep2, 10);
        if (ep2 == ep1 || o1 < o0 || data_off + o1 > (uint64_t)file_size) {
            q4_set_err(err, err_bytes, "out-of-bounds data_offsets on %s", tname);
            return -1;
        }
        if (q4_rc06_index_insert(idx, tname, base + data_off + o0, (uint64_t)(o1 - o0), dt, ndims, dims) != 0) {
            q4_set_err(err, err_bytes, "duplicate or overflow tensor %s in RC-06 index", tname);
            return -1;
        }
    }
    return 0;
}

static int q4_rc06_verify_and_mmap(Qwen4Session *s, const char *bundle_dir, Q4Rc06Index *out_idx,
                                   char *err, size_t err_bytes) {
#ifdef _WIN32
    (void)s; (void)bundle_dir; (void)out_idx;
    q4_set_err(err, err_bytes, "--safetensors-bundle requires POSIX mmap");
    return -1;
#else
    memset(out_idx, 0, sizeof(*out_idx));
    char mpath[1200];
    snprintf(mpath, sizeof(mpath), "%s/bundle-manifest.json", bundle_dir);
    char *mjson = NULL;
    if (q4_rc06_read_small_file(mpath, &mjson, NULL) != 0) {
        q4_set_err(err, err_bytes, "failed to read %s", mpath);
        return -1;
    }

    char schema[128] = {0}, swz[128] = {0}, profile[128] = {0};
    char merkle_hex[128] = {0}, ed_pk_hex[128] = {0}, ed_sig_hex[256] = {0}, pq_alg[64] = {0};
    int64_t shard_count = 0;
    if (q4_rc06_json_find_str(mjson, "schema", schema, sizeof(schema)) != 0 ||
        strcmp(schema, "psionic-tensor-manifest-v1-bundle") != 0 ||
        q4_rc06_json_find_str(mjson, "tma_swizzle", swz, sizeof(swz)) != 0 ||
        strcmp(swz, "CU_TENSOR_MAP_SWIZZLE_64B") != 0 ||
        q4_rc06_json_find_str(mjson, "profile", profile, sizeof(profile)) != 0 ||
        q4_rc06_json_find_i64(mjson, "shard_count", &shard_count) != 0 ||
        shard_count < 1 || shard_count > Q4_RC06_MAX_SHARDS ||
        q4_rc06_json_find_str(mjson, "bundle_merkle_root", merkle_hex, sizeof(merkle_hex)) != 0 ||
        q4_rc06_hex_decode(merkle_hex, 64u, out_idx->merkle_root, 32u) != 0) {
        free(mjson);
        q4_set_err(err, err_bytes, "invalid RC-06 bundle-manifest.json header in %s", bundle_dir);
        return -1;
    }

    if (strstr(profile, "blackwell") != NULL || strstr(profile, "nvfp4") != NULL) {
        out_idx->is_blackwell_nvfp4 = 1;
    } else if (strstr(profile, "hopper") != NULL || strstr(profile, "fp8") != NULL) {
        out_idx->is_hopper_fp8 = 1;
    } else {
        free(mjson);
        q4_set_err(err, err_bytes, "unrecognized RC-06 profile '%s'", profile);
        return -1;
    }
    out_idx->n_shards = (int)shard_count;

    /* Verify Ed25519 + ML-DSA-65 post-quantum bundle signature & shard Merkle chain */
    const char *skip_sig_env = getenv("QWEN4_SKIP_BUNDLE_SIG");
    int verify_sig = (!skip_sig_env || atoi(skip_sig_env) == 0) ? 1 : 0;
    char *pq_pk_hex = (char *)malloc(4096u);
    char *pq_sig_hex = (char *)malloc(8192u);
    if (!pq_pk_hex || !pq_sig_hex) {
        free(pq_pk_hex); free(pq_sig_hex); free(mjson);
        q4_set_err(err, err_bytes, "out of host memory verifying RC-06 signatures");
        return -1;
    }
    uint8_t ed_pk_saved[32] = {0};
    uint8_t *pq_pk_saved = NULL;
    if (verify_sig) {
        uint8_t ed_sig[64];
        pq_pk_saved = (uint8_t *)malloc(1952u);
        uint8_t *pq_sig = (uint8_t *)malloc(3309u);
        coax_t_MlDsaWork *ws = (coax_t_MlDsaWork *)calloc(1, sizeof(coax_t_MlDsaWork));
        if (!pq_pk_saved || !pq_sig || !ws ||
            q4_rc06_json_find_str(mjson, "ed25519_pubkey", ed_pk_hex, sizeof(ed_pk_hex)) != 0 ||
            q4_rc06_json_find_str(mjson, "ed25519_sig", ed_sig_hex, sizeof(ed_sig_hex)) != 0 ||
            q4_rc06_json_find_str(mjson, "pq_alg", pq_alg, sizeof(pq_alg)) != 0 ||
            strcmp(pq_alg, "ml-dsa-65") != 0 ||
            q4_rc06_json_find_str(mjson, "pq_pubkey", pq_pk_hex, 4096u) != 0 ||
            q4_rc06_json_find_str(mjson, "pq_sig", pq_sig_hex, 8192u) != 0 ||
            q4_rc06_hex_decode(ed_pk_hex, 64u, ed_pk_saved, 32u) != 0 ||
            q4_rc06_hex_decode(ed_sig_hex, 128u, ed_sig, 64u) != 0 ||
            q4_rc06_hex_decode(pq_pk_hex, 3904u, pq_pk_saved, 1952u) != 0 ||
            q4_rc06_hex_decode(pq_sig_hex, 6618u, pq_sig, 3309u) != 0) {
            free(pq_pk_saved); free(pq_sig); free(ws); free(pq_pk_hex); free(pq_sig_hex); free(mjson);
            q4_set_err(err, err_bytes, "missing or malformed Ed25519 / ML-DSA-65 fields in bundle-manifest.json");
            return -1;
        }
        uint8_t msg_cp[32], ed_cp[32];
        memcpy(msg_cp, out_idx->merkle_root, 32u);
        memcpy(ed_cp, ed_pk_saved, 32u);
        int ed_ok = tm_verify_ed25519((coax_v_u8){ msg_cp, 32 }, (coax_v_u8){ ed_cp, 32 }, (coax_v_u8){ ed_sig, 64 }) ? 1 : 0;
        int pq_ok = tm_verify_mldsa65((coax_v_t_MlDsaWork){ ws, 1 }, (coax_v_u8){ msg_cp, 32 },
                                      (coax_v_u8){ pq_pk_saved, 1952 }, (coax_v_u8){ pq_sig, 3309 }) ? 1 : 0;
        free(pq_sig); free(ws);
        if (!ed_ok || !pq_ok) {
            free(pq_pk_saved); free(pq_pk_hex); free(pq_sig_hex); free(mjson);
            q4_set_err(err, err_bytes, "RC-06 bundle signature verification FAILED (ed25519=%d ml-dsa-65=%d)", ed_ok, pq_ok);
            return -1;
        }
    }
    free(pq_pk_hex);
    free(pq_sig_hex);

    /* Parse shards[] array, verify .psig sidecars + bundle Merkle root, and mmap all shards */
    const char *sp = strstr(mjson, "\"shards\"");
    if (!sp) {
        free(pq_pk_saved); free(mjson);
        q4_set_err(err, err_bytes, "missing shards[] in bundle-manifest.json");
        return -1;
    }
    sp = strchr(sp, '[');
    if (!sp) { free(pq_pk_saved); free(mjson); return -1; }
    sp++;

    coax_t_TmTensor   *parsed_t = verify_sig ? (coax_t_TmTensor   *)calloc(4096u, sizeof(coax_t_TmTensor)) : NULL;
    coax_t_MlDsaWork  *ml_ws    = verify_sig ? (coax_t_MlDsaWork  *)calloc(1u, sizeof(coax_t_MlDsaWork))   : NULL;
    coax_t_SlhDsaWork *slh_ws   = verify_sig ? (coax_t_SlhDsaWork *)calloc(1u, sizeof(coax_t_SlhDsaWork))  : NULL;
    if (verify_sig && (!parsed_t || !ml_ws || !slh_ws)) {
        free(parsed_t); free(ml_ws); free(slh_ws); free(pq_pk_saved); free(mjson);
        q4_set_err(err, err_bytes, "out of host memory allocating .psig verification workspace");
        return -1;
    }

    uint8_t sha_st[112];
    memset(sha_st, 0, sizeof(sha_st));
    coax_v_u8 sv = { sha_st, 112 };
    (void)tm_sha256_init(sv);
    static const uint8_t k_dom[] = "psionic.bundle-merkle.v1";
    uint8_t dom_cp[sizeof(k_dom)];
    memcpy(dom_cp, k_dom, sizeof(k_dom));
    (void)tm_sha256_update(sv, (coax_v_u8){ dom_cp, (int64_t)sizeof(k_dom) });

    for (int i = 0; i < (int)shard_count; i++) {
        const char *ob = strchr(sp, '{');
        const char *oe = ob ? strchr(ob, '}') : NULL;
        if (!ob || !oe || (size_t)(oe - ob + 1) >= 1024u) {
            free(parsed_t); free(ml_ws); free(slh_ws); free(pq_pk_saved); free(mjson);
            q4_set_err(err, err_bytes, "malformed shard entry %d in bundle-manifest.json", i);
            return -1;
        }
        char entry_buf[1024];
        size_t elen = (size_t)(oe - ob + 1);
        memcpy(entry_buf, ob, elen);
        entry_buf[elen] = '\0';
        sp = oe + 1;

        char fname[256] = {0}, mroot_hex[128] = {0}, psig_name[280] = {0};
        uint8_t sroot[32];
        if (q4_rc06_json_find_str(entry_buf, "file", fname, sizeof(fname)) != 0 ||
            q4_rc06_json_find_str(entry_buf, "manifest_root", mroot_hex, sizeof(mroot_hex)) != 0 ||
            q4_rc06_json_find_str(entry_buf, "psig", psig_name, sizeof(psig_name)) != 0 ||
            q4_rc06_hex_decode(mroot_hex, 64u, sroot, 32u) != 0) {
            free(parsed_t); free(ml_ws); free(slh_ws); free(pq_pk_saved); free(mjson);
            q4_set_err(err, err_bytes, "invalid shard metadata at index %d", i);
            return -1;
        }
        if (verify_sig) {
            char pspath[1400];
            snprintf(pspath, sizeof(pspath), "%s/%s", bundle_dir, psig_name);
            char *ps_buf = NULL;
            size_t ps_len = 0;
            if (q4_rc06_read_small_file(pspath, &ps_buf, &ps_len) != 0) {
                free(parsed_t); free(ml_ws); free(slh_ws); free(pq_pk_saved); free(mjson);
                q4_set_err(err, err_bytes, "missing detached .psig sidecar %s", pspath);
                return -1;
            }
            uint8_t ed_cp[32];
            memcpy(ed_cp, ed_pk_saved, 32u);
            coax_t_TmParsedManifest pm = tm_verify_manifest_ed25519(
                (coax_v_u8){ (uint8_t *)ps_buf, (int64_t)ps_len },
                (coax_v_u8){ ed_cp, 32 },
                (coax_v_t_TmTensor){ parsed_t, 4096 });
            coax_t_TmStatus pqs = ((uint8_t)pm.status == 0)
                ? tm_verify_manifest_pq((coax_v_u8){ (uint8_t *)ps_buf, (int64_t)ps_len }, pm, 2u,
                                        (coax_v_u8){ pq_pk_saved, 1952 },
                                        (coax_v_t_MlDsaWork){ ml_ws, 1 },
                                        (coax_v_t_SlhDsaWork){ slh_ws, 1 })
                : pm.status;
            int root_match = ((uint8_t)pqs == 0 && memcmp(pm.manifest_root.e, sroot, 32u) == 0) ? 1 : 0;
            free(ps_buf);
            if (!root_match) {
                free(parsed_t); free(ml_ws); free(slh_ws); free(pq_pk_saved); free(mjson);
                q4_set_err(err, err_bytes, "Ed25519/ML-DSA-65 .psig verification or manifest_root mismatch in %s (status=%u)",
                           pspath, (unsigned)pqs);
                return -1;
            }
        }
        (void)tm_sha256_update(sv, (coax_v_u8){ sroot, 32 });

        char fpath[1400];
        snprintf(fpath, sizeof(fpath), "%s/%s", bundle_dir, fname);
        int fd = open(fpath, O_RDONLY);
        if (fd < 0) {
            free(parsed_t); free(ml_ws); free(slh_ws); free(pq_pk_saved); free(mjson);
            q4_set_err(err, err_bytes, "failed to open shard %s", fpath);
            return -1;
        }
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size < 4096) {
            close(fd);
            free(parsed_t); free(ml_ws); free(slh_ws); free(pq_pk_saved); free(mjson);
            q4_set_err(err, err_bytes, "invalid shard size on %s", fpath);
            return -1;
        }
        void *map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (map == MAP_FAILED) {
            free(parsed_t); free(ml_ws); free(slh_ws); free(pq_pk_saved); free(mjson);
            q4_set_err(err, err_bytes, "mmap failed on shard %s", fpath);
            return -1;
        }
        s->bundle_mmaps[s->n_bundle_mmaps]      = map;
        s->bundle_mmap_sizes[s->n_bundle_mmaps] = (size_t)st.st_size;
        s->n_bundle_mmaps++;

        if (q4_rc06_parse_safetensors_header(out_idx, (const uint8_t *)map, (size_t)st.st_size, err, err_bytes) != 0) {
            free(parsed_t); free(ml_ws); free(slh_ws); free(pq_pk_saved); free(mjson);
            return -1;
        }
    }
    free(parsed_t); free(ml_ws); free(slh_ws); free(pq_pk_saved); free(mjson);

    uint8_t calc_root[32];
    (void)tm_sha256_final(sv, (coax_v_u8){ calc_root, 32 });
    if (memcmp(calc_root, out_idx->merkle_root, 32u) != 0) {
        q4_set_err(err, err_bytes, "RC-06 bundle Merkle root mismatch against shard manifest_roots");
        return -1;
    }
    return 0;
#endif
}

static int q4_rc06_populate_hparams_and_ple(Qwen4Session *s, const char *bundle_dir, const Q4Rc06Index *idx,
                                            char *err, size_t err_bytes) {
    Qwen4GGUFHParams *hp = &s->gguf.hp;
    memset(hp, 0, sizeof(*hp));
    hp->n_layer                 = 40;
    hp->n_layer_nextn           = q4_rc06_find(idx, "mtp.fc_embedding.weight") ? 1 : 0;
    hp->n_layer_all             = hp->n_layer + hp->n_layer_nextn;
    hp->context_length          = 1048576;
    hp->n_embd                  = 2048;
    hp->n_vocab                 = 248320;
    hp->n_head                  = 16;
    hp->n_head_kv               = 2;
    hp->key_length              = 256;
    hp->value_length            = 256;
    hp->rope_dim                = 64;
    hp->rope_sections[0]        = 11;
    hp->rope_sections[1]        = 11;
    hp->rope_sections[2]        = 10;
    hp->rope_sections[3]        = 0;
    hp->rope_freq_base          = 10000000.0f;
    hp->rms_eps                 = 1e-6f;
    hp->n_expert                = 256;
    hp->n_expert_used           = 8;
    hp->expert_weights_scale    = 1.0f;
    hp->n_ff_exp                = 512;
    hp->n_ff_shexp              = 512;
    hp->ssm_conv_kernel         = 4;
    hp->ssm_state_size          = 128;
    hp->ssm_group_count         = 16;
    hp->ssm_dt_rank             = 32;
    hp->ssm_inner_size          = 4096;
    hp->hc_count                = 4;
    hp->hc_dim                  = 8192;
    hp->hc_lowrank              = 256;
    hp->indexer_head_count      = 4;
    hp->indexer_key_length      = 128;
    hp->indexer_top_k           = 2048;
    hp->full_attention_interval = 4;
    for (int il = 0; il < 40; il++) {
        hp->is_recurrent[il]    = ((il % 4) != 3) ? 1 : 0;
        hp->compress_ratios[il] = hp->is_recurrent[il] ? 0 : 4;
    }
    if (hp->n_layer_nextn > 0) {
        hp->is_recurrent[40]    = 0;
        hp->compress_ratios[40] = 4;
    }
    hp->n_ple               = 1;
    hp->ple_layer           = 1;
    hp->ple_ngram_size      = 3;
    hp->ple_heads_per_ngram = 8;
    hp->ple_n_heads         = 16;
    hp->ple_conv_kernel     = 4;
    hp->ple_head_dim        = 128;
    hp->ple_eos_token_id    = 248044;
    hp->ple_embd_token      = 248056;
    hp->ple_embd_scale      = 1.0f;
    hp->eos_token_id        = 248044;
    hp->padding_token_id    = 248044;

    const char *pfx = q4_rc06_find(idx, "model.language_model.embed_tokens.weight")
                    ? "model.language_model." : "model.";
    char nm[256];
    snprintf(nm, sizeof(nm), "%sembed_tokens.weight", pfx);
    const Q4Rc06TensorSlot *te_emb = q4_rc06_find(idx, nm);
    if (!te_emb || te_emb->dtype != Q4_ST_DT_BF16 || te_emb->dims[0] != 248320 || te_emb->dims[1] != 2048) {
        q4_set_err(err, err_bytes, "missing or invalid %s in RC-06 bundle", nm);
        return -1;
    }
    /* Populate s->gguf.tok_embd view so DFlash2 mask_token_id dequant works seamlessly */
    s->gguf.tok_embd.present = 1;
    s->gguf.tok_embd.type    = QWEN4_GGML_BF16;
    s->gguf.tok_embd.ndims   = 2;
    s->gguf.tok_embd.dims[0] = 2048;
    s->gguf.tok_embd.dims[1] = 248320;
    s->gguf.tok_embd.nbytes  = te_emb->nbytes;
    s->gguf.tok_embd.data    = te_emb->data;

    /* Bind 128-shard zero-copy host-mmap PLE table (40.96 GB BF16, 0 B GPU VRAM!) */
    snprintf(nm, sizeof(nm), "%slayers.1.ple.ple_embedding.layer_multipliers", pfx);
    const Q4Rc06TensorSlot *t_mult = q4_rc06_find(idx, nm);
    snprintf(nm, sizeof(nm), "%slayers.1.ple.ple_embedding.ngram_heads_offsets", pfx);
    const Q4Rc06TensorSlot *t_offs = q4_rc06_find(idx, nm);
    snprintf(nm, sizeof(nm), "%slayers.1.ple.ple_embedding.ngram_heads_vocab_sizes", pfx);
    const Q4Rc06TensorSlot *t_vocs = q4_rc06_find(idx, nm);
    if (!t_mult || t_mult->nbytes != 24u || !t_offs || t_offs->nbytes != 128u || !t_vocs || t_vocs->nbytes != 128u) {
        q4_set_err(err, err_bytes, "missing PLE I64 hash metadata in RC-06 bundle");
        return -1;
    }
    int64_t mult64[3], offs64[16], vocs64[16];
    memcpy(mult64, t_mult->data, 24u);
    memcpy(offs64, t_offs->data, 128u);
    memcpy(vocs64, t_vocs->data, 128u);
    for (int i = 0; i < 3; i++) hp->ple_layer_multipliers[i] = (uint64_t)mult64[i];
    for (int i = 0; i < 16; i++) {
        hp->ple_head_offsets[i]     = (uint32_t)offs64[i];
        hp->ple_head_vocab_sizes[i] = (uint32_t)vocs64[i];
    }

    uint64_t ple_bytes = 0;
    int64_t rows_per_shard = 0;
    for (int sh = 0; sh < 128; sh++) {
        snprintf(nm, sizeof(nm), "%slayers.1.ple.ple_embedding.ngram_embedding.shard_%d.weight", pfx, sh);
        const Q4Rc06TensorSlot *ts = q4_rc06_find(idx, nm);
        if (!ts || ts->dtype != Q4_ST_DT_BF16 || ts->dims[1] != 128) {
            q4_set_err(err, err_bytes, "missing PLE shard %s in RC-06 bundle", nm);
            return -1;
        }
        if (sh == 0) rows_per_shard = ts->dims[0];
        else if (ts->dims[0] != rows_per_shard) {
            q4_set_err(err, err_bytes, "mismatched PLE shard row count on shard %d", sh);
            return -1;
        }
        s->bundle_ple_shards[sh] = (const uint16_t *)ts->data;
        ple_bytes += ts->nbytes;
    }
    s->bundle_ple_rows_per_shard = rows_per_shard;
    hp->ple_rows                 = 128LL * rows_per_shard;
    s->gguf.ple_mmap_bytes       = ple_bytes;

    /* Load BPE tokenizer from tiktoken.model in bundle directory */
    char tik_path[1400];
    snprintf(tik_path, sizeof(tik_path), "%s/tiktoken.model", bundle_dir);
    if (qwen4_tokenizer_load_tiktoken(&s->tok, tik_path, err, err_bytes) != QWEN4_OK) {
        return -1;
    }
    s->tok_ready = 1;
    s->is_safetensors_bundle = 1;
    s->gdn_kv_grouped        = 1;
    return 0;
}

static int q4_ple_gather_bundle_f32(const Qwen4Session *s, const int32_t *row_idxs, size_t n_rows,
                                    float *dst, char *err, size_t err_bytes) {
    const int64_t rps = s->bundle_ple_rows_per_shard;
    const int64_t tot = 128LL * rps;
    if (rps <= 0) {
        q4_set_err(err, err_bytes, "bundle PLE shards not initialized");
        return -1;
    }
    for (size_t i = 0; i < n_rows; i++) {
        int64_t r = (int64_t)row_idxs[i];
        if (r < 0 || r >= tot) {
            q4_set_err(err, err_bytes, "PLE row %lld out of range [0, %lld)", (long long)r, (long long)tot);
            return -1;
        }
        int sh = (int)(r / rps);
        int64_t sr = r % rps;
        const uint16_t *src = s->bundle_ple_shards[sh] + (size_t)sr * 128u;
#if defined(__GNUC__) || defined(__clang__)
        if (i + 4u < n_rows) {
            int64_t nr = (int64_t)row_idxs[i + 4u];
            if (nr >= 0 && nr < tot) {
                const uint16_t *nsrc = s->bundle_ple_shards[nr / rps] + (size_t)(nr % rps) * 128u;
                __builtin_prefetch(nsrc, 0, 1);
                __builtin_prefetch(nsrc + 64u, 0, 1);
            }
        }
#endif
        float *out = dst + i * 128u;
        for (int d = 0; d < 128; d++) {
            uint32_t bits = ((uint32_t)src[d]) << 16;
            float fv = 0.0f;
            memcpy(&fv, &bits, sizeof(fv));
            out[d] = fv;
        }
    }
    return 0;
}

static int q4_rc06_dma_upload(Qwen4Session *s, PcBuffer dst_dev, uint64_t dst_boff,
                              const void *src_mmap, size_t nbytes,
                              void *pinned_stage, size_t stage_cap) {
    const uint8_t *src = (const uint8_t *)src_mmap;
    size_t off = 0;
    while (off < nbytes) {
        size_t take = (nbytes - off > stage_cap) ? stage_cap : (nbytes - off);
        memcpy(pinned_stage, src + off, take);
        if (pc_upload(dst_dev + dst_boff + off, pinned_stage, take, s->stream) != PC_OK ||
            pc_sync_stream(s->stream) != PC_OK) {
            return -1;
        }
        off += take;
    }
    return 0;
}

static int q4_rc06_decode_1d_f32(const Q4Rc06Index *idx, const char *name, int64_t expected_elems,
                                 float add_bias, int is_alog, float *arena, size_t *cursor,
                                 PcBuffer d_arena_base, PcBuffer *out_dev, char *err, size_t err_bytes) {
    *out_dev = 0;
    if (!name || !name[0]) return 0;
    const Q4Rc06TensorSlot *t = q4_rc06_find(idx, name);
    if (!t) {
        q4_set_err(err, err_bytes, "missing 1D tensor %s in RC-06 bundle", name);
        return -1;
    }
    int64_t n = 1;
    for (int d = 0; d < t->ndims; d++) n *= t->dims[d];
    if (n != expected_elems) {
        q4_set_err(err, err_bytes, "shape mismatch on %s: got %lld, expected %lld",
                   name, (long long)n, (long long)expected_elems);
        return -1;
    }
    size_t aligned = (size_t)((n + 3LL) & ~3LL);
    float *dst = arena + *cursor;
    memset(dst, 0, aligned * sizeof(float));
    if (t->dtype == Q4_ST_DT_BF16) {
        const uint16_t *u = (const uint16_t *)t->data;
        for (int64_t i = 0; i < n; i++) {
            uint32_t bits = ((uint32_t)u[i]) << 16;
            float v = 0.0f;
            memcpy(&v, &bits, sizeof(v));
            dst[i] = v + add_bias;
        }
    } else if (t->dtype == Q4_ST_DT_F32) {
        const float *f = (const float *)t->data;
        for (int64_t i = 0; i < n; i++) dst[i] = f[i] + add_bias;
    } else {
        q4_set_err(err, err_bytes, "unexpected dtype on 1D tensor %s", name);
        return -1;
    }
    if (is_alog) {
        float tmp_in[64];
        if (n > 64) return -1;
        memcpy(tmp_in, dst, (size_t)n * sizeof(float));
        if (q4_ssm_a_from_hf_alog((coax_rv_f32){ tmp_in, n }, (coax_v_f32){ dst, n }) != COAX_Q4BridgeStatus_ok) {
            q4_set_err(err, err_bytes, "q4_ssm_a_from_hf_alog refused %s", name);
            return -1;
        }
    }
    *out_dev = d_arena_base + (*cursor) * sizeof(float);
    *cursor += aligned;
    return 0;
}

static int q4_rc06_upload_bf16_2d(Qwen4Session *s, const uint8_t *src_ptr, int64_t rows, int64_t cols,
                                  void *pinned_stage, size_t stage_cap, uint64_t *io_gpu_b,
                                  Q4GpuTensor *out_t) {
    memset(out_t, 0, sizeof(*out_t));
    size_t nb = (size_t)rows * (size_t)cols * sizeof(uint16_t);
    if (pc_alloc(nb, &out_t->dev) != PC_OK) return -1;
    if (q4_rc06_dma_upload(s, out_t->dev, 0, src_ptr, nb, pinned_stage, stage_cap) != 0) return -1;
    out_t->present   = 1;
    out_t->qtype     = QWEN4_GGML_BF16;
    out_t->rows      = rows;
    out_t->cols      = cols;
    out_t->depth     = 1;
    out_t->row_bytes = cols * 2;
    out_t->nbytes    = nb;
    out_t->u16_count = (int64_t)(nb / 2u);
    out_t->host_ptr  = src_ptr;
    *io_gpu_b       += nb;
    return 0;
}

static int q4_rc06_upload_quant_linear(Qwen4Session *s, const Q4Rc06Index *idx, const char *name,
                                       int64_t rows, int64_t cols, int64_t depth,
                                       const Q4CudaLayer *fold_sh_opt, int is_down_moe,
                                       void *pinned_stage, size_t stage_cap, uint64_t *io_gpu_b,
                                       Q4GpuTensor *out_t, char *err, size_t err_bytes) {
    memset(out_t, 0, sizeof(*out_t));
    const Q4Rc06TensorSlot *tw = q4_rc06_find(idx, name);
    if (!tw) {
        q4_set_err(err, err_bytes, "missing quantized tensor %s in RC-06 bundle", name);
        return -1;
    }
    char sname[256], s2name[256], pqname[256];
    snprintf(sname,  sizeof(sname),  "%s_scale_inv", name);
    const Q4Rc06TensorSlot *ts_fp8 = q4_rc06_find(idx, sname);
    if (ts_fp8 && tw->dtype == Q4_ST_DT_F8_E4M3) {
        /* Hopper FP8 E4M3FN SWIZZLE_64B + F32 block-128 scale_inv */
        int do_fold = (fold_sh_opt != NULL && depth == 256) ? 1 : 0;
        int64_t alloc_depth = do_fold ? 257 : depth;
        int64_t tot_rows    = rows * depth;
        int64_t alloc_rows  = rows * alloc_depth;
        size_t w_b  = (size_t)tot_rows * (size_t)cols;
        size_t aw_b = (size_t)alloc_rows * (size_t)cols;
        size_t s_b  = (size_t)tot_rows * (size_t)(cols >> 7) * sizeof(float);
        size_t as_b = (size_t)alloc_rows * (size_t)(cols >> 7) * sizeof(float);
        if (tw->nbytes != w_b || ts_fp8->nbytes != s_b) {
            q4_set_err(err, err_bytes, "FP8 byte mismatch on %s (%llu vs %zu)", name, (unsigned long long)tw->nbytes, w_b);
            return -1;
        }
        if (pc_alloc(aw_b, &out_t->fp8_dev) != PC_OK || pc_alloc(as_b, &out_t->fp8_scales) != PC_OK) return -1;
        if (q4_rc06_dma_upload(s, out_t->fp8_dev, 0, tw->data, w_b, pinned_stage, stage_cap) != 0 ||
            q4_rc06_dma_upload(s, out_t->fp8_scales, 0, ts_fp8->data, s_b, pinned_stage, stage_cap) != 0) return -1;
        if (do_fold) {
            /* Copy already-uploaded SWIZZLE_64B shared_expert into virtual Expert #256 (0 repack!) */
            if (is_down_moe) {
                int64_t sh_u32 = rows * (cols >> 2);
                int64_t sh_sc  = rows * (cols >> 7);
                if (q4_copy_dev_u32_span(s, fold_sh_opt->ffn_down_shexp.fp8_dev, 0, out_t->fp8_dev, w_b, sh_u32) != 0 ||
                    q4_copy_dev_u32_span(s, fold_sh_opt->ffn_down_shexp.fp8_scales, 0, out_t->fp8_scales, s_b, sh_sc) != 0) return -1;
            } else {
                int64_t half_r = rows >> 1;
                int64_t sh_u32 = half_r * (cols >> 2);
                int64_t sh_sc  = half_r * (cols >> 7);
                if (q4_copy_dev_u32_span(s, fold_sh_opt->ffn_gate_shexp.fp8_dev, 0, out_t->fp8_dev, w_b, sh_u32) != 0 ||
                    q4_copy_dev_u32_span(s, fold_sh_opt->ffn_up_shexp.fp8_dev,   0, out_t->fp8_dev, w_b + (size_t)sh_u32 * 4u, sh_u32) != 0 ||
                    q4_copy_dev_u32_span(s, fold_sh_opt->ffn_gate_shexp.fp8_scales, 0, out_t->fp8_scales, s_b, sh_sc) != 0 ||
                    q4_copy_dev_u32_span(s, fold_sh_opt->ffn_up_shexp.fp8_scales,   0, out_t->fp8_scales, s_b + (size_t)sh_sc * 4u, sh_sc) != 0) return -1;
            }
        }
        out_t->present      = 1;
        out_t->rows         = rows;
        out_t->cols         = cols;
        out_t->depth        = alloc_depth;
        out_t->is_fp8       = 1;
        out_t->is_swizzle64b= 1;
        *io_gpu_b          += aw_b + as_b;
        return 0;
    }

    snprintf(sname,  sizeof(sname),  "%s_scale", name);
    snprintf(s2name, sizeof(s2name), "%s_scale_2", name);
    snprintf(pqname, sizeof(pqname), "%s_pre_quant_scale", name);
    const Q4Rc06TensorSlot *ts_bw = q4_rc06_find(idx, sname);
    const Q4Rc06TensorSlot *ts2   = q4_rc06_find(idx, s2name);
    const Q4Rc06TensorSlot *tpq   = q4_rc06_find(idx, pqname);

    if (ts_bw && tw->dtype == Q4_ST_DT_F8_E4M3 && !ts2) {
        /* Blackwell MXFP8 SWIZZLE_64B + UE8M0 block-32 scale */
        int64_t tot_rows = rows * depth;
        size_t w_b = (size_t)tot_rows * (size_t)cols;
        size_t s_b = (size_t)tot_rows * (size_t)(cols >> 5);
        if (tw->nbytes != w_b || ts_bw->nbytes != s_b) {
            q4_set_err(err, err_bytes, "MXFP8 byte mismatch on %s", name);
            return -1;
        }
        if (pc_alloc(w_b, &out_t->mxfp8_dev) != PC_OK || pc_alloc(s_b, &out_t->mxfp8_scales) != PC_OK) return -1;
        if (q4_rc06_dma_upload(s, out_t->mxfp8_dev, 0, tw->data, w_b, pinned_stage, stage_cap) != 0 ||
            q4_rc06_dma_upload(s, out_t->mxfp8_scales, 0, ts_bw->data, s_b, pinned_stage, stage_cap) != 0) return -1;
        out_t->present       = 1;
        out_t->rows          = rows;
        out_t->cols          = cols;
        out_t->depth         = depth;
        out_t->is_mxfp8      = 1;
        out_t->is_swizzle64b = 1;
        *io_gpu_b           += w_b + s_b;
        return 0;
    }

    if (ts_bw && ts2 && tw->dtype == Q4_ST_DT_U8) {
        /* Blackwell STEM-calibrated NVFP4 SWIZZLE_64B + UE4M3 block-16 scale + scale_2 + inv_pqs */
        int64_t tot_rows = rows * depth;
        size_t w_b = (size_t)tot_rows * (size_t)(cols >> 1);
        size_t s_b = (size_t)tot_rows * (size_t)(cols >> 4);
        if (tw->nbytes != w_b || ts_bw->nbytes != s_b || ts2->nbytes != sizeof(float)) {
            q4_set_err(err, err_bytes, "NVFP4 byte mismatch on %s", name);
            return -1;
        }
        if (pc_alloc(w_b, &out_t->nvfp4_dev) != PC_OK || pc_alloc(s_b, &out_t->nvfp4_scales) != PC_OK) return -1;
        if (q4_rc06_dma_upload(s, out_t->nvfp4_dev, 0, tw->data, w_b, pinned_stage, stage_cap) != 0 ||
            q4_rc06_dma_upload(s, out_t->nvfp4_scales, 0, ts_bw->data, s_b, pinned_stage, stage_cap) != 0) return -1;
        float gsc = 1.0f;
        memcpy(&gsc, ts2->data, sizeof(float));
        out_t->nvfp4_gscale = gsc;
        if (tpq && tpq->nbytes == (size_t)cols * sizeof(float)) {
            float *inv_pqs = (float *)malloc((size_t)cols * sizeof(float));
            if (!inv_pqs) return -1;
            const float *pqs = (const float *)tpq->data;
            for (int64_t c = 0; c < cols; c++) {
                float v = pqs[c];
                inv_pqs[c] = (fabsf(v) > 1e-12f) ? (1.0f / v) : 1.0f;
            }
            size_t pq_b = (size_t)cols * sizeof(float);
            if (pc_alloc(pq_b, &out_t->nvfp4_inv_pqs) != PC_OK ||
                pc_upload(out_t->nvfp4_inv_pqs, inv_pqs, pq_b, s->stream) != PC_OK ||
                pc_sync_stream(s->stream) != PC_OK) {
                free(inv_pqs);
                return -1;
            }
            free(inv_pqs);
            *io_gpu_b += pq_b;
        }
        out_t->present       = 1;
        out_t->rows          = rows;
        out_t->cols          = cols;
        out_t->depth         = depth;
        out_t->is_nvfp4      = 1;
        out_t->is_swizzle64b = 1;
        *io_gpu_b           += w_b + s_b;
        return 0;
    }

    q4_set_err(err, err_bytes, "unsupported quantized layout on %s in RC-06 bundle", name);
    return -1;
}

static int q4_rc06_merge_mtp_eh_swz64(Qwen4Session *s, const Q4Rc06Index *idx,
                                      void *pinned_stage, size_t stage_cap, uint64_t *io_gpu_b,
                                      Q4GpuTensor *out_t, char *err, size_t err_bytes) {
    memset(out_t, 0, sizeof(*out_t));
    const Q4Rc06TensorSlot *te = q4_rc06_find(idx, "mtp.fc_embedding.weight");
    const Q4Rc06TensorSlot *th = q4_rc06_find(idx, "mtp.fc_hidden.weight");
    if (!te || !th || te->nbytes != 2048ULL * 2048ULL || th->nbytes != 2048ULL * 2048ULL) {
        q4_set_err(err, err_bytes, "missing or invalid mtp.fc_{embedding,hidden}.weight");
        return -1;
    }
    const size_t w_b = 2048ULL * 4096ULL;
    uint8_t *merged_w = (uint8_t *)malloc(w_b);
    if (!merged_w) return -1;
    /* In SWIZZLE_64B, each 64-row band of [2048, 2048] is 32 x 4096 B = 131072 B,
       and [2048, 4096] is simply [band_emb (131072 B), band_hid (131072 B)]! */
    for (int rt = 0; rt < 32; rt++) {
        memcpy(merged_w + (size_t)rt * 262144u,             te->data + (size_t)rt * 131072u, 131072u);
        memcpy(merged_w + (size_t)rt * 262144u + 131072u,   th->data + (size_t)rt * 131072u, 131072u);
    }

    const Q4Rc06TensorSlot *se_fp8 = q4_rc06_find(idx, "mtp.fc_embedding.weight_scale_inv");
    const Q4Rc06TensorSlot *sh_fp8 = q4_rc06_find(idx, "mtp.fc_hidden.weight_scale_inv");
    if (se_fp8 && sh_fp8) {
        size_t s_b = 2048ULL * 32ULL * sizeof(float);
        float *merged_s = (float *)malloc(s_b);
        if (!merged_s) { free(merged_w); return -1; }
        const float *fe = (const float *)se_fp8->data;
        const float *fh = (const float *)sh_fp8->data;
        for (int r = 0; r < 2048; r++) {
            memcpy(merged_s + r * 32,      fe + r * 16, 16u * sizeof(float));
            memcpy(merged_s + r * 32 + 16, fh + r * 16, 16u * sizeof(float));
        }
        int rc = (pc_alloc(w_b, &out_t->fp8_dev) == PC_OK &&
                  pc_alloc(s_b, &out_t->fp8_scales) == PC_OK &&
                  q4_rc06_dma_upload(s, out_t->fp8_dev, 0, merged_w, w_b, pinned_stage, stage_cap) == 0 &&
                  q4_rc06_dma_upload(s, out_t->fp8_scales, 0, merged_s, s_b, pinned_stage, stage_cap) == 0) ? 0 : -1;
        free(merged_s);
        free(merged_w);
        if (rc != 0) return -1;
        out_t->present       = 1;
        out_t->rows          = 2048;
        out_t->cols          = 4096;
        out_t->depth         = 1;
        out_t->is_fp8        = 1;
        out_t->is_swizzle64b = 1;
        *io_gpu_b           += w_b + s_b;
        return 0;
    }

    const Q4Rc06TensorSlot *se_mx = q4_rc06_find(idx, "mtp.fc_embedding.weight_scale");
    const Q4Rc06TensorSlot *sh_mx = q4_rc06_find(idx, "mtp.fc_hidden.weight_scale");
    if (se_mx && sh_mx) {
        size_t s_b = 2048ULL * 128ULL;
        uint8_t *merged_s = (uint8_t *)malloc(s_b);
        if (!merged_s) { free(merged_w); return -1; }
        for (int r = 0; r < 2048; r++) {
            memcpy(merged_s + r * 128,      se_mx->data + r * 64, 64u);
            memcpy(merged_s + r * 128 + 64, sh_mx->data + r * 64, 64u);
        }
        int rc = (pc_alloc(w_b, &out_t->mxfp8_dev) == PC_OK &&
                  pc_alloc(s_b, &out_t->mxfp8_scales) == PC_OK &&
                  q4_rc06_dma_upload(s, out_t->mxfp8_dev, 0, merged_w, w_b, pinned_stage, stage_cap) == 0 &&
                  q4_rc06_dma_upload(s, out_t->mxfp8_scales, 0, merged_s, s_b, pinned_stage, stage_cap) == 0) ? 0 : -1;
        free(merged_s);
        free(merged_w);
        if (rc != 0) return -1;
        out_t->present       = 1;
        out_t->rows          = 2048;
        out_t->cols          = 4096;
        out_t->depth         = 1;
        out_t->is_mxfp8      = 1;
        out_t->is_swizzle64b = 1;
        *io_gpu_b           += w_b + s_b;
        return 0;
    }
    free(merged_w);
    q4_set_err(err, err_bytes, "missing scales on mtp.fc_{embedding,hidden}");
    return -1;
}

static int q4_rc06_upload_bundle_weights(Qwen4Session *s, const Q4Rc06Index *idx, int n_layers_load,
                                         uint64_t *out_gpu_bytes, char *err, size_t err_bytes) {
    const double t0_ms = q4_now_ms();
    uint64_t gpu_b = 0;
    const char *pfx = q4_rc06_find(idx, "model.language_model.embed_tokens.weight")
                    ? "model.language_model." : "model.";

    /* 1. Upload IQ grid table (tiny, keeps dummy kernel view args valid) */
    size_t grid_u32 = 0;
    const uint32_t *grids = qwen4_type_grid_table(&grid_u32);
    if (pc_alloc(grid_u32 * sizeof(uint32_t), &s->d_grids) != PC_OK ||
        pc_upload(s->d_grids, grids, grid_u32 * sizeof(uint32_t), s->stream) != PC_OK) {
        q4_set_err(err, err_bytes, "failed to upload IQ grids: %s", pc_log());
        return -1;
    }
    gpu_b += grid_u32 * sizeof(uint32_t);

    /* 2. Stage all 1D norms (1 + w on zero-centered RMSNorms, w on ssm_norm), conv1d, dt_bias, and ssm_a = -exp(A_log) */
    size_t max_f32_elems = 41ULL * 65536ULL;
    float *h_arena = (float *)calloc(max_f32_elems, sizeof(float));
    if (!h_arena) {
        q4_set_err(err, err_bytes, "out of host memory for F32 norm arena");
        return -1;
    }
    if (pc_alloc(max_f32_elems * sizeof(float), &s->d_f32_arena) != PC_OK) {
        free(h_arena);
        q4_set_err(err, err_bytes, "failed to allocate GPU F32 norm arena: %s", pc_log());
        return -1;
    }
    size_t cur = 0;
    char nm[256];
    snprintf(nm, sizeof(nm), "%shyper_connection_mixer.hc_norm.weight", pfx);
    if (q4_rc06_decode_1d_f32(idx, nm, 8192, 1.0f, 0, h_arena, &cur, s->d_f32_arena, &s->output_hc_norm, err, err_bytes) != 0) {
        free(h_arena); return -1;
    }
    for (int il = 0; il < n_layers_load; il++) {
        Q4CudaLayer *L = &s->layers[il];
        int is_mtp = (il == 40) ? 1 : 0;
        if (!is_mtp) {
            snprintf(nm, sizeof(nm), "%slayers.%d.attn_hyper_connection.hc_norm.weight", pfx, il);
            if (q4_rc06_decode_1d_f32(idx, nm, 8192, 1.0f, 0, h_arena, &cur, s->d_f32_arena, &L->hc_attn_norm, err, err_bytes) != 0) { free(h_arena); return -1; }
            snprintf(nm, sizeof(nm), "%slayers.%d.mlp_hyper_connection.hc_norm.weight", pfx, il);
            if (q4_rc06_decode_1d_f32(idx, nm, 8192, 1.0f, 0, h_arena, &cur, s->d_f32_arena, &L->hc_ffn_norm, err, err_bytes) != 0) { free(h_arena); return -1; }
            if (L->is_ple) {
                snprintf(nm, sizeof(nm), "%slayers.%d.ple.norm_key.weight", pfx, il);
                if (q4_rc06_decode_1d_f32(idx, nm, 8192, 1.0f, 0, h_arena, &cur, s->d_f32_arena, &L->ple_norm_key, err, err_bytes) != 0) { free(h_arena); return -1; }
                snprintf(nm, sizeof(nm), "%slayers.%d.ple.norm_query.weight", pfx, il);
                if (q4_rc06_decode_1d_f32(idx, nm, 8192, 1.0f, 0, h_arena, &cur, s->d_f32_arena, &L->ple_norm_query, err, err_bytes) != 0) { free(h_arena); return -1; }
                snprintf(nm, sizeof(nm), "%slayers.%d.ple.norm_conv.weight", pfx, il);
                if (q4_rc06_decode_1d_f32(idx, nm, 8192, 1.0f, 0, h_arena, &cur, s->d_f32_arena, &L->ple_norm_conv, err, err_bytes) != 0) { free(h_arena); return -1; }
                snprintf(nm, sizeof(nm), "%slayers.%d.ple.conv1d.weight", pfx, il);
                if (q4_rc06_decode_1d_f32(idx, nm, 8192 * 4, 0.0f, 0, h_arena, &cur, s->d_f32_arena, &L->ple_conv1d, err, err_bytes) != 0) { free(h_arena); return -1; }
            }
            if (L->is_recurrent) {
                snprintf(nm, sizeof(nm), "%slayers.%d.linear_attn.conv1d.weight", pfx, il);
                if (q4_rc06_decode_1d_f32(idx, nm, 8192 * 4, 0.0f, 0, h_arena, &cur, s->d_f32_arena, &L->ssm_conv1d, err, err_bytes) != 0) { free(h_arena); return -1; }
                snprintf(nm, sizeof(nm), "%slayers.%d.linear_attn.A_log", pfx, il);
                if (q4_rc06_decode_1d_f32(idx, nm, 32, 0.0f, 1, h_arena, &cur, s->d_f32_arena, &L->ssm_a, err, err_bytes) != 0) { free(h_arena); return -1; }
                snprintf(nm, sizeof(nm), "%slayers.%d.linear_attn.dt_bias", pfx, il);
                if (q4_rc06_decode_1d_f32(idx, nm, 32, 0.0f, 0, h_arena, &cur, s->d_f32_arena, &L->ssm_dt_bias, err, err_bytes) != 0) { free(h_arena); return -1; }
                snprintf(nm, sizeof(nm), "%slayers.%d.linear_attn.norm.weight", pfx, il);
                if (q4_rc06_decode_1d_f32(idx, nm, 128, 0.0f, 0, h_arena, &cur, s->d_f32_arena, &L->ssm_norm, err, err_bytes) != 0) { free(h_arena); return -1; }
            } else {
                snprintf(nm, sizeof(nm), "%slayers.%d.self_attn.q_norm.weight", pfx, il);
                if (q4_rc06_decode_1d_f32(idx, nm, 256, 1.0f, 0, h_arena, &cur, s->d_f32_arena, &L->attn_q_norm, err, err_bytes) != 0) { free(h_arena); return -1; }
                snprintf(nm, sizeof(nm), "%slayers.%d.self_attn.k_norm.weight", pfx, il);
                if (q4_rc06_decode_1d_f32(idx, nm, 256, 1.0f, 0, h_arena, &cur, s->d_f32_arena, &L->attn_k_norm, err, err_bytes) != 0) { free(h_arena); return -1; }
                snprintf(nm, sizeof(nm), "%slayers.%d.self_attn.indexer.q_layernorm.weight", pfx, il);
                if (q4_rc06_decode_1d_f32(idx, nm, 128, 1.0f, 0, h_arena, &cur, s->d_f32_arena, &L->indexer_q_norm, err, err_bytes) != 0) { free(h_arena); return -1; }
                snprintf(nm, sizeof(nm), "%slayers.%d.self_attn.indexer.k_layernorm.weight", pfx, il);
                if (q4_rc06_decode_1d_f32(idx, nm, 128, 1.0f, 0, h_arena, &cur, s->d_f32_arena, &L->indexer_k_norm, err, err_bytes) != 0) { free(h_arena); return -1; }
            }
        } else {
            if (q4_rc06_decode_1d_f32(idx, "mtp.pre_fc_norm_embedding.weight", 2048, 1.0f, 0, h_arena, &cur, s->d_f32_arena, &L->nextn_enorm, err, err_bytes) != 0 ||
                q4_rc06_decode_1d_f32(idx, "mtp.pre_fc_norm_hidden.weight",    8192, 1.0f, 0, h_arena, &cur, s->d_f32_arena, &L->nextn_hnorm, err, err_bytes) != 0 ||
                q4_rc06_decode_1d_f32(idx, "mtp.hyper_connection_mixer.hc_norm.weight", 8192, 1.0f, 0, h_arena, &cur, s->d_f32_arena, &L->nextn_hc_head_norm, err, err_bytes) != 0 ||
                q4_rc06_decode_1d_f32(idx, "mtp.layers.0.attn_hyper_connection.hc_norm.weight", 8192, 1.0f, 0, h_arena, &cur, s->d_f32_arena, &L->hc_attn_norm, err, err_bytes) != 0 ||
                q4_rc06_decode_1d_f32(idx, "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",  8192, 1.0f, 0, h_arena, &cur, s->d_f32_arena, &L->hc_ffn_norm, err, err_bytes) != 0 ||
                q4_rc06_decode_1d_f32(idx, "mtp.layers.0.self_attn.q_norm.weight", 256, 1.0f, 0, h_arena, &cur, s->d_f32_arena, &L->attn_q_norm, err, err_bytes) != 0 ||
                q4_rc06_decode_1d_f32(idx, "mtp.layers.0.self_attn.k_norm.weight", 256, 1.0f, 0, h_arena, &cur, s->d_f32_arena, &L->attn_k_norm, err, err_bytes) != 0 ||
                q4_rc06_decode_1d_f32(idx, "mtp.layers.0.self_attn.indexer.q_layernorm.weight", 128, 1.0f, 0, h_arena, &cur, s->d_f32_arena, &L->indexer_q_norm, err, err_bytes) != 0 ||
                q4_rc06_decode_1d_f32(idx, "mtp.layers.0.self_attn.indexer.k_layernorm.weight", 128, 1.0f, 0, h_arena, &cur, s->d_f32_arena, &L->indexer_k_norm, err, err_bytes) != 0) {
                free(h_arena);
                return -1;
            }
        }
    }
    s->f32_arena_bytes = cur * sizeof(float);
    if (pc_upload(s->d_f32_arena, h_arena, s->f32_arena_bytes, s->stream) != PC_OK ||
        pc_sync_stream(s->stream) != PC_OK) {
        free(h_arena);
        q4_set_err(err, err_bytes, "failed uploading F32 norm arena: %s", pc_log());
        return -1;
    }
    free(h_arena);
    gpu_b += s->f32_arena_bytes;

    /* 3. Allocate 64 MiB pinned DMA staging buffer for zero-repack H2D streaming */
    const size_t stage_cap = 64ULL << 20;
    void *pinned_stage = NULL;
    if (pc_host_alloc(stage_cap, &pinned_stage) != PC_OK) {
        q4_set_err(err, err_bytes, "failed allocating 64 MiB pinned DMA stage: %s", pc_log());
        return -1;
    }

    /* 4. Upload root sensitivity-ladder BF16 tensors + pre-swizzled 40,960 dvocab head */
    const Q4Rc06TensorSlot *t_lm   = q4_rc06_find(idx, "lm_head.weight");
    snprintf(nm, sizeof(nm), "%shyper_connection_mixer.input_mix_weight_down.weight", pfx);
    const Q4Rc06TensorSlot *t_ohcd = q4_rc06_find(idx, nm);
    snprintf(nm, sizeof(nm), "%shyper_connection_mixer.input_mix_weight_up.weight", pfx);
    const Q4Rc06TensorSlot *t_ohcu = q4_rc06_find(idx, nm);
    if (!t_lm || !t_ohcd || !t_ohcu ||
        q4_rc06_upload_bf16_2d(s, s->gguf.tok_embd.data, 248320, 2048, pinned_stage, stage_cap, &gpu_b, &s->tok_embd) != 0 ||
        q4_rc06_upload_bf16_2d(s, t_lm->data,   248320, 2048, pinned_stage, stage_cap, &gpu_b, &s->output) != 0 ||
        q4_rc06_upload_bf16_2d(s, t_ohcd->data, 256,    8192, pinned_stage, stage_cap, &gpu_b, &s->output_hc_down) != 0 ||
        q4_rc06_upload_bf16_2d(s, t_ohcu->data, 8192,   256,  pinned_stage, stage_cap, &gpu_b, &s->output_hc_up) != 0) {
        pc_host_free(pinned_stage);
        q4_set_err(err, err_bytes, "failed uploading root BF16 embeddings/LM head: %s", pc_log());
        return -1;
    }

    const Q4Rc06TensorSlot *t_dv_ids = q4_rc06_find(idx, "lm_head.dvocab_ids");
    const Q4Rc06TensorSlot *t_dv_w   = q4_rc06_find(idx, "lm_head.dvocab_weight");
    if (t_dv_ids && t_dv_w && t_dv_ids->nbytes == (size_t)Q4_DVOCAB_SIZE * sizeof(uint32_t)) {
        if (q4_rc06_upload_quant_linear(s, idx, "lm_head.dvocab_weight", Q4_DVOCAB_SIZE, 2048, 1,
                                        NULL, 0, pinned_stage, stage_cap, &gpu_b, &s->dvocab_head, err, err_bytes) != 0) {
            pc_host_free(pinned_stage);
            return -1;
        }
        size_t ids_b = (size_t)Q4_DVOCAB_SIZE * sizeof(uint32_t);
        s->h_dvocab_ids = (uint32_t *)malloc(ids_b);
        s->dvocab_rev   = (int32_t *)malloc(248320u * sizeof(int32_t));
        s->in_dvocab    = (uint8_t *)calloc(248320u, 1u);
        if (!s->h_dvocab_ids || !s->dvocab_rev || !s->in_dvocab ||
            pc_alloc(ids_b, &s->d_dvocab_ids) != PC_OK ||
            pc_upload(s->d_dvocab_ids, t_dv_ids->data, ids_b, s->stream) != PC_OK ||
            pc_sync_stream(s->stream) != PC_OK) {
            pc_host_free(pinned_stage);
            q4_set_err(err, err_bytes, "failed uploading lm_head.dvocab_ids");
            return -1;
        }
        gpu_b += ids_b;
        memcpy(s->h_dvocab_ids, t_dv_ids->data, ids_b);
        for (int v = 0; v < 248320; v++) s->dvocab_rev[v] = -1;
        for (int i = 0; i < Q4_DVOCAB_SIZE; i++) {
            uint32_t tid = s->h_dvocab_ids[i];
            if (tid < 248320u) {
                s->dvocab_rev[tid] = i;
                s->in_dvocab[tid]  = 1u;
            }
        }
        s->mtp_dvocab_ready = 3;
        const char *dv_lm_env = getenv("QWEN4_DVOCAB_LMHEAD");
        s->use_dvocab_lm_head = (!dv_lm_env || atoi(dv_lm_env) != 0) ? 1 : 0;
        /* Pin 40,960 dvocab weight buffer in L2 cache (128 MB on Blackwell PRO 6000 / 50 MB on H100) */
        PcBuffer pin_buf = s->dvocab_head.is_nvfp4 ? s->dvocab_head.nvfp4_dev : s->dvocab_head.fp8_dev;
        size_t   pin_sz  = s->dvocab_head.is_nvfp4 ? (size_t)(Q4_DVOCAB_SIZE * 1024ULL) : (size_t)(Q4_DVOCAB_SIZE * 2048ULL);
        if (pin_buf && (size_t)s->dev_info.l2_bytes >= (32ULL << 20)) {
            (void)pc_stream_pin_l2(s->stream, pin_buf, pin_sz, 1.0f);
        }
    }

    /* 5. Allocate merged BF16 [257, 2048] router table across all layers (zero GPU repack kernels!) */
    const size_t rt_layer_b = 257ULL * 2048ULL * sizeof(uint16_t);
    const size_t rt_total_b = (size_t)n_layers_load * rt_layer_b;
    if (pc_alloc(rt_total_b, &s->d_router_bf16) != PC_OK) {
        pc_host_free(pinned_stage);
        q4_set_err(err, err_bytes, "failed allocating merged BF16 router buffer: %s", pc_log());
        return -1;
    }
    s->router_u32_count = (int64_t)(rt_total_b / 4u);
    gpu_b += rt_total_b;

    /* 6. Stream all 40 trunk + 1 MTP layers straight into HBM */
    for (int il = 0; il < n_layers_load; il++) {
        Q4CudaLayer *L = &s->layers[il];
        int is_mtp = (il == 40) ? 1 : 0;
        char lp[160];
        if (!is_mtp) snprintf(lp, sizeof(lp), "%slayers.%d", pfx, il);
        else         snprintf(lp, sizeof(lp), "mtp.layers.0");

        /* HyperConnections (BF16 untouched) */
        const Q4Rc06TensorSlot *ta_dn, *ta_up, *ta_in, *tm_dn, *tm_up, *tm_in;
        snprintf(nm, sizeof(nm), "%s.attn_hyper_connection.input_mix_weight_down.weight", lp); ta_dn = q4_rc06_find(idx, nm);
        snprintf(nm, sizeof(nm), "%s.attn_hyper_connection.input_mix_weight_up.weight",   lp); ta_up = q4_rc06_find(idx, nm);
        snprintf(nm, sizeof(nm), "%s.attn_hyper_connection.block_inject_weight.weight",   lp); ta_in = q4_rc06_find(idx, nm);
        snprintf(nm, sizeof(nm), "%s.mlp_hyper_connection.input_mix_weight_down.weight",  lp); tm_dn = q4_rc06_find(idx, nm);
        snprintf(nm, sizeof(nm), "%s.mlp_hyper_connection.input_mix_weight_up.weight",    lp); tm_up = q4_rc06_find(idx, nm);
        snprintf(nm, sizeof(nm), "%s.mlp_hyper_connection.block_inject_weight.weight",    lp); tm_in = q4_rc06_find(idx, nm);
        if (!ta_dn || !ta_up || !ta_in || !tm_dn || !tm_up || !tm_in ||
            q4_rc06_upload_bf16_2d(s, ta_dn->data, 256,  8192, pinned_stage, stage_cap, &gpu_b, &L->hc_attn_down) != 0 ||
            q4_rc06_upload_bf16_2d(s, ta_up->data, 8192, 256,  pinned_stage, stage_cap, &gpu_b, &L->hc_attn_up) != 0 ||
            q4_rc06_upload_bf16_2d(s, ta_in->data, 4,    8192, pinned_stage, stage_cap, &gpu_b, &L->hc_attn_inject) != 0 ||
            q4_rc06_upload_bf16_2d(s, tm_dn->data, 256,  8192, pinned_stage, stage_cap, &gpu_b, &L->hc_ffn_down) != 0 ||
            q4_rc06_upload_bf16_2d(s, tm_up->data, 8192, 256,  pinned_stage, stage_cap, &gpu_b, &L->hc_ffn_up) != 0 ||
            q4_rc06_upload_bf16_2d(s, tm_in->data, 4,    8192, pinned_stage, stage_cap, &gpu_b, &L->hc_ffn_inject) != 0) {
            pc_host_free(pinned_stage);
            q4_set_err(err, err_bytes, "failed uploading HC BF16 weights on layer %d", il);
            return -1;
        }

        if (L->is_ple) {
            snprintf(nm, sizeof(nm), "%s.ple.key_proj.weight", lp);
            const Q4Rc06TensorSlot *pk = q4_rc06_find(idx, nm);
            snprintf(nm, sizeof(nm), "%s.ple.value_proj.weight", lp);
            const Q4Rc06TensorSlot *pv = q4_rc06_find(idx, nm);
            if (!pk || !pv ||
                q4_rc06_upload_bf16_2d(s, pk->data, 8192, 2048, pinned_stage, stage_cap, &gpu_b, &L->ple_key) != 0 ||
                q4_rc06_upload_bf16_2d(s, pv->data, 2048, 2048, pinned_stage, stage_cap, &gpu_b, &L->ple_value) != 0) {
                pc_host_free(pinned_stage);
                q4_set_err(err, err_bytes, "failed uploading PLE key/value on layer %d", il);
                return -1;
            }
        }

        if (L->is_recurrent) {
            snprintf(nm, sizeof(nm), "%s.linear_attn.in_proj_b.weight", lp);
            const Q4Rc06TensorSlot *tb = q4_rc06_find(idx, nm);
            snprintf(nm, sizeof(nm), "%s.linear_attn.in_proj_a.weight", lp);
            const Q4Rc06TensorSlot *ta = q4_rc06_find(idx, nm);
            if (!tb || !ta ||
                q4_rc06_upload_bf16_2d(s, tb->data, 32, 2048, pinned_stage, stage_cap, &gpu_b, &L->ssm_beta) != 0 ||
                q4_rc06_upload_bf16_2d(s, ta->data, 32, 2048, pinned_stage, stage_cap, &gpu_b, &L->ssm_alpha) != 0) {
                pc_host_free(pinned_stage);
                q4_set_err(err, err_bytes, "failed uploading GDN beta/alpha on layer %d", il);
                return -1;
            }
            snprintf(nm, sizeof(nm), "%s.linear_attn.in_proj_qkv.weight", lp);
            if (q4_rc06_upload_quant_linear(s, idx, nm, 8192, 2048, 1, NULL, 0, pinned_stage, stage_cap, &gpu_b, &L->attn_qkv, err, err_bytes) != 0) { pc_host_free(pinned_stage); return -1; }
            snprintf(nm, sizeof(nm), "%s.linear_attn.in_proj_z.weight", lp);
            if (q4_rc06_upload_quant_linear(s, idx, nm, 4096, 2048, 1, NULL, 0, pinned_stage, stage_cap, &gpu_b, &L->attn_gate, err, err_bytes) != 0) { pc_host_free(pinned_stage); return -1; }
            snprintf(nm, sizeof(nm), "%s.linear_attn.out_proj.weight", lp);
            if (q4_rc06_upload_quant_linear(s, idx, nm, 2048, 4096, 1, NULL, 0, pinned_stage, stage_cap, &gpu_b, &L->ssm_out, err, err_bytes) != 0) { pc_host_free(pinned_stage); return -1; }
        } else {
            snprintf(nm, sizeof(nm), "%s.self_attn.indexer.index_qk_proj.weight", lp);
            const Q4Rc06TensorSlot *tiqk = q4_rc06_find(idx, nm);
            if (!tiqk || tiqk->nbytes != 640ULL * 2048ULL * 2ULL ||
                q4_rc06_upload_bf16_2d(s, tiqk->data,                       512, 2048, pinned_stage, stage_cap, &gpu_b, &L->indexer_q_proj) != 0 ||
                q4_rc06_upload_bf16_2d(s, tiqk->data + 512ULL * 2048ULL * 2, 128, 2048, pinned_stage, stage_cap, &gpu_b, &L->indexer_k_proj) != 0) {
                pc_host_free(pinned_stage);
                q4_set_err(err, err_bytes, "failed uploading indexer_qk_proj on layer %d", il);
                return -1;
            }
            snprintf(nm, sizeof(nm), "%s.self_attn.q_proj.weight", lp);
            if (q4_rc06_upload_quant_linear(s, idx, nm, 8192, 2048, 1, NULL, 0, pinned_stage, stage_cap, &gpu_b, &L->attn_q, err, err_bytes) != 0) { pc_host_free(pinned_stage); return -1; }
            snprintf(nm, sizeof(nm), "%s.self_attn.k_proj.weight", lp);
            if (q4_rc06_upload_quant_linear(s, idx, nm, 512,  2048, 1, NULL, 0, pinned_stage, stage_cap, &gpu_b, &L->attn_k, err, err_bytes) != 0) { pc_host_free(pinned_stage); return -1; }
            snprintf(nm, sizeof(nm), "%s.self_attn.v_proj.weight", lp);
            if (q4_rc06_upload_quant_linear(s, idx, nm, 512,  2048, 1, NULL, 0, pinned_stage, stage_cap, &gpu_b, &L->attn_v, err, err_bytes) != 0) { pc_host_free(pinned_stage); return -1; }
            snprintf(nm, sizeof(nm), "%s.self_attn.o_proj.weight", lp);
            if (q4_rc06_upload_quant_linear(s, idx, nm, 2048, 4096, 1, NULL, 0, pinned_stage, stage_cap, &gpu_b, &L->attn_output, err, err_bytes) != 0) { pc_host_free(pinned_stage); return -1; }
        }

        /* Shared expert FIRST (so Hopper FP8 routed MoE upload can fold it into slice 256!) */
        snprintf(nm, sizeof(nm), "%s.mlp.shared_expert.gate_proj.weight", lp);
        if (q4_rc06_upload_quant_linear(s, idx, nm, 512,  2048, 1, NULL, 0, pinned_stage, stage_cap, &gpu_b, &L->ffn_gate_shexp, err, err_bytes) != 0) { pc_host_free(pinned_stage); return -1; }
        snprintf(nm, sizeof(nm), "%s.mlp.shared_expert.up_proj.weight", lp);
        if (q4_rc06_upload_quant_linear(s, idx, nm, 512,  2048, 1, NULL, 0, pinned_stage, stage_cap, &gpu_b, &L->ffn_up_shexp, err, err_bytes) != 0) { pc_host_free(pinned_stage); return -1; }
        snprintf(nm, sizeof(nm), "%s.mlp.shared_expert.down_proj.weight", lp);
        if (q4_rc06_upload_quant_linear(s, idx, nm, 2048, 512,  1, NULL, 0, pinned_stage, stage_cap, &gpu_b, &L->ffn_down_shexp, err, err_bytes) != 0) { pc_host_free(pinned_stage); return -1; }

        /* Merged [257, 2048] BF16 router + shared_expert_gate */
        snprintf(nm, sizeof(nm), "%s.mlp.gate.weight", lp);
        const Q4Rc06TensorSlot *trt = q4_rc06_find(idx, nm);
        snprintf(nm, sizeof(nm), "%s.mlp.shared_expert_gate.weight", lp);
        const Q4Rc06TensorSlot *tshg = q4_rc06_find(idx, nm);
        if (!trt || !tshg || trt->nbytes != 256ULL * 2048ULL * 2ULL || tshg->nbytes != 2048ULL * 2ULL) {
            pc_host_free(pinned_stage);
            q4_set_err(err, err_bytes, "missing router gate on layer %d", il);
            return -1;
        }
        memcpy(pinned_stage,                         trt->data,  256ULL * 2048ULL * 2ULL);
        memcpy((uint8_t *)pinned_stage + 1048576ULL, tshg->data, 2048ULL * 2ULL);
        uint64_t rt_boff = (uint64_t)il * rt_layer_b;
        if (pc_upload(s->d_router_bf16 + rt_boff, pinned_stage, rt_layer_b, s->stream) != PC_OK ||
            pc_sync_stream(s->stream) != PC_OK) {
            pc_host_free(pinned_stage);
            q4_set_err(err, err_bytes, "failed uploading router gate on layer %d", il);
            return -1;
        }
        L->ffn_gate_inp.present       = 1;
        L->ffn_gate_inp.rows          = 256;
        L->ffn_gate_inp.cols          = 2048;
        L->ffn_gate_inp_shexp.present = 1;
        L->ffn_gate_inp_shexp.rows    = 1;
        L->ffn_gate_inp_shexp.cols    = 2048;
        L->has_merged_router          = 1;
        L->has_q8s_router             = 0;
        L->router_u32_off             = (int64_t)(rt_boff / 4ULL);
        L->router_rows                = 257;

        /* Routed 3D MoE experts ([256, 1024, 2048] & [256, 2048, 512], folding shexp as #256 on Hopper FP8!) */
        const Q4CudaLayer *fold_ptr = idx->is_hopper_fp8 ? L : NULL;
        snprintf(nm, sizeof(nm), "%s.mlp.experts.gate_up_proj", lp);
        if (q4_rc06_upload_quant_linear(s, idx, nm, 1024, 2048, 256, fold_ptr, 0, pinned_stage, stage_cap, &gpu_b, &L->ffn_gate_up_exps, err, err_bytes) != 0) { pc_host_free(pinned_stage); return -1; }
        snprintf(nm, sizeof(nm), "%s.mlp.experts.down_proj", lp);
        if (q4_rc06_upload_quant_linear(s, idx, nm, 2048, 512,  256, fold_ptr, 1, pinned_stage, stage_cap, &gpu_b, &L->ffn_down_exps, err, err_bytes) != 0) { pc_host_free(pinned_stage); return -1; }

        if (is_mtp) {
            const Q4Rc06TensorSlot *mh_dn = q4_rc06_find(idx, "mtp.hyper_connection_mixer.input_mix_weight_down.weight");
            const Q4Rc06TensorSlot *mh_up = q4_rc06_find(idx, "mtp.hyper_connection_mixer.input_mix_weight_up.weight");
            if (!mh_dn || !mh_up ||
                q4_rc06_upload_bf16_2d(s, mh_dn->data, 256,  8192, pinned_stage, stage_cap, &gpu_b, &L->nextn_hc_head_down) != 0 ||
                q4_rc06_upload_bf16_2d(s, mh_up->data, 8192, 256,  pinned_stage, stage_cap, &gpu_b, &L->nextn_hc_head_up) != 0 ||
                q4_rc06_merge_mtp_eh_swz64(s, idx, pinned_stage, stage_cap, &gpu_b, &L->nextn_eh_proj, err, err_bytes) != 0) {
                pc_host_free(pinned_stage);
                return -1;
            }
        }
    }

    pc_host_free(pinned_stage);
    if (idx->is_hopper_fp8) s->sm90_fp8_moe_ready = 1;
    if (idx->is_blackwell_nvfp4) s->sm120_nvfp4_moe_ready = 1;
    if (out_gpu_bytes) *out_gpu_bytes = gpu_b;
    double elapsed_s = (q4_now_ms() - t0_ms) * 1e-3;
    fprintf(stderr,
            "[psionic-qwen4-cuda] RC-06 zero-repack %s Safetensors bundle ready in %.2fs: "
            "%.1f MiB HBM DMA + %.1f GiB zero-copy PLE mmap (0 GPU repack kernels)\n",
            idx->is_blackwell_nvfp4 ? "Blackwell-NVFP4" : "Hopper-FP8",
            elapsed_s, (double)gpu_b / (1024.0 * 1024.0),
            (double)s->gguf.ple_mmap_bytes / (1024.0 * 1024.0 * 1024.0));
    return 0;
}

/* ---- RC-03: 2D Vectorized Batched Multi-Slot Pointer Table & Kernel Dispatch ---- */
/* Layout inside s->d_slot_ptrs (stride = 96 slots = Q4_MAX_BATCH_SLOTS):
     u64[0 * 96 ..  1 * 96 - 1]: ple_conv_hist[j]
     u64[1 * 96 .. 31 * 96 - 1]: gdn_conv_hist[rs][j]   (rs = 0..29)
     u64[31* 96 .. 61 * 96 - 1]: gdn_state[rs][j]       (rs = 0..29)
     u64[61* 96 .. 71 * 96 - 1]: kv_k[as][j]            (as = 0..9)
     u64[71* 96 .. 81 * 96 - 1]: kv_v[as][j]            (as = 0..9)
     u64[81* 96 .. 91 * 96 - 1]: idx_k_raw[as][j]       (as = 0..9)
     u64[91* 96 ..101 * 96 - 1]: idx_k_pool[as][j]      (as = 0..9)
     u64[101*96 ..102 * 96 - 1]: cell_pos3d[j]
     s32 at byte_off 102 * 96 * 8:           past_lens[0..95]
     s32 at byte_off 102 * 96 * 8 + 96 * 4:  dense_flags[0..95] (= 1)
   Total size: 102 * 96 * 8 + 2 * 96 * 4 = 79,104 bytes (< 78 KiB!). */
#define Q4_RC03_STRIDE     Q4_MAX_BATCH_SLOTS
#define Q4_RC03_U64_ROWS   102
#define Q4_RC03_PAST_BOFF  ((uint64_t)(Q4_RC03_U64_ROWS * Q4_RC03_STRIDE) * sizeof(uint64_t))
#define Q4_RC03_DENSE_BOFF (Q4_RC03_PAST_BOFF + (uint64_t)Q4_RC03_STRIDE * sizeof(int32_t))
#define Q4_RC03_TOTAL_B    (Q4_RC03_DENSE_BOFF + (uint64_t)Q4_RC03_STRIDE * sizeof(int32_t))

static int q4_rc03_upload_slot_ptrs(Qwen4Session *s, Qwen4Session **slots, int n_slots) {
    if (!s->d_slot_ptrs || !s->h_slot_ptrs_pinned || n_slots < 1 || n_slots > Q4_RC03_STRIDE) return -1;
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    uint64_t ch_b = (uint64_t)(2 * hp->ssm_group_count * hp->ssm_state_size + hp->ssm_dt_rank * hp->ssm_state_size) * 3ULL * sizeof(float);
    uint64_t st_b = (uint64_t)(hp->ssm_dt_rank * hp->ssm_state_size * hp->ssm_state_size) *
                    (uint64_t)(s->gdn_use_bf16 ? sizeof(uint16_t) : sizeof(float));

    uint64_t *u = (uint64_t *)s->h_slot_ptrs_pinned;
    int32_t  *p = (int32_t *)(s->h_slot_ptrs_pinned + Q4_RC03_PAST_BOFF);
    int32_t  *d = (int32_t *)(s->h_slot_ptrs_pinned + Q4_RC03_DENSE_BOFF);
    for (int j = 0; j < n_slots; j++) {
        const Qwen4Session *sj = slots[j];
        u[0 * Q4_RC03_STRIDE + j] = (uint64_t)sj->d_ple_conv_hist;
        for (int rs = 0; rs < s->n_recr_trunk && rs < 30; rs++) {
            u[(1  + rs) * Q4_RC03_STRIDE + j] = (uint64_t)(sj->d_gdn_conv_hist + (uint64_t)rs * ch_b);
            u[(31 + rs) * Q4_RC03_STRIDE + j] = (uint64_t)(sj->d_gdn_state     + (uint64_t)rs * st_b);
        }
        for (int as = 0; as < s->n_attn_trunk && as < 10; as++) {
            u[(61 + as) * Q4_RC03_STRIDE + j] = (uint64_t)sj->d_kv_k[as];
            u[(71 + as) * Q4_RC03_STRIDE + j] = (uint64_t)sj->d_kv_v[as];
            u[(81 + as) * Q4_RC03_STRIDE + j] = (uint64_t)sj->d_idx_k_raw[as];
            u[(91 + as) * Q4_RC03_STRIDE + j] = (uint64_t)sj->d_idx_k_pool[as];
        }
        u[101 * Q4_RC03_STRIDE + j] = (uint64_t)sj->d_cell_pos3d;
        p[j] = (int32_t)sj->pos;
        d[j] = 1;
    }
    return (pc_upload(s->d_slot_ptrs, s->h_slot_ptrs_pinned, Q4_RC03_TOTAL_B, s->stream) == PC_OK) ? 0 : -1;
}

static int q4_rc03_can_batch_slots(const Qwen4Session *s, Qwen4Session **slots, int n_slots, uint64_t any_sparse) {
    static int batch_on = -1;
    if (batch_on < 0) {
        const char *ev = getenv("QWEN4_RC03_BATCHED");
        batch_on = (!ev || atoi(ev) != 0) ? 1 : 0;
    }
    if (!batch_on || !s->d_slot_ptrs || any_sparse != 0 || !s->gdn_use_bf16) return 0;
    if (s->gguf.hp.ssm_state_size != 128 || s->gguf.hp.ssm_dt_rank != 32 || s->gguf.hp.ssm_group_count != 16) return 0;
    if (s->gguf.hp.n_head != 16 || s->gguf.hp.n_head_kv != 2 || s->gguf.hp.key_length != 256) return 0;
    int km0 = slots[0]->kv_mode;
    for (int j = 0; j < n_slots; j++) {
        if (!slots[j]->gdn_use_bf16 || slots[j]->kv_mode != km0) return 0;
    }
    return 1;
}

static int q4_rc03_ple_conv_slots_off(Qwen4Session *s, const Q4CudaLayer *L, int slot_off, int n_slots,
                                      PcBuffer d_res_in, uint64_t res_in_boff,
                                      PcBuffer d_res_out, uint64_t res_out_boff) {
    int64_t hc_dim = s->gguf.hp.hc_dim;
    int64_t tiles  = (hc_dim + 127) >> 7;
    uint64_t hc_boff = (uint64_t)slot_off * (uint64_t)hc_dim * sizeof(float);
    uint64_t pt_boff = (uint64_t)slot_off * sizeof(uint64_t);
    PcArg ab[9] = {
        a_int(n_slots), a_int(hc_dim),
        a_view(s->d_ple_conv_in, hc_boff, (int64_t)n_slots * hc_dim),
        a_view(L->ple_conv1d,    0,       hc_dim * 4),
        a_view(s->d_slot_ptrs,   pt_boff, n_slots),
        a_view(0,                0,       0),
        a_view(d_res_in,         res_in_boff,  (int64_t)n_slots * hc_dim),
        a_view(s->d_ple_gated,   hc_boff,      (int64_t)n_slots * hc_dim),
        a_view(d_res_out,        res_out_boff, (int64_t)n_slots * hc_dim)
    };
    return q4_call(s, Q4K_PLE_CONV_BATCHED, (int64_t)n_slots * tiles, 9, ab);
}

static int q4_rc03_ple_conv_slots(Qwen4Session *s, const Q4CudaLayer *L, int n_slots,
                                  PcBuffer d_res_in, PcBuffer d_res_out) {
    return q4_rc03_ple_conv_slots_off(s, L, 0, n_slots, d_res_in, 0, d_res_out, 0);
}

static int q4_rc03_gdn_slots_off(Qwen4Session *s, const Q4CudaLayer *L, int slot_off, int n_slots,
                                 int64_t qkv_stride, int64_t conv_dim, int64_t ba_stride,
                                 int64_t alpha_off, int ba_merged) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int rs = L->recr_slot;
    int64_t n_kh = hp->ssm_group_count;
    int64_t n_vh = hp->ssm_dt_rank;
    int64_t n_kh_arg = s->gdn_kv_grouped ? -n_kh : n_kh;
    uint64_t ch_ptrs_boff = (uint64_t)((1  + rs) * Q4_RC03_STRIDE + slot_off) * sizeof(uint64_t);
    uint64_t st_ptrs_boff = (uint64_t)((31 + rs) * Q4_RC03_STRIDE + slot_off) * sizeof(uint64_t);
    uint64_t qkv_boff     = (uint64_t)slot_off * (uint64_t)qkv_stride * sizeof(float);
    uint64_t conv_boff    = (uint64_t)slot_off * (uint64_t)conv_dim * sizeof(float);
    uint64_t ba_boff      = (uint64_t)slot_off * (uint64_t)ba_stride * sizeof(float);
    uint64_t al_boff      = (uint64_t)slot_off * (uint64_t)n_vh * sizeof(float);
    uint64_t ho_boff      = (uint64_t)slot_off * (uint64_t)(n_vh * 128LL) * sizeof(float);

    PcArg acl[8] = {
        a_int(n_slots), a_int(qkv_stride), a_f32(hp->rms_eps),
        a_view(s->d_qkv_buf,   qkv_boff,     (int64_t)n_slots * qkv_stride),
        a_view(L->ssm_conv1d,  0,            conv_dim * 4),
        a_view(s->d_slot_ptrs, ch_ptrs_boff, n_slots),
        a_view(0,              0,            0),
        a_view(s->d_conv_out,  conv_boff,    (int64_t)n_slots * conv_dim)
    };
    if (q4_call(s, Q4K_GDN_CONV_L2_BATCHED, (int64_t)n_slots * 64LL, 8, acl)) return 1;

    PcArg ast[17] = {
        a_int(n_slots), a_int(n_kh_arg), a_int(n_vh),
        a_int(conv_dim), a_int(ba_stride), a_int(alpha_off),
        a_int(ba_merged ? 0 : 1), a_int(s->gdn_use_bf16 ? 1 : 0),
        a_view(s->d_conv_out,   conv_boff,    (int64_t)n_slots * conv_dim),
        a_view(s->d_ba_buf,     ba_boff,      (int64_t)n_slots * ba_stride),
        a_view(s->d_alpha_buf,  al_boff,      (int64_t)n_slots * n_vh),
        a_view(L->ssm_a,        0,            n_vh),
        a_view(L->ssm_dt_bias,  0,            n_vh),
        a_view(s->d_slot_ptrs,  st_ptrs_boff, n_slots),
        a_view(0,               0,            0),
        a_view(0,               0,            0),
        a_view(s->d_gdn_raw_ho, ho_boff,      (int64_t)n_slots * n_vh * 128LL)
    };
    return q4_call(s, Q4K_GDN_STEP_BATCHED_BF16, (int64_t)n_slots * n_vh * 8LL, 17, ast);
}

static int q4_rc03_gdn_slots(Qwen4Session *s, const Q4CudaLayer *L, int n_slots,
                             int64_t qkv_stride, int64_t conv_dim, int64_t ba_stride,
                             int64_t alpha_off, int ba_merged) {
    return q4_rc03_gdn_slots_off(s, L, 0, n_slots, qkv_stride, conv_dim, ba_stride, alpha_off, ba_merged);
}

static int q4_rc03_qsa_slots_off(Qwen4Session *s, const Q4CudaLayer *L, Qwen4Session **slots,
                                 int slot_off, int n_slots,
                                 int64_t q_stride, int64_t k_stride, int64_t k_off,
                                 int64_t v_stride, int64_t v_off, PcBuffer k_src, PcBuffer v_src) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int as = L->attn_slot;
    int64_t n_head    = hp->n_head;
    int64_t n_head_kv = hp->n_head_kv;
    int64_t hd        = hp->key_length;
    int64_t idx_dim   = hp->indexer_key_length;
    int kv_mode       = slots[slot_off]->kv_mode;
    const int n_splits = Q4_ATTN_SPLITS;

    uint64_t k_ptrs_boff  = (uint64_t)((61 + as) * Q4_RC03_STRIDE + slot_off) * sizeof(uint64_t);
    uint64_t v_ptrs_boff  = (uint64_t)((71 + as) * Q4_RC03_STRIDE + slot_off) * sizeof(uint64_t);
    uint64_t ir_ptrs_boff = (uint64_t)((81 + as) * Q4_RC03_STRIDE + slot_off) * sizeof(uint64_t);
    uint64_t ip_ptrs_boff = (uint64_t)((91 + as) * Q4_RC03_STRIDE + slot_off) * sizeof(uint64_t);
    uint64_t cp_ptrs_boff = (uint64_t)(101 * Q4_RC03_STRIDE + slot_off) * sizeof(uint64_t);
    uint64_t past_boff    = Q4_RC03_PAST_BOFF  + (uint64_t)slot_off * sizeof(int32_t);
    uint64_t dense_boff   = Q4_RC03_DENSE_BOFF + (uint64_t)slot_off * sizeof(int32_t);
    uint64_t pos_boff     = (uint64_t)slot_off * 4ULL * sizeof(int32_t);
    uint64_t qin_boff     = (uint64_t)slot_off * (uint64_t)q_stride * sizeof(float);
    uint64_t kin_boff     = (uint64_t)slot_off * (uint64_t)k_stride * sizeof(float);
    uint64_t vin_boff     = (uint64_t)slot_off * (uint64_t)v_stride * sizeof(float);
    uint64_t q_boff       = (uint64_t)slot_off * (uint64_t)(n_head * hd) * sizeof(float);
    uint64_t ik_boff      = (uint64_t)slot_off * (uint64_t)idx_dim * sizeof(float);
    uint64_t sel_boff     = (uint64_t)slot_off * (uint64_t)s->sel_stride * sizeof(int32_t);
    uint64_t scnt_boff    = (uint64_t)slot_off * sizeof(int32_t);
    uint64_t skm_boff     = (uint64_t)slot_off * (uint64_t)(n_head * n_splits) * sizeof(float);
    uint64_t sko_boff     = (uint64_t)slot_off * (uint64_t)(n_head * n_splits * hd) * sizeof(float);

    PcArg ap28[28] = {
        a_int(n_slots), a_int(n_head), a_int(n_head_kv), a_int(hd),
        a_int(hp->rope_dim), a_int(hp->rope_sections[1]), a_int(hp->rope_sections[2]),
        a_f32(hp->rope_freq_base), a_f32(hp->rms_eps),
        a_int(q_stride), a_int(k_stride), a_int(k_off), a_int(v_stride), a_int(v_off), a_int(kv_mode),
        a_view(s->d_qkv_buf,   qin_boff,    (int64_t)n_slots * q_stride),
        a_view(k_src,          kin_boff,    (int64_t)n_slots * k_stride),
        a_view(v_src,          vin_boff,    (int64_t)n_slots * v_stride),
        a_view(L->attn_q_norm, 0,           hd),
        a_view(L->attn_k_norm, 0,           hd),
        a_view(s->d_slot_ptrs, past_boff,   n_slots),
        a_view(s->d_pos3d,     pos_boff,    (int64_t)n_slots * 4LL),
        a_view(s->d_attn_q,    q_boff,      (int64_t)n_slots * n_head * hd),
        a_view(s->d_attn_gate, q_boff,      (int64_t)n_slots * n_head * hd),
        a_view(s->d_slot_ptrs, k_ptrs_boff, n_slots),
        a_view(s->d_slot_ptrs, v_ptrs_boff, n_slots),
        a_view(0,              0,           0),
        a_view(0,              0,           0)
    };
    if (q4_call(s, Q4K_ATTN_PREP_QKV_BATCHED, (int64_t)n_slots * (n_head + n_head_kv), 28, ap28)) return 1;

    if (L->indexer_k_proj.present) {
        int write_pos = (as == 0) ? 1 : 0;
        PcArg ai18[18] = {
            a_int(n_slots), a_int(idx_dim), a_int(hp->rope_dim),
            a_int(hp->rope_sections[1]), a_int(hp->rope_sections[2]),
            a_f32(hp->rope_freq_base), a_f32(hp->rms_eps), a_int(write_pos),
            a_view(s->d_idx_k_raw_in, ik_boff,      (int64_t)n_slots * idx_dim),
            a_view(L->indexer_k_norm, 0,            idx_dim),
            a_view(s->d_slot_ptrs,    past_boff,    n_slots),
            a_view(s->d_pos3d,        pos_boff,     (int64_t)n_slots * 4LL),
            a_view(s->d_slot_ptrs,    ir_ptrs_boff, n_slots),
            a_view(s->d_slot_ptrs,    cp_ptrs_boff, n_slots),
            a_view(s->d_slot_ptrs,    ip_ptrs_boff, n_slots),
            a_view(0,                 0,            0),
            a_view(0,                 0,            0),
            a_view(0,                 0,            0)
        };
        if (q4_call(s, Q4K_QSA_STORE_POOL_BATCHED, n_slots, 18, ai18)) return 1;
    }

    PcArg ad19[19] = {
        a_int(n_slots), a_int(n_head), a_int(n_head_kv), a_int(hd),
        a_int(n_splits), a_int(s->sel_stride), a_int(kv_mode),
        a_view(s->d_attn_q,      q_boff,      (int64_t)n_slots * n_head * hd),
        a_view(s->d_slot_ptrs,   k_ptrs_boff, n_slots),
        a_view(s->d_slot_ptrs,   v_ptrs_boff, n_slots),
        a_view(0,                0,           0),
        a_view(0,                0,           0),
        a_view(s->d_slot_ptrs,   past_boff,   n_slots),
        a_view(s->d_slot_ptrs,   dense_boff,  n_slots),
        a_view(s->d_sel_indices, sel_boff,    (int64_t)n_slots * s->sel_stride),
        a_view(s->d_sel_counts,  scnt_boff,   n_slots),
        a_view(s->d_sk_max,      skm_boff,    (int64_t)n_slots * n_head * n_splits),
        a_view(s->d_sk_sum,      skm_boff,    (int64_t)n_slots * n_head * n_splits),
        a_view(s->d_sk_out,      sko_boff,    (int64_t)n_slots * n_head * n_splits * hd)
    };
    if (q4_call(s, Q4K_QSA_PAGED_DECODE_BATCHED, (int64_t)n_slots * n_head_kv * n_splits, 19, ad19)) return 1;

    PcArg ared[11] = {
        a_int(hd), a_int(n_splits), a_int(kv_mode), a_int(0),
        a_view(s->d_sk_max,    skm_boff, (int64_t)n_slots * n_head * n_splits),
        a_view(s->d_sk_sum,    skm_boff, (int64_t)n_slots * n_head * n_splits),
        a_view(s->d_sk_out,    sko_boff, (int64_t)n_slots * n_head * n_splits * hd),
        a_view(s->d_attn_gate, q_boff,   (int64_t)n_slots * n_head * hd),
        a_view(s->d_attn_cur,  q_boff,   (int64_t)n_slots * n_head * hd),
        a_view(s->d_x_q8_qs,   0,        8),
        a_view(s->d_x_q8_dm,   0,        1)
    };
    return q4_call(s, Q4K_ATTN_SK_REDUCE, (int64_t)n_slots * n_head, 11, ared);
}

static int q4_rc03_qsa_slots(Qwen4Session *s, const Q4CudaLayer *L, Qwen4Session **slots, int n_slots,
                             int64_t q_stride, int64_t k_stride, int64_t k_off,
                             int64_t v_stride, int64_t v_off, PcBuffer k_src, PcBuffer v_src) {
    return q4_rc03_qsa_slots_off(s, L, slots, 0, n_slots, q_stride, k_stride, k_off, v_stride, v_off, k_src, v_src);
}

/* ---- RC-05: GPU-Resident Philox-4x32-10 Gumbel-Max Rejection Sampler ---- */
static int q4_rc05_gpu_reject_sample(Qwen4Session *s, int K, int V, float inv_temp,
                                     const int32_t *draft_toks, int has_sel_dist,
                                     const int32_t *dist_ids, const float *dist_probs,
                                     uint64_t *rng_state, int32_t *out_accepted, int32_t *out_bonus) {
    if (!s->d_rej_bmax || !s->d_rej_out || K < 1 || K > Q4_MAX_DRAFT) return -1;
    const int n_rows   = K + 1;
    const int n_blocks = 32; /* q4_spec_reject_s1: row = item >> 5, blk = item & 31 */
    const int has_d    = (has_sel_dist && dist_ids && dist_probs) ? 1 : 0;

    uint64_t seed = rng_state ? *rng_state : 0x9e3779b97f4a7c15ULL;
    if (rng_state) (void)q4_rng_u01(rng_state);
    uint64_t step_ctr = ++s->philox_step_counter;

    if (pc_upload(s->d_rej_draft, draft_toks, (size_t)K * sizeof(int32_t), s->stream) != PC_OK) return -1;
    if (has_d) {
        if (pc_upload(s->d_rej_dist_ids,   dist_ids,   (size_t)(K * 16) * sizeof(int32_t), s->stream) != PC_OK ||
            pc_upload(s->d_rej_dist_probs, dist_probs, (size_t)(K * 16) * sizeof(float),   s->stream) != PC_OK) return -1;
    }

    int64_t lg_cap = (int64_t)Q4_VERIFY_SLOTS * (int64_t)V;
    PcArg a1_15[15] = {
        a_int(n_rows), a_int(V), a_f32(inv_temp),
        a_int((int64_t)(uint32_t)(seed & 0xffffffffu)),
        a_int((int64_t)(uint32_t)(seed >> 32)),
        a_int((int64_t)(uint32_t)(step_ctr & 0xffffffffu)),
        a_int(has_d),
        a_view(s->d_logits,       0, lg_cap),
        a_view(s->d_rej_draft,    0, K),
        a_view(s->d_rej_dist_ids, 0, has_d ? (K * 16) : 1),
        a_view(s->d_rej_bmax,     0, (int64_t)n_rows * n_blocks),
        a_view(s->d_rej_bsum,     0, (int64_t)n_rows * n_blocks),
        a_view(s->d_rej_bgval,    0, (int64_t)n_rows * n_blocks),
        a_view(s->d_rej_bgid,     0, (int64_t)n_rows * n_blocks),
        a_view(s->d_rej_cand,     0, 256)
    };
    if (q4_call(s, Q4K_SPEC_REJECT_S1, (int64_t)n_rows * n_blocks, 15, a1_15)) return -1;

    PcArg a2_16[16] = {
        a_int(K), a_int(V), a_f32(inv_temp),
        a_int((int64_t)(uint32_t)(seed & 0xffffffffu)),
        a_int((int64_t)(uint32_t)(seed >> 32)),
        a_int((int64_t)(uint32_t)(step_ctr & 0xffffffffu)),
        a_int(has_d),
        a_view(s->d_rej_draft,      0, K),
        a_view(s->d_rej_dist_ids,   0, has_d ? (K * 16) : 1),
        a_view(s->d_rej_dist_probs, 0, has_d ? (K * 16) : 1),
        a_view(s->d_rej_bmax,       0, (int64_t)n_rows * n_blocks),
        a_view(s->d_rej_bsum,       0, (int64_t)n_rows * n_blocks),
        a_view(s->d_rej_bgval,      0, (int64_t)n_rows * n_blocks),
        a_view(s->d_rej_bgid,       0, (int64_t)n_rows * n_blocks),
        a_view(s->d_rej_cand,       0, 256),
        a_view(s->d_rej_out,        0, 4)
    };
    if (q4_call(s, Q4K_SPEC_REJECT_S2, 1, 16, a2_16)) return -1;

    int32_t rej_res[4] = {0};
    if (pc_download(rej_res, s->d_rej_out, sizeof(rej_res), s->stream) != PC_OK ||
        pc_sync_stream(s->stream) != PC_OK) return -1;
    if (rej_res[2] != 0 || rej_res[0] < 0 || rej_res[0] > K || rej_res[1] < 0 || rej_res[1] >= V) return -1;
    *out_accepted = rej_res[0];
    *out_bonus    = rej_res[1];
    return 0;
}

#endif /* PSIONIC_QWEN4_CUDA_RC06_H */

#ifdef PSIONIC_QWEN4_CUDA_RC06_TBO
#undef PSIONIC_QWEN4_CUDA_RC06_TBO

static inline void q4_tbo_clear_x_cache(Qwen4Session *s) {
    s->x_q8_ready_buf    = 0;
    s->x_bf16_ready_buf  = 0;
    s->x_fp8_ready_buf   = 0;
    s->x_nvfp4_ready_buf = 0;
    s->x_mxfp8_ready_buf = 0;
}

/* Helper: launches Half-batch [slot_off .. slot_off + nb - 1] QKV/BA projections onto s->active_stream */
static int q4_tbo_attn_proj(Qwen4Session *s, const Q4CudaLayer *L, int slot_off, int nb, PcBuffer d_x_in) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    if (L->is_recurrent) {
        int64_t n_kh = hp->ssm_group_count, n_vh = hp->ssm_dt_rank, hd = hp->ssm_state_size;
        int64_t conv_dim = 2 * n_kh * hd + n_vh * hd, val_dim = n_vh * hd;
        int qkv_m = L->attn_qkv_gate.present, ba_m = L->ssm_beta_alpha.present;
        int64_t qkv_st = qkv_m ? (conv_dim + val_dim) : conv_dim;
        int64_t ba_st  = ba_m  ? (2 * n_vh) : n_vh;
        uint64_t q_boff  = (uint64_t)slot_off * (uint64_t)qkv_st * sizeof(float);
        uint64_t z_boff  = (uint64_t)slot_off * (uint64_t)val_dim * sizeof(float);
        uint64_t ba_boff = (uint64_t)slot_off * (uint64_t)ba_st * sizeof(float);
        uint64_t al_boff = (uint64_t)slot_off * (uint64_t)n_vh * sizeof(float);
        if (qkv_m) {
            if (q4_launch_mm(s, &L->attn_qkv_gate, d_x_in, 0, s->d_qkv_buf, q_boff, nb, 1.0f, 0)) return 1;
        } else {
            if (q4_launch_mm(s, &L->attn_qkv,  d_x_in, 0, s->d_qkv_buf, q_boff, nb, 1.0f, 0)) return 1;
            if (q4_launch_mm(s, &L->attn_gate, d_x_in, 0, s->d_z_buf,   z_boff, nb, 1.0f, 0)) return 1;
        }
        if (ba_m) {
            if (q4_launch_mm(s, &L->ssm_beta_alpha, d_x_in, 0, s->d_ba_buf, ba_boff, nb, 1.0f, 0)) return 1;
        } else {
            if (q4_launch_mm(s, &L->ssm_beta,  d_x_in, 0, s->d_ba_buf,    ba_boff, nb, 1.0f, 0)) return 1;
            if (q4_launch_mm(s, &L->ssm_alpha, d_x_in, 0, s->d_alpha_buf, al_boff, nb, 1.0f, 0)) return 1;
        }
    } else {
        int64_t q_gate_dim = hp->n_head * 2 * hp->key_length;
        int64_t kv_dim     = hp->n_head_kv * hp->key_length;
        int64_t idx_dim    = hp->indexer_key_length;
        int qkv_m = L->attn_qkv.present;
        int64_t q_st = qkv_m ? (q_gate_dim + 2 * kv_dim) : q_gate_dim;
        if (qkv_m) {
            if (q4_launch_mm(s, &L->attn_qkv, d_x_in, 0, s->d_qkv_buf, (uint64_t)slot_off * (uint64_t)q_st * 4ULL, nb, 1.0f, 0)) return 1;
        } else {
            if (q4_launch_mm(s, &L->attn_q, d_x_in, 0, s->d_qkv_buf,   (uint64_t)slot_off * (uint64_t)q_gate_dim * 4ULL, nb, 1.0f, 0)) return 1;
            if (q4_launch_mm(s, &L->attn_k, d_x_in, 0, s->d_attn_k_in, (uint64_t)slot_off * (uint64_t)kv_dim * 4ULL,     nb, 1.0f, 0)) return 1;
            if (q4_launch_mm(s, &L->attn_v, d_x_in, 0, s->d_attn_v_in, (uint64_t)slot_off * (uint64_t)kv_dim * 4ULL,     nb, 1.0f, 0)) return 1;
        }
        if (L->indexer_k_proj.present) {
            if (q4_launch_mm(s, &L->indexer_k_proj, d_x_in, 0, s->d_idx_k_raw_in, (uint64_t)slot_off * (uint64_t)idx_dim * 4ULL, nb, 1.0f, 0)) return 1;
        }
    }
    return 0;
}

/* Helper: launches ONLY the memory-bound GDN/QSA state/KV scan on s->stream (zero d_x_fp8/nvfp4 or d_moe_* writes!) */
static int q4_tbo_attn_scan(Qwen4Session *s, const Q4CudaLayer *L, Qwen4Session **slots, int slot_off, int nb) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    if (L->is_recurrent) {
        int64_t n_kh = hp->ssm_group_count, n_vh = hp->ssm_dt_rank, hd = hp->ssm_state_size;
        int64_t conv_dim = 2 * n_kh * hd + n_vh * hd, val_dim = n_vh * hd;
        int qkv_m = L->attn_qkv_gate.present, ba_m = L->ssm_beta_alpha.present;
        int64_t qkv_st = qkv_m ? (conv_dim + val_dim) : conv_dim;
        int64_t ba_st  = ba_m  ? (2 * n_vh) : n_vh;
        int64_t al_off = ba_m  ? n_vh : 0;
        if (q4_rc03_gdn_slots_off(s, L, slot_off, nb, qkv_st, conv_dim, ba_st, al_off, ba_m)) return 1;
        int64_t total_heads = (int64_t)nb * n_vh;
        PcBuffer z_buf   = qkv_m ? s->d_qkv_buf : s->d_z_buf;
        int64_t z_stride = qkv_m ? (conv_dim + val_dim) : val_dim;
        int64_t z_off    = qkv_m ? conv_dim : 0;
        uint64_t ho_boff = (uint64_t)slot_off * (uint64_t)val_dim * sizeof(float);
        uint64_t z_boff  = (uint64_t)slot_off * (uint64_t)z_stride * sizeof(float);
        PcArg anorm[12] = {
            a_int(total_heads), a_int(z_stride), a_int(z_off), a_int(val_dim),
            a_int(0), a_f32(hp->rms_eps),
            a_view(s->d_gdn_raw_ho, ho_boff, (int64_t)nb * val_dim),
            a_view(z_buf,           z_boff,  (int64_t)nb * z_stride),
            a_view(L->ssm_norm,     0,       hd),
            a_view(s->d_gdn_out,    ho_boff, (int64_t)nb * val_dim),
            a_view(s->d_grids,      0,       8),
            a_view(s->d_grids,      0,       1)
        };
        return q4_call(s, Q4K_GDN_RMSNORM_GATE_Q8, (total_heads + 3) / 4, 12, anorm);
    } else {
        int64_t q_gate_dim = hp->n_head * 2 * hp->key_length;
        int64_t kv_dim     = hp->n_head_kv * hp->key_length;
        int qkv_m = L->attn_qkv.present;
        int64_t q_st = qkv_m ? (q_gate_dim + 2 * kv_dim) : q_gate_dim;
        int64_t k_st = qkv_m ? q_st : kv_dim;
        int64_t k_of = qkv_m ? q_gate_dim : 0;
        int64_t v_st = qkv_m ? q_st : kv_dim;
        int64_t v_of = qkv_m ? (q_gate_dim + kv_dim) : 0;
        PcBuffer k_src = qkv_m ? s->d_qkv_buf : s->d_attn_k_in;
        PcBuffer v_src = qkv_m ? s->d_qkv_buf : s->d_attn_v_in;
        return q4_rc03_qsa_slots_off(s, L, slots, slot_off, nb, q_st, k_st, k_of, v_st, v_of, k_src, v_src);
    }
}

static int q4_tbo_attn_out(Qwen4Session *s, const Q4CudaLayer *L, int slot_off, int nb, PcBuffer d_out) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    if (L->is_recurrent) {
        int64_t val_dim = hp->ssm_dt_rank * hp->ssm_state_size;
        return q4_launch_mm(s, &L->ssm_out, s->d_gdn_out, (uint64_t)slot_off * (uint64_t)val_dim * 4ULL, d_out, 0, nb, 1.0f, 0);
    } else {
        int64_t q_dim = hp->n_head * hp->key_length;
        return q4_launch_mm(s, &L->attn_output, s->d_attn_cur, (uint64_t)slot_off * (uint64_t)q_dim * 4ULL, d_out, 0, nb, 1.0f, 0);
    }
}

/* RC-11: Dual-Stream Ping-Pong Two-Batch Overlap (TBO) for B >= 32 multi-slot decode.
   Splits B slots into Micro-Batch A [0..b0-1] and Micro-Batch B [b0..B-1], overlapping
   memory-bound GDN/QSA state/KV scans on s->stream with Tensor-Core Grouped-MoE on s->tbo_stream_b
   via GPU-side cuEventRecord / cuStreamWaitEvent (zero host syncs, CUDA-Graph-capturable). */
static int q4_emit_step_slots_tbo(Qwen4Session *s, Qwen4Session **slots, int n_slots) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int64_t n_embd = hp->n_embd, hc = hp->hc_count, hc_dim = hp->hc_dim, vocab = hp->n_vocab;
    const int b0 = n_slots / 2;
    const int b1 = n_slots - b0;
    const uint64_t b0_hc_boff = (uint64_t)b0 * (uint64_t)hc_dim * sizeof(float);

    s->pend_moe_comb.active = 0;
    s->ring_hc_written      = 0;
    q4_tbo_clear_x_cache(s);
    s->cur_gate_ctrl        = s->d_always_one;
    s->trunk_has_tree       = 0;
    s->capture_debug_qsa    = 0;
    s->active_stream        = s->stream;

    int64_t emb_items = (int64_t)n_slots * (n_embd / 8);
    PcArg aemb[13] = {
        a_int(n_slots), a_int((int64_t)s->tok_embd.qtype), a_int(n_embd), a_int(hc),
        a_int(s->tok_embd.row_bytes), a_int(0),
        a_view(s->d_tok_ids, 0, n_slots),
        a_view(s->d_has_mask, 0, n_slots),
        a_view(s->d_overrides, 0, (int64_t)n_slots * n_embd),
        a_view(s->tok_embd.dev, 0, s->tok_embd.u16_count),
        a_view(s->d_grids, 0, QWEN4_GRID_TOTAL_U32),
        a_view(s->d_inp_embd, 0, (int64_t)n_slots * n_embd),
        a_view(s->d_res_a, 0, (int64_t)n_slots * hc_dim)
    };
    if (q4_call(s, Q4K_EMBED_HC_INIT, emb_items, 13, aemb)) return -1;
    if (hp->n_ple > 0 && hp->ple_layer >= 0 && s->ple_table_gpu.present && s->ple_table_gpu.dev) {
        if (q4_emit_gpu_ple_gather(s, n_slots)) return -1;
    }

    PcBuffer res_a_cur = s->d_res_a,               res_a_alt = s->d_res_b;
    PcBuffer res_b_cur = s->d_res_a + b0_hc_boff,  res_b_alt = s->d_res_b + b0_hc_boff;
    int has_pend_b_moe = 0;
    const Q4CudaLayer *L_prev_b = NULL;
    int il_prev_b = -1;

    for (int il = 0; il < (int)hp->n_layer; il++) {
        const Q4CudaLayer *L = &s->layers[il];
        int next_is_ple = (il + 1 < (int)hp->n_layer && s->layers[il + 1].is_ple) ? 1 : 0;
        if (L->is_ple) {
            /* Before PLE, res_a_cur and res_b_cur must reside in the same contiguous buffer */
            if (res_b_cur != res_a_cur + b0_hc_boff) {
                PcArg acp[5] = { a_int((int64_t)b1 * hc_dim), a_int(0), a_int(0),
                                 a_view(res_b_cur, 0, (int64_t)b1 * hc_dim),
                                 a_view(res_a_cur + b0_hc_boff, 0, (int64_t)b1 * hc_dim) };
                if (q4_call(s, Q4K_COPY_F32, (int64_t)b1 * hc_dim, 5, acp)) return -1;
            }
            PcBuffer full_in  = res_a_cur;
            PcBuffer full_out = (res_a_cur == s->d_res_a) ? s->d_res_b : s->d_res_a;
            if (q4_run_ple_slots(s, L, slots, n_slots, full_in, full_out)) return -1;
            res_a_cur = full_out;               res_a_alt = full_in;
            res_b_cur = full_out + b0_hc_boff;  res_b_alt = full_in + b0_hc_boff;
        }

        /* 1. Half A: HC-attn + QKV proj on s->stream */
        if (q4_run_hc_sublayer(s, b0, 0, 0, 0, &res_a_cur, &res_a_alt,
                               L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_down, &L->hc_attn_inject,
                               &L->hc_attn_up, 1, s->d_cur, s->d_hc_inject)) return -1;
        if (q4_tbo_attn_proj(s, L, 0, b0, s->d_cur)) return -1;

        /* 2. Overlap Half A's memory-bound GDN/QSA scan (s->stream) with prev-layer Half B's MoE (tbo_stream_b)! */
        if (has_pend_b_moe) {
            if (pc_record(s->tbo_ev_a, s->stream) != PC_OK ||
                pc_wait(s->tbo_stream_b, s->tbo_ev_a) != PC_OK) return -1;
            s->active_stream = s->tbo_stream_b;
            q4_tbo_clear_x_cache(s);
            if (q4_run_moe_layer_hc(s, NULL, L_prev_b, il_prev_b, b1, 0, 0,
                                    s->d_mtp_enorm, s->d_mtp_hnorm, &res_b_cur, &res_b_alt)) {
                s->active_stream = s->stream; return -1;
            }
            if (pc_record(s->tbo_ev_b, s->tbo_stream_b) != PC_OK) {
                s->active_stream = s->stream; return -1;
            }
            s->active_stream = s->stream;
            q4_tbo_clear_x_cache(s);
        }
        if (q4_tbo_attn_scan(s, L, slots, 0, b0)) return -1;
        if (has_pend_b_moe) {
            if (pc_wait(s->stream, s->tbo_ev_b) != PC_OK) return -1;
            q4_tbo_clear_x_cache(s);
            has_pend_b_moe = 0;
        }

        /* 3. Half A: ssm_out/attn_output + HC-ffn -> stage A's MoE input into d_mtp_enorm / d_mtp_hnorm */
        if (q4_tbo_attn_out(s, L, 0, b0, s->d_sub_out)) return -1;
        if (q4_run_hc_sublayer(s, b0, 1, s->d_hc_inject, s->d_sub_out, &res_a_cur, &res_a_alt,
                               L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_down, &L->hc_ffn_inject,
                               &L->hc_ffn_up, 1, s->d_mtp_enorm, s->d_mtp_hnorm)) return -1;

        /* 4. Half B: HC-attn + QKV proj on s->stream */
        if (q4_run_hc_sublayer(s, b1, 0, 0, 0, &res_b_cur, &res_b_alt,
                               L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_down, &L->hc_attn_inject,
                               &L->hc_attn_up, 1, s->d_cur, s->d_hc_inject)) return -1;
        if (q4_tbo_attn_proj(s, L, b0, b1, s->d_cur)) return -1;

        /* 5. Overlap Half B's memory-bound GDN/QSA scan (s->stream) with Half A's MoE (tbo_stream_b)! */
        if (pc_record(s->tbo_ev_a, s->stream) != PC_OK ||
            pc_wait(s->tbo_stream_b, s->tbo_ev_a) != PC_OK) return -1;
        s->active_stream = s->tbo_stream_b;
        q4_tbo_clear_x_cache(s);
        if (q4_run_moe_layer_hc(s, NULL, L, il, b0, 0, 0,
                                s->d_mtp_enorm, s->d_mtp_hnorm, &res_a_cur, &res_a_alt)) {
            s->active_stream = s->stream; return -1;
        }
        if (pc_record(s->tbo_ev_b, s->tbo_stream_b) != PC_OK) {
            s->active_stream = s->stream; return -1;
        }
        s->active_stream = s->stream;
        q4_tbo_clear_x_cache(s);

        if (q4_tbo_attn_scan(s, L, slots, b0, b1)) return -1;
        if (pc_wait(s->stream, s->tbo_ev_b) != PC_OK) return -1;
        q4_tbo_clear_x_cache(s);

        /* 6. Half B: ssm_out/attn_output + HC-ffn -> stage B's MoE input into d_mtp_enorm / d_mtp_hnorm */
        if (q4_tbo_attn_out(s, L, b0, b1, s->d_sub_out)) return -1;
        if (q4_run_hc_sublayer(s, b1, 1, s->d_hc_inject, s->d_sub_out, &res_b_cur, &res_b_alt,
                               L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_down, &L->hc_ffn_inject,
                               &L->hc_ffn_up, 1, s->d_mtp_enorm, s->d_mtp_hnorm)) return -1;

        if (il + 1 < (int)hp->n_layer && !next_is_ple) {
            has_pend_b_moe = 1;
            L_prev_b       = L;
            il_prev_b      = il;
        } else {
            if (q4_run_moe_layer_hc(s, NULL, L, il, b1, 0, 0,
                                    s->d_mtp_enorm, s->d_mtp_hnorm, &res_b_cur, &res_b_alt)) return -1;
        }
    }

    if (res_b_cur != res_a_cur + b0_hc_boff) {
        PcArg acp[5] = { a_int((int64_t)b1 * hc_dim), a_int(0), a_int(0),
                         a_view(res_b_cur, 0, (int64_t)b1 * hc_dim),
                         a_view(res_a_cur + b0_hc_boff, 0, (int64_t)b1 * hc_dim) };
        if (q4_call(s, Q4K_COPY_F32, (int64_t)b1 * hc_dim, 5, acp)) return -1;
    }
    PcBuffer res_cur = res_a_cur, res_alt = res_a_alt;
    if (q4_run_hc_sublayer(s, n_slots, 0, 0, 0, &res_cur, &res_alt, s->output_hc_norm,
                           NULL, &s->output_hc_down, NULL, &s->output_hc_up,
                           0, s->d_cur, s->d_hc_inject)) return -1;

    if (q4_launch_mm(s, &s->output, s->d_cur, 0, s->d_logits, 0, n_slots, 1.0f, 0)) return -1;
    for (int j = 1; j < n_slots; j++) {
        PcArg acp[5] = {
            a_int(vocab), a_int((int64_t)j * vocab), a_int(0),
            a_view(s->d_logits, 0, (int64_t)n_slots * vocab),
            a_view(slots[j]->d_logits, 0, vocab)
        };
        if (q4_call(s, Q4K_COPY_F32, vocab, 5, acp)) return -1;
    }
    s->pend_moe_comb.active = 0;
    s->ring_hc_written      = 0;
    q4_tbo_clear_x_cache(s);
    s->cur_gate_ctrl        = s->d_always_one;
    s->active_stream        = s->stream;
    return 0;
}

#endif /* PSIONIC_QWEN4_CUDA_RC06_TBO */
