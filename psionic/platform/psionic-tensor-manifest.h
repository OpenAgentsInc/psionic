/* Firm reason: 5 (thin C11 streaming file I/O host glue for #authority
   psionic/lib/tensor-manifest.coax and tensor-manifest-pq.coax: reads bounded
   GGUF v3 / Safetensors headers, streams multi-GB tensor ranges in 1 MiB chunks
   through #authority Coax SHA-256, and invokes fail-closed #authority verification
   before mmap/GPU upload in qwen4-serve, inkling-serve, and psionic-manifest). */
#ifndef PSIONIC_TENSOR_MANIFEST_H
#define PSIONIC_TENSOR_MANIFEST_H

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__GNUC__) || defined(__clang__)
#define PSIONIC_TM_UNUSED __attribute__((unused))
#else
#define PSIONIC_TM_UNUSED
#endif

#ifdef _WIN32
#define psionic_tm_fseek64 _fseeki64
#define psionic_tm_ftell64 _ftelli64
#else
#define psionic_tm_fseek64 fseeko
#define psionic_tm_ftell64 ftello
#endif

#define PSIONIC_TM_MAX_TENSORS      4096u
#define PSIONIC_TM_MAX_HEADER_BYTES (64u * 1024u * 1024u)
#define PSIONIC_TM_MAX_PSIG_BYTES   (16u * 1024u * 1024u)
#define PSIONIC_TM_CHUNK_BYTES      (1024u * 1024u)

#define PSIONIC_TM_ALG_NONE         0u
#define PSIONIC_TM_ALG_ED25519      1u
#define PSIONIC_TM_ALG_MLDSA65      2u
#define PSIONIC_TM_ALG_SLHDSA128S   3u
#define PSIONIC_TM_ALG_SLHDSA128F   4u

typedef struct {
    int      verified;
    uint8_t  format;
    int64_t  tensor_count;
    int64_t  data_offset;
    uint8_t  manifest_root[32];
    uint8_t  metadata_sha256[32];
    char     manifest_root_hex[65];
    char     metadata_sha256_hex[65];
    int      used_embedded;
} PsionicTmVerifyInfo;

PSIONIC_TM_UNUSED static const char *psionic_tm_status_str(uint8_t st) {
    switch (st) {
        case 0:  return "ok";
        case 1:  return "invalid_arg";
        case 2:  return "capacity";
        case 3:  return "format";
        case 4:  return "json";
        case 5:  return "duplicate";
        case 6:  return "shape";
        case 7:  return "offsets";
        case 8:  return "coverage";
        case 9:  return "metadata_mismatch";
        case 10: return "tensor_mismatch";
        case 11: return "root_mismatch";
        case 12: return "bad_sig";
        case 13: return "wrong_signer";
        case 14: return "missing_sig";
        case 15: return "unsupported";
        default: return "unknown";
    }
}

PSIONIC_TM_UNUSED static void psionic_tm_hex_encode(const uint8_t *src, size_t n, char *out) {
    static const char k_hex[] = "0123456789abcdef";
    for (size_t i = 0; i < n; i++) {
        out[2u * i]      = k_hex[(src[i] >> 4) & 0x0Fu];
        out[2u * i + 1u] = k_hex[src[i] & 0x0Fu];
    }
    out[2u * n] = '\0';
}

/* Decodes hex string (accepting upper or lower case for CLI convenience) via #authority tm_hex_decode. */
PSIONIC_TM_UNUSED static int psionic_tm_hex_decode_cli(const char *hex, uint8_t *out, size_t out_len) {
    if (!hex || !out) return -1;
    size_t hlen = strlen(hex);
    if (hlen != out_len * 2u) return -1;
    char *lower = (char *)malloc(hlen + 1u);
    if (!lower) return -1;
    for (size_t i = 0; i < hlen; i++) {
        lower[i] = (char)tolower((unsigned char)hex[i]);
    }
    lower[hlen] = '\0';
    coax_string cs = { lower, (int64_t)hlen };
    coax_v_u8 ov = { out, (int64_t)out_len };
    int ok = tm_hex_decode(cs, ov) ? 0 : -1;
    free(lower);
    return ok;
}

PSIONIC_TM_UNUSED static uint8_t psionic_tm_parse_pq_alg(const char *name) {
    if (!name) return PSIONIC_TM_ALG_NONE;
    if (strcmp(name, "ml-dsa-65") == 0) return PSIONIC_TM_ALG_MLDSA65;
    if (strcmp(name, "slh-dsa-sha2-128s") == 0) return PSIONIC_TM_ALG_SLHDSA128S;
    if (strcmp(name, "slh-dsa-sha2-128f") == 0) return PSIONIC_TM_ALG_SLHDSA128F;
    return PSIONIC_TM_ALG_NONE;
}

PSIONIC_TM_UNUSED static int psionic_tm_parse_pq_spec(const char *spec,
                                                      uint8_t *out_alg,
                                                      const char **out_hex) {
    if (!spec || !out_alg || !out_hex) return -1;
    const char *colon = strchr(spec, ':');
    if (!colon || colon == spec || !colon[1]) return -1;
    size_t alen = (size_t)(colon - spec);
    if (alen >= 32u) return -1;
    char alg_buf[32];
    memcpy(alg_buf, spec, alen);
    alg_buf[alen] = '\0';
    uint8_t alg = psionic_tm_parse_pq_alg(alg_buf);
    if (alg == PSIONIC_TM_ALG_NONE) return -1;
    *out_alg = alg;
    *out_hex = colon + 1;
    return 0;
}

PSIONIC_TM_UNUSED static int psionic_tm_read_file_bounded(const char *path,
                                                          size_t max_bytes,
                                                          uint8_t **out_buf,
                                                          size_t *out_len,
                                                          char *err, size_t err_cap) {
    if (out_buf) *out_buf = NULL;
    if (out_len) *out_len = 0;
    if (!path || !path[0] || !out_buf || !out_len) return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        if (err && err_cap) snprintf(err, err_cap, "cannot open '%s': %s", path, strerror(errno));
        return -1;
    }
    if (psionic_tm_fseek64(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        if (err && err_cap) snprintf(err, err_cap, "fseek failed on '%s'", path);
        return -1;
    }
    int64_t fsz = (int64_t)psionic_tm_ftell64(fp);
    if (fsz < 0 || (uint64_t)fsz > (uint64_t)max_bytes || psionic_tm_fseek64(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        if (err && err_cap) snprintf(err, err_cap, "invalid size (%" PRId64 ") for '%s'", fsz, path);
        return -1;
    }
    uint8_t *buf = (uint8_t *)malloc((size_t)fsz + 1u);
    if (!buf) {
        fclose(fp);
        if (err && err_cap) snprintf(err, err_cap, "out of memory reading '%s'", path);
        return -1;
    }
    if (fsz > 0 && fread(buf, 1, (size_t)fsz, fp) != (size_t)fsz) {
        free(buf);
        fclose(fp);
        if (err && err_cap) snprintf(err, err_cap, "short read on '%s'", path);
        return -1;
    }
    buf[fsz] = 0;
    fclose(fp);
    *out_buf = buf;
    *out_len = (size_t)fsz;
    return 0;
}

/* Streams every tensor [file_begin, file_end) from `fp` in 1 MiB chunks through #authority SHA-256. */
PSIONIC_TM_UNUSED static int psionic_tm_hash_tensors_fp(FILE *fp,
                                                        coax_t_TmTensor *tensors,
                                                        int64_t count,
                                                        char *err, size_t err_cap) {
    uint8_t *chunk = (uint8_t *)malloc(PSIONIC_TM_CHUNK_BYTES);
    if (!chunk) {
        if (err && err_cap) snprintf(err, err_cap, "out of memory allocating 1 MiB hash buffer");
        return -1;
    }
    uint8_t st[112];
    for (int64_t i = 0; i < count; i++) {
        int64_t begin = tensors[i].file_begin;
        int64_t end   = tensors[i].file_end;
        int64_t rem   = end - begin;
        if (begin < 0 || rem < 0 || rem != tensors[i].bytes) {
            free(chunk);
            if (err && err_cap) snprintf(err, err_cap, "invalid byte extent on tensor %" PRId64, i);
            return -1;
        }
        coax_v_u8 stv = { st, 112 };
        if (!tm_sha256_init(stv)) {
            free(chunk);
            if (err && err_cap) snprintf(err, err_cap, "sha256 init failed");
            return -1;
        }
        if (rem > 0 && psionic_tm_fseek64(fp, begin, SEEK_SET) != 0) {
            free(chunk);
            if (err && err_cap) snprintf(err, err_cap, "fseek failed at offset %" PRId64, begin);
            return -1;
        }
        while (rem > 0) {
            size_t take = (rem > (int64_t)PSIONIC_TM_CHUNK_BYTES) ? PSIONIC_TM_CHUNK_BYTES : (size_t)rem;
            if (fread(chunk, 1, take, fp) != take) {
                free(chunk);
                if (err && err_cap) snprintf(err, err_cap, "short read hashing tensor %" PRId64, i);
                return -1;
            }
            coax_v_u8 dv = { chunk, (int64_t)take };
            if (!tm_sha256_update(stv, dv)) {
                free(chunk);
                if (err && err_cap) snprintf(err, err_cap, "sha256 update failed");
                return -1;
            }
            rem -= (int64_t)take;
        }
        coax_v_u8 outv = { tensors[i].sha256.e, 32 };
        if (!tm_sha256_final(stv, outv)) {
            free(chunk);
            if (err && err_cap) snprintf(err, err_cap, "sha256 final failed");
            return -1;
        }
    }
    free(chunk);
    return 0;
}

/* Inspects a GGUF v3 or Safetensors file header on disk (growing prefix up to 64 MiB as needed
   for large GGUF headers) using #authority tm_inspect_{gguf,safetensors}_header.
   Caller owns `*out_hdr_buf`, `*out_tensors`, and optional `*out_embed_manifest` / `*out_embed_sig`. */
PSIONIC_TM_UNUSED static int psionic_tm_inspect_file_header(const char *model_path,
                                                            uint8_t **out_hdr_buf,
                                                            size_t *out_hdr_len,
                                                            int64_t *out_file_size,
                                                            coax_t_TmTensor **out_tensors,
                                                            uint8_t out_meta_sha32[32],
                                                            coax_t_TmInspectResult *out_insp,
                                                            uint8_t **out_embed_manifest,
                                                            uint8_t **out_embed_sig,
                                                            char *err, size_t err_cap) {
    *out_hdr_buf = NULL;
    *out_hdr_len = 0;
    *out_file_size = 0;
    *out_tensors = NULL;
    if (out_embed_manifest) *out_embed_manifest = NULL;
    if (out_embed_sig) *out_embed_sig = NULL;
    memset(out_insp, 0, sizeof(*out_insp));

    FILE *fp = fopen(model_path, "rb");
    if (!fp) {
        if (err && err_cap) snprintf(err, err_cap, "cannot open model '%s': %s", model_path, strerror(errno));
        return -1;
    }
    if (psionic_tm_fseek64(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        if (err && err_cap) snprintf(err, err_cap, "fseek failed on '%s'", model_path);
        return -1;
    }
    int64_t file_size = (int64_t)psionic_tm_ftell64(fp);
    if (file_size < 10 || psionic_tm_fseek64(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        if (err && err_cap) snprintf(err, err_cap, "model '%s' too small (%" PRId64 " bytes)", model_path, file_size);
        return -1;
    }
    uint8_t peek[8] = {0};
    if (fread(peek, 1, 8, fp) != 8) {
        fclose(fp);
        if (err && err_cap) snprintf(err, err_cap, "cannot read header magic of '%s'", model_path);
        return -1;
    }
    int is_gguf = (peek[0] == 'G' && peek[1] == 'G' && peek[2] == 'U' && peek[3] == 'F');

    coax_t_TmTensor *tensors = (coax_t_TmTensor *)calloc(PSIONIC_TM_MAX_TENSORS, sizeof(coax_t_TmTensor));
    if (!tensors) {
        fclose(fp);
        if (err && err_cap) snprintf(err, err_cap, "out of memory allocating tensor table");
        return -1;
    }

    if (!is_gguf) {
        uint64_t st_hlen = 0;
        for (int i = 0; i < 8; i++) st_hlen |= ((uint64_t)peek[i]) << (i * 8);
        if (st_hlen < 2u || st_hlen > (uint64_t)PSIONIC_TM_MAX_HEADER_BYTES ||
            st_hlen + 8u > (uint64_t)file_size) {
            free(tensors);
            fclose(fp);
            if (err && err_cap) snprintf(err, err_cap, "invalid safetensors header length (%" PRIu64 ")", st_hlen);
            return -1;
        }
        size_t need = (size_t)(8u + st_hlen);
        uint8_t *hdr = (uint8_t *)malloc(need);
        if (!hdr) {
            free(tensors);
            fclose(fp);
            if (err && err_cap) snprintf(err, err_cap, "out of memory reading safetensors header");
            return -1;
        }
        memcpy(hdr, peek, 8);
        if (fread(hdr + 8, 1, (size_t)st_hlen, fp) != (size_t)st_hlen) {
            free(hdr);
            free(tensors);
            fclose(fp);
            if (err && err_cap) snprintf(err, err_cap, "short read on safetensors header");
            return -1;
        }
        fclose(fp);
        coax_v_u8 hv = { hdr, (int64_t)need };
        coax_v_t_TmTensor tv = { tensors, (int64_t)PSIONIC_TM_MAX_TENSORS };
        coax_v_u8 mv = { out_meta_sha32, 32 };
        coax_t_TmInspectResult ir = tm_inspect_safetensors_header(hv, file_size, tv, mv);
        if ((uint8_t)ir.status != 0) {
            free(hdr);
            free(tensors);
            if (err && err_cap) snprintf(err, err_cap, "safetensors header refused (%s)", psionic_tm_status_str((uint8_t)ir.status));
            return -1;
        }
        *out_hdr_buf = hdr;
        *out_hdr_len = need;
        *out_file_size = file_size;
        *out_tensors = tensors;
        *out_insp = ir;
        return 0;
    }

    /* GGUF v3: grow header prefix until pg_read succeeds or PSIONIC_TM_MAX_HEADER_BYTES reached. */
    coax_t_PgMeta   *mw  = (coax_t_PgMeta   *)calloc(PSIONIC_TM_MAX_TENSORS, sizeof(coax_t_PgMeta));
    coax_t_PgMeta   *mt  = (coax_t_PgMeta   *)calloc(PSIONIC_TM_MAX_TENSORS, sizeof(coax_t_PgMeta));
    coax_t_PgTensor *pt  = (coax_t_PgTensor *)calloc(PSIONIC_TM_MAX_TENSORS, sizeof(coax_t_PgTensor));
    coax_t_PgTensor *ptt = (coax_t_PgTensor *)calloc(PSIONIC_TM_MAX_TENSORS, sizeof(coax_t_PgTensor));
    uint8_t *emb_m = out_embed_manifest ? (uint8_t *)malloc(1024u * 1024u) : NULL;
    uint8_t *emb_s = out_embed_sig      ? (uint8_t *)malloc(256u * 1024u)  : NULL;
    if (!mw || !mt || !pt || !ptt || (out_embed_manifest && !emb_m) || (out_embed_sig && !emb_s)) {
        free(mw); free(mt); free(pt); free(ptt); free(emb_m); free(emb_s);
        free(tensors);
        fclose(fp);
        if (err && err_cap) snprintf(err, err_cap, "out of memory allocating GGUF inspect workspace");
        return -1;
    }

    size_t max_hdr = ((uint64_t)file_size < (uint64_t)PSIONIC_TM_MAX_HEADER_BYTES)
                     ? (size_t)file_size : PSIONIC_TM_MAX_HEADER_BYTES;
    size_t try_len = (max_hdr < (256u * 1024u)) ? max_hdr : (256u * 1024u);
    uint8_t *hdr = NULL;
    coax_t_TmInspectResult ir;
    memset(&ir, 0, sizeof(ir));

    for (;;) {
        free(hdr);
        hdr = (uint8_t *)malloc(try_len);
        if (!hdr) {
            if (err && err_cap) snprintf(err, err_cap, "out of memory reading GGUF header (%zu B)", try_len);
            break;
        }
        if (psionic_tm_fseek64(fp, 0, SEEK_SET) != 0 || fread(hdr, 1, try_len, fp) != try_len) {
            if (err && err_cap) snprintf(err, err_cap, "failed reading GGUF header prefix");
            free(hdr); hdr = NULL;
            break;
        }
        coax_v_u8 hv = { hdr, (int64_t)try_len };
        coax_v_t_TmTensor tv = { tensors, (int64_t)PSIONIC_TM_MAX_TENSORS };
        coax_v_t_PgMeta mwv = { mw, (int64_t)PSIONIC_TM_MAX_TENSORS };
        coax_v_t_PgMeta mtv = { mt, (int64_t)PSIONIC_TM_MAX_TENSORS };
        coax_v_t_PgTensor ptv = { pt, (int64_t)PSIONIC_TM_MAX_TENSORS };
        coax_v_t_PgTensor pttv = { ptt, (int64_t)PSIONIC_TM_MAX_TENSORS };
        coax_v_u8 mv = { out_meta_sha32, 32 };
        coax_v_u8 emv = { emb_m, emb_m ? (int64_t)(1024u * 1024u) : 0 };
        coax_v_u8 esv = { emb_s, emb_s ? (int64_t)(256u * 1024u)  : 0 };
        ir = tm_inspect_gguf_header(hv, file_size, tv, mwv, mtv, ptv, pttv, mv, emv, esv);
        if ((uint8_t)ir.status == 0) {
            break;
        }
        if (try_len >= max_hdr) {
            if (err && err_cap) snprintf(err, err_cap, "GGUF v3 header refused (%s)", psionic_tm_status_str((uint8_t)ir.status));
            free(hdr); hdr = NULL;
            break;
        }
        try_len *= 2u;
        if (try_len > max_hdr) try_len = max_hdr;
    }

    free(mw); free(mt); free(pt); free(ptt);
    fclose(fp);
    if (!hdr) {
        free(emb_m); free(emb_s); free(tensors);
        return -1;
    }
    *out_hdr_buf = hdr;
    *out_hdr_len = try_len;
    *out_file_size = file_size;
    *out_tensors = tensors;
    *out_insp = ir;
    if (out_embed_manifest) *out_embed_manifest = emb_m;
    if (out_embed_sig)      *out_embed_sig      = emb_s;
    return 0;
}

/* Fail-closed load-time verifier: checks signature (Ed25519 + optional PQ), metadata_sha256,
   and every tensor SHA-256 on disk BEFORE caller mmaps or uploads weights to Metal/CUDA. */
PSIONIC_TM_UNUSED static int psionic_tm_verify_model_file(const char *model_path,
                                                          const char *manifest_path_opt,
                                                          const char *signer_pk_hex,
                                                          uint8_t pq_alg_opt,
                                                          const char *pq_pk_hex_opt,
                                                          PsionicTmVerifyInfo *out_info,
                                                          char *err, size_t err_cap) {
    if (out_info) memset(out_info, 0, sizeof(*out_info));
    if (!model_path || !model_path[0] || !signer_pk_hex || !signer_pk_hex[0]) {
        if (err && err_cap) snprintf(err, err_cap, "missing model path or --verify-signer pubkey");
        return -1;
    }

    uint8_t trusted_pk[32];
    if (psionic_tm_hex_decode_cli(signer_pk_hex, trusted_pk, 32u) != 0) {
        if (err && err_cap) snprintf(err, err_cap, "invalid --verify-signer Ed25519 pubkey hex (expected 64 hex chars)");
        return -1;
    }

    /* Inspect model header & extract optional embedded GGUF KV keys. */
    uint8_t *hdr_buf = NULL;
    size_t hdr_len = 0;
    int64_t file_size = 0;
    coax_t_TmTensor *actual_t = NULL;
    uint8_t actual_meta32[32];
    coax_t_TmInspectResult insp;
    uint8_t *emb_m = NULL;
    uint8_t *emb_s = NULL;
    if (psionic_tm_inspect_file_header(model_path, &hdr_buf, &hdr_len, &file_size,
                                       &actual_t, actual_meta32, &insp,
                                       &emb_m, &emb_s, err, err_cap) != 0) {
        return -1;
    }

    /* Resolve manifest source: explicit --manifest > <model>.psig sidecar > embedded GGUF KV. */
    uint8_t *man_buf = NULL;
    size_t man_len = 0;
    int used_embedded = 0;
    if (manifest_path_opt && manifest_path_opt[0]) {
        if (psionic_tm_read_file_bounded(manifest_path_opt, PSIONIC_TM_MAX_PSIG_BYTES,
                                         &man_buf, &man_len, err, err_cap) != 0) {
            free(hdr_buf); free(actual_t); free(emb_m); free(emb_s);
            return -1;
        }
    } else {
        size_t mlen = strlen(model_path);
        char *sidecar = (char *)malloc(mlen + 6u);
        if (!sidecar) {
            free(hdr_buf); free(actual_t); free(emb_m); free(emb_s);
            if (err && err_cap) snprintf(err, err_cap, "out of memory");
            return -1;
        }
        memcpy(sidecar, model_path, mlen);
        memcpy(sidecar + mlen, ".psig", 6u);
        FILE *probe = fopen(sidecar, "rb");
        if (probe) {
            fclose(probe);
            if (psionic_tm_read_file_bounded(sidecar, PSIONIC_TM_MAX_PSIG_BYTES,
                                             &man_buf, &man_len, err, err_cap) != 0) {
                free(sidecar); free(hdr_buf); free(actual_t); free(emb_m); free(emb_s);
                return -1;
            }
        } else if (insp.has_embedded_manifest && insp.has_embedded_sig && emb_m && emb_s) {
            size_t em_len = (size_t)insp.embedded_manifest_len;
            size_t es_len = (size_t)insp.embedded_sig_len;
            man_buf = (uint8_t *)malloc(em_len + es_len + 1u);
            if (!man_buf) {
                free(sidecar); free(hdr_buf); free(actual_t); free(emb_m); free(emb_s);
                if (err && err_cap) snprintf(err, err_cap, "out of memory assembling embedded manifest");
                return -1;
            }
            memcpy(man_buf, emb_m, em_len);
            memcpy(man_buf + em_len, emb_s, es_len);
            man_buf[em_len + es_len] = 0;
            man_len = em_len + es_len;
            used_embedded = 1;
        } else {
            free(sidecar); free(hdr_buf); free(actual_t); free(emb_m); free(emb_s);
            if (err && err_cap) snprintf(err, err_cap, "missing signed manifest: neither '%s.psig' nor embedded GGUF KV keys found", model_path);
            return -1;
        }
        free(sidecar);
    }
    free(emb_m); free(emb_s);

    /* Step 1: Fail-closed Ed25519 signature + manifest_root verification BEFORE touching tensor bytes. */
    coax_t_TmTensor *parsed_t = (coax_t_TmTensor *)calloc(PSIONIC_TM_MAX_TENSORS, sizeof(coax_t_TmTensor));
    if (!parsed_t) {
        free(man_buf); free(hdr_buf); free(actual_t);
        if (err && err_cap) snprintf(err, err_cap, "out of memory allocating manifest tensor table");
        return -1;
    }
    coax_v_u8 mv = { man_buf, (int64_t)man_len };
    coax_v_u8 pkv = { trusted_pk, 32 };
    coax_v_t_TmTensor ptv = { parsed_t, (int64_t)PSIONIC_TM_MAX_TENSORS };
    coax_t_TmParsedManifest pm = tm_verify_manifest_ed25519(mv, pkv, ptv);
    if ((uint8_t)pm.status != 0) {
        if (err && err_cap) snprintf(err, err_cap, "manifest Ed25519 verification failed (%s)", psionic_tm_status_str((uint8_t)pm.status));
        free(parsed_t); free(man_buf); free(hdr_buf); free(actual_t);
        return -1;
    }

    /* Step 2: Optional post-quantum signature enforcement (ML-DSA-65 / SLH-DSA). */
    if (pq_alg_opt != PSIONIC_TM_ALG_NONE) {
#ifdef PSIONIC_TM_HAS_PQ
        size_t pq_pk_bytes = (pq_alg_opt == PSIONIC_TM_ALG_MLDSA65) ? 1952u : 32u;
        uint8_t *pq_pk = (uint8_t *)malloc(pq_pk_bytes);
        coax_t_MlDsaWork  *ml_ws  = (coax_t_MlDsaWork  *)calloc(1, sizeof(coax_t_MlDsaWork));
        coax_t_SlhDsaWork *slh_ws = (coax_t_SlhDsaWork *)calloc(1, sizeof(coax_t_SlhDsaWork));
        if (!pq_pk || !ml_ws || !slh_ws ||
            !pq_pk_hex_opt || psionic_tm_hex_decode_cli(pq_pk_hex_opt, pq_pk, pq_pk_bytes) != 0) {
            free(pq_pk); free(ml_ws); free(slh_ws);
            free(parsed_t); free(man_buf); free(hdr_buf); free(actual_t);
            if (err && err_cap) snprintf(err, err_cap, "invalid post-quantum signer public key");
            return -1;
        }
        coax_v_u8 pqv = { pq_pk, (int64_t)pq_pk_bytes };
        coax_v_t_MlDsaWork mlv = { ml_ws, 1 };
        coax_v_t_SlhDsaWork slhv = { slh_ws, 1 };
        coax_t_TmStatus pqs = tm_verify_manifest_pq(mv, pm, pq_alg_opt, pqv, mlv, slhv);
        free(pq_pk); free(ml_ws); free(slh_ws);
        if ((uint8_t)pqs != 0) {
            if (err && err_cap) snprintf(err, err_cap, "manifest post-quantum verification failed (%s)", psionic_tm_status_str((uint8_t)pqs));
            free(parsed_t); free(man_buf); free(hdr_buf); free(actual_t);
            return -1;
        }
#else
        (void)pq_pk_hex_opt;
        if (err && err_cap) snprintf(err, err_cap, "post-quantum verification requested but binary built without PSIONIC_TM_HAS_PQ");
        free(parsed_t); free(man_buf); free(hdr_buf); free(actual_t);
        return -1;
#endif
    }

    if (pm.format != insp.format || pm.tensor_count != insp.tensor_count) {
        if (err && err_cap) snprintf(err, err_cap, "manifest format/tensor count mismatch (manifest=%" PRId64 ", file=%" PRId64 ")",
                                     pm.tensor_count, insp.tensor_count);
        free(parsed_t); free(man_buf); free(hdr_buf); free(actual_t);
        return -1;
    }

    /* Step 3: Stream every tensor payload from disk through #authority SHA-256. */
    FILE *fp = fopen(model_path, "rb");
    if (!fp) {
        if (err && err_cap) snprintf(err, err_cap, "cannot reopen '%s' for tensor hashing", model_path);
        free(parsed_t); free(man_buf); free(hdr_buf); free(actual_t);
        return -1;
    }
    if (psionic_tm_hash_tensors_fp(fp, actual_t, insp.tensor_count, err, err_cap) != 0) {
        fclose(fp); free(parsed_t); free(man_buf); free(hdr_buf); free(actual_t);
        return -1;
    }
    fclose(fp);

    /* Step 4: Compare metadata_sha256 and every tensor descriptor + SHA-256 via #authority tm_compare_tensors. */
    coax_v_u8 emeta = { pm.metadata_sha256.e, 32 };
    coax_v_u8 ameta = { actual_meta32, 32 };
    coax_v_t_TmTensor atv = { actual_t, insp.tensor_count };
    coax_t_TmStatus cs = tm_compare_tensors(emeta, ameta, ptv, atv, insp.tensor_count);
    if ((uint8_t)cs != 0) {
        if (err && err_cap) snprintf(err, err_cap, "model integrity check failed (%s)", psionic_tm_status_str((uint8_t)cs));
        free(parsed_t); free(man_buf); free(hdr_buf); free(actual_t);
        return -1;
    }

    if (out_info) {
        out_info->verified = 1;
        out_info->format = insp.format;
        out_info->tensor_count = insp.tensor_count;
        out_info->data_offset = insp.data_offset;
        memcpy(out_info->manifest_root, pm.manifest_root.e, 32u);
        memcpy(out_info->metadata_sha256, pm.metadata_sha256.e, 32u);
        psionic_tm_hex_encode(pm.manifest_root.e, 32u, out_info->manifest_root_hex);
        psionic_tm_hex_encode(pm.metadata_sha256.e, 32u, out_info->metadata_sha256_hex);
        out_info->used_embedded = used_embedded;
    }

    free(parsed_t); free(man_buf); free(hdr_buf); free(actual_t);
    return 0;
}

#endif /* PSIONIC_TENSOR_MANIFEST_H */
