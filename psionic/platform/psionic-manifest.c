/* Firm reason: 5 (thin C11 CLI host for #authority psionic/lib/tensor-manifest.coax,
   tensor-manifest-pq.coax, and tensor-delta-sync.coax: implements `psionic-manifest`
   subcommands `keygen`, `sign`, `verify`, `diff`, `extract-delta`, and `apply-delta`
   with streaming multi-GB I/O, zero-copy/pread+pwrite local splice, and atomic rename). */
#ifndef _WIN32
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE 1
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#endif

#include "psionic-manifest-coax.h"
#define PSIONIC_TM_HAS_PQ 1
#include "psionic-tensor-manifest.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#include <io.h>
#else
#include <unistd.h>
#endif

static int pm_csprng(uint8_t *out, size_t n) {
#if defined(__APPLE__) && defined(_DARWIN_C_SOURCE)
    arc4random_buf(out, n);
    return 0;
#elif defined(_WIN32)
    return BCryptGenRandom(NULL, (PUCHAR)out, (ULONG)n, BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0 ? 0 : -1;
#else
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd < 0) return -1;
    size_t off = 0;
    while (off < n) {
        ssize_t r = read(fd, out + off, n - off);
        if (r <= 0) { close(fd); return -1; }
        off += (size_t)r;
    }
    close(fd);
    return 0;
#endif
}

static int pm_load_key_bytes(const char *arg, uint8_t *out, size_t expected_len, char *err, size_t err_cap) {
    if (!arg || !arg[0] || !out) return -1;
    if (strlen(arg) == expected_len * 2u && psionic_tm_hex_decode_cli(arg, out, expected_len) == 0) {
        return 0;
    }
    uint8_t *buf = NULL;
    size_t len = 0;
    if (psionic_tm_read_file_bounded(arg, expected_len * 2u + 64u, &buf, &len, err, err_cap) != 0) {
        return -1;
    }
    if (len == expected_len) {
        memcpy(out, buf, expected_len);
        memset(buf, 0, len);
        free(buf);
        return 0;
    }
    while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r' || buf[len - 1] == ' ' || buf[len - 1] == '\t')) {
        len--;
    }
    buf[len] = 0;
    int rc = psionic_tm_hex_decode_cli((const char *)buf, out, expected_len);
    memset(buf, 0, len);
    free(buf);
    if (rc != 0 && err && err_cap) {
        snprintf(err, err_cap, "key '%s' must be %zu raw bytes or %zu hex chars", arg, expected_len, expected_len * 2u);
    }
    return rc;
}

static int pm_write_atomic(const char *out_path, const uint8_t *data, size_t len, int mode_0600, char *err, size_t err_cap) {
    char tmp[2048];
#ifdef _WIN32
    snprintf(tmp, sizeof(tmp), "%s.staging.%lu", out_path, (unsigned long)GetCurrentProcessId());
    FILE *fp = fopen(tmp, "wb");
#else
    snprintf(tmp, sizeof(tmp), "%s.staging.%ld", out_path, (long)getpid());
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, mode_0600 ? 0600 : 0644);
    if (fd < 0) {
        if (err && err_cap) snprintf(err, err_cap, "cannot create '%s': %s", tmp, strerror(errno));
        return -1;
    }
    FILE *fp = fdopen(fd, "wb");
    if (!fp) { close(fd); unlink(tmp); return -1; }
#endif
    if (!fp) {
        if (err && err_cap) snprintf(err, err_cap, "cannot create '%s': %s", tmp, strerror(errno));
        return -1;
    }
    int ok = (len == 0 || fwrite(data, 1, len, fp) == len) && fflush(fp) == 0;
#ifndef _WIN32
    if (ok && fsync(fileno(fp)) != 0) ok = 0;
#endif
    if (fclose(fp) != 0) ok = 0;
    if (!ok) {
        remove(tmp);
        if (err && err_cap) snprintf(err, err_cap, "write failed for '%s'", out_path);
        return -1;
    }
#ifdef _WIN32
    (void)remove(out_path);
#endif
    if (rename(tmp, out_path) != 0) {
        remove(tmp);
        if (err && err_cap) snprintf(err, err_cap, "atomic rename '%s' -> '%s' failed: %s", tmp, out_path, strerror(errno));
        return -1;
    }
    return 0;
}

static int pm_copy_fp_range(FILE *src, int64_t src_off, FILE *dst, int64_t dst_off, int64_t len, char *err, size_t err_cap) {
    if (len == 0) return 0;
    if (psionic_tm_fseek64(src, src_off, SEEK_SET) != 0 || psionic_tm_fseek64(dst, dst_off, SEEK_SET) != 0) {
        if (err && err_cap) snprintf(err, err_cap, "seek failed during range copy");
        return -1;
    }
    uint8_t *buf = (uint8_t *)malloc(PSIONIC_TM_CHUNK_BYTES);
    if (!buf) {
        if (err && err_cap) snprintf(err, err_cap, "out of memory");
        return -1;
    }
    int64_t rem = len;
    while (rem > 0) {
        size_t take = (rem > (int64_t)PSIONIC_TM_CHUNK_BYTES) ? PSIONIC_TM_CHUNK_BYTES : (size_t)rem;
        if (fread(buf, 1, take, src) != take || fwrite(buf, 1, take, dst) != take) {
            free(buf);
            if (err && err_cap) snprintf(err, err_cap, "I/O error during range copy");
            return -1;
        }
        rem -= (int64_t)take;
    }
    free(buf);
    return 0;
}

static int cmd_keygen(int argc, char **argv) {
    const char *out_seed = NULL;
    const char *pq_alg_str = NULL;
    const char *out_pq_sk = NULL;
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--out-seed") == 0 && i + 1 < argc) out_seed = argv[++i];
        else if (strcmp(argv[i], "--pq-alg") == 0 && i + 1 < argc) pq_alg_str = argv[++i];
        else if (strcmp(argv[i], "--out-pq-sk") == 0 && i + 1 < argc) out_pq_sk = argv[++i];
        else {
            fprintf(stderr, "usage: psionic-manifest keygen [--out-seed FILE] [--pq-alg ml-dsa-65|slh-dsa-sha2-128s|slh-dsa-sha2-128f --out-pq-sk FILE]\n");
            return 2;
        }
    }
    uint8_t seed[32], pk[32];
    if (pm_csprng(seed, 32) != 0) { fprintf(stderr, "csprng failed\n"); return 1; }
    coax_v_u8 sv = { seed, 32 };
    coax_v_u8 pkv = { pk, 32 };
    if (!ed25519_public_key(sv, pkv)) { fprintf(stderr, "ed25519 keygen failed\n"); return 1; }
    char seed_hex[65], pk_hex[65];
    psionic_tm_hex_encode(seed, 32, seed_hex);
    psionic_tm_hex_encode(pk, 32, pk_hex);
    char err[256] = {0};
    if (out_seed) {
        if (pm_write_atomic(out_seed, (const uint8_t *)seed_hex, 64, 1, err, sizeof(err)) != 0) {
            fprintf(stderr, "psionic-manifest keygen: %s\n", err);
            return 1;
        }
    }
    if (pq_alg_str) {
        uint8_t pq_alg = psionic_tm_parse_pq_alg(pq_alg_str);
        if (pq_alg == PSIONIC_TM_ALG_NONE || !out_pq_sk) {
            fprintf(stderr, "psionic-manifest keygen: --pq-alg requires ml-dsa-65|slh-dsa-sha2-128s|slh-dsa-sha2-128f and --out-pq-sk\n");
            return 2;
        }
        if (pq_alg == PSIONIC_TM_ALG_MLDSA65) {
            uint8_t mseed[32];
            uint8_t *mpk = (uint8_t *)malloc(1952);
            uint8_t *msk = (uint8_t *)malloc(4032);
            coax_t_MlDsaWork *ws = (coax_t_MlDsaWork *)calloc(1, sizeof(coax_t_MlDsaWork));
            if (!mpk || !msk || !ws || pm_csprng(mseed, 32) != 0) { return 1; }
            coax_v_t_MlDsaWork wsv = { ws, 1 };
            coax_v_u8 msv = { mseed, 32 };
            coax_v_u8 mpkv = { mpk, 1952 };
            coax_v_u8 mskv = { msk, 4032 };
            if (!mldsa65_keygen(wsv, msv, mpkv, mskv)) { return 1; }
            if (pm_write_atomic(out_pq_sk, msk, 4032, 1, err, sizeof(err)) != 0) {
                fprintf(stderr, "psionic-manifest keygen: %s\n", err);
                return 1;
            }
            char *mpk_hex = (char *)malloc(1952 * 2 + 1);
            psionic_tm_hex_encode(mpk, 1952, mpk_hex);
            printf("{\"ok\":true,\"ed25519_pubkey\":\"%s\",\"pq_alg\":\"ml-dsa-65\",\"pq_pubkey\":\"%s\"}\n", pk_hex, mpk_hex);
            free(mpk_hex); free(mpk); memset(msk, 0, 4032); free(msk); free(ws);
            memset(seed, 0, sizeof(seed));
            return 0;
        } else {
            uint8_t sseed[48], spk[32], ssk[64];
            coax_t_SlhDsaWork *ws = (coax_t_SlhDsaWork *)calloc(1, sizeof(coax_t_SlhDsaWork));
            if (!ws || pm_csprng(sseed, 48) != 0) return 1;
            int64_t code = (pq_alg == PSIONIC_TM_ALG_SLHDSA128S) ? 0 : 1; /* SLH_ALG_SHA2_128S=0, 128F=1 */
            coax_v_t_SlhDsaWork wsv = { ws, 1 };
            coax_v_u8 ssv = { sseed, 48 };
            coax_v_u8 spkv = { spk, 32 };
            coax_v_u8 sskv = { ssk, 64 };
            if (!slh_keygen(code, wsv, ssv, spkv, sskv)) return 1;
            if (pm_write_atomic(out_pq_sk, ssk, 64, 1, err, sizeof(err)) != 0) {
                fprintf(stderr, "psionic-manifest keygen: %s\n", err);
                return 1;
            }
            char spk_hex[65];
            psionic_tm_hex_encode(spk, 32, spk_hex);
            printf("{\"ok\":true,\"ed25519_pubkey\":\"%s\",\"pq_alg\":\"%s\",\"pq_pubkey\":\"%s\"}\n", pk_hex, pq_alg_str, spk_hex);
            memset(ssk, 0, sizeof(ssk)); free(ws);
            memset(seed, 0, sizeof(seed));
            return 0;
        }
    }
    if (out_seed) {
        printf("{\"ok\":true,\"ed25519_pubkey\":\"%s\",\"seed_file\":\"%s\"}\n", pk_hex, out_seed);
    } else {
        printf("{\"ok\":true,\"ed25519_seed\":\"%s\",\"ed25519_pubkey\":\"%s\"}\n", seed_hex, pk_hex);
    }
    memset(seed, 0, sizeof(seed));
    return 0;
}

static int cmd_sign(int argc, char **argv) {
    const char *in_path = NULL;
    const char *key_arg = NULL;
    const char *out_path = NULL;
    int embed_gguf = 0;
    const char *pq_alg_str = NULL;
    const char *pq_key_arg = NULL;
    const char *pq_pk_arg = NULL;

    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--in") == 0 && i + 1 < argc) in_path = argv[++i];
        else if (strcmp(argv[i], "--key") == 0 && i + 1 < argc) key_arg = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--embed-gguf") == 0) embed_gguf = 1;
        else if (strcmp(argv[i], "--pq-alg") == 0 && i + 1 < argc) pq_alg_str = argv[++i];
        else if (strcmp(argv[i], "--pq-key") == 0 && i + 1 < argc) pq_key_arg = argv[++i];
        else if (strcmp(argv[i], "--pq-pubkey") == 0 && i + 1 < argc) pq_pk_arg = argv[++i];
        else {
            fprintf(stderr, "usage: psionic-manifest sign --in <model.gguf|safetensors> --key <key> [--embed-gguf | --out <file.psig>] [--pq-alg <alg> --pq-key <key> --pq-pubkey <hex>]\n");
            return 2;
        }
    }
    if (!in_path || !key_arg) {
        fprintf(stderr, "psionic-manifest sign: --in and --key are required\n");
        return 2;
    }

    char err[512] = {0};
    uint8_t seed[32];
    if (pm_load_key_bytes(key_arg, seed, 32, err, sizeof(err)) != 0) {
        fprintf(stderr, "psionic-manifest sign: %s\n", err);
        return 1;
    }

    uint8_t *hdr_buf = NULL;
    size_t hdr_len = 0;
    int64_t file_size = 0;
    coax_t_TmTensor *tensors = NULL;
    uint8_t meta_sha[32];
    coax_t_TmInspectResult insp;
    if (psionic_tm_inspect_file_header(in_path, &hdr_buf, &hdr_len, &file_size,
                                       &tensors, meta_sha, &insp, NULL, NULL, err, sizeof(err)) != 0) {
        fprintf(stderr, "psionic-manifest sign: %s\n", err);
        memset(seed, 0, sizeof(seed));
        return 1;
    }
    if (embed_gguf && insp.format != 1) {
        fprintf(stderr, "psionic-manifest sign: --embed-gguf requires a GGUF v3 input file\n");
        free(hdr_buf); free(tensors); memset(seed, 0, sizeof(seed));
        return 2;
    }

    FILE *fp = fopen(in_path, "rb");
    if (!fp || psionic_tm_hash_tensors_fp(fp, tensors, insp.tensor_count, err, sizeof(err)) != 0) {
        if (fp) fclose(fp);
        fprintf(stderr, "psionic-manifest sign: %s\n", err[0] ? err : "failed hashing tensors");
        free(hdr_buf); free(tensors); memset(seed, 0, sizeof(seed));
        return 1;
    }
    fclose(fp);

    size_t man_cap = (size_t)insp.tensor_count * 512u + 65536u;
    uint8_t *man_buf = (uint8_t *)malloc(man_cap);
    if (!man_buf) { free(hdr_buf); free(tensors); memset(seed, 0, sizeof(seed)); return 1; }
    uint8_t root32[32];
    coax_v_u8 mv = { meta_sha, 32 };
    coax_v_t_TmTensor tv = { tensors, insp.tensor_count };
    coax_v_u8 ob = { man_buf, (int64_t)man_cap };
    coax_v_u8 rv = { root32, 32 };
    coax_t_TmSerResult ser = tm_serialize_body(insp.format, mv, tv, insp.tensor_count, ob, rv);
    if ((uint8_t)ser.status != 0) {
        fprintf(stderr, "psionic-manifest sign: serialize failed (%s)\n", psionic_tm_status_str((uint8_t)ser.status));
        free(man_buf); free(hdr_buf); free(tensors); memset(seed, 0, sizeof(seed));
        return 1;
    }

    uint8_t pk[32], sig[64];
    coax_v_u8 sv = { seed, 32 }, pkv = { pk, 32 }, sigv = { sig, 64 };
    if (!tm_sign_ed25519(rv, sv, pkv, sigv)) {
        fprintf(stderr, "psionic-manifest sign: Ed25519 sign failed\n");
        free(man_buf); free(hdr_buf); free(tensors); memset(seed, 0, sizeof(seed));
        return 1;
    }
    memset(seed, 0, sizeof(seed));

    int64_t sig_start = ser.total_len;
    int64_t pos = tm_append_sig_line(PSIONIC_TM_ALG_ED25519, pkv, sigv, ob, sig_start);
    if (pos < 0) {
        fprintf(stderr, "psionic-manifest sign: failed appending Ed25519 signature\n");
        free(man_buf); free(hdr_buf); free(tensors);
        return 1;
    }

    if (pq_alg_str) {
        uint8_t pq_alg = psionic_tm_parse_pq_alg(pq_alg_str);
        if (pq_alg == PSIONIC_TM_ALG_NONE || !pq_key_arg || !pq_pk_arg) {
            fprintf(stderr, "psionic-manifest sign: --pq-alg requires --pq-key and --pq-pubkey\n");
            free(man_buf); free(hdr_buf); free(tensors);
            return 2;
        }
        if (pq_alg == PSIONIC_TM_ALG_MLDSA65) {
            uint8_t *mpk = (uint8_t *)malloc(1952);
            uint8_t *msk = (uint8_t *)malloc(4032);
            uint8_t *msig = (uint8_t *)malloc(3309);
            coax_t_MlDsaWork *ws = (coax_t_MlDsaWork *)calloc(1, sizeof(coax_t_MlDsaWork));
            if (!mpk || !msk || !msig || !ws ||
                pm_load_key_bytes(pq_key_arg, msk, 4032, err, sizeof(err)) != 0 ||
                psionic_tm_hex_decode_cli(pq_pk_arg, mpk, 1952) != 0) {
                fprintf(stderr, "psionic-manifest sign: invalid ML-DSA-65 key/pubkey (%s)\n", err);
                return 1;
            }
            coax_v_t_MlDsaWork wsv = { ws, 1 };
            coax_v_u8 mskv = { msk, 4032 }, msigv = { msig, 3309 }, mpkv = { mpk, 1952 };
            if (!tm_sign_mldsa65(wsv, rv, mskv, msigv)) { fprintf(stderr, "ML-DSA-65 sign failed\n"); return 1; }
            pos = tm_append_sig_line(PSIONIC_TM_ALG_MLDSA65, mpkv, msigv, ob, pos);
            memset(msk, 0, 4032); free(msk); free(mpk); free(msig); free(ws);
        } else {
            size_t sig_sz = (pq_alg == PSIONIC_TM_ALG_SLHDSA128S) ? 7856u : 17088u;
            uint8_t spk[32], ssk[64];
            uint8_t *ssig = (uint8_t *)malloc(sig_sz);
            coax_t_SlhDsaWork *ws = (coax_t_SlhDsaWork *)calloc(1, sizeof(coax_t_SlhDsaWork));
            if (!ssig || !ws ||
                pm_load_key_bytes(pq_key_arg, ssk, 64, err, sizeof(err)) != 0 ||
                psionic_tm_hex_decode_cli(pq_pk_arg, spk, 32) != 0) {
                fprintf(stderr, "psionic-manifest sign: invalid SLH-DSA key/pubkey (%s)\n", err);
                return 1;
            }
            coax_v_t_SlhDsaWork wsv = { ws, 1 };
            coax_v_u8 sskv = { ssk, 64 }, ssigv = { ssig, (int64_t)sig_sz }, spkv = { spk, 32 };
            if (!tm_sign_slhdsa(pq_alg, wsv, rv, sskv, ssigv)) { fprintf(stderr, "SLH-DSA sign failed\n"); return 1; }
            pos = tm_append_sig_line(pq_alg, spkv, ssigv, ob, pos);
            memset(ssk, 0, 64); free(ssig); free(ws);
        }
        if (pos < 0) { fprintf(stderr, "psionic-manifest sign: failed appending PQ signature\n"); return 1; }
    }

    char default_out[2048];
    if (!out_path) {
        if (embed_gguf) {
            out_path = in_path;
        } else {
            snprintf(default_out, sizeof(default_out), "%s.psig", in_path);
            out_path = default_out;
        }
    }

    if (embed_gguf) {
        size_t new_hdr_cap = hdr_len + (size_t)pos + 4096u;
        uint8_t *new_hdr = (uint8_t *)malloc(new_hdr_cap);
        coax_t_PgMeta   *mw  = (coax_t_PgMeta   *)calloc(PSIONIC_TM_MAX_TENSORS, sizeof(coax_t_PgMeta));
        coax_t_PgMeta   *mt  = (coax_t_PgMeta   *)calloc(PSIONIC_TM_MAX_TENSORS, sizeof(coax_t_PgMeta));
        coax_t_PgTensor *pt  = (coax_t_PgTensor *)calloc(PSIONIC_TM_MAX_TENSORS, sizeof(coax_t_PgTensor));
        coax_t_PgTensor *ptt = (coax_t_PgTensor *)calloc(PSIONIC_TM_MAX_TENSORS, sizeof(coax_t_PgTensor));
        if (!new_hdr || !mw || !mt || !pt || !ptt) { return 1; }
        coax_v_u8 old_hv = { hdr_buf, (int64_t)hdr_len };
        coax_v_u8 man_kv = { man_buf, sig_start };
        coax_v_u8 sig_kv = { man_buf + sig_start, pos - sig_start };
        coax_v_t_PgMeta mwv = { mw, (int64_t)PSIONIC_TM_MAX_TENSORS }, mtv = { mt, (int64_t)PSIONIC_TM_MAX_TENSORS };
        coax_v_t_PgTensor ptv = { pt, (int64_t)PSIONIC_TM_MAX_TENSORS }, pttv = { ptt, (int64_t)PSIONIC_TM_MAX_TENSORS };
        coax_v_u8 new_hv = { new_hdr, (int64_t)new_hdr_cap };
        coax_t_TmEmbedResult er = tm_gguf_embed_header(old_hv, file_size, man_kv, sig_kv, mwv, mtv, ptv, pttv, new_hv);
        free(mw); free(mt); free(pt); free(ptt);
        if ((uint8_t)er.status != 0) {
            fprintf(stderr, "psionic-manifest sign: embed header failed (%s)\n", psionic_tm_status_str((uint8_t)er.status));
            free(new_hdr); free(man_buf); free(hdr_buf); free(tensors);
            return 1;
        }
        char staging[2048];
#ifdef _WIN32
        snprintf(staging, sizeof(staging), "%s.staging.%lu", out_path, (unsigned long)GetCurrentProcessId());
#else
        snprintf(staging, sizeof(staging), "%s.staging.%ld", out_path, (long)getpid());
#endif
        FILE *in_f = fopen(in_path, "rb");
        FILE *st_f = fopen(staging, "wb");
        if (!in_f || !st_f) {
            if (in_f) fclose(in_f);
            if (st_f) fclose(st_f);
            fprintf(stderr, "psionic-manifest sign: cannot open files for embedded GGUF rewrite\n");
            free(new_hdr); free(man_buf); free(hdr_buf); free(tensors);
            return 1;
        }
        int ok = (fwrite(new_hdr, 1, (size_t)er.header_len, st_f) == (size_t)er.header_len);
        if (ok && er.old_data_offset > 0 && file_size > er.old_data_offset) {
            ok = (pm_copy_fp_range(in_f, er.old_data_offset, st_f, er.header_len, file_size - er.old_data_offset, err, sizeof(err)) == 0);
        }
        if (ok && fflush(st_f) != 0) ok = 0;
#ifndef _WIN32
        if (ok && fsync(fileno(st_f)) != 0) ok = 0;
#endif
        fclose(in_f);
        if (fclose(st_f) != 0) ok = 0;
        free(new_hdr);
        if (!ok || rename(staging, out_path) != 0) {
            remove(staging);
            fprintf(stderr, "psionic-manifest sign: failed writing embedded GGUF '%s'\n", out_path);
            free(man_buf); free(hdr_buf); free(tensors);
            return 1;
        }
    } else {
        if (pm_write_atomic(out_path, man_buf, (size_t)pos, 0, err, sizeof(err)) != 0) {
            fprintf(stderr, "psionic-manifest sign: %s\n", err);
            free(man_buf); free(hdr_buf); free(tensors);
            return 1;
        }
    }

    char root_hex[65], meta_hex[65], pk_hex[65];
    psionic_tm_hex_encode(root32, 32, root_hex);
    psionic_tm_hex_encode(meta_sha, 32, meta_hex);
    psionic_tm_hex_encode(pk, 32, pk_hex);
    printf("{\"ok\":true,\"format\":\"%s\",\"mode\":\"%s\",\"tensors\":%" PRId64
           ",\"metadata_sha256\":\"%s\",\"manifest_root\":\"%s\",\"signer_pubkey\":\"%s\",\"out\":\"%s\"}\n",
           insp.format == 1 ? "gguf-v3" : "safetensors",
           embed_gguf ? "embedded-gguf" : "detached-psig",
           insp.tensor_count, meta_hex, root_hex, pk_hex, out_path);

    free(man_buf); free(hdr_buf); free(tensors);
    return 0;
}

static int cmd_verify(int argc, char **argv) {
    const char *in_path = NULL;
    const char *man_path = NULL;
    const char *pk_hex = NULL;
    const char *pq_alg_str = NULL;
    const char *pq_pk_hex = NULL;
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--in") == 0 && i + 1 < argc) in_path = argv[++i];
        else if (strcmp(argv[i], "--manifest") == 0 && i + 1 < argc) man_path = argv[++i];
        else if (strcmp(argv[i], "--pubkey") == 0 && i + 1 < argc) pk_hex = argv[++i];
        else if (strcmp(argv[i], "--pq-alg") == 0 && i + 1 < argc) pq_alg_str = argv[++i];
        else if (strcmp(argv[i], "--pq-pubkey") == 0 && i + 1 < argc) pq_pk_hex = argv[++i];
        else {
            fprintf(stderr, "usage: psionic-manifest verify --in <model> [--manifest <file.psig>] --pubkey <hex> [--pq-alg <alg> --pq-pubkey <hex>]\n");
            return 2;
        }
    }
    if (!in_path || !pk_hex) {
        fprintf(stderr, "psionic-manifest verify: --in and --pubkey are required\n");
        return 2;
    }
    uint8_t pq_alg = pq_alg_str ? psionic_tm_parse_pq_alg(pq_alg_str) : PSIONIC_TM_ALG_NONE;
    if (pq_alg_str && (pq_alg == PSIONIC_TM_ALG_NONE || !pq_pk_hex)) {
        fprintf(stderr, "psionic-manifest verify: invalid --pq-alg or missing --pq-pubkey\n");
        return 2;
    }

    PsionicTmVerifyInfo info;
    char err[512] = {0};
    if (psionic_tm_verify_model_file(in_path, man_path, pk_hex, pq_alg, pq_pk_hex, &info, err, sizeof(err)) != 0) {
        fprintf(stderr, "psionic-manifest verify: REFUSED: %s\n", err);
        return 1;
    }
    printf("{\"ok\":true,\"format\":\"%s\",\"mode\":\"%s\",\"tensors\":%" PRId64
           ",\"metadata_sha256\":\"%s\",\"manifest_root\":\"%s\"}\n",
           info.format == 1 ? "gguf-v3" : "safetensors",
           info.used_embedded ? "embedded-gguf" : "detached-psig",
           info.tensor_count, info.metadata_sha256_hex, info.manifest_root_hex);
    return 0;
}

static int cmd_diff(int argc, char **argv) {
    const char *old_path = NULL;
    const char *new_path = NULL;
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--old") == 0 && i + 1 < argc) old_path = argv[++i];
        else if (strcmp(argv[i], "--new") == 0 && i + 1 < argc) new_path = argv[++i];
        else {
            fprintf(stderr, "usage: psionic-manifest diff --old <old.psig> --new <new.psig>\n");
            return 2;
        }
    }
    if (!old_path || !new_path) {
        fprintf(stderr, "psionic-manifest diff: --old and --new are required\n");
        return 2;
    }
    char err[512] = {0};
    uint8_t *old_buf = NULL, *new_buf = NULL;
    size_t old_len = 0, new_len = 0;
    if (psionic_tm_read_file_bounded(old_path, PSIONIC_TM_MAX_PSIG_BYTES, &old_buf, &old_len, err, sizeof(err)) != 0 ||
        psionic_tm_read_file_bounded(new_path, PSIONIC_TM_MAX_PSIG_BYTES, &new_buf, &new_len, err, sizeof(err)) != 0) {
        fprintf(stderr, "psionic-manifest diff: %s\n", err);
        free(old_buf); free(new_buf);
        return 1;
    }
    coax_t_TmTensor *old_t = (coax_t_TmTensor *)calloc(PSIONIC_TM_MAX_TENSORS, sizeof(coax_t_TmTensor));
    coax_t_TmTensor *new_t = (coax_t_TmTensor *)calloc(PSIONIC_TM_MAX_TENSORS, sizeof(coax_t_TmTensor));
    coax_t_TdsLocalSplice *unch = (coax_t_TdsLocalSplice *)calloc(PSIONIC_TM_MAX_TENSORS, sizeof(coax_t_TdsLocalSplice));
    coax_t_TdsFetchRange  *fch  = (coax_t_TdsFetchRange  *)calloc(PSIONIC_TM_MAX_TENSORS, sizeof(coax_t_TdsFetchRange));
    coax_v_u8 ov = { old_buf, (int64_t)old_len }, nv = { new_buf, (int64_t)new_len };
    coax_v_t_TmTensor otv = { old_t, (int64_t)PSIONIC_TM_MAX_TENSORS }, ntv = { new_t, (int64_t)PSIONIC_TM_MAX_TENSORS };
    coax_v_t_TdsLocalSplice uv = { unch, (int64_t)PSIONIC_TM_MAX_TENSORS };
    coax_v_t_TdsFetchRange  fv = { fch,  (int64_t)PSIONIC_TM_MAX_TENSORS };

    coax_t_TdsDeltaPlan plan = tds_diff_manifests(ov, nv, otv, ntv, uv, fv);
    if ((uint8_t)plan.status != 0) {
        fprintf(stderr, "psionic-manifest diff: failed (status=%u)\n", (unsigned)plan.status);
        free(old_buf); free(new_buf); free(old_t); free(new_t); free(unch); free(fch);
        return 1;
    }
    double savings_pct = (plan.total_tensor_bytes > 0)
        ? (100.0 * (double)plan.unchanged_bytes / (double)plan.total_tensor_bytes) : 0.0;
    printf("{\"ok\":true,\"format\":\"%s\",\"header_changed\":%s,\"unchanged_tensors\":%" PRId64
           ",\"changed_tensors\":%" PRId64 ",\"unchanged_bytes\":%" PRId64
           ",\"fetch_bytes\":%" PRId64 ",\"total_tensor_bytes\":%" PRId64
           ",\"byte_savings_pct\":%.2f,\"changed\":[",
           plan.format == 1 ? "gguf-v3" : "safetensors",
           plan.header_changed ? "true" : "false",
           plan.unchanged_count, plan.fetch_count,
           plan.unchanged_bytes, plan.fetch_bytes, plan.total_tensor_bytes, savings_pct);
    for (int64_t i = 0; i < plan.fetch_count; i++) {
        coax_t_TmTensor *tt = &new_t[fch[i].target_index];
        if (i > 0) printf(",");
        printf("{\"name\":\"%.*s\",\"offset\":%" PRId64 ",\"bytes\":%" PRId64 "}",
               (int)tt->name.count, tt->name.data, tt->offset, tt->bytes);
    }
    printf("]}\n");

    free(old_buf); free(new_buf); free(old_t); free(new_t); free(unch); free(fch);
    return 0;
}

/* Compact binary delta format `PSDELTA1`:
   [0..8)   "PSDELTA1"
   [8..16)  u64_le target_file_size
   [16..24) u64_le target_data_offset (exact length of target header prefix)
   [24..32) u64_le fetched_tensor_count
   [32..32+target_data_offset) target header prefix bytes
   followed by `fetched_tensor_count` entries of:
     u64_le target_file_offset, u64_le bytes, raw payload bytes[bytes]
*/
static void pm_store_le64(uint8_t out[8], uint64_t v) {
    for (int i = 0; i < 8; i++) out[i] = (uint8_t)((v >> (i * 8)) & 0xFFu);
}
static uint64_t pm_load_le64(const uint8_t in[8]) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= ((uint64_t)in[i]) << (i * 8);
    return v;
}

static int cmd_extract_delta(int argc, char **argv) {
    const char *src_path = NULL, *old_man = NULL, *new_man = NULL, *out_path = NULL;
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--source") == 0 && i + 1 < argc) src_path = argv[++i];
        else if (strcmp(argv[i], "--old") == 0 && i + 1 < argc) old_man = argv[++i];
        else if (strcmp(argv[i], "--new") == 0 && i + 1 < argc) new_man = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else {
            fprintf(stderr, "usage: psionic-manifest extract-delta --source <v2_model> --old <v1.psig> --new <v2.psig> --out <delta.pdelta>\n");
            return 2;
        }
    }
    if (!src_path || !old_man || !new_man || !out_path) {
        fprintf(stderr, "psionic-manifest extract-delta: --source, --old, --new, and --out are required\n");
        return 2;
    }

    char err[512] = {0};
    uint8_t *old_buf = NULL, *new_buf = NULL, *hdr_buf = NULL;
    size_t old_len = 0, new_len = 0, hdr_len = 0;
    int64_t file_size = 0;
    coax_t_TmTensor *src_t = NULL;
    uint8_t meta_sha[32];
    coax_t_TmInspectResult insp;
    if (psionic_tm_read_file_bounded(old_man, PSIONIC_TM_MAX_PSIG_BYTES, &old_buf, &old_len, err, sizeof(err)) != 0 ||
        psionic_tm_read_file_bounded(new_man, PSIONIC_TM_MAX_PSIG_BYTES, &new_buf, &new_len, err, sizeof(err)) != 0 ||
        psionic_tm_inspect_file_header(src_path, &hdr_buf, &hdr_len, &file_size, &src_t, meta_sha, &insp, NULL, NULL, err, sizeof(err)) != 0) {
        fprintf(stderr, "psionic-manifest extract-delta: %s\n", err);
        free(old_buf); free(new_buf); free(hdr_buf); free(src_t);
        return 1;
    }

    coax_t_TmTensor *old_t = (coax_t_TmTensor *)calloc(PSIONIC_TM_MAX_TENSORS, sizeof(coax_t_TmTensor));
    coax_t_TmTensor *new_t = (coax_t_TmTensor *)calloc(PSIONIC_TM_MAX_TENSORS, sizeof(coax_t_TmTensor));
    coax_t_TdsLocalSplice *unch = (coax_t_TdsLocalSplice *)calloc(PSIONIC_TM_MAX_TENSORS, sizeof(coax_t_TdsLocalSplice));
    coax_t_TdsFetchRange  *fch  = (coax_t_TdsFetchRange  *)calloc(PSIONIC_TM_MAX_TENSORS, sizeof(coax_t_TdsFetchRange));
    coax_v_u8 ov = { old_buf, (int64_t)old_len }, nv = { new_buf, (int64_t)new_len };
    coax_v_t_TmTensor otv = { old_t, (int64_t)PSIONIC_TM_MAX_TENSORS }, ntv = { new_t, (int64_t)PSIONIC_TM_MAX_TENSORS };
    coax_v_t_TdsLocalSplice uv = { unch, (int64_t)PSIONIC_TM_MAX_TENSORS };
    coax_v_t_TdsFetchRange  fv = { fch,  (int64_t)PSIONIC_TM_MAX_TENSORS };

    coax_t_TdsDeltaPlan plan = tds_diff_manifests(ov, nv, otv, ntv, uv, fv);
    if ((uint8_t)plan.status != 0) {
        fprintf(stderr, "psionic-manifest extract-delta: diff failed (status=%u)\n", (unsigned)plan.status);
        return 1;
    }

    FILE *in_f = fopen(src_path, "rb");
    FILE *out_f = fopen(out_path, "wb");
    if (!in_f || !out_f) {
        if (in_f) fclose(in_f);
        if (out_f) fclose(out_f);
        fprintf(stderr, "psionic-manifest extract-delta: cannot open files\n");
        return 1;
    }

    uint8_t d_hdr[32];
    memcpy(d_hdr, "PSDELTA1", 8);
    pm_store_le64(d_hdr + 8,  (uint64_t)file_size);
    pm_store_le64(d_hdr + 16, (uint64_t)insp.data_offset);
    pm_store_le64(d_hdr + 24, (uint64_t)plan.fetch_count);
    int ok = (fwrite(d_hdr, 1, 32, out_f) == 32) &&
             (fwrite(hdr_buf, 1, (size_t)insp.data_offset, out_f) == (size_t)insp.data_offset);

    for (int64_t i = 0; ok && i < plan.fetch_count; i++) {
        int64_t t_off = insp.data_offset + new_t[fch[i].target_index].offset;
        int64_t t_len = fch[i].bytes;
        uint8_t rh[16];
        pm_store_le64(rh,     (uint64_t)t_off);
        pm_store_le64(rh + 8, (uint64_t)t_len);
        if (fwrite(rh, 1, 16, out_f) != 16) { ok = 0; break; }
        int64_t dst_pos = (int64_t)psionic_tm_ftell64(out_f);
        if (pm_copy_fp_range(in_f, t_off, out_f, dst_pos, t_len, err, sizeof(err)) != 0) { ok = 0; break; }
    }
    fclose(in_f);
    if (fclose(out_f) != 0) ok = 0;
    if (!ok) {
        remove(out_path);
        fprintf(stderr, "psionic-manifest extract-delta: failed writing delta\n");
        return 1;
    }

    printf("{\"ok\":true,\"unchanged_tensors\":%" PRId64 ",\"fetched_tensors\":%" PRId64
           ",\"unchanged_bytes\":%" PRId64 ",\"fetched_tensor_bytes\":%" PRId64
           ",\"header_bytes\":%" PRId64 ",\"delta_out\":\"%s\"}\n",
           plan.unchanged_count, plan.fetch_count, plan.unchanged_bytes, plan.fetch_bytes,
           insp.data_offset, out_path);

    free(old_buf); free(new_buf); free(hdr_buf); free(src_t);
    free(old_t); free(new_t); free(unch); free(fch);
    return 0;
}

static int cmd_apply_delta(int argc, char **argv) {
    const char *local_path = NULL, *local_man = NULL, *target_man = NULL;
    const char *pk_hex = NULL, *delta_path = NULL, *out_path = NULL;
    const char *pq_alg_str = NULL, *pq_pk_hex = NULL;
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--local") == 0 && i + 1 < argc) local_path = argv[++i];
        else if (strcmp(argv[i], "--local-manifest") == 0 && i + 1 < argc) local_man = argv[++i];
        else if (strcmp(argv[i], "--target-manifest") == 0 && i + 1 < argc) target_man = argv[++i];
        else if (strcmp(argv[i], "--pubkey") == 0 && i + 1 < argc) pk_hex = argv[++i];
        else if (strcmp(argv[i], "--delta") == 0 && i + 1 < argc) delta_path = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--pq-alg") == 0 && i + 1 < argc) pq_alg_str = argv[++i];
        else if (strcmp(argv[i], "--pq-pubkey") == 0 && i + 1 < argc) pq_pk_hex = argv[++i];
        else {
            fprintf(stderr, "usage: psionic-manifest apply-delta --local <v1> --local-manifest <v1.psig> --target-manifest <v2.psig> --pubkey <hex> --delta <delta.pdelta> --out <v2_out>\n");
            return 2;
        }
    }
    if (!local_path || !local_man || !target_man || !pk_hex || !delta_path || !out_path) {
        fprintf(stderr, "psionic-manifest apply-delta: missing required flags\n");
        return 2;
    }

    char err[512] = {0};
    uint8_t trusted_pk[32];
    if (psionic_tm_hex_decode_cli(pk_hex, trusted_pk, 32) != 0) {
        fprintf(stderr, "psionic-manifest apply-delta: invalid --pubkey hex\n");
        return 2;
    }
    uint8_t pq_alg = pq_alg_str ? psionic_tm_parse_pq_alg(pq_alg_str) : PSIONIC_TM_ALG_NONE;

    uint8_t *lman_buf = NULL, *tman_buf = NULL, *lhdr_buf = NULL;
    size_t lman_len = 0, tman_len = 0, lhdr_len = 0;
    int64_t lfile_size = 0;
    coax_t_TmTensor *local_insp_t = NULL;
    uint8_t lmeta_sha[32];
    coax_t_TmInspectResult linsp;
    if (psionic_tm_read_file_bounded(local_man, PSIONIC_TM_MAX_PSIG_BYTES, &lman_buf, &lman_len, err, sizeof(err)) != 0 ||
        psionic_tm_read_file_bounded(target_man, PSIONIC_TM_MAX_PSIG_BYTES, &tman_buf, &tman_len, err, sizeof(err)) != 0 ||
        psionic_tm_inspect_file_header(local_path, &lhdr_buf, &lhdr_len, &lfile_size, &local_insp_t, lmeta_sha, &linsp, NULL, NULL, err, sizeof(err)) != 0) {
        fprintf(stderr, "psionic-manifest apply-delta: %s\n", err);
        return 1;
    }
    free(lhdr_buf); free(local_insp_t);

    /* Read delta header (target_file_size, target_data_offset, fetched_count). */
    FILE *df = fopen(delta_path, "rb");
    if (!df) { fprintf(stderr, "psionic-manifest apply-delta: cannot open '%s'\n", delta_path); return 1; }
    uint8_t d_hdr[32];
    if (fread(d_hdr, 1, 32, df) != 32 || memcmp(d_hdr, "PSDELTA1", 8) != 0) {
        fclose(df);
        fprintf(stderr, "psionic-manifest apply-delta: invalid delta header\n");
        return 1;
    }
    int64_t target_file_size = (int64_t)pm_load_le64(d_hdr + 8);
    int64_t target_data_off  = (int64_t)pm_load_le64(d_hdr + 16);
    int64_t delta_count      = (int64_t)pm_load_le64(d_hdr + 24);
    if (target_data_off < 10 || target_data_off > (int64_t)PSIONIC_TM_MAX_HEADER_BYTES || target_file_size < target_data_off) {
        fclose(df);
        fprintf(stderr, "psionic-manifest apply-delta: invalid delta sizes\n");
        return 1;
    }

    /* Fail-closed signature verification + diff plan via #authority tds_plan_signed_delta! */
    coax_t_TmTensor *lt_buf = (coax_t_TmTensor *)calloc(PSIONIC_TM_MAX_TENSORS, sizeof(coax_t_TmTensor));
    coax_t_TmTensor *tt_buf = (coax_t_TmTensor *)calloc(PSIONIC_TM_MAX_TENSORS, sizeof(coax_t_TmTensor));
    coax_t_TdsLocalSplice *unch = (coax_t_TdsLocalSplice *)calloc(PSIONIC_TM_MAX_TENSORS, sizeof(coax_t_TdsLocalSplice));
    coax_t_TdsFetchRange  *fch  = (coax_t_TdsFetchRange  *)calloc(PSIONIC_TM_MAX_TENSORS, sizeof(coax_t_TdsFetchRange));
    coax_v_u8 lmv = { lman_buf, (int64_t)lman_len }, tmv = { tman_buf, (int64_t)tman_len }, pkv = { trusted_pk, 32 };
    coax_v_t_TmTensor ltv = { lt_buf, (int64_t)PSIONIC_TM_MAX_TENSORS }, ttv = { tt_buf, (int64_t)PSIONIC_TM_MAX_TENSORS };
    coax_v_t_TdsLocalSplice uv = { unch, (int64_t)PSIONIC_TM_MAX_TENSORS };
    coax_v_t_TdsFetchRange  fv = { fch,  (int64_t)PSIONIC_TM_MAX_TENSORS };

    coax_t_TdsDeltaPlan plan = tds_plan_signed_delta(lmv, linsp.data_offset, tmv, target_data_off, pkv, ltv, ttv, uv, fv);
    if ((uint8_t)plan.status != 0) {
        fclose(df);
        fprintf(stderr, "psionic-manifest apply-delta: REFUSED before splice (plan status=%u)\n", (unsigned)plan.status);
        return 1;
    }
    if (delta_count != plan.fetch_count) {
        fclose(df);
        fprintf(stderr, "psionic-manifest apply-delta: delta range count (%" PRId64 ") != plan fetch_count (%" PRId64 ")\n",
                delta_count, plan.fetch_count);
        return 1;
    }

    char staging[2048];
#ifdef _WIN32
    snprintf(staging, sizeof(staging), "%s.staging.%lu", out_path, (unsigned long)GetCurrentProcessId());
#else
    snprintf(staging, sizeof(staging), "%s.staging.%ld", out_path, (long)getpid());
#endif
    FILE *lf = fopen(local_path, "rb");
    FILE *sf = fopen(staging, "wb+");
    if (!lf || !sf) {
        if (lf) fclose(lf);
        if (sf) fclose(sf);
        fclose(df);
        fprintf(stderr, "psionic-manifest apply-delta: cannot open local/staging files\n");
        return 1;
    }

    /* Pre-size staging file with zeros so GGUF inter-tensor alignment padding is strictly 0. */
    int ok = 1;
    if (target_file_size > 0) {
        uint8_t z = 0;
        if (psionic_tm_fseek64(sf, target_file_size - 1, SEEK_SET) != 0 || fwrite(&z, 1, 1, sf) != 1) ok = 0;
    }
    /* 1. Copy target header prefix from delta. */
    if (ok && pm_copy_fp_range(df, 32, sf, 0, target_data_off, err, sizeof(err)) != 0) ok = 0;
    /* 2. Splice unchanged tensors locally from local checkpoint. */
    for (int64_t i = 0; ok && i < plan.unchanged_count; i++) {
        if (pm_copy_fp_range(lf, unch[i].local_file_offset, sf, unch[i].target_file_offset, unch[i].bytes, err, sizeof(err)) != 0) {
            ok = 0;
        }
    }
    /* 3. Write fetched changed tensor ranges from delta. */
    int64_t dpos = 32 + target_data_off;
    for (int64_t i = 0; ok && i < plan.fetch_count; i++) {
        uint8_t rh[16];
        if (psionic_tm_fseek64(df, dpos, SEEK_SET) != 0 || fread(rh, 1, 16, df) != 16) { ok = 0; break; }
        int64_t r_off = (int64_t)pm_load_le64(rh);
        int64_t r_len = (int64_t)pm_load_le64(rh + 8);
        if (r_off != fch[i].target_file_offset || r_len != fch[i].bytes) {
            snprintf(err, sizeof(err), "delta range %" PRId64 " offset/len mismatch", i);
            ok = 0;
            break;
        }
        dpos += 16;
        if (pm_copy_fp_range(df, dpos, sf, r_off, r_len, err, sizeof(err)) != 0) { ok = 0; break; }
        dpos += r_len;
    }

    if (ok && fflush(sf) != 0) ok = 0;
#ifndef _WIN32
    if (ok && fsync(fileno(sf)) != 0) ok = 0;
#endif
    fclose(lf);
    fclose(df);
    if (fclose(sf) != 0) ok = 0;

    if (!ok) {
        remove(staging);
        fprintf(stderr, "psionic-manifest apply-delta: splice failed (%s)\n", err);
        return 1;
    }

    /* 4. Re-verify EVERY tensor SHA-256 + metadata_sha256 + signature on staging file BEFORE atomic rename! */
    PsionicTmVerifyInfo vinfo;
    if (psionic_tm_verify_model_file(staging, target_man, pk_hex, pq_alg, pq_pk_hex, &vinfo, err, sizeof(err)) != 0) {
        remove(staging);
        fprintf(stderr, "psionic-manifest apply-delta: REFUSED post-splice verification (%s); staging deleted\n", err);
        return 1;
    }

    /* 5. Atomic rename only after complete re-verification passes! */
#ifdef _WIN32
    (void)remove(out_path);
#endif
    if (rename(staging, out_path) != 0) {
        remove(staging);
        fprintf(stderr, "psionic-manifest apply-delta: atomic rename failed: %s\n", strerror(errno));
        return 1;
    }

    printf("{\"ok\":true,\"format\":\"%s\",\"unchanged_tensors\":%" PRId64 ",\"fetched_tensors\":%" PRId64
           ",\"unchanged_bytes\":%" PRId64 ",\"fetched_bytes\":%" PRId64
           ",\"manifest_root\":\"%s\",\"out\":\"%s\"}\n",
           vinfo.format == 1 ? "gguf-v3" : "safetensors",
           plan.unchanged_count, plan.fetch_count,
           plan.unchanged_bytes, plan.fetch_bytes,
           vinfo.manifest_root_hex, out_path);

    free(lman_buf); free(tman_buf); free(lt_buf); free(tt_buf); free(unch); free(fch);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
                "Usage: %s <subcommand> [options]\n"
                "  keygen        --out-seed <file> [--pq-alg <alg> --out-pq-sk <file>]\n"
                "  sign          --in <model.gguf|safetensors> --key <key> [--embed-gguf | --out <file.psig>]\n"
                "  verify        --in <model> [--manifest <file.psig>] --pubkey <hex>\n"
                "  diff          --old <old.psig> --new <new.psig>\n"
                "  extract-delta --source <v2> --old <v1.psig> --new <v2.psig> --out <delta.pdelta>\n"
                "  apply-delta   --local <v1> --local-manifest <v1.psig> --target-manifest <v2.psig> --pubkey <hex> --delta <delta.pdelta> --out <v2_out>\n",
                argv[0]);
        return 2;
    }
    if (strcmp(argv[1], "keygen") == 0)        return cmd_keygen(argc - 2, argv + 2);
    if (strcmp(argv[1], "sign") == 0)          return cmd_sign(argc - 2, argv + 2);
    if (strcmp(argv[1], "verify") == 0)        return cmd_verify(argc - 2, argv + 2);
    if (strcmp(argv[1], "diff") == 0)          return cmd_diff(argc - 2, argv + 2);
    if (strcmp(argv[1], "extract-delta") == 0) return cmd_extract_delta(argc - 2, argv + 2);
    if (strcmp(argv[1], "apply-delta") == 0)   return cmd_apply_delta(argc - 2, argv + 2);
    fprintf(stderr, "psionic-manifest: unknown subcommand '%s'\n", argv[1]);
    return 2;
}
