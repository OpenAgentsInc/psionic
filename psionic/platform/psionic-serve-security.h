/* Firm reason: 5 (shared C11/C++17 host platform glue for #authority http-guard.coax and
   cache-security.coax across qwen4-serve, inkling-serve, deepseek-tpu-serve, and ergo-tpu-serve:
   OS CSPRNG, volatile zeroization, 0700/0600 filesystem permissions, HKDF tenant derivation,
   Host/Origin HTTP admission, and streaming 4096-byte PSQ4ENC2 snapshot encryption). */
#ifndef PSIONIC_SERVE_SECURITY_H
#define PSIONIC_SERVE_SECURITY_H

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <bcrypt.h>
#include <direct.h>
#include <io.h>
#else
#include <unistd.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define PSIONIC_SEC_UNUSED __attribute__((unused))
#else
#define PSIONIC_SEC_UNUSED
#endif

#define PSIONIC_ENC_V2_MAGIC       "PSQ4ENC2"
#define PSIONIC_ENC_V2_HDR_BYTES   80u
#define PSIONIC_ENC_V2_CHUNK_MAX   4096u
#define PSIONIC_ENC_V2_TAG_BYTES   16u
#define PSIONIC_DEFAULT_ZDR_TTL_S  3600

PSIONIC_SEC_UNUSED static void psionic_secure_zero(void *ptr, size_t len) {
    if (!ptr || len == 0) return;
    volatile uint8_t *vp = (volatile uint8_t *)ptr;
    for (size_t i = 0; i < len; i++) {
        vp[i] = 0u;
    }
}

PSIONIC_SEC_UNUSED static int psionic_csprng_bytes(uint8_t *out, size_t len) {
    if (!out && len > 0) return -1;
    if (len == 0) return 0;
#if defined(__APPLE__) && defined(_DARWIN_C_SOURCE)
    arc4random_buf(out, len);
    return 0;
#elif defined(_WIN32)
    NTSTATUS st = BCryptGenRandom(NULL, (PUCHAR)out, (ULONG)len, BCRYPT_USE_SYSTEM_PREFERRED_RNG);
    return (st == 0) ? 0 : -1;
#else
    int fd = open("/dev/urandom", O_RDONLY
#ifdef O_CLOEXEC
                  | O_CLOEXEC
#endif
    );
    if (fd < 0) return -1;
    size_t off = 0;
    while (off < len) {
        ssize_t n = read(fd, out + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return -1;
        }
        if (n == 0) {
            close(fd);
            return -1;
        }
        off += (size_t)n;
    }
    close(fd);
    return 0;
#endif
}

PSIONIC_SEC_UNUSED static int psionic_mkdir_0700_recursive(const char *dir_path) {
    if (!dir_path || !dir_path[0]) return -1;
    char tmp[1024];
    size_t n = strlen(dir_path);
    if (n >= sizeof(tmp)) return -1;
    memcpy(tmp, dir_path, n + 1u);
    while (n > 1 && (tmp[n - 1] == '/' || tmp[n - 1] == '\\')) {
        tmp[--n] = '\0';
    }
    for (size_t i = 1; i < n; i++) {
        if (tmp[i] == '/' || tmp[i] == '\\') {
            char saved = tmp[i];
            tmp[i] = '\0';
#ifdef _WIN32
            if (_mkdir(tmp) != 0 && errno != EEXIST) return -1;
#else
            if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
#endif
            tmp[i] = saved;
        }
    }
#ifdef _WIN32
    if (_mkdir(tmp) != 0 && errno != EEXIST) return -1;
#else
    if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
    if (chmod(tmp, 0700) != 0) return -1;
#endif
    return 0;
}

PSIONIC_SEC_UNUSED static FILE *psionic_fopen_0600_write(const char *path) {
    if (!path || !path[0]) return NULL;
#ifdef _WIN32
    int fd = _open(path, _O_WRONLY | _O_CREAT | _O_TRUNC | _O_BINARY, _S_IREAD | _S_IWRITE);
    if (fd < 0) return NULL;
    FILE *fp = _fdopen(fd, "wb");
    if (!fp) {
        _close(fd);
        return NULL;
    }
    return fp;
#else
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC
#ifdef O_CLOEXEC
                  | O_CLOEXEC
#endif
                  , 0600);
    if (fd < 0) return NULL;
    (void)fchmod(fd, 0600);
    FILE *fp = fdopen(fd, "wb");
    if (!fp) {
        close(fd);
        return NULL;
    }
    return fp;
#endif
}

PSIONIC_SEC_UNUSED static void psionic_wipe_and_unlink(const char *path) {
    if (!path || !path[0]) return;
#ifndef _WIN32
    int fd = open(path, O_WRONLY);
    if (fd >= 0) {
        struct stat st;
        if (fstat(fd, &st) == 0 && st.st_size > 0) {
            uint8_t zbuf[4096];
            memset(zbuf, 0, sizeof(zbuf));
            off_t rem = st.st_size;
            while (rem > 0) {
                size_t chunk = (rem > (off_t)sizeof(zbuf)) ? sizeof(zbuf) : (size_t)rem;
                ssize_t w = write(fd, zbuf, chunk);
                if (w <= 0) break;
                rem -= (off_t)w;
            }
            (void)fsync(fd);
        }
        close(fd);
    }
    (void)unlink(path);
#else
    (void)remove(path);
#endif
}

PSIONIC_SEC_UNUSED static int psionic_hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

/* Loads a 32-byte master key from `key_file` (32 raw bytes, 64 hex chars, or SHA-256 of
   non-empty passphrase bytes <= 4096B). If `key_file` is NULL/empty, generates a fresh
   ephemeral 32-byte key from OS CSPRNG. Fails closed (-1) on missing/empty/unreadable file. */
PSIONIC_SEC_UNUSED static int psionic_load_or_gen_master_key(const char *key_file,
                                                             uint8_t out_key32[32],
                                                             char *err, size_t err_cap) {
    if (!out_key32) return -1;
    psionic_secure_zero(out_key32, 32);
    if (!key_file || !key_file[0]) {
        if (psionic_csprng_bytes(out_key32, 32) != 0) {
            if (err && err_cap > 0) snprintf(err, err_cap, "OS CSPRNG failed generating master key");
            return -1;
        }
        return 0;
    }

    FILE *fp = fopen(key_file, "rb");
    if (!fp) {
        if (err && err_cap > 0) snprintf(err, err_cap, "cannot open --cache-master-key-file '%s'", key_file);
        return -1;
    }
    uint8_t raw[4097];
    size_t n = fread(raw, 1, sizeof(raw), fp);
    int ferr = ferror(fp);
    fclose(fp);
    if (ferr || n == 0 || n > 4096u) {
        psionic_secure_zero(raw, sizeof(raw));
        if (err && err_cap > 0) snprintf(err, err_cap, "invalid or empty --cache-master-key-file '%s'", key_file);
        return -1;
    }

    if (n == 32u) {
        memcpy(out_key32, raw, 32u);
        psionic_secure_zero(raw, sizeof(raw));
        return 0;
    }

    size_t trimmed = n;
    while (trimmed > 0 && (raw[trimmed - 1] == '\n' || raw[trimmed - 1] == '\r' ||
                           raw[trimmed - 1] == ' '  || raw[trimmed - 1] == '\t')) {
        trimmed--;
    }
    if (trimmed == 64u) {
        int all_hex = 1;
        for (size_t i = 0; i < 64u; i++) {
            if (psionic_hex_nibble((char)raw[i]) < 0) { all_hex = 0; break; }
        }
        if (all_hex) {
            for (size_t i = 0; i < 32u; i++) {
                int hi = psionic_hex_nibble((char)raw[i * 2u]);
                int lo = psionic_hex_nibble((char)raw[i * 2u + 1u]);
                out_key32[i] = (uint8_t)((hi << 4) | lo);
            }
            psionic_secure_zero(raw, sizeof(raw));
            return 0;
        }
    }

    if (trimmed == 0) {
        psionic_secure_zero(raw, sizeof(raw));
        if (err && err_cap > 0) snprintf(err, err_cap, "whitespace-only --cache-master-key-file '%s'", key_file);
        return -1;
    }
    coax_string cs = { (const char *)raw, (int64_t)trimmed };
    coax_t_S_Digest dg = S_hash(cs);
    psionic_secure_zero(raw, sizeof(raw));
    if (dg.error != 0) return -1;
    for (size_t i = 0; i < 8u; i++) {
        uint32_t w = dg.words.e[i];
        out_key32[i * 4u + 0u] = (uint8_t)(w >> 24);
        out_key32[i * 4u + 1u] = (uint8_t)(w >> 16);
        out_key32[i * 4u + 2u] = (uint8_t)(w >> 8);
        out_key32[i * 4u + 3u] = (uint8_t)w;
    }
    return 0;
}

/* Case-insensitive HTTP header extraction from raw HTTP/1.1 request header block.
   Returns 1 if header is present (even if value is empty), 0 if header is absent. */
PSIONIC_SEC_UNUSED static int psionic_extract_http_header(const char *hdr, size_t hdr_len,
                                                          const char *name,
                                                          char *out, size_t out_cap) {
    if (out && out_cap > 0) out[0] = '\0';
    if (!hdr || hdr_len == 0 || !name || !name[0] || !out || out_cap == 0) return 0;
    size_t nlen = strlen(name);
    const char *end = hdr + hdr_len;
    const char *line = strstr(hdr, "\r\n");
    if (!line || line >= end) return 0;
    line += 2; /* skip request line */

    while (line < end) {
        const char *eol = (const char *)memchr(line, '\n', (size_t)(end - line));
        const char *line_end = eol ? eol : end;
        const char *val_end = line_end;
        if (val_end > line && val_end[-1] == '\r') val_end--;
        if (val_end == line) break; /* end of headers */

        if ((size_t)(val_end - line) >= nlen + 1u && line[nlen] == ':') {
            int match = 1;
            for (size_t i = 0; i < nlen; i++) {
                if (tolower((unsigned char)line[i]) != tolower((unsigned char)name[i])) {
                    match = 0;
                    break;
                }
            }
            if (match) {
                const char *v = line + nlen + 1u;
                while (v < val_end && (*v == ' ' || *v == '\t')) v++;
                while (val_end > v && (val_end[-1] == ' ' || val_end[-1] == '\t')) val_end--;
                size_t vlen = (size_t)(val_end - v);
                if (vlen >= out_cap) vlen = out_cap - 1u;
                if (vlen > 0) memcpy(out, v, vlen);
                out[vlen] = '\0';
                return 1;
            }
        }
        if (!eol) break;
        line = eol + 1;
    }
    return 0;
}

/* Validates parsed Host & Origin values via #authority hg_host_ok and hg_origin_ok.
   Returns 0 if allowed (populating out_cors_origin with matched Origin or ""),
   -1 if Host is forbidden, -2 if Origin is forbidden. */
PSIONIC_SEC_UNUSED static int psionic_check_host_and_origin(const char *host_hdr, int has_host,
                                                            const char *origin_hdr, int has_origin,
                                                            const char *bind_host,
                                                            const char *allow_host,
                                                            const char *allow_origin,
                                                            char *out_cors_origin,
                                                            size_t out_cors_cap) {
    if (out_cors_origin && out_cors_cap > 0) out_cors_origin[0] = '\0';

    /* If Host: was explicitly sent as empty ("Host: \r\n"), refuse it rather than treating as absent. */
    if (has_host && (!host_hdr || !host_hdr[0])) return -1;
    const char *h_str = (has_host && host_hdr) ? host_hdr : "";
    const char *b_str = bind_host ? bind_host : "127.0.0.1";
    const char *ah_str = allow_host ? allow_host : "";
    coax_string c_h = { h_str, (int64_t)strlen(h_str) };
    coax_string c_b = { b_str, (int64_t)strlen(b_str) };
    coax_string c_ah = { ah_str, (int64_t)strlen(ah_str) };
    if (!hg_host_ok(c_h, c_b, c_ah)) return -1;

    if (has_origin) {
        if (!origin_hdr || !origin_hdr[0]) return -2;
        const char *ao_str = allow_origin ? allow_origin : "";
        coax_string c_o = { origin_hdr, (int64_t)strlen(origin_hdr) };
        coax_string c_ao = { ao_str, (int64_t)strlen(ao_str) };
        if (!hg_origin_ok(c_o, c_ao)) return -2;
        if (out_cors_origin && out_cors_cap > 0) {
            size_t olen = strlen(origin_hdr);
            if (olen >= out_cors_cap) return -2;
            memcpy(out_cors_origin, origin_hdr, olen + 1u);
        }
    }
    return 0;
}

PSIONIC_SEC_UNUSED static int psionic_check_raw_http_guard(const char *hdr, size_t hdr_len,
                                                           const char *bind_host,
                                                           const char *allow_host,
                                                           const char *allow_origin,
                                                           char *out_cors_origin,
                                                           size_t out_cors_cap) {
    char host_val[512];
    char orig_val[512];
    int has_host = psionic_extract_http_header(hdr, hdr_len, "Host", host_val, sizeof(host_val));
    int has_orig = psionic_extract_http_header(hdr, hdr_len, "Origin", orig_val, sizeof(orig_val));
    return psionic_check_host_and_origin(host_val, has_host, orig_val, has_orig,
                                         bind_host, allow_host, allow_origin,
                                         out_cors_origin, out_cors_cap);
}

PSIONIC_SEC_UNUSED static void psionic_format_cors_headers(const char *cors_origin,
                                                           char *out_buf, size_t out_cap) {
    if (!out_buf || out_cap == 0) return;
    if (cors_origin && cors_origin[0]) {
        snprintf(out_buf, out_cap,
                 "Access-Control-Allow-Origin: %s\r\nVary: Origin\r\n", cors_origin);
    } else {
        snprintf(out_buf, out_cap, "Vary: Origin\r\n");
    }
}

/* Condenses a component > 240 bytes via #authority SHA-256 hex so arbitrarily long
   Bearer JWTs preserve full suffix entropy inside cs_derive_tenant's 512-byte domain bound. */
PSIONIC_SEC_UNUSED static size_t psionic_pack_domain_part(const char *src, size_t len, uint8_t out_part[244]) {
    if (!src || len == 0) return 0;
    if (len <= 240u) {
        memcpy(out_part, src, len);
        return len;
    }
    static const char k_hex[] = "0123456789abcdef";
    out_part[0] = '#';
    coax_string cs = { src, (int64_t)len };
    coax_t_S_Digest dg = S_hash(cs);
    for (size_t i = 0; i < 8u; i++) {
        uint32_t w = dg.words.e[i];
        for (size_t b = 0; b < 4u; b++) {
            uint8_t byte_v = (uint8_t)(w >> (24u - b * 8u));
            out_part[1u + (i * 4u + b) * 2u + 0u] = (uint8_t)k_hex[(byte_v >> 4) & 0x0Fu];
            out_part[1u + (i * 4u + b) * 2u + 1u] = (uint8_t)k_hex[byte_v & 0x0Fu];
        }
    }
    return 65u;
}

typedef struct {
    uint8_t  enc_key[32];
    uint64_t salt_id;
    int      has_explicit_tenant;
} PsionicTenantCtx;

PSIONIC_SEC_UNUSED static int psionic_derive_tenant_from_parts(const uint8_t master_key[32],
                                                               const char *auth_val,
                                                               const char *salt_val,
                                                               PsionicTenantCtx *out) {
    if (!master_key || !out) return -1;
    memset(out, 0, sizeof(*out));

    size_t alen = auth_val ? strlen(auth_val) : 0u;
    size_t slen = salt_val ? strlen(salt_val) : 0u;
    uint8_t dom[512];
    size_t dlen = 0u;

    if (alen > 0u || slen > 0u) {
        out->has_explicit_tenant = 1;
        uint8_t pa[244], ps[244];
        size_t na = psionic_pack_domain_part(auth_val, alen, pa);
        size_t ns = psionic_pack_domain_part(salt_val, slen, ps);
        if (na > 0u) { memcpy(dom + dlen, pa, na); dlen += na; }
        dom[dlen++] = '\n';
        if (ns > 0u) { memcpy(dom + dlen, ps, ns); dlen += ns; }
        psionic_secure_zero(pa, sizeof(pa));
        psionic_secure_zero(ps, sizeof(ps));
    }

    uint64_t sid_arr[1] = { 0 };
    coax_rv_u8 c_mk = { master_key, 32 };
    coax_rv_u8 c_dom = { dom, (int64_t)dlen };
    coax_v_u8  c_ek = { out->enc_key, 32 };
    coax_v_u64 c_sid = { sid_arr, 1 };
    int ok = cs_derive_tenant(c_mk, c_dom, c_ek, c_sid) ? 1 : 0;
    psionic_secure_zero(dom, sizeof(dom));
    if (!ok) {
        psionic_secure_zero(out, sizeof(*out));
        return -1;
    }
    out->salt_id = sid_arr[0];
    return 0;
}

PSIONIC_SEC_UNUSED static int psionic_derive_tenant_from_http(const uint8_t master_key[32],
                                                              const char *hdr, size_t hdr_len,
                                                              const char *body_cache_salt,
                                                              PsionicTenantCtx *out) {
    char auth_hdr[2048];
    char salt_hdr[1024];
    auth_hdr[0] = '\0';
    salt_hdr[0] = '\0';
    if (hdr && hdr_len > 0) {
        (void)psionic_extract_http_header(hdr, hdr_len, "Authorization", auth_hdr, sizeof(auth_hdr));
        (void)psionic_extract_http_header(hdr, hdr_len, "X-Psionic-Cache-Salt", salt_hdr, sizeof(salt_hdr));
    }
    const char *eff_salt = salt_hdr[0] ? salt_hdr : (body_cache_salt ? body_cache_salt : "");
    int rc = psionic_derive_tenant_from_parts(master_key, auth_hdr, eff_salt, out);
    psionic_secure_zero(auth_hdr, sizeof(auth_hdr));
    psionic_secure_zero(salt_hdr, sizeof(salt_hdr));
    return rc;
}

/* Streaming PSQ4ENC2 v2 snapshot sealer: encrypts `plain_buf[0..plain_bytes)` in 4096-byte
   XChaCha20-Poly1305 frames with fresh 24-byte OS CSPRNG base nonce into an atomic 0600 file. */
PSIONIC_SEC_UNUSED static int psionic_seal_buf_to_file_v2(const void *plain_buf, size_t plain_bytes,
                                                          const char *dst_path,
                                                          const uint8_t tenant_key[32],
                                                          uint64_t salt_id) {
    if (!plain_buf || plain_bytes == 0 || !dst_path || !dst_path[0] || !tenant_key) return -1;

    uint8_t base_nonce[24];
    if (psionic_csprng_bytes(base_nonce, sizeof(base_nonce)) != 0) return -1;

    uint8_t hdr80[PSIONIC_ENC_V2_HDR_BYTES];
    coax_rv_u8 c_tk = { tenant_key, 32 };
    coax_rv_u8 c_bn = { base_nonce, 24 };
    coax_v_u8  c_hd = { hdr80, (int64_t)sizeof(hdr80) };
    if (!cs_seal_header(c_tk, c_bn, (uint64_t)plain_bytes, salt_id, c_hd)) {
        psionic_secure_zero(base_nonce, sizeof(base_nonce));
        return -1;
    }

    char tmp_path[1152];
#ifdef _WIN32
    int pid_num = (int)GetCurrentProcessId();
#else
    int pid_num = (int)getpid();
#endif
    snprintf(tmp_path, sizeof(tmp_path), "%s.enc.tmp.%d", dst_path, pid_num);
    FILE *fp = psionic_fopen_0600_write(tmp_path);
    if (!fp) {
        psionic_secure_zero(base_nonce, sizeof(base_nonce));
        psionic_secure_zero(hdr80, sizeof(hdr80));
        return -1;
    }

    int ok = (fwrite(hdr80, 1, sizeof(hdr80), fp) == sizeof(hdr80)) ? 1 : 0;
    uint64_t n_chunks = cs_chunk_count_for((uint64_t)plain_bytes);
    const uint8_t *src = (const uint8_t *)plain_buf;
    uint8_t box[PSIONIC_ENC_V2_CHUNK_MAX + PSIONIC_ENC_V2_TAG_BYTES];

    for (uint64_t ci = 0; ok && ci < n_chunks; ci++) {
        size_t off = (size_t)(ci * PSIONIC_ENC_V2_CHUNK_MAX);
        size_t rem = plain_bytes - off;
        size_t clen = (rem > PSIONIC_ENC_V2_CHUNK_MAX) ? PSIONIC_ENC_V2_CHUNK_MAX : rem;
        size_t blen = clen + PSIONIC_ENC_V2_TAG_BYTES;
        coax_rv_u8 c_pl = { src + off, (int64_t)clen };
        coax_v_u8  c_bx = { box, (int64_t)blen };
        if (!cs_seal_chunk(c_tk, c_bn, (uint64_t)plain_bytes, n_chunks, ci, c_pl, c_bx)) {
            ok = 0;
            break;
        }
        if (fwrite(box, 1, blen, fp) != blen) {
            ok = 0;
            break;
        }
    }

    psionic_secure_zero(box, sizeof(box));
    psionic_secure_zero(base_nonce, sizeof(base_nonce));
    psionic_secure_zero(hdr80, sizeof(hdr80));

    if (fflush(fp) != 0) ok = 0;
    if (fclose(fp) != 0) ok = 0;
    if (!ok) {
        psionic_wipe_and_unlink(tmp_path);
        return -1;
    }
#ifdef _WIN32
    (void)remove(dst_path);
#endif
    if (rename(tmp_path, dst_path) != 0) {
        psionic_wipe_and_unlink(tmp_path);
        return -1;
    }
#ifndef _WIN32
    (void)chmod(dst_path, 0600);
#endif
    return 0;
}

/* Streaming PSQ4ENC2 v2 file-to-file sealer for multi-megabyte backend snapshots:
   reads `plain_src_path` in 4096-byte chunks and writes an atomic 0600 encrypted file. */
PSIONIC_SEC_UNUSED static int psionic_seal_file_v2(const char *plain_src_path,
                                                   const char *enc_dst_path,
                                                   const uint8_t tenant_key[32],
                                                   uint64_t salt_id) {
    if (!plain_src_path || !enc_dst_path || !tenant_key) return -1;
    FILE *in_fp = fopen(plain_src_path, "rb");
    if (!in_fp) return -1;
    if (fseek(in_fp, 0, SEEK_END) != 0) { fclose(in_fp); return -1; }
    long fsz = ftell(in_fp);
    if (fsz <= 0 || fseek(in_fp, 0, SEEK_SET) != 0) { fclose(in_fp); return -1; }
    uint64_t plain_bytes = (uint64_t)fsz;

    uint8_t base_nonce[24];
    if (psionic_csprng_bytes(base_nonce, sizeof(base_nonce)) != 0) {
        fclose(in_fp);
        return -1;
    }
    uint8_t hdr80[PSIONIC_ENC_V2_HDR_BYTES];
    coax_rv_u8 c_tk = { tenant_key, 32 };
    coax_rv_u8 c_bn = { base_nonce, 24 };
    coax_v_u8  c_hd = { hdr80, (int64_t)sizeof(hdr80) };
    if (!cs_seal_header(c_tk, c_bn, plain_bytes, salt_id, c_hd)) {
        psionic_secure_zero(base_nonce, sizeof(base_nonce));
        fclose(in_fp);
        return -1;
    }

    char tmp_path[1152];
#ifdef _WIN32
    int pid_num = (int)GetCurrentProcessId();
#else
    int pid_num = (int)getpid();
#endif
    snprintf(tmp_path, sizeof(tmp_path), "%s.enc.tmp.%d", enc_dst_path, pid_num);
    FILE *out_fp = psionic_fopen_0600_write(tmp_path);
    if (!out_fp) {
        psionic_secure_zero(base_nonce, sizeof(base_nonce));
        psionic_secure_zero(hdr80, sizeof(hdr80));
        fclose(in_fp);
        return -1;
    }

    int ok = (fwrite(hdr80, 1, sizeof(hdr80), out_fp) == sizeof(hdr80)) ? 1 : 0;
    uint64_t n_chunks = cs_chunk_count_for(plain_bytes);
    uint8_t plain_chunk[PSIONIC_ENC_V2_CHUNK_MAX];
    uint8_t box_chunk[PSIONIC_ENC_V2_CHUNK_MAX + PSIONIC_ENC_V2_TAG_BYTES];

    for (uint64_t ci = 0; ok && ci < n_chunks; ci++) {
        uint64_t off = ci * PSIONIC_ENC_V2_CHUNK_MAX;
        uint64_t rem = plain_bytes - off;
        size_t clen = (size_t)((rem > PSIONIC_ENC_V2_CHUNK_MAX) ? PSIONIC_ENC_V2_CHUNK_MAX : rem);
        if (fread(plain_chunk, 1, clen, in_fp) != clen) {
            ok = 0;
            break;
        }
        size_t blen = clen + PSIONIC_ENC_V2_TAG_BYTES;
        coax_rv_u8 c_pl = { plain_chunk, (int64_t)clen };
        coax_v_u8  c_bx = { box_chunk, (int64_t)blen };
        if (!cs_seal_chunk(c_tk, c_bn, plain_bytes, n_chunks, ci, c_pl, c_bx) ||
            fwrite(box_chunk, 1, blen, out_fp) != blen) {
            ok = 0;
            break;
        }
    }

    psionic_secure_zero(plain_chunk, sizeof(plain_chunk));
    psionic_secure_zero(box_chunk, sizeof(box_chunk));
    psionic_secure_zero(base_nonce, sizeof(base_nonce));
    psionic_secure_zero(hdr80, sizeof(hdr80));
    fclose(in_fp);

    if (fflush(out_fp) != 0) ok = 0;
    if (fclose(out_fp) != 0) ok = 0;
    if (!ok) {
        psionic_wipe_and_unlink(tmp_path);
        return -1;
    }
#ifdef _WIN32
    (void)remove(enc_dst_path);
#endif
    if (rename(tmp_path, enc_dst_path) != 0) {
        psionic_wipe_and_unlink(tmp_path);
        return -1;
    }
#ifndef _WIN32
    (void)chmod(enc_dst_path, 0600);
#endif
    return 0;
}

/* Authenticates & decrypts a PSQ4ENC2 v2 snapshot file into a caller-owned RAM buffer.
   On ANY header, size, tenant key, salt_id, or chunk Poly1305 tag mismatch, zeroizes and
   frees all partial memory and returns -1 (fail-closed, zero partial plaintext). */
PSIONIC_SEC_UNUSED static int psionic_open_file_v2_to_buf(const char *enc_path,
                                                          const uint8_t tenant_key[32],
                                                          uint64_t expected_salt_id,
                                                          uint8_t **out_plain,
                                                          size_t *out_plain_bytes) {
    if (out_plain) *out_plain = NULL;
    if (out_plain_bytes) *out_plain_bytes = 0;
    if (!enc_path || !enc_path[0] || !tenant_key || !out_plain || !out_plain_bytes) return -1;

    FILE *fp = fopen(enc_path, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    long fsz = ftell(fp);
    if (fsz <= (long)PSIONIC_ENC_V2_HDR_BYTES || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return -1;
    }
    uint64_t file_bytes = (uint64_t)fsz;

    uint8_t hdr80[PSIONIC_ENC_V2_HDR_BYTES];
    if (fread(hdr80, 1, sizeof(hdr80), fp) != sizeof(hdr80)) {
        fclose(fp);
        return -1;
    }

    uint64_t meta[2] = { 0, 0 };
    uint8_t base_nonce[24];
    coax_rv_u8 c_tk  = { tenant_key, 32 };
    coax_rv_u8 c_hd  = { hdr80, (int64_t)sizeof(hdr80) };
    coax_v_u64 c_mt  = { meta, 2 };
    coax_v_u8  c_bn  = { base_nonce, 24 };
    if (!cs_open_header(c_tk, expected_salt_id, c_hd, c_mt, c_bn)) {
        psionic_secure_zero(base_nonce, sizeof(base_nonce));
        fclose(fp);
        return -1;
    }

    uint64_t plain_bytes = meta[0];
    uint64_t n_chunks = meta[1];
    /* Guard 64-bit size arithmetic against overflow and exact file length match */
    if (plain_bytes == 0 || n_chunks == 0 || plain_bytes > (2ULL * 1024ULL * 1024ULL * 1024ULL)) {
        psionic_secure_zero(base_nonce, sizeof(base_nonce));
        fclose(fp);
        return -1;
    }
    uint64_t expected_file_bytes = (uint64_t)PSIONIC_ENC_V2_HDR_BYTES + plain_bytes +
                                   n_chunks * (uint64_t)PSIONIC_ENC_V2_TAG_BYTES;
    if (expected_file_bytes != file_bytes) {
        psionic_secure_zero(base_nonce, sizeof(base_nonce));
        fclose(fp);
        return -1;
    }

    uint8_t *plain = (uint8_t *)malloc((size_t)plain_bytes);
    if (!plain) {
        psionic_secure_zero(base_nonce, sizeof(base_nonce));
        fclose(fp);
        return -1;
    }

    coax_rv_u8 c_bn_ro = { base_nonce, 24 };
    uint8_t box_chunk[PSIONIC_ENC_V2_CHUNK_MAX + PSIONIC_ENC_V2_TAG_BYTES];
    int ok = 1;
    for (uint64_t ci = 0; ci < n_chunks; ci++) {
        uint64_t off = ci * PSIONIC_ENC_V2_CHUNK_MAX;
        uint64_t rem = plain_bytes - off;
        size_t clen = (size_t)((rem > PSIONIC_ENC_V2_CHUNK_MAX) ? PSIONIC_ENC_V2_CHUNK_MAX : rem);
        size_t blen = clen + PSIONIC_ENC_V2_TAG_BYTES;
        if (fread(box_chunk, 1, blen, fp) != blen) {
            ok = 0;
            break;
        }
        coax_rv_u8 c_bx = { box_chunk, (int64_t)blen };
        coax_v_u8  c_pl = { plain + (size_t)off, (int64_t)clen };
        if (!cs_open_chunk(c_tk, c_bn_ro, plain_bytes, n_chunks, ci, c_bx, c_pl)) {
            ok = 0;
            break;
        }
    }

    psionic_secure_zero(box_chunk, sizeof(box_chunk));
    psionic_secure_zero(base_nonce, sizeof(base_nonce));
    fclose(fp);

    if (!ok) {
        psionic_secure_zero(plain, (size_t)plain_bytes);
        free(plain);
        return -1;
    }
    *out_plain = plain;
    *out_plain_bytes = (size_t)plain_bytes;
    return 0;
}

/* Peeks at the first 8 bytes of `path` to determine if it has the PSQ4ENC2 header. */
PSIONIC_SEC_UNUSED static int psionic_file_has_enc_v2_magic(const char *path) {
    if (!path || !path[0]) return 0;
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0;
    char m[8];
    size_t n = fread(m, 1, 8, fp);
    fclose(fp);
    return (n == 8 && memcmp(m, PSIONIC_ENC_V2_MAGIC, 8) == 0) ? 1 : 0;
}

#endif /* PSIONIC_SERVE_SECURITY_H */
