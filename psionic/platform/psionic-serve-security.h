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
#ifdef __APPLE__
#ifdef __cplusplus
extern "C" int _NSGetExecutablePath(char *buf, uint32_t *bufsize);
#else
extern int _NSGetExecutablePath(char *buf, uint32_t *bufsize);
#endif
#endif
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
    uint8_t  lookup_key[32];
    uint64_t salt_id;
    int      has_explicit_tenant;
    int      request_tier;
    int      private_flag;
} PsionicTenantCtx;

#define PSIONIC_REQ_TIER_MESH    0
#define PSIONIC_REQ_TIER_TRUSTED 1
#define PSIONIC_REQ_TIER_LOCAL   2

PSIONIC_SEC_UNUSED static int psionic_strcasecmp_ascii(const char *a, const char *b) {
    if (!a || !b) return (a == b) ? 0 : (a ? 1 : -1);
    while (*a && *b) {
        int ca = tolower((unsigned char)*a++);
        int cb = tolower((unsigned char)*b++);
        if (ca != cb) return ca - cb;
    }
    return tolower((unsigned char)*a) - tolower((unsigned char)*b);
}

PSIONIC_SEC_UNUSED static int psionic_parse_request_tier_str(const char *s, int fallback) {
    if (!s || !s[0]) return fallback;
    if (psionic_strcasecmp_ascii(s, "local") == 0) return PSIONIC_REQ_TIER_LOCAL;
    if (psionic_strcasecmp_ascii(s, "trusted") == 0) return PSIONIC_REQ_TIER_TRUSTED;
    if (psionic_strcasecmp_ascii(s, "mesh") == 0) return PSIONIC_REQ_TIER_MESH;
    return fallback;
}

/* Monotone peer-tier capping: peers may lower via X-Mesh-Request-Tier, never raise above host_tier. */
PSIONIC_SEC_UNUSED static int psionic_classify_request_tier(int host_tier, const char *hdr, size_t hdr_len) {
    if (host_tier < PSIONIC_REQ_TIER_MESH) host_tier = PSIONIC_REQ_TIER_MESH;
    if (host_tier > PSIONIC_REQ_TIER_LOCAL) host_tier = PSIONIC_REQ_TIER_LOCAL;
    char tier_hdr[64];
    tier_hdr[0] = '\0';
    if (hdr && hdr_len > 0 &&
        psionic_extract_http_header(hdr, hdr_len, "X-Mesh-Request-Tier", tier_hdr, sizeof(tier_hdr)) &&
        tier_hdr[0]) {
        int req_tier = psionic_parse_request_tier_str(tier_hdr, host_tier);
        if (req_tier < host_tier) return req_tier;
    }
    return host_tier;
}

PSIONIC_SEC_UNUSED static int psionic_request_is_private(const char *hdr, size_t hdr_len, const char *model_str) {
    char scope_hdr[64];
    scope_hdr[0] = '\0';
    if (hdr && hdr_len > 0 &&
        psionic_extract_http_header(hdr, hdr_len, "X-Mesh-Scope", scope_hdr, sizeof(scope_hdr)) &&
        psionic_strcasecmp_ascii(scope_hdr, "private") == 0) {
        return 1;
    }
    if (model_str && model_str[0]) {
        size_t n = strlen(model_str);
        if ((n >= 8u && psionic_strcasecmp_ascii(model_str + n - 8u, "@private") == 0) ||
            (n >= 10u && psionic_strcasecmp_ascii(model_str + n - 10u, "@incognito") == 0)) {
            return 1;
        }
    }
    return 0;
}

/* Derives host-assigned non-spoofable (membership_scope_id, request_tier, private_flag)
   cache keys and salt_id via #authority cs_derive_scoped_tenant (#1213 / RFC-002 §7.1). */
PSIONIC_SEC_UNUSED static int psionic_derive_scoped_tenant_from_http(const uint8_t master_key[32],
                                                                     const char *hdr, size_t hdr_len,
                                                                     const char *body_cache_salt,
                                                                     const char *membership_scope_id,
                                                                     int request_tier,
                                                                     int private_flag,
                                                                     PsionicTenantCtx *out) {
    if (!master_key || !out) return -1;
    memset(out, 0, sizeof(*out));
    if (request_tier < PSIONIC_REQ_TIER_MESH) request_tier = PSIONIC_REQ_TIER_MESH;
    if (request_tier > PSIONIC_REQ_TIER_LOCAL) request_tier = PSIONIC_REQ_TIER_LOCAL;

    char auth_hdr[2048];
    char salt_hdr[1024];
    auth_hdr[0] = '\0';
    salt_hdr[0] = '\0';
    if (hdr && hdr_len > 0) {
        (void)psionic_extract_http_header(hdr, hdr_len, "Authorization", auth_hdr, sizeof(auth_hdr));
        (void)psionic_extract_http_header(hdr, hdr_len, "X-Psionic-Cache-Salt", salt_hdr, sizeof(salt_hdr));
    }
    const char *eff_salt = salt_hdr[0] ? salt_hdr : (body_cache_salt ? body_cache_salt : "");
    size_t alen = strlen(auth_hdr);
    size_t slen = strlen(eff_salt);

    uint8_t dom[256];
    size_t dlen = 0u;
    if (alen > 0u || slen > 0u) {
        out->has_explicit_tenant = 1;
        uint8_t pa[244], ps[244];
        size_t na = psionic_pack_domain_part(auth_hdr, alen, pa);
        size_t ns = psionic_pack_domain_part(eff_salt, slen, ps);
        if (na > 120u) na = psionic_pack_domain_part(auth_hdr, alen, pa); /* <=65B if >240B, else <=240B */
        if (na + ns + 1u <= sizeof(dom)) {
            if (na > 0u) { memcpy(dom + dlen, pa, na); dlen += na; }
            dom[dlen++] = '\n';
            if (ns > 0u) { memcpy(dom + dlen, ps, ns); dlen += ns; }
        } else {
            /* Condense combined domain via SHA-256 hex (65 B) when auth + salt > 255 B */
            char comb[512];
            size_t cl = 0u;
            if (na > 0u && cl + na < sizeof(comb)) { memcpy(comb + cl, pa, na); cl += na; }
            if (cl + 1u < sizeof(comb)) comb[cl++] = '\n';
            if (ns > 0u && cl + ns < sizeof(comb)) { memcpy(comb + cl, ps, ns); cl += ns; }
            coax_string cs = { comb, (int64_t)cl };
            coax_t_S_Digest dg = S_hash(cs);
            static const char k_hex[] = "0123456789abcdef";
            dom[0] = '#';
            for (size_t i = 0; i < 8u; i++) {
                uint32_t w = dg.words.e[i];
                for (size_t b = 0; b < 4u; b++) {
                    uint8_t bv = (uint8_t)(w >> (24u - b * 8u));
                    dom[1u + (i * 4u + b) * 2u + 0u] = (uint8_t)k_hex[(bv >> 4) & 0x0Fu];
                    dom[1u + (i * 4u + b) * 2u + 1u] = (uint8_t)k_hex[bv & 0x0Fu];
                }
            }
            dlen = 65u;
            psionic_secure_zero(comb, sizeof(comb));
        }
        psionic_secure_zero(pa, sizeof(pa));
        psionic_secure_zero(ps, sizeof(ps));
    }
    psionic_secure_zero(auth_hdr, sizeof(auth_hdr));
    psionic_secure_zero(salt_hdr, sizeof(salt_hdr));

    const char *sc_str = (membership_scope_id && membership_scope_id[0]) ? membership_scope_id : "default";
    size_t sc_len = strlen(sc_str);
    if (sc_len > 128u) sc_len = 128u;

    uint64_t sid_arr[1] = { 0 };
    coax_rv_u8 c_mk  = { master_key, 32 };
    coax_rv_u8 c_dom = { dom, (int64_t)dlen };
    coax_rv_u8 c_sc  = { (const uint8_t *)sc_str, (int64_t)sc_len };
    coax_v_u8  c_ek  = { out->enc_key, 32 };
    coax_v_u8  c_lk  = { out->lookup_key, 32 };
    coax_v_u64 c_sid = { sid_arr, 1 };
    int ok = cs_derive_scoped_tenant(c_mk, c_dom, c_sc, (int64_t)request_tier,
                                     private_flag ? 1 : 0, c_ek, c_lk, c_sid) ? 1 : 0;
    psionic_secure_zero(dom, sizeof(dom));
    if (!ok) {
        psionic_secure_zero(out, sizeof(*out));
        return -1;
    }
    out->salt_id = sid_arr[0];
    out->request_tier = request_tier;
    out->private_flag = private_flag ? 1 : 0;
    return 0;
}

PSIONIC_SEC_UNUSED static int psionic_l3_filename_v3(const PsionicTenantCtx *tc,
                                                     const char *membership_scope_id,
                                                     const uint8_t chain_hash32[32],
                                                     char out_name[40]) {
    if (!tc || !chain_hash32 || !out_name) return -1;
    const char *sc_str = (membership_scope_id && membership_scope_id[0]) ? membership_scope_id : "default";
    size_t sc_len = strlen(sc_str);
    if (sc_len > 128u) sc_len = 128u;
    uint8_t hex32[32];
    coax_rv_u8 c_lk = { tc->lookup_key, 32 };
    coax_rv_u8 c_sc = { (const uint8_t *)sc_str, (int64_t)sc_len };
    coax_rv_u8 c_ch = { chain_hash32, 32 };
    coax_v_u8  c_hx = { hex32, 32 };
    if (!cs_l3_filename_v3(c_lk, c_sc, (int64_t)tc->request_tier, tc->private_flag ? 1 : 0,
                           tc->salt_id, c_ch, c_hx)) {
        return -1;
    }
    memcpy(out_name, hex32, 32u);
    memcpy(out_name + 32u, ".q4e3", 6u);
    return 0;
}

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

    char tmp_path[1536];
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

#ifdef PSIONIC_HAS_OACI_COAX
/* ---- OACI v1 (openagents.oaci.v1) Tier 1 Confidential Endpoint Host Context ---- */

typedef struct {
    int                        initialized;
    uint16_t                   default_suite_id;
    coax_t_OaciProviderConfig  cfg;
    coax_t_OaciReplayCache     replay;
    uint8_t                    kem_ortho_pub[8837];
    uint8_t                    kem_ortho_sk[128];
    uint8_t                    kem1024_pub[1600];
    uint8_t                    kem1024_dk[3200];
    uint8_t                    kem_pub[1216];
    uint8_t                    kem_dk[2432];
    uint8_t                    hw_psk_sk[32];
    uint8_t                    hw_psk_pk[65];
    uint8_t                    shrincs_pk[32];
    uint8_t                    shrincs_sk[80];
    coax_t_ShrincsState        shrincs_st;
    coax_t_SlhDsaWork          slh_ws;
    uint8_t                    sig_sk[32];
    uint8_t                    sig_pk[65];
    uint8_t                    endpoint_id_pk[32];
    uint8_t                    release_event_id[32];
    uint8_t                    binding_sig[4321];
    size_t                     binding_sig_len;
    uint8_t                    trust_sha256[32];
    int                        has_trust_sha256;
    uint8_t                    trust_binding_sig[4321];
    size_t                     trust_binding_sig_len;
    char                      *attestation_evidence_json;
    size_t                     attestation_evidence_len;
} PsionicOaciCtx;

PSIONIC_SEC_UNUSED static void psionic_hex_encode_bytes(const uint8_t *src, size_t len, char *out) {
    static const char k_hex[] = "0123456789abcdef";
    for (size_t i = 0; i < len; i++) {
        out[i * 2u + 0u] = k_hex[(src[i] >> 4) & 0x0Fu];
        out[i * 2u + 1u] = k_hex[src[i] & 0x0Fu];
    }
    out[len * 2u] = '\0';
}

PSIONIC_SEC_UNUSED static int psionic_hex_decode_exact(const char *hex, uint8_t *out, size_t out_len) {
    if (!hex || !out) return -1;
    if (strlen(hex) != out_len * 2u) return -1;
    for (size_t i = 0; i < out_len; i++) {
        int hi = psionic_hex_nibble(hex[i * 2u + 0u]);
        int lo = psionic_hex_nibble(hex[i * 2u + 1u]);
        if (hi < 0 || lo < 0) return -1;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return 0;
}

PSIONIC_SEC_UNUSED static size_t psionic_b64_encode_buf(const uint8_t *in, size_t len, char *out, size_t out_cap) {
    static const char k_b64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t need = ((len + 2u) / 3u) * 4u;
    if (!out || out_cap <= need) return 0u;
    size_t w = 0u;
    for (size_t i = 0; i < len; i += 3u) {
        uint32_t v = (uint32_t)in[i] << 16;
        if (i + 1u < len) v |= (uint32_t)in[i + 1u] << 8;
        if (i + 2u < len) v |= (uint32_t)in[i + 2u];
        out[w++] = k_b64[(v >> 18) & 63u];
        out[w++] = k_b64[(v >> 12) & 63u];
        out[w++] = (i + 1u < len) ? k_b64[(v >> 6) & 63u] : '=';
        out[w++] = (i + 2u < len) ? k_b64[v & 63u] : '=';
    }
    out[w] = '\0';
    return w;
}

PSIONIC_SEC_UNUSED static int psionic_b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return (int)(c - 'A');
    if (c >= 'a' && c <= 'z') return (int)(c - 'a' + 26);
    if (c >= '0' && c <= '9') return (int)(c - '0' + 52);
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

PSIONIC_SEC_UNUSED static int psionic_b64_decode_buf(const char *b64, size_t b64_len,
                                                     uint8_t *out, size_t out_cap, size_t *out_len) {
    if (out_len) *out_len = 0u;
    if (!b64 || !out || !out_len || (b64_len % 4u) != 0u) return -1;
    size_t w = 0u;
    for (size_t i = 0; i < b64_len; i += 4u) {
        int v0 = psionic_b64_val((unsigned char)b64[i]);
        int v1 = psionic_b64_val((unsigned char)b64[i + 1u]);
        int p2 = (b64[i + 2u] == '=');
        int p3 = (b64[i + 3u] == '=');
        int v2 = p2 ? 0 : psionic_b64_val((unsigned char)b64[i + 2u]);
        int v3 = p3 ? 0 : psionic_b64_val((unsigned char)b64[i + 3u]);
        if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0 || (p2 && !p3)) return -1;
        if ((p2 || p3) && i + 4u != b64_len) return -1;
        uint32_t tri = ((uint32_t)v0 << 18) | ((uint32_t)v1 << 12) | ((uint32_t)v2 << 6) | (uint32_t)v3;
        if (w >= out_cap) return -1;
        out[w++] = (uint8_t)((tri >> 16) & 0xFFu);
        if (!p2) {
            if (w >= out_cap) return -1;
            out[w++] = (uint8_t)((tri >> 8) & 0xFFu);
        }
        if (!p3) {
            if (w >= out_cap) return -1;
            out[w++] = (uint8_t)(tri & 0xFFu);
        }
    }
    *out_len = w;
    return 0;
}

PSIONIC_SEC_UNUSED static void psionic_oaci_destroy(PsionicOaciCtx *ctx) {
    if (!ctx) return;
    if (ctx->attestation_evidence_json) {
        free(ctx->attestation_evidence_json);
        ctx->attestation_evidence_json = NULL;
    }
    psionic_secure_zero(ctx, sizeof(*ctx));
}

/* Resolves and SHA-256 hashes a sidecar coax.trust.v1 receipt:
   - If PSIONIC_TRUST_JSON is set ("off"/"0" disables; otherwise must name a valid coax.trust.v1 file),
     reads and validates it or fails closed (-1).
   - Otherwise probes sibling <exe>.trust.json alongside the running executable; returns 1 when
     present and valid, 0 when absent, or -1 if present on disk but unreadable/corrupt. */
PSIONIC_SEC_UNUSED static int psionic_resolve_trust_json_sha256(uint8_t out_sha32[32],
                                                                char *out_path,
                                                                size_t out_path_cap) {
    if (!out_sha32) return -1;
    psionic_secure_zero(out_sha32, 32u);
    if (out_path && out_path_cap > 0) out_path[0] = '\0';

    char cand[2048];
    cand[0] = '\0';
    int explicit_env = 0;
    const char *env_p = getenv("PSIONIC_TRUST_JSON");
    if (env_p && env_p[0]) {
        if (strcmp(env_p, "off") == 0 || strcmp(env_p, "0") == 0) return 0;
        size_t elen = strlen(env_p);
        if (elen >= sizeof(cand)) return -1;
        memcpy(cand, env_p, elen + 1u);
        explicit_env = 1;
    } else {
        char exe_buf[1980];
        exe_buf[0] = '\0';
#if defined(__APPLE__)
        uint32_t bsz = (uint32_t)sizeof(exe_buf);
        if (_NSGetExecutablePath(exe_buf, &bsz) != 0) exe_buf[0] = '\0';
#elif defined(_WIN32)
        DWORD wn = GetModuleFileNameA(NULL, exe_buf, (DWORD)(sizeof(exe_buf) - 1u));
        if (wn == 0 || wn >= sizeof(exe_buf) - 1u) exe_buf[0] = '\0';
        else exe_buf[wn] = '\0';
#else
        ssize_t rn = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1u);
        if (rn > 0 && (size_t)rn < sizeof(exe_buf)) exe_buf[rn] = '\0';
        else exe_buf[0] = '\0';
#endif
        if (!exe_buf[0]) return 0;
        int sn = snprintf(cand, sizeof(cand), "%s.trust.json", exe_buf);
        if (sn <= 0 || (size_t)sn >= sizeof(cand)) return 0;
        struct stat st;
        if (stat(cand, &st) != 0) return 0;
    }

    FILE *fp = fopen(cand, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    long fsz = ftell(fp);
    if (fsz <= 16 || fsz > (16L * 1024L * 1024L) || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return -1;
    }
    size_t n = (size_t)fsz;
    char *buf = (char *)malloc(n + 1u);
    if (!buf) { fclose(fp); return -1; }
    size_t rd = fread(buf, 1u, n, fp);
    int ferr = ferror(fp);
    fclose(fp);
    if (ferr || rd != n) {
        free(buf);
        return -1;
    }
    buf[n] = '\0';
    if (!strstr(buf, "\"schema\"") || !strstr(buf, "\"coax.trust.v1\"")) {
        free(buf);
        return explicit_env ? -1 : -1;
    }
    coax_string cs = { buf, (int64_t)n };
    coax_t_S_Digest dg = S_hash(cs);
    free(buf);
    if (dg.error != 0) return -1;
    for (size_t i = 0; i < 8u; i++) {
        uint32_t w = dg.words.e[i];
        out_sha32[i * 4u + 0u] = (uint8_t)(w >> 24);
        out_sha32[i * 4u + 1u] = (uint8_t)(w >> 16);
        out_sha32[i * 4u + 2u] = (uint8_t)(w >> 8);
        out_sha32[i * 4u + 3u] = (uint8_t)w;
    }
    if (out_path && out_path_cap > 0) {
        snprintf(out_path, out_path_cap, "%s", cand);
    }
    return 1;
}

PSIONIC_SEC_UNUSED static int psionic_oaci_init_ex(PsionicOaciCtx *ctx,
                                                   int local_at_level,
                                                   uint16_t default_suite_id,
                                                   const uint8_t model_merkle_root[32],
                                                   const uint8_t *lora_sha256_opt,
                                                   const uint8_t *release_event_id_opt,
                                                   const char *attestation_evidence_json_opt,
                                                   int max_tokens_limit,
                                                   int max_prompt_bound) {
    if (!ctx || !model_merkle_root) return -1;
    if (ctx->attestation_evidence_json) {
        free(ctx->attestation_evidence_json);
    }
    memset(ctx, 0, sizeof(*ctx));

    uint16_t suite = (default_suite_id == 0x0201u || default_suite_id == 0x0202u || default_suite_id == 0x0301u)
                   ? default_suite_id : 0x0301u;
    ctx->default_suite_id = suite;

    /* 1. Generate 0x0301 Orthogonal PQ KEM (X25519 + ML-KEM-1024 + HQC-256) */
    uint8_t ortho_seed[128];
    if (psionic_csprng_bytes(ortho_seed, sizeof(ortho_seed)) != 0) return -1;
    coax_rv_u8 c_oseed = { ortho_seed, 128 };
    coax_v_u8  c_opub  = { ctx->kem_ortho_pub, 8837 };
    coax_v_u8  c_osk   = { ctx->kem_ortho_sk, 128 };
    int ok_ortho = oaci_ortho_xmh_keygen(c_oseed, c_opub, c_osk) ? 1 : 0;
    psionic_secure_zero(ortho_seed, sizeof(ortho_seed));
    if (!ok_ortho) {
        psionic_oaci_destroy(ctx);
        return -1;
    }

    /* 2. Generate 0x0202 Hybrid ML-KEM-1024 keypair */
    uint8_t kem1024_seed[96];
    if (psionic_csprng_bytes(kem1024_seed, sizeof(kem1024_seed)) != 0) {
        psionic_oaci_destroy(ctx);
        return -1;
    }
    coax_rv_u8 c_s1024 = { kem1024_seed, 96 };
    coax_v_u8  c_p1024 = { ctx->kem1024_pub, 1600 };
    coax_v_u8  c_d1024 = { ctx->kem1024_dk, 3200 };
    int ok_k1024 = oaci_kem1024_keygen(c_s1024, c_p1024, c_d1024) ? 1 : 0;
    psionic_secure_zero(kem1024_seed, sizeof(kem1024_seed));
    if (!ok_k1024) {
        psionic_oaci_destroy(ctx);
        return -1;
    }

    /* 3. Generate 0x0201 Hybrid ML-KEM-768 keypair */
    uint8_t kem_seed[96];
    if (psionic_csprng_bytes(kem_seed, sizeof(kem_seed)) != 0) {
        psionic_oaci_destroy(ctx);
        return -1;
    }
    coax_rv_u8 c_seed = { kem_seed, 96 };
    coax_v_u8  c_pub  = { ctx->kem_pub, 1216 };
    coax_v_u8  c_dk   = { ctx->kem_dk, 2432 };
    int ok_kem = oaci_kem768_keygen(c_seed, c_pub, c_dk) ? 1 : 0;
    psionic_secure_zero(kem_seed, sizeof(kem_seed));
    if (!ok_kem) {
        psionic_oaci_destroy(ctx);
        return -1;
    }

    /* 4. Generate HW_PSK P-256 ECDH keypair (advertised & enforced when AtLevel >= 2) */
    int ok_hw = 0;
    for (int attempt = 0; attempt < 8 && !ok_hw; attempt++) {
        if (psionic_csprng_bytes(ctx->hw_psk_sk, 32u) != 0) break;
        coax_v_u8 c_hsk = { ctx->hw_psk_sk, 32 };
        coax_v_u8 c_hpk = { ctx->hw_psk_pk, 65 };
        if (p256_public_key(c_hsk, c_hpk)) ok_hw = 1;
    }
    if (!ok_hw) {
        psionic_oaci_destroy(ctx);
        return -1;
    }

    /* 5. Generate SHRINCS (0x02) hash-only receipt & attestation binding keypair */
    uint8_t sh_seed[48];
    if (psionic_csprng_bytes(sh_seed, sizeof(sh_seed)) != 0) {
        psionic_oaci_destroy(ctx);
        return -1;
    }
    coax_rv_u8 c_sh_seed = { sh_seed, 48 };
    coax_v_u8  c_sh_pk   = { ctx->shrincs_pk, 32 };
    coax_v_u8  c_sh_sk   = { ctx->shrincs_sk, 80 };
    coax_v_t_ShrincsState c_sh_st = { &ctx->shrincs_st, 1 };
    int ok_sh = (oaci_shrincs_keygen(c_sh_seed, c_sh_pk, c_sh_sk) && oaci_shrincs_state_init(c_sh_st)) ? 1 : 0;
    psionic_secure_zero(sh_seed, sizeof(sh_seed));
    if (!ok_sh) {
        psionic_oaci_destroy(ctx);
        return -1;
    }

    /* 6. Generate legacy P-256 (0x00) receipt keypair */
    int ok_sig = 0;
    for (int attempt = 0; attempt < 8 && !ok_sig; attempt++) {
        if (psionic_csprng_bytes(ctx->sig_sk, 32u) != 0) break;
        coax_v_u8 c_sk = { ctx->sig_sk, 32 };
        coax_v_u8 c_pk = { ctx->sig_pk, 65 };
        if (p256_public_key(c_sk, c_pk)) ok_sig = 1;
    }
    if (!ok_sig) {
        psionic_oaci_destroy(ctx);
        return -1;
    }

    coax_v_t_OaciReplayCache c_rc = { &ctx->replay, 1 };
    if (!oaci_replay_init(c_rc)) {
        psionic_oaci_destroy(ctx);
        return -1;
    }

    int eff_tier = (local_at_level >= 1 && local_at_level <= 6) ? local_at_level : 1;
    ctx->cfg.local_at_level = (int64_t)eff_tier;
    ctx->cfg.posture_intact = 1;
    memcpy(ctx->cfg.loaded_model_merkle_root.e, model_merkle_root, 32u);
    if (lora_sha256_opt) {
        ctx->cfg.has_loaded_lora = 1;
        memcpy(ctx->cfg.loaded_lora_sha256.e, lora_sha256_opt, 32u);
    } else {
        ctx->cfg.has_loaded_lora = 0;
    }
    ctx->cfg.max_tokens_limit = (int64_t)((max_tokens_limit > 0) ? max_tokens_limit : 4096);
    ctx->cfg.max_prompt_bound = (int64_t)((max_prompt_bound > 0) ? max_prompt_bound : 32768);

    const uint8_t *active_pk = (suite == 0x0301u) ? ctx->kem_ortho_pub
                             : ((suite == 0x0202u) ? ctx->kem1024_pub : ctx->kem_pub);
    int64_t active_pk_len    = (suite == 0x0301u) ? 8837
                             : ((suite == 0x0202u) ? 1600 : 1216);
    coax_rv_u8 c_act_pk = { active_pk, active_pk_len };
    coax_string cs_act  = { (const char *)active_pk, active_pk_len };
    coax_t_S_Digest dg_ep = S_hash(cs_act);
    if (dg_ep.error != 0) {
        psionic_oaci_destroy(ctx);
        return -1;
    }
    for (size_t i = 0; i < 8u; i++) {
        uint32_t w = dg_ep.words.e[i];
        ctx->endpoint_id_pk[i * 4u + 0u] = (uint8_t)(w >> 24);
        ctx->endpoint_id_pk[i * 4u + 1u] = (uint8_t)(w >> 16);
        ctx->endpoint_id_pk[i * 4u + 2u] = (uint8_t)(w >> 8);
        ctx->endpoint_id_pk[i * 4u + 3u] = (uint8_t)w;
    }

    if (release_event_id_opt) {
        memcpy(ctx->release_event_id, release_event_id_opt, 32u);
    } else if (psionic_csprng_bytes(ctx->release_event_id, 32u) != 0) {
        psionic_oaci_destroy(ctx);
        return -1;
    }

    /* Pre-sign openagents.att.v2 binding under SHRINCS (sig_alg = 2) */
    coax_rv_u8 c_ep_rv  = { ctx->endpoint_id_pk, 32 };
    coax_rv_u8 c_hw_rv  = { (eff_tier >= 2) ? ctx->hw_psk_pk : NULL, (eff_tier >= 2) ? 65 : 0 };
    coax_rv_u8 c_rel_rv = { ctx->release_event_id, 32 };
    coax_rv_u8 c_mmr_rv = { ctx->cfg.loaded_model_merkle_root.e, 32 };
    coax_rv_u8 c_lor_rv = { ctx->cfg.loaded_lora_sha256.e, 32 };
    coax_v_t_SlhDsaWork c_ws = { &ctx->slh_ws, 1 };
    coax_rv_u8 c_sh_sk_rv = { ctx->shrincs_sk, 80 };
    coax_v_u8  c_bsig     = { ctx->binding_sig, 4321 };
    int64_t bsig_n = oaci_sign_binding_v2_shrincs(
        c_ep_rv, c_act_pk, c_hw_rv, c_rel_rv, c_mmr_rv, c_lor_rv,
        c_ws, c_sh_st, c_sh_sk_rv, c_bsig);
    if (bsig_n <= 0) {
        psionic_oaci_destroy(ctx);
        return -1;
    }
    ctx->binding_sig_len = (size_t)bsig_n;

    int tr_rc = psionic_resolve_trust_json_sha256(ctx->trust_sha256, NULL, 0);
    if (tr_rc < 0) {
        psionic_oaci_destroy(ctx);
        return -1;
    }
    if (tr_rc > 0) {
        ctx->has_trust_sha256 = 1;
        coax_rv_u8 c_tr_rv  = { ctx->trust_sha256, 32 };
        coax_v_u8  c_tbsig  = { ctx->trust_binding_sig, 4321 };
        int64_t tbsig_n = oaci_sign_binding_v2_trust_shrincs(
            c_ep_rv, c_act_pk, c_hw_rv, c_rel_rv, c_mmr_rv, c_lor_rv, c_tr_rv,
            c_ws, c_sh_st, c_sh_sk_rv, c_tbsig);
        if (tbsig_n <= 0) {
            psionic_oaci_destroy(ctx);
            return -1;
        }
        ctx->trust_binding_sig_len = (size_t)tbsig_n;
    }

    if (ctx->has_trust_sha256) {
        char trust_hex[65];
        char tbsig_b64[5800];
        psionic_hex_encode_bytes(ctx->trust_sha256, 32u, trust_hex);
        if (psionic_b64_encode_buf(ctx->trust_binding_sig, ctx->trust_binding_sig_len,
                                   tbsig_b64, sizeof(tbsig_b64)) == 0u) {
            psionic_oaci_destroy(ctx);
            return -1;
        }
        const char *ev_in = (attestation_evidence_json_opt && attestation_evidence_json_opt[0])
                          ? attestation_evidence_json_opt : NULL;
        if (ev_in && !strstr(ev_in, "\"trust_sha256\"")) {
            size_t ev_len = strlen(ev_in);
            size_t end_trim = ev_len;
            while (end_trim > 0 && isspace((unsigned char)ev_in[end_trim - 1u])) end_trim--;
            if (end_trim >= 2u && ev_in[0] == '{' && ev_in[end_trim - 1u] == '}') {
                size_t inner_trim = end_trim - 1u;
                while (inner_trim > 1u && isspace((unsigned char)ev_in[inner_trim - 1u])) inner_trim--;
                int empty_obj = (inner_trim == 1u) ? 1 : 0;
                size_t cap = end_trim + 6144u;
                char *merged = (char *)malloc(cap);
                if (!merged) {
                    psionic_oaci_destroy(ctx);
                    return -1;
                }
                int wn = snprintf(merged, cap,
                    "%.*s%s\"trust_manifest_schema\":\"coax.trust.v1\","
                    "\"trust_sha256\":\"%s\","
                    "\"trust_binding_domain\":\"openagents.att.v2.trust\","
                    "\"trust_binding_sig_alg\":2,"
                    "\"trust_binding_signature_b64\":\"%s\"}",
                    (int)(end_trim - 1u), ev_in, empty_obj ? "" : ",",
                    trust_hex, tbsig_b64);
                if (wn <= 0 || (size_t)wn >= cap) {
                    free(merged);
                    psionic_oaci_destroy(ctx);
                    return -1;
                }
                ctx->attestation_evidence_json = merged;
                ctx->attestation_evidence_len = (size_t)wn;
            } else {
                ctx->attestation_evidence_json = (char *)malloc(ev_len + 1u);
                if (!ctx->attestation_evidence_json) {
                    psionic_oaci_destroy(ctx);
                    return -1;
                }
                memcpy(ctx->attestation_evidence_json, ev_in, ev_len + 1u);
                ctx->attestation_evidence_len = ev_len;
            }
        } else if (ev_in) {
            size_t ev_len = strlen(ev_in);
            ctx->attestation_evidence_json = (char *)malloc(ev_len + 1u);
            if (!ctx->attestation_evidence_json) {
                psionic_oaci_destroy(ctx);
                return -1;
            }
            memcpy(ctx->attestation_evidence_json, ev_in, ev_len + 1u);
            ctx->attestation_evidence_len = ev_len;
        } else {
            size_t cap = 6144u;
            char *auto_ev = (char *)malloc(cap);
            if (!auto_ev) {
                psionic_oaci_destroy(ctx);
                return -1;
            }
            int wn = snprintf(auto_ev, cap,
                "{\"schema\":\"openagents.att.v2.trust\","
                "\"trust_manifest_schema\":\"coax.trust.v1\","
                "\"trust_sha256\":\"%s\","
                "\"trust_binding_domain\":\"openagents.att.v2.trust\","
                "\"trust_binding_sig_alg\":2,"
                "\"trust_binding_signature_b64\":\"%s\"}",
                trust_hex, tbsig_b64);
            if (wn <= 0 || (size_t)wn >= cap) {
                free(auto_ev);
                psionic_oaci_destroy(ctx);
                return -1;
            }
            ctx->attestation_evidence_json = auto_ev;
            ctx->attestation_evidence_len = (size_t)wn;
        }
    } else if (attestation_evidence_json_opt && attestation_evidence_json_opt[0]) {
        size_t ev_len = strlen(attestation_evidence_json_opt);
        ctx->attestation_evidence_json = (char *)malloc(ev_len + 1u);
        if (!ctx->attestation_evidence_json) {
            psionic_oaci_destroy(ctx);
            return -1;
        }
        memcpy(ctx->attestation_evidence_json, attestation_evidence_json_opt, ev_len + 1u);
        ctx->attestation_evidence_len = ev_len;
    }

    ctx->initialized = 1;
    return 0;
}

PSIONIC_SEC_UNUSED static int psionic_oaci_init(PsionicOaciCtx *ctx,
                                                int local_at_level,
                                                const uint8_t model_merkle_root[32],
                                                const uint8_t *lora_sha256_opt,
                                                int max_tokens_limit,
                                                int max_prompt_bound) {
    return psionic_oaci_init_ex(ctx, local_at_level, 0x0201u,
                                model_merkle_root, lora_sha256_opt, NULL, NULL,
                                max_tokens_limit, max_prompt_bound);
}
#endif /* PSIONIC_HAS_OACI_COAX */

#endif /* PSIONIC_SERVE_SECURITY_H */
