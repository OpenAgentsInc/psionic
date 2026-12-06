/* Firm reason: 5 (strict C++14 -Wall -Wextra -Werror ASan/UBSan loopback HTTP test for
   Issue #1193 IR1 across ergo-serve.h, deepseek-v41-serve.h, tpu-coax.h, and
   psionic-serve-security.h: verifies #authority Host/Origin HTTP 403 lockdown, wildcard-free
   CORS echoing + Vary: Origin, and >240-byte JWT suffix HKDF tenant-salt isolation). */
#define _POSIX_C_SOURCE 200809L
#include <strings.h>

#include "../platform/tpu-host.h"
#include "tpu-coax.h"
#include "../platform/psionic-serve-security.h"
#include "../platform/ergo-serve.h"
#include "../platform/deepseek-v41-serve.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <pthread.h>
#include <sys/socket.h>

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            return 1;                                                             \
        }                                                                         \
    } while (0)

struct TpuGuardSrv {
    int  lfd;
    bool is_deepseek;
    int  max_reqs;
};

static void *tpu_guard_srv_main(void *arg) {
    TpuGuardSrv *srv = (TpuGuardSrv *)arg;
    for (int i = 0; i < srv->max_reqs; i++) {
        int cfd = accept(srv->lfd, nullptr, nullptr);
        if (cfd < 0) break;
        char cors_orig[256] = {0};
        if (srv->is_deepseek) {
            ds_set_cors_origin("");
            DsHttpRequest req;
            if (!ds_http_read_request(cfd, req)) { close(cfd); continue; }
            int rc = psionic_check_raw_http_guard(
                req.raw_headers.data(), req.raw_headers.size(),
                "127.0.0.1", "tpu.openagents.internal", "https://console.openagents.com",
                cors_orig, sizeof(cors_orig));
            if (rc < 0) {
                ds_http_send_json(cfd, 403, "Forbidden", "{\"error\":\"forbidden\"}");
                close(cfd);
                continue;
            }
            ds_set_cors_origin(cors_orig);
            if (req.path == "/sse") {
                (void)ds_http_begin_sse(cfd);
            } else {
                ds_http_send_json(cfd, 200, "OK", "{\"ok\":true,\"server\":\"deepseek-tpu\"}");
            }
        } else {
            ergo_set_cors_origin("");
            HttpRequest req;
            if (!http_read_request(cfd, req)) { close(cfd); continue; }
            int rc = psionic_check_raw_http_guard(
                req.raw_headers.data(), req.raw_headers.size(),
                "127.0.0.1", "tpu.openagents.internal", "https://console.openagents.com",
                cors_orig, sizeof(cors_orig));
            if (rc < 0) {
                http_send_json(cfd, 403, "Forbidden", "{\"error\":\"forbidden\"}");
                close(cfd);
                continue;
            }
            ergo_set_cors_origin(cors_orig);
            if (req.path == "/sse") {
                (void)http_begin_sse(cfd);
            } else {
                http_send_json(cfd, 200, "OK", "{\"ok\":true,\"server\":\"ergo-tpu\"}");
            }
        }
        close(cfd);
    }
    return nullptr;
}

static std::string send_raw_tpu_req(int port, const std::string &raw_req, int &out_status) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return "";
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) != 1) {
        close(fd);
        return "";
    }
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return "";
    }
    (void)send(fd, raw_req.data(), raw_req.size(), 0);
    std::string out;
    char buf[2048];
    ssize_t n;
    while ((n = recv(fd, buf, sizeof(buf), 0)) > 0) {
        out.append(buf, (size_t)n);
    }
    close(fd);
    out_status = 0;
    sscanf(out.c_str(), "HTTP/%*s %d", &out_status);
    return out;
}

int main(void) {
    signal(SIGPIPE, SIG_IGN);

    for (int kind = 0; kind < 2; kind++) {
        int lfd = socket(AF_INET, SOCK_STREAM, 0);
        CHECK(lfd >= 0);
        int opt = 1;
        setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        struct sockaddr_in addr;
        memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        CHECK(inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1);
        addr.sin_port = 0;
        CHECK(bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
        CHECK(listen(lfd, 16) == 0);
        socklen_t alen = sizeof(addr);
        CHECK(getsockname(lfd, (struct sockaddr *)&addr, &alen) == 0);
        int port = (int)ntohs(addr.sin_port);

        TpuGuardSrv srv = { lfd, kind == 1, 6 };
        pthread_t th;
        CHECK(pthread_create(&th, nullptr, tpu_guard_srv_main, &srv) == 0);

        int st = 0;
        /* 1. DNS rebinding Host: evil.example -> 403, zero wildcard CORS */
        std::string r1 = send_raw_tpu_req(port, "GET /health HTTP/1.1\r\nHost: evil.example\r\nConnection: close\r\n\r\n", st);
        CHECK(st == 403 && r1.find("Access-Control-Allow-Origin: *") == std::string::npos);

        /* 2. Browser CSRF Origin: https://evil.example -> 403 */
        std::string r2 = send_raw_tpu_req(port, "GET /health HTTP/1.1\r\nHost: localhost\r\nOrigin: https://evil.example\r\nConnection: close\r\n\r\n", st);
        CHECK(st == 403 && r2.find("Access-Control-Allow-Origin: *") == std::string::npos);

        /* 3. Sandboxed Origin: null -> 403 */
        std::string r3 = send_raw_tpu_req(port, "GET /health HTTP/1.1\r\nHost: localhost\r\nOrigin: null\r\nConnection: close\r\n\r\n", st);
        CHECK(st == 403);

        /* 4. Loopback Origin -> 200 echoing exact Origin + Vary: Origin */
        std::string r4 = send_raw_tpu_req(port, "GET /health HTTP/1.1\r\nHost: localhost\r\nOrigin: http://localhost:5173\r\nConnection: close\r\n\r\n", st);
        CHECK(st == 200);
        CHECK(r4.find("Access-Control-Allow-Origin: http://localhost:5173\r\n") != std::string::npos);
        CHECK(r4.find("Vary: Origin\r\n") != std::string::npos);
        CHECK(r4.find("Access-Control-Allow-Origin: *") == std::string::npos);

        /* 5. Explicit --allow-host + --allow-origin -> 200 */
        std::string r5 = send_raw_tpu_req(
            port,
            "GET /health HTTP/1.1\r\nHost: tpu.openagents.internal:443\r\nOrigin: https://console.openagents.com\r\nConnection: close\r\n\r\n",
            st);
        CHECK(st == 200);
        CHECK(r5.find("Access-Control-Allow-Origin: https://console.openagents.com\r\n") != std::string::npos);

        /* 6. SSE response also echoes matched Origin + Vary: Origin and never wildcard */
        std::string r6 = send_raw_tpu_req(
            port,
            "GET /sse HTTP/1.1\r\nHost: localhost\r\nOrigin: http://127.0.0.1:8080\r\nConnection: close\r\n\r\n",
            st);
        CHECK(st == 200);
        CHECK(r6.find("Access-Control-Allow-Origin: http://127.0.0.1:8080\r\n") != std::string::npos);
        CHECK(r6.find("Vary: Origin\r\n") != std::string::npos);
        CHECK(r6.find("Access-Control-Allow-Origin: *") == std::string::npos);

        pthread_join(th, nullptr);
        close(lfd);
    }

    (void)ergo_format_chat(nullptr, nullptr, false);

    /* Verify >240-byte Bearer JWTs sharing identical 600-byte prefix but differing only in final byte
       produce distinct HKDF tenant keys & salt_ids (no prefix truncation collision!). */
    uint8_t mk[32];
    CHECK(psionic_load_or_gen_master_key(nullptr, mk, nullptr, 0) == 0);
    std::string jwt_a = "Bearer " + std::string(600, 'A') + "_sig_alpha";
    std::string jwt_b = "Bearer " + std::string(600, 'A') + "_sig_alphb";
    PsionicTenantCtx ta, tb;
    CHECK(psionic_derive_tenant_from_parts(mk, jwt_a.c_str(), "", &ta) == 0);
    CHECK(psionic_derive_tenant_from_parts(mk, jwt_b.c_str(), "", &tb) == 0);
    CHECK(ta.salt_id != 0 && tb.salt_id != 0 && ta.salt_id != tb.salt_id);
    CHECK(memcmp(ta.enc_key, tb.enc_key, 32) != 0);
    psionic_secure_zero(mk, sizeof(mk));
    psionic_secure_zero(&ta, sizeof(ta));
    psionic_secure_zero(&tb, sizeof(tb));

    fprintf(stderr, "ALL ir1_tpu_security_test CHECKS PASSED (ASan/UBSan clean)!\n");
    return 0;
}
