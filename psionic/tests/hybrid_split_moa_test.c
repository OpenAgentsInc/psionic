/* Firm reason: 5 (2-process POSIX TCP loopback Ch 186 Law 1 bit-exact parity,
   Ch 190 topology_gen fencing, and Ch 195 per-stage PkReceipt chain check for
   #authority psionic/lib/mesh/hybrid-split-moa.coax — OO-11 / psionic#1242). */
#define _POSIX_C_SOURCE 200809L

#include "hybrid_split_moa.h"

#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

#define HSM_SPLIT_DENSE 1
#define HSM_PRIO_P0 0
#define HSM_ADMIT_OK 0
#define HSM_REFUSE_HIGH_RTT_USE_MOA 5
#define HSM_REFUSE_P0_RTT_EXCEEDED 6
#define HSM_REFUSE_TIER_DOWNGRADE 9

#define HSM_FRAME_OK 0
#define HSM_FRAME_STALE_GEN 4
#define HSM_FRAME_HEAD_BYTES 48
#define HSM_FRAME_TAIL_BYTES 4

#define HSM_MOA_SHORT_CIRCUIT_WINNER 1
#define HSM_MOA_ESCALATE_REDUCER 2

#define HSM_HYBRID_HIDDEN 8
#define HSM_HYBRID_KV_DIM 4
#define HSM_HYBRID_MAX_POS 64
#define HSM_HYBRID_CONV_TAPS 3
#define HSM_STEPS 32
#define HSM_TOPOLOGY_GEN 5u
#define HSM_REQ_ID 1001ULL

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            return 1;                                                            \
        }                                                                        \
    } while (0)

typedef struct {
    int64_t frame_status;
    int64_t greedy_token;
    float final_x[HSM_HYBRID_HIDDEN];
    coax_t_HsmStageReceipt stage1_receipt;
} Stage1Reply;

static void set_socket_timeout(int fd, int timeout_ms) {
    struct timeval tv;
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

static int write_exact(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = send(fd, p + sent, n - sent, 0);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return -1;
        }
        sent += (size_t)w;
    }
    return 0;
}

static int read_exact(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < n) {
        ssize_t r = recv(fd, p + got, n - got, 0);
        if (r == 0) return -1;
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        got += (size_t)r;
    }
    return 0;
}

static int open_loopback_listener(uint16_t *out_port) {
    /* Try dedicated Lane R1-L2 ports 19501..19510 first. */
    for (uint16_t port = 19501; port <= 19510; port++) {
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return -1;
        int one = 1;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        struct sockaddr_in addr;
        memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        if (inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) != 1) { close(fd); return -1; }
        if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0 && listen(fd, 4) == 0) {
            *out_port = port;
            return fd;
        }
        close(fd);
    }
    return -1;
}

static int run_stage1_worker(int listen_fd, int ready_write_fd) {
    /* Downstream-first readiness: signal parent only after listener is live. */
    uint8_t ready_byte = 1;
    if (write(ready_write_fd, &ready_byte, 1) != 1) {
        close(listen_fd);
        return 2;
    }
    close(ready_write_fd);

    set_socket_timeout(listen_fd, 5000);
    int conn = accept(listen_fd, NULL, NULL);
    close(listen_fd);
    if (conn < 0) return 3;
    set_socket_timeout(conn, 5000);
    int one = 1;
    setsockopt(conn, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    /* Stage 1 [2..4) strictly process-local GDN conv/recurrent state + QSA KV cache. */
    float conv_s1[2 * HSM_HYBRID_CONV_TAPS * HSM_HYBRID_HIDDEN];
    float rec_s1[2 * HSM_HYBRID_HIDDEN];
    float k_s1[2 * HSM_HYBRID_MAX_POS * HSM_HYBRID_KV_DIM];
    float v_s1[2 * HSM_HYBRID_MAX_POS * HSM_HYBRID_KV_DIM];
    memset(conv_s1, 0, sizeof(conv_s1));
    memset(rec_s1, 0, sizeof(rec_s1));
    memset(k_s1, 0, sizeof(k_s1));
    memset(v_s1, 0, sizeof(v_s1));

    const size_t wire_len =
        HSM_FRAME_HEAD_BYTES + (HSM_HYBRID_HIDDEN + HSM_HYBRID_KV_DIM) * 4 + HSM_FRAME_TAIL_BYTES;
    uint8_t frame[256];

    for (int step = 0; step < HSM_STEPS; ) {
        if (read_exact(conn, frame, wire_len) != 0) {
            close(conn);
            return 4;
        }
        float x_s1[HSM_HYBRID_HIDDEN];
        float sb_s1[HSM_HYBRID_KV_DIM];
        memset(x_s1, 0, sizeof(x_s1));
        memset(sb_s1, 0, sizeof(sb_s1));

        coax_t_HsmFrameHeader dec = hsm_frame_decode(
            (coax_v_u8){frame, (int64_t)wire_len},
            HSM_TOPOLOGY_GEN,
            1,
            2,
            step,
            HSM_HYBRID_HIDDEN,
            HSM_HYBRID_KV_DIM,
            (coax_v_f32){x_s1, HSM_HYBRID_HIDDEN},
            (coax_v_f32){sb_s1, HSM_HYBRID_KV_DIM}
        );

        Stage1Reply reply;
        memset(&reply, 0, sizeof(reply));
        reply.frame_status = dec.status;

        if (dec.status != HSM_FRAME_OK) {
            reply.greedy_token = -1;
            if (write_exact(conn, &reply, sizeof(reply)) != 0) {
                close(conn);
                return 5;
            }
            continue;
        }

        float x_s1_in[HSM_HYBRID_HIDDEN];
        memcpy(x_s1_in, x_s1, sizeof(x_s1_in));

        _Bool ok = hsm_hybrid_run_layers(
            2,
            4,
            step,
            (coax_v_f32){x_s1, HSM_HYBRID_HIDDEN},
            (coax_v_f32){sb_s1, HSM_HYBRID_KV_DIM},
            (coax_v_f32){conv_s1, (int64_t)(sizeof(conv_s1) / sizeof(conv_s1[0]))},
            (coax_v_f32){rec_s1, (int64_t)(sizeof(rec_s1) / sizeof(rec_s1[0]))},
            (coax_v_f32){k_s1, (int64_t)(sizeof(k_s1) / sizeof(k_s1[0]))},
            (coax_v_f32){v_s1, (int64_t)(sizeof(v_s1) / sizeof(v_s1[0]))}
        );
        if (!ok) {
            close(conn);
            return 6;
        }

        reply.greedy_token = hsm_hybrid_greedy_token((coax_v_f32){x_s1, HSM_HYBRID_HIDDEN});
        memcpy(reply.final_x, x_s1, sizeof(x_s1));
        reply.stage1_receipt = hsm_build_stage_receipt(
            1,
            (int64_t)HSM_TOPOLOGY_GEN,
            HSM_REQ_ID,
            step,
            22000000000LL,
            1500000000LL,
            (coax_v_f32){x_s1_in, HSM_HYBRID_HIDDEN},
            (coax_v_f32){x_s1, HSM_HYBRID_HIDDEN}
        );
        if (write_exact(conn, &reply, sizeof(reply)) != 0) {
            close(conn);
            return 7;
        }
        step++;
    }

    close(conn);
    return 0;
}

int main(void) {
    signal(SIGPIPE, SIG_IGN);

    /* 1. Verify Mode S2 physics & trust gates directly via C ABI */
    coax_t_HsmTopology topo;
    memset(&topo, 0, sizeof(topo));
    topo.split_mode = HSM_SPLIT_DENSE;
    topo.priority = HSM_PRIO_P0;
    topo.n_stages = 2;
    topo.total_layers = 4;
    topo.model_params_b = 70;
    topo.vram_required_bytes = 40000000000LL;
    topo.single_node_vram_bytes = 24000000000LL;
    topo.max_hop_rtt_ms = 6;
    topo.prev_topology_gen = 4;
    topo.topology_gen = (int64_t)HSM_TOPOLOGY_GEN;
    topo.req_is_private = false;
    topo.req_min_at_level = 3;
    topo.layer_start.e[0] = 0; topo.layer_end.e[0] = 2;
    topo.layer_start.e[1] = 2; topo.layer_end.e[1] = 4;
    topo.stage_verified.e[0] = true; topo.stage_verified.e[1] = true;
    topo.stage_private_allowlisted.e[0] = true; topo.stage_private_allowlisted.e[1] = true;
    topo.stage_at_level.e[0] = 3; topo.stage_at_level.e[1] = 4;
    topo.stage_ready.e[0] = true; topo.stage_ready.e[1] = true;

    CHECK(hsm_admit_split_topology(topo) == HSM_ADMIT_OK);

    coax_t_HsmTopology wan_topo = topo;
    wan_topo.max_hop_rtt_ms = 150;
    CHECK(hsm_admit_split_topology(wan_topo) == HSM_REFUSE_HIGH_RTT_USE_MOA);

    coax_t_HsmTopology p0_15ms = topo;
    p0_15ms.max_hop_rtt_ms = 15;
    CHECK(hsm_admit_split_topology(p0_15ms) == HSM_REFUSE_P0_RTT_EXCEEDED);

    coax_t_HsmTopology downgrade = topo;
    downgrade.stage_at_level.e[1] = 2;
    CHECK(hsm_admit_split_topology(downgrade) == HSM_REFUSE_TIER_DOWNGRADE);

    /* 2. Spawn real Stage 1 worker process listening on loopback TCP (19501..19510) */
    uint16_t port = 0;
    int listen_fd = open_loopback_listener(&port);
    CHECK(listen_fd >= 0);

    int ready_pipe[2];
    CHECK(pipe(ready_pipe) == 0);

    _Bool ready_flags[2] = {false, false};
    CHECK(!hsm_can_publish_stage(0, 2, (coax_v_bool){ready_flags, 2}));
    CHECK(hsm_can_publish_stage(1, 2, (coax_v_bool){ready_flags, 2}));

    pid_t child = fork();
    CHECK(child >= 0);
    if (child == 0) {
        close(ready_pipe[0]);
        int rc = run_stage1_worker(listen_fd, ready_pipe[1]);
        _exit(rc);
    }

    close(listen_fd);
    close(ready_pipe[1]);

    uint8_t ready_byte = 0;
    CHECK(read(ready_pipe[0], &ready_byte, 1) == 1 && ready_byte == 1);
    close(ready_pipe[0]);

    /* Downstream Stage 1 is now warm; Stage 0 may publish! */
    ready_flags[1] = true;
    CHECK(hsm_can_publish_stage(0, 2, (coax_v_bool){ready_flags, 2}));
    ready_flags[0] = true;

    int sock = socket(AF_INET, SOCK_STREAM, 0);
    CHECK(sock >= 0);
    set_socket_timeout(sock, 5000);
    int one = 1;
    setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    struct sockaddr_in dst;
    memset(&dst, 0, sizeof(dst));
    dst.sin_family = AF_INET;
    dst.sin_port = htons(port);
    CHECK(inet_pton(AF_INET, "127.0.0.1", &dst.sin_addr) == 1);
    CHECK(connect(sock, (struct sockaddr *)&dst, sizeof(dst)) == 0);

    /* Unsplit single-node reference state [0..4) */
    float conv_all[4 * HSM_HYBRID_CONV_TAPS * HSM_HYBRID_HIDDEN];
    float rec_all[4 * HSM_HYBRID_HIDDEN];
    float k_all[4 * HSM_HYBRID_MAX_POS * HSM_HYBRID_KV_DIM];
    float v_all[4 * HSM_HYBRID_MAX_POS * HSM_HYBRID_KV_DIM];
    memset(conv_all, 0, sizeof(conv_all));
    memset(rec_all, 0, sizeof(rec_all));
    memset(k_all, 0, sizeof(k_all));
    memset(v_all, 0, sizeof(v_all));

    /* Stage 0 process-local state [0..2) */
    float conv_s0[2 * HSM_HYBRID_CONV_TAPS * HSM_HYBRID_HIDDEN];
    float rec_s0[2 * HSM_HYBRID_HIDDEN];
    float k_s0[2 * HSM_HYBRID_MAX_POS * HSM_HYBRID_KV_DIM];
    float v_s0[2 * HSM_HYBRID_MAX_POS * HSM_HYBRID_KV_DIM];
    memset(conv_s0, 0, sizeof(conv_s0));
    memset(rec_s0, 0, sizeof(rec_s0));
    memset(k_s0, 0, sizeof(k_s0));
    memset(v_s0, 0, sizeof(v_s0));

    uint8_t frame[256];
    int64_t tok = 7;
    int matched_tokens = 0;

    for (int step = 0; step < HSM_STEPS; step++) {
        float x_in[HSM_HYBRID_HIDDEN];
        CHECK(hsm_hybrid_embed(tok, step, (coax_v_f32){x_in, HSM_HYBRID_HIDDEN}));

        /* Single-node unsplit reference */
        float x_unsplit[HSM_HYBRID_HIDDEN];
        float sb_unsplit[HSM_HYBRID_KV_DIM];
        memcpy(x_unsplit, x_in, sizeof(x_unsplit));
        memset(sb_unsplit, 0, sizeof(sb_unsplit));
        CHECK(hsm_hybrid_run_layers(
            0, 4, step,
            (coax_v_f32){x_unsplit, HSM_HYBRID_HIDDEN},
            (coax_v_f32){sb_unsplit, HSM_HYBRID_KV_DIM},
            (coax_v_f32){conv_all, (int64_t)(sizeof(conv_all) / sizeof(conv_all[0]))},
            (coax_v_f32){rec_all, (int64_t)(sizeof(rec_all) / sizeof(rec_all[0]))},
            (coax_v_f32){k_all, (int64_t)(sizeof(k_all) / sizeof(k_all[0]))},
            (coax_v_f32){v_all, (int64_t)(sizeof(v_all) / sizeof(v_all[0]))}
        ));
        int64_t tok_unsplit = hsm_hybrid_greedy_token((coax_v_f32){x_unsplit, HSM_HYBRID_HIDDEN});

        /* Stage 0 local execution [0..2) */
        float x_s0[HSM_HYBRID_HIDDEN];
        float sb_s0[HSM_HYBRID_KV_DIM];
        memcpy(x_s0, x_in, sizeof(x_s0));
        memset(sb_s0, 0, sizeof(sb_s0));
        CHECK(hsm_hybrid_run_layers(
            0, 2, step,
            (coax_v_f32){x_s0, HSM_HYBRID_HIDDEN},
            (coax_v_f32){sb_s0, HSM_HYBRID_KV_DIM},
            (coax_v_f32){conv_s0, (int64_t)(sizeof(conv_s0) / sizeof(conv_s0[0]))},
            (coax_v_f32){rec_s0, (int64_t)(sizeof(rec_s0) / sizeof(rec_s0[0]))},
            (coax_v_f32){k_s0, (int64_t)(sizeof(k_s0) / sizeof(k_s0[0]))},
            (coax_v_f32){v_s0, (int64_t)(sizeof(v_s0) / sizeof(v_s0[0]))}
        ));

        coax_t_HsmStageReceipt r0 = hsm_build_stage_receipt(
            0,
            (int64_t)HSM_TOPOLOGY_GEN,
            HSM_REQ_ID,
            step,
            20000000000LL,
            1500000000LL,
            (coax_v_f32){x_in, HSM_HYBRID_HIDDEN},
            (coax_v_f32){x_s0, HSM_HYBRID_HIDDEN}
        );
        CHECK(r0.valid);

        /* Step 0: first inject a stale topology_gen=4 frame across TCP to prove Ch 190 fencing */
        if (step == 0) {
            coax_t_HsmFrameHeader stale_hdr = {
                .status = 0,
                .topology_gen = HSM_TOPOLOGY_GEN - 1u,
                .req_id = HSM_REQ_ID,
                .seq_pos = step,
                .stage_from = 0,
                .stage_to = 1,
                .layer_next = 2,
                .rows = 1,
                .hidden_dim = HSM_HYBRID_HIDDEN,
                .kv_dim = HSM_HYBRID_KV_DIM,
                .payload_bytes = 0
            };
            int64_t sn = hsm_frame_encode(
                stale_hdr,
                (coax_v_f32){x_s0, HSM_HYBRID_HIDDEN},
                (coax_v_f32){sb_s0, HSM_HYBRID_KV_DIM},
                (coax_v_u8){frame, (int64_t)sizeof(frame)}
            );
            CHECK(sn > 0);
            CHECK(write_exact(sock, frame, (size_t)sn) == 0);
            Stage1Reply stale_reply;
            CHECK(read_exact(sock, &stale_reply, sizeof(stale_reply)) == 0);
            CHECK(stale_reply.frame_status == HSM_FRAME_STALE_GEN);
        }

        /* Send live topology_gen=5 frame over loopback TCP to Process B (Stage 1) */
        coax_t_HsmFrameHeader hdr = {
            .status = 0,
            .topology_gen = HSM_TOPOLOGY_GEN,
            .req_id = HSM_REQ_ID,
            .seq_pos = step,
            .stage_from = 0,
            .stage_to = 1,
            .layer_next = 2,
            .rows = 1,
            .hidden_dim = HSM_HYBRID_HIDDEN,
            .kv_dim = HSM_HYBRID_KV_DIM,
            .payload_bytes = 0
        };
        int64_t n = hsm_frame_encode(
            hdr,
            (coax_v_f32){x_s0, HSM_HYBRID_HIDDEN},
            (coax_v_f32){sb_s0, HSM_HYBRID_KV_DIM},
            (coax_v_u8){frame, (int64_t)sizeof(frame)}
        );
        CHECK(n > 0);
        CHECK(write_exact(sock, frame, (size_t)n) == 0);

        Stage1Reply reply;
        CHECK(read_exact(sock, &reply, sizeof(reply)) == 0);
        CHECK(reply.frame_status == HSM_FRAME_OK);
        CHECK(reply.greedy_token == tok_unsplit);
        CHECK(memcmp(reply.final_x, x_unsplit, sizeof(x_unsplit)) == 0);

        /* Verify per-stage Ch 195 PkReceipt chain & c93b2e1d settlement weights */
        coax_t_HsmStageReceipt chain[2] = {r0, reply.stage1_receipt};
        CHECK(hsm_verify_receipt_chain(
            (coax_v_t_HsmStageReceipt){chain, 2},
            2,
            (int64_t)HSM_TOPOLOGY_GEN,
            HSM_REQ_ID,
            step
        ));
        CHECK(hsm_stage_settlement_weight(r0) == 21500000000LL);
        CHECK(hsm_stage_settlement_weight(reply.stage1_receipt) == 23500000000LL);

        matched_tokens++;
        tok = reply.greedy_token;
    }

    close(sock);

    int status = 0;
    CHECK(waitpid(child, &status, 0) == child);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    CHECK(matched_tokens == HSM_STEPS);

    /* 3. Verify Mode S3 mesh-moa deterministic consensus & conflict escalation via C ABI */
    _Bool v3[3] = {true, true, true};
    _Bool ex3[3] = {true, true, true};
    _Bool sc3[3] = {true, true, true};
    int64_t cl_agree[3] = {42, 99, 42};
    int64_t cl_split[3] = {1, 2, 3};
    int64_t xp3[3] = {2, 6, 4};

    coax_t_HsmMoaDecision d_agree = hsm_arbitrate_moa(
        3,
        (coax_v_bool){v3, 3},
        (coax_v_bool){ex3, 3},
        (coax_v_bool){sc3, 3},
        (coax_v_s64){cl_agree, 3},
        (coax_v_s64){xp3, 3}
    );
    CHECK(d_agree.verdict == HSM_MOA_SHORT_CIRCUIT_WINNER && d_agree.winner_idx == 2);

    coax_t_HsmMoaDecision d_split = hsm_arbitrate_moa(
        3,
        (coax_v_bool){v3, 3},
        (coax_v_bool){ex3, 3},
        (coax_v_bool){sc3, 3},
        (coax_v_s64){cl_split, 3},
        (coax_v_s64){xp3, 3}
    );
    CHECK(d_split.verdict == HSM_MOA_ESCALATE_REDUCER &&
          d_split.reducer_primary_idx == 1 &&
          d_split.reducer_hedge_idx == 2);

    printf("hybrid_split_moa_test: PASS (port=%u, 2-proc TCP dense_split %d/%d bit-exact greedy tokens, stale_gen fenced, PkReceipt chain verified, mesh-moa arbiter verified)\n",
           (unsigned)port, matched_tokens, HSM_STEPS);
    return 0;
}
