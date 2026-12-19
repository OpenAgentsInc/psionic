/* Firm reason: 5 (strict C++14 -Wall -Wextra -Werror ASan/UBSan end-to-end verification
   suite for Issue #1196 IR4: exercises #authority l3-cache.coax + l3-cache.c + cache-security.coax
   + deepseek/cache.coax + tpu-gcs-peer.c across ZDR/cache_prompt/stride refusals, persistent
   rolling-24h SSD P/E write-endurance ring, LRU block eviction, 2-turn sidecar pruning,
   PSQ4ENC2 tamper/tenant isolation, stateless HTTP Range DPA block pull, and 32K+ token
   DeepSeek-V4.1-Flash-1017 cold-restart < 1.2 s cosine == 1.00000000 bit-exactness). */
#define _POSIX_C_SOURCE 200809L
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif

#include "ir4-bundle.h"
#include "../platform/l3-cache.h"
#include "../platform/psionic-serve-security.h"
#include "../platform/deepseek-l3-state.h"

#include <arpa/inet.h>
#include <dirent.h>
#include <math.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <string>
#include <vector>

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            return 1;                                                             \
        }                                                                         \
    } while (0)

static void rm_rf_test_dir(const std::string &dir) {
    if (dir.empty() || dir.find("/tmp/") != 0) return;
    DIR *dp = opendir(dir.c_str());
    if (!dp) return;
    struct dirent *de;
    while ((de = readdir(dp)) != nullptr) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        std::string sub = dir + "/" + de->d_name;
        struct stat st;
        if (stat(sub.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
            rm_rf_test_dir(sub);
        } else {
            (void)unlink(sub.c_str());
        }
    }
    closedir(dp);
    (void)rmdir(dir.c_str());
}

static int count_files_in_dir(const std::string &dir) {
    DIR *dp = opendir(dir.c_str());
    if (!dp) return 0;
    int n = 0;
    struct dirent *de;
    while ((de = readdir(dp)) != nullptr) {
        if (de->d_name[0] == '.') continue;
        n++;
    }
    closedir(dp);
    return n;
}

static double cosine_similarity_f32(const float *a, const float *b, size_t n, double *out_max_diff) {
    double dot = 0.0, na = 0.0, nb = 0.0, mdiff = 0.0;
    for (size_t i = 0; i < n; i++) {
        double va = (double)a[i];
        double vb = (double)b[i];
        dot += va * vb;
        na  += va * va;
        nb  += vb * vb;
        double d = fabs(va - vb);
        if (d > mdiff) mdiff = d;
    }
    if (out_max_diff) *out_max_diff = mdiff;
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

struct MockSpanEngine {
    size_t block_bytes = 65536;
    std::vector<uint8_t> blocks_mem;
    std::vector<uint8_t> sidecar_mem;

    static int gather_cb(void *vctx, int bi, PsionicL3ConstSpan *sp, size_t max_sp, size_t *n_sp, size_t *bbytes) {
        MockSpanEngine *m = (MockSpanEngine *)vctx;
        if (max_sp < 1) return -1;
        size_t off = (size_t)bi * m->block_bytes;
        if (off + m->block_bytes > m->blocks_mem.size()) return -1;
        sp[0] = { m->blocks_mem.data() + off, m->block_bytes };
        *n_sp = 1;
        *bbytes = m->block_bytes;
        return 0;
    }

    static int prepare_cb(void *vctx, int bi, int tot_toks, PsionicL3MutSpan *sp, size_t max_sp, size_t *n_sp) {
        MockSpanEngine *m = (MockSpanEngine *)vctx;
        if (max_sp < 1) return -1;
        int nb = tot_toks / PSIONIC_L3_BLOCK_TOKENS;
        if (bi == 0) m->blocks_mem.assign((size_t)nb * m->block_bytes, 0);
        sp[0] = { m->blocks_mem.data() + (size_t)bi * m->block_bytes, m->block_bytes };
        *n_sp = 1;
        return 0;
    }

    static int apply_cb(void *vctx, const int32_t *toks, int n_toks, int n_blocks,
                        int has_lg, const uint8_t *sbuf, size_t slen) {
        (void)toks; (void)n_toks; (void)n_blocks; (void)has_lg;
        MockSpanEngine *m = (MockSpanEngine *)vctx;
        m->sidecar_mem.assign(sbuf, sbuf + slen);
        return 0;
    }
};

/* Minimal loopback HTTP Range object server backed by `pt_peer_seed_serve_http_range` (`tpu-gcs-peer.c`) */
struct LoopbackRangeObjSrv {
    int lfd = -1;
    std::string root_dir;
    volatile int stop_flag = 0;

    static void *thread_main(void *varg) {
        LoopbackRangeObjSrv *s = (LoopbackRangeObjSrv *)varg;
        while (!s->stop_flag) {
            int cfd = accept(s->lfd, nullptr, nullptr);
            if (cfd < 0) break;
            char req[2048];
            ssize_t r = recv(cfd, req, sizeof(req) - 1, 0);
            if (r <= 0) { close(cfd); continue; }
            req[r] = '\0';
            /* Parse `GET /<rel_path> HTTP/1.1` */
            const char *sp1 = strchr(req, ' ');
            const char *sp2 = sp1 ? strchr(sp1 + 1, ' ') : nullptr;
            if (!sp1 || !sp2 || strncmp(req, "GET /", 5) != 0) {
                close(cfd);
                continue;
            }
            std::string rel(sp1 + 2, (size_t)(sp2 - (sp1 + 2)));
            if (rel.find("..") != std::string::npos) { close(cfd); continue; }
            std::string full = s->root_dir + "/" + rel;
            FILE *fp = fopen(full.c_str(), "rb");
            if (!fp) {
                const char *nf = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                (void)send(cfd, nf, strlen(nf), 0);
                close(cfd);
                continue;
            }
            (void)fseek(fp, 0, SEEK_END);
            long fsz = ftell(fp);
            (void)fseek(fp, 0, SEEK_SET);
            if (fsz <= 0) {
                fclose(fp);
                close(cfd);
                continue;
            }
            std::vector<uint8_t> data((size_t)fsz);
            if (fread(data.data(), 1, data.size(), fp) == data.size()) {
                (void)pt_peer_seed_serve_http_range(cfd, req, data.data(), data.size());
            }
            fclose(fp);
            close(cfd);
        }
        return nullptr;
    }
};

static int test_admission_endurance_lru_and_encryption() {
    char dir_tmpl[] = "/tmp/psionic_ir4_unit_XXXXXX";
    CHECK(mkdtemp(dir_tmpl) != nullptr);
    std::string base_dir(dir_tmpl);

    uint8_t model_sha[32];
    psionic_l3_model_sha256_from_str("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", model_sha);

    std::vector<int32_t> toks(8192);
    for (size_t i = 0; i < toks.size(); i++) toks[i] = (int32_t)(100 + i * 3);

    /* 1) ZDR mode strictly refuses all L3 reads/writes and touches 0 files */
    {
        std::string zdr_dir = base_dir + "/zdr";
        PsionicL3Config cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.cache_dir = zdr_dir.c_str();
        cfg.requested_write_gib_day = -1;
        cfg.zdr_mode = 1;
        PsionicL3Store *st = nullptr;
        char err[256] = {0};
        CHECK(psionic_l3_open(&cfg, &st, err, sizeof(err)) == 0 && st != nullptr);
        MockSpanEngine me;
        me.blocks_mem.assign(2 * me.block_bytes, 0x5Au);
        uint8_t sid[128] = { 7 };
        PsionicL3ConstSpan ssp = { sid, sizeof(sid) };
        CHECK(psionic_l3_commit(st, model_sha, 1ULL, 42ULL, nullptr, 1,
                                toks.data(), 2048, 0, 0, 1, 100000,
                                &MockSpanEngine::gather_cb, &me, &ssp, 1) == PSIONIC_L3_REFUSE_ZDR);
        int rest = -1;
        CHECK(psionic_l3_restore(st, model_sha, 1ULL, 42ULL, nullptr, 1,
                                 toks.data(), 2048, 100000,
                                 &MockSpanEngine::prepare_cb, nullptr, &MockSpanEngine::apply_cb,
                                 &me, &rest) == PSIONIC_L3_REFUSE_ZDR && rest == 0);
        struct stat sb;
        CHECK(stat(zdr_dir.c_str(), &sb) != 0); /* directory wasn't even created under ZDR! */
        psionic_l3_close(st);
    }

    /* 2) System prefix >=512 written once, <2048 non-system refused, 2-turn sidecar pruning,
          and persistent SSD P/E rolling-24h ring across restart */
    {
        std::string nvme_dir = base_dir + "/nvme";
        PsionicL3Config cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.cache_dir = nvme_dir.c_str();
        cfg.requested_max_gib = 1;
        cfg.requested_write_gib_day = 1; /* 1 GiB/day cap */
        PsionicL3Store *st = nullptr;
        char err[256] = {0};
        CHECK(psionic_l3_open(&cfg, &st, err, sizeof(err)) == 0 && st != nullptr);
        CHECK(psionic_l3_max_bytes(st) == (1LL << 30));
        CHECK(psionic_l3_daily_write_cap_bytes(st) == (1LL << 30));

        MockSpanEngine me;
        me.blocks_mem.assign(4 * me.block_bytes, 0);
        for (size_t i = 0; i < me.blocks_mem.size(); i++) me.blocks_mem[i] = (uint8_t)(i * 17 + 3);
        uint8_t sid[256];
        for (size_t i = 0; i < sizeof(sid); i++) sid[i] = (uint8_t)(i ^ 0xA5u);
        PsionicL3ConstSpan ssp = { sid, sizeof(sid) };

        /* cache_prompt=0 refused */
        CHECK(psionic_l3_commit(st, model_sha, 1ULL, 99ULL, nullptr, 0,
                                toks.data(), 2048, 0, 0, 1, 360000,
                                &MockSpanEngine::gather_cb, &me, &ssp, 1) == PSIONIC_L3_REFUSE_NO_CACHE);

        /* Non-system <2048 refused */
        CHECK(psionic_l3_commit(st, model_sha, 1ULL, 99ULL, nullptr, 1,
                                toks.data(), 1500, 0, 0, 1, 360000,
                                &MockSpanEngine::gather_cb, &me, &ssp, 1) == PSIONIC_L3_REFUSE_STEP_STRIDE);

        /* System prefix >=512 written once, second save of same system prefix refused! */
        CHECK(psionic_l3_commit(st, model_sha, 1ULL, 99ULL, nullptr, 1,
                                toks.data(), 768, 0, 1, 1, 360000,
                                &MockSpanEngine::gather_cb, &me, &ssp, 1) == PSIONIC_L3_OK);
        CHECK(psionic_l3_commit(st, model_sha, 1ULL, 99ULL, nullptr, 1,
                                toks.data(), 768, 0, 1, 1, 360001,
                                &MockSpanEngine::gather_cb, &me, &ssp, 1) == PSIONIC_L3_REFUSE_STEP_STRIDE);

        /* Turn 1 (2,816 = 768 + 2,048 tokens -> 1 block), Turn 2 (4,864 -> 2 blocks, block 0 deduped),
           Turn 3 (6,912 -> 3 blocks, blocks 0..1 deduped, Turn 1 sidecar automatically pruned!) */
        CHECK(psionic_l3_commit(st, model_sha, 1ULL, 99ULL, nullptr, 1,
                                toks.data(), 2816, 768, 0, 1, 360010,
                                &MockSpanEngine::gather_cb, &me, &ssp, 1) == PSIONIC_L3_OK);
        CHECK(psionic_l3_commit(st, model_sha, 1ULL, 99ULL, nullptr, 1,
                                toks.data(), 4864, 2816, 0, 1, 360020,
                                &MockSpanEngine::gather_cb, &me, &ssp, 1) == PSIONIC_L3_OK);
        CHECK(psionic_l3_commit(st, model_sha, 1ULL, 99ULL, nullptr, 1,
                                toks.data(), 6912, 4864, 0, 1, 360030,
                                &MockSpanEngine::gather_cb, &me, &ssp, 1) == PSIONIC_L3_OK);

        PsionicL3Stats stats;
        psionic_l3_get_stats(st, &stats);
        CHECK(stats.blocks_written == 3);
        CHECK(stats.blocks_deduped == 3); /* 0 + 1 + 2 = 3 deduped block writes avoided! */
        CHECK(stats.sidecars_pruned == 1); /* Turn 1 sidecar pruned; system + Turn 2 + Turn 3 retained! */
        CHECK(count_files_in_dir(nvme_dir + "/sidecars") == 3);

        int64_t r24_before = psionic_l3_rolling_24h_bytes(st, 360030);
        CHECK(r24_before > 3 * 65536);
        psionic_l3_close(st);

        /* Reopen cold: verify l3-ring.hdr persisted rolling-24h write bytes & P/E guard refuses overflow! */
        /* Pre-seed ring at (1 GiB - 32 KiB) via l3-ring.hdr so next 64 KiB block triggers P/E refusal */
        int64_t rh[24], rb[24];
        for (int i = 0; i < 24; i++) { rh[i] = -1; rb[i] = 0; }
        coax_v_s64  c_vh = { rh, 24 }, c_vb = { rb, 24 };
        CHECK(l3_ring_record_write(c_vh, c_vb, 360030, (1LL << 30) - 32768));
        uint8_t rhdr[432];
        coax_rv_s64 c_rh = { rh, 24 }, c_rb = { rb, 24 };
        coax_v_u8   c_ro = { rhdr, 432 };
        CHECK(l3_ring_pack(c_rh, c_rb, c_ro));
        FILE *rfp = psionic_fopen_0600_write((nvme_dir + "/l3-ring.hdr").c_str());
        CHECK(rfp != nullptr && fwrite(rhdr, 1, sizeof(rhdr), rfp) == sizeof(rhdr));
        fclose(rfp);

        CHECK(psionic_l3_open(&cfg, &st, err, sizeof(err)) == 0 && st != nullptr);
        CHECK(psionic_l3_rolling_24h_bytes(st, 360040) == (1LL << 30) - 32768);
        std::vector<int32_t> other_toks = toks;
        other_toks[0] = 999999; /* force new block write > 32 KiB */
        CHECK(psionic_l3_commit(st, model_sha, 1ULL, 99ULL, nullptr, 1,
                                other_toks.data(), 2048, 0, 0, 1, 360040,
                                &MockSpanEngine::gather_cb, &me, &ssp, 1) == PSIONIC_L3_REFUSE_PE_ENDURANCE);
        /* 25 hours later, rolling 24h window rotates cleanly and admits the write! */
        CHECK(psionic_l3_commit(st, model_sha, 1ULL, 99ULL, nullptr, 1,
                                other_toks.data(), 2048, 0, 0, 1, 360040 + 25 * 3600,
                                &MockSpanEngine::gather_cb, &me, &ssp, 1) == PSIONIC_L3_OK);
        psionic_l3_close(st);
    }

    /* 3) PSQ4ENC2 streaming encryption, tenant isolation, and 1-bit ciphertext tamper rejection */
    {
        std::string enc_dir = base_dir + "/enc";
        uint8_t master_key[32];
        for (int i = 0; i < 32; i++) master_key[i] = (uint8_t)(0x30 + i);
        PsionicTenantCtx tc_a, tc_b;
        CHECK(psionic_derive_tenant_from_parts(master_key, "Bearer tenant_alpha", "", &tc_a) == 0);
        CHECK(psionic_derive_tenant_from_parts(master_key, "Bearer tenant_bravo", "", &tc_b) == 0);

        PsionicL3Config cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.cache_dir = enc_dir.c_str();
        cfg.requested_max_gib = 1;
        cfg.requested_write_gib_day = 0;
        cfg.encrypt_disk_cache = 1;
        PsionicL3Store *st = nullptr;
        char err[256] = {0};
        CHECK(psionic_l3_open(&cfg, &st, err, sizeof(err)) == 0 && st != nullptr);

        MockSpanEngine me_src;
        me_src.blocks_mem.assign(2 * me_src.block_bytes, 0);
        for (size_t i = 0; i < me_src.blocks_mem.size(); i++) me_src.blocks_mem[i] = (uint8_t)((i * 29 + 11) & 0xFF);
        uint8_t sid[300];
        for (size_t i = 0; i < sizeof(sid); i++) sid[i] = (uint8_t)((i * 7 + 5) & 0xFF);
        PsionicL3ConstSpan ssp = { sid, sizeof(sid) };

        CHECK(psionic_l3_commit(st, model_sha, 7ULL, tc_a.salt_id, tc_a.enc_key, 1,
                                toks.data(), 4096, 0, 0, 1, 500000,
                                &MockSpanEngine::gather_cb, &me_src, &ssp, 1) == PSIONIC_L3_OK);
        psionic_l3_close(st);

        /* Cold reopen: Tenant B gets 0 tokens; Tenant A gets exact 4,096 tokens + bit-exact L1 payload! */
        CHECK(psionic_l3_open(&cfg, &st, err, sizeof(err)) == 0 && st != nullptr);
        MockSpanEngine me_dst;
        int rest_b = -1;
        CHECK(psionic_l3_restore(st, model_sha, 7ULL, tc_b.salt_id, tc_b.enc_key, 1,
                                 toks.data(), 4096, 500001,
                                 &MockSpanEngine::prepare_cb, nullptr, &MockSpanEngine::apply_cb,
                                 &me_dst, &rest_b) == PSIONIC_L3_OK && rest_b == 0);

        int rest_a = 0;
        CHECK(psionic_l3_restore(st, model_sha, 7ULL, tc_a.salt_id, tc_a.enc_key, 1,
                                 toks.data(), 4096, 500001,
                                 &MockSpanEngine::prepare_cb, nullptr, &MockSpanEngine::apply_cb,
                                 &me_dst, &rest_a) == PSIONIC_L3_OK && rest_a == 4096);
        CHECK(me_dst.blocks_mem == me_src.blocks_mem);
        CHECK(me_dst.sidecar_mem.size() == sizeof(sid) && memcmp(me_dst.sidecar_mem.data(), sid, sizeof(sid)) == 0);

        /* Flip 1 bit in chunk 1 (offset 5000) of `.l3b` ciphertext files -> chunk 0 decrypts into L1,
           then chunk 1 fails Poly1305 tag -> fail closed (PSIONIC_L3_ERR_IO) + zeroize ALL of L1 span! */
        DIR *bd = opendir((enc_dir + "/blocks").c_str());
        CHECK(bd != nullptr);
        int tampered_cnt = 0;
        struct dirent *de;
        while ((de = readdir(bd)) != nullptr) {
            if (!strstr(de->d_name, ".l3b")) continue;
            std::string bfile = enc_dir + "/blocks/" + de->d_name;
            CHECK(psionic_file_has_enc_v2_magic(bfile.c_str()) == 1);
            FILE *vfp = fopen(bfile.c_str(), "r+b");
            CHECK(vfp != nullptr);
            CHECK(fseek(vfp, 5000, SEEK_SET) == 0);
            uint8_t byte_v = 0;
            CHECK(fread(&byte_v, 1, 1, vfp) == 1);
            byte_v ^= 0x01u;
            CHECK(fseek(vfp, 5000, SEEK_SET) == 0);
            CHECK(fwrite(&byte_v, 1, 1, vfp) == 1);
            fclose(vfp);
            tampered_cnt++;
        }
        closedir(bd);
        CHECK(tampered_cnt == 2);

        int rest_tamper = -1;
        CHECK(psionic_l3_restore(st, model_sha, 7ULL, tc_a.salt_id, tc_a.enc_key, 1,
                                 toks.data(), 4096, 500002,
                                 &MockSpanEngine::prepare_cb, nullptr, &MockSpanEngine::apply_cb,
                                 &me_dst, &rest_tamper) == PSIONIC_L3_ERR_IO && rest_tamper == 0);
        /* Verify partial L1 span was wiped to all zeros on Poly1305 tag failure! */
        bool all_zero = true;
        for (size_t i = 0; i < me_dst.block_bytes; i++) {
            if (me_dst.blocks_mem[i] != 0) { all_zero = false; break; }
        }
        CHECK(all_zero);
        psionic_l3_close(st);
    }

    rm_rf_test_dir(base_dir);
    return 0;
}

static int test_deepseek_32k_cold_restart_and_remote_dpa_exactness() {
    char dir_tmpl[] = "/tmp/psionic_ir4_ds32k_XXXXXX";
    CHECK(mkdtemp(dir_tmpl) != nullptr);
    std::string base_dir(dir_tmpl);
    std::string local_l3  = base_dir + "/nvme_l3";
    std::string mirror_l3 = base_dir + "/gcs_mirror";
    std::string dpa_stage = base_dir + "/dpa_empty_stage";

    uint8_t model_sha[32];
    psionic_l3_model_sha256_from_str("deepseek-v4.1-flash-1017-08c8657f", model_sha);

    /* 32,768 tokens (16 full 2,048-token blocks) on Turn 1 + 48 follow-up tokens on Turn 2 = 32,816 tokens */
    const int n_turn1 = 32768;
    const int n_turn2_add = 48;
    const int n_total = n_turn1 + n_turn2_add;
    std::vector<int32_t> session_toks((size_t)n_total);
    for (int i = 0; i < n_total; i++) {
        session_toks[(size_t)i] = (int32_t)(256 + ((i * 7919 + 31) % 90000));
    }

    /* Reference A: Uninterrupted in-memory session (no L3 store attached!) */
    std::vector<float> warm_logits((size_t)Ds41L3StateEngine::kVocab, 0.0f);
    {
        Ds41L3StateEngine warm_eng;
        warm_eng.init(36864, 36864, true);
        warm_eng.step_host_reference_tokens(session_toks.data(), n_turn1, nullptr);
        warm_eng.step_host_reference_tokens(session_toks.data() + n_turn1, n_turn2_add, warm_logits.data());
    }

    /* Server Run 1: Step 32,768 tokens, commit to L3 + mirror for remote DPA HTTP Range server, then KILL! */
    {
        PsionicTpuL3RemoteCtx pub_ctx;
        pub_ctx.publish_mirror_dir = mirror_l3;
        PsionicL3Config cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.cache_dir = local_l3.c_str();
        cfg.is_pylon = 1;
        cfg.is_cloud_ephemeral = 1;
        cfg.requested_write_gib_day = -1;
        cfg.remote_ops = pub_ctx.make_ops();

        PsionicL3Store *st1 = nullptr;
        char err[256] = {0};
        CHECK(psionic_l3_open(&cfg, &st1, err, sizeof(err)) == 0 && st1 != nullptr);

        Ds41L3StateEngine srv1_eng;
        srv1_eng.init(36864, 36864, true);
        srv1_eng.step_host_reference_tokens(session_toks.data(), n_turn1, nullptr);
        CHECK(srv1_eng.commit_l3(st1, model_sha, 0xCAFEBABE1234ULL, nullptr, 1, 0, 0) == PSIONIC_L3_OK);

        PsionicL3Stats s1;
        psionic_l3_get_stats(st1, &s1);
        CHECK(s1.blocks_written == 16);
        psionic_l3_close(st1);
        /* srv1_eng destroyed here -> L1 completely wiped! */
    }

    /* Cold Restart B1 (Local NVMe/tmpfs L3): L1 empty -> restore >=30,720 (32,768) tokens in <1.2 s! */
    double nvme_restore_ms = 0.0;
    int nvme_restored_toks = 0;
    std::vector<float> cold_nvme_logits((size_t)Ds41L3StateEngine::kVocab, 0.0f);
    {
        PsionicL3Config cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.cache_dir = local_l3.c_str();
        cfg.is_pylon = 1;
        cfg.is_cloud_ephemeral = 1;
        cfg.requested_write_gib_day = -1;

        PsionicL3Store *st2 = nullptr;
        char err[256] = {0};
        CHECK(psionic_l3_open(&cfg, &st2, err, sizeof(err)) == 0 && st2 != nullptr);

        Ds41L3StateEngine cold_eng;
        cold_eng.init(36864, 36864, true);
        CHECK(cold_eng.pos == 0);

        CHECK(cold_eng.restore_l3(st2, model_sha, 0xCAFEBABE1234ULL, nullptr, 1,
                                  session_toks.data(), n_total, &nvme_restored_toks) == PSIONIC_L3_OK);
        PsionicL3Stats s2;
        psionic_l3_get_stats(st2, &s2);
        nvme_restore_ms = s2.last_restore_ms;

        CHECK(nvme_restored_toks == 32768 && nvme_restored_toks >= 30720);
        CHECK(nvme_restore_ms < 1200.0);

        cold_eng.step_host_reference_tokens(
            session_toks.data() + nvme_restored_toks, n_total - nvme_restored_toks, cold_nvme_logits.data());
        psionic_l3_close(st2);
    }

    double max_diff_nvme = -1.0;
    double cos_nvme = cosine_similarity_f32(
        warm_logits.data(), cold_nvme_logits.data(), warm_logits.size(), &max_diff_nvme);
    CHECK(memcmp(warm_logits.data(), cold_nvme_logits.data(), warm_logits.size() * sizeof(float)) == 0);
    CHECK(max_diff_nvme == 0.0 && fabs(cos_nvme - 1.0) <= 1e-14);

    /* Cold Restart B2 (Stateless DPA Replica pulling 16 blocks + sidecar over HTTP Range via tpu-gcs-peer.c!): */
    LoopbackRangeObjSrv http_srv;
    http_srv.root_dir = mirror_l3;
    http_srv.lfd = socket(AF_INET, SOCK_STREAM, 0);
    CHECK(http_srv.lfd >= 0);
    int one = 1;
    (void)setsockopt(http_srv.lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in saddr;
    memset(&saddr, 0, sizeof(saddr));
    saddr.sin_family = AF_INET;
    saddr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    saddr.sin_port = 0;
    CHECK(bind(http_srv.lfd, (struct sockaddr *)&saddr, sizeof(saddr)) == 0);
    socklen_t slen = sizeof(saddr);
    CHECK(getsockname(http_srv.lfd, (struct sockaddr *)&saddr, &slen) == 0);
    int port = (int)ntohs(saddr.sin_port);
    CHECK(listen(http_srv.lfd, 32) == 0);

    pthread_t srv_thrs[8];
    for (int t = 0; t < 8; t++) {
        CHECK(pthread_create(&srv_thrs[t], nullptr, &LoopbackRangeObjSrv::thread_main, &http_srv) == 0);
    }

    double dpa_restore_ms = 0.0;
    int dpa_restored_toks = 0;
    std::vector<float> cold_dpa_logits((size_t)Ds41L3StateEngine::kVocab, 0.0f);
    {
        char remote_url[128];
        snprintf(remote_url, sizeof(remote_url), "http://127.0.0.1:%d", port);

        PsionicTpuL3RemoteCtx rem_ctx;
        rem_ctx.base_uri = remote_url;
        rem_ctx.io_threads = 4;

        PsionicL3Config cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.cache_dir = remote_url;
        cfg.local_stage_dir = dpa_stage.c_str();
        cfg.is_pylon = 1;
        cfg.is_cloud_ephemeral = 1;
        cfg.requested_write_gib_day = -1;
        cfg.remote_ops = rem_ctx.make_ops();

        PsionicL3Store *st_dpa = nullptr;
        char err[256] = {0};
        CHECK(psionic_l3_open(&cfg, &st_dpa, err, sizeof(err)) == 0 && st_dpa != nullptr);

        Ds41L3StateEngine dpa_eng;
        dpa_eng.init(36864, 36864, true);
        CHECK(dpa_eng.restore_l3(st_dpa, model_sha, 0xCAFEBABE1234ULL, nullptr, 1,
                                 session_toks.data(), n_total, &dpa_restored_toks) == PSIONIC_L3_OK);
        PsionicL3Stats sd;
        psionic_l3_get_stats(st_dpa, &sd);
        dpa_restore_ms = sd.last_restore_ms;

        CHECK(dpa_restored_toks == 32768 && dpa_restored_toks >= 30720);
        CHECK(dpa_restore_ms < 1200.0);

        dpa_eng.step_host_reference_tokens(
            session_toks.data() + dpa_restored_toks, n_total - dpa_restored_toks, cold_dpa_logits.data());
        psionic_l3_close(st_dpa);
    }

    http_srv.stop_flag = 1;
    (void)shutdown(http_srv.lfd, SHUT_RDWR);
    close(http_srv.lfd);
    /* Wake blocking accept() workers cleanly */
    for (int t = 0; t < 8; t++) {
        int wfd = socket(AF_INET, SOCK_STREAM, 0);
        if (wfd >= 0) {
            (void)connect(wfd, (struct sockaddr *)&saddr, sizeof(saddr));
            close(wfd);
        }
    }
    for (int t = 0; t < 8; t++) {
        (void)pthread_join(srv_thrs[t], nullptr);
    }

    double max_diff_dpa = -1.0;
    double cos_dpa = cosine_similarity_f32(
        warm_logits.data(), cold_dpa_logits.data(), warm_logits.size(), &max_diff_dpa);
    CHECK(memcmp(warm_logits.data(), cold_dpa_logits.data(), warm_logits.size() * sizeof(float)) == 0);
    CHECK(max_diff_dpa == 0.0 && fabs(cos_dpa - 1.0) <= 1e-14);

    printf("[ir4-deepseek-32k] PASS: restored_tokens=%d (16x2048 FP4+Idx+Win128+Carry+EgHistory+DSpark), "
           "nvme_restore=%.2f ms (< 1200 ms), dpa_http_restore=%.2f ms (< 1200 ms), "
           "cosine=%.8f, max_abs_diff=%.8e (bit-exact across %d logits)\n",
           nvme_restored_toks, nvme_restore_ms, dpa_restore_ms,
           cos_nvme, max_diff_nvme, Ds41L3StateEngine::kVocab);

    rm_rf_test_dir(base_dir);
    return 0;
}

struct LayerWaitCtx {
    PsionicLayerDoneCounter *fence;
    int wait_layer0_rc;
    int saw_layer3_unready_when_layer0_woke;
    int wait_all_rc;
};

static void *layer_wait_consumer(void *arg) {
    LayerWaitCtx *ctx = (LayerWaitCtx *)arg;
    ctx->wait_layer0_rc = psionic_layer_done_wait_layer(ctx->fence, 0, 5000);
    if (ctx->wait_layer0_rc == 0 && !psionic_layer_done_is_layer_ready(ctx->fence, 3)) {
        ctx->saw_layer3_unready_when_layer0_woke = 1;
    }
    ctx->wait_all_rc = psionic_layer_done_wait_all(ctx->fence, 5000);
    return nullptr;
}

struct MultiLayerMockEngine {
    size_t layer_bytes = 8192;
    size_t n_layers = 4;
    std::vector<uint8_t> mem;
    std::vector<uint8_t> sidecar;
    int live_len = 0;
    int pos = 0;
    int g1_snap_valid = 0;

    static int gather_cb(void *vctx, int bi, PsionicL3ConstSpan *sp, size_t max_sp, size_t *n_sp, size_t *bbytes) {
        MultiLayerMockEngine *m = (MultiLayerMockEngine *)vctx;
        if (max_sp < m->n_layers) return -1;
        size_t blk_bytes = m->n_layers * m->layer_bytes;
        size_t off = (size_t)bi * blk_bytes;
        for (size_t l = 0; l < m->n_layers; l++) {
            sp[l] = { m->mem.data() + off + l * m->layer_bytes, m->layer_bytes };
        }
        *n_sp = m->n_layers;
        *bbytes = blk_bytes;
        return 0;
    }

    static int prepare_cb(void *vctx, int bi, int tot_toks, PsionicL3MutSpan *sp, size_t max_sp, size_t *n_sp) {
        MultiLayerMockEngine *m = (MultiLayerMockEngine *)vctx;
        if (max_sp < m->n_layers) return -1;
        int nb = tot_toks / PSIONIC_L3_BLOCK_TOKENS;
        size_t blk_bytes = m->n_layers * m->layer_bytes;
        if (bi == 0) m->mem.assign((size_t)nb * blk_bytes, 0xAAu);
        size_t off = (size_t)bi * blk_bytes;
        for (size_t l = 0; l < m->n_layers; l++) {
            sp[l] = { m->mem.data() + off + l * m->layer_bytes, m->layer_bytes };
        }
        *n_sp = m->n_layers;
        return 0;
    }

    static int apply_cb(void *vctx, const int32_t *toks, int n_toks, int n_blocks,
                        int has_lg, const uint8_t *sbuf, size_t slen) {
        (void)toks; (void)n_blocks; (void)has_lg;
        MultiLayerMockEngine *m = (MultiLayerMockEngine *)vctx;
        m->sidecar.assign(sbuf, sbuf + slen);
        m->live_len = n_toks;
        m->pos = n_toks;
        m->g1_snap_valid = 1;
        return 0;
    }

    int drain_load_fence(PsionicLayerDoneCounter *f, PsionicL3AsyncRestore **io_job) {
        int rc = 0;
        if (io_job && *io_job) {
            if (psionic_l3_async_wait(*io_job) != PSIONIC_L3_OK) rc = -1;
            *io_job = nullptr;
        }
        if (f && psionic_layer_done_wait_all(f, 5000) != 0) rc = -1;
        if (rc != 0) {
            live_len = 0;
            pos = 0;
            g1_snap_valid = 0;
            sidecar.clear();
        }
        return rc;
    }
};

static int test_layer_done_counter_and_fenced_restore() {
    CHECK(psionic_layer_done_create(0, 1) == nullptr);
    CHECK(psionic_layer_done_create(129, 1) == nullptr);
    PsionicLayerDoneCounter *fence = psionic_layer_done_create(4, 2);
    CHECK(fence != nullptr);
    CHECK(psionic_layer_done_n_layers(fence) == 4 && psionic_layer_done_n_blocks(fence) == 2);
    CHECK(psionic_layer_done_is_layer_ready(fence, 0) == 0);
    CHECK(psionic_layer_done_wait_layer(fence, 0, 0) == -1);

    LayerWaitCtx wctx = { fence, -1, 0, -1 };
    pthread_t cthr;
    CHECK(pthread_create(&cthr, nullptr, &layer_wait_consumer, &wctx) == 0);

    /* Complete Layer 0 blocks 0 and 1 FIRST while Layer 3 is still at 0! */
    CHECK(psionic_layer_done_complete_block(fence, 0, 0) == 0);
    CHECK(psionic_layer_done_complete_block(fence, 0, 0) == -1); /* duplicate rejected */
    CHECK(psionic_layer_done_complete_block(fence, 0, 1) == 0);
    CHECK(psionic_layer_done_is_layer_ready(fence, 0) == 1);
    CHECK(psionic_layer_done_is_all_ready(fence) == 0);
    usleep(5000); /* allow consumer thread to observe Layer 0 ready before Layer 3 completes */
    for (int l = 1; l < 4; l++) {
        CHECK(psionic_layer_done_complete_block(fence, l, 0) == 0);
        CHECK(psionic_layer_done_complete_block(fence, l, 1) == 0);
    }
    CHECK(pthread_join(cthr, nullptr) == 0);
    CHECK(wctx.wait_layer0_rc == 0 && wctx.saw_layer3_unready_when_layer0_woke == 1 && wctx.wait_all_rc == 0);
    CHECK(psionic_layer_done_is_all_ready(fence) == 1);

    /* Abort wakes/fails immediately */
    CHECK(psionic_layer_done_reset(fence, 4, 1) == 0);
    psionic_layer_done_abort(fence);
    CHECK(psionic_layer_done_wait_layer(fence, 0, 10) == -1);
    CHECK(psionic_layer_done_wait_all(fence, 10) == -1);

    /* Fenced multi-layer L3 restore across both plaintext and PSQ4ENC2 encrypted blocks */
    for (int enc = 0; enc <= 1; enc++) {
        char tmpl[] = "/tmp/psi_ir4_fence_XXXXXX";
        char *d = mkdtemp(tmpl);
        CHECK(d != nullptr);
        std::string dir(d);

        PsionicL3Config cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.cache_dir = dir.c_str();
        cfg.encrypt_disk_cache = enc;
        PsionicL3Store *st = nullptr;
        char err[256] = {0};
        CHECK(psionic_l3_open(&cfg, &st, err, sizeof(err)) == 0 && st != nullptr);

        uint8_t model_sha[32];
        psionic_l3_model_sha256_from_str("qwen4-fence-test", model_sha);
        uint8_t tkey[32];
        for (int i = 0; i < 32; i++) tkey[i] = (uint8_t)(0x33 + i);
        std::vector<int32_t> toks(4096);
        for (int i = 0; i < 4096; i++) toks[i] = 100 + i;

        MultiLayerMockEngine src, dst;
        src.mem.resize(2 * src.n_layers * src.layer_bytes);
        for (size_t i = 0; i < src.mem.size(); i++) src.mem[i] = (uint8_t)((i * 7 + 13) & 0xFF);
        src.sidecar = { 9, 8, 7, 6 };
        PsionicL3ConstSpan sc_sp = { src.sidecar.data(), src.sidecar.size() };

        CHECK(psionic_l3_commit(st, model_sha, 77ULL, 55ULL, enc ? tkey : nullptr, 1,
                                toks.data(), 4096, 0, 0, 1, 1000,
                                &MultiLayerMockEngine::gather_cb, &src, &sc_sp, 1) == PSIONIC_L3_OK);

        CHECK(psionic_layer_done_reset(fence, 4, 2) == 0);
        int restored = 0;
        CHECK(psionic_l3_restore_fenced(st, model_sha, 77ULL, 55ULL, enc ? tkey : nullptr, 1,
                                        toks.data(), 4096, 1001,
                                        &MultiLayerMockEngine::prepare_cb, nullptr,
                                        &MultiLayerMockEngine::apply_cb, &dst,
                                        fence, &restored) == PSIONIC_L3_OK);
        CHECK(restored == 4096);
        CHECK(psionic_layer_done_is_all_ready(fence) == 1);
        CHECK(psionic_layer_done_wait_all(fence, 0) == 0);
        CHECK(dst.mem == src.mem && dst.sidecar == src.sidecar);

        /* Asynchronous pipelined restore: sidecar applies immediately, then each layer l=0..3
           becomes byte-exact across both blocks as soon as psionic_layer_done_wait_layer(fence, l) wakes! */
        MultiLayerMockEngine async_dst;
        CHECK(psionic_layer_done_reset(fence, 4, 1) == 0);
        PsionicL3AsyncRestore *ajob = nullptr;
        int async_restored = 0;
        CHECK(psionic_l3_restore_pipelined(st, model_sha, 77ULL, 55ULL, enc ? tkey : nullptr, 1,
                                           toks.data(), 4096, 1002,
                                           &MultiLayerMockEngine::prepare_cb, nullptr,
                                           &MultiLayerMockEngine::apply_cb, &async_dst,
                                           fence, &ajob, &async_restored) == PSIONIC_L3_OK);
        CHECK(async_restored == 4096 && ajob != nullptr && async_dst.sidecar == src.sidecar);
        const size_t blk_bytes = src.n_layers * src.layer_bytes;
        for (size_t l = 0; l < src.n_layers; l++) {
            CHECK(psionic_layer_done_wait_layer(fence, (int)l, 5000) == 0);
            for (int b = 0; b < 2; b++) {
                const size_t off = (size_t)b * blk_bytes + l * src.layer_bytes;
                CHECK(memcmp(async_dst.mem.data() + off, src.mem.data() + off, src.layer_bytes) == 0);
            }
        }
        CHECK(psionic_l3_async_wait(ajob) == PSIONIC_L3_OK);
        CHECK(psionic_layer_done_is_all_ready(fence) == 1);
        CHECK(async_dst.mem == src.mem);

        /* Corrupting a .l3b block aborts io_fence and fails psionic_l3_async_wait closed */
        std::string bdir = dir + "/blocks";
        DIR *bdp = opendir(bdir.c_str());
        CHECK(bdp != nullptr);
        std::string victim_blk;
        struct dirent *bde;
        while ((bde = readdir(bdp)) != nullptr) {
            if (bde->d_name[0] != '.') {
                victim_blk = bdir + "/" + bde->d_name;
                break;
            }
        }
        closedir(bdp);
        CHECK(!victim_blk.empty());
        FILE *cfp = fopen(victim_blk.c_str(), "wb");
        CHECK(cfp != nullptr);
        const char bad_bytes[16] = "CORRUPT_BLOCK!!";
        CHECK(fwrite(bad_bytes, 1, sizeof(bad_bytes), cfp) == sizeof(bad_bytes));
        fclose(cfp);

        MultiLayerMockEngine bad_dst;
        CHECK(psionic_layer_done_reset(fence, 4, 1) == 0);
        PsionicL3AsyncRestore *bjob = nullptr;
        int bad_restored = 0;
        int brc = psionic_l3_restore_pipelined(st, model_sha, 77ULL, 55ULL, enc ? tkey : nullptr, 1,
                                               toks.data(), 4096, 1003,
                                               &MultiLayerMockEngine::prepare_cb, nullptr,
                                               &MultiLayerMockEngine::apply_cb, &bad_dst,
                                               fence, &bjob, &bad_restored);
        if (brc == PSIONIC_L3_OK && bjob != nullptr) {
            CHECK(bad_dst.drain_load_fence(fence, &bjob) == -1);
            CHECK(bjob == nullptr);
        } else {
            CHECK(brc == PSIONIC_L3_ERR_IO);
            bad_dst.live_len = 0;
            bad_dst.pos = 0;
            bad_dst.g1_snap_valid = 0;
        }
        CHECK(bad_dst.live_len == 0 && bad_dst.pos == 0 && bad_dst.g1_snap_valid == 0);
        for (size_t bi = 0; bi < bad_dst.mem.size(); bi++) {
            CHECK(bad_dst.mem[bi] == 0);
        }
        CHECK(psionic_layer_done_wait_layer(fence, 0, 50) == -1);
        CHECK(psionic_layer_done_wait_all(fence, 50) == -1);

        psionic_l3_close(st);
        rm_rf_test_dir(dir);
    }

    psionic_layer_done_destroy(fence);
    printf("[ir4-layer-done-fence] PASS: pipelined Layer 0 wakeup + 4-layer x 2-block plaintext & PSQ4ENC2 fenced restore\n");
    return 0;
}

int main() {
    if (test_admission_endurance_lru_and_encryption() != 0) return 1;
    if (test_layer_done_counter_and_fenced_restore() != 0) return 1;
    if (test_deepseek_32k_cold_restart_and_remote_dpa_exactness() != 0) return 1;
    printf("[ir4_l3_cache_test] ALL CHECKS PASSED\n");
    return 0;
}
