/* Firm reason: 5 (C++14 unit test suite for IE-19 Cloud TPU batch-adaptive blk.40 MTP
   and zero-model N-gram / XML <tool_call> speculative decoding in qwen4-tpu-serve.cc:
   verifies #authority policy C-ABI bindings, O(1) 4-gram/3-gram drafter, XML <tool_call>
   scaffolding planner, greedy & stochastic speculative rejection sampling, --spec-* CLI
   flags, and Prometheus psionic_spec_accept_rate / psionic_spec_rounds_total metrics). */
#define PSIONIC_QWEN4_TPU_SERVE_NO_MAIN 1
#include "../platform/qwen4-tpu-serve.cc"

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        return 1; \
    } \
} while (0)

static int test_authority_spec_policy_c_abi(void) {
    /* Strict K=0 above B=4 */
    for (int b = 5; b <= 128; b++) {
        coax_t_TpuSpecDecision d = tpu_q4_select_spec_mode(b, 950, true, true);
        CHECK(d.source == COAX_TpuSpecSource_none && d.k_draft == 0,
              "B=%d must force K=0 (got src=%d k=%lld)", b, (int)d.source, (long long)d.k_draft);
    }
    /* B=1 priority: tool_scaffold > ngram > mtp */
    {
        coax_t_TpuSpecDecision dt = tpu_q4_select_spec_mode(1, 900, true, true);
        CHECK(dt.source == COAX_TpuSpecSource_tool_scaffold && dt.k_draft == 3, "B=1 tool K=3");
        coax_t_TpuSpecDecision dn = tpu_q4_select_spec_mode(1, 900, true, false);
        CHECK(dn.source == COAX_TpuSpecSource_ngram && dn.k_draft == 3, "B=1 ngram K=3");
        coax_t_TpuSpecDecision dm = tpu_q4_select_spec_mode(1, 100, false, false);
        CHECK(dm.source == COAX_TpuSpecSource_mtp && dm.k_draft == 2, "B=1 mtp K=2 even at low EMA");
        coax_t_TpuSpecDecision dm_hi = tpu_q4_select_spec_mode(1, 800, false, false);
        CHECK(dm_hi.source == COAX_TpuSpecSource_mtp && dm_hi.k_draft == 2, "B=1 mtp K=2 at high EMA");
    }
    /* B=2..4 EMA gate (threshold 550), capped K=2 */
    {
        coax_t_TpuSpecDecision d_hi = tpu_q4_select_spec_mode(4, 550, false, false);
        CHECK(d_hi.source == COAX_TpuSpecSource_mtp && d_hi.k_draft == 2, "B=4 mtp K=2 at EMA=550");
        coax_t_TpuSpecDecision d_lo = tpu_q4_select_spec_mode(4, 549, false, false);
        CHECK(d_lo.source == COAX_TpuSpecSource_none && d_lo.k_draft == 0, "B=4 low EMA disables speculation");
        coax_t_TpuSpecDecision d_ng = tpu_q4_select_spec_mode(4, 650, true, false);
        CHECK(d_ng.source == COAX_TpuSpecSource_ngram && d_ng.k_draft == 2, "B=4 ngram K=2 at EMA>=550");
        coax_t_TpuSpecDecision d_tl = tpu_q4_select_spec_mode(2, 650, true, true);
        CHECK(d_tl.source == COAX_TpuSpecSource_tool_scaffold && d_tl.k_draft == 2, "B=2 tool K=2 at EMA>=550");
    }
    /* Commit plan & </think> / </exec_call> truncation */
    {
        coax_t_TpuSpecCommitPlan p0 = tpu_q4_spec_commit_plan(100, 4096, 256, 3, 3, -1);
        CHECK(p0.accepted_drafts == 3 && p0.committed_tokens == 4 && p0.state_commit_idx == 3 && p0.next_pos == 104,
              "full K=3 accept commit plan");
        coax_t_TpuSpecCommitPlan p_tr = tpu_q4_spec_commit_plan(100, 4096, 256, 3, 3, 1);
        CHECK(p_tr.accepted_drafts == 1 && p_tr.committed_tokens == 2 && p_tr.state_commit_idx == 1 && p_tr.next_pos == 102 && p_tr.truncated_boundary,
              "boundary truncation at idx=1 rolls back state_commit_idx=1");
        coax_t_TpuSpecCommitPlan p_zero = tpu_q4_spec_commit_plan(100, 4096, 256, 2, 0, -1);
        CHECK(p_zero.accepted_drafts == 0 && p_zero.committed_tokens == 1 && p_zero.state_commit_idx == 0 && p_zero.next_pos == 101 && p_zero.rollback_needed,
              "0-accept emits bonus token and commits idx=0");
    }
    /* EMA update */
    {
        int64_t e1 = tpu_q4_spec_ema_update_milli(800, 0, 2);
        CHECK(e1 == 700, "EMA decay 800 -> 700 on 0/2 (got %lld)", (long long)e1);
        int64_t e2 = tpu_q4_spec_ema_update_milli(600, 2, 2);
        CHECK(e2 == 650, "EMA rise 600 -> 650 on 2/2 (got %lld)", (long long)e2);
    }
    return 0;
}

static int test_ngram_drafter_code_edit(void) {
    TpuSlotNgramDrafter ng;
    /* Simulated code-edit prefix: [10, 20, 30, 40, 50, 60, 70, 80, ..., 10, 20, 30] */
    std::vector<int32_t> toks = {
        10, 20, 30, 40, 50, 60, 70, 80,
        99, 100, 101, 102,
        10, 20, 30
    };
    ng.ingest(toks);

    /* Cur token = 40 matches 4-gram (10,20,30,40) -> drafts [50, 60, 70]! */
    int32_t out[3] = {0, 0, 0};
    int got = ng.draft(toks, 40, 3, out);
    CHECK(got == 3 && out[0] == 50 && out[1] == 60 && out[2] == 70,
          "expected 4-gram [50,60,70], got n=%d [%d,%d,%d]", got, out[0], out[1], out[2]);

    /* Recency bias: newer occurrence of (10,20,30,40) -> [500, 600, 700] overrides older [50,60,70] */
    toks.push_back(40);
    toks.push_back(500);
    toks.push_back(600);
    toks.push_back(700);
    toks.push_back(888);
    toks.push_back(10);
    toks.push_back(20);
    toks.push_back(30);
    ng.ingest(toks);
    got = ng.draft(toks, 40, 3, out);
    CHECK(got == 3 && out[0] == 500 && out[1] == 600 && out[2] == 700,
          "recency bias failed: got n=%d [%d,%d,%d]", got, out[0], out[1], out[2]);

    /* 3-gram fallback when 4-gram differs */
    toks.push_back(999);
    toks.push_back(20);
    toks.push_back(30);
    ng.ingest(toks);
    got = ng.draft(toks, 40, 3, out);
    CHECK(got == 3 && out[0] == 500 && out[1] == 600 && out[2] == 700,
          "3-gram fallback failed: got n=%d [%d,%d,%d]", got, out[0], out[1], out[2]);

    /* Unseen suffix returns 0 */
    got = ng.draft(toks, 77777, 3, out);
    CHECK(got == 0, "unseen suffix must return 0, got %d", got);

    ng.reset();
    CHECK(ng.draft(toks, 40, 3, out) == 0, "reset must clear table");
    return 0;
}

static int test_tool_scaffold_xml_planner(void) {
    const std::string tools =
        "[{\"type\":\"function\",\"function\":{\"name\":\"read_file\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},"
        "\"required\":[\"path\"]}}}]";

    /* #authority q4_xml_skip_plan completions */
    std::string s1 = TpuToolScaffoldDrafter::plan_xml_suffix("Checking file...\n<tool_call>", tools);
    CHECK(s1 == "\n<function=", "expected '\\n<function=', got '%s'", s1.c_str());

    std::string s2 = TpuToolScaffoldDrafter::plan_xml_suffix("<tool_call>\n<function=read_f", tools);
    CHECK(s2.find("ile>") == 0 && s2.find("<parameter=path>") != std::string::npos,
          "expected unique tool+param completion, got '%s'", s2.c_str());

    std::string s3 = TpuToolScaffoldDrafter::plan_xml_suffix(
        "<tool_call>\n<function=read_file>\n<parameter=path>\na.c\n</parameter>\n</f", tools);
    CHECK(s3 == "unction>\n</tool_call><|im_end|>", "expected closing suffix, got '%s'", s3.c_str());

    /* Closed tool_call must NOT trigger */
    std::string s4 = TpuToolScaffoldDrafter::plan_xml_suffix(
        "<tool_call>\n<function=read_file>\n</function>\n</tool_call>", tools);
    CHECK(s4.empty(), "closed tool_call must return empty, got '%s'", s4.c_str());

    /* Fallback without tools_json */
    std::string s5 = TpuToolScaffoldDrafter::plan_xml_suffix("Let me call it:\n<tool_call>", "");
    CHECK(s5 == "\n<function=", "fallback <tool_call> failed: '%s'", s5.c_str());
    std::string s6 = TpuToolScaffoldDrafter::plan_xml_suffix("<tool_call>\n<function=foo>\n</function>", "");
    CHECK(s6 == "\n</tool_call>", "fallback </function> failed: '%s'", s6.c_str());
    return 0;
}

static int test_spec_rejection_sampling_and_greedy_parity(void) {
    const int K = 4;
    /* Position 0..3 top-4 target IDs & logits */
    int32_t tids[4 * 4] = {
        101, 102, 103, 104,
        201, 202, 203, 204,
        301, 302, 303, 304,
        401, 402, 403, 404
    };
    float tlog[4 * 4] = {
        10.0f, 1.0f, 0.0f, -1.0f,
        10.0f, 1.0f, 0.0f, -1.0f,
        10.0f, 1.0f, 0.0f, -1.0f,
        10.0f, 1.0f, 0.0f, -1.0f
    };

    /* Greedy: all 3 match -> raw_acc=3, bonus=401 */
    {
        int32_t d[3] = { 101, 201, 301 };
        int ra = -1; int32_t bonus = -1; uint64_t rng = 42;
        Qwen4TpuEngine::accept_spec_tokens(d, 3, tids, tlog, K, 0.0, 0.95, 64, rng, ra, bonus);
        CHECK(ra == 3 && bonus == 401, "greedy full match failed: ra=%d bonus=%d", ra, bonus);
    }
    /* Greedy: mismatch at idx=1 -> raw_acc=1, bonus=201 */
    {
        int32_t d[3] = { 101, 999, 301 };
        int ra = -1; int32_t bonus = -1; uint64_t rng = 42;
        Qwen4TpuEngine::accept_spec_tokens(d, 3, tids, tlog, K, 0.0, 0.95, 64, rng, ra, bonus);
        CHECK(ra == 1 && bonus == 201, "greedy mid-mismatch failed: ra=%d bonus=%d", ra, bonus);
    }
    /* Greedy: mismatch at idx=0 -> raw_acc=0, bonus=101 */
    {
        int32_t d[3] = { 999, 201, 301 };
        int ra = -1; int32_t bonus = -1; uint64_t rng = 42;
        Qwen4TpuEngine::accept_spec_tokens(d, 3, tids, tlog, K, 0.0, 0.95, 64, rng, ra, bonus);
        CHECK(ra == 0 && bonus == 101, "greedy 0-match failed: ra=%d bonus=%d", ra, bonus);
    }
    /* Stochastic: draft not in top-K is rejected immediately (p_d == 0) and bonus is sampled from top-K */
    {
        int32_t d[2] = { 8888, 201 };
        int ra = -1; int32_t bonus = -1; uint64_t rng = 12345;
        Qwen4TpuEngine::accept_spec_tokens(d, 2, tids, tlog, K, 0.8, 0.95, 4, rng, ra, bonus);
        CHECK(ra == 0 && (bonus >= 101 && bonus <= 104), "stochastic reject failed: ra=%d bonus=%d", ra, bonus);
    }
    return 0;
}

static int test_cli_spec_flags_and_prometheus(void) {
    {
        const char *argv[] = {
            "psionic-qwen4-tpu-serve", "--model-dir", "/mnt/q4/model",
            "--spec-mode", "ngram", "--spec-max-slots", "4", "--spec-k", "3"
        };
        ServeCliConfig cli;
        bool help = false;
        CHECK(parse_serve_cli((int)(sizeof(argv) / sizeof(argv[0])), (char **)argv, cli, help) && !help,
              "parse valid --spec-* CLI");
        CHECK(cli.spec_mode == "ngram" && cli.spec_max_slots == 4 && cli.spec_k == 3,
              "unexpected parsed spec fields");
    }
    {
        const char *argv[] = { "psionic-qwen4-tpu-serve", "--spec-mode", "bogus" };
        ServeCliConfig cli; bool help = false;
        CHECK(!parse_serve_cli(3, (char **)argv, cli, help), "bogus --spec-mode must fail");
    }
    {
        const char *argv[] = { "psionic-qwen4-tpu-serve", "--spec-max-slots", "8" };
        ServeCliConfig cli; bool help = false;
        CHECK(!parse_serve_cli(3, (char **)argv, cli, help), "--spec-max-slots > 4 must fail");
    }
    {
        const char *argv[] = { "psionic-qwen4-tpu-serve", "--spec-k", "4" };
        ServeCliConfig cli; bool help = false;
        CHECK(!parse_serve_cli(3, (char **)argv, cli, help), "--spec-k > 3 must fail");
    }

    /* Prometheus psionic_spec_accept_rate & psionic_spec_rounds_total formatting */
    TpuPromMetrics pm;
    pm.spec_drafted_total.store(200);
    pm.spec_accepted_total.store(155);
    pm.spec_rounds_mtp.store(60);
    pm.spec_rounds_ngram.store(30);
    pm.spec_rounds_tool.store(10);
    std::string out = pm.format_prometheus("qwen4-35b-a3b", "tpu", 1, 16, 0);
    CHECK(out.find("psionic_spec_accept_rate 0.775000") != std::string::npos,
          "missing psionic_spec_accept_rate 0.775000");
    CHECK(out.find("psionic_spec_rounds_total{source=\"mtp\"} 60") != std::string::npos,
          "missing mtp rounds counter");
    CHECK(out.find("psionic_spec_rounds_total{source=\"ngram\"} 30") != std::string::npos,
          "missing ngram rounds counter");
    CHECK(out.find("psionic_spec_rounds_total{source=\"tool\"} 10") != std::string::npos,
          "missing tool rounds counter");
    return 0;
}

int main(void) {
    if (test_authority_spec_policy_c_abi() != 0) return 1;
    if (test_ngram_drafter_code_edit() != 0) return 1;
    if (test_tool_scaffold_xml_planner() != 0) return 1;
    if (test_spec_rejection_sampling_and_greedy_parity() != 0) return 1;
    if (test_cli_spec_flags_and_prometheus() != 0) return 1;
    printf("qwen4_tpu_mtp_test: ALL PASS\n");
    return 0;
}
