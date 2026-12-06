// Native socket/argv effects and Coax #authority dlb_choose / mf_fallback host bridge checks.
// No production key, relay or inference.
#define main fleet_effect_main
#include "fleet-host.c"
#undef main
#include <assert.h>

int coax_fleet_main(void) { return 0; }

static void address(uint32_t expected) {
  int64_t listener = fh_listen(0); assert(listener >= 0);
  struct sockaddr_in actual; socklen_t n = sizeof actual;
  assert(getsockname(fh_slots[listener].fd, (struct sockaddr *)&actual, &n) == 0);
  assert(ntohl(actual.sin_addr.s_addr) == expected); assert(fh_close(listener) == 0);
}

#ifdef PSIONIC_FLEET_DLB_HEADER
static coax_string cstr(const char *s) {
  coax_string v = { s, (int64_t)strlen(s) };
  return v;
}

static uint64_t host_entropy64(int64_t seed, int64_t step) {
  int64_t a = ((seed * 104729 + step * 7919 + 17) % 2147483646) + 1;
  a = (a * 48271) % 2147483647; a ^= (a >> 15);
  a = (((a % 2147483646) + 1) * 69621) % 2147483647; a ^= (a >> 13);
  int64_t b = ((seed * 130003 + step * 65537 + 911) % 2147483646) + 1;
  b = (b * 48271) % 2147483647; b ^= (b >> 15);
  b = (((b % 2147483646) + 1) * 69621) % 2147483647; b ^= (b >> 13);
  return ((uint64_t)b << 32) | (uint64_t)a;
}

static void check_dlb_host_bridge(void) {
  const char *id = "qwen4-35b-a3b@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

  /* 1. Herd-elimination over 10 idle Pylons with stale 300 s beacons */
  coax_t_DlbPeer peers[10];
  coax_t_MfPeer mf_peers[10];
  memset(peers, 0, sizeof peers);
  memset(mf_peers, 0, sizeof mf_peers);
  for (int j = 0; j < 10; j++) {
    mf_peers[j].present = true;
    mf_peers[j].generation = 1;
    mf_peers[j].observed = 1000;
    mf_peers[j].valid_until = 1300;
    mf_peers[j].status = 0;
    mf_peers[j].free = 5;
    mf_peers[j].identity = cstr(id);

    peers[j].present = true;
    peers[j].has_slope = true;
    peers[j].generation = 1;
    peers[j].observed = 1000;
    peers[j].valid_until = 1300;
    peers[j].status = 0;
    peers[j].free = 5;
    peers[j].total = 5;
    peers[j].hw_family = 2; /* GPU */
    peers[j].memory_gb = 96;
    peers[j].prefill_tok_per_s = 16000;
    peers[j].decode_tok_per_s = 80;
    peers[j].marginal_itl_us = 12500;
    peers[j].tau_us = 2000;
    peers[j].identity = cstr(id);
  }

  coax_t_DlbRequest req;
  memset(&req, 0, sizeof req);
  coax_default_t_DlbRequest(&req);
  req.now = 1050;
  req.prompt_tokens = 4096;
  req.output_tokens_est = 256;
  req.max_price_msat = 0;
  req.identity = cstr(id);

  int64_t mf_loads[10] = {0};
  int64_t dlb_loads[10] = {0};
  coax_v_t_MfPeer mf_v = { mf_peers, 10 };
  for (int b = 0; b < 20; b++) {
    int64_t mi = mf_choose(mf_v, 1050, cstr(id));
    assert(mi == 0);
    mf_loads[mi]++;
    coax_t_DlbChoice ch = fh_dlb_choose(peers, 10, req, host_entropy64(1197, b));
    assert(ch.index >= 0 && ch.index < 10);
    dlb_loads[ch.index]++;
  }
  assert(mf_loads[0] == 20);
  int64_t max_dlb = 0;
  for (int j = 0; j < 10; j++) {
    if (dlb_loads[j] > max_dlb) max_dlb = dlb_loads[j];
  }
  assert(max_dlb <= 5);

  /* 2. Multi-region 4-tier heterogeneous pool (v6e + v5e + RTX 6000 + local M5 Max) + sticky cache + strike shedding */
  coax_t_DlbPeer het[4];
  memset(het, 0, sizeof het);
  /* [0] us-central1 RTX 6000, [1] us-east1 v5e, [2] us-east1 v6e-64, [3] local M5 Max unified-memory */
  const int64_t fams[4] = { 2, 3, 3, 1 };
  const int64_t mems[4] = { 96, 64, 512, 128 };
  const int64_t pf_rates[4] = { 8000, 16000, 64000, 1800 };
  const int64_t dec_rates[4] = { 55, 75, 190, 42 };
  const int64_t itls[4] = { 18000, 13333, 5270, 23800 };
  const int64_t taus[4] = { 1000, 17500, 17500, 100 };
  for (int j = 0; j < 4; j++) {
    het[j].present = true;
    het[j].has_slope = true;
    het[j].generation = 1;
    het[j].observed = 1000;
    het[j].valid_until = 1300;
    het[j].status = 0;
    het[j].free = 4;
    het[j].total = 4;
    het[j].hw_family = fams[j];
    het[j].memory_gb = mems[j];
    het[j].prefill_tok_per_s = pf_rates[j];
    het[j].decode_tok_per_s = dec_rates[j];
    het[j].marginal_itl_us = itls[j];
    het[j].tau_us = taus[j];
    het[j].identity = cstr(id);
  }
  req.prompt_tokens = 32768;
  req.prefix_tokens = 31130;
  req.output_tokens_est = 256;
  req.session_id = 77;
  het[2].sticky_session = 77; /* Warm session on v6e-64 */
  coax_t_DlbScore sc_v6e = fh_dlb_score(het[2], req);
  coax_t_DlbScore sc_rtx = fh_dlb_score(het[0], req);
  assert(sc_v6e.eligible && sc_v6e.hit_tokens == 31130);
  assert(sc_rtx.eligible && sc_rtx.hit_tokens == 0);
  assert(sc_v6e.cost_us < sc_rtx.cost_us / 3);
  int v6e_hits = 0;
  for (int k = 0; k < 100; k++) {
    coax_t_DlbChoice ch_het = fh_dlb_choose(het, 4, req, host_entropy64(2026, k));
    if (ch_het.index == 2) v6e_hits++;
  }
  assert(v6e_hits >= 98);

  /* Degraded v6e-64 with 6 timeout strikes (+8.0 s penalty) sheds traffic smoothly to healthy v5e */
  het[2].strikes = 6;
  int v5e_hits = 0;
  for (int k = 0; k < 100; k++) {
    coax_t_DlbChoice ch_shed = fh_dlb_choose(het, 4, req, host_entropy64(3030, k));
    if (ch_shed.index == 1) v5e_hits++;
  }
  assert(v5e_hits >= 98);

  /* 3. Exact-identity local fallback preserved when remote fleet is empty/draining */
  for (int j = 0; j < 4; j++) het[j].status = 1; /* draining */
  assert(fh_dlb_choose(het, 4, req, 0).index == -1);
  assert(fh_local_fallback(true, true, 1500));
  assert(!fh_local_fallback(true, false, 1500));
  assert(!fh_local_fallback(false, true, 1500));
  assert(!fh_local_fallback(true, true, 0));
}
#endif

int main(void) {
  fh_init(); address(INADDR_LOOPBACK);
  int64_t t0 = fh_now_us(); int64_t t1 = fh_now_us();
  assert(t0 > 0 && t1 >= t0);
  char *local[] = {"fleet", "--identity", "m", "--listen-host", "127.0.0.1", "--port", "8080", NULL};
  assert(fh_platform_args(7, local) == 5); assert(!strcmp(local[3], "--port")); address(INADDR_LOOPBACK);
  char *all[] = {"fleet", "--listen-host", "0.0.0.0", "--identity", "m", NULL};
  assert(fh_platform_args(5, all) == 3); assert(!strcmp(all[1], "--identity")); address(INADDR_ANY);
  char *invalid[] = {"fleet", "--listen-host", "8.8.8.8", NULL}; assert(fh_platform_args(3, invalid) < 0);
  char *missing[] = {"fleet", "--listen-host", NULL}; assert(fh_platform_args(2, missing) < 0);
  char *duplicate[] = {"fleet", "--listen-host", "0.0.0.0", "--listen-host", "127.0.0.1", NULL}; assert(fh_platform_args(5, duplicate) < 0);
#ifdef PSIONIC_FLEET_DLB_HEADER
  check_dlb_host_bridge();
  puts("fleet host: loopback/default, explicit external bind, argv, dlb_choose and mf_fallback checks passed");
#else
  puts("fleet host: loopback/default, explicit external bind and argv checks passed");
#endif
  return 0;
}
