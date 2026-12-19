/* Firm reason: 5 (thin C11 host memory, CSPRNG ID, and zero-dependency JSON span glue over
   #authority psionic/lib/responses/store-policy.coax for bounded /v1/responses storage,
   previous_response_id / item_reference / compaction expansion, and /v1/responses/compact). */
#ifndef QWEN4_RESPONSES_STORE_H
#define QWEN4_RESPONSES_STORE_H

#define Q4_RESP_STORE_DEFAULT_MIB   64
#define Q4_RESP_STORE_MAX_SLOTS     1024
#define Q4_RESP_COMPACT_KEEP_RECENT 4
#define Q4_RESP_COMPACT_SUMMARY_MAX 4096u

typedef void (*Q4RespZeroHookFn)(const void *ptr, size_t len, void *ctx);

typedef struct {
    char    *instructions;
    size_t   instructions_len;
    char    *tools_json;
    size_t   tools_len;
    char    *input_items_json;
    size_t   input_items_len;
    char    *output_items_json;
    size_t   output_items_len;
    char    *asst_stub_json;
    size_t   asst_stub_len;
    int32_t *prefix_tokens;
    int      n_prefix_tokens;
    int      effort_code;
    int      preserve_thinking;
    int      has_images;
} Q4ResponsesEntryPayload;

typedef struct {
    Q4Mutex                  mu;
    int                      initialized;
    int                      store_mib;
    coax_t_RspConfig         cfg;
    coax_t_RspEntryMeta     *meta;
    Q4ResponsesEntryPayload *payloads;
    int64_t                  used_bytes;
    int64_t                  lru_tick;
    int64_t                  evictions_total;
    int64_t                  zeroings_total;
    size_t                   heap_table_bytes;
    Q4RespZeroHookFn         on_before_free;
    void                    *on_before_free_ctx;
} Q4ResponsesStore;

typedef struct {
    int                      http_status;
    char                     err_code[64];
    char                     err_param[48];
    char                     err_msg[256];
    int                      will_store;
    int                      has_prev;
    int                      chain_depth;
    int                      delta_is_tool_only;
    char                    *effective_instructions;
    size_t                   effective_instructions_len;
    Buf                      expanded_input_json;
    Buf                      delta_input_json;
    Q4ResponsesEntryPayload  prev_copy;
} Q4ExpandedResponsesReq;

PSIONIC_SEC_UNUSED static void q4_resp_gen_hex32(char out_hex[33]) {
    static const char k_hex[] = "0123456789abcdef";
    uint8_t raw[16];
    if (psionic_csprng_bytes(raw, sizeof(raw)) != 0) {
        uint64_t a = (uint64_t)wall_epoch_ms() ^ (uint64_t)(uintptr_t)out_hex;
        uint64_t b = a * 6364136223846793005ULL + 1442695040888963407ULL;
        memcpy(raw, &a, 8u);
        memcpy(raw + 8u, &b, 8u);
    }
    for (int i = 0; i < 16; i++) {
        out_hex[i * 2]     = k_hex[(raw[i] >> 4) & 0xfu];
        out_hex[i * 2 + 1] = k_hex[raw[i] & 0xfu];
    }
    out_hex[32] = '\0';
    psionic_secure_zero(raw, sizeof(raw));
}

PSIONIC_SEC_UNUSED static void q4_resp_gen_id(const char *prefix, char *out_id, size_t out_cap) {
    char hex[33];
    q4_resp_gen_hex32(hex);
    snprintf(out_id, out_cap, "%s%s", prefix ? prefix : "resp_", hex);
}

PSIONIC_SEC_UNUSED static void q4_resp_zero_and_free_buf(Q4ResponsesStore *st, void *ptr, size_t len) {
    if (!ptr) return;
    if (len > 0) {
        psionic_secure_zero(ptr, len);
        if (st) {
            st->zeroings_total++;
            if (st->on_before_free) st->on_before_free(ptr, len, st->on_before_free_ctx);
        }
    }
    free(ptr);
}

PSIONIC_SEC_UNUSED static void q4_resp_payload_zero_free(Q4ResponsesStore *st, Q4ResponsesEntryPayload *p) {
    if (!p) return;
    if (p->instructions) {
        q4_resp_zero_and_free_buf(st, p->instructions, p->instructions_len + 1u);
    }
    if (p->tools_json) {
        q4_resp_zero_and_free_buf(st, p->tools_json, p->tools_len + 1u);
    }
    if (p->input_items_json) {
        q4_resp_zero_and_free_buf(st, p->input_items_json, p->input_items_len + 1u);
    }
    if (p->output_items_json) {
        q4_resp_zero_and_free_buf(st, p->output_items_json, p->output_items_len + 1u);
    }
    if (p->asst_stub_json) {
        q4_resp_zero_and_free_buf(st, p->asst_stub_json, p->asst_stub_len + 1u);
    }
    if (p->prefix_tokens) {
        size_t tbytes = (p->n_prefix_tokens > 0) ? ((size_t)p->n_prefix_tokens * sizeof(int32_t)) : sizeof(int32_t);
        q4_resp_zero_and_free_buf(st, p->prefix_tokens, tbytes);
    }
    psionic_secure_zero(p, sizeof(*p));
}

PSIONIC_SEC_UNUSED static void q4_resp_store_evict_slots_locked(Q4ResponsesStore *st,
                                                                const int32_t *slots,
                                                                int64_t n_slots) {
    if (!st || !st->payloads || !slots || n_slots <= 0) return;
    for (int64_t i = 0; i < n_slots; i++) {
        int32_t sl = slots[i];
        if (sl >= 0 && sl < Q4_RESP_STORE_MAX_SLOTS) {
            q4_resp_payload_zero_free(st, &st->payloads[sl]);
            st->evictions_total++;
        }
    }
}

PSIONIC_SEC_UNUSED static void q4_resp_store_free_tables_locked(Q4ResponsesStore *st) {
    if (!st) return;
    if (st->meta && st->payloads) {
        int32_t ev[Q4_RESP_STORE_MAX_SLOTS];
        coax_v_t_RspEntryMeta mv = { st->meta, Q4_RESP_STORE_MAX_SLOTS };
        coax_v_s32 evv = { ev, Q4_RESP_STORE_MAX_SLOTS };
        int64_t n_ev = rsp_lru_reset_all(mv, evv);
        if (n_ev > 0) q4_resp_store_evict_slots_locked(st, ev, n_ev);
    }
    if (st->meta) {
        psionic_secure_zero(st->meta, (size_t)Q4_RESP_STORE_MAX_SLOTS * sizeof(coax_t_RspEntryMeta));
        free(st->meta);
        st->meta = NULL;
    }
    if (st->payloads) {
        psionic_secure_zero(st->payloads, (size_t)Q4_RESP_STORE_MAX_SLOTS * sizeof(Q4ResponsesEntryPayload));
        free(st->payloads);
        st->payloads = NULL;
    }
    st->used_bytes = 0;
    st->lru_tick = 0;
    st->heap_table_bytes = 0;
}

PSIONIC_SEC_UNUSED static void q4_resp_store_init(Q4ResponsesStore *st, int zdr_mode, int store_mib) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
    q4_mutex_init(&st->mu);
    st->initialized = 1;
    st->store_mib = (store_mib >= 0) ? store_mib : Q4_RESP_STORE_DEFAULT_MIB;
    st->cfg = rsp_make_config((int64_t)(zdr_mode ? 1 : 0), (int64_t)st->store_mib);
}

PSIONIC_SEC_UNUSED static int q4_resp_store_configure(Q4ResponsesStore *st, int zdr_mode, int store_mib) {
    if (!st || !st->initialized) return -1;
    int64_t cap = rsp_effective_capacity_bytes((int64_t)(zdr_mode ? 1 : 0), (int64_t)store_mib);
    if (cap < 0) return -1;
    q4_mutex_lock(&st->mu);
    st->store_mib = store_mib;
    st->cfg = rsp_make_config((int64_t)(zdr_mode ? 1 : 0), (int64_t)store_mib);
    if (!rsp_store_advertised(st->cfg)) {
        q4_resp_store_free_tables_locked(st);
    }
    q4_mutex_unlock(&st->mu);
    return 0;
}

PSIONIC_SEC_UNUSED static void q4_resp_store_reset(Q4ResponsesStore *st) {
    if (!st || !st->initialized) return;
    q4_mutex_lock(&st->mu);
    if (st->meta && st->payloads) {
        int32_t ev[Q4_RESP_STORE_MAX_SLOTS];
        coax_v_t_RspEntryMeta mv = { st->meta, Q4_RESP_STORE_MAX_SLOTS };
        coax_v_s32 evv = { ev, Q4_RESP_STORE_MAX_SLOTS };
        int64_t n_ev = rsp_lru_reset_all(mv, evv);
        if (n_ev > 0) q4_resp_store_evict_slots_locked(st, ev, n_ev);
    }
    st->used_bytes = 0;
    st->lru_tick = 0;
    q4_mutex_unlock(&st->mu);
}

PSIONIC_SEC_UNUSED static void q4_resp_store_destroy(Q4ResponsesStore *st) {
    if (!st || !st->initialized) return;
    q4_mutex_lock(&st->mu);
    q4_resp_store_free_tables_locked(st);
    st->initialized = 0;
    q4_mutex_unlock(&st->mu);
    q4_mutex_destroy(&st->mu);
}

PSIONIC_SEC_UNUSED static int q4_resp_store_advertised(Q4ResponsesStore *st) {
    if (!st || !st->initialized) return 0;
    q4_mutex_lock(&st->mu);
    int adv = rsp_store_advertised(st->cfg) ? 1 : 0;
    q4_mutex_unlock(&st->mu);
    return adv;
}

PSIONIC_SEC_UNUSED static int q4_resp_compact_advertised(Q4ResponsesStore *st) {
    if (!st || !st->initialized) return 0;
    q4_mutex_lock(&st->mu);
    int adv = rsp_compact_advertised(st->cfg) ? 1 : 0;
    q4_mutex_unlock(&st->mu);
    return adv;
}

PSIONIC_SEC_UNUSED static size_t q4_resp_store_heap_bytes(Q4ResponsesStore *st) {
    if (!st || !st->initialized) return 0;
    q4_mutex_lock(&st->mu);
    size_t b = st->heap_table_bytes + (size_t)(st->used_bytes > 0 ? st->used_bytes : 0);
    q4_mutex_unlock(&st->mu);
    return b;
}

PSIONIC_SEC_UNUSED static int64_t q4_resp_store_used_bytes(Q4ResponsesStore *st) {
    if (!st || !st->initialized) return 0;
    q4_mutex_lock(&st->mu);
    int64_t b = st->used_bytes;
    q4_mutex_unlock(&st->mu);
    return b;
}

PSIONIC_SEC_UNUSED static int q4_resp_store_active_count(Q4ResponsesStore *st, int64_t now_ms) {
    if (!st || !st->initialized) return 0;
    q4_mutex_lock(&st->mu);
    if (!st->meta || !st->payloads || !rsp_store_advertised(st->cfg)) {
        q4_mutex_unlock(&st->mu);
        return 0;
    }
    int32_t ev[Q4_RESP_STORE_MAX_SLOTS];
    int64_t out_used = st->used_bytes;
    coax_v_t_RspEntryMeta mv = { st->meta, Q4_RESP_STORE_MAX_SLOTS };
    coax_v_s32 evv = { ev, Q4_RESP_STORE_MAX_SLOTS };
    coax_v_s64 uv = { &out_used, 1 };
    int64_t swept = rsp_lru_sweep_expired(mv, st->used_bytes, now_ms, st->cfg.idle_ttl_ms, evv, uv);
    if (swept > 0) {
        q4_resp_store_evict_slots_locked(st, ev, swept);
        st->used_bytes = out_used;
    }
    int cnt = 0;
    for (int i = 0; i < Q4_RESP_STORE_MAX_SLOTS; i++) {
        if (st->meta[i].valid) cnt++;
    }
    q4_mutex_unlock(&st->mu);
    return cnt;
}

PSIONIC_SEC_UNUSED static char *q4_resp_dup_span(const char *s, size_t len) {
    char *p = (char *)malloc(len + 1u);
    if (!p) return NULL;
    if (len > 0 && s) memcpy(p, s, len);
    p[len] = '\0';
    return p;
}

PSIONIC_SEC_UNUSED static int q4_resp_payload_clone(const Q4ResponsesEntryPayload *src,
                                                    Q4ResponsesEntryPayload *dst) {
    memset(dst, 0, sizeof(*dst));
    if (!src) return -1;
    if (src->instructions) {
        dst->instructions = q4_resp_dup_span(src->instructions, src->instructions_len);
        if (!dst->instructions) goto oom;
        dst->instructions_len = src->instructions_len;
    }
    if (src->tools_json) {
        dst->tools_json = q4_resp_dup_span(src->tools_json, src->tools_len);
        if (!dst->tools_json) goto oom;
        dst->tools_len = src->tools_len;
    }
    if (src->input_items_json) {
        dst->input_items_json = q4_resp_dup_span(src->input_items_json, src->input_items_len);
        if (!dst->input_items_json) goto oom;
        dst->input_items_len = src->input_items_len;
    }
    if (src->output_items_json) {
        dst->output_items_json = q4_resp_dup_span(src->output_items_json, src->output_items_len);
        if (!dst->output_items_json) goto oom;
        dst->output_items_len = src->output_items_len;
    }
    if (src->asst_stub_json) {
        dst->asst_stub_json = q4_resp_dup_span(src->asst_stub_json, src->asst_stub_len);
        if (!dst->asst_stub_json) goto oom;
        dst->asst_stub_len = src->asst_stub_len;
    }
    if (src->prefix_tokens && src->n_prefix_tokens > 0) {
        size_t tb = (size_t)src->n_prefix_tokens * sizeof(int32_t);
        dst->prefix_tokens = (int32_t *)malloc(tb);
        if (!dst->prefix_tokens) goto oom;
        memcpy(dst->prefix_tokens, src->prefix_tokens, tb);
        dst->n_prefix_tokens = src->n_prefix_tokens;
    }
    dst->effort_code = src->effort_code;
    dst->preserve_thinking = src->preserve_thinking;
    dst->has_images = src->has_images;
    return 0;
oom:
    q4_resp_payload_zero_free(NULL, dst);
    return -1;
}

PSIONIC_SEC_UNUSED static coax_t_RspStatus q4_resp_store_lookup_copy(Q4ResponsesStore *st,
                                                                     const char *resp_id,
                                                                     uint64_t req_salt_id,
                                                                     int64_t now_ms,
                                                                     Q4ResponsesEntryPayload *out_copy,
                                                                     int *out_chain_depth,
                                                                     int *out_http_status) {
    if (out_copy) memset(out_copy, 0, sizeof(*out_copy));
    if (out_chain_depth) *out_chain_depth = 0;
    if (out_http_status) *out_http_status = 400;
    if (!st || !st->initialized || !resp_id) return COAX_RspStatus_bad_arg;

    q4_mutex_lock(&st->mu);
    if (st->cfg.zdr_mode != 0) {
        q4_mutex_unlock(&st->mu);
        if (out_http_status) *out_http_status = 400;
        return COAX_RspStatus_zdr_disallows_response_store;
    }
    if (!rsp_store_advertised(st->cfg) || !st->meta || !st->payloads) {
        q4_mutex_unlock(&st->mu);
        if (out_http_status) *out_http_status = 404;
        return COAX_RspStatus_not_found;
    }

    uint8_t id_hex[32];
    coax_string cs_id = { resp_id, (int64_t)strlen(resp_id) };
    coax_v_u8 hex_v = { id_hex, 32 };
    int parsed_ok = rsp_parse_id_hex(cs_id, hex_v) ? 1 : 0;

    int32_t ev[Q4_RESP_STORE_MAX_SLOTS];
    coax_v_t_RspEntryMeta mv = { st->meta, Q4_RESP_STORE_MAX_SLOTS };
    coax_v_s32 evv = { ev, Q4_RESP_STORE_MAX_SLOTS };
    coax_v_u8 want_v = { id_hex, parsed_ok ? 32 : 0 };
    coax_t_RspLookupResult lk = rsp_lru_lookup(
        st->cfg, mv, st->used_bytes, st->lru_tick,
        now_ms >= 0 ? now_ms : 0, want_v, req_salt_id, evv);

    if (lk.evicted_expired_count > 0) {
        q4_resp_store_evict_slots_locked(st, ev, lk.evicted_expired_count);
    }
    st->used_bytes = lk.next_used_bytes;
    st->lru_tick = lk.next_tick;

    if (out_http_status) *out_http_status = (int)lk.http_status;
    if (lk.status != COAX_RspStatus_ok || lk.slot < 0 || lk.slot >= Q4_RESP_STORE_MAX_SLOTS) {
        q4_mutex_unlock(&st->mu);
        return lk.status;
    }

    if (out_chain_depth) *out_chain_depth = (int)lk.chain_depth;
    int crc = out_copy ? q4_resp_payload_clone(&st->payloads[lk.slot], out_copy) : 0;
    q4_mutex_unlock(&st->mu);
    if (crc != 0) {
        if (out_http_status) *out_http_status = 500;
        return COAX_RspStatus_bad_arg;
    }
    return COAX_RspStatus_ok;
}

PSIONIC_SEC_UNUSED static coax_t_RspStatus q4_resp_store_put(Q4ResponsesStore *st,
                                                             const char *resp_id,
                                                             uint64_t salt_id,
                                                             int64_t now_ms,
                                                             int chain_depth,
                                                             const char *instructions,
                                                             size_t instructions_len,
                                                             const char *tools_json,
                                                             size_t tools_len,
                                                             const char *input_items_json,
                                                             size_t input_items_len,
                                                             const char *output_items_json,
                                                             size_t output_items_len,
                                                             const char *asst_stub_json,
                                                             size_t asst_stub_len,
                                                             const int32_t *prefix_tokens,
                                                             int n_prefix_tokens,
                                                             int effort_code,
                                                             int preserve_thinking,
                                                             int has_images) {
    if (!st || !st->initialized || !resp_id) return COAX_RspStatus_bad_arg;

    uint8_t id_hex[32];
    coax_string cs_id = { resp_id, (int64_t)strlen(resp_id) };
    coax_v_u8 hex_v = { id_hex, 32 };
    if (!rsp_parse_id_hex(cs_id, hex_v)) return COAX_RspStatus_bad_arg;

    const char *in_src = (input_items_json && input_items_len >= 2) ? input_items_json : "[]";
    size_t in_len = (input_items_json && input_items_len >= 2) ? input_items_len : 2u;
    const char *out_src = (output_items_json && output_items_len >= 2) ? output_items_json : "[]";
    size_t out_len = (output_items_json && output_items_len >= 2) ? output_items_len : 2u;
    size_t tok_bytes = (prefix_tokens && n_prefix_tokens > 0) ? ((size_t)n_prefix_tokens * sizeof(int32_t)) : 0u;
    size_t entry_bytes = instructions_len + tools_len + in_len + out_len + asst_stub_len + tok_bytes;
    if (entry_bytes == 0) entry_bytes = 4u;

    q4_mutex_lock(&st->mu);
    if (st->cfg.zdr_mode != 0) {
        q4_mutex_unlock(&st->mu);
        return COAX_RspStatus_zdr_disallows_response_store;
    }
    if (!rsp_store_advertised(st->cfg)) {
        q4_mutex_unlock(&st->mu);
        return COAX_RspStatus_not_found;
    }
    if ((int64_t)entry_bytes > st->cfg.capacity_bytes) {
        q4_mutex_unlock(&st->mu);
        return COAX_RspStatus_entry_too_large;
    }

    if (!st->meta || !st->payloads) {
        size_t meta_sz = (size_t)Q4_RESP_STORE_MAX_SLOTS * sizeof(coax_t_RspEntryMeta);
        size_t pay_sz = (size_t)Q4_RESP_STORE_MAX_SLOTS * sizeof(Q4ResponsesEntryPayload);
        coax_t_RspEntryMeta *m = (coax_t_RspEntryMeta *)calloc(Q4_RESP_STORE_MAX_SLOTS, sizeof(coax_t_RspEntryMeta));
        Q4ResponsesEntryPayload *p = (Q4ResponsesEntryPayload *)calloc(Q4_RESP_STORE_MAX_SLOTS, sizeof(Q4ResponsesEntryPayload));
        if (!m || !p) {
            free(m);
            free(p);
            q4_mutex_unlock(&st->mu);
            return COAX_RspStatus_bad_arg;
        }
        st->meta = m;
        st->payloads = p;
        st->heap_table_bytes = meta_sz + pay_sz;
    }

    Q4ResponsesEntryPayload np;
    memset(&np, 0, sizeof(np));
    if (instructions && instructions_len > 0) {
        np.instructions = q4_resp_dup_span(instructions, instructions_len);
        if (!np.instructions) goto oom_unlock;
        np.instructions_len = instructions_len;
    }
    if (tools_json && tools_len > 0) {
        np.tools_json = q4_resp_dup_span(tools_json, tools_len);
        if (!np.tools_json) goto oom_unlock;
        np.tools_len = tools_len;
    }
    np.input_items_json = q4_resp_dup_span(in_src, in_len);
    if (!np.input_items_json) goto oom_unlock;
    np.input_items_len = in_len;

    np.output_items_json = q4_resp_dup_span(out_src, out_len);
    if (!np.output_items_json) goto oom_unlock;
    np.output_items_len = out_len;

    if (asst_stub_json && asst_stub_len > 0) {
        np.asst_stub_json = q4_resp_dup_span(asst_stub_json, asst_stub_len);
        if (!np.asst_stub_json) goto oom_unlock;
        np.asst_stub_len = asst_stub_len;
    }
    if (prefix_tokens && n_prefix_tokens > 0) {
        np.prefix_tokens = (int32_t *)malloc(tok_bytes);
        if (!np.prefix_tokens) goto oom_unlock;
        memcpy(np.prefix_tokens, prefix_tokens, tok_bytes);
        np.n_prefix_tokens = n_prefix_tokens;
    }
    np.effort_code = effort_code;
    np.preserve_thinking = preserve_thinking;
    np.has_images = has_images;

    int32_t ev[Q4_RESP_STORE_MAX_SLOTS];
    coax_v_t_RspEntryMeta mv = { st->meta, Q4_RESP_STORE_MAX_SLOTS };
    coax_v_s32 evv = { ev, Q4_RESP_STORE_MAX_SLOTS };
    coax_t_RspInsertPlan plan = rsp_lru_plan_insert(
        st->cfg, mv, st->used_bytes, st->lru_tick,
        now_ms >= 0 ? now_ms : 0, hex_v, salt_id,
        (int64_t)entry_bytes, (int64_t)(chain_depth >= 1 ? chain_depth : 1), evv);

    if (plan.status != COAX_RspStatus_ok || plan.slot < 0 || plan.slot >= Q4_RESP_STORE_MAX_SLOTS) {
        q4_resp_payload_zero_free(st, &np);
        q4_mutex_unlock(&st->mu);
        return plan.status;
    }

    if (plan.evicted_count > 0) {
        q4_resp_store_evict_slots_locked(st, ev, plan.evicted_count);
    }
    q4_resp_payload_zero_free(st, &st->payloads[plan.slot]);
    st->payloads[plan.slot] = np;
    st->used_bytes = plan.next_used_bytes;
    st->lru_tick = plan.next_tick;
    q4_mutex_unlock(&st->mu);
    return COAX_RspStatus_ok;

oom_unlock:
    q4_resp_payload_zero_free(st, &np);
    q4_mutex_unlock(&st->mu);
    return COAX_RspStatus_bad_arg;
}

typedef struct {
    char       *id;
    const char *raw_beg;
    size_t      raw_len;
} Q4RespItemIdRef;

typedef struct {
    Q4RespItemIdRef *items;
    size_t           count;
    size_t           cap;
} Q4RespItemIdTable;

PSIONIC_SEC_UNUSED static void q4_resp_id_table_free(Q4RespItemIdTable *tb) {
    if (!tb) return;
    for (size_t i = 0; i < tb->count; i++) free(tb->items[i].id);
    free(tb->items);
    memset(tb, 0, sizeof(*tb));
}

PSIONIC_SEC_UNUSED static int q4_resp_id_table_collect_array(Q4RespItemIdTable *tb,
                                                             const char *arr_json,
                                                             size_t arr_len) {
    if (!tb || !arr_json || arr_len < 2) return 0;
    const char *end = arr_json + arr_len;
    const char *p = js_skip_ws(arr_json, end);
    if (p >= end || *p != '[') return 0;
    p++;
    while (p < end) {
        p = js_skip_ws(p, end);
        if (p >= end || *p == ']') break;
        const char *el_end = js_skip_value(p, end);
        if (!el_end) return -1;
        if (*p == '{') {
            char *id = js_get_str_alloc(p, el_end, "id");
            if (id && id[0]) {
                int replaced = 0;
                for (size_t k = 0; k < tb->count; k++) {
                    if (strcmp(tb->items[k].id, id) == 0) {
                        free(tb->items[k].id);
                        tb->items[k].id = id;
                        tb->items[k].raw_beg = p;
                        tb->items[k].raw_len = (size_t)(el_end - p);
                        replaced = 1;
                        break;
                    }
                }
                if (!replaced) {
                    if (tb->count >= tb->cap) {
                        size_t ncap = tb->cap ? (tb->cap * 2u) : 32u;
                        Q4RespItemIdRef *ni = (Q4RespItemIdRef *)realloc(tb->items, ncap * sizeof(Q4RespItemIdRef));
                        if (!ni) { free(id); return -1; }
                        tb->items = ni;
                        tb->cap = ncap;
                    }
                    tb->items[tb->count].id = id;
                    tb->items[tb->count].raw_beg = p;
                    tb->items[tb->count].raw_len = (size_t)(el_end - p);
                    tb->count++;
                }
            } else {
                free(id);
            }
        }
        p = js_skip_ws(el_end, end);
        if (p < end && *p == ',') p++;
    }
    return 0;
}

PSIONIC_SEC_UNUSED static const Q4RespItemIdRef *q4_resp_id_table_find(const Q4RespItemIdTable *tb,
                                                                       const char *want_id) {
    if (!tb || !want_id || !want_id[0]) return NULL;
    for (size_t i = 0; i < tb->count; i++) {
        if (strcmp(tb->items[i].id, want_id) == 0) return &tb->items[i];
    }
    return NULL;
}

PSIONIC_SEC_UNUSED static int q4_resp_charge_item_budget(int64_t *io_bytes,
                                                         int64_t *io_items,
                                                         size_t item_len,
                                                         int compaction_depth,
                                                         char *err_code, size_t code_cap,
                                                         char *err_msg, size_t msg_cap) {
    coax_t_RspStatus st = rsp_check_expand_step(*io_bytes, *io_items, (int64_t)item_len, (int64_t)compaction_depth);
    if (st == COAX_RspStatus_ok) {
        *io_bytes += (int64_t)item_len;
        *io_items += 1;
        return 0;
    }
    if (st == COAX_RspStatus_chain_depth_exceeded) {
        snprintf(err_code, code_cap, "compaction_depth_exceeded");
        snprintf(err_msg, msg_cap, "compaction nesting exceeds maximum depth");
    } else {
        snprintf(err_code, code_cap, "expanded_input_too_large");
        snprintf(err_msg, msg_cap, "expanded input exceeds maximum item or byte limit");
    }
    return -1;
}

PSIONIC_SEC_UNUSED static int q4_resp_append_json_elem(Buf *arr_body, int *io_count,
                                                       const char *raw, size_t raw_len) {
    if ((*io_count) > 0) {
        if (buf_adds(arr_body, ",") != 0) return -1;
    }
    if (buf_add(arr_body, raw, raw_len) != 0) return -1;
    (*io_count)++;
    return 0;
}

PSIONIC_SEC_UNUSED static int q4_resp_resolve_items_recursive(const char *arr_beg,
                                                              const char *arr_end,
                                                              const Q4RespItemIdTable *ids,
                                                              const char *resp_hex,
                                                              int depth,
                                                              int64_t *io_bytes,
                                                              int64_t *io_items,
                                                              Buf *out_elems,
                                                              int *io_out_count,
                                                              int *io_all_tool_outputs,
                                                              char **io_compact_instr,
                                                              char *err_code, size_t code_cap,
                                                              char *err_msg, size_t msg_cap) {
    coax_t_RspStatus dst = rsp_check_expand_step(*io_bytes, *io_items, 0, (int64_t)depth);
    if (dst != COAX_RspStatus_ok) {
        snprintf(err_code, code_cap, "compaction_depth_exceeded");
        snprintf(err_msg, msg_cap, "compaction nesting exceeds maximum depth");
        return -1;
    }
    const char *p = js_skip_ws(arr_beg, arr_end);
    if (p >= arr_end || *p != '[') {
        snprintf(err_code, code_cap, "invalid_input");
        snprintf(err_msg, msg_cap, "'input' must be a string or JSON array of item objects");
        return -1;
    }
    p++;
    int local_idx = 0;
    while (p < arr_end) {
        p = js_skip_ws(p, arr_end);
        if (p >= arr_end || *p == ']') break;
        const char *el_end = js_skip_value(p, arr_end);
        if (!el_end || *p != '{') {
            snprintf(err_code, code_cap, "invalid_input");
            snprintf(err_msg, msg_cap, "each input item must be a JSON object");
            return -1;
        }
        char *tp = js_get_str_alloc(p, el_end, "type");
        if (tp && strcmp(tp, "compaction") == 0) {
            free(tp);
            if (io_all_tool_outputs) *io_all_tool_outputs = 0;
            size_t enc_len = 0;
            const char *ev0 = NULL, *ev1 = NULL;
            if (!js_obj_get(p, el_end, "encrypted_content", &ev0, &ev1) || *ev0 != '"') {
                snprintf(err_code, code_cap, "invalid_compaction");
                snprintf(err_msg, msg_cap, "compaction item requires string 'encrypted_content'");
                return -1;
            }
            char *enc = js_unescape_string(ev0, ev1, &enc_len);
            if (!enc || enc_len == 0) {
                free(enc);
                snprintf(err_code, code_cap, "invalid_compaction");
                snprintf(err_msg, msg_cap, "compaction item 'encrypted_content' is empty or invalid");
                return -1;
            }
            const char *enc_end = enc + enc_len;
            const char *ep0 = js_skip_ws(enc, enc_end);
            const char *ep1 = (ep0 < enc_end && *ep0 == '{') ? js_skip_value(ep0, enc_end) : NULL;
            const char *in0 = NULL, *in1 = NULL;
            if (!ep1 || js_skip_ws(ep1, enc_end) != enc_end || !js_obj_get(ep0, ep1, "input", &in0, &in1) ||
                *js_skip_ws(in0, in1) != '[') {
                free(enc);
                snprintf(err_code, code_cap, "invalid_compaction");
                snprintf(err_msg, msg_cap, "compaction item 'encrypted_content' is not decodable");
                return -1;
            }
            if (io_compact_instr && !*io_compact_instr) {
                char *ci = js_get_str_alloc(ep0, ep1, "instructions");
                if (ci && ci[0]) *io_compact_instr = ci;
                else free(ci);
            }
            int rrc = q4_resp_resolve_items_recursive(
                in0, in1, ids, resp_hex, depth + 1,
                io_bytes, io_items, out_elems, io_out_count, io_all_tool_outputs, io_compact_instr,
                err_code, code_cap, err_msg, msg_cap);
            free(enc);
            if (rrc != 0) return -1;
        } else if (tp && strcmp(tp, "item_reference") == 0) {
            free(tp);
            if (io_all_tool_outputs) *io_all_tool_outputs = 0;
            char *ref_id = js_get_str_alloc(p, el_end, "id");
            if (!ref_id || !ref_id[0]) {
                free(ref_id);
                snprintf(err_code, code_cap, "invalid_item_reference");
                snprintf(err_msg, msg_cap, "item_reference requires a non-empty string 'id'");
                return -1;
            }
            const Q4RespItemIdRef *found = q4_resp_id_table_find(ids, ref_id);
            if (!found) {
                snprintf(err_code, code_cap, "unknown_item_reference");
                snprintf(err_msg, msg_cap, "Unknown item_reference id '%s'", ref_id);
                free(ref_id);
                return -1;
            }
            free(ref_id);
            if (q4_resp_charge_item_budget(io_bytes, io_items, found->raw_len, depth,
                                           err_code, code_cap, err_msg, msg_cap) != 0) {
                return -1;
            }
            if (q4_resp_append_json_elem(out_elems, io_out_count, found->raw_beg, found->raw_len) != 0) {
                return -1;
            }
        } else {
            int is_tool_out = (tp && (strcmp(tp, "function_call_output") == 0 ||
                                      strcmp(tp, "custom_tool_call_output") == 0));
            if (!is_tool_out && io_all_tool_outputs) *io_all_tool_outputs = 0;

            size_t item_len = (size_t)(el_end - p);
            if (q4_resp_charge_item_budget(io_bytes, io_items, item_len + 64u, depth,
                                           err_code, code_cap, err_msg, msg_cap) != 0) {
                free(tp);
                return -1;
            }
            const char *id0 = NULL, *id1 = NULL;
            int has_id = js_obj_get(p, el_end, "id", &id0, &id1) && id0 && *id0 == '"';
            if (!has_id && !is_tool_out && !(tp && (strcmp(tp, "function_call") == 0 || strcmp(tp, "custom_tool_call") == 0))) {
                Buf wrapped = {0};
                buf_addf(&wrapped, "{\"id\":\"in_%s_%d_%d\",", resp_hex ? resp_hex : "0", depth, local_idx);
                buf_add(&wrapped, p + 1, (size_t)(el_end - (p + 1)));
                int arc = q4_resp_append_json_elem(out_elems, io_out_count, wrapped.data, wrapped.len);
                buf_free(&wrapped);
                if (arc != 0) { free(tp); return -1; }
            } else {
                if (q4_resp_append_json_elem(out_elems, io_out_count, p, item_len) != 0) {
                    free(tp);
                    return -1;
                }
            }
            free(tp);
        }
        local_idx++;
        p = js_skip_ws(el_end, arr_end);
        if (p < arr_end && *p == ',') p++;
    }
    return 0;
}

PSIONIC_SEC_UNUSED static int q4_resp_parse_tri_bool_strict(const char *body, const char *end,
                                                            const char *key, int *out_tri) {
    const char *v0 = NULL, *v1 = NULL;
    if (!js_obj_get(body, end, key, &v0, &v1)) {
        *out_tri = -1;
        return 0;
    }
    v0 = js_skip_ws(v0, v1);
    size_t n = (size_t)(v1 - v0);
    if (n == 4 && memcmp(v0, "null", 4) == 0)  { *out_tri = -1; return 0; }
    if (n == 4 && memcmp(v0, "true", 4) == 0)  { *out_tri = 1;  return 0; }
    if (n == 5 && memcmp(v0, "false", 5) == 0) { *out_tri = 0;  return 0; }
    return -1;
}

PSIONIC_SEC_UNUSED static void q4_expanded_responses_req_free(Q4ResponsesStore *st,
                                                              Q4ExpandedResponsesReq *ex) {
    if (!ex) return;
    free(ex->effective_instructions);
    buf_free(&ex->expanded_input_json);
    buf_free(&ex->delta_input_json);
    q4_resp_payload_zero_free(st, &ex->prev_copy);
    memset(ex, 0, sizeof(*ex));
}

PSIONIC_SEC_UNUSED static int q4_resp_expand_request(Q4ResponsesStore *st,
                                                     const char *body,
                                                     const char *body_end,
                                                     uint64_t req_salt_id,
                                                     int64_t now_ms,
                                                     const char *new_resp_id,
                                                     int is_compact,
                                                     Q4ExpandedResponsesReq *out) {
    memset(out, 0, sizeof(*out));
    out->http_status = 200;

    const char *b0 = js_skip_ws(body, body_end);
    if (!b0 || b0 >= body_end || *b0 != '{') {
        out->http_status = 400;
        snprintf(out->err_code, sizeof(out->err_code), "invalid_json");
        snprintf(out->err_msg, sizeof(out->err_msg), "request body must be a JSON object");
        return -1;
    }

    int store_tri = -1;
    if (q4_resp_parse_tri_bool_strict(body, body_end, "store", &store_tri) != 0) {
        out->http_status = 400;
        snprintf(out->err_code, sizeof(out->err_code), "invalid_parameter");
        snprintf(out->err_param, sizeof(out->err_param), "store");
        snprintf(out->err_msg, sizeof(out->err_msg), "'store' must be boolean or null");
        return -1;
    }

    int bg_tri = -1;
    if (q4_resp_parse_tri_bool_strict(body, body_end, "background", &bg_tri) != 0) {
        out->http_status = 400;
        snprintf(out->err_code, sizeof(out->err_code), "invalid_parameter");
        snprintf(out->err_param, sizeof(out->err_param), "background");
        snprintf(out->err_msg, sizeof(out->err_msg), "'background' must be boolean or null");
        return -1;
    }

    char *prev_id = NULL;
    int has_prev = 0;
    const char *pv0 = NULL, *pv1 = NULL;
    if (js_obj_get(body, body_end, "previous_response_id", &pv0, &pv1)) {
        pv0 = js_skip_ws(pv0, pv1);
        size_t pvn = (size_t)(pv1 - pv0);
        if (!(pvn == 4 && memcmp(pv0, "null", 4) == 0)) {
            if (*pv0 != '"') {
                out->http_status = 400;
                snprintf(out->err_code, sizeof(out->err_code), "invalid_parameter");
                snprintf(out->err_param, sizeof(out->err_param), "previous_response_id");
                snprintf(out->err_msg, sizeof(out->err_msg), "'previous_response_id' must be a string or null");
                return -1;
            }
            prev_id = js_unescape_string(pv0, pv1, NULL);
            if (prev_id && prev_id[0]) has_prev = 1;
        }
    }

    coax_t_RspConfig cfg = st ? st->cfg : rsp_make_config(1, 0);
    coax_t_RspAdmission adm = rsp_admit_request(
        cfg, (int64_t)store_tri, has_prev != 0, bg_tri == 1, is_compact != 0);
    if (adm.status != COAX_RspStatus_ok) {
        out->http_status = (int)adm.http_status;
        if (adm.status == COAX_RspStatus_background_unsupported) {
            snprintf(out->err_code, sizeof(out->err_code), "background_responses_unsupported");
            snprintf(out->err_param, sizeof(out->err_param), "background");
            snprintf(out->err_msg, sizeof(out->err_msg), "background=true is not supported on /v1/responses");
        } else if (adm.status == COAX_RspStatus_zdr_disallows_response_store) {
            snprintf(out->err_code, sizeof(out->err_code), "zdr_disallows_response_store");
            snprintf(out->err_param, sizeof(out->err_param), "%s",
                     has_prev ? "previous_response_id" : (is_compact ? "compact" : "store"));
            snprintf(out->err_msg, sizeof(out->err_msg),
                     "--zdr disallows /v1/responses storage, previous_response_id chaining, and compaction");
        } else {
            snprintf(out->err_code, sizeof(out->err_code), "invalid_request_error");
            snprintf(out->err_msg, sizeof(out->err_msg), "request rejected by responses store policy");
        }
        free(prev_id);
        return -1;
    }

    out->will_store = adm.will_store ? 1 : 0;
    out->has_prev = has_prev;
    out->chain_depth = 1;

    Q4RespItemIdTable id_table;
    memset(&id_table, 0, sizeof(id_table));
    int64_t used_bytes = 0;
    int64_t used_items = 0;
    Buf all_elems = {0};
    int total_count = 0;

    if (has_prev) {
        int prev_depth = 0;
        int lk_http = 404;
        coax_t_RspStatus lkst = q4_resp_store_lookup_copy(
            st, prev_id, req_salt_id, now_ms, &out->prev_copy, &prev_depth, &lk_http);
        if (lkst != COAX_RspStatus_ok) {
            out->http_status = lk_http;
            if (lkst == COAX_RspStatus_not_found) {
                snprintf(out->err_code, sizeof(out->err_code), "response_not_found");
                snprintf(out->err_param, sizeof(out->err_param), "previous_response_id");
                snprintf(out->err_msg, sizeof(out->err_msg), "Previous response with id '%s' not found.", prev_id);
            } else if (lkst == COAX_RspStatus_chain_depth_exceeded) {
                snprintf(out->err_code, sizeof(out->err_code), "chain_depth_exceeded");
                snprintf(out->err_param, sizeof(out->err_param), "previous_response_id");
                snprintf(out->err_msg, sizeof(out->err_msg), "previous_response_id chain exceeds maximum depth (%d)",
                         (int)cfg.max_chain_depth);
            } else if (lkst == COAX_RspStatus_zdr_disallows_response_store) {
                snprintf(out->err_code, sizeof(out->err_code), "zdr_disallows_response_store");
                snprintf(out->err_param, sizeof(out->err_param), "previous_response_id");
                snprintf(out->err_msg, sizeof(out->err_msg), "--zdr disallows previous_response_id chaining");
            } else {
                snprintf(out->err_code, sizeof(out->err_code), "server_error");
                snprintf(out->err_msg, sizeof(out->err_msg), "failed to load previous response");
            }
            free(prev_id);
            q4_resp_id_table_free(&id_table);
            buf_free(&all_elems);
            return -1;
        }
        out->chain_depth = prev_depth + 1;

        if (q4_resp_id_table_collect_array(&id_table, out->prev_copy.input_items_json, out->prev_copy.input_items_len) != 0 ||
            q4_resp_id_table_collect_array(&id_table, out->prev_copy.output_items_json, out->prev_copy.output_items_len) != 0) {
            out->http_status = 500;
            snprintf(out->err_code, sizeof(out->err_code), "server_error");
            snprintf(out->err_msg, sizeof(out->err_msg), "out of memory indexing previous response items");
            free(prev_id);
            q4_resp_id_table_free(&id_table);
            buf_free(&all_elems);
            return -1;
        }

        const char *srcs[2] = { out->prev_copy.input_items_json, out->prev_copy.output_items_json };
        size_t lens[2] = { out->prev_copy.input_items_len, out->prev_copy.output_items_len };
        for (int si = 0; si < 2; si++) {
            if (!srcs[si] || lens[si] < 2) continue;
            const char *ae = srcs[si] + lens[si];
            const char *ap = js_skip_ws(srcs[si], ae);
            if (ap < ae && *ap == '[') {
                ap++;
                while (ap < ae) {
                    ap = js_skip_ws(ap, ae);
                    if (ap >= ae || *ap == ']') break;
                    const char *ee = js_skip_value(ap, ae);
                    if (!ee) break;
                    size_t elen = (size_t)(ee - ap);
                    if (q4_resp_charge_item_budget(&used_bytes, &used_items, elen, 0,
                                                   out->err_code, sizeof(out->err_code),
                                                   out->err_msg, sizeof(out->err_msg)) != 0) {
                        out->http_status = 400;
                        snprintf(out->err_param, sizeof(out->err_param), "previous_response_id");
                        free(prev_id);
                        q4_resp_id_table_free(&id_table);
                        buf_free(&all_elems);
                        return -1;
                    }
                    (void)q4_resp_append_json_elem(&all_elems, &total_count, ap, elen);
                    ap = js_skip_ws(ee, ae);
                    if (ap < ae && *ap == ',') ap++;
                }
            }
        }
    }
    free(prev_id);

    const char *resp_hex = (new_resp_id && strncmp(new_resp_id, "resp_", 5) == 0) ? (new_resp_id + 5) : "0";
    Buf delta_elems = {0};
    int delta_count = 0;
    int all_tool_outs = 1;
    char *compact_instr = NULL;

    const char *in0 = NULL, *in1 = NULL;
    if (!js_obj_get(body, body_end, "input", &in0, &in1)) {
        if (!is_compact && !has_prev) {
            out->http_status = 400;
            snprintf(out->err_code, sizeof(out->err_code), "missing_required_parameter");
            snprintf(out->err_param, sizeof(out->err_param), "input");
            snprintf(out->err_msg, sizeof(out->err_msg), "missing required field 'input'");
            q4_resp_id_table_free(&id_table);
            buf_free(&all_elems);
            buf_free(&delta_elems);
            return -1;
        }
        all_tool_outs = 0;
    } else {
        in0 = js_skip_ws(in0, in1);
        size_t inn = (size_t)(in1 - in0);
        if (inn == 4 && memcmp(in0, "null", 4) == 0) {
            all_tool_outs = 0;
            if (!is_compact && !has_prev) {
                out->http_status = 400;
                snprintf(out->err_code, sizeof(out->err_code), "invalid_input");
                snprintf(out->err_param, sizeof(out->err_param), "input");
                snprintf(out->err_msg, sizeof(out->err_msg), "input must be string or array");
                q4_resp_id_table_free(&id_table);
                buf_free(&all_elems);
                buf_free(&delta_elems);
                return -1;
            }
        } else if (*in0 == '"') {
            all_tool_outs = 0;
            Buf one = {0};
            buf_addf(&one, "{\"id\":\"in_%s_str\",\"type\":\"message\",\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":",
                     resp_hex);
            buf_add(&one, in0, inn);
            buf_adds(&one, "}]}");
            if (q4_resp_charge_item_budget(&used_bytes, &used_items, one.len, 0,
                                           out->err_code, sizeof(out->err_code),
                                           out->err_msg, sizeof(out->err_msg)) != 0) {
                out->http_status = 400;
                snprintf(out->err_param, sizeof(out->err_param), "input");
                buf_free(&one);
                q4_resp_id_table_free(&id_table);
                buf_free(&all_elems);
                buf_free(&delta_elems);
                return -1;
            }
            (void)q4_resp_append_json_elem(&delta_elems, &delta_count, one.data, one.len);
            buf_free(&one);
        } else if (*in0 == '[') {
            if (q4_resp_resolve_items_recursive(in0, in1, &id_table, resp_hex, 0,
                                                &used_bytes, &used_items,
                                                &delta_elems, &delta_count, &all_tool_outs, &compact_instr,
                                                out->err_code, sizeof(out->err_code),
                                                out->err_msg, sizeof(out->err_msg)) != 0) {
                out->http_status = 400;
                snprintf(out->err_param, sizeof(out->err_param), "input");
                free(compact_instr);
                q4_resp_id_table_free(&id_table);
                buf_free(&all_elems);
                buf_free(&delta_elems);
                return -1;
            }
        } else {
            out->http_status = 400;
            snprintf(out->err_code, sizeof(out->err_code), "invalid_input");
            snprintf(out->err_param, sizeof(out->err_param), "input");
            snprintf(out->err_msg, sizeof(out->err_msg), "input must be string or array");
            free(compact_instr);
            q4_resp_id_table_free(&id_table);
            buf_free(&all_elems);
            buf_free(&delta_elems);
            return -1;
        }
    }

    q4_resp_id_table_free(&id_table);

    if (delta_count > 0 && delta_elems.len > 0) {
        if (total_count > 0) buf_adds(&all_elems, ",");
        buf_add(&all_elems, delta_elems.data, delta_elems.len);
        total_count += delta_count;
    }

    buf_adds(&out->expanded_input_json, "[");
    if (all_elems.len > 0) buf_add(&out->expanded_input_json, all_elems.data, all_elems.len);
    buf_adds(&out->expanded_input_json, "]");
    buf_free(&all_elems);

    buf_adds(&out->delta_input_json, "[");
    if (delta_elems.len > 0) buf_add(&out->delta_input_json, delta_elems.data, delta_elems.len);
    buf_adds(&out->delta_input_json, "]");
    buf_free(&delta_elems);

    out->delta_is_tool_only = (has_prev && delta_count > 0 && all_tool_outs) ? 1 : 0;

    char *req_instr = js_get_str_alloc(body, body_end, "instructions");
    if (req_instr) {
        out->effective_instructions = req_instr;
        out->effective_instructions_len = strlen(req_instr);
        free(compact_instr);
    } else if (has_prev && out->prev_copy.instructions && out->prev_copy.instructions_len > 0) {
        out->effective_instructions = q4_resp_dup_span(out->prev_copy.instructions, out->prev_copy.instructions_len);
        out->effective_instructions_len = out->effective_instructions ? out->prev_copy.instructions_len : 0;
        free(compact_instr);
    } else if (compact_instr) {
        out->effective_instructions = compact_instr;
        out->effective_instructions_len = strlen(compact_instr);
    }

    return 0;
}

/* Formats canonical `/v1/responses` output items array `[...]` and optional assistant tool-call ID stub
   from parsed `full_reason`, `full_content`, and `full_tools` (where `full_tools` contains Chat Completions
   `{"id":"call_...","type":"function","function":{"name":...,"arguments":...}}` elements). */
PSIONIC_SEC_UNUSED static void q4_resp_format_output_items(const char *resp_id,
                                                           const Buf *full_reason,
                                                           const Buf *full_content,
                                                           int has_nonws_content,
                                                           const Buf *full_tools,
                                                           int tool_idx,
                                                           int max_tok,
                                                           Buf *out_items_json,
                                                           Buf *out_asst_stub_json) {
    const char *hex = (resp_id && strncmp(resp_id, "resp_", 5) == 0) ? (resp_id + 5) : (resp_id ? resp_id : "0");
    buf_adds(out_items_json, "[");
    int count = 0;

    if (full_reason && full_reason->len > 0) {
        buf_addf(out_items_json,
                 "{\"id\":\"rs_%s\",\"type\":\"reasoning\",\"status\":\"completed\",\"summary\":[{\"type\":\"summary_text\",\"text\":",
                 hex);
        buf_add_json_str(out_items_json, full_reason->data, full_reason->len);
        buf_adds(out_items_json, "}]}");
        count++;
    }

    if (has_nonws_content || (tool_idx == 0 && max_tok > 0)) {
        if (count++ > 0) buf_adds(out_items_json, ",");
        buf_addf(out_items_json,
                 "{\"id\":\"msg_%s\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"completed\",\"content\":[{\"type\":\"output_text\",\"text\":",
                 hex);
        buf_add_json_str(out_items_json,
                         (has_nonws_content && full_content && full_content->data) ? full_content->data : "",
                         has_nonws_content && full_content ? full_content->len : 0u);
        buf_adds(out_items_json, "}]}");
    }

    if (tool_idx > 0 && full_tools && full_tools->data && full_tools->len > 0) {
        Buf stub_tcs = {0};
        int stub_n = 0;
        const char *p = full_tools->data;
        const char *end = full_tools->data + full_tools->len;
        int fc_i = 0;
        while (p < end) {
            p = js_skip_ws(p, end);
            if (p >= end) break;
            const char *te = js_skip_value(p, end);
            if (!te || *p != '{') break;
            char *cid = js_get_str_alloc(p, te, "id");
            const char *fn0 = NULL, *fn1 = NULL;
            char *fname = NULL;
            char *fargs = NULL;
            if (js_obj_get(p, te, "function", &fn0, &fn1) && fn0 && *fn0 == '{') {
                fname = js_get_str_alloc(fn0, fn1, "name");
                fargs = js_get_str_alloc(fn0, fn1, "arguments");
            }
            if (!fname) fname = js_get_str_alloc(p, te, "name");
            if (!fargs) fargs = js_get_str_alloc(p, te, "arguments");

            if (count++ > 0) buf_adds(out_items_json, ",");
            buf_addf(out_items_json, "{\"id\":\"fc_%s_%d\",\"type\":\"function_call\",\"status\":\"completed\",\"call_id\":",
                     hex, fc_i);
            const char *use_cid = (cid && cid[0]) ? cid : "call_0";
            buf_add_json_str(out_items_json, use_cid, strlen(use_cid));
            buf_adds(out_items_json, ",\"name\":");
            buf_add_json_str(out_items_json, fname ? fname : "", fname ? strlen(fname) : 0u);
            buf_adds(out_items_json, ",\"arguments\":");
            buf_add_json_str(out_items_json, fargs ? fargs : "{}", fargs ? strlen(fargs) : 2u);
            buf_adds(out_items_json, "}");

            if (out_asst_stub_json) {
                if (stub_n++ > 0) buf_adds(&stub_tcs, ",");
                buf_adds(&stub_tcs, "{\"id\":");
                buf_add_json_str(&stub_tcs, use_cid, strlen(use_cid));
                buf_adds(&stub_tcs, ",\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}");
            }

            free(cid);
            free(fname);
            free(fargs);
            fc_i++;
            p = js_skip_ws(te, end);
            if (p < end && *p == ',') p++;
        }
        if (out_asst_stub_json && stub_n > 0) {
            buf_adds(out_asst_stub_json, "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[");
            buf_add(out_asst_stub_json, stub_tcs.data, stub_tcs.len);
            buf_adds(out_asst_stub_json, "]}");
        }
        buf_free(&stub_tcs);
    }

    buf_adds(out_items_json, "]");
}

PSIONIC_SEC_UNUSED static const char *q4_resp_effort_label(int effort_code) {
    switch (effort_code) {
        case 0: return "off";
        case 1: return "low";
        case 2: return "high";
        case 3: return "xhigh";
        case 4: return "medium";
        default: return "high";
    }
}

/* O(\Delta L) fast path: reuses pre-tokenized `prev_copy.prefix_tokens` and encodes ONLY the delta
   `function_call_output` items against `prev_copy.asst_stub_json` so prior turns are never re-tokenized! */
PSIONIC_SEC_UNUSED static int q4_resp_try_fast_delta_tokens(const Qwen4Tokenizer *tok,
                                                            const Q4ExpandedResponsesReq *ex,
                                                            const char *tools_json,
                                                            size_t tools_len,
                                                            const Qwen4ChatOptions *copts,
                                                            int32_t **out_ids,
                                                            int *out_n_ids,
                                                            int *out_effort_code) {
    if (!tok || !ex || !ex->has_prev || !ex->delta_is_tool_only ||
        !ex->prev_copy.prefix_tokens || ex->prev_copy.n_prefix_tokens <= 0 ||
        !ex->prev_copy.asst_stub_json || ex->prev_copy.asst_stub_len == 0 ||
        ex->prev_copy.has_images || !copts || !copts->add_generation_prompt) {
        return -1;
    }

    const char *cur_instr = ex->effective_instructions ? ex->effective_instructions : "";
    size_t cur_instr_len = ex->effective_instructions_len;
    const char *prev_instr = ex->prev_copy.instructions ? ex->prev_copy.instructions : "";
    if (cur_instr_len != ex->prev_copy.instructions_len ||
        (cur_instr_len > 0 && memcmp(cur_instr, prev_instr, cur_instr_len) != 0)) {
        return -1;
    }

    const char *cur_tools = (tools_json && tools_len > 0) ? tools_json : "";
    size_t cur_tools_len = (tools_json && tools_len > 0) ? tools_len : 0u;
    const char *prev_tools = (ex->prev_copy.tools_json && ex->prev_copy.tools_len > 0) ? ex->prev_copy.tools_json : "";
    if (cur_tools_len != ex->prev_copy.tools_len ||
        (cur_tools_len > 0 && memcmp(cur_tools, prev_tools, cur_tools_len) != 0)) {
        return -1;
    }

    int cur_pres = (copts->preserve_thinking != QWEN4_TRI_FALSE) ? 1 : 0;
    if (cur_pres != ex->prev_copy.preserve_thinking) return -1;

    Buf mini_msgs = {0};
    buf_adds(&mini_msgs, "[");
    buf_add(&mini_msgs, ex->prev_copy.asst_stub_json, ex->prev_copy.asst_stub_len);

    const char *da = ex->delta_input_json.data;
    const char *da_end = da + ex->delta_input_json.len;
    const char *dp = js_skip_ws(da, da_end);
    if (!dp || dp >= da_end || *dp != '[') { buf_free(&mini_msgs); return -1; }
    dp++;
    int n_delta_tools = 0;
    while (dp < da_end) {
        dp = js_skip_ws(dp, da_end);
        if (dp >= da_end || *dp == ']') break;
        const char *el_end = js_skip_value(dp, da_end);
        if (!el_end || *dp != '{') { buf_free(&mini_msgs); return -1; }
        char *cid = js_get_str_alloc(dp, el_end, "call_id");
        if (!cid) cid = js_get_str_alloc(dp, el_end, "id");
        const char *ov0 = NULL, *ov1 = NULL;
        buf_adds(&mini_msgs, ",{\"role\":\"tool\"");
        if (cid && cid[0]) {
            buf_adds(&mini_msgs, ",\"tool_call_id\":");
            buf_add_json_str(&mini_msgs, cid, strlen(cid));
        }
        buf_adds(&mini_msgs, ",\"content\":");
        if (js_obj_get(dp, el_end, "output", &ov0, &ov1)) {
            ov0 = js_skip_ws(ov0, ov1);
            if (ov0 < ov1 && *ov0 == '"') {
                buf_add(&mini_msgs, ov0, (size_t)(ov1 - ov0));
            } else {
                buf_adds(&mini_msgs, "\"\"");
            }
        } else {
            buf_adds(&mini_msgs, "\"\"");
        }
        buf_adds(&mini_msgs, "}");
        free(cid);
        n_delta_tools++;
        dp = js_skip_ws(el_end, da_end);
        if (dp < da_end && *dp == ',') dp++;
    }
    buf_adds(&mini_msgs, "]");
    if (n_delta_tools <= 0) { buf_free(&mini_msgs); return -1; }

    int32_t *delta_ids = NULL;
    size_t n_delta = 0;
    int delta_eff = 0;
    char derr[256] = {0};
    int rc = qwen4_encode_chat_tokens(tok, mini_msgs.data, mini_msgs.len, NULL, 0,
                                      copts, &delta_ids, NULL, &n_delta, &delta_eff, derr, sizeof(derr));
    buf_free(&mini_msgs);
    if (rc != QWEN4_OK || !delta_ids || delta_eff != ex->prev_copy.effort_code) {
        free(delta_ids);
        return -1;
    }

    /* Skip synthesized system block (1st <|im_end|>\n) and assistant stub (2nd <|im_end|>\n) */
    size_t tool_off = 0;
    int im_ends = 0;
    for (size_t k = 0; k < n_delta; k++) {
        if (delta_ids[k] == QWEN4_TOK_IM_END) {
            im_ends++;
            if (im_ends == 2) {
                tool_off = k + 1u;
                while (tool_off < n_delta && delta_ids[tool_off] != QWEN4_TOK_IM_START) tool_off++;
                break;
            }
        }
    }
    if (im_ends < 2 || tool_off >= n_delta || delta_ids[tool_off] != QWEN4_TOK_IM_START) {
        free(delta_ids);
        return -1;
    }

    size_t suf_n = n_delta - tool_off;
    size_t total = (size_t)ex->prev_copy.n_prefix_tokens + suf_n;
    int32_t *comb = (int32_t *)malloc(total * sizeof(int32_t));
    if (!comb) {
        free(delta_ids);
        return -1;
    }
    memcpy(comb, ex->prev_copy.prefix_tokens, (size_t)ex->prev_copy.n_prefix_tokens * sizeof(int32_t));
    memcpy(comb + ex->prev_copy.n_prefix_tokens, delta_ids + tool_off, suf_n * sizeof(int32_t));
    free(delta_ids);

    *out_ids = comb;
    *out_n_ids = (int)total;
    *out_effort_code = delta_eff;
    return 0;
}

/* Extracts canonical Qwen4 prefix tokens `[prompt_without_gen_prompt ++ canonical_assistant_turn]`
   for storing in `Q4ResponsesStore` so subsequent `previous_response_id` turns skip re-tokenization. */
PSIONIC_SEC_UNUSED static int q4_resp_build_stored_prefix_tokens(const Qwen4Tokenizer *tok,
                                                                 const int32_t *prompt_ids,
                                                                 int n_prompt_ids,
                                                                 int effort_code,
                                                                 const Buf *full_reason,
                                                                 const Buf *full_content,
                                                                 int has_nonws_content,
                                                                 const Buf *full_tools,
                                                                 int tool_idx,
                                                                 int32_t **out_tokens,
                                                                 int *out_n_tokens) {
    *out_tokens = NULL;
    *out_n_tokens = 0;
    if (!tok || !prompt_ids || n_prompt_ids < 4) return -1;

    /* Strip generation prompt `<|im_start|>assistant\n<think>[</think>]` at tail of `prompt_ids` */
    int base_len = -1;
    int scan_lo = (n_prompt_ids > 24) ? (n_prompt_ids - 24) : 0;
    for (int i = n_prompt_ids - 1; i >= scan_lo; i--) {
        if (prompt_ids[i] == QWEN4_TOK_IM_START) {
            base_len = i;
            break;
        }
    }
    if (base_len <= 0) return -1;

    Buf one_msg = {0};
    buf_adds(&one_msg, "[{\"role\":\"assistant\",\"content\":");
    if (has_nonws_content || tool_idx == 0) {
        buf_add_json_str(&one_msg,
                         (has_nonws_content && full_content && full_content->data) ? full_content->data : "",
                         has_nonws_content && full_content ? full_content->len : 0u);
    } else {
        buf_adds(&one_msg, "null");
    }
    if (full_reason && full_reason->len > 0) {
        buf_adds(&one_msg, ",\"reasoning_content\":");
        buf_add_json_str(&one_msg, full_reason->data, full_reason->len);
    }
    if (tool_idx > 0 && full_tools && full_tools->data && full_tools->len > 0) {
        buf_addf(&one_msg, ",\"tool_calls\":[%s]", full_tools->data);
    }
    buf_adds(&one_msg, "}]");

    Qwen4ChatOptions copts = qwen4_chat_options_default();
    copts.add_generation_prompt = 0;
    copts.reasoning_effort = q4_resp_effort_label(effort_code);
    int32_t *one_ids = NULL;
    size_t n_one = 0;
    int one_eff = 0;
    char terr[256] = {0};
    int rc = qwen4_encode_chat_tokens(tok, one_msg.data, one_msg.len, NULL, 0,
                                      &copts, &one_ids, NULL, &n_one, &one_eff, terr, sizeof(terr));
    buf_free(&one_msg);
    if (rc != QWEN4_OK || !one_ids || n_one < 5) {
        free(one_ids);
        return -1;
    }

    /* Skip synthesized system block `<|im_start|>system\n...<|im_end|>\n` to start at `<|im_start|>assistant\n` */
    size_t asst_off = 0;
    for (size_t k = 0; k < n_one; k++) {
        if (one_ids[k] == QWEN4_TOK_IM_END) {
            asst_off = k + 1u;
            while (asst_off < n_one && one_ids[asst_off] != QWEN4_TOK_IM_START) asst_off++;
            break;
        }
    }
    if (asst_off == 0 || asst_off >= n_one || one_ids[asst_off] != QWEN4_TOK_IM_START) {
        free(one_ids);
        return -1;
    }

    size_t suf_n = n_one - asst_off;
    size_t total = (size_t)base_len + suf_n;
    int32_t *comb = (int32_t *)malloc(total * sizeof(int32_t));
    if (!comb) {
        free(one_ids);
        return -1;
    }
    memcpy(comb, prompt_ids, (size_t)base_len * sizeof(int32_t));
    memcpy(comb + base_len, one_ids + asst_off, suf_n * sizeof(int32_t));
    free(one_ids);

    *out_tokens = comb;
    *out_n_tokens = (int)total;
    return 0;
}

/* Appends bounded UTF-8-safe truncated text snippet into `dst` (at most `max_bytes`). */
PSIONIC_SEC_UNUSED static void q4_resp_append_bounded_snippet(Buf *dst, const char *s, size_t len, size_t max_bytes) {
    if (!dst || !s || len == 0 || max_bytes == 0) return;
    size_t take = (len <= max_bytes) ? len : max_bytes;
    while (take > 0 && take < len && ((unsigned char)s[take] & 0xC0u) == 0x80u) {
        take--;
    }
    for (size_t i = 0; i < take; i++) {
        char c = s[i];
        if (c == '\n' || c == '\r' || c == '\t') c = ' ';
        buf_add(dst, &c, 1);
    }
    if (take < len) buf_adds(dst, "...");
}

PSIONIC_SEC_UNUSED static void q4_resp_extract_item_plain_text(const char *obj, const char *obj_end, Buf *out_txt) {
    const char *cv0 = NULL, *cv1 = NULL;
    if (js_obj_get(obj, obj_end, "content", &cv0, &cv1)) {
        cv0 = js_skip_ws(cv0, cv1);
        if (cv0 < cv1 && *cv0 == '"') {
            size_t n = 0;
            char *s = js_unescape_string(cv0, cv1, &n);
            if (s) { buf_add(out_txt, s, n); free(s); }
            return;
        }
        if (cv0 < cv1 && *cv0 == '[') {
            const char *p = cv0 + 1;
            while (p < cv1) {
                p = js_skip_ws(p, cv1);
                if (p >= cv1 || *p == ']') break;
                const char *ee = js_skip_value(p, cv1);
                if (!ee) break;
                if (*p == '{') {
                    char *t = js_get_str_alloc(p, ee, "text");
                    if (t) {
                        if (out_txt->len > 0) buf_adds(out_txt, " ");
                        buf_adds(out_txt, t);
                        free(t);
                    }
                }
                p = js_skip_ws(ee, cv1);
                if (p < cv1 && *p == ',') p++;
            }
        }
    }
}

/* Deterministic `POST /v1/responses/compact` builder:
   - Expands `previous_response_id` (enforcing `--zdr` 400 lockout and tenant `salt_id` 404 isolation),
     `item_reference`, and nested `compaction` items.
   - Preserves leading `system`/`developer` message items and the recent intact turn window (`keep_recent`,
     never splitting a `function_call` from its matching `function_call_output`).
   - Compacts older items into a bounded summary message (`<= Q4_RESP_COMPACT_SUMMARY_MAX` bytes) wrapped
     in a canonical `{"type":"compaction","id":"comp_<32-hex>","encrypted_content":...}` output item. */
PSIONIC_SEC_UNUSED static int q4_resp_build_compaction_json(Q4ResponsesStore *st,
                                                            const Qwen4Tokenizer *tok,
                                                            const char *body,
                                                            const char *body_end,
                                                            uint64_t req_salt_id,
                                                            int64_t now_ms,
                                                            Buf *out_json,
                                                            int *out_http_status,
                                                            char *err_code, size_t code_cap,
                                                            char *err_param, size_t param_cap,
                                                            char *err_msg, size_t msg_cap) {
    *out_http_status = 200;
    err_code[0] = '\0';
    err_param[0] = '\0';
    err_msg[0] = '\0';

    char cmpct_id[48], comp_item_id[48], tmp_resp_id[48];
    q4_resp_gen_id("cmpct_", cmpct_id, sizeof(cmpct_id));
    q4_resp_gen_id("comp_", comp_item_id, sizeof(comp_item_id));
    q4_resp_gen_id("resp_", tmp_resp_id, sizeof(tmp_resp_id));

    Q4ExpandedResponsesReq ex;
    if (q4_resp_expand_request(st, body, body_end, req_salt_id, now_ms, tmp_resp_id, 1, &ex) != 0) {
        *out_http_status = ex.http_status;
        snprintf(err_code, code_cap, "%s", ex.err_code[0] ? ex.err_code : "invalid_request_error");
        snprintf(err_param, param_cap, "%s", ex.err_param);
        snprintf(err_msg, msg_cap, "%s", ex.err_msg[0] ? ex.err_msg : "invalid compact request");
        q4_expanded_responses_req_free(st, &ex);
        return -1;
    }

    char *model = js_get_str_alloc(body, body_end, "model");
    if (!model || !model[0]) {
        free(model);
        q4_expanded_responses_req_free(st, &ex);
        *out_http_status = 400;
        snprintf(err_code, code_cap, "missing_required_parameter");
        snprintf(err_param, param_cap, "model");
        snprintf(err_msg, msg_cap, "Missing required parameter: 'model'");
        return -1;
    }

    int keep_recent = (int)js_get_num(body, body_end, "max_recent_items", (double)Q4_RESP_COMPACT_KEEP_RECENT);
    if (keep_recent < 0) keep_recent = 0;
    if (keep_recent > 64) keep_recent = 64;

    /* Parse top-level expanded items spans */
    typedef struct {
        const char *beg;
        size_t      len;
        int         is_sys;
        int         is_fc;
        int         is_fco;
        int         is_reason;
    } ItemSpan;

    ItemSpan *spans = NULL;
    size_t n_spans = 0, cap_spans = 0;
    const char *arr = ex.expanded_input_json.data;
    const char *arr_end = arr + ex.expanded_input_json.len;
    const char *p = js_skip_ws(arr, arr_end);
    if (p < arr_end && *p == '[') {
        p++;
        while (p < arr_end) {
            p = js_skip_ws(p, arr_end);
            if (p >= arr_end || *p == ']') break;
            const char *ee = js_skip_value(p, arr_end);
            if (!ee || *p != '{') break;
            if (n_spans >= cap_spans) {
                size_t nc = cap_spans ? (cap_spans * 2u) : 32u;
                ItemSpan *ns = (ItemSpan *)realloc(spans, nc * sizeof(ItemSpan));
                if (!ns) { free(spans); free(model); q4_expanded_responses_req_free(st, &ex); *out_http_status = 500; return -1; }
                spans = ns;
                cap_spans = nc;
            }
            char *tp = js_get_str_alloc(p, ee, "type");
            char *rl = js_get_str_alloc(p, ee, "role");
            ItemSpan sp;
            memset(&sp, 0, sizeof(sp));
            sp.beg = p;
            sp.len = (size_t)(ee - p);
            sp.is_sys = ((!tp || strcmp(tp, "message") == 0) && rl &&
                         (strcmp(rl, "system") == 0 || strcmp(rl, "developer") == 0)) ? 1 : 0;
            sp.is_fc = (tp && (strcmp(tp, "function_call") == 0 || strcmp(tp, "custom_tool_call") == 0)) ? 1 : 0;
            sp.is_fco = (tp && (strcmp(tp, "function_call_output") == 0 || strcmp(tp, "custom_tool_call_output") == 0)) ? 1 : 0;
            sp.is_reason = (tp && strcmp(tp, "reasoning") == 0) ? 1 : 0;
            spans[n_spans++] = sp;
            free(tp);
            free(rl);
            p = js_skip_ws(ee, arr_end);
            if (p < arr_end && *p == ',') p++;
        }
    }

    /* Count non-system items and locate safe cut index preserving recent turns & call_id pairs */
    size_t non_sys_total = 0;
    for (size_t i = 0; i < n_spans; i++) {
        if (!spans[i].is_sys) non_sys_total++;
    }

    size_t cut_idx = 0;
    if (non_sys_total > (size_t)keep_recent) {
        size_t keep_rem = (size_t)keep_recent;
        cut_idx = n_spans;
        while (cut_idx > 0 && keep_rem > 0) {
            cut_idx--;
            if (!spans[cut_idx].is_sys) keep_rem--;
        }
        /* Pull back cut_idx so we never start the recent suffix in the middle of tool outputs or orphaned reasoning */
        while (cut_idx > 0 && (spans[cut_idx].is_fco || spans[cut_idx].is_fc)) {
            cut_idx--;
        }
        while (cut_idx > 0 && spans[cut_idx - 1].is_reason) {
            cut_idx--;
        }
    }

    size_t compacted_count = 0;
    Buf summary = {0};
    for (size_t i = 0; i < cut_idx; i++) {
        if (spans[i].is_sys) continue;
        compacted_count++;
        if (summary.len >= Q4_RESP_COMPACT_SUMMARY_MAX) continue;
        const char *ib = spans[i].beg;
        const char *ie = ib + spans[i].len;
        char *tp = js_get_str_alloc(ib, ie, "type");
        if (summary.len == 0) {
            buf_adds(&summary, "[Compacted context summary]");
        }
        if (tp && (strcmp(tp, "function_call") == 0 || strcmp(tp, "custom_tool_call") == 0)) {
            char *nm = js_get_str_alloc(ib, ie, "name");
            char *ag = js_get_str_alloc(ib, ie, "arguments");
            buf_addf(&summary, "\n- tool_call %s(", nm ? nm : "tool");
            if (ag && summary.len < Q4_RESP_COMPACT_SUMMARY_MAX) {
                q4_resp_append_bounded_snippet(&summary, ag, strlen(ag), 96u);
            }
            buf_adds(&summary, ")");
            free(nm);
            free(ag);
        } else if (tp && (strcmp(tp, "function_call_output") == 0 || strcmp(tp, "custom_tool_call_output") == 0)) {
            char *op = js_get_str_alloc(ib, ie, "output");
            buf_adds(&summary, "\n- tool_output: ");
            if (op && summary.len < Q4_RESP_COMPACT_SUMMARY_MAX) {
                q4_resp_append_bounded_snippet(&summary, op, strlen(op), 160u);
            }
            free(op);
        } else if (tp && strcmp(tp, "reasoning") == 0) {
            /* Omit verbose reasoning traces from compacted older turns to maximize context savings */
        } else {
            char *rl = js_get_str_alloc(ib, ie, "role");
            Buf txt = {0};
            q4_resp_extract_item_plain_text(ib, ie, &txt);
            buf_addf(&summary, "\n- %s: ", rl ? rl : "user");
            if (txt.len > 0 && summary.len < Q4_RESP_COMPACT_SUMMARY_MAX) {
                q4_resp_append_bounded_snippet(&summary, txt.data, txt.len, 200u);
            }
            buf_free(&txt);
            free(rl);
        }
        free(tp);
    }
    if (summary.len > Q4_RESP_COMPACT_SUMMARY_MAX) {
        summary.len = Q4_RESP_COMPACT_SUMMARY_MAX;
        summary.data[summary.len] = '\0';
    }

    /* Build encrypted_content JSON payload */
    Buf enc_payload = {0};
    buf_adds(&enc_payload, "{\"version\":1,\"model\":");
    buf_add_json_str(&enc_payload, model, strlen(model));
    if (ex.effective_instructions && ex.effective_instructions_len > 0) {
        buf_adds(&enc_payload, ",\"instructions\":");
        buf_add_json_str(&enc_payload, ex.effective_instructions, ex.effective_instructions_len);
    }
    char *pck = js_get_str_alloc(body, body_end, "prompt_cache_key");
    buf_adds(&enc_payload, ",\"prompt_cache_key\":");
    if (pck) {
        buf_add_json_str(&enc_payload, pck, strlen(pck));
        free(pck);
    } else {
        buf_adds(&enc_payload, "null");
    }
    buf_adds(&enc_payload, ",\"input\":[");
    if (compacted_count > 0) {
        buf_addf(&enc_payload,
                 "{\"id\":\"%s_sum\",\"type\":\"message\",\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":",
                 comp_item_id);
        buf_add_json_str(&enc_payload, summary.data ? summary.data : "[Compacted context summary]",
                         summary.data ? summary.len : 27u);
        buf_adds(&enc_payload, "}]}");
    } else {
        /* Short chain <= keep_recent: pack non-system items directly into the compaction item so output is a single compaction item */
        int enc_c = 0;
        for (size_t i = cut_idx; i < n_spans; i++) {
            if (spans[i].is_sys) continue;
            if (enc_c++ > 0) buf_adds(&enc_payload, ",");
            buf_add(&enc_payload, spans[i].beg, spans[i].len);
        }
        cut_idx = n_spans; /* All non-system items are now carried inside the compaction item */
    }
    buf_adds(&enc_payload, "]}");

    /* Build response.compaction output array: preserved system items + compaction item + preserved recent items */
    Buf out_arr = {0};
    buf_adds(&out_arr, "[");
    int out_c = 0;
    for (size_t i = 0; i < n_spans; i++) {
        if (!spans[i].is_sys) continue;
        if (out_c++ > 0) buf_adds(&out_arr, ",");
        buf_add(&out_arr, spans[i].beg, spans[i].len);
    }
    if (out_c++ > 0) buf_adds(&out_arr, ",");
    buf_adds(&out_arr, "{\"type\":\"compaction\",\"id\":");
    buf_add_json_str(&out_arr, comp_item_id, strlen(comp_item_id));
    buf_adds(&out_arr, ",\"encrypted_content\":");
    buf_add_json_str(&out_arr, enc_payload.data, enc_payload.len);
    buf_adds(&out_arr, ",\"created_by\":\"psionic-qwen4-serve\"");
    buf_addf(&out_arr, ",\"compacted_item_count\":%zu,\"preserved_item_count\":%zu}",
             compacted_count, (non_sys_total >= compacted_count) ? (non_sys_total - compacted_count) : 0u);

    for (size_t i = cut_idx; i < n_spans; i++) {
        if (spans[i].is_sys) continue;
        if (out_c++ > 0) buf_adds(&out_arr, ",");
        buf_add(&out_arr, spans[i].beg, spans[i].len);
    }
    buf_adds(&out_arr, "]");

    int in_toks = 0, out_toks = 0;
    if (tok && ex.expanded_input_json.data && ex.expanded_input_json.len > 0) {
        int32_t *ti = NULL;
        size_t ni = 0;
        if (qwen4_tokenize_segment_alloc(tok, ex.expanded_input_json.data, ex.expanded_input_json.len, 0, &ti, &ni) == QWEN4_OK) {
            in_toks = (int)ni;
        }
        free(ti);
        int32_t *to = NULL;
        size_t no = 0;
        if (qwen4_tokenize_segment_alloc(tok, out_arr.data, out_arr.len, 0, &to, &no) == QWEN4_OK) {
            out_toks = (int)no;
        }
        free(to);
    }

    int64_t created_s = (int64_t)time(NULL);
    buf_adds(out_json, "{\"id\":");
    buf_add_json_str(out_json, cmpct_id, strlen(cmpct_id));
    buf_addf(out_json, ",\"object\":\"response.compaction\",\"created_at\":%" PRId64 ",\"model\":", created_s);
    buf_add_json_str(out_json, model, strlen(model));
    if (ex.effective_instructions && ex.effective_instructions_len > 0) {
        buf_adds(out_json, ",\"instructions\":");
        buf_add_json_str(out_json, ex.effective_instructions, ex.effective_instructions_len);
    }
    buf_addf(out_json,
             ",\"output\":%s,\"usage\":{\"input_tokens\":%d,\"input_tokens_details\":{\"cached_tokens\":0},"
             "\"output_tokens\":%d,\"output_tokens_details\":{\"reasoning_tokens\":0},\"total_tokens\":%d}}",
             out_arr.data, in_toks, out_toks, in_toks + out_toks);

    free(spans);
    free(model);
    buf_free(&summary);
    buf_free(&enc_payload);
    buf_free(&out_arr);
    q4_expanded_responses_req_free(st, &ex);
    return 0;
}

#endif /* QWEN4_RESPONSES_STORE_H */
