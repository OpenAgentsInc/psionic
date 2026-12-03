/* Firm reason: 5 (pure-C11 streaming safetensors shard reader and TP-sharded PJRT
   uploader for Amazon-FMR/Ergo onto Cloud TPU devices; zero Python; matches exact
   tensor names, layouts, and TP sharding rules from psionic/lib/tpu/ergo-graph.coax
   and psionic/platform/ergo-tp16-fast.cu). */
#define _POSIX_C_SOURCE 200809L
#include "tpu-ergo-loader.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static void loader_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static void precompute_residual_gate_bytes(const uint8_t *weight_bytes, size_t n,
                                           float *out_bg, float *out_rg) {
    for (size_t i = 0; i < n; i++) {
        float wf = 0.0f;
        memcpy(&wf, weight_bytes + i * sizeof(float), sizeof(float));
        double w = (double)wf;
        double bg = (w >= 0.0) ? (1.0 / (1.0 + exp(-w))) : (exp(w) / (1.0 + exp(w)));
        double sp = (w > 40.0) ? w : ((w < -40.0) ? exp(w) : log1p(exp(w)));
        double rg = sqrt(1.0 + bg) * exp(-0.5 * sp);
        out_bg[i] = (float)bg;
        out_rg[i] = (float)rg;
    }
}

void pt_ergo_precompute_residual_gate(const float *weight, size_t n,
                                      float *out_bg, float *out_rg) {
    precompute_residual_gate_bytes((const uint8_t *)weight, n, out_bg, out_rg);
}

void pt_ergo_precompute_rope(int64_t max_seq, int64_t head_dim, double rope_theta,
                             float *out_cos, float *out_sin) {
    int64_t hd = head_dim / 2;
    double theta = (rope_theta > 0.0) ? rope_theta : 1000000.0;
    double log_theta = log(theta);
    double *inv_freq = (double *)malloc((size_t)hd * sizeof(double));
    if (!inv_freq) return;
    for (int64_t i = 0; i < hd; i++) {
        inv_freq[i] = exp(-log_theta * ((double)(2 * i) / (double)head_dim));
    }
    for (int64_t pos = 0; pos < max_seq; pos++) {
        for (int64_t i = 0; i < hd; i++) {
            double ang = (double)pos * inv_freq[i];
            out_cos[(size_t)pos * (size_t)hd + (size_t)i] = (float)cos(ang);
            out_sin[(size_t)pos * (size_t)hd + (size_t)i] = (float)sin(ang);
        }
    }
    free(inv_freq);
}

/* ---- Bounded mmap Safetensors Shard Reader ---- */

typedef struct {
    int fd;
    size_t file_size;
    size_t data_size;
    const uint8_t *base;
    const uint8_t *data;
    char *header;
    size_t header_len;
    char path[1024];
} StShard;

static bool env_flag_enabled(const char *name) {
    const char *v = getenv(name);
    return v && v[0] == '1' && v[1] == '\0';
}

static bool st_shard_open_opts(StShard *s, const char *path, bool allow_wait, char *err, size_t err_cap) {
    memset(s, 0, sizeof *s);
    snprintf(s->path, sizeof s->path, "%s", path ? path : "");
    s->fd = open(path, O_RDONLY);
    if (s->fd < 0 && errno == ENOENT && allow_wait && env_flag_enabled("OA_WAIT_FOR_SHARD")) {
        /* Sliding-window GCS/HTTP prefetcher into /dev/shm: wait up to 600s for atomic rename */
        for (int wait_it = 0; wait_it < 12000; wait_it++) {
            struct timespec ts = {0, 50000000L}; /* 50ms */
            nanosleep(&ts, NULL);
            s->fd = open(path, O_RDONLY);
            if (s->fd >= 0 || errno != ENOENT) break;
        }
    }
    if (s->fd < 0) {
        loader_err(err, err_cap, "open(%s) failed: %s", path, strerror(errno));
        return false;
    }
    struct stat st;
    if (fstat(s->fd, &st) < 0 || st.st_size < 10) {
        loader_err(err, err_cap, "invalid safetensors file size: %s", path);
        close(s->fd);
        s->fd = -1;
        return false;
    }
    s->file_size = (size_t)st.st_size;
    void *p = mmap(NULL, s->file_size, PROT_READ, MAP_PRIVATE, s->fd, 0);
    if (p == MAP_FAILED) {
        loader_err(err, err_cap, "mmap(%s) failed: %s", path, strerror(errno));
        close(s->fd);
        s->fd = -1;
        return false;
    }
    s->base = (const uint8_t *)p;
    (void)posix_madvise(p, s->file_size, POSIX_MADV_SEQUENTIAL);
    uint64_t hlen = 0;
    memcpy(&hlen, s->base, 8);
    if (hlen == 0 || hlen > (uint64_t)(s->file_size - 8) || hlen > (64ULL * 1024ULL * 1024ULL)) {
        loader_err(err, err_cap, "corrupt safetensors header length %llu in %s",
                   (unsigned long long)hlen, path);
        munmap((void *)s->base, s->file_size);
        close(s->fd);
        memset(s, 0, sizeof *s);
        s->fd = -1;
        return false;
    }
    s->header = (char *)malloc((size_t)hlen + 1);
    if (!s->header) {
        loader_err(err, err_cap, "oom allocating safetensors header");
        munmap((void *)s->base, s->file_size);
        close(s->fd);
        memset(s, 0, sizeof *s);
        s->fd = -1;
        return false;
    }
    memcpy(s->header, s->base + 8, (size_t)hlen);
    s->header[hlen] = '\0';
    s->header_len = (size_t)hlen;
    s->data = s->base + 8 + hlen;
    s->data_size = s->file_size - 8 - (size_t)hlen;
    return true;
}

static bool st_shard_open(StShard *s, const char *path, char *err, size_t err_cap) {
    return st_shard_open_opts(s, path, true, err, err_cap);
}

static void st_shard_close_ex(StShard *s, bool drop_cache) {
    char saved_path[1024];
    saved_path[0] = '\0';
    if (drop_cache && s->path[0] && env_flag_enabled("OA_DELETE_SHARD_AFTER_READ")) {
        snprintf(saved_path, sizeof saved_path, "%s", s->path);
    }
    if (s->base) {
        if (drop_cache) (void)posix_madvise((void *)s->base, s->file_size, POSIX_MADV_DONTNEED);
        munmap((void *)s->base, s->file_size);
    }
    if (s->fd >= 0) close(s->fd);
    free(s->header);
    memset(s, 0, sizeof *s);
    s->fd = -1;
    if (saved_path[0]) {
        (void)unlink(saved_path);
    }
}

static void st_shard_close(StShard *s) {
    st_shard_close_ex(s, false);
}

static const void *st_shard_tensor(const StShard *s, const char *name,
                                   const char *expect_dtype, size_t expect_bytes,
                                   char *err, size_t err_cap) {
    char key[256];
    int kn = snprintf(key, sizeof key, "\"%s\"", name);
    if (kn <= 0 || (size_t)kn >= sizeof key) {
        loader_err(err, err_cap, "tensor name too long: %s", name);
        return NULL;
    }
    const char *p = strstr(s->header, key);
    if (!p) {
        loader_err(err, err_cap, "missing tensor \"%s\"", name);
        return NULL;
    }
    const char *obj = strchr(p + kn, '{');
    if (!obj) {
        loader_err(err, err_cap, "malformed metadata for tensor \"%s\"", name);
        return NULL;
    }
    const char *obj_end = strchr(obj, '}');
    if (!obj_end) {
        loader_err(err, err_cap, "unterminated metadata object for \"%s\"", name);
        return NULL;
    }
    if (expect_dtype) {
        char dt_key[64];
        snprintf(dt_key, sizeof dt_key, "\"%s\"", expect_dtype);
        const char *dtp = strstr(obj, "\"dtype\"");
        if (!dtp || dtp > obj_end) {
            loader_err(err, err_cap, "missing dtype for \"%s\"", name);
            return NULL;
        }
        const char *dtv = strstr(dtp, dt_key);
        if (!dtv || dtv > obj_end) {
            loader_err(err, err_cap, "dtype mismatch for \"%s\" (expected %s)", name, expect_dtype);
            return NULL;
        }
    }
    const char *off = strstr(obj, "\"data_offsets\"");
    if (!off || off > obj_end) {
        loader_err(err, err_cap, "missing data_offsets for \"%s\"", name);
        return NULL;
    }
    const char *br = strchr(off, '[');
    if (!br || br > obj_end) {
        loader_err(err, err_cap, "malformed data_offsets for \"%s\"", name);
        return NULL;
    }
    char *endp = NULL;
    unsigned long long start = strtoull(br + 1, &endp, 10);
    if (!endp || endp == br + 1) {
        loader_err(err, err_cap, "bad start offset for \"%s\"", name);
        return NULL;
    }
    while (*endp == ' ' || *endp == ',') endp++;
    char *endp2 = NULL;
    unsigned long long stop = strtoull(endp, &endp2, 10);
    if (!endp2 || endp2 == endp || stop < start || stop > (unsigned long long)s->data_size) {
        loader_err(err, err_cap, "out-of-bounds offsets [%llu, %llu] for \"%s\" (data_size=%zu)",
                   start, stop, name, s->data_size);
        return NULL;
    }
    size_t got_bytes = (size_t)(stop - start);
    if (expect_bytes > 0 && got_bytes != expect_bytes) {
        loader_err(err, err_cap, "byte size mismatch for \"%s\": got %zu, expected %zu",
                   name, got_bytes, expect_bytes);
        return NULL;
    }
    return s->data + start;
}

/* Read a BF16 or F32 vector tensor of `count` elements from `s` into `out_f32`. */
static bool st_shard_tensor_as_f32(const StShard *s, const char *name, size_t count,
                                   float *out_f32, char *err, size_t err_cap) {
    char tmp_err[256] = {0};
    const uint8_t *bf = (const uint8_t *)st_shard_tensor(s, name, "BF16", count * 2, tmp_err, sizeof tmp_err);
    if (bf) {
        for (size_t i = 0; i < count; i++) {
            uint16_t b = 0;
            memcpy(&b, bf + i * 2, 2);
            uint32_t u = ((uint32_t)b) << 16;
            float f = 0.0f;
            memcpy(&f, &u, 4);
            out_f32[i] = f;
        }
        return true;
    }
    const uint8_t *fp = (const uint8_t *)st_shard_tensor(s, name, "F32", count * 4, err, err_cap);
    if (fp) {
        memcpy(out_f32, fp, count * 4);
        return true;
    }
    if (tmp_err[0]) loader_err(err, err_cap, "%s", tmp_err);
    return false;
}

static const PtMemoryLayout *opt_layout_for(const PtMemoryLayout *layouts, size_t count, int slot) {
    if (!layouts || slot < 0 || (size_t)slot >= count) return NULL;
    return layouts[slot].valid ? &layouts[slot] : NULL;
}

static bool resolve_replicas(int64_t tp_ways, const int *opt_reps, size_t opt_n_local,
                             int *out_reps, size_t *out_n_local,
                             char *err, size_t err_cap) {
    int n_addr = pt_addressable_device_count();
    if (opt_reps && opt_n_local > 0) {
        if (opt_n_local > 64) {
            loader_err(err, err_cap, "num_local_devs=%zu exceeds max 64", opt_n_local);
            return false;
        }
        if ((int)opt_n_local > n_addr) {
            loader_err(err, err_cap, "need %zu addressable TPU devices, have %d", opt_n_local, n_addr);
            return false;
        }
        for (size_t d = 0; d < opt_n_local; d++) {
            if (opt_reps[d] < 0 || (int64_t)opt_reps[d] >= tp_ways) {
                loader_err(err, err_cap, "replica_for_local_dev[%zu]=%d out of range [0, %lld)",
                           d, opt_reps[d], (long long)tp_ways);
                return false;
            }
            out_reps[d] = opt_reps[d];
        }
        *out_n_local = opt_n_local;
        return true;
    }
    if (tp_ways < 1 || tp_ways > 64) {
        loader_err(err, err_cap, "tp_ways=%lld out of range 1..64", (long long)tp_ways);
        return false;
    }
    if ((int64_t)n_addr < tp_ways) {
        loader_err(err, err_cap, "need %lld addressable TPU devices, have %d",
                   (long long)tp_ways, n_addr);
        return false;
    }
    for (int64_t d = 0; d < tp_ways; d++) out_reps[d] = (int)d;
    *out_n_local = (size_t)tp_ways;
    return true;
}

static size_t detect_mxfp4_ram_budget(void) {
    const char *env = getenv("OA_TPU_LOAD_RAM_GB");
    if (env && env[0]) {
        long gb = strtol(env, NULL, 10);
        if (gb >= 1 && gb <= 1024) return (size_t)gb * (1024ULL * 1024ULL * 1024ULL);
    }
#ifdef _SC_PHYS_PAGES
    long pages = sysconf(_SC_PHYS_PAGES);
    long psize = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && psize > 0) {
        size_t total = (size_t)pages * (size_t)psize;
        size_t budget = total / 3;
        const size_t min_b = 4ULL * 1024ULL * 1024ULL * 1024ULL;
        const size_t max_b = 256ULL * 1024ULL * 1024ULL * 1024ULL;
        if (budget < min_b) budget = min_b;
        if (budget > max_b) budget = max_b;
        return budget;
    }
#endif
    return 16ULL * 1024ULL * 1024ULL * 1024ULL;
}

/* ---- Sharding / Transpose Helpers ---- */

static int64_t cfg_kvh_local(const PtErgoLoaderConfig *c) {
    if (c->kv_heads < 1 || c->tp_ways < 1) return 0;
    if (c->tp_ways <= c->kv_heads) {
        return (c->kv_heads % c->tp_ways == 0) ? (c->kv_heads / c->tp_ways) : 0;
    }
    return (c->tp_ways % c->kv_heads == 0) ? 1 : 0;
}

static bool cfg_valid(const PtErgoLoaderConfig *c, char *err, size_t err_cap) {
    if (!c) { loader_err(err, err_cap, "NULL loader config"); return false; }
    if (c->n_layers < 2 || c->n_layers > 64) { loader_err(err, err_cap, "n_layers must be 2..64"); return false; }
    if (c->hidden < 32 || c->hidden % 32 != 0 || c->moe_inter < 32 || c->moe_inter % 32 != 0) {
        loader_err(err, err_cap, "hidden and moe_inter must be positive multiples of 32");
        return false;
    }
    if (c->q_heads < 1 || c->kv_heads < 1 || c->head_dim < 2 || c->head_dim % 2 != 0 ||
        c->dense_inter < 1 || c->shared_inter < 1 || c->experts < 1 || c->vocab < 1 ||
        c->local_window < 1 || c->global_every < 2 || c->max_global_seq < 1) {
        loader_err(err, err_cap, "invalid model dimensions");
        return false;
    }
    if (c->tp_ways < 1 || c->tp_ways > 64 ||
        c->q_heads % c->kv_heads != 0 || c->q_heads % c->tp_ways != 0 ||
        cfg_kvh_local(c) < 1 ||
        (c->q_heads / c->tp_ways) % cfg_kvh_local(c) != 0 ||
        c->hidden % c->tp_ways != 0 || c->dense_inter % c->tp_ways != 0 ||
        c->moe_inter % c->tp_ways != 0 || c->shared_inter % c->tp_ways != 0 ||
        c->vocab % c->tp_ways != 0) {
        loader_err(err, err_cap, "invalid TP divisibility for tp_ways=%lld", (long long)c->tp_ways);
        return false;
    }
    return true;
}

static void slice_wqkv_for_rank(const uint8_t *wqkv, uint16_t *dst,
                                const PtErgoLoaderConfig *c, int64_t rank) {
    int64_t h = c->hidden;
    int64_t d = c->head_dim;
    int64_t q_dim = c->q_heads * d;
    int64_t kv_dim = c->kv_heads * d;
    int64_t q_loc = (c->q_heads / c->tp_ways) * d;
    int64_t kvh_loc = cfg_kvh_local(c);
    int64_t kv_loc = kvh_loc * d;
    int64_t kv_rank = (c->tp_ways <= c->kv_heads) ? rank : (rank / (c->tp_ways / c->kv_heads));

    memcpy(dst,
           wqkv + (size_t)rank * (size_t)q_loc * (size_t)h * 2,
           (size_t)q_loc * (size_t)h * 2);
    memcpy(dst + (size_t)q_loc * (size_t)h,
           wqkv + (size_t)(q_dim + kv_rank * kv_loc) * (size_t)h * 2,
           (size_t)kv_loc * (size_t)h * 2);
    memcpy(dst + (size_t)(q_loc + kv_loc) * (size_t)h,
           wqkv + (size_t)(q_dim + kv_dim + kv_rank * kv_loc) * (size_t)h * 2,
           (size_t)kv_loc * (size_t)h * 2);
}

static void slice_bf16_cols(const uint8_t *src, uint16_t *dst,
                            int64_t rows, int64_t full_cols,
                            int64_t col0, int64_t sub_cols) {
    for (int64_t r = 0; r < rows; r++) {
        memcpy(dst + (size_t)r * (size_t)sub_cols,
               src + ((size_t)r * (size_t)full_cols + (size_t)col0) * 2,
               (size_t)sub_cols * 2);
    }
}

/* Transpose [in_dim, full_out] -> [sub_out, in_dim] taking output columns [out0, out0+sub_out). */
static void transpose_bf16_out_slice(const uint8_t *src, uint16_t *dst,
                                     int64_t in_dim, int64_t full_out,
                                     int64_t out0, int64_t sub_out) {
    for (int64_t i = 0; i < in_dim; i++) {
        const uint8_t *row = src + ((size_t)i * (size_t)full_out + (size_t)out0) * 2;
        for (int64_t o = 0; o < sub_out; o++) {
            uint16_t v = 0;
            memcpy(&v, row + (size_t)o * 2, 2);
            dst[(size_t)o * (size_t)in_dim + (size_t)i] = v;
        }
    }
}

static PtStatus upload_rep_slot(PtReplicatedBuffer *dst_slot, size_t *bytes_counter,
                                size_t n_local, const void *data, PJRT_Buffer_Type dt,
                                const int64_t *dims, size_t ndims, size_t elem_bytes,
                                const PtMemoryLayout *layout) {
    size_t cnt = 1;
    for (size_t i = 0; i < ndims; i++) cnt *= (size_t)dims[i];
    size_t total = cnt * elem_bytes;
    void *aligned_copy = NULL;
    const void *src = data;
    if ((((uintptr_t)data) & 7u) != 0 && total > 0) {
        aligned_copy = malloc(total);
        if (!aligned_copy) return PT_MEMORY;
        memcpy(aligned_copy, data, total);
        src = aligned_copy;
    }
    PtStatus st = pt_upload_replicated_with_layout(n_local, src, dt, dims, ndims, layout, dst_slot);
    free(aligned_copy);
    if (st != PT_OK) return st;
    if (bytes_counter) *bytes_counter += total;
    return PT_OK;
}

static PtStatus upload_sharded_slot(PtReplicatedBuffer *dst_slot, size_t *bytes_counter,
                                    size_t n_local, const void *const *shards, PJRT_Buffer_Type dt,
                                    const int64_t *dims, size_t ndims, size_t elem_bytes,
                                    const PtMemoryLayout *layout) {
    size_t cnt = 1;
    for (size_t i = 0; i < ndims; i++) cnt *= (size_t)dims[i];
    size_t total = cnt * elem_bytes;
    void *aligned_copies[64] = {0};
    const void *aligned_ptrs[64] = {0};
    if (n_local > 64) return PT_ARGUMENT;
    for (size_t d = 0; d < n_local; d++) {
        if ((((uintptr_t)shards[d]) & 7u) != 0 && total > 0) {
            aligned_copies[d] = malloc(total);
            if (!aligned_copies[d]) {
                for (size_t j = 0; j < d; j++) free(aligned_copies[j]);
                return PT_MEMORY;
            }
            memcpy(aligned_copies[d], shards[d], total);
            aligned_ptrs[d] = aligned_copies[d];
        } else {
            aligned_ptrs[d] = shards[d];
        }
    }
    PtStatus st = pt_upload_sharded_with_layout(n_local, aligned_ptrs, dt, dims, ndims, layout, dst_slot);
    for (size_t d = 0; d < n_local; d++) free(aligned_copies[d]);
    if (st != PT_OK) return st;
    if (bytes_counter) *bytes_counter += total;
    return PT_OK;
}

static PtStatus upload_rep_counted(PtErgoModel *m, int slot, size_t n_local,
                                   const void *data, PJRT_Buffer_Type dt,
                                   const int64_t *dims, size_t ndims, size_t elem_bytes,
                                   const PtErgoLoadOptions *opts) {
    const PtMemoryLayout *lay = opts ? opt_layout_for(opts->param_layouts, opts->num_param_layouts, slot) : NULL;
    return upload_rep_slot(&m->slots[slot], &m->bytes_per_device, n_local, data, dt, dims, ndims, elem_bytes, lay);
}

static PtStatus upload_sharded_counted(PtErgoModel *m, int slot, size_t n_local,
                                       const void *const *shards, PJRT_Buffer_Type dt,
                                       const int64_t *dims, size_t ndims, size_t elem_bytes,
                                       const PtErgoLoadOptions *opts) {
    const PtMemoryLayout *lay = opts ? opt_layout_for(opts->param_layouts, opts->num_param_layouts, slot) : NULL;
    return upload_sharded_slot(&m->slots[slot], &m->bytes_per_device, n_local, shards, dt, dims, ndims, elem_bytes, lay);
}

static void free_shard_ptrs(void **ptrs, size_t n) {
    if (!ptrs) return;
    for (size_t i = 0; i < n; i++) free(ptrs[i]);
    free(ptrs);
}

static void **alloc_shard_ptrs(size_t n, size_t bytes_each) {
    void **ptrs = (void **)calloc(n, sizeof(void *));
    if (!ptrs) return NULL;
    for (size_t i = 0; i < n; i++) {
        ptrs[i] = malloc(bytes_each ? bytes_each : 1);
        if (!ptrs[i]) {
            free_shard_ptrs(ptrs, n);
            return NULL;
        }
    }
    return ptrs;
}

/* ---- Lossless 2^6-Biased MXFP4 -> IEEE f8E5M2 Conversion ---- */

uint8_t pt_ergo_mxfp4_to_f8e5m2_bias6(uint8_t nibble, uint8_t ue8m0_scale, int *overflow) {
    static const int8_t de_tab[8] = {0, -1, 0, 0, 1, 1, 2, 2};
    static const uint8_t m_tab[8] = {0,  0, 0, 2, 0, 2, 0, 2};
    uint8_t mag = nibble & 7u;
    if (mag == 0 || ue8m0_scale == 0) return 0u;
    uint8_t sign = (uint8_t)((nibble & 8u) << 4); /* bit 7 */
    int be = (int)ue8m0_scale - 106 + (int)de_tab[mag]; /* (sc - 127) + de + 6 + 15 */
    uint8_t m = m_tab[mag];
    if (be >= 1 && be <= 30) {
        return (uint8_t)(sign | ((uint8_t)be << 2) | m);
    }
    if (be == 0) {
        /* Subnormal 2^-15 * {1.0, 1.5} = 2^-14 * {2/4, 3/4} (100% bit-exact!). */
        return (uint8_t)(sign | (m == 0 ? 2u : 3u));
    }
    if (be == -1) {
        /* Subnormal 2^-16 * {1.0, 1.5}: 1.0 -> 1/4 exact, 1.5 -> 2/4 (err < 2e-7 unscaled). */
        return (uint8_t)(sign | (m == 0 ? 1u : 2u));
    }
    if (be < -1) return 0u;
    if (overflow) *overflow = 1;
    return (uint8_t)(sign | (30u << 2) | 3u); /* max finite f8E5M2 (57344 / 64 = 896.0) */
}

float pt_ergo_f8e5m2_to_f32(uint8_t f8) {
    uint32_t s = (uint32_t)(f8 >> 7);
    uint32_t e = (uint32_t)((f8 >> 2) & 0x1Fu);
    uint32_t m = (uint32_t)(f8 & 0x03u);
    if (e == 0) {
        if (m == 0) return s ? -0.0f : 0.0f;
        float v = ldexpf((float)m, -16);
        return s ? -v : v;
    }
    if (e == 31) return s ? -INFINITY : INFINITY;
    uint32_t bits = (s << 31) | ((e + (127u - 15u)) << 23) | (m << 21);
    float f = 0.0f;
    memcpy(&f, &bits, 4);
    return f;
}

static uint8_t g_f8_bias6_lut[256][16];
static uint8_t g_f8_bias6_ovf[256][16];
static bool g_f8_lut_init = false;

static void ensure_f8_lut(void) {
    if (g_f8_lut_init) return;
    for (int sc = 0; sc < 256; sc++) {
        for (int n = 0; n < 16; n++) {
            int ovf = 0;
            g_f8_bias6_lut[sc][n] = pt_ergo_mxfp4_to_f8e5m2_bias6((uint8_t)n, (uint8_t)sc, &ovf);
            g_f8_bias6_ovf[sc][n] = (uint8_t)ovf;
        }
    }
    g_f8_lut_init = true;
}

/* ---- Exact IEEE RNE BF16 -> 2^5-Biased f8E4M3FN Conversion (max finite 448/32 = 14.0) ---- */

float pt_ergo_f8e4m3_to_f32(uint8_t f8) {
    uint32_t s = (uint32_t)(f8 >> 7);
    uint32_t e = (uint32_t)((f8 >> 3) & 0x0Fu);
    uint32_t m = (uint32_t)(f8 & 0x07u);
    if (e == 0) {
        if (m == 0) return s ? -0.0f : 0.0f;
        float val = (float)m * (1.0f / 512.0f); /* 2^-6 * (m / 8) = m * 2^-9 */
        return s ? -val : val;
    }
    if (e == 15 && m == 7) return NAN;
    uint32_t bits = (s << 31) | ((e + (127u - 7u)) << 23) | (m << 20);
    float f = 0.0f;
    memcpy(&f, &bits, 4);
    return f;
}

static uint8_t bf16_to_f8e4m3_scaled(uint16_t bf16, double scale, int *overflow) {
    static double mag_val[127];
    static bool mag_init = false;
    if (!mag_init) {
        for (int code = 0; code < 127; code++) {
            mag_val[code] = (double)pt_ergo_f8e4m3_to_f32((uint8_t)code);
        }
        mag_init = true;
    }
    uint8_t sign = (uint8_t)((bf16 >> 8) & 0x80u);
    uint32_t bits = (uint32_t)bf16 << 16;
    float f = 0.0f;
    memcpy(&f, &bits, 4);
    if (isnan(f)) return 0u;
    if (isinf(f)) {
        if (overflow) *overflow = 1;
        return (uint8_t)(sign | 0x7Eu);
    }
    double v = fabs((double)f) * scale;
    if (v == 0.0) return sign;
    if (v >= 448.0) {
        if (v > 448.0 && overflow) *overflow = 1;
        return (uint8_t)(sign | 0x7Eu);
    }
    /* Binary search largest lo in [0..125] with mag_val[lo] <= v < mag_val[lo+1]. */
    int lo = 0, hi = 126;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (mag_val[mid] <= v) lo = mid;
        else hi = mid;
    }
    double d_lo = v - mag_val[lo];
    double d_hi = mag_val[hi] - v;
    int best = (d_lo < d_hi) ? lo : ((d_hi < d_lo) ? hi : ((lo & 1) ? hi : lo));
    return (uint8_t)(sign | (uint8_t)best);
}

uint8_t pt_ergo_bf16_to_f8e4m3_bias5(uint16_t bf16, int *overflow) {
    return bf16_to_f8e4m3_scaled(bf16, 32.0, overflow);
}

uint8_t pt_ergo_bf16_to_f8e4m3_unbiased(uint16_t bf16, int *overflow) {
    return bf16_to_f8e4m3_scaled(bf16, 1.0, overflow);
}

static uint8_t g_bf16_to_f8e4m3_b5_lut[65536];
static uint8_t g_bf16_to_f8e4m3_b5_ovf[65536];
static uint8_t g_bf16_to_f8e4m3_b0_lut[65536];
static uint8_t g_bf16_to_f8e4m3_b0_ovf[65536];
static bool g_bf16_f8e4m3_lut_init = false;

static void ensure_bf16_f8e4m3_lut(void) {
    if (g_bf16_f8e4m3_lut_init) return;
    for (int i = 0; i < 65536; i++) {
        int ovf5 = 0, ovf0 = 0;
        g_bf16_to_f8e4m3_b5_lut[i] = pt_ergo_bf16_to_f8e4m3_bias5((uint16_t)i, &ovf5);
        g_bf16_to_f8e4m3_b5_ovf[i] = (uint8_t)ovf5;
        g_bf16_to_f8e4m3_b0_lut[i] = pt_ergo_bf16_to_f8e4m3_unbiased((uint16_t)i, &ovf0);
        g_bf16_to_f8e4m3_b0_ovf[i] = (uint8_t)ovf0;
    }
    g_bf16_f8e4m3_lut_init = true;
}

typedef struct {
    const uint8_t *src;
    uint8_t *dst;
    const uint8_t *lut;
    const uint8_t *ovf_lut;
    size_t count;
    uint64_t ovf;
} Bf16ToF8Job;

static void *bf16_to_f8_worker(void *arg) {
    Bf16ToF8Job *j = (Bf16ToF8Job *)arg;
    const uint8_t *src = j->src;
    uint8_t *dst = j->dst;
    const uint8_t *lut = j->lut;
    const uint8_t *ovf_lut = j->ovf_lut;
    size_t n = j->count;
    uint64_t ovf = 0;
    for (size_t i = 0; i < n; i++) {
        uint16_t u = 0;
        memcpy(&u, src + i * 2, 2);
        dst[i] = lut[u];
        ovf += ovf_lut[u];
    }
    j->ovf = ovf;
    return NULL;
}

static PtStatus upload_sharded_bf16_or_f8e4m3_slot(
    PtReplicatedBuffer *dst_slot, size_t *bytes_counter, uint64_t *ovf_counter,
    size_t n_local, const void *const *shards, bool as_fp8, bool unbiased,
    const int64_t *dims, size_t ndims, const PtMemoryLayout *layout
) {
    if (!as_fp8) {
        return upload_sharded_slot(dst_slot, bytes_counter, n_local, shards,
                                   PJRT_Buffer_Type_BF16, dims, ndims, 2, layout);
    }
    if (n_local > 64) return PT_ARGUMENT;
    ensure_bf16_f8e4m3_lut();
    const uint8_t *lut = unbiased ? g_bf16_to_f8e4m3_b0_lut : g_bf16_to_f8e4m3_b5_lut;
    const uint8_t *ovf_lut = unbiased ? g_bf16_to_f8e4m3_b0_ovf : g_bf16_to_f8e4m3_b5_ovf;
    size_t cnt = 1;
    for (size_t i = 0; i < ndims; i++) cnt *= (size_t)dims[i];
    void **f8_bufs = alloc_shard_ptrs(n_local, cnt);
    if (!f8_bufs) return PT_MEMORY;
    Bf16ToF8Job jobs[64];
    pthread_t th[64];
    bool spawned[64] = {0};
    for (size_t d = 0; d < n_local; d++) {
        jobs[d].src = (const uint8_t *)shards[d];
        jobs[d].dst = (uint8_t *)f8_bufs[d];
        jobs[d].lut = lut;
        jobs[d].ovf_lut = ovf_lut;
        jobs[d].count = cnt;
        jobs[d].ovf = 0;
        if (n_local > 1 && cnt >= 65536 && pthread_create(&th[d], NULL, bf16_to_f8_worker, &jobs[d]) == 0) {
            spawned[d] = true;
        } else {
            bf16_to_f8_worker(&jobs[d]);
        }
    }
    uint64_t ovf_sum = 0;
    for (size_t d = 0; d < n_local; d++) {
        if (spawned[d]) pthread_join(th[d], NULL);
        ovf_sum += jobs[d].ovf;
    }
    if (ovf_counter) *ovf_counter += ovf_sum;
    PtStatus st = upload_sharded_slot(dst_slot, bytes_counter, n_local,
                                      (const void *const *)f8_bufs,
                                      PJRT_Buffer_Type_F8E4M3FN, dims, ndims, 1, layout);
    free_shard_ptrs(f8_bufs, n_local);
    return st;
}

static PtStatus upload_sharded_dense_counted(
    PtErgoModel *m, int slot, size_t n_local, const void *const *shards,
    const int64_t *dims, size_t ndims, const PtErgoLoadOptions *opts
) {
    const PtMemoryLayout *lay = opts ? opt_layout_for(opts->param_layouts, opts->num_param_layouts, slot) : NULL;
    return upload_sharded_bf16_or_f8e4m3_slot(
        &m->slots[slot], &m->bytes_per_device, &m->f8e4m3_overflow_count,
        n_local, shards, m->fp8_dense, false, dims, ndims, lay
    );
}

/* Convert one expert's packed MXFP4 [rows, cols/2] + scales [rows, cols/32] into
   transposed NN [cols, rows] F8E5M2 using 32x32 cache-blocked L1 LUT unpack. */
static void mxfp4_expert_to_f8e5m2_nn(const uint8_t *packed, const uint8_t *scales,
                                      uint8_t *dst_nn, int64_t rows, int64_t cols,
                                      uint64_t *ovf_counter) {
    ensure_f8_lut();
    int64_t p_stride = cols / 2;
    int64_t s_stride = cols / 32;
    uint64_t ovf = 0;
    for (int64_t r0 = 0; r0 < rows; r0 += 32) {
        int64_t rlim = (r0 + 32 < rows) ? (r0 + 32) : rows;
        for (int64_t b = 0; b < s_stride; b++) {
            uint8_t tile[32][32];
            int64_t rcnt = rlim - r0;
            for (int64_t dr = 0; dr < rcnt; dr++) {
                int64_t r = r0 + dr;
                uint8_t sc = scales[(size_t)r * (size_t)s_stride + (size_t)b];
                const uint8_t *lut = g_f8_bias6_lut[sc];
                const uint8_t *ov = g_f8_bias6_ovf[sc];
                const uint8_t *pr = packed + (size_t)r * (size_t)p_stride + (size_t)b * 16;
                for (int k = 0; k < 16; k++) {
                    uint8_t byte = pr[k];
                    uint8_t lo = byte & 0x0Fu;
                    uint8_t hi = (byte >> 4) & 0x0Fu;
                    tile[2 * k + 0][dr] = lut[lo];
                    tile[2 * k + 1][dr] = lut[hi];
                    ovf += (uint64_t)ov[lo] + (uint64_t)ov[hi];
                }
            }
            int64_t c0 = b * 32;
            for (int dc = 0; dc < 32; dc++) {
                memcpy(dst_nn + ((size_t)(c0 + dc) * (size_t)rows + (size_t)r0),
                       tile[dc], (size_t)rcnt);
            }
        }
    }
    if (ovf_counter) *ovf_counter += ovf;
}

typedef struct {
    const uint8_t *packed;
    const uint8_t *scales;
    uint8_t *dst_nn;
    int64_t rows;
    int64_t cols;
    uint64_t ovf;
} Fp8ConvertJob;

static void *fp8_convert_worker(void *arg) {
    Fp8ConvertJob *j = (Fp8ConvertJob *)arg;
    j->ovf = 0;
    mxfp4_expert_to_f8e5m2_nn(j->packed, j->scales, j->dst_nn, j->rows, j->cols, &j->ovf);
    return NULL;
}

static void run_fp8_convert_jobs(Fp8ConvertJob *jobs, size_t n_jobs, uint64_t *ovf_total) {
    ensure_f8_lut();
    if (n_jobs <= 1) {
        if (n_jobs == 1) {
            fp8_convert_worker(&jobs[0]);
            if (ovf_total) *ovf_total += jobs[0].ovf;
        }
        return;
    }
    size_t i = 0;
    while (i < n_jobs) {
        size_t batch = n_jobs - i;
        if (batch > 32) batch = 32;
        pthread_t th[32];
        bool spawned[32] = {0};
        for (size_t k = 0; k < batch; k++) {
            if (pthread_create(&th[k], NULL, fp8_convert_worker, &jobs[i + k]) == 0) {
                spawned[k] = true;
            } else {
                fp8_convert_worker(&jobs[i + k]);
            }
        }
        for (size_t k = 0; k < batch; k++) {
            if (spawned[k]) pthread_join(th[k], NULL);
            if (ovf_total) *ovf_total += jobs[i + k].ovf;
        }
        i += batch;
    }
}

PtStatus pt_ergo_reset_kv_caches(PtErgoModel *model) {
    if (!model) return PT_ARGUMENT;
    const PtErgoLoaderConfig *c = &model->cfg;
    size_t n_local = model->num_local_devs > 0 ? model->num_local_devs : (size_t)c->tp_ways;
    int64_t loc_cap = model->local_kv_cap > 0 ? model->local_kv_cap : c->local_window;
    int64_t n_glob = c->n_layers / c->global_every;
    int64_t n_loc = c->n_layers - n_glob;
    int64_t n_gslot = n_glob > 0 ? n_glob : 1;
    int64_t kvh = cfg_kvh_local(c);
    int64_t d = c->head_dim;
    PJRT_Buffer_Type kv_dt = model->bf16_kv ? PJRT_Buffer_Type_BF16 : PJRT_Buffer_Type_F32;
    size_t elem_b = model->bf16_kv ? 2 : 4;

    int64_t d_loc[4] = {n_loc, loc_cap, kvh, d};
    int64_t d_glb[4] = {n_gslot, c->max_global_seq, kvh, d};
    size_t loc_bytes = (size_t)n_loc * (size_t)loc_cap * (size_t)kvh * (size_t)d * elem_b;
    size_t glb_bytes = (size_t)n_gslot * (size_t)c->max_global_seq * (size_t)kvh * (size_t)d * elem_b;
    size_t max_bytes = loc_bytes > glb_bytes ? loc_bytes : glb_bytes;

    void *zeros = calloc(1, max_bytes ? max_bytes : 1);
    if (!zeros) return PT_MEMORY;

    for (int s = PT_ERGO_ARG_K_LOCAL; s <= PT_ERGO_ARG_V_GLOBAL; s++) {
        (void)pt_replicated_destroy(&model->slots[s]);
    }
    const PtMemoryLayout *l_kl = model->kv_layouts[0].valid ? &model->kv_layouts[0] : NULL;
    const PtMemoryLayout *l_vl = model->kv_layouts[1].valid ? &model->kv_layouts[1] : NULL;
    const PtMemoryLayout *l_kg = model->kv_layouts[2].valid ? &model->kv_layouts[2] : NULL;
    const PtMemoryLayout *l_vg = model->kv_layouts[3].valid ? &model->kv_layouts[3] : NULL;

    PtStatus st = pt_upload_replicated_with_layout(n_local, zeros, kv_dt, d_loc, 4, l_kl, &model->slots[PT_ERGO_ARG_K_LOCAL]);
    if (st == PT_OK) st = pt_upload_replicated_with_layout(n_local, zeros, kv_dt, d_loc, 4, l_vl, &model->slots[PT_ERGO_ARG_V_LOCAL]);
    if (st == PT_OK) st = pt_upload_replicated_with_layout(n_local, zeros, kv_dt, d_glb, 4, l_kg, &model->slots[PT_ERGO_ARG_K_GLOBAL]);
    if (st == PT_OK) st = pt_upload_replicated_with_layout(n_local, zeros, kv_dt, d_glb, 4, l_vg, &model->slots[PT_ERGO_ARG_V_GLOBAL]);
    free(zeros);
    return st;
}

PtStatus pt_ergo_model_destroy(PtErgoModel *model) {
    if (!model) return PT_OK;
    PtStatus first = PT_OK;
    for (int i = 0; i < PT_ERGO_NUM_ARGS; i++) {
        PtStatus st = pt_replicated_destroy(&model->slots[i]);
        if (first == PT_OK && st != PT_OK) first = st;
    }
    memset(model, 0, sizeof *model);
    return first;
}

static PtStatus upload_mxfp4_dev_buf(int dev_i, const uint8_t *packed_buf, size_t packed_bytes,
                                     const int64_t dims_u8[4], bool is_f4_direct,
                                     const PtMemoryLayout *layout, PtBuffer *out_buf,
                                     const char *name, int rep, char *err, size_t err_cap) {
    if (!is_f4_direct) {
        PtStatus st = pt_upload_buffer_with_layout(dev_i, packed_buf, PJRT_Buffer_Type_U8,
                                                   dims_u8, 4, layout, out_buf);
        if (st != PT_OK) {
            loader_err(err, err_cap, "pt_upload_buffer_with_layout(%s, U8, dev=%d, rep=%d) failed: %s",
                       name, dev_i, rep, pt_log());
        }
        return st;
    }
    size_t n_nibbles = packed_bytes * 2;
    uint8_t *unpacked = (uint8_t *)malloc(n_nibbles ? n_nibbles : 1);
    if (!unpacked) {
        loader_err(err, err_cap, "oom allocating %zu B F4E2M1FN unpack staging for %s", n_nibbles, name);
        return PT_MEMORY;
    }
    for (size_t i = 0; i < packed_bytes; i++) {
        uint8_t b = packed_buf[i];
        unpacked[2 * i + 0] = (uint8_t)(b & 0x0Fu);
        unpacked[2 * i + 1] = (uint8_t)((b >> 4) & 0x0Fu);
    }
    int64_t dims_f4[4] = {dims_u8[0], dims_u8[1], dims_u8[2], dims_u8[3] * 2};
    PtStatus st = pt_upload_buffer_with_layout(dev_i, unpacked, PJRT_Buffer_Type_F4E2M1FN,
                                               dims_f4, 4, layout, out_buf);
    free(unpacked);
    if (st != PT_OK) {
        loader_err(err, err_cap, "pt_upload_buffer_with_layout(%s, F4E2M1FN, dev=%d, rep=%d) failed: %s",
                   name, dev_i, rep, pt_log());
    }
    return st;
}

static PtStatus load_stacked_mxfp4_slot_ex(PtErgoModel *m, const char *model_dir,
                                           int slot, const char *tensor_suffix,
                                           int64_t local_rows, int64_t full_rows,
                                           int64_t row_bytes, size_t n_local, const int *reps,
                                           bool is_f4_direct, const PtMemoryLayout *layout,
                                           char *err, size_t err_cap) {
    const PtErgoLoaderConfig *c = &m->cfg;
    int64_t M = c->n_layers - 1;
    int64_t E = c->experts;
    int total_shards = (int)(c->n_layers + 1);
    size_t exp_slice_bytes = (size_t)local_rows * (size_t)row_bytes;
    size_t layer_local_bytes = (size_t)E * exp_slice_bytes;
    size_t full_layer_bytes = (size_t)E * (size_t)full_rows * (size_t)row_bytes;
    size_t dev_total_bytes = (size_t)M * layer_local_bytes;

    PtStatus st = pt_replicated_alloc(n_local, &m->slots[slot]);
    if (st != PT_OK) return st;

    uint8_t *dev_buf = (uint8_t *)malloc(dev_total_bytes ? dev_total_bytes : 1);
    if (!dev_buf) {
        loader_err(err, err_cap, "oom allocating %zu B for %s", dev_total_bytes, tensor_suffix);
        return PT_MEMORY;
    }

    int64_t dims[4] = {M, E, local_rows, row_bytes};
    char path[1024];
    char tname[160];
    for (size_t d = 0; d < n_local; d++) {
        size_t rep = (size_t)reps[d];
        for (int64_t mi = 0; mi < M; mi++) {
            int64_t layer = mi + 1;
            snprintf(path, sizeof path, "%s/model-%05d-of-%05d.safetensors",
                     model_dir, (int)(layer + 2), total_shards);
            StShard sh;
            if (!st_shard_open(&sh, path, err, err_cap)) {
                free(dev_buf);
                return PT_DEVICE;
            }
            snprintf(tname, sizeof tname, "layers.%lld.feed_forward.%s",
                     (long long)layer, tensor_suffix);
            const uint8_t *src = (const uint8_t *)st_shard_tensor(&sh, tname, "U8", full_layer_bytes, err, err_cap);
            if (!src) {
                st_shard_close(&sh);
                free(dev_buf);
                return PT_ARGUMENT;
            }
            uint8_t *dst_layer = dev_buf + (size_t)mi * layer_local_bytes;
            for (int64_t e = 0; e < E; e++) {
                memcpy(dst_layer + (size_t)e * exp_slice_bytes,
                       src + ((size_t)e * (size_t)full_rows + rep * (size_t)local_rows) * (size_t)row_bytes,
                       exp_slice_bytes);
            }
            st_shard_close_ex(&sh, false);
        }
        st = upload_mxfp4_dev_buf((int)d, dev_buf, dev_total_bytes, dims, is_f4_direct, layout,
                                  &m->slots[slot].dev[d], tensor_suffix, (int)rep, err, err_cap);
        if (st != PT_OK) {
            free(dev_buf);
            return st;
        }
    }
    free(dev_buf);
    m->bytes_per_device += dev_total_bytes;
    return PT_OK;
}

/* Stream all 4 MXFP4 stacked tensors in memory-bounded device batches (single pass over
   the 63 safetensors shards when host RAM fits all local devices' shards, falling back
   to per-tensor single-device streaming on small-RAM hosts). */
static PtStatus load_all_mxfp4_slots(PtErgoModel *m, const char *model_dir,
                                     size_t n_local, const int *reps,
                                     const PtErgoLoadOptions *opts,
                                     char *err, size_t err_cap) {
    const PtErgoLoaderConfig *c = &m->cfg;
    int64_t M = c->n_layers - 1;
    int64_t E = c->experts;
    int64_t h = c->hidden;
    int64_t h_loc = h / c->tp_ways;
    int64_t moe_loc = c->moe_inter / c->tp_ways;
    int total_shards = (int)(c->n_layers + 1);
    bool f4_direct = opts && opts->mxfp4_f4_direct;

    const int slots[4] = {
        PT_ERGO_ARG_M_UP_P, PT_ERGO_ARG_M_UP_S, PT_ERGO_ARG_M_DN_P, PT_ERGO_ARG_M_DN_S
    };
    const char *names[4] = {
        "up_proj", "up_proj_scale", "down_proj", "down_proj_scale"
    };
    const bool is_f4_slot[4] = {f4_direct, false, f4_direct, false};
    const int64_t local_rows[4] = {moe_loc, moe_loc, h_loc, h_loc};
    const int64_t full_rows[4] = {c->moe_inter, c->moe_inter, h, h};
    const int64_t row_bytes[4] = {h / 2, h / 32, c->moe_inter / 2, c->moe_inter / 32};
    const PtMemoryLayout *lays[4];
    size_t dev_bytes[4];
    size_t sum_dev_bytes = 0;
    for (int t = 0; t < 4; t++) {
        lays[t] = opts ? opt_layout_for(opts->param_layouts, opts->num_param_layouts, slots[t]) : NULL;
        dev_bytes[t] = (size_t)M * (size_t)E * (size_t)local_rows[t] * (size_t)row_bytes[t];
        sum_dev_bytes += dev_bytes[t];
    }

    size_t ram_budget = detect_mxfp4_ram_budget();
    if (sum_dev_bytes == 0 || sum_dev_bytes > ram_budget) {
        PtStatus st = PT_OK;
        for (int t = 0; t < 4 && st == PT_OK; t++) {
            st = load_stacked_mxfp4_slot_ex(m, model_dir, slots[t], names[t],
                                            local_rows[t], full_rows[t], row_bytes[t],
                                            n_local, reps, is_f4_slot[t], lays[t], err, err_cap);
        }
        return st;
    }

    size_t dev_batch = ram_budget / sum_dev_bytes;
    if (dev_batch < 1) dev_batch = 1;
    if (dev_batch > n_local) dev_batch = n_local;

    for (int t = 0; t < 4; t++) {
        PtStatus st = pt_replicated_alloc(n_local, &m->slots[slots[t]]);
        if (st != PT_OK) return st;
    }

    char path[1024];
    char tname[160];
    for (size_t b0 = 0; b0 < n_local; b0 += dev_batch) {
        size_t bn = n_local - b0;
        if (bn > dev_batch) bn = dev_batch;
        bool last_pass = (b0 + bn >= n_local);

        uint8_t *bufs[4][64] = {{0}};
        bool oom = false;
        for (int t = 0; t < 4 && !oom; t++) {
            for (size_t bi = 0; bi < bn; bi++) {
                bufs[t][bi] = (uint8_t *)malloc(dev_bytes[t] ? dev_bytes[t] : 1);
                if (!bufs[t][bi]) { oom = true; break; }
            }
        }
        if (oom) {
            for (int t = 0; t < 4; t++)
                for (size_t bi = 0; bi < bn; bi++) free(bufs[t][bi]);
            loader_err(err, err_cap, "oom allocating batched MXFP4 host staging (%zu B x %zu devs)",
                       sum_dev_bytes, bn);
            return PT_MEMORY;
        }

        PtStatus st = PT_OK;
        for (int64_t mi = 0; mi < M && st == PT_OK; mi++) {
            int64_t layer = mi + 1;
            snprintf(path, sizeof path, "%s/model-%05d-of-%05d.safetensors",
                     model_dir, (int)(layer + 2), total_shards);
            StShard sh;
            if (!st_shard_open(&sh, path, err, err_cap)) { st = PT_DEVICE; break; }

            for (int t = 0; t < 4; t++) {
                size_t full_layer_b = (size_t)E * (size_t)full_rows[t] * (size_t)row_bytes[t];
                size_t exp_slice_b = (size_t)local_rows[t] * (size_t)row_bytes[t];
                size_t layer_loc_b = (size_t)E * exp_slice_b;
                snprintf(tname, sizeof tname, "layers.%lld.feed_forward.%s",
                         (long long)layer, names[t]);
                const uint8_t *src = (const uint8_t *)st_shard_tensor(&sh, tname, "U8", full_layer_b, err, err_cap);
                if (!src) { st = PT_ARGUMENT; break; }
                for (size_t bi = 0; bi < bn; bi++) {
                    size_t rep = (size_t)reps[b0 + bi];
                    uint8_t *dst_layer = bufs[t][bi] + (size_t)mi * layer_loc_b;
                    for (int64_t e = 0; e < E; e++) {
                        memcpy(dst_layer + (size_t)e * exp_slice_b,
                               src + ((size_t)e * (size_t)full_rows[t] + rep * (size_t)local_rows[t]) * (size_t)row_bytes[t],
                               exp_slice_b);
                    }
                }
            }
            st_shard_close_ex(&sh, last_pass);
        }

        for (int t = 0; t < 4 && st == PT_OK; t++) {
            int64_t dims[4] = {M, E, local_rows[t], row_bytes[t]};
            for (size_t bi = 0; bi < bn && st == PT_OK; bi++) {
                size_t dev_i = b0 + bi;
                st = upload_mxfp4_dev_buf((int)dev_i, bufs[t][bi], dev_bytes[t], dims, is_f4_slot[t], lays[t],
                                          &m->slots[slots[t]].dev[dev_i], names[t], reps[dev_i], err, err_cap);
                free(bufs[t][bi]);
                bufs[t][bi] = NULL;
            }
        }
        for (int t = 0; t < 4; t++)
            for (size_t bi = 0; bi < bn; bi++) free(bufs[t][bi]);
        if (st != PT_OK) return st;
    }

    m->bytes_per_device += sum_dev_bytes;
    return PT_OK;
}

PtStatus pt_ergo_load_safetensors_ex(const char *model_dir, const PtErgoLoaderConfig *cfg,
                                     const PtErgoLoadOptions *opts, PtErgoModel *out,
                                     char *err_buf, size_t err_cap) {
    if (!model_dir || !out) return PT_ARGUMENT;
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    memset(out, 0, sizeof *out);
    if (!cfg_valid(cfg, err_buf, err_cap)) return PT_ARGUMENT;

    int64_t ep_ways = (opts && opts->ep_ways > 0) ? opts->ep_ways : cfg->tp_ways;
    bool fp8_ep = opts && opts->mxfp4_f8e5m2_ep;
    bool bf16_kv = opts && opts->bf16_kv;
    bool fp8_dense = opts && opts->fp8_dense;
    if (ep_ways < cfg->tp_ways || ep_ways > 256 || (ep_ways % cfg->tp_ways) != 0) {
        loader_err(err_buf, err_cap, "invalid ep_ways=%lld for tp_ways=%lld",
                   (long long)ep_ways, (long long)cfg->tp_ways);
        return PT_ARGUMENT;
    }
    if (fp8_ep && (cfg->experts % ep_ways) != 0) {
        loader_err(err_buf, err_cap, "experts=%lld not divisible by ep_ways=%lld",
                   (long long)cfg->experts, (long long)ep_ways);
        return PT_ARGUMENT;
    }

    int reps[64];
    size_t n_local = 0;
    if (!resolve_replicas(ep_ways,
                          opts ? opts->replica_for_local_dev : NULL,
                          opts ? opts->num_local_devs : 0,
                          reps, &n_local, err_buf, err_cap)) {
        return (opts && opts->num_local_devs > 0) ? PT_ARGUMENT : PT_ABSENT;
    }

    int64_t loc_cap = (opts && opts->local_kv_cap > 0) ? opts->local_kv_cap : cfg->local_window;
    if (loc_cap < cfg->local_window) {
        loader_err(err_buf, err_cap, "local_kv_cap (%lld) < local_window (%lld)",
                   (long long)loc_cap, (long long)cfg->local_window);
        return PT_ARGUMENT;
    }

    double t0 = pt_seconds();
    out->cfg = *cfg;
    if (out->cfg.rope_theta <= 0.0) out->cfg.rope_theta = 1000000.0;
    out->local_kv_cap = loc_cap;
    out->ep_ways = ep_ways;
    out->bf16_kv = bf16_kv;
    out->mxfp4_f8e5m2_ep = fp8_ep;
    out->fp8_dense = fp8_dense;
    out->num_local_devs = n_local;
    if (opts && opts->param_layouts) {
        for (int k = 0; k < 4; k++) {
            const PtMemoryLayout *kl = opt_layout_for(opts->param_layouts, opts->num_param_layouts,
                                                      PT_ERGO_ARG_K_LOCAL + k);
            if (kl) out->kv_layouts[k] = *kl;
        }
    }

    const PtErgoLoaderConfig *c = &out->cfg;
    int64_t h = c->hidden;
    int64_t d = c->head_dim;
    int64_t hd = d / 2;
    int64_t q_dim = c->q_heads * d;
    int64_t kv_dim = c->kv_heads * d;
    int64_t q_loc = (c->q_heads / c->tp_ways) * d;
    int64_t kvh_loc = cfg_kvh_local(c);
    int64_t kv_loc = kvh_loc * d;
    int64_t qkv_loc = q_loc + 2 * kv_loc;
    int64_t dl = c->dense_inter / c->tp_ways;
    int64_t h_loc = h / c->tp_ways;
    int64_t sh_loc = c->shared_inter / c->tp_ways;
    int64_t vl = c->vocab / c->tp_ways;
    int64_t E = c->experts;
    int64_t M = c->n_layers - 1;
    int total_shards = (int)(c->n_layers + 1);

    PtStatus st = PT_OK;
    char path[1024];
    char tname[160];

    /* 1. Precomputed RoPE cos/sin tables [max_global_seq, head_dim/2] */
    {
        size_t rn = (size_t)c->max_global_seq * (size_t)hd;
        float *rc = (float *)malloc(rn * sizeof(float));
        float *rs = (float *)malloc(rn * sizeof(float));
        if (!rc || !rs) { free(rc); free(rs); goto fail_mem; }
        pt_ergo_precompute_rope(c->max_global_seq, d, c->rope_theta, rc, rs);
        int64_t dr[2] = {c->max_global_seq, hd};
        st = upload_rep_counted(out, PT_ERGO_ARG_ROPE_COS, n_local, rc, PJRT_Buffer_Type_F32, dr, 2, 4, opts);
        if (st == PT_OK) st = upload_rep_counted(out, PT_ERGO_ARG_ROPE_SIN, n_local, rs, PJRT_Buffer_Type_F32, dr, 2, 4, opts);
        free(rc);
        free(rs);
        if (st != PT_OK) goto fail_status;
    }

    /* 2. Zero-initialized KV caches (slots 4..7) */
    if (!opts || !opts->skip_kv_caches) {
        st = pt_ergo_reset_kv_caches(out);
        if (st != PT_OK) goto fail_status;
        int64_t ng = c->n_layers / c->global_every;
        int64_t nl = c->n_layers - ng;
        int64_t ngs = ng > 0 ? ng : 1;
        size_t kv_eb = bf16_kv ? 2 : 4;
        out->bytes_per_device += 2 * (size_t)nl * (size_t)loc_cap * (size_t)kvh_loc * (size_t)d * kv_eb;
        out->bytes_per_device += 2 * (size_t)ngs * (size_t)c->max_global_seq * (size_t)kvh_loc * (size_t)d * kv_eb;
    }

    /* 3. Shard 1: tok_embeddings.weight, norm.weight, output.weight */
    {
        StShard s1;
        snprintf(path, sizeof path, "%s/model-00001-of-%05d.safetensors", model_dir, total_shards);
        if (!st_shard_open(&s1, path, err_buf, err_cap)) { st = PT_DEVICE; goto fail_status; }

        const uint8_t *emb = (const uint8_t *)st_shard_tensor(&s1, "tok_embeddings.weight", "F32",
                                                              (size_t)c->vocab * (size_t)h * 4, err_buf, err_cap);
        const uint8_t *fn = (const uint8_t *)st_shard_tensor(&s1, "norm.weight", "F32",
                                                             (size_t)h * 4, err_buf, err_cap);
        const uint8_t *lm = (const uint8_t *)st_shard_tensor(&s1, "output.weight", "BF16",
                                                             (size_t)c->vocab * (size_t)h * 2, err_buf, err_cap);
        if (!emb || !fn || !lm) { st_shard_close(&s1); st = PT_ARGUMENT; goto fail_status; }

        const void *emb_ptrs[64];
        const void *lm_ptrs[64];
        for (size_t di = 0; di < n_local; di++) {
            size_t rep = (size_t)(reps[di] % c->tp_ways);
            emb_ptrs[di] = emb + rep * (size_t)vl * (size_t)h * 4;
            lm_ptrs[di] = lm + rep * (size_t)vl * (size_t)h * 2;
        }
        int64_t d_vlh[2] = {vl, h};
        int64_t d_h[1] = {h};
        st = upload_sharded_counted(out, PT_ERGO_ARG_TOK_EMB, n_local, emb_ptrs, PJRT_Buffer_Type_F32, d_vlh, 2, 4, opts);
        if (st == PT_OK) st = upload_rep_counted(out, PT_ERGO_ARG_FINAL_NORM, n_local, fn, PJRT_Buffer_Type_F32, d_h, 1, 4, opts);
        if (st == PT_OK) st = upload_sharded_dense_counted(out, PT_ERGO_ARG_LM_HEAD, n_local, lm_ptrs, d_vlh, 2, opts);
        st_shard_close_ex(&s1, true);
        if (st != PT_OK) goto fail_status;
    }

    /* 4. Shard 2: Layer 0 Dense (12 safetensors -> 14 slots including precomputed bg/rg) */
    {
        StShard s2;
        snprintf(path, sizeof path, "%s/model-00002-of-%05d.safetensors", model_dir, total_shards);
        if (!st_shard_open(&s2, path, err_buf, err_cap)) { st = PT_DEVICE; goto fail_status; }

        const uint8_t *an = (const uint8_t *)st_shard_tensor(&s2, "layers.0.attention_norm.weight", "F32", (size_t)h * 4, err_buf, err_cap);
        const uint8_t *wqkv = (const uint8_t *)st_shard_tensor(&s2, "layers.0.attention.wqkv.weight", "BF16", (size_t)(q_dim + 2 * kv_dim) * (size_t)h * 2, err_buf, err_cap);
        const uint8_t *qn = (const uint8_t *)st_shard_tensor(&s2, "layers.0.attention.q_norm.weight", "F32", (size_t)d * 4, err_buf, err_cap);
        const uint8_t *kn = (const uint8_t *)st_shard_tensor(&s2, "layers.0.attention.k_norm.weight", "F32", (size_t)d * 4, err_buf, err_cap);
        const uint8_t *wo = (const uint8_t *)st_shard_tensor(&s2, "layers.0.attention.wo.weight", "BF16", (size_t)h * (size_t)q_dim * 2, err_buf, err_cap);
        const uint8_t *pan = (const uint8_t *)st_shard_tensor(&s2, "layers.0.post_attention_norm.weight", "F32", (size_t)h * 4, err_buf, err_cap);
        const uint8_t *pars = (const uint8_t *)st_shard_tensor(&s2, "layers.0.post_attention_residual.scale", "F32", (size_t)h * 4, err_buf, err_cap);
        const uint8_t *fn = (const uint8_t *)st_shard_tensor(&s2, "layers.0.ffn_norm.weight", "F32", (size_t)h * 4, err_buf, err_cap);
        const uint8_t *up = (const uint8_t *)st_shard_tensor(&s2, "layers.0.feed_forward.up.weight", "BF16", (size_t)c->dense_inter * (size_t)h * 2, err_buf, err_cap);
        const uint8_t *dn = (const uint8_t *)st_shard_tensor(&s2, "layers.0.feed_forward.down.weight", "BF16", (size_t)h * (size_t)c->dense_inter * 2, err_buf, err_cap);
        const uint8_t *pfn = (const uint8_t *)st_shard_tensor(&s2, "layers.0.post_ffn_norm.weight", "F32", (size_t)h * 4, err_buf, err_cap);
        const uint8_t *pfrs = (const uint8_t *)st_shard_tensor(&s2, "layers.0.post_ffn_residual.scale", "F32", (size_t)h * 4, err_buf, err_cap);
        if (!an || !wqkv || !qn || !kn || !wo || !pan || !pars || !fn || !up || !dn || !pfn || !pfrs) {
            st_shard_close(&s2);
            st = PT_ARGUMENT;
            goto fail_status;
        }

        float *bg = (float *)malloc((size_t)h * 4);
        float *rg = (float *)malloc((size_t)h * 4);
        void **qkv_s = alloc_shard_ptrs(n_local, (size_t)qkv_loc * (size_t)h * 2);
        void **wo_s = alloc_shard_ptrs(n_local, (size_t)h * (size_t)q_loc * 2);
        void **dn_s = alloc_shard_ptrs(n_local, (size_t)h * (size_t)dl * 2);
        if (!bg || !rg || !qkv_s || !wo_s || !dn_s) {
            free(bg); free(rg); free_shard_ptrs(qkv_s, n_local); free_shard_ptrs(wo_s, n_local); free_shard_ptrs(dn_s, n_local);
            st_shard_close(&s2);
            goto fail_mem;
        }

        const void *up_ptrs[64];
        for (size_t di = 0; di < n_local; di++) {
            int64_t rep = (int64_t)(reps[di] % c->tp_ways);
            slice_wqkv_for_rank(wqkv, (uint16_t *)qkv_s[di], c, rep);
            slice_bf16_cols(wo, (uint16_t *)wo_s[di], h, q_dim, rep * q_loc, q_loc);
            up_ptrs[di] = up + (size_t)rep * (size_t)dl * (size_t)h * 2;
            slice_bf16_cols(dn, (uint16_t *)dn_s[di], h, c->dense_inter, rep * dl, dl);
        }

        int64_t d_h[1] = {h}, d_d[1] = {d};
        int64_t d_qkv[2] = {qkv_loc, h}, d_wo[2] = {h, q_loc};
        int64_t d_up[2] = {dl, h}, d_dn[2] = {h, dl};

        st = upload_rep_counted(out, PT_ERGO_ARG_L0_ATTN_NORM, n_local, an, PJRT_Buffer_Type_F32, d_h, 1, 4, opts);
        if (st == PT_OK) st = upload_sharded_dense_counted(out, PT_ERGO_ARG_L0_WQKV, n_local, (const void *const *)qkv_s, d_qkv, 2, opts);
        if (st == PT_OK) st = upload_rep_counted(out, PT_ERGO_ARG_L0_Q_NORM, n_local, qn, PJRT_Buffer_Type_F32, d_d, 1, 4, opts);
        if (st == PT_OK) st = upload_rep_counted(out, PT_ERGO_ARG_L0_K_NORM, n_local, kn, PJRT_Buffer_Type_F32, d_d, 1, 4, opts);
        if (st == PT_OK) st = upload_sharded_dense_counted(out, PT_ERGO_ARG_L0_WO, n_local, (const void *const *)wo_s, d_wo, 2, opts);
        if (st == PT_OK) st = upload_rep_counted(out, PT_ERGO_ARG_L0_POST_ATTN, n_local, pan, PJRT_Buffer_Type_F32, d_h, 1, 4, opts);
        if (st == PT_OK) {
            precompute_residual_gate_bytes(pars, (size_t)h, bg, rg);
            st = upload_rep_counted(out, PT_ERGO_ARG_L0_ATTN_BG, n_local, bg, PJRT_Buffer_Type_F32, d_h, 1, 4, opts);
        }
        if (st == PT_OK) st = upload_rep_counted(out, PT_ERGO_ARG_L0_ATTN_RG, n_local, rg, PJRT_Buffer_Type_F32, d_h, 1, 4, opts);
        if (st == PT_OK) st = upload_rep_counted(out, PT_ERGO_ARG_L0_FFN_NORM, n_local, fn, PJRT_Buffer_Type_F32, d_h, 1, 4, opts);
        if (st == PT_OK) st = upload_sharded_dense_counted(out, PT_ERGO_ARG_L0_UP, n_local, up_ptrs, d_up, 2, opts);
        if (st == PT_OK) st = upload_sharded_dense_counted(out, PT_ERGO_ARG_L0_DN, n_local, (const void *const *)dn_s, d_dn, 2, opts);
        if (st == PT_OK) st = upload_rep_counted(out, PT_ERGO_ARG_L0_POST_FFN, n_local, pfn, PJRT_Buffer_Type_F32, d_h, 1, 4, opts);
        if (st == PT_OK) {
            precompute_residual_gate_bytes(pfrs, (size_t)h, bg, rg);
            st = upload_rep_counted(out, PT_ERGO_ARG_L0_FFN_BG, n_local, bg, PJRT_Buffer_Type_F32, d_h, 1, 4, opts);
        }
        if (st == PT_OK) st = upload_rep_counted(out, PT_ERGO_ARG_L0_FFN_RG, n_local, rg, PJRT_Buffer_Type_F32, d_h, 1, 4, opts);

        free(bg); free(rg);
        free_shard_ptrs(qkv_s, n_local); free_shard_ptrs(wo_s, n_local); free_shard_ptrs(dn_s, n_local);
        st_shard_close_ex(&s2, true);
        if (st != PT_OK) goto fail_status;
    }

    /* 5. MoE shards 3..(n_layers+1): fuse dense + MXFP4 reads into ONE single pass whenever
       host RAM fits all local devices' MXFP4 slices (always true on v5p-64/128/256/512),
       enabling 0 GB boot disk streaming via /dev/shm + OA_DELETE_SHARD_AFTER_READ=1!
       In fp8_ep mode (mxfp4_f8e5m2_ep=true), converts each local device's E_loc = E / ep_ways
       full experts directly into 2^6-biased NN F8E5M2 ([M, E_loc, H, moe_inter] & [M, E_loc, moe_inter, H]),
       stores full [M, E_loc, H] m_enorm, NN col-sharded [M, sh_loc, H] m_sh_dn, and full [M, H] m_sh_norm. */
    bool loaded_mxfp4_single_pass = false;
    {
        int64_t moe_loc = c->moe_inter / c->tp_ways;
        int64_t e_loc = fp8_ep ? (E / ep_ways) : E;
        bool f4_direct = opts && opts->mxfp4_f4_direct;
        const int mx_slots[4] = {
            PT_ERGO_ARG_M_UP_P, PT_ERGO_ARG_M_UP_S, PT_ERGO_ARG_M_DN_P, PT_ERGO_ARG_M_DN_S
        };
        const char *mx_names[4] = {
            "up_proj", "up_proj_scale", "down_proj", "down_proj_scale"
        };
        const bool mx_is_f4[4] = {f4_direct, false, f4_direct, false};
        const int64_t mx_local_rows[4] = {moe_loc, moe_loc, h_loc, h_loc};
        const int64_t mx_full_rows[4] = {c->moe_inter, c->moe_inter, h, h};
        const int64_t mx_row_bytes[4] = {h / 2, h / 32, c->moe_inter / 2, c->moe_inter / 32};
        const PtMemoryLayout *mx_lays[4];
        size_t mx_dev_bytes[4];
        size_t sum_mx_dev_bytes = 0;
        for (int t = 0; t < 4; t++) {
            mx_lays[t] = opts ? opt_layout_for(opts->param_layouts, opts->num_param_layouts, mx_slots[t]) : NULL;
            if (fp8_ep) {
                mx_dev_bytes[t] = (t == 0 || t == 2)
                    ? ((size_t)M * (size_t)e_loc * (size_t)h * (size_t)c->moe_inter)
                    : 1;
            } else {
                mx_dev_bytes[t] = (size_t)M * (size_t)E * (size_t)mx_local_rows[t] * (size_t)mx_row_bytes[t];
            }
            sum_mx_dev_bytes += mx_dev_bytes[t];
        }
        size_t ram_budget = detect_mxfp4_ram_budget();
        bool single_pass_mxfp4 = fp8_ep || (sum_mx_dev_bytes > 0 && n_local <= 64 &&
                                            sum_mx_dev_bytes <= ram_budget / n_local);

        float *m_an = (float *)malloc((size_t)M * (size_t)h * 4);
        float *m_qn = (float *)malloc((size_t)M * (size_t)d * 4);
        float *m_kn = (float *)malloc((size_t)M * (size_t)d * 4);
        float *m_pan = (float *)malloc((size_t)M * (size_t)h * 4);
        float *m_abg = (float *)malloc((size_t)M * (size_t)h * 4);
        float *m_arg = (float *)malloc((size_t)M * (size_t)h * 4);
        float *m_fn = (float *)malloc((size_t)M * (size_t)h * 4);
        uint16_t *m_rw = (uint16_t *)malloc((size_t)M * (size_t)E * (size_t)h * 2);
        float *m_rb = (float *)malloc((size_t)M * (size_t)E * 4);
        float *m_pfn = (float *)malloc((size_t)M * (size_t)h * 4);
        float *m_fbg = (float *)malloc((size_t)M * (size_t)h * 4);
        float *m_frg = (float *)malloc((size_t)M * (size_t)h * 4);
        float *m_sh_norm_full = fp8_ep ? (float *)malloc((size_t)M * (size_t)h * 4) : NULL;

        void **m_wqkv = alloc_shard_ptrs(n_local, (size_t)M * (size_t)qkv_loc * (size_t)h * 2);
        void **m_wo = alloc_shard_ptrs(n_local, (size_t)M * (size_t)h * (size_t)q_loc * 2);
        void **m_enorm = alloc_shard_ptrs(n_local, fp8_ep
            ? ((size_t)M * (size_t)e_loc * (size_t)h * 4)
            : ((size_t)M * (size_t)E * (size_t)h_loc * 4));
        void **m_sh_up = alloc_shard_ptrs(n_local, (size_t)M * (size_t)sh_loc * (size_t)h * 2);
        void **m_sh_dn = alloc_shard_ptrs(n_local, fp8_ep
            ? ((size_t)M * (size_t)sh_loc * (size_t)h * 2)
            : ((size_t)M * (size_t)h_loc * (size_t)c->shared_inter * 2));
        void **m_sh_norm = fp8_ep ? NULL : alloc_shard_ptrs(n_local, (size_t)M * (size_t)h_loc * 4);

        uint8_t *mx_bufs[4][64] = {{0}};
        if (single_pass_mxfp4) {
            bool mx_oom = false;
            for (int t = 0; t < 4 && !mx_oom; t++) {
                if (fp8_ep && (t == 1 || t == 3)) continue;
                for (size_t di = 0; di < n_local; di++) {
                    mx_bufs[t][di] = (uint8_t *)malloc(mx_dev_bytes[t] ? mx_dev_bytes[t] : 1);
                    if (!mx_bufs[t][di]) { mx_oom = true; break; }
                }
            }
            if (mx_oom) {
                for (int t = 0; t < 4; t++)
                    for (size_t di = 0; di < n_local; di++) { free(mx_bufs[t][di]); mx_bufs[t][di] = NULL; }
                if (fp8_ep) {
                    free(m_an); free(m_qn); free(m_kn); free(m_pan); free(m_abg); free(m_arg);
                    free(m_fn); free(m_rw); free(m_rb); free(m_pfn); free(m_fbg); free(m_frg);
                    free(m_sh_norm_full);
                    free_shard_ptrs(m_wqkv, n_local); free_shard_ptrs(m_wo, n_local); free_shard_ptrs(m_enorm, n_local);
                    free_shard_ptrs(m_sh_up, n_local); free_shard_ptrs(m_sh_dn, n_local);
                    goto fail_mem;
                }
                single_pass_mxfp4 = false;
            }
        }

        if (!m_an || !m_qn || !m_kn || !m_pan || !m_abg || !m_arg || !m_fn || !m_rw ||
            !m_rb || !m_pfn || !m_fbg || !m_frg || !m_wqkv || !m_wo || !m_enorm ||
            !m_sh_up || !m_sh_dn || (fp8_ep ? !m_sh_norm_full : !m_sh_norm)) {
            free(m_an); free(m_qn); free(m_kn); free(m_pan); free(m_abg); free(m_arg);
            free(m_fn); free(m_rw); free(m_rb); free(m_pfn); free(m_fbg); free(m_frg);
            free(m_sh_norm_full);
            free_shard_ptrs(m_wqkv, n_local); free_shard_ptrs(m_wo, n_local); free_shard_ptrs(m_enorm, n_local);
            free_shard_ptrs(m_sh_up, n_local); free_shard_ptrs(m_sh_dn, n_local); free_shard_ptrs(m_sh_norm, n_local);
            for (int t = 0; t < 4; t++)
                for (size_t di = 0; di < n_local; di++) free(mx_bufs[t][di]);
            goto fail_mem;
        }

        for (int64_t mi = 0; mi < M && st == PT_OK; mi++) {
            int64_t l = mi + 1;
            StShard sl;
            snprintf(path, sizeof path, "%s/model-%05d-of-%05d.safetensors", model_dir, (int)(l + 2), total_shards);
            if (!st_shard_open(&sl, path, err_buf, err_cap)) { st = PT_DEVICE; break; }

            #define GET_T(var, fmt, dt, sz_b) do { \
                snprintf(tname, sizeof tname, fmt, (long long)l); \
                var = (const uint8_t *)st_shard_tensor(&sl, tname, dt, (sz_b), err_buf, err_cap); \
                if (!(var)) { st = PT_ARGUMENT; } \
            } while (0)

            const uint8_t *an = NULL, *qn = NULL, *kn = NULL, *pan = NULL, *pars = NULL;
            const uint8_t *fn = NULL, *rb = NULL, *enw = NULL, *shnw = NULL, *pfn = NULL, *pfrs = NULL;
            const uint8_t *wqkv = NULL, *wo = NULL, *gk = NULL, *shu = NULL, *shd = NULL;

            GET_T(an, "layers.%lld.attention_norm.weight", "F32", (size_t)h * 4);
            if (st == PT_OK) GET_T(wqkv, "layers.%lld.attention.wqkv.weight", "BF16", (size_t)(q_dim + 2 * kv_dim) * (size_t)h * 2);
            if (st == PT_OK) GET_T(qn, "layers.%lld.attention.q_norm.weight", "F32", (size_t)d * 4);
            if (st == PT_OK) GET_T(kn, "layers.%lld.attention.k_norm.weight", "F32", (size_t)d * 4);
            if (st == PT_OK) GET_T(wo, "layers.%lld.attention.wo.weight", "BF16", (size_t)h * (size_t)q_dim * 2);
            if (st == PT_OK) GET_T(pan, "layers.%lld.post_attention_norm.weight", "F32", (size_t)h * 4);
            if (st == PT_OK) GET_T(pars, "layers.%lld.post_attention_residual.scale", "F32", (size_t)h * 4);
            if (st == PT_OK) GET_T(fn, "layers.%lld.ffn_norm.weight", "F32", (size_t)h * 4);
            if (st == PT_OK) GET_T(gk, "layers.%lld.feed_forward.gate_kernel", "BF16", (size_t)h * (size_t)E * 2);
            if (st == PT_OK) GET_T(rb, "layers.%lld.feed_forward.router_bias", "F32", (size_t)E * 4);
            if (st == PT_OK) GET_T(enw, "layers.%lld.feed_forward.expert_output_norm.scale", "F32", (size_t)E * (size_t)h * 4);
            if (st == PT_OK) GET_T(shu, "layers.%lld.feed_forward.shared_up_proj", "BF16", (size_t)h * (size_t)c->shared_inter * 2);
            if (st == PT_OK) GET_T(shd, "layers.%lld.feed_forward.shared_down_proj", "BF16", (size_t)c->shared_inter * (size_t)h * 2);
            if (st == PT_OK) GET_T(shnw, "layers.%lld.feed_forward.shared_expert_output_norm.scale", "F32", (size_t)h * 4);
            if (st == PT_OK) GET_T(pfn, "layers.%lld.post_ffn_norm.weight", "F32", (size_t)h * 4);
            if (st == PT_OK) GET_T(pfrs, "layers.%lld.post_ffn_residual.scale", "F32", (size_t)h * 4);
            #undef GET_T

            if (st == PT_OK) {
                memcpy(m_an + (size_t)mi * (size_t)h, an, (size_t)h * 4);
                memcpy(m_qn + (size_t)mi * (size_t)d, qn, (size_t)d * 4);
                memcpy(m_kn + (size_t)mi * (size_t)d, kn, (size_t)d * 4);
                memcpy(m_pan + (size_t)mi * (size_t)h, pan, (size_t)h * 4);
                precompute_residual_gate_bytes(pars, (size_t)h, m_abg + (size_t)mi * (size_t)h, m_arg + (size_t)mi * (size_t)h);
                memcpy(m_fn + (size_t)mi * (size_t)h, fn, (size_t)h * 4);
                transpose_bf16_out_slice(gk, m_rw + (size_t)mi * (size_t)E * (size_t)h, h, E, 0, E);
                memcpy(m_rb + (size_t)mi * (size_t)E, rb, (size_t)E * 4);
                memcpy(m_pfn + (size_t)mi * (size_t)h, pfn, (size_t)h * 4);
                precompute_residual_gate_bytes(pfrs, (size_t)h, m_fbg + (size_t)mi * (size_t)h, m_frg + (size_t)mi * (size_t)h);
                if (fp8_ep) {
                    memcpy(m_sh_norm_full + (size_t)mi * (size_t)h, shnw, (size_t)h * 4);
                }

                for (size_t di = 0; di < n_local; di++) {
                    int64_t ep_rep = (int64_t)reps[di];
                    int64_t rep = ep_rep % c->tp_ways;
                    slice_wqkv_for_rank(wqkv, (uint16_t *)m_wqkv[di] + (size_t)mi * (size_t)qkv_loc * (size_t)h, c, rep);
                    slice_bf16_cols(wo, (uint16_t *)m_wo[di] + (size_t)mi * (size_t)h * (size_t)q_loc, h, q_dim, rep * q_loc, q_loc);
                    transpose_bf16_out_slice(shu, (uint16_t *)m_sh_up[di] + (size_t)mi * (size_t)sh_loc * (size_t)h,
                                             h, c->shared_inter, rep * sh_loc, sh_loc);
                    if (fp8_ep) {
                        /* Full H expert_output_norm for local experts e_base .. e_base + e_loc - 1 */
                        int64_t e_base = ep_rep * e_loc;
                        memcpy((float *)m_enorm[di] + (size_t)mi * (size_t)e_loc * (size_t)h,
                               enw + (size_t)e_base * (size_t)h * 4, (size_t)e_loc * (size_t)h * 4);
                        /* NN col-sharded shared_down_proj: [shared_inter, H] -> direct row slice [sh_loc, H]! */
                        memcpy((uint16_t *)m_sh_dn[di] + (size_t)mi * (size_t)sh_loc * (size_t)h,
                               shd + (size_t)rep * (size_t)sh_loc * (size_t)h * 2,
                               (size_t)sh_loc * (size_t)h * 2);
                    } else {
                        float *en_dst = (float *)m_enorm[di] + (size_t)mi * (size_t)E * (size_t)h_loc;
                        for (int64_t e = 0; e < E; e++) {
                            memcpy(en_dst + (size_t)e * (size_t)h_loc,
                                   enw + ((size_t)e * (size_t)h + (size_t)rep * (size_t)h_loc) * 4,
                                   (size_t)h_loc * 4);
                        }
                        transpose_bf16_out_slice(shd, (uint16_t *)m_sh_dn[di] + (size_t)mi * (size_t)h_loc * (size_t)c->shared_inter,
                                                 c->shared_inter, h, rep * h_loc, h_loc);
                        memcpy((float *)m_sh_norm[di] + (size_t)mi * (size_t)h_loc,
                               shnw + (size_t)rep * (size_t)h_loc * 4, (size_t)h_loc * 4);
                    }
                }

                if (fp8_ep) {
                    size_t up_p_b = (size_t)E * (size_t)c->moe_inter * (size_t)(h / 2);
                    size_t up_s_b = (size_t)E * (size_t)c->moe_inter * (size_t)(h / 32);
                    size_t dn_p_b = (size_t)E * (size_t)h * (size_t)(c->moe_inter / 2);
                    size_t dn_s_b = (size_t)E * (size_t)h * (size_t)(c->moe_inter / 32);
                    snprintf(tname, sizeof tname, "layers.%lld.feed_forward.up_proj", (long long)l);
                    const uint8_t *upp = (const uint8_t *)st_shard_tensor(&sl, tname, "U8", up_p_b, err_buf, err_cap);
                    snprintf(tname, sizeof tname, "layers.%lld.feed_forward.up_proj_scale", (long long)l);
                    const uint8_t *ups = (const uint8_t *)st_shard_tensor(&sl, tname, "U8", up_s_b, err_buf, err_cap);
                    snprintf(tname, sizeof tname, "layers.%lld.feed_forward.down_proj", (long long)l);
                    const uint8_t *dnp = (const uint8_t *)st_shard_tensor(&sl, tname, "U8", dn_p_b, err_buf, err_cap);
                    snprintf(tname, sizeof tname, "layers.%lld.feed_forward.down_proj_scale", (long long)l);
                    const uint8_t *dns = (const uint8_t *)st_shard_tensor(&sl, tname, "U8", dn_s_b, err_buf, err_cap);
                    if (!upp || !ups || !dnp || !dns) {
                        st = PT_ARGUMENT;
                    } else {
                        size_t exp_f8_b = (size_t)h * (size_t)c->moe_inter;
                        size_t exp_upp_b = (size_t)c->moe_inter * (size_t)(h / 2);
                        size_t exp_ups_b = (size_t)c->moe_inter * (size_t)(h / 32);
                        size_t exp_dnp_b = (size_t)h * (size_t)(c->moe_inter / 2);
                        size_t exp_dns_b = (size_t)h * (size_t)(c->moe_inter / 32);
                        size_t n_jobs = n_local * (size_t)e_loc * 2u;
                        Fp8ConvertJob *jobs = (Fp8ConvertJob *)malloc(n_jobs * sizeof(Fp8ConvertJob));
                        if (!jobs) {
                            st = PT_MEMORY;
                        } else {
                            size_t ji = 0;
                            for (size_t di = 0; di < n_local; di++) {
                                int64_t e_base = (int64_t)reps[di] * e_loc;
                                uint8_t *dst_up = mx_bufs[0][di] + (size_t)mi * (size_t)e_loc * exp_f8_b;
                                uint8_t *dst_dn = mx_bufs[2][di] + (size_t)mi * (size_t)e_loc * exp_f8_b;
                                for (int64_t ei = 0; ei < e_loc; ei++) {
                                    size_t eg = (size_t)(e_base + ei);
                                    jobs[ji].packed = upp + eg * exp_upp_b;
                                    jobs[ji].scales = ups + eg * exp_ups_b;
                                    jobs[ji].dst_nn = dst_up + (size_t)ei * exp_f8_b;
                                    jobs[ji].rows = c->moe_inter;
                                    jobs[ji].cols = h;
                                    jobs[ji].ovf = 0;
                                    ji++;
                                    jobs[ji].packed = dnp + eg * exp_dnp_b;
                                    jobs[ji].scales = dns + eg * exp_dns_b;
                                    jobs[ji].dst_nn = dst_dn + (size_t)ei * exp_f8_b;
                                    jobs[ji].rows = h;
                                    jobs[ji].cols = c->moe_inter;
                                    jobs[ji].ovf = 0;
                                    ji++;
                                }
                            }
                            run_fp8_convert_jobs(jobs, ji, &out->f8e5m2_overflow_count);
                            free(jobs);
                        }
                    }
                } else if (single_pass_mxfp4) {
                    for (int t = 0; t < 4 && st == PT_OK; t++) {
                        size_t full_layer_b = (size_t)E * (size_t)mx_full_rows[t] * (size_t)mx_row_bytes[t];
                        size_t exp_slice_b = (size_t)mx_local_rows[t] * (size_t)mx_row_bytes[t];
                        size_t layer_loc_b = (size_t)E * exp_slice_b;
                        snprintf(tname, sizeof tname, "layers.%lld.feed_forward.%s",
                                 (long long)l, mx_names[t]);
                        const uint8_t *src = (const uint8_t *)st_shard_tensor(&sl, tname, "U8", full_layer_b, err_buf, err_cap);
                        if (!src) { st = PT_ARGUMENT; break; }
                        for (size_t di = 0; di < n_local; di++) {
                            size_t rep = (size_t)(reps[di] % c->tp_ways);
                            uint8_t *dst_layer = mx_bufs[t][di] + (size_t)mi * layer_loc_b;
                            for (int64_t e = 0; e < E; e++) {
                                memcpy(dst_layer + (size_t)e * exp_slice_b,
                                       src + ((size_t)e * (size_t)mx_full_rows[t] + rep * (size_t)mx_local_rows[t]) * (size_t)mx_row_bytes[t],
                                       exp_slice_b);
                            }
                        }
                    }
                }
            }
            st_shard_close_ex(&sl, single_pass_mxfp4);
            if (st == PT_OK && M >= 16 && reps[0] == 0 && ((mi + 1) % 8 == 0 || mi + 1 == M)) {
                fprintf(stderr, "[tpu-ergo-loader] %s shards %lld/%lld (%.1fs, f8_ovf=%llu)\n",
                        fp8_ep ? "fp8-ep" : (single_pass_mxfp4 ? "single-pass" : "pass1"),
                        (long long)(mi + 1), (long long)M, pt_seconds() - t0,
                        (unsigned long long)out->f8e5m2_overflow_count);
            }
        }

        int64_t d_mh[2] = {M, h}, d_md[2] = {M, d}, d_me[2] = {M, E}, d_mhl[2] = {M, h_loc};
        int64_t d_mwqkv[3] = {M, qkv_loc, h}, d_mwo[3] = {M, h, q_loc};
        int64_t d_mrw[3] = {M, E, h};
        int64_t d_men[3] = {M, fp8_ep ? e_loc : E, fp8_ep ? h : h_loc};
        int64_t d_msu[3] = {M, sh_loc, h};
        int64_t d_msd[3] = {M, fp8_ep ? sh_loc : h_loc, fp8_ep ? h : c->shared_inter};

        if (st == PT_OK) st = upload_rep_counted(out, PT_ERGO_ARG_M_ATTN_NORM, n_local, m_an, PJRT_Buffer_Type_F32, d_mh, 2, 4, opts);
        if (st == PT_OK) st = upload_sharded_dense_counted(out, PT_ERGO_ARG_M_WQKV, n_local, (const void *const *)m_wqkv, d_mwqkv, 3, opts);
        if (st == PT_OK) st = upload_rep_counted(out, PT_ERGO_ARG_M_Q_NORM, n_local, m_qn, PJRT_Buffer_Type_F32, d_md, 2, 4, opts);
        if (st == PT_OK) st = upload_rep_counted(out, PT_ERGO_ARG_M_K_NORM, n_local, m_kn, PJRT_Buffer_Type_F32, d_md, 2, 4, opts);
        if (st == PT_OK) st = upload_sharded_dense_counted(out, PT_ERGO_ARG_M_WO, n_local, (const void *const *)m_wo, d_mwo, 3, opts);
        if (st == PT_OK) st = upload_rep_counted(out, PT_ERGO_ARG_M_POST_ATTN, n_local, m_pan, PJRT_Buffer_Type_F32, d_mh, 2, 4, opts);
        if (st == PT_OK) st = upload_rep_counted(out, PT_ERGO_ARG_M_ATTN_BG, n_local, m_abg, PJRT_Buffer_Type_F32, d_mh, 2, 4, opts);
        if (st == PT_OK) st = upload_rep_counted(out, PT_ERGO_ARG_M_ATTN_RG, n_local, m_arg, PJRT_Buffer_Type_F32, d_mh, 2, 4, opts);
        if (st == PT_OK) st = upload_rep_counted(out, PT_ERGO_ARG_M_FFN_NORM, n_local, m_fn, PJRT_Buffer_Type_F32, d_mh, 2, 4, opts);
        if (st == PT_OK) st = upload_rep_counted(out, PT_ERGO_ARG_M_ROUTER_W, n_local, m_rw, PJRT_Buffer_Type_BF16, d_mrw, 3, 2, opts);
        if (st == PT_OK) st = upload_rep_counted(out, PT_ERGO_ARG_M_ROUTER_B, n_local, m_rb, PJRT_Buffer_Type_F32, d_me, 2, 4, opts);
        if (st == PT_OK) st = upload_sharded_counted(out, PT_ERGO_ARG_M_ENORM, n_local, (const void *const *)m_enorm, PJRT_Buffer_Type_F32, d_men, 3, 4, opts);
        if (st == PT_OK) st = upload_sharded_dense_counted(out, PT_ERGO_ARG_M_SH_UP, n_local, (const void *const *)m_sh_up, d_msu, 3, opts);
        if (st == PT_OK) st = upload_sharded_dense_counted(out, PT_ERGO_ARG_M_SH_DN, n_local, (const void *const *)m_sh_dn, d_msd, 3, opts);
        if (st == PT_OK) {
            if (fp8_ep) st = upload_rep_counted(out, PT_ERGO_ARG_M_SH_NORM, n_local, m_sh_norm_full, PJRT_Buffer_Type_F32, d_mh, 2, 4, opts);
            else st = upload_sharded_counted(out, PT_ERGO_ARG_M_SH_NORM, n_local, (const void *const *)m_sh_norm, PJRT_Buffer_Type_F32, d_mhl, 2, 4, opts);
        }
        if (st == PT_OK) st = upload_rep_counted(out, PT_ERGO_ARG_M_POST_FFN, n_local, m_pfn, PJRT_Buffer_Type_F32, d_mh, 2, 4, opts);
        if (st == PT_OK) st = upload_rep_counted(out, PT_ERGO_ARG_M_FFN_BG, n_local, m_fbg, PJRT_Buffer_Type_F32, d_mh, 2, 4, opts);
        if (st == PT_OK) st = upload_rep_counted(out, PT_ERGO_ARG_M_FFN_RG, n_local, m_frg, PJRT_Buffer_Type_F32, d_mh, 2, 4, opts);

        free(m_an); free(m_qn); free(m_kn); free(m_pan); free(m_abg); free(m_arg);
        free(m_fn); free(m_rw); free(m_rb); free(m_pfn); free(m_fbg); free(m_frg);
        free(m_sh_norm_full);
        free_shard_ptrs(m_wqkv, n_local); free_shard_ptrs(m_wo, n_local); free_shard_ptrs(m_enorm, n_local);
        free_shard_ptrs(m_sh_up, n_local); free_shard_ptrs(m_sh_dn, n_local); free_shard_ptrs(m_sh_norm, n_local);

        if (fp8_ep) {
            int64_t d_up8[4] = {M, e_loc, h, c->moe_inter};
            int64_t d_dn8[4] = {M, e_loc, c->moe_inter, h};
            int64_t d_dum[4] = {1, 1, 1, 1};
            uint8_t z_dum = 0;
            if (st == PT_OK) st = pt_replicated_alloc(n_local, &out->slots[PT_ERGO_ARG_M_UP_P]);
            for (size_t di = 0; di < n_local && st == PT_OK; di++) {
                st = pt_upload_buffer_with_layout((int)di, mx_bufs[0][di], PJRT_Buffer_Type_F8E5M2,
                                                  d_up8, 4, mx_lays[0], &out->slots[PT_ERGO_ARG_M_UP_P].dev[di]);
                free(mx_bufs[0][di]); mx_bufs[0][di] = NULL;
            }
            if (st == PT_OK) st = pt_upload_replicated_with_layout(n_local, &z_dum, PJRT_Buffer_Type_U8,
                                                                   d_dum, 4, mx_lays[1], &out->slots[PT_ERGO_ARG_M_UP_S]);
            if (st == PT_OK) st = pt_replicated_alloc(n_local, &out->slots[PT_ERGO_ARG_M_DN_P]);
            for (size_t di = 0; di < n_local && st == PT_OK; di++) {
                st = pt_upload_buffer_with_layout((int)di, mx_bufs[2][di], PJRT_Buffer_Type_F8E5M2,
                                                  d_dn8, 4, mx_lays[2], &out->slots[PT_ERGO_ARG_M_DN_P].dev[di]);
                free(mx_bufs[2][di]); mx_bufs[2][di] = NULL;
            }
            if (st == PT_OK) st = pt_upload_replicated_with_layout(n_local, &z_dum, PJRT_Buffer_Type_U8,
                                                                   d_dum, 4, mx_lays[3], &out->slots[PT_ERGO_ARG_M_DN_S]);
            for (int t = 0; t < 4; t++)
                for (size_t di = 0; di < n_local; di++) free(mx_bufs[t][di]);
            if (st == PT_OK) {
                out->bytes_per_device += sum_mx_dev_bytes;
                loaded_mxfp4_single_pass = true;
            }
        } else if (single_pass_mxfp4) {
            for (int t = 0; t < 4 && st == PT_OK; t++) {
                st = pt_replicated_alloc(n_local, &out->slots[mx_slots[t]]);
                int64_t dims[4] = {M, E, mx_local_rows[t], mx_row_bytes[t]};
                for (size_t di = 0; di < n_local && st == PT_OK; di++) {
                    st = upload_mxfp4_dev_buf((int)di, mx_bufs[t][di], mx_dev_bytes[t], dims,
                                              mx_is_f4[t], mx_lays[t], &out->slots[mx_slots[t]].dev[di],
                                              mx_names[t], reps[di], err_buf, err_cap);
                    free(mx_bufs[t][di]);
                    mx_bufs[t][di] = NULL;
                }
            }
            for (int t = 0; t < 4; t++)
                for (size_t di = 0; di < n_local; di++) free(mx_bufs[t][di]);
            if (st == PT_OK) {
                out->bytes_per_device += sum_mx_dev_bytes;
                loaded_mxfp4_single_pass = true;
            }
        }
        if (st != PT_OK) goto fail_status;
    }

    /* 6. Pass 2 fallback (only on small-RAM single-host setups where single-pass didn't fit). */
    if (!loaded_mxfp4_single_pass) {
        st = load_all_mxfp4_slots(out, model_dir, n_local, reps, opts, err_buf, err_cap);
        if (st != PT_OK) goto fail_status;
    }

    out->load_seconds = pt_seconds() - t0;
    return PT_OK;

fail_mem:
    loader_err(err_buf, err_cap, "host memory allocation failed");
    st = PT_MEMORY;
fail_status:
    (void)pt_ergo_model_destroy(out);
    return st;
}

PtStatus pt_ergo_load_safetensors(const char *model_dir, const PtErgoLoaderConfig *cfg,
                                  PtErgoModel *out, char *err_buf, size_t err_cap) {
    return pt_ergo_load_safetensors_ex(model_dir, cfg, NULL, out, err_buf, err_cap);
}

/* ==========================================================================
   Amazon-FMR/Ergo-dspark 5-Layer Qwen3 Block-Diffusion Drafter Loader
   ========================================================================== */

static int64_t ds_cfg_kvh_local(const PtDsparkLoaderConfig *c) {
    if (c->kv_heads < 1 || c->tp_ways < 1) return 0;
    if (c->tp_ways <= c->kv_heads) {
        return (c->kv_heads % c->tp_ways == 0) ? (c->kv_heads / c->tp_ways) : 0;
    }
    return (c->tp_ways % c->kv_heads == 0) ? 1 : 0;
}

static bool ds_cfg_valid(const PtDsparkLoaderConfig *c, char *err, size_t err_cap) {
    if (!c) { loader_err(err, err_cap, "NULL DSpark loader config"); return false; }
    if (c->ds_layers < 1 || c->ds_layers > 16) {
        loader_err(err, err_cap, "ds_layers must be 1..16");
        return false;
    }
    if (c->hidden < 32 || c->q_heads < 1 || c->kv_heads < 1 ||
        c->head_dim < 2 || c->head_dim % 2 != 0 ||
        c->ds_inter < 1 || c->markov_rank < 1 || c->vocab < 1 || c->max_seq < 1) {
        loader_err(err, err_cap, "invalid DSpark dimensions");
        return false;
    }
    if (c->tp_ways < 1 || c->tp_ways > 64 ||
        c->q_heads % c->kv_heads != 0 || c->q_heads % c->tp_ways != 0 ||
        ds_cfg_kvh_local(c) < 1 ||
        (c->q_heads / c->tp_ways) % ds_cfg_kvh_local(c) != 0 ||
        c->hidden % c->tp_ways != 0 || c->ds_inter % c->tp_ways != 0 ||
        c->vocab % c->tp_ways != 0) {
        loader_err(err, err_cap, "invalid DSpark TP divisibility for tp_ways=%lld",
                   (long long)c->tp_ways);
        return false;
    }
    return true;
}

PtStatus pt_dspark_reset_kv_caches(PtDsparkModel *model) {
    if (!model) return PT_ARGUMENT;
    const PtDsparkLoaderConfig *c = &model->cfg;
    size_t n_local = model->num_local_devs > 0 ? model->num_local_devs : (size_t)c->tp_ways;
    int64_t kvh = ds_cfg_kvh_local(c);
    int64_t dims[4] = {c->ds_layers, c->max_seq, kvh, c->head_dim};
    PJRT_Buffer_Type kv_dt = model->bf16_kv ? PJRT_Buffer_Type_BF16 : PJRT_Buffer_Type_F32;
    size_t elem_b = model->bf16_kv ? 2 : 4;
    size_t kv_bytes = (size_t)c->ds_layers * (size_t)c->max_seq * (size_t)kvh * (size_t)c->head_dim * elem_b;

    void *zeros = calloc(1, kv_bytes ? kv_bytes : 1);
    if (!zeros) return PT_MEMORY;

    (void)pt_replicated_destroy(&model->slots[PT_DSPARK_SLOT_K_CACHE]);
    (void)pt_replicated_destroy(&model->slots[PT_DSPARK_SLOT_V_CACHE]);

    const PtMemoryLayout *lk = model->kv_layouts[0].valid ? &model->kv_layouts[0] : NULL;
    const PtMemoryLayout *lv = model->kv_layouts[1].valid ? &model->kv_layouts[1] : NULL;
    PtStatus st = pt_upload_replicated_with_layout(n_local, zeros, kv_dt, dims, 4, lk,
                                                   &model->slots[PT_DSPARK_SLOT_K_CACHE]);
    if (st == PT_OK) {
        st = pt_upload_replicated_with_layout(n_local, zeros, kv_dt, dims, 4, lv,
                                              &model->slots[PT_DSPARK_SLOT_V_CACHE]);
    }
    free(zeros);
    return st;
}

PtStatus pt_dspark_model_destroy(PtDsparkModel *model) {
    if (!model) return PT_OK;
    PtStatus first = PT_OK;
    for (int i = 0; i < PT_DSPARK_NUM_SLOTS; i++) {
        PtStatus st = pt_replicated_destroy(&model->slots[i]);
        if (first == PT_OK && st != PT_OK) first = st;
    }
    memset(model, 0, sizeof *model);
    return first;
}

PtStatus pt_dspark_load_safetensors(const char *dspark_dir, const PtDsparkLoaderConfig *cfg,
                                    const PtDsparkLoadOptions *opts, PtDsparkModel *out,
                                    char *err_buf, size_t err_cap) {
    if (!dspark_dir || !out) return PT_ARGUMENT;
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    memset(out, 0, sizeof *out);
    if (!ds_cfg_valid(cfg, err_buf, err_cap)) return PT_ARGUMENT;

    int64_t ep_ways = (opts && opts->ep_ways > 0) ? opts->ep_ways : cfg->tp_ways;
    bool bf16_kv = opts && opts->bf16_kv;
    bool rep_w1 = opts && opts->replicate_markov_w1;
    bool fp8_dspark = opts && opts->fp8_dspark;
    if (ep_ways < cfg->tp_ways || ep_ways > 256 || (ep_ways % cfg->tp_ways) != 0) {
        loader_err(err_buf, err_cap, "invalid DSpark ep_ways=%lld for tp_ways=%lld",
                   (long long)ep_ways, (long long)cfg->tp_ways);
        return PT_ARGUMENT;
    }

    int reps[64];
    size_t n_local = 0;
    if (!resolve_replicas(ep_ways,
                          opts ? opts->replica_for_local_dev : NULL,
                          opts ? opts->num_local_devs : 0,
                          reps, &n_local, err_buf, err_cap)) {
        return (opts && opts->num_local_devs > 0) ? PT_ARGUMENT : PT_ABSENT;
    }

    double t0 = pt_seconds();
    out->cfg = *cfg;
    out->bf16_kv = bf16_kv;
    out->fp8_dspark = fp8_dspark;
    out->num_local_devs = n_local;
    if (opts && opts->slot_layouts) {
        const PtMemoryLayout *lk = opt_layout_for(opts->slot_layouts, opts->num_slot_layouts, PT_DSPARK_SLOT_K_CACHE);
        const PtMemoryLayout *lv = opt_layout_for(opts->slot_layouts, opts->num_slot_layouts, PT_DSPARK_SLOT_V_CACHE);
        if (lk) out->kv_layouts[0] = *lk;
        if (lv) out->kv_layouts[1] = *lv;
    }

    const PtDsparkLoaderConfig *c = &out->cfg;
    int64_t Ld = c->ds_layers;
    int64_t h = c->hidden;
    int64_t d = c->head_dim;
    int64_t q_dim = c->q_heads * d;
    int64_t kv_dim = c->kv_heads * d;
    int64_t q_loc = (c->q_heads / c->tp_ways) * d;
    int64_t kvh_loc = ds_cfg_kvh_local(c);
    int64_t kv_loc = kvh_loc * d;
    int64_t qkv_loc = q_loc + 2 * kv_loc;
    int64_t h_loc = h / c->tp_ways;
    int64_t ds_loc = c->ds_inter / c->tp_ways;
    int64_t vl = c->vocab / c->tp_ways;
    int64_t R = c->markov_rank;

    char path[1024];
    snprintf(path, sizeof path, "%s/model.safetensors", dspark_dir);
    StShard sds;
    if (!st_shard_open_opts(&sds, path, false, err_buf, err_cap)) {
        return PT_DEVICE;
    }

    PtStatus st = PT_OK;
    float *hnorm = (float *)malloc((size_t)h * 4);
    float *fnorm = (float *)malloc((size_t)h * 4);
    float *in_norm = (float *)malloc((size_t)Ld * (size_t)h * 4);
    float *post_norm = (float *)malloc((size_t)Ld * (size_t)h * 4);
    float *q_norm = (float *)malloc((size_t)Ld * (size_t)d * 4);
    float *k_norm = (float *)malloc((size_t)Ld * (size_t)d * 4);

    void **fc_s = alloc_shard_ptrs(n_local, 5 * (size_t)h_loc * (size_t)h * 2);
    void **wqkv_s = alloc_shard_ptrs(n_local, (size_t)Ld * (size_t)qkv_loc * (size_t)h * 2);
    void **wo_s = alloc_shard_ptrs(n_local, (size_t)Ld * (size_t)h * (size_t)q_loc * 2);
    void **wgate_s = alloc_shard_ptrs(n_local, (size_t)Ld * (size_t)ds_loc * (size_t)h * 2);
    void **wup_s = alloc_shard_ptrs(n_local, (size_t)Ld * (size_t)ds_loc * (size_t)h * 2);
    void **wdown_s = alloc_shard_ptrs(n_local, (size_t)Ld * (size_t)h * (size_t)ds_loc * 2);

    if (!hnorm || !fnorm || !in_norm || !post_norm || !q_norm || !k_norm ||
        !fc_s || !wqkv_s || !wo_s || !wgate_s || !wup_s || !wdown_s) {
        loader_err(err_buf, err_cap, "host memory allocation failed for DSpark");
        st = PT_MEMORY;
        goto ds_cleanup;
    }

    /* 1. Top-level fc.weight [h, 5*h], hidden_norm, norm, markov_w1/w2 [vocab, R] */
    const uint8_t *fc = (const uint8_t *)st_shard_tensor(&sds, "fc.weight", "BF16",
                                                         (size_t)h * (size_t)(5 * h) * 2, err_buf, err_cap);
    const uint8_t *mw1 = (const uint8_t *)st_shard_tensor(&sds, "markov_head.markov_w1.weight", "BF16",
                                                          (size_t)c->vocab * (size_t)R * 2, err_buf, err_cap);
    const uint8_t *mw2 = (const uint8_t *)st_shard_tensor(&sds, "markov_head.markov_w2.weight", "BF16",
                                                          (size_t)c->vocab * (size_t)R * 2, err_buf, err_cap);
    if (!fc || !mw1 || !mw2 ||
        !st_shard_tensor_as_f32(&sds, "hidden_norm.weight", (size_t)h, hnorm, err_buf, err_cap) ||
        !st_shard_tensor_as_f32(&sds, "norm.weight", (size_t)h, fnorm, err_buf, err_cap)) {
        st = PT_ARGUMENT;
        goto ds_cleanup;
    }

    for (size_t di = 0; di < n_local; di++) {
        int64_t rep = (int64_t)(reps[di] % c->tp_ways);
        const uint8_t *fc_rank = fc + (size_t)rep * (size_t)h_loc * (size_t)(5 * h) * 2;
        uint16_t *dst = (uint16_t *)fc_s[di];
        for (int t = 0; t < 5; t++) {
            slice_bf16_cols(fc_rank, dst + (size_t)t * (size_t)h_loc * (size_t)h,
                            h_loc, 5 * h, (int64_t)t * h, h);
        }
    }

    const void *mw1_ptrs[64];
    const void *mw2_ptrs[64];
    for (size_t di = 0; di < n_local; di++) {
        size_t rep = (size_t)(reps[di] % c->tp_ways);
        mw1_ptrs[di] = mw1 + rep * (size_t)vl * (size_t)R * 2;
        mw2_ptrs[di] = mw2 + rep * (size_t)vl * (size_t)R * 2;
    }

    /* 2. Stacked 5 Qwen3 layers */
    char tname[160];
    for (int64_t dl = 0; dl < Ld; dl++) {
        snprintf(tname, sizeof tname, "layers.%lld.input_layernorm.weight", (long long)dl);
        if (!st_shard_tensor_as_f32(&sds, tname, (size_t)h, in_norm + (size_t)dl * (size_t)h, err_buf, err_cap)) {
            st = PT_ARGUMENT; goto ds_cleanup;
        }
        snprintf(tname, sizeof tname, "layers.%lld.post_attention_layernorm.weight", (long long)dl);
        if (!st_shard_tensor_as_f32(&sds, tname, (size_t)h, post_norm + (size_t)dl * (size_t)h, err_buf, err_cap)) {
            st = PT_ARGUMENT; goto ds_cleanup;
        }
        snprintf(tname, sizeof tname, "layers.%lld.self_attn.q_norm.weight", (long long)dl);
        if (!st_shard_tensor_as_f32(&sds, tname, (size_t)d, q_norm + (size_t)dl * (size_t)d, err_buf, err_cap)) {
            st = PT_ARGUMENT; goto ds_cleanup;
        }
        snprintf(tname, sizeof tname, "layers.%lld.self_attn.k_norm.weight", (long long)dl);
        if (!st_shard_tensor_as_f32(&sds, tname, (size_t)d, k_norm + (size_t)dl * (size_t)d, err_buf, err_cap)) {
            st = PT_ARGUMENT; goto ds_cleanup;
        }

        snprintf(tname, sizeof tname, "layers.%lld.self_attn.q_proj.weight", (long long)dl);
        const uint8_t *qp = (const uint8_t *)st_shard_tensor(&sds, tname, "BF16", (size_t)q_dim * (size_t)h * 2, err_buf, err_cap);
        snprintf(tname, sizeof tname, "layers.%lld.self_attn.k_proj.weight", (long long)dl);
        const uint8_t *kp = (const uint8_t *)st_shard_tensor(&sds, tname, "BF16", (size_t)kv_dim * (size_t)h * 2, err_buf, err_cap);
        snprintf(tname, sizeof tname, "layers.%lld.self_attn.v_proj.weight", (long long)dl);
        const uint8_t *vp = (const uint8_t *)st_shard_tensor(&sds, tname, "BF16", (size_t)kv_dim * (size_t)h * 2, err_buf, err_cap);
        snprintf(tname, sizeof tname, "layers.%lld.self_attn.o_proj.weight", (long long)dl);
        const uint8_t *op = (const uint8_t *)st_shard_tensor(&sds, tname, "BF16", (size_t)h * (size_t)q_dim * 2, err_buf, err_cap);
        snprintf(tname, sizeof tname, "layers.%lld.mlp.gate_proj.weight", (long long)dl);
        const uint8_t *gp = (const uint8_t *)st_shard_tensor(&sds, tname, "BF16", (size_t)c->ds_inter * (size_t)h * 2, err_buf, err_cap);
        snprintf(tname, sizeof tname, "layers.%lld.mlp.up_proj.weight", (long long)dl);
        const uint8_t *up = (const uint8_t *)st_shard_tensor(&sds, tname, "BF16", (size_t)c->ds_inter * (size_t)h * 2, err_buf, err_cap);
        snprintf(tname, sizeof tname, "layers.%lld.mlp.down_proj.weight", (long long)dl);
        const uint8_t *dp = (const uint8_t *)st_shard_tensor(&sds, tname, "BF16", (size_t)h * (size_t)c->ds_inter * 2, err_buf, err_cap);
        if (!qp || !kp || !vp || !op || !gp || !up || !dp) {
            st = PT_ARGUMENT; goto ds_cleanup;
        }

        for (size_t di = 0; di < n_local; di++) {
            int64_t rep = (int64_t)(reps[di] % c->tp_ways);
            int64_t kv_rank = (c->tp_ways <= c->kv_heads) ? rep : (rep / (c->tp_ways / c->kv_heads));
            uint16_t *qkv_dst = (uint16_t *)wqkv_s[di] + (size_t)dl * (size_t)qkv_loc * (size_t)h;
            memcpy(qkv_dst, qp + (size_t)rep * (size_t)q_loc * (size_t)h * 2, (size_t)q_loc * (size_t)h * 2);
            memcpy(qkv_dst + (size_t)q_loc * (size_t)h, kp + (size_t)kv_rank * (size_t)kv_loc * (size_t)h * 2, (size_t)kv_loc * (size_t)h * 2);
            memcpy(qkv_dst + (size_t)(q_loc + kv_loc) * (size_t)h, vp + (size_t)kv_rank * (size_t)kv_loc * (size_t)h * 2, (size_t)kv_loc * (size_t)h * 2);

            slice_bf16_cols(op, (uint16_t *)wo_s[di] + (size_t)dl * (size_t)h * (size_t)q_loc, h, q_dim, rep * q_loc, q_loc);
            memcpy((uint16_t *)wgate_s[di] + (size_t)dl * (size_t)ds_loc * (size_t)h,
                   gp + (size_t)rep * (size_t)ds_loc * (size_t)h * 2, (size_t)ds_loc * (size_t)h * 2);
            memcpy((uint16_t *)wup_s[di] + (size_t)dl * (size_t)ds_loc * (size_t)h,
                   up + (size_t)rep * (size_t)ds_loc * (size_t)h * 2, (size_t)ds_loc * (size_t)h * 2);
            slice_bf16_cols(dp, (uint16_t *)wdown_s[di] + (size_t)dl * (size_t)h * (size_t)ds_loc, h, c->ds_inter, rep * ds_loc, ds_loc);
        }
    }

    /* 3. Upload all 14 weight slots + 2 zero-initialized KV caches */
    {
        #define DS_LAY(slot) (opts ? opt_layout_for(opts->slot_layouts, opts->num_slot_layouts, (slot)) : NULL)
        int64_t d_fc[3] = {5, h_loc, h};
        int64_t d_h[1] = {h};
        int64_t d_mk[2] = {vl, R};
        int64_t d_lh[2] = {Ld, h};
        int64_t d_ld[2] = {Ld, d};
        int64_t d_qkv[3] = {Ld, qkv_loc, h};
        int64_t d_wo[3] = {Ld, h, q_loc};
        int64_t d_gu[3] = {Ld, ds_loc, h};
        int64_t d_wd[3] = {Ld, h, ds_loc};

        st = upload_sharded_slot(&out->slots[PT_DSPARK_SLOT_FC], &out->bytes_per_device, n_local,
                                 (const void *const *)fc_s, PJRT_Buffer_Type_BF16, d_fc, 3, 2, DS_LAY(PT_DSPARK_SLOT_FC));
        if (st == PT_OK) st = upload_rep_slot(&out->slots[PT_DSPARK_SLOT_HIDDEN_NORM], &out->bytes_per_device, n_local,
                                              hnorm, PJRT_Buffer_Type_F32, d_h, 1, 4, DS_LAY(PT_DSPARK_SLOT_HIDDEN_NORM));
        if (st == PT_OK) st = upload_rep_slot(&out->slots[PT_DSPARK_SLOT_NORM], &out->bytes_per_device, n_local,
                                              fnorm, PJRT_Buffer_Type_F32, d_h, 1, 4, DS_LAY(PT_DSPARK_SLOT_NORM));
        if (st == PT_OK) {
            if (rep_w1) {
                int64_t d_mk_full[2] = {c->vocab, R};
                st = upload_rep_slot(&out->slots[PT_DSPARK_SLOT_MARKOV_W1], &out->bytes_per_device, n_local,
                                     mw1, PJRT_Buffer_Type_BF16, d_mk_full, 2, 2, DS_LAY(PT_DSPARK_SLOT_MARKOV_W1));
            } else {
                st = upload_sharded_slot(&out->slots[PT_DSPARK_SLOT_MARKOV_W1], &out->bytes_per_device, n_local,
                                         mw1_ptrs, PJRT_Buffer_Type_BF16, d_mk, 2, 2, DS_LAY(PT_DSPARK_SLOT_MARKOV_W1));
            }
        }
        if (st == PT_OK) st = upload_sharded_slot(&out->slots[PT_DSPARK_SLOT_MARKOV_W2], &out->bytes_per_device, n_local,
                                                  mw2_ptrs, PJRT_Buffer_Type_BF16, d_mk, 2, 2, DS_LAY(PT_DSPARK_SLOT_MARKOV_W2));
        if (st == PT_OK) st = upload_rep_slot(&out->slots[PT_DSPARK_SLOT_IN_NORM], &out->bytes_per_device, n_local,
                                              in_norm, PJRT_Buffer_Type_F32, d_lh, 2, 4, DS_LAY(PT_DSPARK_SLOT_IN_NORM));
        if (st == PT_OK) st = upload_rep_slot(&out->slots[PT_DSPARK_SLOT_POST_NORM], &out->bytes_per_device, n_local,
                                              post_norm, PJRT_Buffer_Type_F32, d_lh, 2, 4, DS_LAY(PT_DSPARK_SLOT_POST_NORM));
        if (st == PT_OK) st = upload_rep_slot(&out->slots[PT_DSPARK_SLOT_Q_NORM], &out->bytes_per_device, n_local,
                                              q_norm, PJRT_Buffer_Type_F32, d_ld, 2, 4, DS_LAY(PT_DSPARK_SLOT_Q_NORM));
        if (st == PT_OK) st = upload_rep_slot(&out->slots[PT_DSPARK_SLOT_K_NORM], &out->bytes_per_device, n_local,
                                              k_norm, PJRT_Buffer_Type_F32, d_ld, 2, 4, DS_LAY(PT_DSPARK_SLOT_K_NORM));
        if (st == PT_OK) st = upload_sharded_bf16_or_f8e4m3_slot(&out->slots[PT_DSPARK_SLOT_WQKV], &out->bytes_per_device, &out->f8e4m3_overflow_count,
                                                                 n_local, (const void *const *)wqkv_s, fp8_dspark, true, d_qkv, 3, DS_LAY(PT_DSPARK_SLOT_WQKV));
        if (st == PT_OK) st = upload_sharded_bf16_or_f8e4m3_slot(&out->slots[PT_DSPARK_SLOT_WO], &out->bytes_per_device, &out->f8e4m3_overflow_count,
                                                                 n_local, (const void *const *)wo_s, fp8_dspark, true, d_wo, 3, DS_LAY(PT_DSPARK_SLOT_WO));
        if (st == PT_OK) st = upload_sharded_bf16_or_f8e4m3_slot(&out->slots[PT_DSPARK_SLOT_WGATE], &out->bytes_per_device, &out->f8e4m3_overflow_count,
                                                                 n_local, (const void *const *)wgate_s, fp8_dspark, true, d_gu, 3, DS_LAY(PT_DSPARK_SLOT_WGATE));
        if (st == PT_OK) st = upload_sharded_bf16_or_f8e4m3_slot(&out->slots[PT_DSPARK_SLOT_WUP], &out->bytes_per_device, &out->f8e4m3_overflow_count,
                                                                 n_local, (const void *const *)wup_s, fp8_dspark, true, d_gu, 3, DS_LAY(PT_DSPARK_SLOT_WUP));
        if (st == PT_OK) st = upload_sharded_bf16_or_f8e4m3_slot(&out->slots[PT_DSPARK_SLOT_WDOWN], &out->bytes_per_device, &out->f8e4m3_overflow_count,
                                                                 n_local, (const void *const *)wdown_s, fp8_dspark, true, d_wd, 3, DS_LAY(PT_DSPARK_SLOT_WDOWN));
        #undef DS_LAY
    }

    if (st == PT_OK) {
        st = pt_dspark_reset_kv_caches(out);
        if (st == PT_OK) {
            out->bytes_per_device += 2 * (size_t)Ld * (size_t)c->max_seq * (size_t)kvh_loc * (size_t)d * (bf16_kv ? 2 : 4);
        }
    }

ds_cleanup:
    free(hnorm); free(fnorm); free(in_norm); free(post_norm); free(q_norm); free(k_norm);
    free_shard_ptrs(fc_s, n_local); free_shard_ptrs(wqkv_s, n_local); free_shard_ptrs(wo_s, n_local);
    free_shard_ptrs(wgate_s, n_local); free_shard_ptrs(wup_s, n_local); free_shard_ptrs(wdown_s, n_local);
    st_shard_close_ex(&sds, false);
    if (st != PT_OK) {
        (void)pt_dspark_model_destroy(out);
        return st;
    }
    out->load_seconds = pt_seconds() - t0;
    return PT_OK;
}
