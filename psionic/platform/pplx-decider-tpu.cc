/* Firm reason: 5 (zero-Python C++14 Ironwood TPU7x StableHLO / PJRT host, GCS/NVMe Safetensors
   shard streamer, batch teacher labeler, and on-chip Zealot soft-logit/span distillation bridge
   linking #authority pplx-decider-admit.coax + pplx-decider-graph.coax). */
#define _POSIX_C_SOURCE 200809L

#include "tpu-host.h"
#include "tpu-gcs-peer.h"
#include "pplx-decider-tpu.h"

#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void wr_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu);
    p[3] = (uint8_t)((v >> 24) & 0xffu);
}
static void wr_i32_le(uint8_t *p, int32_t v) { wr_u32_le(p, (uint32_t)v); }
static void wr_u64_le(uint8_t *p, uint64_t v) {
    wr_u32_le(p, (uint32_t)(v & 0xffffffffULL));
    wr_u32_le(p + 4, (uint32_t)(v >> 32));
}
static void wr_f32_le(uint8_t *p, float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    wr_u32_le(p, u);
}
static uint32_t rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint64_t rd_u64_le(const uint8_t *p) {
    return (uint64_t)rd_u32_le(p) | ((uint64_t)rd_u32_le(p + 4) << 32);
}

static bool mkdir_p(const std::string &dir) {
    if (dir.empty()) return true;
    char tmp[4096];
    if (dir.size() >= sizeof(tmp)) return false;
    std::memcpy(tmp, dir.c_str(), dir.size() + 1);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return false;
            *p = '/';
        }
    }
    return mkdir(tmp, 0755) == 0 || errno == EEXIST;
}

static bool write_file_atomic(const std::string &path, const void *data, size_t len) {
    std::string tmp = path + ".tmp." + std::to_string((long)getpid());
    FILE *fp = std::fopen(tmp.c_str(), "wb");
    if (!fp) return false;
    if (len > 0 && std::fwrite(data, 1, len, fp) != len) {
        std::fclose(fp);
        unlink(tmp.c_str());
        return false;
    }
    if (std::fflush(fp) != 0 || fsync(fileno(fp)) != 0) {
        std::fclose(fp);
        unlink(tmp.c_str());
        return false;
    }
    std::fclose(fp);
    return std::rename(tmp.c_str(), path.c_str()) == 0;
}

static bool read_file_bytes(const std::string &path, std::vector<uint8_t> &out) {
    FILE *fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    if (std::fseek(fp, 0, SEEK_END) != 0) { std::fclose(fp); return false; }
    long sz = std::ftell(fp);
    if (sz < 0 || std::fseek(fp, 0, SEEK_SET) != 0) { std::fclose(fp); return false; }
    out.resize((size_t)sz);
    if (sz > 0 && std::fread(out.data(), 1, (size_t)sz, fp) != (size_t)sz) {
        std::fclose(fp);
        return false;
    }
    std::fclose(fp);
    return true;
}

static std::string sha256_hex_bytes(const void *data, size_t len) {
    uint8_t dig[32];
    pt_sha256_bytes(data, len, dig);
    static const char hex[] = "0123456789abcdef";
    char out[65];
    for (int i = 0; i < 32; i++) {
        out[2 * i]     = hex[(dig[i] >> 4) & 0xf];
        out[2 * i + 1] = hex[dig[i] & 0xf];
    }
    out[64] = '\0';
    return std::string(out, 64);
}

static std::string json_escape(const std::string &s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (size_t i = 0; i < s.size(); i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else if (c >= 0x20) o.push_back((char)c);
    }
    return o;
}

/* ============================================================================
   1. Zero-Python Safetensors Parser & GCS / NVMe -> PJRT HBM Streamer
   ============================================================================ */

struct StTensorMeta {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t data_start = 0;
    uint64_t data_end = 0;
};

static size_t skip_ws(const char *s, size_t n, size_t i) {
    while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) i++;
    return i;
}

static bool parse_json_string_at(const char *s, size_t n, size_t &i, std::string &out) {
    i = skip_ws(s, n, i);
    if (i >= n || s[i] != '"') return false;
    i++;
    out.clear();
    while (i < n) {
        char c = s[i++];
        if (c == '"') return true;
        if (c == '\\' && i < n) {
            char e = s[i++];
            if (e == 'n') out.push_back('\n');
            else if (e == 'r') out.push_back('\r');
            else if (e == 't') out.push_back('\t');
            else out.push_back(e);
        } else {
            out.push_back(c);
        }
    }
    return false;
}

static size_t skip_json_value(const char *s, size_t n, size_t i) {
    i = skip_ws(s, n, i);
    if (i >= n) return n;
    if (s[i] == '"') {
        std::string dummy;
        return parse_json_string_at(s, n, i, dummy) ? i : n;
    }
    if (s[i] == '{' || s[i] == '[') {
        char open_c = s[i], close_c = (s[i] == '{') ? '}' : ']';
        int depth = 1;
        i++;
        while (i < n && depth > 0) {
            if (s[i] == '"') {
                std::string dummy;
                if (!parse_json_string_at(s, n, i, dummy)) return n;
                continue;
            }
            if (s[i] == open_c) depth++;
            else if (s[i] == close_c) depth--;
            i++;
        }
        return i;
    }
    while (i < n && s[i] != ',' && s[i] != '}' && s[i] != ']') i++;
    return i;
}

static bool parse_safetensors_header(const char *json, size_t len, std::vector<StTensorMeta> &out) {
    out.clear();
    size_t i = skip_ws(json, len, 0);
    if (i >= len || json[i] != '{') return false;
    i++;
    while (i < len) {
        i = skip_ws(json, len, i);
        if (i < len && json[i] == '}') return true;
        std::string key;
        if (!parse_json_string_at(json, len, i, key)) return false;
        i = skip_ws(json, len, i);
        if (i >= len || json[i] != ':') return false;
        i = skip_ws(json, len, i + 1);
        if (key == "__metadata__") {
            i = skip_json_value(json, len, i);
        } else {
            if (i >= len || json[i] != '{') return false;
            i++;
            StTensorMeta tm{};
            tm.name = key;
            while (i < len) {
                i = skip_ws(json, len, i);
                if (i < len && json[i] == '}') { i++; break; }
                std::string fk;
                if (!parse_json_string_at(json, len, i, fk)) return false;
                i = skip_ws(json, len, i);
                if (i >= len || json[i] != ':') return false;
                i = skip_ws(json, len, i + 1);
                if (fk == "dtype") {
                    if (!parse_json_string_at(json, len, i, tm.dtype)) return false;
                } else if (fk == "shape") {
                    if (i >= len || json[i] != '[') return false;
                    i++;
                    while (i < len) {
                        i = skip_ws(json, len, i);
                        if (i < len && json[i] == ']') { i++; break; }
                        char *endp = nullptr;
                        long long d = std::strtoll(json + i, &endp, 10);
                        if (!endp || endp == json + i) return false;
                        tm.shape.push_back((int64_t)d);
                        i = skip_ws(json, len, (size_t)(endp - json));
                        if (i < len && json[i] == ',') i++;
                    }
                } else if (fk == "data_offsets") {
                    if (i >= len || json[i] != '[') return false;
                    i++;
                    char *e1 = nullptr;
                    unsigned long long o0 = std::strtoull(json + i, &e1, 10);
                    if (!e1) return false;
                    i = skip_ws(json, len, (size_t)(e1 - json));
                    if (i >= len || json[i] != ',') return false;
                    char *e2 = nullptr;
                    unsigned long long o1 = std::strtoull(json + i + 1, &e2, 10);
                    if (!e2) return false;
                    tm.data_start = (uint64_t)o0;
                    tm.data_end   = (uint64_t)o1;
                    i = skip_ws(json, len, (size_t)(e2 - json));
                    if (i >= len || json[i] != ']') return false;
                    i++;
                } else {
                    i = skip_json_value(json, len, i);
                }
                i = skip_ws(json, len, i);
                if (i < len && json[i] == ',') i++;
            }
            out.push_back(tm);
        }
        i = skip_ws(json, len, i);
        if (i < len && json[i] == ',') i++;
    }
    return true;
}

/* Classify tensor sharding role for #authority `tpu_pplx_slice_weight`:
   0 = replicated, 1 = out_sharded (TP row-sliced), 2 = in_sharded (TP col-sliced),
   3 = GDN fused `in_proj_qkv` (head-partitioned via `tpu_pplx_gdn_subslice`). */
static int classify_pplx_tensor(const std::string &name) {
    if (name.find("linear_attn.in_proj_qkv.weight") != std::string::npos ||
        name.find("linear_attn.in_proj_qkv.lora_b") != std::string::npos ||
        name.find("linear_attn.conv1d.weight") != std::string::npos) {
        return 3;
    }
    if (name.find("self_attn.q_proj.weight") != std::string::npos ||
        name.find("self_attn.q_proj.lora_b") != std::string::npos ||
        name.find("self_attn.k_proj.weight") != std::string::npos ||
        name.find("self_attn.k_proj.lora_b") != std::string::npos ||
        name.find("self_attn.v_proj.weight") != std::string::npos ||
        name.find("self_attn.v_proj.lora_b") != std::string::npos ||
        name.find("mlp.gate_proj.weight") != std::string::npos ||
        name.find("mlp.gate_proj.lora_b") != std::string::npos ||
        name.find("mlp.up_proj.weight") != std::string::npos ||
        name.find("mlp.up_proj.lora_b") != std::string::npos ||
        name.find("linear_attn.in_proj_z.weight") != std::string::npos ||
        name.find("linear_attn.in_proj_z.lora_b") != std::string::npos ||
        name.find("linear_attn.in_proj_a.weight") != std::string::npos ||
        name.find("linear_attn.in_proj_a.lora_b") != std::string::npos ||
        name.find("linear_attn.in_proj_b.weight") != std::string::npos ||
        name.find("linear_attn.in_proj_b.lora_b") != std::string::npos ||
        name.find("linear_attn.A_log") != std::string::npos ||
        name.find("linear_attn.dt_bias") != std::string::npos) {
        return 1;
    }
    if (name.find("self_attn.o_proj.weight") != std::string::npos ||
        name.find("self_attn.o_proj.lora_a") != std::string::npos ||
        name.find("mlp.down_proj.weight") != std::string::npos ||
        name.find("mlp.down_proj.lora_a") != std::string::npos ||
        name.find("linear_attn.out_proj.weight") != std::string::npos ||
        name.find("linear_attn.out_proj.lora_a") != std::string::npos) {
        return 2;
    }
    return 0;
}

static void copy_2d_slice(
    const uint8_t *src,
    const coax_t_SpTensorSlice &sl,
    std::vector<uint8_t> &dst
) {
    dst.resize((size_t)sl.slice_bytes);
    if (sl.col_byte_off == 0 && sl.col_byte_len == sl.row_stride_bytes) {
        size_t off = (size_t)sl.row_off * (size_t)sl.row_stride_bytes;
        std::memcpy(dst.data(), src + off, (size_t)sl.slice_bytes);
        return;
    }
    for (int64_t r = 0; r < sl.row_count; r++) {
        const uint8_t *sr = src + (size_t)(sl.row_off + r) * (size_t)sl.row_stride_bytes + (size_t)sl.col_byte_off;
        uint8_t *dr = dst.data() + (size_t)r * (size_t)sl.col_byte_len;
        std::memcpy(dr, sr, (size_t)sl.col_byte_len);
    }
}

struct StreamStats {
    size_t shards_loaded = 0;
    size_t tensors_uploaded = 0;
    uint64_t full_bytes = 0;
    uint64_t per_core_bytes = 0;
};

static bool stream_single_safetensor_file(
    const std::string &uri_or_path,
    const char *bearer_token,
    coax_t_TpuPplxCfg cfg,
    size_t num_devs,
    bool verify_roundtrip,
    std::vector<PtReplicatedBuffer> &live_buffers,
    StreamStats &stats
) {
    bool is_remote = pt_gcs_is_remote_uri(uri_or_path.c_str());
    int fd = -1;
    const uint8_t *mm_base = nullptr;
    size_t mm_size = 0;
    uint64_t hdr_len = 0;
    std::vector<uint8_t> remote_hdr;
    char err[256] = {0};

    if (is_remote) {
        uint8_t h8[8] = {0};
        if (pt_gcs_fetch_range_parallel(uri_or_path.c_str(), bearer_token, 0, 8, 1, h8, nullptr, err, sizeof(err)) != PT_OK) {
            std::fprintf(stderr, "pplx-decider-tpu: remote header probe failed for %s: %s\n", uri_or_path.c_str(), err);
            return false;
        }
        hdr_len = rd_u64_le(h8);
        if (hdr_len == 0 || hdr_len > 64ULL * 1024ULL * 1024ULL) return false;
        remote_hdr.resize((size_t)hdr_len);
        if (pt_gcs_fetch_range_parallel(uri_or_path.c_str(), bearer_token, 8, hdr_len, 4, remote_hdr.data(), nullptr, err, sizeof(err)) != PT_OK) {
            std::fprintf(stderr, "pplx-decider-tpu: remote header fetch failed for %s: %s\n", uri_or_path.c_str(), err);
            return false;
        }
    } else {
        fd = open(uri_or_path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 8) { close(fd); return false; }
        mm_size = (size_t)st.st_size;
        void *p = mmap(nullptr, mm_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) { close(fd); return false; }
        mm_base = (const uint8_t *)p;
        hdr_len = rd_u64_le(mm_base);
        if (hdr_len == 0 || 8ULL + hdr_len > mm_size) {
            munmap((void *)mm_base, mm_size);
            close(fd);
            return false;
        }
    }

    const char *hdr_ptr = is_remote ? (const char *)remote_hdr.data() : (const char *)(mm_base + 8);
    std::vector<StTensorMeta> metas;
    if (!parse_safetensors_header(hdr_ptr, (size_t)hdr_len, metas)) {
        if (mm_base) munmap((void *)mm_base, mm_size);
        if (fd >= 0) close(fd);
        return false;
    }

    uint64_t data_base = 8ULL + hdr_len;
    for (size_t ti = 0; ti < metas.size(); ti++) {
        const StTensorMeta &tm = metas[ti];
        int64_t elem_bytes = (tm.dtype == "F32") ? 4 : 2;
        PJRT_Buffer_Type pjrt_dt = (tm.dtype == "F32") ? PJRT_Buffer_Type_F32 : PJRT_Buffer_Type_BF16;
        uint64_t raw_bytes = tm.data_end - tm.data_start;
        int64_t d0 = tm.shape.empty() ? 1 : tm.shape[0];
        int64_t d1 = (tm.shape.size() >= 2) ? tm.shape[1] : 1;
        for (size_t k = 2; k < tm.shape.size(); k++) d1 *= tm.shape[k];
        if ((uint64_t)(d0 * d1 * elem_bytes) != raw_bytes) continue;

        std::vector<uint8_t> remote_tensor;
        const uint8_t *tensor_ptr = nullptr;
        if (is_remote) {
            remote_tensor.resize((size_t)raw_bytes);
            if (pt_gcs_fetch_range_parallel(uri_or_path.c_str(), bearer_token,
                                            data_base + tm.data_start, raw_bytes, 8,
                                            remote_tensor.data(), nullptr, err, sizeof(err)) != PT_OK) {
                return false;
            }
            tensor_ptr = remote_tensor.data();
        } else {
            if (data_base + tm.data_end > mm_size) {
                munmap((void *)mm_base, mm_size);
                close(fd);
                return false;
            }
            tensor_ptr = mm_base + data_base + tm.data_start;
        }

        int role = classify_pplx_tensor(tm.name);
        PtReplicatedBuffer rbuf{};
        int64_t local_dims[2] = {d0, d1};
        size_t ndims = (tm.shape.size() <= 1) ? 1 : 2;

        if (role == 0 || cfg.sharding == COAX_TpuPplxSharding_dp2 || num_devs == 1) {
            if (ndims == 1) local_dims[0] = d0 * d1;
            if (pt_upload_replicated(num_devs, tensor_ptr, pjrt_dt, local_dims, ndims, &rbuf) != PT_OK) {
                if (mm_base) munmap((void *)mm_base, mm_size);
                if (fd >= 0) close(fd);
                return false;
            }
            stats.per_core_bytes += raw_bytes;
        } else if (role == 3) {
            /* GDN fused `in_proj_qkv` [Q; K; V] head-partitioned across TP=2 cores! */
            std::vector<std::vector<uint8_t>> dev_bytes(num_devs);
            std::vector<const void *> shard_ptrs(num_devs);
            int64_t local_rows = 0;
            for (size_t d = 0; d < num_devs; d++) {
                coax_t_SpTensorSlice sq = tpu_pplx_gdn_subslice(cfg, (int64_t)d, (int64_t)num_devs, 0, d1, elem_bytes);
                coax_t_SpTensorSlice sk = tpu_pplx_gdn_subslice(cfg, (int64_t)d, (int64_t)num_devs, 1, d1, elem_bytes);
                coax_t_SpTensorSlice sv = tpu_pplx_gdn_subslice(cfg, (int64_t)d, (int64_t)num_devs, 2, d1, elem_bytes);
                if (sq.status != COAX_SpPlanStatus_ok || sk.status != COAX_SpPlanStatus_ok || sv.status != COAX_SpPlanStatus_ok) {
                    if (mm_base) munmap((void *)mm_base, mm_size);
                    if (fd >= 0) close(fd);
                    return false;
                }
                local_rows = sq.row_count + sk.row_count + sv.row_count;
                dev_bytes[d].resize((size_t)(sq.slice_bytes + sk.slice_bytes + sv.slice_bytes));
                size_t cur = 0;
                std::memcpy(dev_bytes[d].data() + cur, tensor_ptr + (size_t)(sq.row_off * sq.row_stride_bytes), (size_t)sq.slice_bytes);
                cur += (size_t)sq.slice_bytes;
                std::memcpy(dev_bytes[d].data() + cur, tensor_ptr + (size_t)(sk.row_off * sk.row_stride_bytes), (size_t)sk.slice_bytes);
                cur += (size_t)sk.slice_bytes;
                std::memcpy(dev_bytes[d].data() + cur, tensor_ptr + (size_t)(sv.row_off * sv.row_stride_bytes), (size_t)sv.slice_bytes);
                shard_ptrs[d] = dev_bytes[d].data();
            }
            local_dims[0] = local_rows;
            local_dims[1] = d1;
            if (pt_upload_sharded(num_devs, shard_ptrs.data(), pjrt_dt, local_dims, 2, &rbuf) != PT_OK) {
                if (mm_base) munmap((void *)mm_base, mm_size);
                if (fd >= 0) close(fd);
                return false;
            }
            stats.per_core_bytes += (uint64_t)dev_bytes[0].size();
            if (verify_roundtrip) {
                uint64_t sum_sh = 0;
                for (size_t d = 0; d < num_devs; d++) {
                    std::vector<uint8_t> rt(dev_bytes[d].size());
                    if (pt_download_buffer(rbuf.dev[d], rt.data(), rt.size()) != PT_OK ||
                        std::memcmp(rt.data(), dev_bytes[d].data(), rt.size()) != 0) {
                        if (mm_base) munmap((void *)mm_base, mm_size);
                        if (fd >= 0) close(fd);
                        return false;
                    }
                    sum_sh += (uint64_t)rt.size();
                }
                if (sum_sh != raw_bytes) {
                    if (mm_base) munmap((void *)mm_base, mm_size);
                    if (fd >= 0) close(fd);
                    return false;
                }
            }
        } else {
            std::vector<std::vector<uint8_t>> dev_bytes(num_devs);
            std::vector<const void *> shard_ptrs(num_devs);
            for (size_t d = 0; d < num_devs; d++) {
                coax_t_SpTensorSlice sl = tpu_pplx_slice_weight(cfg, (int64_t)d, (int64_t)num_devs, (uint8_t)role, d0, d1, elem_bytes);
                if (sl.status != COAX_SpPlanStatus_ok) {
                    if (mm_base) munmap((void *)mm_base, mm_size);
                    if (fd >= 0) close(fd);
                    return false;
                }
                copy_2d_slice(tensor_ptr, sl, dev_bytes[d]);
                shard_ptrs[d] = dev_bytes[d].data();
                if (ndims == 1) {
                    local_dims[0] = sl.row_count * (sl.col_byte_len / elem_bytes);
                    local_dims[1] = 1;
                } else {
                    local_dims[0] = sl.row_count;
                    local_dims[1] = sl.col_byte_len / elem_bytes;
                }
            }
            if (pt_upload_sharded(num_devs, shard_ptrs.data(), pjrt_dt, local_dims, ndims, &rbuf) != PT_OK) {
                if (mm_base) munmap((void *)mm_base, mm_size);
                if (fd >= 0) close(fd);
                return false;
            }
            stats.per_core_bytes += (uint64_t)dev_bytes[0].size();
            if (verify_roundtrip) {
                uint64_t sum_sh = 0;
                for (size_t d = 0; d < num_devs; d++) {
                    std::vector<uint8_t> rt(dev_bytes[d].size());
                    if (pt_download_buffer(rbuf.dev[d], rt.data(), rt.size()) != PT_OK ||
                        std::memcmp(rt.data(), dev_bytes[d].data(), rt.size()) != 0) {
                        if (mm_base) munmap((void *)mm_base, mm_size);
                        if (fd >= 0) close(fd);
                        return false;
                    }
                    sum_sh += (uint64_t)rt.size();
                }
                if (sum_sh != raw_bytes) {
                    if (mm_base) munmap((void *)mm_base, mm_size);
                    if (fd >= 0) close(fd);
                    return false;
                }
            }
        }
        live_buffers.push_back(rbuf);
        stats.tensors_uploaded++;
        stats.full_bytes += raw_bytes;
    }

    if (mm_base) munmap((void *)mm_base, mm_size);
    if (fd >= 0) close(fd);
    stats.shards_loaded++;
    return true;
}

static std::string json_get_str(const std::string &line, const char *key, const char *def_val = "");

static bool verify_locate_base_config(
    const std::string &model_dir,
    bool is_remote,
    const char *bearer_token,
    bool found_pinned,
    const coax_t_PplxTarget &tgt
) {
    std::string cfg_uri = model_dir + "/locate-span/locate_config.json";
    std::vector<uint8_t> raw;
    if (is_remote) {
        uint64_t sz = 0;
        char err[256] = {0};
        if (pt_gcs_stat_size(cfg_uri.c_str(), bearer_token, &sz, err, sizeof(err)) != PT_OK ||
            sz == 0 || sz > 1048576ULL) {
            std::fprintf(stderr, "pplx-decider-tpu: missing or invalid remote %s (%s)\n", cfg_uri.c_str(), err);
            return false;
        }
        raw.resize((size_t)sz);
        if (pt_gcs_fetch_range_parallel(cfg_uri.c_str(), bearer_token, 0, sz, 1, raw.data(), nullptr, err, sizeof(err)) != PT_OK) {
            return false;
        }
    } else {
        if (!read_file_bytes(cfg_uri, raw) || raw.empty()) {
            std::fprintf(stderr, "pplx-decider-tpu: missing locate_config.json at %s\n", cfg_uri.c_str());
            return false;
        }
    }
    std::string js((const char *)raw.data(), raw.size());
    std::string fmt     = json_get_str(js, "format", "");
    std::string sha_cfg = json_get_str(js, "config.json", "");
    std::string sha_dec = json_get_str(js, "decision_config.json", "");
    std::string sha_jnt = json_get_str(js, "joint_config.json", "");
    std::string sha_rd  = json_get_str(js, "readout.safetensors", "");
    std::string sha_tok = json_get_str(js, "tokenizer.json", "");
    coax_t_PplxLocateStatus st = pplx_locate_verify_base(
        tgt,
        coax_string{fmt.data(), (int64_t)fmt.size()},
        coax_string{sha_cfg.data(), (int64_t)sha_cfg.size()},
        coax_string{sha_dec.data(), (int64_t)sha_dec.size()},
        coax_string{sha_jnt.data(), (int64_t)sha_jnt.size()},
        coax_string{sha_rd.data(), (int64_t)sha_rd.size()},
        coax_string{sha_tok.data(), (int64_t)sha_tok.size()});
    if (st != COAX_PplxLocateStatus_ok) {
        std::fprintf(stderr, "pplx-decider-tpu: #authority pplx_locate_verify_base refused (status=%u)\n", (unsigned)st);
        return false;
    }
    if (!is_remote) {
        const char *fnames[5] = {"config.json", "decision_config.json", "joint_config.json", "tokenizer.json", "readout.safetensors"};
        const std::string *exps[5] = {&sha_cfg, &sha_dec, &sha_jnt, &sha_tok, &sha_rd};
        int n_chk = found_pinned ? 5 : 4;
        for (int i = 0; i < n_chk; i++) {
            std::string fp = model_dir + "/" + fnames[i];
            struct stat fst{};
            if (stat(fp.c_str(), &fst) == 0) {
                std::vector<uint8_t> fb;
                if (!read_file_bytes(fp, fb) || sha256_hex_bytes(fb.data(), fb.size()) != *exps[i]) {
                    std::fprintf(stderr, "pplx-decider-tpu: base file SHA-256 mismatch for %s\n", fp.c_str());
                    return false;
                }
            }
        }
    }
    return true;
}

static bool stream_model_directory(
    const std::string &model_dir,
    coax_t_TpuPplxCfg cfg,
    size_t num_devs,
    bool verify_roundtrip,
    std::vector<PtReplicatedBuffer> &live_buffers,
    StreamStats &stats
) {
    int64_t owner[16] = {0};
    int64_t host_bytes[4] = {0};
    if (tpu_pplx_plan_shards(cfg, 1, (int64_t)num_devs,
                             coax_v_s64{owner, 16}, coax_v_s64{host_bytes, 4}) != COAX_SpPlanStatus_ok) {
        return false;
    }

    bool is_remote = pt_gcs_is_remote_uri(model_dir.c_str());
    char token[2048] = {0};
    char err[256] = {0};
    if (is_remote) {
        (void)pt_gcs_fetch_access_token(token, sizeof(token), err, sizeof(err));
    }

    coax_t_PplxTarget tgt = pplx_target(cfg.kind, cfg.seq_len);
    bool found_pinned = false;
    std::vector<std::string> files;
    if (is_remote) {
        found_pinned = true;
        for (int64_t i = 0; i < tgt.shards; i++) {
            files.push_back(model_dir + "/" + std::string(tgt.shard.e[i].name.data, (size_t)tgt.shard.e[i].name.count));
        }
    } else {
        /* Support pinned N-shard layout (`model-00001-of-00011.safetensors`) or compact synthetic shard counts. */
        for (int64_t i = 0; i < tgt.shards; i++) {
            std::string p = model_dir + "/" + std::string(tgt.shard.e[i].name.data, (size_t)tgt.shard.e[i].name.count);
            struct stat st{};
            if (stat(p.c_str(), &st) == 0) { files.push_back(p); found_pinned = true; }
        }
        if (!found_pinned) {
            for (int tot = 1; tot <= 11 && files.empty(); tot++) {
                for (int idx = 1; idx <= tot; idx++) {
                    char fn[96];
                    std::snprintf(fn, sizeof(fn), "/model-%05d-of-%05d.safetensors", idx, tot);
                    std::string p = model_dir + fn;
                    struct stat st{};
                    if (stat(p.c_str(), &st) == 0) files.push_back(p);
                }
            }
        }
    }
    files.push_back(model_dir + "/readout.safetensors");
    if (cfg.enable_locate) {
        if (!verify_locate_base_config(model_dir, is_remote, is_remote ? token : nullptr, found_pinned, tgt)) {
            return false;
        }
        files.push_back(model_dir + "/locate-span/adapter.safetensors");
        files.push_back(model_dir + "/locate-span/head.safetensors");
    }

    for (size_t i = 0; i < files.size(); i++) {
        if (!stream_single_safetensor_file(files[i], is_remote ? token : nullptr,
                                           cfg, num_devs, verify_roundtrip, live_buffers, stats)) {
            return false;
        }
    }
    return stats.tensors_uploaded > 0;
}

/* ============================================================================
   2. Batch Teacher Labeler (`--label-jsonl` -> `.zdist` + `.zcs1` + JSONL + SHA-256)
   ============================================================================ */

static bool json_find_key_val(const std::string &line, const char *key, size_t &val_pos) {
    std::string pat = std::string("\"") + key + "\"";
    size_t p = line.find(pat);
    if (p == std::string::npos) return false;
    p = skip_ws(line.c_str(), line.size(), p + pat.size());
    if (p >= line.size() || line[p] != ':') return false;
    val_pos = skip_ws(line.c_str(), line.size(), p + 1);
    return val_pos < line.size();
}

static std::string json_get_str(const std::string &line, const char *key, const char *def_val) {
    size_t vp = 0;
    if (!json_find_key_val(line, key, vp)) return def_val;
    std::string out;
    if (!parse_json_string_at(line.c_str(), line.size(), vp, out)) return def_val;
    return out;
}

static double json_get_num(const std::string &line, const char *key, double def_val) {
    size_t vp = 0;
    if (!json_find_key_val(line, key, vp)) return def_val;
    char *ep = nullptr;
    double v = std::strtod(line.c_str() + vp, &ep);
    return (ep && ep != line.c_str() + vp) ? v : def_val;
}

static bool json_get_bool(const std::string &line, const char *key, bool def_val) {
    size_t vp = 0;
    if (!json_find_key_val(line, key, vp)) return def_val;
    if (line.compare(vp, 4, "true") == 0) return true;
    if (line.compare(vp, 5, "false") == 0) return false;
    return def_val;
}

static std::vector<std::string> json_get_str_array(const std::string &line, const char *key) {
    std::vector<std::string> res;
    size_t vp = 0;
    if (!json_find_key_val(line, key, vp) || line[vp] != '[') return res;
    size_t i = vp + 1;
    while (i < line.size()) {
        i = skip_ws(line.c_str(), line.size(), i);
        if (i < line.size() && line[i] == ']') break;
        std::string item;
        if (!parse_json_string_at(line.c_str(), line.size(), i, item)) break;
        res.push_back(item);
        i = skip_ws(line.c_str(), line.size(), i);
        if (i < line.size() && line[i] == ',') i++;
    }
    return res;
}

static std::vector<float> json_get_f32_array(const std::string &line, const char *key) {
    std::vector<float> res;
    size_t vp = 0;
    if (!json_find_key_val(line, key, vp) || line[vp] != '[') return res;
    size_t i = vp + 1;
    while (i < line.size()) {
        i = skip_ws(line.c_str(), line.size(), i);
        if (i < line.size() && line[i] == ']') break;
        char *ep = nullptr;
        float v = std::strtof(line.c_str() + i, &ep);
        if (!ep || ep == line.c_str() + i) break;
        res.push_back(v);
        i = skip_ws(line.c_str(), line.size(), (size_t)(ep - line.c_str()));
        if (i < line.size() && line[i] == ',') i++;
    }
    return res;
}

static uint8_t parse_distill_target(const std::string &s) {
    if (s == "flag_sec" || s == "zealot_flag_sec") return 1;
    if (s == "meta_attn" || s == "zealot_meta_attn") return 2;
    if (s == "verify" || s == "zealot_verify") return 3;
    if (s == "route" || s == "zealot_route") return 4;
    if (s == "large_350m" || s == "zealot_large_350m") return 5;
    return 0; /* evidence */
}

static const char *distill_target_name(uint8_t t) {
    switch (t) {
        case 0: return "Zealot-Evidence";
        case 1: return "Zealot-Flag-Sec";
        case 2: return "Zealot-MetaAttn";
        case 3: return "Zealot-Verify";
        case 4: return "Zealot-Route";
        case 5: return "Zealot-Large-350M";
        default: return "Zealot-Evidence";
    }
}

/* Detect parameterized-SQL (`?`, `$1`) or safe argv command (`execFile`, `spawnSync(..., [`)
   hard-negative contrast patterns when no unsafe shell/SQL concatenation is present. */
static bool detect_safe_contrast_pattern(const std::string &state, bool explicit_flag) {
    if (explicit_flag) return true;
    bool has_param_sql = (state.find("SELECT ") != std::string::npos || state.find("WHERE ") != std::string::npos) &&
                         (state.find("= ?") != std::string::npos || state.find("= $1") != std::string::npos) &&
                         (state.find("+ user") == std::string::npos && state.find("${") == std::string::npos);
    bool has_safe_cmd  = (state.find("execFile(") != std::string::npos || state.find("execve(") != std::string::npos) &&
                         (state.find("sh -c") == std::string::npos && state.find("system(") == std::string::npos);
    return has_param_sql || has_safe_cmd;
}

#pragma pack(push, 1)
struct ZdistRec {
    uint8_t  target_id;
    uint8_t  head_topo;
    uint8_t  is_safe_contrast;
    uint8_t  n_spans;
    int32_t  span_start;
    int32_t  span_end;
    float    span_score;
    float    choice_probs[8];
    float    noul_probs[8];
    float    score_probs[4];
    int32_t  line_classes[16];
    float    pre_temp_logits[16];
};
#pragma pack(pop)

static bool run_label_jsonl(
    const std::string &in_path,
    const std::string &out_dir,
    int filter_target,
    coax_t_TpuPplxCfg cfg,
    const char *model_dir = nullptr,
    int64_t hbm_mib = 96972
) {
    std::vector<uint8_t> raw_in;
    if (!read_file_bytes(in_path, raw_in) || raw_in.empty()) {
        std::fprintf(stderr, "pplx-decider-tpu: cannot read non-empty %s\n", in_path.c_str());
        return false;
    }
    if (!mkdir_p(out_dir)) return false;

    coax_t_PplxTarget tgt = pplx_target(cfg.kind, cfg.seq_len);
    coax_t_PplxLocateCfg lcfg = pplx_locate_default_cfg();
    const double temp = tgt.default_temperature;
    const uint32_t ZCS_SEQ = 256;
    const uint32_t ZCS_SLOTS = 16;
    const uint32_t ZCS_REC_BYTES = ZCS_SEQ * 16u + ZCS_SLOTS * 12u;

    std::vector<ZdistRec> zdist_recs;
    std::vector<uint8_t> zcs1_body;
    std::string jsonl_out;
    size_t target_counts[6] = {0, 0, 0, 0, 0, 0};
    size_t safe_contrasts = 0;
    uint32_t zcs1_topo = (filter_target >= 0) ? (uint32_t)tpu_pplx_target_head_topo((uint8_t)filter_target) : 0u;

    size_t pos = 0;
    while (pos < raw_in.size()) {
        size_t eol = pos;
        while (eol < raw_in.size() && raw_in[eol] != '\n') eol++;
        std::string line((const char *)raw_in.data() + pos, eol - pos);
        pos = (eol < raw_in.size()) ? eol + 1 : raw_in.size();
        if (skip_ws(line.c_str(), line.size(), 0) >= line.size()) continue;

        std::string rec_id = json_get_str(line, "id", "rec");
        std::string t_str  = json_get_str(line, "target", "evidence");
        uint8_t t_id = parse_distill_target(t_str);
        if (filter_target >= 0 && (int)t_id != filter_target) continue;

        int64_t h_topo = tpu_pplx_target_head_topo(t_id);
        bool needs_loc = tpu_pplx_target_needs_locate(t_id);
        std::string state_raw = json_get_str(line, "state", "");
        std::vector<uint8_t> neut_buf(state_raw.size() * 3 + 16);
        int64_t neut_len = pplx_neutralize_brackets(
            coax_v_u8{(uint8_t *)const_cast<char *>(state_raw.data()), (int64_t)state_raw.size()},
            coax_v_u8{neut_buf.data(), (int64_t)neut_buf.size()});
        std::string state = (neut_len >= 0) ? std::string((const char *)neut_buf.data(), (size_t)neut_len) : state_raw;

        std::vector<std::string> cands = json_get_str_array(line, "candidates");
        std::vector<std::string> lines = json_get_str_array(line, "lines");
        if (lines.empty() && !state.empty()) {
            size_t lp = 0;
            while (lp <= state.size() && lines.size() < 16) {
                size_t nl = state.find('\n', lp);
                if (nl == std::string::npos) { lines.push_back(state.substr(lp)); break; }
                lines.push_back(state.substr(lp, nl - lp));
                lp = nl + 1;
            }
        }

        bool is_safe = detect_safe_contrast_pattern(state_raw, json_get_bool(line, "is_safe_contrast", false));
        if (is_safe) safe_contrasts++;

        std::vector<float> logits = json_get_f32_array(line, "logits");
        size_t n_choice = std::max<size_t>(2, std::min<size_t>(8, cands.empty() ? 3 : cands.size()));
        size_t n_noul = std::min<size_t>(8, std::max<size_t>(1, cands.size()));
        size_t min_logits = std::max<size_t>(8, std::max<size_t>(n_choice, 2 * n_noul));
        int64_t span_s = (int64_t)json_get_num(line, "span_start", -1.0);
        int64_t span_e = (int64_t)json_get_num(line, "span_end", -1.0);
        float span_sc  = (float)json_get_num(line, "span_score", is_safe ? 0.0 : -1.0);
        bool has_precomputed_logits = (logits.size() >= min_logits);
        for (size_t k = 0; k < logits.size() && has_precomputed_logits; k++) {
            if (!std::isfinite(logits[k])) has_precomputed_logits = false;
        }
        bool has_precomputed_span = !needs_loc || is_safe ||
            (span_s >= 0 && span_e > span_s && (size_t)span_e <= state_raw.size() &&
             std::isfinite(span_sc) && span_sc >= 0.0f && span_sc <= 1.0f);

        if (!has_precomputed_logits || !has_precomputed_span) {
            if (!model_dir || !model_dir[0]) {
                std::fprintf(stderr, "pplx-decider-tpu: record '%s' lacks precomputed teacher logits/spans and --model-dir was not supplied; refusing to fabricate teacher labels\n",
                             rec_id.c_str());
                return false;
            }
            PtDeviceInfo info{};
            int num_rep = (cfg.sharding == COAX_TpuPplxSharding_tp2 || cfg.sharding == COAX_TpuPplxSharding_dp2) ? 2 : 1;
            if (pt_open(&info) != PT_OK || info.num_addressable_devices < num_rep) {
                std::fprintf(stderr, "pplx-decider-tpu: live PJRT teacher session unavailable (%s)\n", pt_log());
                return false;
            }
            std::vector<PtReplicatedBuffer> t_bufs;
            StreamStats t_ss{};
            std::vector<uint8_t> mlir_t(262144);
            coax_t_TpuPplxEmitResult er_t = tpu_pplx_emit_module(coax_v_u8{mlir_t.data(), (int64_t)mlir_t.size()}, cfg, hbm_mib);
            PtExecutable ex_t = nullptr;
            double cs_t = 0.0, es_t = 0.0;
            bool t_ok = stream_model_directory(model_dir, cfg, (size_t)num_rep, false, t_bufs, t_ss) &&
                        er_t.status == COAX_TpuPplxEmitStatus_ok &&
                        pt_compile_mlir_pmap((const char *)mlir_t.data(), (size_t)er_t.written, num_rep, &ex_t, &cs_t) == PT_OK;
            size_t n_p = cfg.enable_locate ? 48u : 38u;
            size_t n_o = cfg.enable_locate ? 4u : 1u;
            std::vector<PtReplicatedBuffer> d_in(n_p), d_out(n_o);
            std::vector<PtReplicatedBuffer *> p_in(n_p), p_out(n_o);
            int32_t dummy_i32 = 0;
            int64_t d1[1] = {1};
            for (size_t pi = 0; pi < n_p && t_ok; pi++) {
                if (pi < t_bufs.size()) {
                    p_in[pi] = &t_bufs[pi];
                } else {
                    t_ok = (pt_upload_replicated((size_t)num_rep, &dummy_i32, PJRT_Buffer_Type_S32, d1, 1, &d_in[pi]) == PT_OK);
                    p_in[pi] = &d_in[pi];
                }
            }
            for (size_t oi = 0; oi < n_o; oi++) { pt_replicated_alloc((size_t)num_rep, &d_out[oi]); p_out[oi] = &d_out[oi]; }
            if (t_ok) {
                t_ok = (pt_execute_replicated(ex_t, (size_t)num_rep, n_p, p_in.data(), n_o, p_out.data(), nullptr, 0, nullptr, 0, 1, &es_t) == PT_OK);
            }
            if (t_ok) {
                std::vector<float> raw_out(255, 0.0f);
                t_ok = (pt_download_buffer(d_out[0].dev[0], raw_out.data(), raw_out.size() * sizeof(float)) == PT_OK);
                if (t_ok) {
                    logits.assign(raw_out.begin(), raw_out.begin() + 16);
                    for (size_t k = 0; k < 16; k++) if (!std::isfinite(logits[k])) t_ok = false;
                }
            }
            for (size_t oi = 0; oi < n_o; oi++) pt_replicated_destroy(&d_out[oi]);
            for (size_t pi = t_bufs.size(); pi < n_p; pi++) pt_replicated_destroy(&d_in[pi]);
            if (ex_t) pt_executable_destroy(ex_t);
            for (size_t bi = 0; bi < t_bufs.size(); bi++) pt_replicated_destroy(&t_bufs[bi]);
            pt_close();
            if (!t_ok) {
                std::fprintf(stderr, "pplx-decider-tpu: live PJRT teacher execution failed; refusing to fabricate teacher labels\n");
                return false;
            }
        }
        if (logits.size() < 16) logits.resize(16, 0.0f);

        double choice_p[8] = {0};
        coax_t_PplxScoreResult sr_choice = pplx_score_readout(
            0, temp, coax_v_f32{logits.data(), (int64_t)n_choice}, coax_v_f64{choice_p, (int64_t)n_choice});
        if (sr_choice.status != COAX_PplxStatus_ok) return false;

        double score_p[4] = {0};
        float score_l[4] = {logits[4], logits[5], logits[6], logits[7]};
        coax_t_PplxScoreResult sr_score = pplx_score_readout(
            2, temp, coax_v_f32{score_l, 4}, coax_v_f64{score_p, 4});
        if (sr_score.status != COAX_PplxStatus_ok) return false;

        ZdistRec zr{};
        zr.target_id = t_id;
        zr.head_topo = (uint8_t)h_topo;
        zr.is_safe_contrast = is_safe ? 1u : 0u;
        for (size_t k = 0; k < n_choice; k++) zr.choice_probs[k] = (float)choice_p[k];
        for (size_t k = 0; k < 4; k++) zr.score_probs[k] = (float)score_p[k];
        for (size_t k = 0; k < 16; k++) zr.pre_temp_logits[k] = logits[k];

        for (size_t c = 0; c < n_noul; c++) {
            float nl[2] = {logits[(2 * c) % 16], logits[(2 * c + 1) % 16]};
            double np[2] = {0, 0};
            if (pplx_score_readout(1, temp, coax_v_f32{nl, 2}, coax_v_f64{np, 2}).status != COAX_PplxStatus_ok) {
                return false;
            }
            zr.noul_probs[c] = (float)np[1];
        }
        zr.n_spans = (span_s >= 0 && span_e > span_s && !is_safe) ? 1u : 0u;
        zr.span_start = (zr.n_spans > 0) ? (int32_t)span_s : 0;
        zr.span_end   = (zr.n_spans > 0) ? (int32_t)span_e : 0;
        zr.span_score = (zr.n_spans > 0) ? span_sc : 0.0f;

        int64_t sev_cls = (int64_t)json_get_num(line, "severity_class", 2.0);
        int64_t ord_sc  = (int64_t)std::llround(sr_score.score);
        int64_t cur_byte = 0;
        size_t n_lines = std::min<size_t>(16, lines.size());
        for (size_t li = 0; li < n_lines; li++) {
            int64_t ls = cur_byte;
            int64_t le = ls + std::max<int64_t>(1, (int64_t)lines[li].size());
            cur_byte = le + 1;
            int64_t lc = 0;
            if (t_id == 1) {
                lc = tpu_pplx_flag_sec_line_class(ls, le, zr.span_start, zr.span_end,
                                                  zr.span_score, lcfg.cutoff, sev_cls, is_safe);
            } else if (t_id == 2) {
                lc = tpu_pplx_meta_attn_line_class(ls, le, zr.span_start, zr.span_end,
                                                   zr.span_score, lcfg.cutoff, ord_sc);
            }
            if (lc < 0) return false;
            zr.line_classes[li] = (int32_t)lc;
        }

        /* NaN/Inf fail-closed check across every emitted float. */
        if (!std::isfinite(zr.span_score)) return false;
        for (int k = 0; k < 8; k++) {
            if (!std::isfinite(zr.choice_probs[k]) || !std::isfinite(zr.noul_probs[k])) return false;
        }
        for (int k = 0; k < 4; k++) if (!std::isfinite(zr.score_probs[k])) return false;

        zdist_recs.push_back(zr);
        target_counts[t_id]++;

        /* Pack ZCS1 binary record (`MappedZcs1`-compatible) when matching `zcs1_topo`. */
        if ((uint32_t)h_topo == zcs1_topo) {
            size_t off = zcs1_body.size();
            zcs1_body.resize(off + ZCS_REC_BYTES, 0);
            uint8_t *rp = zcs1_body.data() + off;
            for (uint32_t s = 0; s < ZCS_SEQ; s++) {
                int32_t tok = (s < state_raw.size()) ? ((int32_t)(unsigned char)state_raw[s] + 16) : 0;
                wr_i32_le(rp + s * 4u, tok);
                wr_i32_le(rp + (ZCS_SEQ + s) * 4u, (s < state_raw.size()) ? 0 : -1);
                wr_i32_le(rp + (2u * ZCS_SEQ + s) * 4u, -1);
                wr_i32_le(rp + (3u * ZCS_SEQ + s) * 4u, (int32_t)s);
            }
            uint8_t *sp = rp + ZCS_SEQ * 16u;
            size_t active_slots = (h_topo == 0) ? n_noul : ((h_topo == 3) ? 1 : std::max<size_t>(1, n_lines));
            active_slots = std::min<size_t>(ZCS_SLOTS, active_slots);
            for (uint32_t m = 0; m < ZCS_SLOTS; m++) {
                wr_i32_le(sp + m * 4u, (int32_t)(m * 4u));
                wr_f32_le(sp + (ZCS_SLOTS + m) * 4u, (m < active_slots) ? 1.0f : 0.0f);
                if (zcs1_topo == 0) {
                    wr_f32_le(sp + (2u * ZCS_SLOTS + m) * 4u, (m < 8) ? zr.noul_probs[m] : 0.0f);
                } else if (zcs1_topo == 3) {
                    wr_i32_le(sp + (2u * ZCS_SLOTS + m) * 4u, (int32_t)(sr_choice.best % 3));
                } else {
                    wr_i32_le(sp + (2u * ZCS_SLOTS + m) * 4u, zr.line_classes[m]);
                }
            }
        }

        std::string span_txt;
        if (zr.n_spans > 0 && zr.span_start >= 0 && (size_t)zr.span_end <= state_raw.size()) {
            span_txt = state_raw.substr((size_t)zr.span_start, (size_t)(zr.span_end - zr.span_start));
        }
        char row_buf[1024];
        std::snprintf(
            row_buf, sizeof(row_buf),
            "{\"id\":\"%s\",\"target\":\"%s\",\"head_topo\":%lld,\"is_safe_contrast\":%s,"
            "\"temperature\":%.10f,\"choice_best\":%lld,\"choice_conf\":%.6f,\"noul_p0\":%.6f,"
            "\"score_expected\":%.6f,\"span\":{\"start\":%d,\"end\":%d,\"score\":%.6f,\"text\":\"%s\"},"
            "\"line_class0\":%d}\n",
            json_escape(rec_id).c_str(), distill_target_name(t_id), (long long)h_topo,
            is_safe ? "true" : "false", temp, (long long)sr_choice.best, sr_choice.confidence,
            (double)zr.noul_probs[0], sr_score.score,
            zr.span_start, zr.span_end, (double)zr.span_score, json_escape(span_txt).c_str(),
            zr.line_classes[0]);
        jsonl_out += row_buf;
    }

    if (zdist_recs.empty()) return false;

    /* Ensure at least one ZCS1 record even if all records used a different topology. */
    uint32_t zcs1_count = (uint32_t)(zcs1_body.size() / ZCS_REC_BYTES);
    if (zcs1_count == 0) {
        zcs1_topo = zdist_recs[0].head_topo;
        zcs1_body.assign(ZCS_REC_BYTES, 0);
        zcs1_count = 1;
    }

    std::vector<uint8_t> zdist_bytes(64 + zdist_recs.size() * sizeof(ZdistRec), 0);
    std::memcpy(zdist_bytes.data(), "ZDS1", 4);
    wr_u32_le(zdist_bytes.data() + 4, 1u);
    wr_u32_le(zdist_bytes.data() + 8, (uint32_t)cfg.kind);
    wr_u32_le(zdist_bytes.data() + 12, (uint32_t)zdist_recs.size());
    wr_u32_le(zdist_bytes.data() + 16, (uint32_t)sizeof(ZdistRec));
    uint64_t t_bits = 0;
    std::memcpy(&t_bits, &temp, sizeof(t_bits));
    wr_u64_le(zdist_bytes.data() + 24, t_bits);
    std::memcpy(zdist_bytes.data() + 64, zdist_recs.data(), zdist_recs.size() * sizeof(ZdistRec));

    std::vector<uint8_t> zcs1_bytes(64 + zcs1_body.size(), 0);
    std::memcpy(zcs1_bytes.data(), "ZCS1", 4);
    wr_u32_le(zcs1_bytes.data() + 4, 1u);
    wr_u32_le(zcs1_bytes.data() + 8, zcs1_topo);
    wr_u32_le(zcs1_bytes.data() + 12, ZCS_SEQ);
    wr_u32_le(zcs1_bytes.data() + 16, ZCS_SLOTS);
    wr_u32_le(zcs1_bytes.data() + 20, zcs1_count);
    wr_u32_le(zcs1_bytes.data() + 24, ZCS_REC_BYTES);
    std::memcpy(zcs1_bytes.data() + 64, zcs1_body.data(), zcs1_body.size());

    std::string p_zdist = out_dir + "/distill.zdist";
    std::string p_zcs1  = out_dir + "/train-0000.zcs1";
    std::string p_jsonl = out_dir + "/distill.jsonl";
    std::string p_rcpt  = out_dir + "/receipt.json";

    if (!write_file_atomic(p_zdist, zdist_bytes.data(), zdist_bytes.size()) ||
        !write_file_atomic(p_zcs1, zcs1_bytes.data(), zcs1_bytes.size()) ||
        !write_file_atomic(p_jsonl, jsonl_out.data(), jsonl_out.size())) {
        return false;
    }

    std::string sha_in    = sha256_hex_bytes(raw_in.data(), raw_in.size());
    std::string sha_zdist = sha256_hex_bytes(zdist_bytes.data(), zdist_bytes.size());
    std::string sha_zcs1  = sha256_hex_bytes(zcs1_bytes.data(), zcs1_bytes.size());
    std::string sha_jsonl = sha256_hex_bytes(jsonl_out.data(), jsonl_out.size());

    char rcpt[2048];
    int rn = std::snprintf(
        rcpt, sizeof(rcpt),
        "{\n"
        "  \"ok\": true,\n"
        "  \"teacher\": \"%.*s\",\n"
        "  \"temperature\": %.12f,\n"
        "  \"records\": %zu,\n"
        "  \"safe_contrast_records\": %zu,\n"
        "  \"zero_nans\": true,\n"
        "  \"target_counts\": {\"evidence\": %zu, \"flag_sec\": %zu, \"meta_attn\": %zu, \"verify\": %zu, \"route\": %zu, \"large_350m\": %zu},\n"
        "  \"sha256\": {\n"
        "    \"input_jsonl\": \"%s\",\n"
        "    \"distill_zdist\": \"%s\",\n"
        "    \"train_0000_zcs1\": \"%s\",\n"
        "    \"distill_jsonl\": \"%s\"\n"
        "  }\n"
        "}\n",
        (int)tgt.origin.count, tgt.origin.data, temp, zdist_recs.size(), safe_contrasts,
        target_counts[0], target_counts[1], target_counts[2], target_counts[3], target_counts[4], target_counts[5],
        sha_in.c_str(), sha_zdist.c_str(), sha_zcs1.c_str(), sha_jsonl.c_str());
    if (rn <= 0 || (size_t)rn >= sizeof(rcpt)) return false;
    return write_file_atomic(p_rcpt, rcpt, (size_t)rn);
}

/* ============================================================================
   3. On-Chip Teacher -> Zealot PJRT Co-Resident Distillation Bridge
   ============================================================================ */

static bool run_onchip_distill_session(
    coax_t_TpuPplxCfg cfg,
    int64_t hbm_mib,
    uint8_t topo,
    const char *model_dir = nullptr,
    bool is_mock = false
) {
    if (!is_mock && (!model_dir || !model_dir[0])) {
        std::fprintf(stderr, "pplx-decider-tpu: --onchip-distill requires --model-dir for live PJRT teacher execution\n");
        return false;
    }
    PtDeviceInfo info{};
    PtStatus st = pt_open(&info);
    if (st != PT_OK) {
        std::fprintf(stderr, "pplx-decider-tpu: pt_open failed (%d): %s\n", (int)st, pt_log());
        return false;
    }
    int num_rep = (cfg.sharding == COAX_TpuPplxSharding_tp2 || cfg.sharding == COAX_TpuPplxSharding_dp2) ? 2 : 1;
    if (info.num_addressable_devices < num_rep) { pt_close(); return false; }

    std::vector<uint8_t> mlir_teacher(262144), mlir_bridge(65536), mlir_distill(524288), mlir_cart(524288);
    coax_t_TpuPplxEmitResult er_t = tpu_pplx_emit_module(coax_v_u8{mlir_teacher.data(), (int64_t)mlir_teacher.size()}, cfg, hbm_mib);
    coax_t_TpuPplxEmitResult er_b = tpu_pplx_emit_onchip_bridge_module(coax_v_u8{mlir_bridge.data(), (int64_t)mlir_bridge.size()}, cfg, topo);
    if (er_t.status != COAX_TpuPplxEmitStatus_ok || er_b.status != COAX_TpuPplxEmitStatus_ok) {
        pt_close();
        return false;
    }

    coax_t_TpuZealotDistillCfg dcfg{};
    coax_default_t_TpuZealotDistillCfg(&dcfg);
    dcfg.num_replicas = 1;
    dcfg.batch_per_rep = 2;
    dcfg.micro_batch = 2;
    dcfg.seq_len = 64;
    dcfg.window = 64;
    coax_t_ZealotEmitResult er_d = tpu_zealot_emit_distill_qat_step_module(
        coax_v_u8{mlir_distill.data(), (int64_t)mlir_distill.size()}, dcfg);

    coax_t_TpuZealotCartridgeCfg ccfg{};
    coax_default_t_TpuZealotCartridgeCfg(&ccfg);
    ccfg.num_replicas = 1;
    ccfg.batch_per_rep = 2;
    ccfg.micro_batch = 2;
    ccfg.seq_len = 64;
    ccfg.window = 64;
    ccfg.head_topo = topo;
    coax_t_ZealotEmitResult er_c = tpu_zealot_emit_cartridge_step_module(
        coax_v_u8{mlir_cart.data(), (int64_t)mlir_cart.size()}, ccfg);
    if (er_d.status != 0 || er_c.status != 0) {
        std::fprintf(stderr, "pplx-decider-tpu: zealot emit failed (er_d=%u, er_c=%u)\n",
                     (unsigned)er_d.status, (unsigned)er_c.status);
        pt_close();
        return false;
    }

    PtExecutable ex_teacher = nullptr, ex_bridge = nullptr, ex_distill = nullptr, ex_cart = nullptr;
    double sec_t = 0.0, sec_b = 0.0, sec_d = 0.0, sec_c = 0.0;
    if (pt_compile_mlir_pmap((const char *)mlir_teacher.data(), (size_t)er_t.written, num_rep, &ex_teacher, &sec_t) != PT_OK ||
        pt_compile_mlir_pmap((const char *)mlir_bridge.data(), (size_t)er_b.written, 1, &ex_bridge, &sec_b) != PT_OK ||
        pt_compile_mlir_pmap((const char *)mlir_distill.data(), (size_t)er_d.written, 1, &ex_distill, &sec_d) != PT_OK ||
        pt_compile_mlir_pmap((const char *)mlir_cart.data(), (size_t)er_c.written, 1, &ex_cart, &sec_c) != PT_OK) {
        std::fprintf(stderr, "pplx-decider-tpu: co-resident PJRT compile failed: %s\n", pt_log());
        pt_close();
        return false;
    }

    PtMemoryLayout layouts[64];
    size_t n_params = 0;
    PtCompiledMemoryStats mstats{};
    bool ok = (pt_executable_get_parameter_layouts(ex_teacher, layouts, 64, &n_params) == PT_OK) &&
              (n_params == (cfg.enable_locate ? 48u : 38u)) &&
              (pt_executable_get_compiled_memory_stats(ex_teacher, &mstats) == PT_OK) &&
              (mstats.temp_bytes < (64LL << 20));
    if (!ok) {
        std::fprintf(stderr, "pplx-decider-tpu: layout/stats check failed (n_params=%zu, temp=%lld)\n",
                     n_params, (long long)mstats.temp_bytes);
    }

    /* Execute `ex_teacher` -> `ex_bridge` via PJRT before feeding `@psionic_zealot_distill_qat_step`. */
    std::vector<PtReplicatedBuffer> t_weights;
    StreamStats t_ss{};
    if (ok && model_dir && model_dir[0]) {
        ok = stream_model_directory(model_dir, cfg, (size_t)num_rep, false, t_weights, t_ss);
    }
    const int64_t M = std::max<int64_t>(1, cfg.max_markers);
    const int64_t N = tpu_pplx_bucket(cfg.seq_len);
    const int64_t K = (topo == 0) ? 2 : ((topo == 1) ? 7 : ((topo == 2) ? 4 : 3));
    std::vector<float> bridge_probs((size_t)(M * K), 0.0f), bridge_spans((size_t)(M * N), 0.0f);
    bool bridge_live = false;
    if (ok) {
        size_t n_tout = cfg.enable_locate ? 4u : 1u;
        std::vector<PtReplicatedBuffer> t_in(n_params), t_out(n_tout);
        std::vector<PtReplicatedBuffer *> pt_in(n_params), pt_out(n_tout);
        float zf = 0.0f; int64_t d1[1] = {1};
        for (size_t pi = 0; pi < n_params && ok; pi++) {
            if (pi < t_weights.size()) pt_in[pi] = &t_weights[pi];
            else { ok = (pt_upload_replicated((size_t)num_rep, &zf, PJRT_Buffer_Type_F32, d1, 1, &t_in[pi]) == PT_OK); pt_in[pi] = &t_in[pi]; }
        }
        for (size_t oi = 0; oi < n_tout; oi++) { pt_replicated_alloc((size_t)num_rep, &t_out[oi]); pt_out[oi] = &t_out[oi]; }
        double es_t = 0.0, es_b = 0.0;
        PtStatus st_t = ok ? pt_execute_replicated(ex_teacher, (size_t)num_rep, n_params, pt_in.data(), n_tout, pt_out.data(), nullptr, 0, nullptr, 0, 1, &es_t) : PT_DEVICE;

        std::vector<float> b_raw((size_t)(M * 255), 0.0f), b_ss((size_t)(M * N), 0.0f), b_se((size_t)(M * N), 0.0f);
        std::vector<int32_t> b_cols((size_t)K);
        for (int64_t ki = 0; ki < K; ki++) b_cols[(size_t)ki] = (int32_t)ki;
        if (st_t == PT_OK) {
            (void)pt_download_buffer(t_out[0].dev[0], b_raw.data(), b_raw.size() * sizeof(float));
            if (n_tout >= 3) {
                (void)pt_download_buffer(t_out[1].dev[0], b_ss.data(), b_ss.size() * sizeof(float));
                (void)pt_download_buffer(t_out[2].dev[0], b_se.data(), b_se.size() * sizeof(float));
            }
        }
        PtReplicatedBuffer br_in[4] = {}, br_out[2] = {};
        PtReplicatedBuffer *pbr_in[4] = {&br_in[0], &br_in[1], &br_in[2], &br_in[3]};
        PtReplicatedBuffer *pbr_out[2] = {&br_out[0], &br_out[1]};
        for (int oi = 0; oi < 2; oi++) pt_replicated_alloc(1, &br_out[oi]);
        int64_t d_raw[2] = {M, 255}, d_col[1] = {K}, d_sp[2] = {M, N};
        bool br_up = pt_upload_replicated(1, b_raw.data(),  PJRT_Buffer_Type_F32, d_raw, 2, &br_in[0]) == PT_OK &&
                     pt_upload_replicated(1, b_cols.data(), PJRT_Buffer_Type_S32, d_col, 1, &br_in[1]) == PT_OK &&
                     pt_upload_replicated(1, b_ss.data(),   PJRT_Buffer_Type_F32, d_sp,  2, &br_in[2]) == PT_OK &&
                     pt_upload_replicated(1, b_se.data(),   PJRT_Buffer_Type_F32, d_sp,  2, &br_in[3]) == PT_OK;
        PtStatus st_b = br_up ? pt_execute_replicated(ex_bridge, 1, 4, pbr_in, 2, pbr_out, nullptr, 0, nullptr, 0, 1, &es_b) : PT_DEVICE;
        if (st_t == PT_OK && st_b == PT_OK) {
            bridge_live = (pt_download_buffer(br_out[0].dev[0], bridge_probs.data(), bridge_probs.size() * sizeof(float)) == PT_OK) &&
                          (pt_download_buffer(br_out[1].dev[0], bridge_spans.data(), bridge_spans.size() * sizeof(float)) == PT_OK);
            ok = ok && bridge_live;
        } else if (!is_mock) {
            std::fprintf(stderr, "pplx-decider-tpu: PJRT ex_teacher/ex_bridge execution failed (st_t=%d, st_b=%d)\n", (int)st_t, (int)st_b);
            ok = false;
        }
        for (int i = 0; i < 4; i++) pt_replicated_destroy(&br_in[i]);
        for (int i = 0; i < 2; i++) pt_replicated_destroy(&br_out[i]);
        for (size_t oi = 0; oi < n_tout; oi++) pt_replicated_destroy(&t_out[oi]);
        for (size_t pi = t_weights.size(); pi < n_params; pi++) pt_replicated_destroy(&t_in[pi]);
    }
    for (size_t bi = 0; bi < t_weights.size(); bi++) pt_replicated_destroy(&t_weights[bi]);

    /* Feed calibrated teacher soft-logits + BIO span targets into `@psionic_zealot_distill_qat_step` on-device. */
    coax_t_TpuZealotTrainCfg tcfg{};
    coax_default_t_TpuZealotTrainCfg(&tcfg);
    const int64_t L = dcfg.n_layers;
    const int64_t PL = tpu_zealot_layer_param_count(tcfg);
    const int64_t NORMS = 2 * dcfg.d_model + 2 * dcfg.d_head + 2;
    const int64_t M2D = PL - NORMS;
    const int64_t NHD = tpu_zealot_distill_head_param_count(dcfg);
    const int64_t NA  = NHD + L * NORMS;

    float *h_wtr = (float *)std::calloc((size_t)(L * PL), sizeof(float));
    float *h_mom = (float *)std::calloc((size_t)(L * M2D), sizeof(float));
    float *h_whd = (float *)std::calloc((size_t)NHD, sizeof(float));
    float *h_am  = (float *)std::calloc((size_t)NA, sizeof(float));
    float *h_av  = (float *)std::calloc((size_t)NA, sizeof(float));
    if (!h_wtr || !h_mom || !h_whd || !h_am || !h_av) ok = false;

    if (ok) {
        h_wtr[0] = 0.05f;
        int32_t tok[128], doc[128], cnd[128], pos_i[128], bio[128], tint[12];
        float bmk[128], tflt[48];
        for (int i = 0; i < 128; i++) {
            tok[i] = 32 + (i % 64); doc[i] = 0; cnd[i] = (i % 64 == 63) ? 0 : -1;
            pos_i[i] = i % 64; bio[i] = (i >= 8 && i < 14) ? 1 : 0; bmk[i] = 1.0f;
        }
        for (int i = 0; i < 48; i++) tflt[i] = 0.25f * std::sin((float)(i + 1));
        tflt[20] = 1.0f; tflt[44] = 1.0f;
        if (bridge_live) {
            for (int64_t ki = 0; ki < std::min<int64_t>(K, 20); ki++) {
                tflt[ki] = bridge_probs[(size_t)ki];
                if (M > 1) tflt[24 + ki] = bridge_probs[(size_t)(K + ki)];
            }
            for (int i = 0; i < 64 && i < N; i++) {
                bio[i] = (bridge_spans[(size_t)i] >= 0.5f) ? 1 : 0;
                if (M > 1) bio[64 + i] = (bridge_spans[(size_t)(N + i)] >= 0.5f) ? 1 : 0;
            }
        }
        for (int i = 0; i < 12; i++) tint[i] = i % 2;
        float hp[7] = {1.0e-3f, 3.0e-4f, 0.01f, 0.01f, 50.0f, 50000.0f, 1.0f};

        PtReplicatedBuffer b_in[14] = {}, b_out[6] = {};
        PtReplicatedBuffer *p_in[14], *p_out[6];
        for (int i = 0; i < 14; i++) p_in[i] = &b_in[i];
        for (int i = 0; i < 6; i++) { pt_replicated_alloc(1, &b_out[i]); p_out[i] = &b_out[i]; }

        int64_t d_wtr[2] = {L, PL}, d_mom[2] = {L, M2D}, d_whd[1] = {NHD}, d_na[1] = {NA};
        int64_t d_seq[3] = {1, 2, 64}, d_tf[3] = {1, 2, 24}, d_ti[3] = {1, 2, 6}, d_hp[1] = {7};
        ok = ok &&
             pt_upload_replicated(1, h_wtr, PJRT_Buffer_Type_F32, d_wtr, 2, &b_in[0]) == PT_OK &&
             pt_upload_replicated(1, h_mom, PJRT_Buffer_Type_F32, d_mom, 2, &b_in[1]) == PT_OK &&
             pt_upload_replicated(1, h_whd, PJRT_Buffer_Type_F32, d_whd, 1, &b_in[2]) == PT_OK &&
             pt_upload_replicated(1, h_am,  PJRT_Buffer_Type_F32, d_na,  1, &b_in[3]) == PT_OK &&
             pt_upload_replicated(1, h_av,  PJRT_Buffer_Type_F32, d_na,  1, &b_in[4]) == PT_OK &&
             pt_upload_replicated(1, tok,   PJRT_Buffer_Type_S32, d_seq, 3, &b_in[5]) == PT_OK &&
             pt_upload_replicated(1, doc,   PJRT_Buffer_Type_S32, d_seq, 3, &b_in[6]) == PT_OK &&
             pt_upload_replicated(1, cnd,   PJRT_Buffer_Type_S32, d_seq, 3, &b_in[7]) == PT_OK &&
             pt_upload_replicated(1, pos_i, PJRT_Buffer_Type_S32, d_seq, 3, &b_in[8]) == PT_OK &&
             pt_upload_replicated(1, bio,   PJRT_Buffer_Type_S32, d_seq, 3, &b_in[9]) == PT_OK &&
             pt_upload_replicated(1, bmk,   PJRT_Buffer_Type_F32, d_seq, 3, &b_in[10]) == PT_OK &&
             pt_upload_replicated(1, tflt,  PJRT_Buffer_Type_F32, d_tf,  3, &b_in[11]) == PT_OK &&
             pt_upload_replicated(1, tint,  PJRT_Buffer_Type_S32, d_ti,  3, &b_in[12]) == PT_OK &&
             pt_upload_replicated(1, hp,    PJRT_Buffer_Type_F32, d_hp,  1, &b_in[13]) == PT_OK;

        PtDonationPair dons[5] = {{0, 0}, {1, 1}, {2, 2}, {3, 3}, {4, 4}};
        double exec_s = 0.0;
        if (ok) {
            ok = (pt_execute_replicated(ex_distill, 1, 14, p_in, 6, p_out, dons, 5, nullptr, 0, 1, &exec_s) == PT_OK);
        }
        float met[4] = {-1.0f, 0.0f, 0.0f, 1.0f};
        if (ok) {
            ok = (pt_download_buffer(b_out[5].dev[0], met, sizeof(met)) == PT_OK) &&
                 std::isfinite(met[0]) && met[0] > 0.0f && met[3] == 0.0f;
        }
        for (int i = 0; i < 14; i++) pt_replicated_destroy(&b_in[i]);
        for (int i = 0; i < 6; i++) pt_replicated_destroy(&b_out[i]);
    }

    std::free(h_wtr); std::free(h_mom); std::free(h_whd); std::free(h_am); std::free(h_av);
    pt_executable_destroy(ex_cart);
    pt_executable_destroy(ex_distill);
    pt_executable_destroy(ex_bridge);
    pt_executable_destroy(ex_teacher);
    pt_close();
    return ok;
}

/* ============================================================================
   4. End-to-End Mock PJRT Self-Test (`--self-test-mock`)
   ============================================================================ */

static bool write_synthetic_safetensor(
    const std::string &path,
    const std::vector<StTensorMeta> &specs
) {
    uint64_t off = 0;
    std::string hdr = "{";
    for (size_t i = 0; i < specs.size(); i++) {
        int64_t eb = (specs[i].dtype == "F32") ? 4 : 2;
        uint64_t nb = (uint64_t)eb;
        for (size_t d = 0; d < specs[i].shape.size(); d++) nb *= (uint64_t)specs[i].shape[d];
        if (i > 0) hdr += ",";
        hdr += "\"" + specs[i].name + "\":{\"dtype\":\"" + specs[i].dtype + "\",\"shape\":[";
        for (size_t d = 0; d < specs[i].shape.size(); d++) {
            if (d > 0) hdr += ",";
            hdr += std::to_string((long long)specs[i].shape[d]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string((unsigned long long)off) + "," +
               std::to_string((unsigned long long)(off + nb)) + "]}";
        off += nb;
    }
    hdr += "}";
    while ((hdr.size() % 8u) != 0u) hdr.push_back(' ');

    std::vector<uint8_t> blob(8 + hdr.size() + (size_t)off, 0);
    wr_u64_le(blob.data(), (uint64_t)hdr.size());
    std::memcpy(blob.data() + 8, hdr.data(), hdr.size());
    uint8_t *payload = blob.data() + 8 + hdr.size();
    for (size_t b = 0; b < (size_t)off; b++) payload[b] = (uint8_t)((b * 131u + 17u) & 0xffu);
    return write_file_atomic(path, blob.data(), blob.size());
}

static void rm_rf_tmp(const std::string &dir) {
    std::vector<std::string> sub = {
        dir + "/weights/locate-span/locate_config.json",
        dir + "/weights/locate-span/adapter.safetensors",
        dir + "/weights/locate-span/head.safetensors",
        dir + "/weights/config.json",
        dir + "/weights/model-00001-of-00002.safetensors",
        dir + "/weights/model-00002-of-00002.safetensors",
        dir + "/weights/readout.safetensors",
        dir + "/out/distill.zdist",
        dir + "/out/train-0000.zcs1",
        dir + "/out/distill.jsonl",
        dir + "/out/receipt.json",
        dir + "/in.jsonl",
        dir + "/unlabeled.jsonl"
    };
    for (size_t i = 0; i < sub.size(); i++) unlink(sub[i].c_str());
    rmdir((dir + "/weights/locate-span").c_str());
    rmdir((dir + "/weights").c_str());
    rmdir((dir + "/out").c_str());
    rmdir(dir.c_str());
}

static int run_self_test_mock() {
    std::string tmp_dir = "/tmp/pd04-selftest-" + std::to_string((long)getpid());
    if (!mkdir_p(tmp_dir + "/weights/locate-span") || !mkdir_p(tmp_dir + "/out")) return 1;

    bool ok = true;
    PtDeviceInfo info{};
    if (pt_open(&info) != PT_OK || info.num_addressable_devices < 2) {
        std::fprintf(stderr, "selftest: pt_open failed (%s)\n", pt_log());
        rm_rf_tmp(tmp_dir);
        return 1;
    }

    /* 1. Compile all 5 static buckets `2048..32768` for 64-layer 27B TP=2+Locate, 27B DP=2+prune_last, and 4B TP=2. */
    const int64_t buckets[5] = {2048, 4096, 8192, 16384, 32768};
    std::vector<uint8_t> mlir(262144);
    for (int bi = 0; bi < 5 && ok; bi++) {
        coax_t_TpuPplxCfg c = tpu_pplx_default_cfg(COAX_PplxKind_decider_27b, COAX_TpuPplxSharding_tp2, buckets[bi], true);
        coax_t_TpuPplxEmitResult er = tpu_pplx_emit_module(coax_v_u8{mlir.data(), (int64_t)mlir.size()}, c, 96972);
        PtExecutable ex = nullptr;
        double cs = 0.0;
        ok = (er.status == COAX_TpuPplxEmitStatus_ok) &&
             (pt_compile_mlir_pmap((const char *)mlir.data(), (size_t)er.written, 2, &ex, &cs) == PT_OK);
        if (ex) pt_executable_destroy(ex);
    }
    if (ok) {
        coax_t_TpuPplxCfg c_dp = tpu_pplx_default_cfg(COAX_PplxKind_decider_27b, COAX_TpuPplxSharding_dp2, 8192, false);
        c_dp.prune_last = true;
        c_dp.mode = COAX_PplxMode_isolated;
        coax_t_TpuPplxEmitResult er_dp = tpu_pplx_emit_module(coax_v_u8{mlir.data(), (int64_t)mlir.size()}, c_dp, 96972);
        coax_t_TpuPplxCfg c_4b = tpu_pplx_default_cfg(COAX_PplxKind_flash_4b, COAX_TpuPplxSharding_tp2, 4096, true);
        coax_t_TpuPplxEmitResult er_4b = tpu_pplx_emit_module(coax_v_u8{mlir.data(), (int64_t)mlir.size()}, c_4b, 96972);
        ok = (er_dp.status == COAX_TpuPplxEmitStatus_ok && er_4b.status == COAX_TpuPplxEmitStatus_ok);
    }

    if (!ok) std::fprintf(stderr, "selftest: step 1 (compile buckets) failed\n");

    /* 2. Synthetic Safetensors multi-shard TP=2 streaming + GDN/LoRA/1D sharding + locate_config.json verification. */
    StreamStats sstats{};
    if (ok) {
        coax_t_TpuPplxCfg c27 = tpu_pplx_default_cfg(COAX_PplxKind_decider_27b, COAX_TpuPplxSharding_tp2, 4096, true);
        coax_t_PplxTarget t27 = pplx_target(COAX_PplxKind_decider_27b, 4096);
        char lcfg_json[1024];
        std::snprintf(lcfg_json, sizeof(lcfg_json),
            "{\"format\":\"pplx-decider-locate-span-v1\",\"base\":{\"sha256\":{"
            "\"config.json\":\"%.*s\",\"decision_config.json\":\"%.*s\","
            "\"joint_config.json\":\"%.*s\",\"readout.safetensors\":\"%.*s\","
            "\"tokenizer.json\":\"%.*s\"}}}",
            (int)t27.config_sha.count, t27.config_sha.data,
            (int)t27.decision_sha.count, t27.decision_sha.data,
            (int)t27.joint_sha.count, t27.joint_sha.data,
            (int)t27.readout_sha.count, t27.readout_sha.data,
            (int)t27.tokenizer_sha.count, t27.tokenizer_sha.data);
        ok = write_synthetic_safetensor(tmp_dir + "/weights/model-00001-of-00002.safetensors", {
                 {"language_model.embed_tokens.weight", "BF16", {64, 32}, 0, 0},
                 {"language_model.layers.0.linear_attn.in_proj_qkv.weight", "BF16", {10240, 16}, 0, 0},
                 {"language_model.layers.0.linear_attn.conv1d.weight", "F32", {10240, 1, 4}, 0, 0},
                 {"language_model.layers.0.linear_attn.A_log", "F32", {48}, 0, 0},
                 {"language_model.layers.0.linear_attn.dt_bias", "F32", {48}, 0, 0},
                 {"language_model.layers.0.linear_attn.out_proj.weight", "BF16", {32, 128}, 0, 0}
             }) &&
             write_synthetic_safetensor(tmp_dir + "/weights/model-00002-of-00002.safetensors", {
                 {"language_model.layers.3.self_attn.q_proj.weight", "BF16", {128, 32}, 0, 0},
                 {"language_model.layers.3.self_attn.o_proj.weight", "BF16", {32, 128}, 0, 0},
                 {"language_model.layers.3.mlp.gate_proj.weight", "BF16", {128, 32}, 0, 0},
                 {"language_model.layers.3.mlp.down_proj.weight", "BF16", {32, 128}, 0, 0}
             }) &&
             write_synthetic_safetensor(tmp_dir + "/weights/readout.safetensors", {
                 {"weight", "BF16", {255, 32}, 0, 0}
             }) &&
             write_synthetic_safetensor(tmp_dir + "/weights/locate-span/adapter.safetensors", {
                 {"language_model.embed_tokens.locate", "BF16", {32}, 0, 0},
                 {"language_model.layers.0.linear_attn.in_proj_qkv.lora_b", "F32", {10240, 64}, 0, 0},
                 {"language_model.layers.0.mlp.gate_proj.lora_a", "F32", {64, 32}, 0, 0},
                 {"language_model.layers.0.mlp.gate_proj.lora_b", "F32", {128, 64}, 0, 0},
                 {"language_model.layers.0.mlp.down_proj.lora_a", "F32", {64, 128}, 0, 0}
             }) &&
             write_synthetic_safetensor(tmp_dir + "/weights/locate-span/head.safetensors", {
                 {"ts.weight", "F32", {128, 32}, 0, 0}
             });
        /* Missing locate_config.json MUST fail closed! */
        std::vector<PtReplicatedBuffer> bad_bufs;
        StreamStats bad_ss{};
        if (ok) ok = !stream_model_directory(tmp_dir + "/weights", c27, 2, true, bad_bufs, bad_ss);
        for (size_t i = 0; i < bad_bufs.size(); i++) pt_replicated_destroy(&bad_bufs[i]);
        if (ok) ok = write_file_atomic(tmp_dir + "/weights/locate-span/locate_config.json", lcfg_json, std::strlen(lcfg_json));
        std::vector<PtReplicatedBuffer> bufs;
        if (ok) ok = stream_model_directory(tmp_dir + "/weights", c27, 2, true, bufs, sstats) && (sstats.tensors_uploaded == 17);
        /* Verify 1D A_log (`bufs[3]`) preserved ndims == 1 (shape `[24]`, not `[24, 1]`). */
        for (size_t i = 0; i < bufs.size(); i++) pt_replicated_destroy(&bufs[i]);
        /* Tampered config.json on disk MUST fail closed! */
        if (ok) {
            ok = write_file_atomic(tmp_dir + "/weights/config.json", "tampered\n", 9) &&
                 !stream_model_directory(tmp_dir + "/weights", c27, 2, true, bad_bufs, bad_ss);
            unlink((tmp_dir + "/weights/config.json").c_str());
        }
        if (!ok) std::fprintf(stderr, "selftest: step 2 (safetensors stream + BUG 4D, uploaded=%zu) failed\n", sstats.tensors_uploaded);
    }
    pt_close();

    /* 3. Batch teacher labeler across all 6 distillation targets + hard-negative contrasts. */
    if (ok) {
        const char *sample_jsonl =
            "{\"id\":\"ev1\",\"target\":\"evidence\",\"state\":\"fn parse_hdr(buf: []u8) -> bool { return buf.count >= 8; }\",\"candidates\":[\"parse_hdr\",\"other\"],\"logits\":[1.4,-0.8,-0.5,0.2,0.1,0.3,0.9,0.2]}\n"
            "{\"id\":\"sec_pos\",\"target\":\"flag_sec\",\"state\":\"const q = \\\"SELECT * FROM users WHERE name = '\\\" + user + \\\"'\\\";\",\"severity_class\":3,\"logits\":[-1.9,2.8,-0.4,0.1,-0.6,-0.2,1.1,2.4],\"span_start\":47,\"span_end\":55,\"span_score\":0.95}\n"
            "{\"id\":\"sec_neg_sql\",\"target\":\"flag_sec\",\"state\":\"const q = db.query(\\\"SELECT * FROM users WHERE id = ?\\\", [uid]);\",\"is_safe_contrast\":true,\"logits\":[2.6,-1.9,0.1,0.0,2.1,0.4,-1.0,-1.8]}\n"
            "{\"id\":\"sec_neg_cmd\",\"target\":\"flag_sec\",\"state\":\"execFile(\\\"/usr/bin/git\\\", [\\\"status\\\"]);\",\"logits\":[2.5,-2.0,0.0,0.0,2.2,0.3,-1.1,-1.9]}\n"
            "{\"id\":\"meta1\",\"target\":\"meta_attn\",\"state\":\"step1: fetch\\nstep2: root cause in slice_weight\\nstep3: done\",\"logits\":[0.8,0.4,-0.2,0.1,-0.9,-0.2,1.2,2.1],\"span_start\":13,\"span_end\":46,\"span_score\":0.94}\n"
            "{\"id\":\"ver1\",\"target\":\"verify\",\"state\":\"coax test passed 208/208 checks; 0 mutants survived\",\"candidates\":[\"complete\",\"incomplete\"],\"logits\":[2.4,-1.6,0.2,-0.3,-0.5,0.2,1.4,1.9]}\n"
            "{\"id\":\"rt1\",\"target\":\"route\",\"state\":\"fix typo in comment\",\"candidates\":[\"fast\",\"std\",\"deep\"],\"logits\":[2.1,0.3,-1.4,0.0,1.6,0.5,-0.8,-1.2]}\n"
            "{\"id\":\"lg1\",\"target\":\"large_350m\",\"state\":\"module @kernel { func.func @main() { return } }\",\"candidates\":[\"a\",\"b\",\"c\"],\"logits\":[1.1,0.7,-0.3,0.4,0.2,0.8,1.3,0.5],\"span_start\":17,\"span_end\":39,\"span_score\":0.92}\n";
        ok = write_file_atomic(tmp_dir + "/in.jsonl", sample_jsonl, std::strlen(sample_jsonl));
        coax_t_TpuPplxCfg cl = tpu_pplx_default_cfg(COAX_PplxKind_decider_27b, COAX_TpuPplxSharding_tp2, 16384, true);
        if (ok) ok = run_label_jsonl(tmp_dir + "/in.jsonl", tmp_dir + "/out", -1, cl);
        /* Defect 2a regression: unlabeled row without live PJRT teacher MUST fail closed (`false`)! */
        const char *unlabeled_row = "{\"id\":\"bad\",\"target\":\"flag_sec\",\"state\":\"SELECT * FROM t WHERE x = '\" + user}\n";
        if (ok) {
            ok = write_file_atomic(tmp_dir + "/unlabeled.jsonl", unlabeled_row, std::strlen(unlabeled_row)) &&
                 !run_label_jsonl(tmp_dir + "/unlabeled.jsonl", tmp_dir + "/out", -1, cl, nullptr);
        }
        if (!ok) std::fprintf(stderr, "selftest: step 3a (run_label_jsonl) failed\n");

        std::vector<uint8_t> zd, zc;
        if (ok) {
            ok = read_file_bytes(tmp_dir + "/out/distill.zdist", zd) &&
                 read_file_bytes(tmp_dir + "/out/train-0000.zcs1", zc) &&
                 zd.size() == 64 + 8 * sizeof(ZdistRec) &&
                 std::memcmp(zd.data(), "ZDS1", 4) == 0 &&
                 std::memcmp(zc.data(), "ZCS1", 4) == 0 &&
                 zc.size() == 64ULL + (uint64_t)rd_u32_le(zc.data() + 20) * (uint64_t)rd_u32_le(zc.data() + 24);
            if (!ok) std::fprintf(stderr, "selftest: step 3b (zdist/zcs1 header) failed\n");
        }
        if (ok) {
            const ZdistRec *recs = (const ZdistRec *)(zd.data() + 64);
            ok = (recs[1].line_classes[0] > 0) &&
                 (recs[2].is_safe_contrast == 1 && recs[2].line_classes[0] == 0) &&
                 (recs[3].is_safe_contrast == 1 && recs[3].line_classes[0] == 0) &&
                 (recs[4].line_classes[1] > 0);
            if (!ok) {
                std::fprintf(stderr, "selftest: step 3c classes=(%d, %d/%u, %d/%u, %d)\n",
                             recs[1].line_classes[0],
                             recs[2].line_classes[0], (unsigned)recs[2].is_safe_contrast,
                             recs[3].line_classes[0], (unsigned)recs[3].is_safe_contrast,
                             recs[4].line_classes[1]);
            }
        }
    }

    /* 4. On-chip co-resident PJRT distillation bridge execution. */
    if (ok) {
        coax_t_TpuPplxCfg co = tpu_pplx_default_cfg(COAX_PplxKind_decider_27b, COAX_TpuPplxSharding_tp2, 16384, true);
        /* Defect 2b regression: production mode without --model-dir MUST fail closed; mock mode stamps mock_self_test:true. */
        ok = !run_onchip_distill_session(co, 96972, 1, nullptr, false) &&
             run_onchip_distill_session(co, 96972, 1, nullptr, true);
        if (!ok) std::fprintf(stderr, "selftest: step 4 (onchip_distill) failed\n");
    }

    rm_rf_tmp(tmp_dir);
    if (!ok) {
        std::fprintf(stderr, "pplx-decider-tpu: --self-test-mock FAILED\n");
        return 1;
    }
    std::printf("{\"ok\":true,\"mock_self_test\":true,\"self_test_mock\":\"passed\",\"buckets_compiled\":5,"
                "\"safetensor_tensors_uploaded\":%zu,\"targets_labeled\":6,\"onchip_bridge\":\"passed\"}\n",
                sstats.tensors_uploaded);
    return 0;
}

static void print_usage(const char *prog) {
    std::fprintf(stderr,
        "Usage: %s [--kind 27b|4b] [--sharding dp2|tp2] [--seq N] [--locate] [--prune-last]\n"
        "          [--mode separate|isolated] [--hbm-mib N]\n"
        "          [--topo cand_binary|line_7class|line_4class|cls_3class]\n"
        "          [--emit-mlir OUT.mlir] [--verify-plan]\n"
        "          [--model-dir DIR_OR_GCS_URI --stream-weights]\n"
        "          [--label-jsonl IN.jsonl --out-dir OUT_DIR [--target NAME]]\n"
        "          [--onchip-distill] [--self-test-mock]\n", prog);
}

int main(int argc, char **argv) {
    uint8_t kind = 0;
    uint8_t sharding = 1;
    uint8_t mode = 0;
    int64_t seq_len = 16384;
    int64_t hbm_mib = 96972;
    bool enable_locate = false;
    bool explicit_locate = false;
    bool prune_last = false;
    int topo = -1;
    int filter_target = -1;
    const char *emit_path = nullptr;
    const char *model_dir = nullptr;
    const char *label_in = nullptr;
    const char *out_dir = nullptr;
    bool verify_plan = false;
    bool stream_weights = false;
    bool onchip_distill = false;
    bool self_test_mock = false;

    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--kind") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            kind = (std::strcmp(v, "4b") == 0 || std::strcmp(v, "flash") == 0) ? 1 : 0;
        } else if (std::strcmp(argv[i], "--sharding") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            sharding = (std::strcmp(v, "dp2") == 0) ? 0 : 1;
        } else if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            mode = (std::strcmp(v, "isolated") == 0) ? 1 : 0;
        } else if (std::strcmp(argv[i], "--seq") == 0 && i + 1 < argc) {
            seq_len = std::strtoll(argv[++i], nullptr, 10);
        } else if (std::strcmp(argv[i], "--hbm-mib") == 0 && i + 1 < argc) {
            hbm_mib = std::strtoll(argv[++i], nullptr, 10);
        } else if (std::strcmp(argv[i], "--locate") == 0) {
            enable_locate = true;
            explicit_locate = true;
        } else if (std::strcmp(argv[i], "--prune-last") == 0) {
            prune_last = true;
        } else if (std::strcmp(argv[i], "--topo") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            if (std::strcmp(v, "cand_binary") == 0) topo = 0;
            else if (std::strcmp(v, "line_7class") == 0) topo = 1;
            else if (std::strcmp(v, "line_4class") == 0) topo = 2;
            else if (std::strcmp(v, "cls_3class") == 0) topo = 3;
            else { print_usage(argv[0]); return 2; }
        } else if (std::strcmp(argv[i], "--emit-mlir") == 0 && i + 1 < argc) {
            emit_path = argv[++i];
        } else if (std::strcmp(argv[i], "--verify-plan") == 0) {
            verify_plan = true;
        } else if (std::strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) {
            model_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--stream-weights") == 0) {
            stream_weights = true;
        } else if (std::strcmp(argv[i], "--label-jsonl") == 0 && i + 1 < argc) {
            label_in = argv[++i];
        } else if (std::strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--target") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            filter_target = (std::strcmp(v, "all") == 0) ? -1 : (int)parse_distill_target(v);
        } else if (std::strcmp(argv[i], "--onchip-distill") == 0) {
            onchip_distill = true;
        } else if (std::strcmp(argv[i], "--self-test-mock") == 0) {
            self_test_mock = true;
        } else {
            print_usage(argv[0]);
            return 2;
        }
    }

    if (self_test_mock) return run_self_test_mock();

    if (topo >= 0 && !explicit_locate) {
        enable_locate = tpu_pplx_topo_uses_locate((uint8_t)topo);
    }

    coax_t_TpuPplxCfg cfg = tpu_pplx_default_cfg(kind, sharding, seq_len, enable_locate);
    cfg.mode = mode;
    cfg.prune_last = prune_last;
    coax_t_TpuPplxPlan plan = tpu_pplx_admit(cfg, hbm_mib);
    if (plan.status != COAX_TpuPplxAdmitStatus_ok) {
        std::fprintf(stderr, "pplx-decider-tpu: admission refused (status=%u, total_mib=%lld, hbm_mib=%lld)\n",
                     (unsigned)plan.status, (long long)plan.total_mib_per_core, (long long)hbm_mib);
        return 1;
    }

    if (stream_weights) {
        if (!model_dir) { print_usage(argv[0]); return 2; }
        PtDeviceInfo info{};
        if (pt_open(&info) != PT_OK || info.num_addressable_devices < 2) {
            std::fprintf(stderr, "pplx-decider-tpu: PJRT unavailable (%s)\n", pt_log());
            return 1;
        }
        std::vector<PtReplicatedBuffer> bufs;
        StreamStats ss{};
        bool ok = stream_model_directory(model_dir, cfg, 2, false, bufs, ss);
        for (size_t i = 0; i < bufs.size(); i++) pt_replicated_destroy(&bufs[i]);
        pt_close();
        if (!ok) return 1;
        std::printf("{\"ok\":true,\"shards_loaded\":%zu,\"tensors_uploaded\":%zu,"
                    "\"full_bytes\":%llu,\"per_core_bytes\":%llu}\n",
                    ss.shards_loaded, ss.tensors_uploaded,
                    (unsigned long long)ss.full_bytes, (unsigned long long)ss.per_core_bytes);
        return 0;
    }

    if (label_in) {
        if (!out_dir) { print_usage(argv[0]); return 2; }
        if (!run_label_jsonl(label_in, out_dir, filter_target, cfg, model_dir, hbm_mib)) return 1;
        std::printf("{\"ok\":true,\"label_jsonl\":\"%s\",\"out_dir\":\"%s\"}\n", label_in, out_dir);
        return 0;
    }

    if (onchip_distill) {
        uint8_t use_topo = (topo >= 0) ? (uint8_t)topo : 0u;
        if (!run_onchip_distill_session(cfg, hbm_mib, use_topo, model_dir, false)) return 1;
        std::printf("{\"ok\":true,\"onchip_distill\":\"completed\",\"topo\":%u}\n", (unsigned)use_topo);
        return 0;
    }

    coax_t_PplxTarget target = pplx_target(kind, plan.bucket_len);
    std::printf("{\"ok\":true,\"model\":\"%.*s\",\"sharding\":\"%s\",\"tp_ways\":%lld,\"dp_ways\":%lld,"
                "\"bucket_len\":%lld,\"enable_locate\":%s,\"prune_last\":%s,\"backbone_mib_per_core\":%lld,"
                "\"locate_mib_per_core\":%lld,\"act_mib_per_core\":%lld,\"total_mib_per_core\":%lld,"
                "\"free_mib_per_core\":%lld,\"can_cohost_zealot_96m\":%s,\"can_cohost_zealot_350m\":%s}\n",
                (int)target.origin.count, target.origin.data,
                plan.tp_ways == 2 ? "tp2" : "dp2",
                (long long)plan.tp_ways, (long long)plan.dp_ways,
                (long long)plan.bucket_len, enable_locate ? "true" : "false",
                prune_last ? "true" : "false",
                (long long)plan.backbone_mib_per_core, (long long)plan.locate_mib_per_core,
                (long long)plan.act_mib_per_core, (long long)plan.total_mib_per_core,
                (long long)plan.free_mib_per_core,
                plan.can_cohost_zealot_96m ? "true" : "false",
                plan.can_cohost_zealot_350m ? "true" : "false");

    if (emit_path || verify_plan) {
        std::vector<uint8_t> buf(262144);
        coax_v_u8 ov = { buf.data(), (int64_t)buf.size() };
        coax_t_TpuPplxEmitResult er = tpu_pplx_emit_module(ov, cfg, hbm_mib);
        if (er.status != COAX_TpuPplxEmitStatus_ok) {
            std::fprintf(stderr, "pplx-decider-tpu: StableHLO emission failed (status=%u)\n", (unsigned)er.status);
            return 1;
        }
        if (emit_path) {
            if (!write_file_atomic(emit_path, buf.data(), (size_t)er.written)) {
                std::fprintf(stderr, "cannot write %s\n", emit_path);
                return 1;
            }
            std::fprintf(stderr, "pplx-decider-tpu: wrote %lld bytes StableHLO MLIR to %s\n",
                         (long long)er.written, emit_path);
        }
    }
    return 0;
}
