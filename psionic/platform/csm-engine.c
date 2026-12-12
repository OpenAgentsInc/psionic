/* Firm reason: 5 (C11 native Apple Metal runtime for Sesame CSM-1B backbone+decoder, LoRA hot-swap, WAV I/O, and SafeTensors mmap). */
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE 1
#endif
#define _POSIX_C_SOURCE 200809L

#include "csm-internal.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdatomic.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define CSM_B_DIM     2048
#define CSM_B_LAYERS  16
#define CSM_B_HEADS   32
#define CSM_B_KVH     8
#define CSM_B_HD      64
#define CSM_B_KVDIM   512
#define CSM_B_INTER   8192
#define CSM_B_MAXSEQ  2048

#define CSM_D_DIM     1024
#define CSM_D_LAYERS  4
#define CSM_D_HEADS   8
#define CSM_D_KVH     2
#define CSM_D_HD      128
#define CSM_D_KVDIM   256
#define CSM_D_INTER   8192
#define CSM_D_MAXSEQ  32

#define CSM_TVOCAB    128256
#define CSM_AVOCAB    2051
#define CSM_NCB       32
#define CSM_MAX_PREFILL_CHUNK 512

/* ---- Common Utilities ---- */

double csm_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

void csm_set_err(char *err, size_t cap, const char *fmt, ...) {
    if (!err || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
}

/* ---- SafeTensors mmap Parser ---- */

static const char *st_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static const char *st_str(const char *p, const char *end, char *out, size_t cap) {
    p = st_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    p++;
    size_t n = 0;
    while (p < end && *p != '"') {
        char c = *p++;
        if (c == '\\' && p < end) c = *p++;
        if (out && n + 1 < cap) out[n++] = c;
    }
    if (p >= end || *p != '"') return NULL;
    if (out && cap > 0) out[n] = '\0';
    return p + 1;
}

static const char *st_skip(const char *p, const char *end) {
    p = st_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') return st_str(p, end, NULL, 0);
    if (*p == '{') {
        p = st_ws(p + 1, end);
        if (p < end && *p == '}') return p + 1;
        while (p < end) {
            p = st_str(p, end, NULL, 0);
            if (!p) return NULL;
            p = st_ws(p, end);
            if (p >= end || *p != ':') return NULL;
            p = st_skip(p + 1, end);
            if (!p) return NULL;
            p = st_ws(p, end);
            if (p < end && *p == ',') { p++; continue; }
            if (p < end && *p == '}') return p + 1;
            return NULL;
        }
        return NULL;
    }
    if (*p == '[') {
        p = st_ws(p + 1, end);
        if (p < end && *p == ']') return p + 1;
        while (p < end) {
            p = st_skip(p, end);
            if (!p) return NULL;
            p = st_ws(p, end);
            if (p < end && *p == ',') { p++; continue; }
            if (p < end && *p == ']') return p + 1;
            return NULL;
        }
        return NULL;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') p++;
    return p;
}

static const char *st_i64(const char *p, const char *end, int64_t *out) {
    p = st_ws(p, end);
    if (p >= end) return NULL;
    int neg = 0;
    if (*p == '-') { neg = 1; p++; }
    if (p >= end || *p < '0' || *p > '9') return NULL;
    int64_t v = 0;
    while (p < end && *p >= '0' && *p <= '9') { v = v * 10 + (*p - '0'); p++; }
    *out = neg ? -v : v;
    return p;
}

int csm_st_open(CsmStFile *sf, const char *path, char *err, size_t errcap) {
    memset(sf, 0, sizeof(*sf));
    sf->fd = open(path, O_RDONLY);
    if (sf->fd < 0) { csm_set_err(err, errcap, "open %s: %s", path, strerror(errno)); return -1; }
    struct stat sb;
    if (fstat(sf->fd, &sb) != 0 || sb.st_size < 16) {
        close(sf->fd); sf->fd = -1;
        csm_set_err(err, errcap, "invalid safetensors file: %s", path);
        return -1;
    }
    sf->file_size = (size_t)sb.st_size;
    sf->mapped_len = sf->file_size;
    sf->mapped = (uint8_t *)mmap(NULL, sf->mapped_len, PROT_READ, MAP_PRIVATE, sf->fd, 0);
    if (sf->mapped == MAP_FAILED) {
        sf->mapped = NULL; close(sf->fd); sf->fd = -1;
        csm_set_err(err, errcap, "mmap %s failed", path);
        return -1;
    }
    uint64_t hlen = 0;
    memcpy(&hlen, sf->mapped, 8);
    if (hlen < 2 || 8 + hlen > sf->file_size) {
        csm_st_close(sf);
        csm_set_err(err, errcap, "corrupt safetensors header len in %s", path);
        return -1;
    }
    sf->data_base = 8 + (size_t)hlen;
    const char *p = (const char *)(sf->mapped + 8);
    const char *end = p + hlen;
    p = st_ws(p, end);
    if (p >= end || *p != '{') { csm_st_close(sf); csm_set_err(err, errcap, "bad safetensors json"); return -1; }
    p = st_ws(p + 1, end);

    int cap = 512;
    sf->tensors = (CsmStTensor *)calloc((size_t)cap, sizeof(CsmStTensor));
    while (p < end && *p != '}') {
        char key[192];
        p = st_str(p, end, key, sizeof(key));
        if (!p) { csm_st_close(sf); csm_set_err(err, errcap, "bad safetensors key"); return -1; }
        p = st_ws(p, end);
        if (p >= end || *p != ':') { csm_st_close(sf); return -1; }
        p = st_ws(p + 1, end);
        if (strcmp(key, "__metadata__") == 0) {
            p = st_skip(p, end);
        } else {
            if (p >= end || *p != '{') { csm_st_close(sf); return -1; }
            p = st_ws(p + 1, end);
            CsmStTensor t;
            memset(&t, 0, sizeof(t));
            snprintf(t.name, sizeof(t.name), "%s", key);
            int64_t off0 = 0, off1 = 0;
            while (p < end && *p != '}') {
                char fk[64];
                p = st_str(p, end, fk, sizeof(fk));
                if (!p) { csm_st_close(sf); return -1; }
                p = st_ws(p, end);
                if (p >= end || *p != ':') { csm_st_close(sf); return -1; }
                p = st_ws(p + 1, end);
                if (strcmp(fk, "dtype") == 0) {
                    char dt[32];
                    p = st_str(p, end, dt, sizeof(dt));
                    if (strcmp(dt, "F32") == 0) t.dtype = CSM_ST_DTYPE_F32;
                    else if (strcmp(dt, "F16") == 0) t.dtype = CSM_ST_DTYPE_F16;
                    else if (strcmp(dt, "BF16") == 0) t.dtype = CSM_ST_DTYPE_BF16;
                    else if (strcmp(dt, "I64") == 0) t.dtype = CSM_ST_DTYPE_I64;
                } else if (strcmp(fk, "shape") == 0) {
                    if (*p != '[') { csm_st_close(sf); return -1; }
                    p = st_ws(p + 1, end);
                    while (p < end && *p != ']') {
                        int64_t d = 0;
                        p = st_i64(p, end, &d);
                        if (!p) { csm_st_close(sf); return -1; }
                        if (t.ndim < 4) t.shape[t.ndim++] = d;
                        p = st_ws(p, end);
                        if (p < end && *p == ',') p = st_ws(p + 1, end);
                    }
                    if (p < end && *p == ']') p++;
                } else if (strcmp(fk, "data_offsets") == 0) {
                    if (*p != '[') { csm_st_close(sf); return -1; }
                    p = st_i64(p + 1, end, &off0);
                    p = st_ws(p, end);
                    if (p < end && *p == ',') p++;
                    p = st_i64(p, end, &off1);
                    p = st_ws(p, end);
                    if (p < end && *p == ']') p++;
                } else {
                    p = st_skip(p, end);
                }
                p = st_ws(p, end);
                if (p < end && *p == ',') p = st_ws(p + 1, end);
            }
            if (p < end && *p == '}') p++;
            t.data_offset = sf->data_base + (size_t)off0;
            t.byte_len = (size_t)(off1 - off0);
            if (t.data_offset + t.byte_len <= sf->file_size) {
                if (sf->count >= cap) {
                    cap *= 2;
                    sf->tensors = (CsmStTensor *)realloc(sf->tensors, (size_t)cap * sizeof(CsmStTensor));
                }
                sf->tensors[sf->count++] = t;
            }
        }
        p = st_ws(p, end);
        if (p < end && *p == ',') p = st_ws(p + 1, end);
    }
    return 0;
}

void csm_st_close(CsmStFile *sf) {
    if (!sf) return;
    if (sf->mapped) munmap(sf->mapped, sf->mapped_len);
    if (sf->fd >= 0) close(sf->fd);
    free(sf->tensors);
    memset(sf, 0, sizeof(*sf));
    sf->fd = -1;
}

const CsmStTensor *csm_st_find(const CsmStFile *sf, const char *name) {
    for (int i = 0; i < sf->count; i++) {
        if (strcmp(sf->tensors[i].name, name) == 0) return &sf->tensors[i];
    }
    return NULL;
}

int csm_st_read_f32(const CsmStFile *sf, const CsmStTensor *t, float *dst, size_t elems) {
    if (!sf || !t || !dst) return -1;
    const uint8_t *src = sf->mapped + t->data_offset;
    if (t->dtype == CSM_ST_DTYPE_F32) {
        if (t->byte_len < elems * 4) return -1;
        memcpy(dst, src, elems * 4);
        return 0;
    }
    if (t->dtype == CSM_ST_DTYPE_BF16) {
        if (t->byte_len < elems * 2) return -1;
        for (size_t i = 0; i < elems; i++) {
            uint16_t hv;
            memcpy(&hv, src + i * 2u, 2u);
            dst[i] = csm_bf16_to_f32(hv);
        }
        return 0;
    }
    if (t->dtype == CSM_ST_DTYPE_F16) {
        if (t->byte_len < elems * 2) return -1;
        for (size_t i = 0; i < elems; i++) {
            uint16_t hv;
            memcpy(&hv, src + i * 2u, 2u);
            dst[i] = csm_f16_to_f32(hv);
        }
        return 0;
    }
    return -1;
}

/* ---- WAV Decode / Resample / Encode ---- */

static uint16_t rd_u16(const uint8_t *p) { return (uint16_t)(p[0] | ((uint16_t)p[1] << 8)); }
static uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static void wr_u16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)(v & 0xff); p[1] = (uint8_t)(v >> 8); }
static void wr_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xff); p[1] = (uint8_t)((v >> 8) & 0xff);
    p[2] = (uint8_t)((v >> 16) & 0xff); p[3] = (uint8_t)((v >> 24) & 0xff);
}

static float *resample_sinc(const float *in, size_t in_len, int in_sr, int out_sr, size_t *out_len) {
    if (in_sr == out_sr) {
        float *cp = (float *)malloc(in_len * sizeof(float));
        if (!cp) return NULL;
        memcpy(cp, in, in_len * sizeof(float));
        *out_len = in_len;
        return cp;
    }
    double ratio = (double)out_sr / (double)in_sr;
    size_t n_out = (size_t)llround((double)in_len * ratio);
    if (n_out == 0) n_out = 1;
    float *out = (float *)malloc(n_out * sizeof(float));
    if (!out) return NULL;
    double cutoff = ratio < 1.0 ? ratio * 0.92 : 0.92;
    const int half_w = 16;
    const double pi = 3.14159265358979323846;

    for (size_t i = 0; i < n_out; i++) {
        double src_pos = (double)i / ratio;
        int64_t center = (int64_t)floor(src_pos);
        double acc = 0.0;
        double wsum = 0.0;
        for (int k = -half_w; k <= half_w; k++) {
            int64_t idx = center + k;
            if (idx < 0 || (size_t)idx >= in_len) continue;
            double d = src_pos - (double)idx;
            double x = d * cutoff;
            double sinc = (fabs(x) < 1e-8) ? 1.0 : sin(pi * x) / (pi * x);
            double win = 0.54 + 0.46 * cos(pi * d / (double)half_w); /* Hamming window */
            double w = sinc * win;
            acc += (double)in[idx] * w;
            wsum += w;
        }
        out[i] = (wsum > 1e-9) ? (float)(acc / wsum) : 0.0f;
    }
    *out_len = n_out;
    return out;
}

int csm_wav_decode(
    const uint8_t *wav_bytes,
    size_t wav_len,
    int target_sr,
    float **out_samples,
    size_t *out_count,
    char *err,
    size_t errcap
) {
    if (!wav_bytes || wav_len < 44 || memcmp(wav_bytes, "RIFF", 4) != 0 || memcmp(wav_bytes + 8, "WAVE", 4) != 0) {
        csm_set_err(err, errcap, "invalid RIFF WAVE header");
        return -1;
    }
    uint16_t audio_fmt = 0, channels = 0, bps = 0;
    uint32_t sample_rate = 0;
    const uint8_t *data_ptr = NULL;
    size_t data_len = 0;
    size_t pos = 12;
    while (pos + 8 <= wav_len) {
        uint32_t csz = rd_u32(wav_bytes + pos + 4);
        if (memcmp(wav_bytes + pos, "fmt ", 4) == 0 && pos + 8 + 16 <= wav_len) {
            const uint8_t *f = wav_bytes + pos + 8;
            audio_fmt = rd_u16(f + 0);
            channels = rd_u16(f + 2);
            sample_rate = rd_u32(f + 4);
            bps = rd_u16(f + 14);
        } else if (memcmp(wav_bytes + pos, "data", 4) == 0) {
            data_ptr = wav_bytes + pos + 8;
            size_t avail = wav_len - (pos + 8);
            data_len = (csz == 0xFFFFFFFFu || csz > avail) ? avail : csz;
            break;
        }
        pos += 8 + (size_t)csz + (csz & 1u);
    }
    if (!data_ptr || channels == 0 || sample_rate == 0 || (audio_fmt != 1 && audio_fmt != 3)) {
        csm_set_err(err, errcap, "unsupported WAV format (fmt=%u ch=%u sr=%u bps=%u)", audio_fmt, channels, sample_rate, bps);
        return -1;
    }
    size_t bytes_per_sample = bps / 8;
    if (bytes_per_sample == 0) return -1;
    size_t frame_bytes = bytes_per_sample * channels;
    size_t n_frames = data_len / frame_bytes;
    float *mono = (float *)malloc(n_frames * sizeof(float));
    if (!mono) return -1;

    for (size_t i = 0; i < n_frames; i++) {
        double sum = 0.0;
        for (uint16_t ch = 0; ch < channels; ch++) {
            const uint8_t *p = data_ptr + i * frame_bytes + ch * bytes_per_sample;
            float v = 0.0f;
            if (audio_fmt == 3 && bps == 32) {
                memcpy(&v, p, 4);
            } else if (bps == 16) {
                int16_t s = (int16_t)rd_u16(p);
                v = (float)s / 32768.0f;
            } else if (bps == 24) {
                int32_t s = (int32_t)(p[0] | (p[1] << 8) | (p[2] << 16));
                if (s & 0x800000) s |= ~0xFFFFFF;
                v = (float)s / 8388608.0f;
            } else if (bps == 32) {
                int32_t s = (int32_t)rd_u32(p);
                v = (float)((double)s / 2147483648.0);
            } else if (bps == 8) {
                v = ((float)p[0] - 128.0f) / 128.0f;
            }
            sum += v;
        }
        mono[i] = (float)(sum / (double)channels);
    }

    if (target_sr > 0 && (int)sample_rate != target_sr) {
        float *rs = resample_sinc(mono, n_frames, (int)sample_rate, target_sr, out_count);
        free(mono);
        if (!rs) return -1;
        *out_samples = rs;
    } else {
        *out_samples = mono;
        *out_count = n_frames;
    }
    return 0;
}

void csm_wav_write_header(uint8_t hdr[44], uint32_t data_bytes, int sample_rate) {
    memcpy(hdr + 0, "RIFF", 4);
    wr_u32(hdr + 4, data_bytes == 0xFFFFFFFFu ? 0xFFFFFFFFu : (36u + data_bytes));
    memcpy(hdr + 8, "WAVEfmt ", 8);
    wr_u32(hdr + 16, 16u);
    wr_u16(hdr + 20, 1u);
    wr_u16(hdr + 22, 1u);
    wr_u32(hdr + 24, (uint32_t)sample_rate);
    wr_u32(hdr + 28, (uint32_t)(sample_rate * 2));
    wr_u16(hdr + 32, 2u);
    wr_u16(hdr + 34, 16u);
    memcpy(hdr + 36, "data", 4);
    wr_u32(hdr + 40, data_bytes);
}

int csm_wav_encode_pcm16(
    const float *samples,
    size_t sample_count,
    int sample_rate,
    uint8_t **out_wav,
    size_t *out_len
) {
    size_t data_bytes = sample_count * 2u;
    uint8_t *buf = (uint8_t *)malloc(44u + data_bytes);
    if (!buf) return -1;
    csm_wav_write_header(buf, (uint32_t)data_bytes, sample_rate);
    uint8_t *dst = buf + 44;
    for (size_t i = 0; i < sample_count; i++) {
        float s = samples[i];
        if (s > 1.0f) s = 1.0f;
        if (s < -1.0f) s = -1.0f;
        int v = (s < 0.0f) ? (int)lrintf(s * 32768.0f) : (int)lrintf(s * 32767.0f);
        if (v < -32768) v = -32768;
        if (v > 32767) v = 32767;
        wr_u16(dst + i * 2u, (uint16_t)(int16_t)v);
    }
    *out_wav = buf;
    *out_len = 44u + data_bytes;
    return 0;
}

/* ---- CSM-1B Structures ---- */

typedef struct {
    size_t qs_off;   /* byte offset of u32 packed s8x4 in w_bf16 */
    int64_t qs_elems;/* count of u32 words */
    size_t ds_off;   /* byte offset of u16 f16 scales in w_bf16 */
    int64_t ds_elems;/* count of u16 scales */
} Bf16Slice;

typedef struct {
    size_t off;      /* byte offset in w_f32 */
    int64_t elems;
} F32Slice;

typedef struct {
    F32Slice ln1;
    F32Slice ln2;
    Bf16Slice q, k, v, o;
    Bf16Slice gate, up, down;
} CsmLayerW;

/* Attention-only LoRA binding for one (is_decoder, layer, target_kind) */
typedef struct {
    int active;
    int rank;
    int in_dim;
    int out_dim;
    float alpha_scale; /* alpha / rank */
    size_t a_off;      /* byte offset in lora_w_buf */
    size_t b_off;
} CsmLoraSlot;

/* Cached built-in voice prompt KV snapshot */
#define CSM_MAX_PROMPTS 8
typedef struct {
    char name[64];
    int speaker_id;
    char text[1024];
    char wav_path[1024];
    int32_t *audio_codes;   /* [n_frames * 32] */
    int n_audio_frames;
    int kv_ready;
    int kv_len;             /* total backbone prefix tokens (text + audio + eos) */
    float *k_snap[CSM_B_LAYERS]; /* each [kv_len * 512] */
    float *v_snap[CSM_B_LAYERS]; /* each [kv_len * 512] */
} CsmPromptCache;

struct CsmEngine {
    pthread_mutex_t mu;
    pthread_mutex_t info_mu;
    _Atomic uint64_t cancel_epoch;
    CsmEngineInfo info_snap;
    double last_ttfa_ms;
    double last_rtf;
    uint64_t completed_speaks;
    uint64_t aborted_speaks;
    char device_name[128];
    char csm_dir[1024];
    CsmKernels k;
    CsmTokenizer *tok;
    CsmMimi *mimi;
    CsmSmartTurn *st;

    size_t weight_bytes;
    size_t resident_bytes;

    /* CSM-1B GPU weights */
    PmBuffer w_bf16;
    PmBuffer w_f32;
    CsmLayerW b_layers[CSM_B_LAYERS];
    F32Slice b_norm;
    Bf16Slice cb0_head;       /* [2051, 2048] */
    Bf16Slice proj;           /* [1024, 2048] */
    CsmLayerW d_layers[CSM_D_LAYERS];
    F32Slice d_norm;
    Bf16Slice audio_heads[31]; /* each transposed [2051, 1024] */

    /* Precomputed Llama-3.2 Scaled RoPE tables on GPU */
    F32Slice b_rope_cos, b_rope_sin; /* [2048, 32] */
    F32Slice d_rope_cos, d_rope_sin; /* [32, 64] */

    /* Embeddings on CPU (unified RAM, instant gather+sum) */
    uint16_t *text_emb_bf16;  /* [128256, 2048] BF16 */
    float *audio_emb_f32;     /* [65632, 2048] F32 */

    /* Backbone KV cache & scratch on Metal */
    PmBuffer b_kc[CSM_B_LAYERS];
    PmBuffer b_vc[CSM_B_LAYERS];
    PmBuffer b_x;             /* [CSM_MAX_PREFILL_CHUNK, 2048] */
    PmBuffer b_norm_out;      /* [CSM_MAX_PREFILL_CHUNK, 2048] */
    PmBuffer b_q;             /* [CSM_MAX_PREFILL_CHUNK, 2048] */
    PmBuffer b_k;             /* [CSM_MAX_PREFILL_CHUNK, 512] */
    PmBuffer b_v;             /* [CSM_MAX_PREFILL_CHUNK, 512] */
    PmBuffer b_attn;          /* [CSM_MAX_PREFILL_CHUNK, 2048] */
    PmBuffer b_gate;          /* [CSM_MAX_PREFILL_CHUNK, 8192] */
    PmBuffer b_up;            /* [CSM_MAX_PREFILL_CHUNK, 8192] */
    PmBuffer b_last_h;        /* [2048] */
    PmBuffer b_cb0_logits;    /* [2051] */

    /* Depth decoder KV cache & scratch on Metal */
    PmBuffer d_kc[CSM_D_LAYERS];
    PmBuffer d_vc[CSM_D_LAYERS];
    PmBuffer d_in_2048;       /* [2, 2048] */
    PmBuffer d_x;             /* [2, 1024] */
    PmBuffer d_norm_out;      /* [2, 1024] */
    PmBuffer d_q;             /* [2, 1024] */
    PmBuffer d_k;             /* [2, 256] */
    PmBuffer d_v;             /* [2, 256] */
    PmBuffer d_attn;          /* [2, 1024] */
    PmBuffer d_gate;          /* [2, 8192] */
    PmBuffer d_up;            /* [2, 8192] */
    PmBuffer d_logits;        /* [2051] */

    /* Attention-only (Q/K/V/O) LoRA hot-swap state */
    PmBuffer lora_w_buf;
    PmBuffer lora_tmp;        /* [CSM_MAX_PREFILL_CHUNK, 64] */
    CsmLoraSlot b_lora[CSM_B_LAYERS][4]; /* 0=q, 1=k, 2=v, 3=o */
    CsmLoraSlot d_lora[CSM_D_LAYERS][4];
    int lora_pairs;
    float lora_scale;
    char active_lora_id[128];
    char active_lora_path[512];

    /* Zero-reload residual-stream steering vectors (per backbone layer) */
    PmBuffer steer_buf;       /* [16, 2048] */
    float steer_scale[CSM_B_LAYERS];
    /* 4-axis contrast persona vectors + Speech Null-Space directional abliteration */
    float *persona_vecs;      /* [CSM_PERSONA_COUNT * CSM_B_LAYERS * CSM_B_DIM] */
    float *abliterate_vecs;   /* [CSM_B_LAYERS * CSM_B_DIM] */
    uint32_t persona_layer_mask[CSM_PERSONA_COUNT];
    uint32_t abliterate_layer_mask;
    float persona_scales[CSM_PERSONA_COUNT];
    float abliterate_scale;
    int legacy_steer_active;
    char steering_bundle_id[128];

    /* Built-in voice prompt cache */
    CsmPromptCache prompts[CSM_MAX_PROMPTS];
    int num_prompts;
};

/* ---- RoPE Table Builder (Llama-3.2 Scaled RoPE, exact torchtune / mlx-audio formula) ---- */
static void build_llama3_rope(float *cos_out, float *sin_out, int max_seq, int hd) {
    int half = hd / 2;
    const double base = 500000.0;
    const double scale_factor = 32.0;
    const double low_freq_factor = 1.0;
    const double high_freq_factor = 4.0;
    const double old_ctx = 8192.0;
    const double pi = 3.14159265358979323846;

    double theta[64];
    for (int j = 0; j < half; j++) {
        double freq = 1.0 / pow(base, (double)(2 * j) / (double)hd);
        double wavelen = 2.0 * pi / freq;
        double low = old_ctx / low_freq_factor;
        double high = old_ctx / high_freq_factor;
        if (wavelen < high) {
            theta[j] = freq;
        } else if (wavelen > low) {
            theta[j] = freq / scale_factor;
        } else {
            double smooth = (old_ctx / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor);
            if (smooth < 0.0) smooth = 0.0;
            if (smooth > 1.0) smooth = 1.0;
            theta[j] = (1.0 - smooth) * (freq / scale_factor) + smooth * freq;
        }
    }
    for (int pos = 0; pos < max_seq; pos++) {
        for (int j = 0; j < half; j++) {
            double ang = (double)pos * theta[j];
            cos_out[pos * half + j] = (float)cos(ang);
            sin_out[pos * half + j] = (float)sin(ang);
        }
    }
}

/* ---- Pack F32 matrix [rows, cols] -> GGML Q8_0 (17 u16 halfwords per 32 weights) ---- */
static uint16_t f32_to_f16_q(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int exp = (int)((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t man = bits & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        man |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        return (uint16_t)(sign | (man >> shift));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7bffu);
    uint32_t h = ((uint32_t)exp << 10) | (man >> 13);
    if ((man & 0x1fffu) > 0x1000u || ((man & 0x1fffu) == 0x1000u && (h & 1u))) h++;
    return (uint16_t)(sign | h);
}

static void pack_row_q8s(const float *src, int rows, int cols, uint32_t *qs_dst, uint16_t *ds_dst) {
    int blocks = cols >> 5;
    for (int r = 0; r < rows; r++) {
        const float *row = src + (size_t)r * (size_t)cols;
        for (int b = 0; b < blocks; b++) {
            const float *p = row + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) {
                float a = fabsf(p[i]);
                if (a > amax) amax = a;
            }
            float d = amax / 127.0f;
            float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            int bi = r * blocks + b;
            ds_dst[bi] = f32_to_f16_q(d);
            int8_t *qb = (int8_t *)(qs_dst + (size_t)bi * 8u);
            for (int i = 0; i < 32; i++) {
                int v = (int)lrintf(p[i] * inv);
                if (v < -127) v = -127;
                if (v > 127) v = 127;
                qb[i] = (int8_t)v;
            }
        }
    }
}

static void store_q8s_matrix(const float *src, int rows, int cols, uint8_t *base, size_t *cur, Bf16Slice *out) {
    size_t n_blocks = (size_t)rows * (size_t)(cols >> 5);
    size_t qs_words = n_blocks * 8u;
    size_t q_al = (*cur + 255u) & ~(size_t)255u;
    size_t d_al = (q_al + qs_words * sizeof(uint32_t) + 255u) & ~(size_t)255u;
    pack_row_q8s(src, rows, cols, (uint32_t *)(base + q_al), (uint16_t *)(base + d_al));
    out->qs_off = q_al;
    out->qs_elems = (int64_t)qs_words;
    out->ds_off = d_al;
    out->ds_elems = (int64_t)n_blocks;
    *cur = d_al + n_blocks * sizeof(uint16_t);
}

static int up_bf16(const CsmStFile *sf, const char *name, uint8_t *base, size_t *cur, int transpose_2d, Bf16Slice *out, char *err, size_t errcap) {
    const CsmStTensor *t = csm_st_find(sf, name);
    if (!t || t->ndim != 2) { csm_set_err(err, errcap, "csm missing 2D tensor: %s", name); return -1; }
    int64_t R = t->shape[0], C = t->shape[1];
    size_t elems = (size_t)R * (size_t)C;
    float *tmp = (float *)malloc(elems * sizeof(float));
    if (!tmp) return -1;
    if (csm_st_read_f32(sf, t, tmp, elems) != 0) { free(tmp); return -1; }
    if (transpose_2d) {
        float *tr = (float *)malloc(elems * sizeof(float));
        if (!tr) { free(tmp); return -1; }
        for (int64_t r = 0; r < R; r++)
            for (int64_t c = 0; c < C; c++)
                tr[c * R + r] = tmp[r * C + c];
        store_q8s_matrix(tr, (int)C, (int)R, base, cur, out);
        free(tr);
    } else {
        store_q8s_matrix(tmp, (int)R, (int)C, base, cur, out);
    }
    free(tmp);
    return 0;
}

static int up_f32(const CsmStFile *sf, const char *name, uint8_t *base, size_t *cur, F32Slice *out, char *err, size_t errcap) {
    const CsmStTensor *t = csm_st_find(sf, name);
    if (!t) { csm_set_err(err, errcap, "csm missing tensor: %s", name); return -1; }
    size_t elems = 1;
    for (int i = 0; i < t->ndim; i++) elems *= (size_t)t->shape[i];
    size_t al = (*cur + 255u) & ~(size_t)255u;
    if (csm_st_read_f32(sf, t, (float *)(base + al), elems) != 0) return -1;
    out->off = al;
    out->elems = (int64_t)elems;
    *cur = al + elems * sizeof(float);
    return 0;
}

static int load_csm_kernels(CsmKernels *k, const char *kernel_path, char *err, size_t errcap) {
    FILE *fp = fopen(kernel_path, "rb");
    if (!fp) { csm_set_err(err, errcap, "open kernel file %s: %s", kernel_path, strerror(errno)); return -1; }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    char *src = (char *)malloc((size_t)sz + 1);
    if (!src || fread(src, 1, (size_t)sz, fp) != (size_t)sz) { free(src); fclose(fp); return -1; }
    fclose(fp);
    src[sz] = '\0';

    double comp_s = 0.0;
    if (pm_compile_fast(src, (size_t)sz, "csm-kernels", &k->mod, &comp_s) != PM_OK) {
        free(src);
        csm_set_err(err, errcap, "Metal compile failed: %s", pm_log());
        return -1;
    }
    free(src);

    static const char *names[27] = {
        "csm_rmsnorm_f32",
        "csm_gemm_bf16",
        "csm_matvec_bf16",
        "csm_gemm_q8_0",
        "csm_matvec_q8_0",
        "csm_proj2_q8s",
        "csm_gemm_q8s",
        "csm_rope_interleaved",
        "csm_kv_store",
        "csm_gqa_prefill",
        "csm_gqa_decode",
        "csm_swiglu_mul",
        "csm_vec_add_scale",
        "csm_lora_a",
        "csm_lora_b_add",
        "mimi_ln_f32",
        "mimi_gemm_f32",
        "mimi_rope_half",
        "mimi_attn_window",
        "mimi_gelu",
        "mimi_elu",
        "mimi_layerscale_add",
        "mimi_transpose_2d",
        "mimi_conv1d_causal",
        "mimi_conv_transpose1d_causal",
        "st_conv1d_k3_gelu",
        "st_bidir_attn"
    };
    PmKernel out[27] = {0};
    if (pm_kernels_batch(k->mod, names, 27, out) != PM_OK) {
        csm_set_err(err, errcap, "Metal pipeline build failed: %s", pm_log());
        return -1;
    }
    k->k_rmsnorm                    = out[0];
    k->k_gemm_bf16                  = out[1];
    k->k_matvec_bf16                = out[2];
    k->k_gemm_q8_0                  = out[3];
    k->k_matvec_q8_0                = out[4];
    k->k_proj2_q8s                  = out[5];
    k->k_gemm_q8s                   = out[6];
    k->k_rope_interleaved           = out[7];
    k->k_kv_store                   = out[8];
    k->k_gqa_prefill                = out[9];
    k->k_gqa_decode                 = out[10];
    k->k_swiglu_mul                 = out[11];
    k->k_vec_add_scale              = out[12];
    k->k_lora_a                     = out[13];
    k->k_lora_b_add                 = out[14];
    k->k_mimi_ln                    = out[15];
    k->k_mimi_gemm_f32              = out[16];
    k->k_mimi_rope_half             = out[17];
    k->k_mimi_attn_window           = out[18];
    k->k_mimi_gelu                  = out[19];
    k->k_mimi_elu                   = out[20];
    k->k_mimi_layerscale_add        = out[21];
    k->k_mimi_transpose_2d          = out[22];
    k->k_mimi_conv1d_causal         = out[23];
    k->k_mimi_conv_transpose1d_causal = out[24];
    k->k_st_conv1d_k3_gelu          = out[25];
    k->k_st_bidir_attn              = out[26];
    return 0;
}

static int resolve_tokenizer_path(const char *csm_dir, const char *explicit_path, char *out, size_t cap) {
    struct stat sb;
    if (explicit_path && explicit_path[0] && stat(explicit_path, &sb) == 0) {
        snprintf(out, cap, "%s", explicit_path);
        return 0;
    }
    snprintf(out, cap, "%s/tokenizer.json", csm_dir);
    if (stat(out, &sb) == 0) return 0;

    const char *home = getenv("HOME");
    if (home) {
        char base[1024];
        snprintf(base, sizeof(base), "%s/.cache/huggingface/hub/models--unsloth--Llama-3.2-1B/snapshots", home);
        DIR *d = opendir(base);
        if (d) {
            struct dirent *de;
            while ((de = readdir(d)) != NULL) {
                if (de->d_name[0] == '.') continue;
                snprintf(out, cap, "%s/%s/tokenizer.json", base, de->d_name);
                if (stat(out, &sb) == 0) { closedir(d); return 0; }
            }
            closedir(d);
        }
    }
    return -1;
}

/* ---- Built-in Sesame CSM-1B Prompts ---- */
static const char *PROMPT_CONV_A_TEXT =
    "like revising for an exam I'd have to try and like keep up the momentum because I'd "
    "start really early I'd be like okay I'm gonna start revising now and then like "
    "you're revising for ages and then I just like start losing steam I didn't do that "
    "for the exam we had recently to be fair that was a more of a last minute scenario "
    "but like yeah I'm trying to like yeah I noticed this yesterday that like Mondays I "
    "sort of start the day with this not like a panic but like a";

static const char *PROMPT_CONV_B_TEXT =
    "like a super Mario level. Like it's very like high detail. And like, once you get "
    "into the park, it just like, everything looks like a computer game and they have all "
    "these, like, you know, if, if there's like a, you know, like in a Mario game, they "
    "will have like a question block. And if you like, you know, punch it, a coin will "
    "come out. So like everyone, when they come into the park, they get like this little "
    "bracelet and then you can go punching question blocks around.";

static const char *PROMPT_READ_A_TEXT =
    "And Lake turned round upon me, a little abruptly, with his odd yellowish eyes, a little "
    "like those of the sea eagle, and the ghost of his smile that flickered on his singularly "
    "pale face, with a stern and insidious look, confronted me.";

static const char *PROMPT_READ_B_TEXT =
    "He was such a big boy that he wore high boots and carried a jackknife. He gazed and "
    "gazed at the cap, and could not keep from fingering the blue tassel.";

static const char *PROMPT_READ_C_TEXT =
    "All passed so quickly. There was so much going on around him. The tree quite forgot to "
    "look to himself.";

static const char *PROMPT_READ_D_TEXT =
    "Suddenly I was back in the old days before you felt we ought to drift apart. It was some "
    "trick, the way your eyebrows raised.";

static void add_builtin_prompt(CsmEngine *e, const char *name, int spk, const char *txt, const char *rel_wav) {
    if (e->num_prompts >= CSM_MAX_PROMPTS) return;
    struct stat sb;
    char p[1024];
    snprintf(p, sizeof(p), "%s/prompts/%s", e->csm_dir, rel_wav);
    if (stat(p, &sb) != 0) return;
    CsmPromptCache *pc = &e->prompts[e->num_prompts++];
    snprintf(pc->name, sizeof(pc->name), "%s", name);
    pc->speaker_id = spk;
    snprintf(pc->text, sizeof(pc->text), "%s", txt);
    snprintf(pc->wav_path, sizeof(pc->wav_path), "%s", p);
}

static void register_builtin_prompts(CsmEngine *e) {
    add_builtin_prompt(e, "conversational_a", 0, PROMPT_CONV_A_TEXT, "conversational_a.wav");
    add_builtin_prompt(e, "conversational_b", 1, PROMPT_CONV_B_TEXT, "conversational_b.wav");
    add_builtin_prompt(e, "read_speech_a", 0, PROMPT_READ_A_TEXT, "read_speech_a.wav");
    add_builtin_prompt(e, "read_speech_b", 1, PROMPT_READ_B_TEXT, "read_speech_b.wav");
    add_builtin_prompt(e, "read_speech_c", 0, PROMPT_READ_C_TEXT, "read_speech_c.wav");
    add_builtin_prompt(e, "read_speech_d", 0, PROMPT_READ_D_TEXT, "read_speech_d.wav");
}

static void invalidate_prompt_kv_caches(CsmEngine *e) {
    for (int i = 0; i < e->num_prompts; i++) {
        e->prompts[i].kv_ready = 0;
        e->prompts[i].kv_len = 0;
        for (int l = 0; l < CSM_B_LAYERS; l++) {
            free(e->prompts[i].k_snap[l]); e->prompts[i].k_snap[l] = NULL;
            free(e->prompts[i].v_snap[l]); e->prompts[i].v_snap[l] = NULL;
        }
    }
}

/* ---- Linear + Optional LoRA Dispatch Helper (Hardware-vectorized Split-Q8S) ---- */
static void dispatch_linear_q8s(
    PmBatch batch,
    const CsmEngine *e,
    int n_tok,
    int rows,
    int cols,
    int add,
    Bf16Slice w,
    PmBuffer x_buf,
    int64_t x_off,
    PmBuffer out_buf,
    int64_t out_off,
    PmBuffer tmp_add_buf, /* scratch buffer of size [n_tok, rows] used when add!=0 && n_tok<=8 */
    const CsmLoraSlot *lora
) {
    if (n_tok <= 8) {
        PmBuffer dst = (add != 0 && tmp_add_buf != NULL) ? tmp_add_buf : out_buf;
        int64_t doff = (add != 0 && tmp_add_buf != NULL) ? 0 : out_off;
        PmArg a[] = {
            csm_arg_int(rows), csm_arg_int(cols), csm_arg_int(n_tok),
            csm_arg_view(e->w_bf16, (int64_t)w.qs_off, w.qs_elems),
            csm_arg_view(e->w_bf16, (int64_t)w.ds_off, w.ds_elems),
            csm_arg_view(x_buf, x_off, (int64_t)n_tok * cols),
            csm_arg_view(dst, doff, (int64_t)n_tok * rows)
        };
        pm_launch(batch, e->k.k_proj2_q8s, (rows + 1) / 2, 32, 128, a, 7);
        if (add != 0 && tmp_add_buf != NULL) {
            pm_barrier(batch);
            PmArg va[] = {
                csm_arg_int((int64_t)n_tok * rows), csm_arg_f32(1.0f),
                csm_arg_view(tmp_add_buf, 0, (int64_t)n_tok * rows),
                csm_arg_view(out_buf, out_off, (int64_t)n_tok * rows)
            };
            pm_launch(batch, e->k.k_vec_add_scale, (int64_t)n_tok * rows, 1, 128, va, 4);
        }
    } else {
        int tt = (n_tok + 63) / 64;
        int rt = (rows + 31) / 32;
        PmArg a[] = {
            csm_arg_int(rows), csm_arg_int(cols), csm_arg_int(n_tok), csm_arg_int(add),
            csm_arg_view(e->w_bf16, (int64_t)w.qs_off, w.qs_elems),
            csm_arg_view(e->w_bf16, (int64_t)w.ds_off, w.ds_elems),
            csm_arg_view(x_buf, x_off, (int64_t)n_tok * cols),
            csm_arg_view(out_buf, out_off, (int64_t)n_tok * rows)
        };
        pm_launch(batch, e->k.k_gemm_q8s, tt * rt, 128, 128, a, 8);
    }
    if (lora && lora->active && e->lora_scale != 0.0f && e->lora_w_buf) {
        pm_barrier(batch);
        float eff_scale = e->lora_scale * lora->alpha_scale;
        PmArg la[] = {
            csm_arg_int(lora->rank), csm_arg_int(lora->in_dim),
            csm_arg_view(e->lora_w_buf, (int64_t)lora->a_off, (int64_t)lora->rank * lora->in_dim),
            csm_arg_view(x_buf, x_off, (int64_t)n_tok * lora->in_dim),
            csm_arg_view(e->lora_tmp, 0, (int64_t)n_tok * lora->rank)
        };
        pm_launch(batch, e->k.k_lora_a, (int64_t)n_tok * lora->rank, 32, 32, la, 5);
        pm_barrier(batch);
        PmArg lb[] = {
            csm_arg_int(lora->out_dim), csm_arg_int(lora->rank), csm_arg_f32(eff_scale),
            csm_arg_view(e->lora_w_buf, (int64_t)lora->b_off, (int64_t)lora->out_dim * lora->rank),
            csm_arg_view(e->lora_tmp, 0, (int64_t)n_tok * lora->rank),
            csm_arg_view(out_buf, out_off, (int64_t)n_tok * lora->out_dim)
        };
        pm_launch(batch, e->k.k_lora_b_add, (int64_t)n_tok * lora->out_dim, 1, 128, lb, 6);
    }
}

#define dispatch_linear_bf16(b, e, nt, r, c, add, w, xb, xo, ob, oo, lr) \
    dispatch_linear_q8s(b, e, nt, r, c, add, w, xb, xo, ob, oo, ((r) == CSM_B_DIM ? (e)->b_norm_out : (e)->d_norm_out), lr)

static inline int check_barge_in(const CsmSpeakOptions *o, const CsmEngine *e, uint64_t start_epoch);

/* ---- Run Backbone Forward on `n_tok` embeddings already in `e->b_x` at `pos_offset` ---- */
/* If `compute_cb0 != 0`, copies final hidden state of last token into `e->b_last_h` and computes `e->b_cb0_logits`. */
static int run_backbone_chunk_ex(
    CsmEngine *e,
    int n_tok,
    int pos_offset,
    int compute_cb0,
    const CsmSpeakOptions *abort_opts,
    uint64_t start_epoch,
    int *out_barge_in,
    float (*capture_sum_h)[CSM_B_DIM],
    char *err,
    size_t errcap
) {
    PmBatch batch = NULL;
    if (pm_begin_concurrent(&batch) != PM_OK) { csm_set_err(err, errcap, "backbone pm_begin failed"); return -1; }
    int64_t kv_cap = (int64_t)CSM_B_MAXSEQ * CSM_B_KVDIM;

    for (int l = 0; l < CSM_B_LAYERS; l++) {
        const CsmLayerW *lw = &e->b_layers[l];
        /* Input RMSNorm */
        {
            PmArg a[] = {
                csm_arg_int(n_tok), csm_arg_int(CSM_B_DIM), csm_arg_f32(1e-5f),
                csm_arg_view(e->b_x, 0, (int64_t)n_tok * CSM_B_DIM),
                csm_arg_view(e->w_f32, (int64_t)lw->ln1.off, lw->ln1.elems),
                csm_arg_view(e->b_norm_out, 0, (int64_t)n_tok * CSM_B_DIM)
            };
            pm_launch(batch, e->k.k_rmsnorm, n_tok, 128, 128, a, 6);
        }
        pm_barrier(batch);
        /* Q, K, V in parallel */
        dispatch_linear_bf16(batch, e, n_tok, CSM_B_DIM, CSM_B_DIM, 0, lw->q, e->b_norm_out, 0, e->b_q, 0, &e->b_lora[l][0]);
        dispatch_linear_bf16(batch, e, n_tok, CSM_B_KVDIM, CSM_B_DIM, 0, lw->k, e->b_norm_out, 0, e->b_k, 0, &e->b_lora[l][1]);
        dispatch_linear_bf16(batch, e, n_tok, CSM_B_KVDIM, CSM_B_DIM, 0, lw->v, e->b_norm_out, 0, e->b_v, 0, &e->b_lora[l][2]);
        pm_barrier(batch);

        /* Interleaved Llama-3.2 Scaled RoPE on Q & K in parallel */
        {
            PmArg rq[] = {
                csm_arg_int(CSM_B_HEADS), csm_arg_int(CSM_B_HD), csm_arg_int(pos_offset),
                csm_arg_view(e->w_f32, (int64_t)e->b_rope_cos.off, e->b_rope_cos.elems),
                csm_arg_view(e->w_f32, (int64_t)e->b_rope_sin.off, e->b_rope_sin.elems),
                csm_arg_view(e->b_q, 0, (int64_t)n_tok * CSM_B_DIM)
            };
            pm_launch(batch, e->k.k_rope_interleaved, (int64_t)n_tok * CSM_B_HEADS, 1, 128, rq, 6);
            PmArg rk[] = {
                csm_arg_int(CSM_B_KVH), csm_arg_int(CSM_B_HD), csm_arg_int(pos_offset),
                csm_arg_view(e->w_f32, (int64_t)e->b_rope_cos.off, e->b_rope_cos.elems),
                csm_arg_view(e->w_f32, (int64_t)e->b_rope_sin.off, e->b_rope_sin.elems),
                csm_arg_view(e->b_k, 0, (int64_t)n_tok * CSM_B_KVDIM)
            };
            pm_launch(batch, e->k.k_rope_interleaved, (int64_t)n_tok * CSM_B_KVH, 1, 128, rk, 6);
        }
        pm_barrier(batch);
        /* Store K, V */
        {
            PmArg sk[] = {
                csm_arg_int(pos_offset), csm_arg_int(CSM_B_KVDIM),
                csm_arg_view(e->b_k, 0, (int64_t)n_tok * CSM_B_KVDIM),
                csm_arg_view(e->b_v, 0, (int64_t)n_tok * CSM_B_KVDIM),
                csm_arg_view(e->b_kc[l], 0, kv_cap),
                csm_arg_view(e->b_vc[l], 0, kv_cap)
            };
            pm_launch(batch, e->k.k_kv_store, (int64_t)n_tok * CSM_B_KVDIM, 1, 128, sk, 6);
        }
        pm_barrier(batch);
        /* Causal GQA */
        if (n_tok == 1) {
            PmArg aa[] = {
                csm_arg_int(pos_offset), csm_arg_int(CSM_B_HEADS), csm_arg_int(CSM_B_KVH), csm_arg_int(CSM_B_HD),
                csm_arg_view(e->b_q, 0, CSM_B_DIM),
                csm_arg_view(e->b_kc[l], 0, kv_cap),
                csm_arg_view(e->b_vc[l], 0, kv_cap),
                csm_arg_view(e->b_attn, 0, CSM_B_DIM)
            };
            pm_launch(batch, e->k.k_gqa_decode, CSM_B_HEADS, 32, 32, aa, 8);
        } else {
            PmArg aa[] = {
                csm_arg_int(n_tok), csm_arg_int(pos_offset), csm_arg_int(CSM_B_HEADS), csm_arg_int(CSM_B_KVH), csm_arg_int(CSM_B_HD),
                csm_arg_view(e->b_q, 0, (int64_t)n_tok * CSM_B_DIM),
                csm_arg_view(e->b_kc[l], 0, kv_cap),
                csm_arg_view(e->b_vc[l], 0, kv_cap),
                csm_arg_view(e->b_attn, 0, (int64_t)n_tok * CSM_B_DIM)
            };
            pm_launch(batch, e->k.k_gqa_prefill, (int64_t)CSM_B_HEADS * n_tok, 1, 128, aa, 9);
        }
        pm_barrier(batch);
        /* O proj + residual add */
        dispatch_linear_bf16(batch, e, n_tok, CSM_B_DIM, CSM_B_DIM, 1, lw->o, e->b_attn, 0, e->b_x, 0, &e->b_lora[l][3]);
        pm_barrier(batch);

        /* Post-attention RMSNorm */
        {
            PmArg a[] = {
                csm_arg_int(n_tok), csm_arg_int(CSM_B_DIM), csm_arg_f32(1e-5f),
                csm_arg_view(e->b_x, 0, (int64_t)n_tok * CSM_B_DIM),
                csm_arg_view(e->w_f32, (int64_t)lw->ln2.off, lw->ln2.elems),
                csm_arg_view(e->b_norm_out, 0, (int64_t)n_tok * CSM_B_DIM)
            };
            pm_launch(batch, e->k.k_rmsnorm, n_tok, 128, 128, a, 6);
        }
        pm_barrier(batch);
        /* SwiGLU FFN: gate & up in parallel -> silu(gate)*up -> down + residual add */
        dispatch_linear_bf16(batch, e, n_tok, CSM_B_INTER, CSM_B_DIM, 0, lw->gate, e->b_norm_out, 0, e->b_gate, 0, NULL);
        dispatch_linear_bf16(batch, e, n_tok, CSM_B_INTER, CSM_B_DIM, 0, lw->up, e->b_norm_out, 0, e->b_up, 0, NULL);
        pm_barrier(batch);
        {
            PmArg as[] = {
                csm_arg_view(e->b_gate, 0, (int64_t)n_tok * CSM_B_INTER),
                csm_arg_view(e->b_up, 0, (int64_t)n_tok * CSM_B_INTER),
                csm_arg_view(e->b_gate, 0, (int64_t)n_tok * CSM_B_INTER)
            };
            pm_launch(batch, e->k.k_swiglu_mul, (int64_t)n_tok * CSM_B_INTER, 1, 128, as, 3);
        }
        pm_barrier(batch);
        dispatch_linear_bf16(batch, e, n_tok, CSM_B_DIM, CSM_B_INTER, 1, lw->down, e->b_gate, 0, e->b_x, 0, NULL);
        pm_barrier(batch);

        /* Optional zero-reload residual-stream steering vector */
        if (e->steer_scale[l] != 0.0f && e->steer_buf) {
            PmArg ast[] = {
                csm_arg_int(CSM_B_DIM), csm_arg_f32(e->steer_scale[l]),
                csm_arg_view(e->steer_buf, (int64_t)l * CSM_B_DIM * (int64_t)sizeof(float), CSM_B_DIM),
                csm_arg_view(e->b_x, 0, (int64_t)n_tok * CSM_B_DIM)
            };
            pm_launch(batch, e->k.k_vec_add_scale, (int64_t)n_tok * CSM_B_DIM, 1, 128, ast, 4);
            pm_barrier(batch);
        }

        /* Optional per-layer hidden-state capture (used only by /v1/hidden extraction) */
        if (capture_sum_h) {
            if (pm_wait(batch, NULL) != PM_OK) {
                csm_set_err(err, errcap, "backbone capture wait failed: %s", pm_log());
                return -1;
            }
            const float *hx = (const float *)pm_contents(e->b_x);
            float *dst = capture_sum_h[l];
            for (int t = 0; t < n_tok; t++) {
                const float *row = hx + (size_t)t * CSM_B_DIM;
                for (int d = 0; d < CSM_B_DIM; d++) dst[d] += row[d];
            }
            batch = NULL;
            if (pm_begin_concurrent(&batch) != PM_OK) {
                csm_set_err(err, errcap, "backbone capture pm_begin failed");
                return -1;
            }
        }

        /* Sub-2ms preemption point every 4 backbone layers during single-token decode */
        if (abort_opts && n_tok == 1 && ((l & 3) == 3) && l + 1 < CSM_B_LAYERS) {
            if (pm_wait(batch, NULL) != PM_OK) {
                csm_set_err(err, errcap, "backbone Metal batch failed: %s", pm_log());
                return -1;
            }
            if (check_barge_in(abort_opts, e, start_epoch)) {
                if (out_barge_in) *out_barge_in = 1;
                return -1;
            }
            batch = NULL;
            if (pm_begin_concurrent(&batch) != PM_OK) {
                csm_set_err(err, errcap, "backbone pm_begin failed");
                return -1;
            }
        }
    }

    if (compute_cb0) {
        int64_t last_off = (int64_t)(n_tok - 1) * CSM_B_DIM * (int64_t)sizeof(float);
        PmArg an[] = {
            csm_arg_int(1), csm_arg_int(CSM_B_DIM), csm_arg_f32(1e-5f),
            csm_arg_view(e->b_x, last_off, CSM_B_DIM),
            csm_arg_view(e->w_f32, (int64_t)e->b_norm.off, e->b_norm.elems),
            csm_arg_view(e->b_last_h, 0, CSM_B_DIM)
        };
        pm_launch(batch, e->k.k_rmsnorm, 1, 128, 128, an, 6);
        pm_barrier(batch);
        dispatch_linear_bf16(batch, e, 1, CSM_AVOCAB, CSM_B_DIM, 0, e->cb0_head, e->b_last_h, 0, e->b_cb0_logits, 0, NULL);
    }

    if (pm_wait(batch, NULL) != PM_OK) {
        csm_set_err(err, errcap, "backbone Metal batch failed: %s", pm_log());
        return -1;
    }
    return 0;
}

static int run_backbone_chunk(CsmEngine *e, int n_tok, int pos_offset, int compute_cb0, char *err, size_t errcap) {
    return run_backbone_chunk_ex(e, n_tok, pos_offset, compute_cb0, NULL, 0, NULL, NULL, err, errcap);
}

/* ---- Run Depth Decoder for `n_tok` (2 at step 0, 1 at steps 1..30) -> logits for `head_idx` ---- */
static int run_decoder_step(CsmEngine *e, int n_tok, int pos_offset, int head_idx, char *err, size_t errcap) {
    PmBatch batch = NULL;
    if (pm_begin_concurrent(&batch) != PM_OK) { csm_set_err(err, errcap, "decoder pm_begin failed"); return -1; }
    int64_t kv_cap = (int64_t)CSM_D_MAXSEQ * CSM_D_KVDIM;

    /* Project [n_tok, 2048] -> d_x [n_tok, 1024] in ONE batched Q8S launch (nb = 1 or 2) */
    dispatch_linear_bf16(batch, e, n_tok, CSM_D_DIM, CSM_B_DIM, 0, e->proj, e->d_in_2048, 0, e->d_x, 0, NULL);
    pm_barrier(batch);

    for (int l = 0; l < CSM_D_LAYERS; l++) {
        const CsmLayerW *lw = &e->d_layers[l];
        PmArg an1[] = {
            csm_arg_int(n_tok), csm_arg_int(CSM_D_DIM), csm_arg_f32(1e-5f),
            csm_arg_view(e->d_x, 0, (int64_t)n_tok * CSM_D_DIM),
            csm_arg_view(e->w_f32, (int64_t)lw->ln1.off, lw->ln1.elems),
            csm_arg_view(e->d_norm_out, 0, (int64_t)n_tok * CSM_D_DIM)
        };
        pm_launch(batch, e->k.k_rmsnorm, n_tok, 128, 128, an1, 6);
        pm_barrier(batch);

        dispatch_linear_bf16(batch, e, n_tok, CSM_D_DIM, CSM_D_DIM, 0, lw->q, e->d_norm_out, 0, e->d_q, 0, &e->d_lora[l][0]);
        dispatch_linear_bf16(batch, e, n_tok, CSM_D_KVDIM, CSM_D_DIM, 0, lw->k, e->d_norm_out, 0, e->d_k, 0, &e->d_lora[l][1]);
        dispatch_linear_bf16(batch, e, n_tok, CSM_D_KVDIM, CSM_D_DIM, 0, lw->v, e->d_norm_out, 0, e->d_v, 0, &e->d_lora[l][2]);
        pm_barrier(batch);

        PmArg rq[] = {
            csm_arg_int(CSM_D_HEADS), csm_arg_int(CSM_D_HD), csm_arg_int(pos_offset),
            csm_arg_view(e->w_f32, (int64_t)e->d_rope_cos.off, e->d_rope_cos.elems),
            csm_arg_view(e->w_f32, (int64_t)e->d_rope_sin.off, e->d_rope_sin.elems),
            csm_arg_view(e->d_q, 0, (int64_t)n_tok * CSM_D_DIM)
        };
        pm_launch(batch, e->k.k_rope_interleaved, (int64_t)n_tok * CSM_D_HEADS, 1, 128, rq, 6);
        PmArg rk[] = {
            csm_arg_int(CSM_D_KVH), csm_arg_int(CSM_D_HD), csm_arg_int(pos_offset),
            csm_arg_view(e->w_f32, (int64_t)e->d_rope_cos.off, e->d_rope_cos.elems),
            csm_arg_view(e->w_f32, (int64_t)e->d_rope_sin.off, e->d_rope_sin.elems),
            csm_arg_view(e->d_k, 0, (int64_t)n_tok * CSM_D_KVDIM)
        };
        pm_launch(batch, e->k.k_rope_interleaved, (int64_t)n_tok * CSM_D_KVH, 1, 128, rk, 6);
        pm_barrier(batch);

        PmArg sk[] = {
            csm_arg_int(pos_offset), csm_arg_int(CSM_D_KVDIM),
            csm_arg_view(e->d_k, 0, (int64_t)n_tok * CSM_D_KVDIM),
            csm_arg_view(e->d_v, 0, (int64_t)n_tok * CSM_D_KVDIM),
            csm_arg_view(e->d_kc[l], 0, kv_cap),
            csm_arg_view(e->d_vc[l], 0, kv_cap)
        };
        pm_launch(batch, e->k.k_kv_store, (int64_t)n_tok * CSM_D_KVDIM, 1, 128, sk, 6);
        pm_barrier(batch);

        if (n_tok == 1) {
            PmArg aa[] = {
                csm_arg_int(pos_offset), csm_arg_int(CSM_D_HEADS), csm_arg_int(CSM_D_KVH), csm_arg_int(CSM_D_HD),
                csm_arg_view(e->d_q, 0, CSM_D_DIM),
                csm_arg_view(e->d_kc[l], 0, kv_cap),
                csm_arg_view(e->d_vc[l], 0, kv_cap),
                csm_arg_view(e->d_attn, 0, CSM_D_DIM)
            };
            pm_launch(batch, e->k.k_gqa_decode, CSM_D_HEADS, 32, 32, aa, 8);
        } else {
            PmArg aa[] = {
                csm_arg_int(n_tok), csm_arg_int(pos_offset), csm_arg_int(CSM_D_HEADS), csm_arg_int(CSM_D_KVH), csm_arg_int(CSM_D_HD),
                csm_arg_view(e->d_q, 0, (int64_t)n_tok * CSM_D_DIM),
                csm_arg_view(e->d_kc[l], 0, kv_cap),
                csm_arg_view(e->d_vc[l], 0, kv_cap),
                csm_arg_view(e->d_attn, 0, (int64_t)n_tok * CSM_D_DIM)
            };
            pm_launch(batch, e->k.k_gqa_prefill, (int64_t)CSM_D_HEADS * n_tok, 1, 128, aa, 9);
        }
        pm_barrier(batch);

        dispatch_linear_bf16(batch, e, n_tok, CSM_D_DIM, CSM_D_DIM, 1, lw->o, e->d_attn, 0, e->d_x, 0, &e->d_lora[l][3]);
        pm_barrier(batch);

        PmArg an2[] = {
            csm_arg_int(n_tok), csm_arg_int(CSM_D_DIM), csm_arg_f32(1e-5f),
            csm_arg_view(e->d_x, 0, (int64_t)n_tok * CSM_D_DIM),
            csm_arg_view(e->w_f32, (int64_t)lw->ln2.off, lw->ln2.elems),
            csm_arg_view(e->d_norm_out, 0, (int64_t)n_tok * CSM_D_DIM)
        };
        pm_launch(batch, e->k.k_rmsnorm, n_tok, 128, 128, an2, 6);
        pm_barrier(batch);

        dispatch_linear_bf16(batch, e, n_tok, CSM_D_INTER, CSM_D_DIM, 0, lw->gate, e->d_norm_out, 0, e->d_gate, 0, NULL);
        dispatch_linear_bf16(batch, e, n_tok, CSM_D_INTER, CSM_D_DIM, 0, lw->up, e->d_norm_out, 0, e->d_up, 0, NULL);
        pm_barrier(batch);
        PmArg as[] = {
            csm_arg_view(e->d_gate, 0, (int64_t)n_tok * CSM_D_INTER),
            csm_arg_view(e->d_up, 0, (int64_t)n_tok * CSM_D_INTER),
            csm_arg_view(e->d_gate, 0, (int64_t)n_tok * CSM_D_INTER)
        };
        pm_launch(batch, e->k.k_swiglu_mul, (int64_t)n_tok * CSM_D_INTER, 1, 128, as, 3);
        pm_barrier(batch);

        dispatch_linear_bf16(batch, e, n_tok, CSM_D_DIM, CSM_D_INTER, 1, lw->down, e->d_gate, 0, e->d_x, 0, NULL);
        pm_barrier(batch);
    }

    int64_t last_off = (int64_t)(n_tok - 1) * CSM_D_DIM * (int64_t)sizeof(float);
    PmArg anf[] = {
        csm_arg_int(1), csm_arg_int(CSM_D_DIM), csm_arg_f32(1e-5f),
        csm_arg_view(e->d_x, last_off, CSM_D_DIM),
        csm_arg_view(e->w_f32, (int64_t)e->d_norm.off, e->d_norm.elems),
        csm_arg_view(e->d_norm_out, 0, CSM_D_DIM)
    };
    pm_launch(batch, e->k.k_rmsnorm, 1, 128, 128, anf, 6);
    pm_barrier(batch);
    dispatch_linear_bf16(batch, e, 1, CSM_AVOCAB, CSM_D_DIM, 0, e->audio_heads[head_idx], e->d_norm_out, 0, e->d_logits, 0, NULL);

    if (pm_wait(batch, NULL) != PM_OK) {
        csm_set_err(err, errcap, "decoder Metal batch failed: %s", pm_log());
        return -1;
    }
    return 0;
}

/* ---- Embedding Helpers ---- */
static void fill_text_embed(const CsmEngine *e, int32_t token_id, float *dst) {
    if (token_id < 0 || token_id >= CSM_TVOCAB) token_id = 0;
    const uint16_t *row = e->text_emb_bf16 + (size_t)token_id * CSM_B_DIM;
    for (int i = 0; i < CSM_B_DIM; i++) dst[i] = csm_bf16_to_f32(row[i]);
}

static void fill_audio_frame_embed(const CsmEngine *e, const int32_t codes[32], float *dst) {
    memset(dst, 0, CSM_B_DIM * sizeof(float));
    for (int cb = 0; cb < 32; cb++) {
        int64_t idx = csm_audio_embed_index(cb, codes[cb]);
        if (idx < 0) continue;
        const float *row = e->audio_emb_f32 + (size_t)idx * CSM_B_DIM;
        for (int i = 0; i < CSM_B_DIM; i++) dst[i] += row[i];
    }
}

static int prefill_embeddings(CsmEngine *e, const float *embs, int n_tok, int *cur_pos, int compute_last_cb0, char *err, size_t errcap) {
    /* For short text prefills (<= 32 tokens), chunk into nb <= 8 for hardware-vectorized Q8S! */
    int max_chunk = (n_tok <= 32) ? 8 : CSM_MAX_PREFILL_CHUNK;
    int off = 0;
    while (off < n_tok) {
        int chunk = n_tok - off;
        if (chunk > max_chunk) chunk = max_chunk;
        int is_last = (off + chunk == n_tok);
        memcpy(pm_contents(e->b_x), embs + (size_t)off * CSM_B_DIM, (size_t)chunk * CSM_B_DIM * sizeof(float));
        if (run_backbone_chunk(e, chunk, *cur_pos, is_last && compute_last_cb0, err, errcap) != 0) return -1;
        *cur_pos += chunk;
        off += chunk;
    }
    return 0;
}

/* ---- Ensure Built-in Voice Prompt KV Snapshot Is Ready ---- */
static int ensure_prompt_kv(CsmEngine *e, CsmPromptCache *pc, char *err, size_t errcap) {
    if (pc->kv_ready) return 0;
    if (!pc->audio_codes) {
        FILE *fp = fopen(pc->wav_path, "rb");
        if (!fp) { csm_set_err(err, errcap, "open prompt wav %s failed", pc->wav_path); return -1; }
        fseek(fp, 0, SEEK_END);
        long sz = ftell(fp);
        fseek(fp, 0, SEEK_SET);
        uint8_t *wbuf = (uint8_t *)malloc((size_t)sz);
        if (!wbuf || fread(wbuf, 1, (size_t)sz, fp) != (size_t)sz) { free(wbuf); fclose(fp); return -1; }
        fclose(fp);
        float *pcm = NULL;
        size_t pcm_len = 0;
        int rc = csm_wav_decode(wbuf, (size_t)sz, 24000, &pcm, &pcm_len, err, errcap);
        free(wbuf);
        if (rc != 0) return -1;
        rc = csm_mimi_encode(e->mimi, pcm, pcm_len, &pc->audio_codes, &pc->n_audio_frames, err, errcap);
        free(pcm);
        if (rc != 0) return -1;
    }

    int32_t *tids = NULL;
    int tlen = 0;
    if (csm_tok_encode_segment(e->tok, pc->speaker_id, pc->text, &tids, &tlen) != 0) return -1;

    int total = tlen + pc->n_audio_frames + 1; /* text + audio frames + audio EOS frame */
    float *embs = (float *)malloc((size_t)total * CSM_B_DIM * sizeof(float));
    if (!embs) { free(tids); return -1; }
    for (int i = 0; i < tlen; i++) fill_text_embed(e, tids[i], embs + (size_t)i * CSM_B_DIM);
    for (int f = 0; f < pc->n_audio_frames; f++) {
        fill_audio_frame_embed(e, pc->audio_codes + f * 32, embs + (size_t)(tlen + f) * CSM_B_DIM);
    }
    int32_t eos_codes[32] = {0};
    fill_audio_frame_embed(e, eos_codes, embs + (size_t)(tlen + pc->n_audio_frames) * CSM_B_DIM);
    free(tids);

    int pos = 0;
    int rc = prefill_embeddings(e, embs, total, &pos, 0, err, errcap);
    free(embs);
    if (rc != 0) return -1;

    size_t kv_bytes = (size_t)pos * CSM_B_KVDIM * sizeof(float);
    for (int l = 0; l < CSM_B_LAYERS; l++) {
        pc->k_snap[l] = (float *)malloc(kv_bytes);
        pc->v_snap[l] = (float *)malloc(kv_bytes);
        memcpy(pc->k_snap[l], pm_contents(e->b_kc[l]), kv_bytes);
        memcpy(pc->v_snap[l], pm_contents(e->b_vc[l]), kv_bytes);
    }
    pc->kv_len = pos;
    pc->kv_ready = 1;
    return 0;
}

/* ---- Top-k Temperature Sampler (xorshift64*) ---- */
static uint64_t rng_next(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 2685821657736338717ULL;
}

static int sample_topk_f32(const float *logits, int vocab, int topk, float temp, uint64_t *rng) {
    if (temp <= 1e-4f || topk <= 1) {
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < vocab; i++) if (logits[i] > bv) { bv = logits[i]; best = i; }
        return best;
    }
    if (topk > vocab) topk = vocab;
    int idx[256];
    float val[256];
    int k = topk < 256 ? topk : 256;
    /* Maintain top-k min-scan */
    for (int i = 0; i < k; i++) { idx[i] = i; val[i] = logits[i]; }
    int min_p = 0;
    for (int i = 1; i < k; i++) if (val[i] < val[min_p]) min_p = i;
    for (int i = k; i < vocab; i++) {
        if (logits[i] > val[min_p]) {
            val[min_p] = logits[i];
            idx[min_p] = i;
            min_p = 0;
            for (int j = 1; j < k; j++) if (val[j] < val[min_p]) min_p = j;
        }
    }
    float mx = val[0];
    for (int i = 1; i < k; i++) if (val[i] > mx) mx = val[i];
    double sum = 0.0;
    double probs[256];
    float inv_t = 1.0f / temp;
    for (int i = 0; i < k; i++) {
        probs[i] = exp((double)((val[i] - mx) * inv_t));
        sum += probs[i];
    }
    double u = ((double)(rng_next(rng) >> 11) / (double)(1ULL << 53)) * sum;
    double cdf = 0.0;
    for (int i = 0; i < k; i++) {
        cdf += probs[i];
        if (u <= cdf) return idx[i];
    }
    return idx[k - 1];
}

/* ---- Open / Close Engine ---- */

CsmEngine *csm_engine_open(
    const char *csm_dir,
    const char *mimi_dir,
    const char *smart_turn_path,
    const char *tokenizer_path,
    const char *kernel_path,
    char *err,
    size_t errcap
) {
    PmDeviceInfo dev;
    memset(&dev, 0, sizeof(dev));
    if (pm_open(&dev) != PM_OK) {
        csm_set_err(err, errcap, "Metal device open failed: %s", pm_log());
        return NULL;
    }

    CsmEngine *e = (CsmEngine *)calloc(1, sizeof(CsmEngine));
    if (!e) return NULL;
    pthread_mutex_init(&e->mu, NULL);
    pthread_mutex_init(&e->info_mu, NULL);
    atomic_init(&e->cancel_epoch, 0);
    snprintf(e->device_name, sizeof(e->device_name), "%s", dev.name);
    snprintf(e->csm_dir, sizeof(e->csm_dir), "%s", csm_dir);

    if (load_csm_kernels(&e->k, kernel_path, err, errcap) != 0) { csm_engine_close(e); return NULL; }

    char tok_path[1024];
    if (resolve_tokenizer_path(csm_dir, tokenizer_path, tok_path, sizeof(tok_path)) != 0) {
        csm_set_err(err, errcap, "could not find Llama-3.2 tokenizer.json");
        csm_engine_close(e);
        return NULL;
    }
    e->tok = csm_tok_load(tok_path, err, errcap);
    if (!e->tok) { csm_engine_close(e); return NULL; }

    /* Load CSM-1B weights */
    char st_path[1024];
    snprintf(st_path, sizeof(st_path), "%s/model.safetensors", csm_dir);
    CsmStFile sf;
    if (csm_st_open(&sf, st_path, err, errcap) != 0) { csm_engine_close(e); return NULL; }

    /* Load embeddings to CPU unified RAM */
    const CsmStTensor *tte = csm_st_find(&sf, "text_embeddings.weight");
    const CsmStTensor *tae = csm_st_find(&sf, "audio_embeddings.weight");
    if (!tte || !tae) {
        csm_st_close(&sf); csm_set_err(err, errcap, "csm missing embedding tables"); csm_engine_close(e); return NULL;
    }
    e->text_emb_bf16 = (uint16_t *)malloc((size_t)CSM_TVOCAB * CSM_B_DIM * sizeof(uint16_t));
    e->audio_emb_f32 = (float *)malloc((size_t)CSM_NCB * CSM_AVOCAB * CSM_B_DIM * sizeof(float));
    if (!e->text_emb_bf16 || !e->audio_emb_f32) { csm_st_close(&sf); csm_engine_close(e); return NULL; }
    {
        /* Convert text_embeddings via alignment-safe memcpy so arbitrary SafeTensors header sizes are UB-free */
        const uint8_t *src = sf.mapped + tte->data_offset;
        size_t total_te = (size_t)CSM_TVOCAB * CSM_B_DIM;
        for (size_t i = 0; i < total_te; i++) {
            float fv;
            memcpy(&fv, src + i * sizeof(float), sizeof(float));
            e->text_emb_bf16[i] = csm_f32_to_bf16(fv);
        }
        if (csm_st_read_f32(&sf, tae, e->audio_emb_f32, (size_t)CSM_NCB * CSM_AVOCAB * CSM_B_DIM) != 0) {
            csm_st_close(&sf); csm_engine_close(e); return NULL;
        }
    }

    /* Allocate Metal weight buffers: ~1.35 GB Q8_0 + 4 MB F32 */
    size_t bf16_cap = 1400ULL * 1024ULL * 1024ULL;
    size_t f32_cap  = 4ULL * 1024ULL * 1024ULL;
    if (pm_alloc(bf16_cap, &e->w_bf16) != PM_OK || pm_alloc(f32_cap, &e->w_f32) != PM_OK) {
        csm_st_close(&sf); csm_set_err(err, errcap, "Metal alloc failed for CSM-1B weights"); csm_engine_close(e); return NULL;
    }
    uint8_t *bbase = (uint8_t *)pm_contents(e->w_bf16);
    uint8_t *fbase = (uint8_t *)pm_contents(e->w_f32);
    size_t bcur = 0, fcur = 0;
    char nm[192];

    for (int l = 0; l < CSM_B_LAYERS; l++) {
        CsmLayerW *lw = &e->b_layers[l];
        snprintf(nm, sizeof(nm), "backbone.layers.%d.input_layernorm.weight", l);
        if (up_f32(&sf, nm, fbase, &fcur, &lw->ln1, err, errcap) != 0) goto fail_st;
        snprintf(nm, sizeof(nm), "backbone.layers.%d.post_attention_layernorm.weight", l);
        if (up_f32(&sf, nm, fbase, &fcur, &lw->ln2, err, errcap) != 0) goto fail_st;
        snprintf(nm, sizeof(nm), "backbone.layers.%d.self_attn.q_proj.weight", l);
        if (up_bf16(&sf, nm, bbase, &bcur, 0, &lw->q, err, errcap) != 0) goto fail_st;
        snprintf(nm, sizeof(nm), "backbone.layers.%d.self_attn.k_proj.weight", l);
        if (up_bf16(&sf, nm, bbase, &bcur, 0, &lw->k, err, errcap) != 0) goto fail_st;
        snprintf(nm, sizeof(nm), "backbone.layers.%d.self_attn.v_proj.weight", l);
        if (up_bf16(&sf, nm, bbase, &bcur, 0, &lw->v, err, errcap) != 0) goto fail_st;
        snprintf(nm, sizeof(nm), "backbone.layers.%d.self_attn.o_proj.weight", l);
        if (up_bf16(&sf, nm, bbase, &bcur, 0, &lw->o, err, errcap) != 0) goto fail_st;
        snprintf(nm, sizeof(nm), "backbone.layers.%d.mlp.gate_proj.weight", l);
        if (up_bf16(&sf, nm, bbase, &bcur, 0, &lw->gate, err, errcap) != 0) goto fail_st;
        snprintf(nm, sizeof(nm), "backbone.layers.%d.mlp.up_proj.weight", l);
        if (up_bf16(&sf, nm, bbase, &bcur, 0, &lw->up, err, errcap) != 0) goto fail_st;
        snprintf(nm, sizeof(nm), "backbone.layers.%d.mlp.down_proj.weight", l);
        if (up_bf16(&sf, nm, bbase, &bcur, 0, &lw->down, err, errcap) != 0) goto fail_st;
    }
    if (up_f32(&sf, "backbone.norm.weight", fbase, &fcur, &e->b_norm, err, errcap) != 0) goto fail_st;
    if (up_bf16(&sf, "codebook0_head.weight", bbase, &bcur, 0, &e->cb0_head, err, errcap) != 0) goto fail_st;
    if (up_bf16(&sf, "projection.weight", bbase, &bcur, 0, &e->proj, err, errcap) != 0) goto fail_st;

    for (int l = 0; l < CSM_D_LAYERS; l++) {
        CsmLayerW *lw = &e->d_layers[l];
        snprintf(nm, sizeof(nm), "decoder.layers.%d.input_layernorm.weight", l);
        if (up_f32(&sf, nm, fbase, &fcur, &lw->ln1, err, errcap) != 0) goto fail_st;
        snprintf(nm, sizeof(nm), "decoder.layers.%d.post_attention_layernorm.weight", l);
        if (up_f32(&sf, nm, fbase, &fcur, &lw->ln2, err, errcap) != 0) goto fail_st;
        snprintf(nm, sizeof(nm), "decoder.layers.%d.self_attn.q_proj.weight", l);
        if (up_bf16(&sf, nm, bbase, &bcur, 0, &lw->q, err, errcap) != 0) goto fail_st;
        snprintf(nm, sizeof(nm), "decoder.layers.%d.self_attn.k_proj.weight", l);
        if (up_bf16(&sf, nm, bbase, &bcur, 0, &lw->k, err, errcap) != 0) goto fail_st;
        snprintf(nm, sizeof(nm), "decoder.layers.%d.self_attn.v_proj.weight", l);
        if (up_bf16(&sf, nm, bbase, &bcur, 0, &lw->v, err, errcap) != 0) goto fail_st;
        snprintf(nm, sizeof(nm), "decoder.layers.%d.self_attn.o_proj.weight", l);
        if (up_bf16(&sf, nm, bbase, &bcur, 0, &lw->o, err, errcap) != 0) goto fail_st;
        snprintf(nm, sizeof(nm), "decoder.layers.%d.mlp.gate_proj.weight", l);
        if (up_bf16(&sf, nm, bbase, &bcur, 0, &lw->gate, err, errcap) != 0) goto fail_st;
        snprintf(nm, sizeof(nm), "decoder.layers.%d.mlp.up_proj.weight", l);
        if (up_bf16(&sf, nm, bbase, &bcur, 0, &lw->up, err, errcap) != 0) goto fail_st;
        snprintf(nm, sizeof(nm), "decoder.layers.%d.mlp.down_proj.weight", l);
        if (up_bf16(&sf, nm, bbase, &bcur, 0, &lw->down, err, errcap) != 0) goto fail_st;
    }
    if (up_f32(&sf, "decoder.norm.weight", fbase, &fcur, &e->d_norm, err, errcap) != 0) goto fail_st;

    /* audio_head: [31, 1024, 2051] -> transpose each [1024, 2051] slice to [2051, 1024] Split-Q8S */
    {
        const CsmStTensor *tah = csm_st_find(&sf, "audio_head");
        if (!tah) { csm_set_err(err, errcap, "csm missing audio_head"); goto fail_st; }
        const uint8_t *src = sf.mapped + tah->data_offset;
        float *tr = (float *)malloc((size_t)CSM_AVOCAB * CSM_D_DIM * sizeof(float));
        if (!tr) goto fail_st;
        for (int i = 0; i < 31; i++) {
            const uint8_t *sl = src + (size_t)i * CSM_D_DIM * CSM_AVOCAB * sizeof(float);
            for (int r = 0; r < CSM_D_DIM; r++) {
                for (int c = 0; c < CSM_AVOCAB; c++) {
                    float fv;
                    memcpy(&fv, sl + ((size_t)r * CSM_AVOCAB + (size_t)c) * sizeof(float), sizeof(float));
                    tr[c * CSM_D_DIM + r] = fv;
                }
            }
            store_q8s_matrix(tr, CSM_AVOCAB, CSM_D_DIM, bbase, &bcur, &e->audio_heads[i]);
        }
        free(tr);
    }
    csm_st_close(&sf);

    /* Precompute Llama-3.2 Scaled RoPE tables into w_f32 */
    {
        size_t al = (fcur + 255u) & ~(size_t)255u;
        float *bc = (float *)(fbase + al);
        e->b_rope_cos.off = al; e->b_rope_cos.elems = CSM_B_MAXSEQ * (CSM_B_HD / 2);
        al = (al + (size_t)e->b_rope_cos.elems * 4u + 255u) & ~(size_t)255u;
        float *bs = (float *)(fbase + al);
        e->b_rope_sin.off = al; e->b_rope_sin.elems = CSM_B_MAXSEQ * (CSM_B_HD / 2);
        build_llama3_rope(bc, bs, CSM_B_MAXSEQ, CSM_B_HD);
        al = (al + (size_t)e->b_rope_sin.elems * 4u + 255u) & ~(size_t)255u;

        float *dc = (float *)(fbase + al);
        e->d_rope_cos.off = al; e->d_rope_cos.elems = CSM_D_MAXSEQ * (CSM_D_HD / 2);
        al = (al + (size_t)e->d_rope_cos.elems * 4u + 255u) & ~(size_t)255u;
        float *ds = (float *)(fbase + al);
        e->d_rope_sin.off = al; e->d_rope_sin.elems = CSM_D_MAXSEQ * (CSM_D_HD / 2);
        build_llama3_rope(dc, ds, CSM_D_MAXSEQ, CSM_D_HD);
        fcur = al + (size_t)e->d_rope_sin.elems * 4u;
    }

    pm_mark_readonly(e->w_bf16);
    pm_mark_readonly(e->w_f32);
    e->weight_bytes = bcur + fcur + (size_t)CSM_TVOCAB * CSM_B_DIM * 2u + (size_t)CSM_NCB * CSM_AVOCAB * CSM_B_DIM * 4u;

    /* Allocate Backbone & Decoder KV caches and scratch */
    for (int l = 0; l < CSM_B_LAYERS; l++) {
        if (pm_alloc((size_t)CSM_B_MAXSEQ * CSM_B_KVDIM * 4u, &e->b_kc[l]) != PM_OK ||
            pm_alloc((size_t)CSM_B_MAXSEQ * CSM_B_KVDIM * 4u, &e->b_vc[l]) != PM_OK) goto fail_no_st;
    }
    for (int l = 0; l < CSM_D_LAYERS; l++) {
        if (pm_alloc((size_t)CSM_D_MAXSEQ * CSM_D_KVDIM * 4u, &e->d_kc[l]) != PM_OK ||
            pm_alloc((size_t)CSM_D_MAXSEQ * CSM_D_KVDIM * 4u, &e->d_vc[l]) != PM_OK) goto fail_no_st;
    }
    if (pm_alloc((size_t)CSM_MAX_PREFILL_CHUNK * CSM_B_DIM * 4u, &e->b_x) != PM_OK ||
        pm_alloc((size_t)CSM_MAX_PREFILL_CHUNK * CSM_B_DIM * 4u, &e->b_norm_out) != PM_OK ||
        pm_alloc((size_t)CSM_MAX_PREFILL_CHUNK * CSM_B_DIM * 4u, &e->b_q) != PM_OK ||
        pm_alloc((size_t)CSM_MAX_PREFILL_CHUNK * CSM_B_KVDIM * 4u, &e->b_k) != PM_OK ||
        pm_alloc((size_t)CSM_MAX_PREFILL_CHUNK * CSM_B_KVDIM * 4u, &e->b_v) != PM_OK ||
        pm_alloc((size_t)CSM_MAX_PREFILL_CHUNK * CSM_B_DIM * 4u, &e->b_attn) != PM_OK ||
        pm_alloc((size_t)CSM_MAX_PREFILL_CHUNK * CSM_B_INTER * 4u, &e->b_gate) != PM_OK ||
        pm_alloc((size_t)CSM_MAX_PREFILL_CHUNK * CSM_B_INTER * 4u, &e->b_up) != PM_OK ||
        pm_alloc((size_t)CSM_B_DIM * 4u, &e->b_last_h) != PM_OK ||
        pm_alloc((size_t)CSM_AVOCAB * 4u, &e->b_cb0_logits) != PM_OK ||
        pm_alloc((size_t)2 * CSM_B_DIM * 4u, &e->d_in_2048) != PM_OK ||
        pm_alloc((size_t)2 * CSM_D_DIM * 4u, &e->d_x) != PM_OK ||
        pm_alloc((size_t)2 * CSM_D_DIM * 4u, &e->d_norm_out) != PM_OK ||
        pm_alloc((size_t)2 * CSM_D_DIM * 4u, &e->d_q) != PM_OK ||
        pm_alloc((size_t)2 * CSM_D_KVDIM * 4u, &e->d_k) != PM_OK ||
        pm_alloc((size_t)2 * CSM_D_KVDIM * 4u, &e->d_v) != PM_OK ||
        pm_alloc((size_t)2 * CSM_D_DIM * 4u, &e->d_attn) != PM_OK ||
        pm_alloc((size_t)2 * CSM_D_INTER * 4u, &e->d_gate) != PM_OK ||
        pm_alloc((size_t)2 * CSM_D_INTER * 4u, &e->d_up) != PM_OK ||
        pm_alloc((size_t)CSM_AVOCAB * 4u, &e->d_logits) != PM_OK ||
        pm_alloc((size_t)CSM_MAX_PREFILL_CHUNK * 64u * 4u, &e->lora_tmp) != PM_OK ||
        pm_alloc((size_t)CSM_B_LAYERS * CSM_B_DIM * 4u, &e->steer_buf) != PM_OK) {
        csm_set_err(err, errcap, "Metal scratch alloc failed for CSM-1B");
        goto fail_no_st;
    }

    /* Load Mimi 24 kHz 32-RVQ codec */
    size_t mimi_wb = 0;
    e->mimi = csm_mimi_load(mimi_dir, &e->k, &mimi_wb, err, errcap);
    if (!e->mimi) goto fail_no_st;
    e->weight_bytes += mimi_wb;

    /* Optional Smart Turn v3.2 EOU */
    if (smart_turn_path && smart_turn_path[0]) {
        char st_file[1024];
        struct stat sb;
        if (stat(smart_turn_path, &sb) == 0 && S_ISDIR(sb.st_mode)) {
            snprintf(st_file, sizeof(st_file), "%s/smart-turn-v3.2-gpu.onnx", smart_turn_path);
        } else {
            snprintf(st_file, sizeof(st_file), "%s", smart_turn_path);
        }
        if (stat(st_file, &sb) == 0) {
            size_t st_wb = 0;
            e->st = csm_smart_turn_load(st_file, &e->k, &st_wb, err, errcap);
            if (e->st) e->weight_bytes += st_wb;
        }
    }

    register_builtin_prompts(e);
    pm_memory(&dev);
    e->resident_bytes = dev.allocated_bytes;
    {
        CsmEngineInfo snap;
        memset(&snap, 0, sizeof(snap));
        snprintf(snap.model, sizeof(snap.model), "csm-1b");
        snprintf(snap.backend, sizeof(snap.backend), "metal");
        snprintf(snap.device_name, sizeof(snap.device_name), "%s", e->device_name);
        snap.loaded = 1;
        snap.mimi_loaded = e->mimi ? 1 : 0;
        snap.smart_turn_loaded = e->st ? 1 : 0;
        snap.weight_bytes = e->weight_bytes;
        snap.resident_bytes = e->resident_bytes;
        snap.mem_mb = (double)e->resident_bytes / (1024.0 * 1024.0);
        pthread_mutex_lock(&e->info_mu);
        e->info_snap = snap;
        pthread_mutex_unlock(&e->info_mu);
    }
    return e;

fail_st:
    csm_st_close(&sf);
fail_no_st:
    csm_engine_close(e);
    return NULL;
}

void csm_engine_close(CsmEngine *e) {
    if (!e) return;
    invalidate_prompt_kv_caches(e);
    for (int i = 0; i < e->num_prompts; i++) free(e->prompts[i].audio_codes);
    if (e->st) csm_smart_turn_free(e->st);
    if (e->mimi) csm_mimi_free(e->mimi);
    if (e->tok) csm_tok_free(e->tok);
    free(e->text_emb_bf16);
    free(e->audio_emb_f32);
    if (e->w_bf16) pm_free(e->w_bf16);
    if (e->w_f32) pm_free(e->w_f32);
    for (int l = 0; l < CSM_B_LAYERS; l++) {
        if (e->b_kc[l]) pm_free(e->b_kc[l]);
        if (e->b_vc[l]) pm_free(e->b_vc[l]);
    }
    for (int l = 0; l < CSM_D_LAYERS; l++) {
        if (e->d_kc[l]) pm_free(e->d_kc[l]);
        if (e->d_vc[l]) pm_free(e->d_vc[l]);
    }
    if (e->b_x) pm_free(e->b_x); if (e->b_norm_out) pm_free(e->b_norm_out);
    if (e->b_q) pm_free(e->b_q); if (e->b_k) pm_free(e->b_k); if (e->b_v) pm_free(e->b_v);
    if (e->b_attn) pm_free(e->b_attn); if (e->b_gate) pm_free(e->b_gate); if (e->b_up) pm_free(e->b_up);
    if (e->b_last_h) pm_free(e->b_last_h); if (e->b_cb0_logits) pm_free(e->b_cb0_logits);
    if (e->d_in_2048) pm_free(e->d_in_2048); if (e->d_x) pm_free(e->d_x); if (e->d_norm_out) pm_free(e->d_norm_out);
    if (e->d_q) pm_free(e->d_q); if (e->d_k) pm_free(e->d_k); if (e->d_v) pm_free(e->d_v);
    if (e->d_attn) pm_free(e->d_attn); if (e->d_gate) pm_free(e->d_gate); if (e->d_up) pm_free(e->d_up);
    if (e->d_logits) pm_free(e->d_logits);
    if (e->lora_w_buf) pm_free(e->lora_w_buf);
    if (e->lora_tmp) pm_free(e->lora_tmp);
    if (e->steer_buf) pm_free(e->steer_buf);
    free(e->persona_vecs);
    free(e->abliterate_vecs);
    if (e->k.mod) pm_unload(e->k.mod);
    pthread_mutex_destroy(&e->info_mu);
    pthread_mutex_destroy(&e->mu);
    free(e);
}

static void sync_info_locked(CsmEngine *e) {
    PmDeviceInfo dev = {0};
    if (pm_memory(&dev) == PM_OK) e->resident_bytes = dev.allocated_bytes;
    CsmEngineInfo snap;
    memset(&snap, 0, sizeof(snap));
    snprintf(snap.model, sizeof(snap.model), "csm-1b");
    snprintf(snap.backend, sizeof(snap.backend), "metal");
    snprintf(snap.device_name, sizeof(snap.device_name), "%s", e->device_name);
    snap.loaded = 1;
    snap.mimi_loaded = e->mimi ? 1 : 0;
    snap.smart_turn_loaded = e->st ? 1 : 0;
    snap.weight_bytes = e->weight_bytes;
    snap.resident_bytes = e->resident_bytes;
    snap.mem_mb = (double)e->resident_bytes / (1024.0 * 1024.0);
    snap.ttfa_ms = e->last_ttfa_ms;
    snap.rtf = e->last_rtf;
    snap.completed_speaks = e->completed_speaks;
    snap.aborted_speaks = e->aborted_speaks;
    snprintf(snap.active_lora_id, sizeof(snap.active_lora_id), "%s", e->active_lora_id);
    snprintf(snap.active_lora_path, sizeof(snap.active_lora_path), "%s", e->active_lora_path);
    snap.active_lora_scale = e->lora_scale;
    snap.lora_pairs = e->lora_pairs;
    int cached = 0;
    for (int i = 0; i < e->num_prompts; i++) if (e->prompts[i].kv_ready) cached++;
    snap.cached_prompts = cached;
    int pmask = 0;
    for (int p = 0; p < CSM_PERSONA_COUNT; p++) {
        snap.persona_scales[p] = e->persona_scales[p];
        if (e->persona_layer_mask[p] != 0) pmask |= (1 << p);
    }
    snap.persona_loaded_mask = pmask;
    snap.abliterate_scale = e->abliterate_scale;
    snap.abliterate_loaded = e->abliterate_layer_mask != 0 ? 1 : 0;
    snprintf(snap.steering_bundle_id, sizeof(snap.steering_bundle_id), "%s", e->steering_bundle_id);
    pthread_mutex_lock(&e->info_mu);
    e->info_snap = snap;
    pthread_mutex_unlock(&e->info_mu);
}

/* Non-blocking telemetry read: never waits on GPU generation mutex `e->mu`. */
void csm_engine_get_info(CsmEngine *e, CsmEngineInfo *out) {
    if (!e || !out) return;
    pthread_mutex_lock(&e->info_mu);
    *out = e->info_snap;
    pthread_mutex_unlock(&e->info_mu);
    PmDeviceInfo dev = {0};
    if (pm_memory(&dev) == PM_OK) {
        out->resident_bytes = dev.allocated_bytes;
        out->mem_mb = (double)dev.allocated_bytes / (1024.0 * 1024.0);
    }
}

void csm_engine_request_cancel(CsmEngine *e) {
    if (!e) return;
    atomic_fetch_add_explicit(&e->cancel_epoch, 1u, memory_order_relaxed);
}

/* ---- Select Built-in Voice Prompt ---- */
static CsmPromptCache *select_builtin_prompt(CsmEngine *e, const char *voice, int *speaker_id) {
    if (voice && (strcasecmp(voice, "none") == 0 || strcasecmp(voice, "raw") == 0)) return NULL;
    const char *want = NULL;
    if (voice && voice[0]) {
        for (int i = 0; i < e->num_prompts; i++) {
            if (strcasecmp(e->prompts[i].name, voice) == 0) {
                *speaker_id = e->prompts[i].speaker_id;
                return &e->prompts[i];
            }
        }
        if (strcasecmp(voice, "sarah") == 0 || strcasecmp(voice, "sulafat") == 0 || strcasecmp(voice, "tara") == 0) {
            want = "read_speech_d";
        } else if (strcasecmp(voice, "conversational_b") == 0 || strcasecmp(voice, "leo") == 0 ||
                   strcasecmp(voice, "dan") == 0 || strcasecmp(voice, "zac") == 0 ||
                   strcasecmp(voice, "male") == 0 || strcmp(voice, "1") == 0) {
            want = "conversational_b";
        }
    } else if (*speaker_id == 1) {
        want = "conversational_b";
    }
    if (!want) want = "read_speech_d";
    for (int i = 0; i < e->num_prompts; i++) {
        if (strcmp(e->prompts[i].name, want) == 0) {
            *speaker_id = e->prompts[i].speaker_id;
            return &e->prompts[i];
        }
    }
    if (e->num_prompts > 0) {
        *speaker_id = e->prompts[0].speaker_id;
        return &e->prompts[0];
    }
    return NULL;
}

int csm_engine_warmup_prompt(CsmEngine *e, const char *voice, char *err, size_t errcap) {
    if (!e) return -1;
    pthread_mutex_lock(&e->mu);
    int spk = 0;
    CsmPromptCache *pc = select_builtin_prompt(e, voice ? voice : "conversational_a", &spk);
    int rc = 0;
    if (pc) rc = ensure_prompt_kv(e, pc, err, errcap);
    sync_info_locked(e);
    pthread_mutex_unlock(&e->mu);
    if (rc == 0) {
        /* Warm 2 frames of backbone + depth decoder + Mimi Metal PSOs so Cold req#1 has zero JIT spike */
        CsmSpeakOptions wo = {0};
        wo.voice = voice ? voice : "conversational_a";
        wo.use_default_prompt = 1;
        wo.max_audio_length_ms = 160;
        wo.seed = 1;
        CsmSpeakResult wr = {0};
        if (csm_engine_speak(e, "Hi.", &wo, NULL, NULL, 0, &wr, err, errcap) == 0) {
            csm_speak_result_free(&wr);
        }
        pthread_mutex_lock(&e->mu);
        e->completed_speaks = 0;
        e->aborted_speaks = 0;
        e->last_ttfa_ms = 0.0;
        e->last_rtf = 0.0;
        sync_info_locked(e);
        pthread_mutex_unlock(&e->mu);
    }
    return rc;
}

static inline int check_barge_in(const CsmSpeakOptions *o, const CsmEngine *e, uint64_t start_epoch) {
    if (o->abort_flag && *o->abort_flag != 0) return 1;
    if (atomic_load_explicit(&e->cancel_epoch, memory_order_relaxed) != start_epoch) return 1;
    if (o->should_abort_fn && o->should_abort_fn(o->abort_ctx) != 0) return 1;
    return 0;
}

/* ---- Speak (Full CSM-1B + Streaming Mimi 24 kHz) ---- */

static int admit_persona_scale_f32(float raw, float *out_clamped) {
    int non_fin = (isnan(raw) || isinf(raw)) ? 1 : 0;
    int64_t raw_milli = 0;
    if (!non_fin) {
        double scaled = (double)raw * 1000.0;
        if (scaled > 1e6) scaled = 1e6;
        if (scaled < -1e6) scaled = -1e6;
        raw_milli = (int64_t)llround(scaled);
    }
    int64_t adm = csm_admit_persona_scale_milli(non_fin, raw_milli);
    if (adm <= -100000) return -1;
    *out_clamped = (float)((double)adm / 1000.0);
    return 0;
}

static int admit_abliterate_scale_f32(float raw, float *out_clamped) {
    int non_fin = (isnan(raw) || isinf(raw)) ? 1 : 0;
    int64_t raw_milli = 0;
    if (!non_fin) {
        double scaled = (double)raw * 1000.0;
        if (scaled > 1e6) scaled = 1e6;
        if (scaled < -1e6) scaled = -1e6;
        raw_milli = (int64_t)llround(scaled);
    }
    int64_t adm = csm_admit_abliterate_scale_milli(non_fin, raw_milli);
    if (adm <= -100000) return -1;
    *out_clamped = (float)((double)adm / 1000.0);
    return 0;
}

static void recompose_persona_steering_locked(CsmEngine *e, const float scales[CSM_PERSONA_COUNT], float ab_scale) {
    if (!e || !e->steer_buf) return;
    if (e->legacy_steer_active) return;
    float *base = (float *)pm_contents(e->steer_buf);
    for (int l = 0; l < CSM_B_LAYERS; l++) {
        float *dst = base + (size_t)l * CSM_B_DIM;
        int any = 0;
        if (csm_is_middle_layer(l, CSM_B_LAYERS) == 1) {
            for (int p = 0; p < CSM_PERSONA_COUNT; p++) {
                if (scales[p] != 0.0f && e->persona_vecs && ((e->persona_layer_mask[p] >> l) & 1u)) {
                    const float *src = e->persona_vecs + ((size_t)p * CSM_B_LAYERS + (size_t)l) * CSM_B_DIM;
                    float c = scales[p];
                    if (!any) {
                        for (int d = 0; d < CSM_B_DIM; d++) dst[d] = c * src[d];
                        any = 1;
                    } else {
                        for (int d = 0; d < CSM_B_DIM; d++) dst[d] += c * src[d];
                    }
                }
            }
            if (ab_scale != 0.0f && e->abliterate_vecs && ((e->abliterate_layer_mask >> l) & 1u)) {
                const float *src = e->abliterate_vecs + (size_t)l * CSM_B_DIM;
                float neg = -ab_scale;
                if (!any) {
                    for (int d = 0; d < CSM_B_DIM; d++) dst[d] = neg * src[d];
                    any = 1;
                } else {
                    for (int d = 0; d < CSM_B_DIM; d++) dst[d] += neg * src[d];
                }
            }
        }
        e->steer_scale[l] = any ? 1.0f : 0.0f;
    }
}

int csm_engine_speak(
    CsmEngine *e,
    const char *text,
    const CsmSpeakOptions *opts,
    CsmAudioChunkFn chunk_cb,
    void *chunk_ctx,
    int capture_pcm,
    CsmSpeakResult *out_res,
    char *err,
    size_t errcap
) {
    if (!e || !text || !text[0] || !out_res) { csm_set_err(err, errcap, "missing text or result"); return -1; }
    memset(out_res, 0, sizeof(*out_res));

    CsmSpeakOptions o = {0};
    if (opts) o = *opts;
    else o.use_default_prompt = 1;
    if (o.temperature <= 0.0f) o.temperature = 0.75f;
    if (o.topk <= 0) o.topk = 35;
    if (o.max_audio_length_ms <= 0) o.max_audio_length_ms = 15000;
    int req_chunk_frames = o.stream_chunk_frames;
    int max_chunk_buf = (int)csm_schedule_mimi_chunk(1, req_chunk_frames, 64);
    if (max_chunk_buf < 8) max_chunk_buf = 8;

    float req_persona_scales[CSM_PERSONA_COUNT] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (o.has_persona_scales) {
        for (int p = 0; p < CSM_PERSONA_COUNT; p++) {
            if (admit_persona_scale_f32(o.persona_scales[p], &req_persona_scales[p]) != 0) {
                csm_set_err(err, errcap, "non-finite persona_scales[%d] rejected", p);
                return -1;
            }
        }
    }

    uint64_t rng = o.seed ? o.seed : ((uint64_t)time(NULL) ^ ((uint64_t)(uintptr_t)&o << 13) ^ 0x9e3779b97f4a7c15ULL);
    if (rng == 0) rng = 1;

    pthread_mutex_lock(&e->mu);
    uint64_t start_epoch = atomic_load_explicit(&e->cancel_epoch, memory_order_relaxed);
    double t0 = csm_now_ms();

    int cur_pos = 0;
    int speaker_id = o.speaker_id;

    /* Tokenize target utterance upfront so #authority Segment[] ring eviction reserves exact room */
    int32_t *gen_ids = NULL;
    int gen_tlen = 0;
    if (o.num_segments <= 0 && o.use_default_prompt) {
        CsmPromptCache *pc_peek = select_builtin_prompt(e, o.voice, &speaker_id);
        (void)pc_peek;
    }
    if (csm_tok_encode_segment(e->tok, speaker_id, text, &gen_ids, &gen_tlen) != 0 || gen_tlen <= 0) {
        free(gen_ids);
        pthread_mutex_unlock(&e->mu);
        csm_set_err(err, errcap, "failed to tokenize input text");
        return -1;
    }

    /* 1. Prepare prompt context (either explicit multi-turn Segment[] with bounded ring eviction, or cached built-in voice prompt) */
    if (o.num_segments > 0 && o.segments) {
        const CsmSegment *in_segs = o.segments;
        int n_in = o.num_segments;
        int pre_evicted = 0;
        if (n_in > 64) {
            pre_evicted = n_in - 64;
            in_segs += pre_evicted;
            n_in = 64;
        }

        typedef struct {
            int32_t *tids;
            int tlen;
            const int32_t *codes;
            int32_t *owned_codes;
            int n_af;
            int footprint;
        } PrepSeg;

        PrepSeg prep[64];
        memset(prep, 0, sizeof(prep));
        int64_t fps[64];
        int valid_n = 0;

        for (int s = 0; s < n_in; s++) {
            const CsmSegment *seg = &in_segs[s];
            int32_t *tids = NULL;
            int tlen = 0;
            if (seg->text && seg->text[0]) {
                if (csm_tok_encode_segment(e->tok, seg->speaker_id, seg->text, &tids, &tlen) != 0) {
                    for (int j = 0; j < valid_n; j++) { free(prep[j].tids); free(prep[j].owned_codes); }
                    free(gen_ids);
                    pthread_mutex_unlock(&e->mu);
                    csm_set_err(err, errcap, "segment %d tokenization failed", s);
                    return -1;
                }
            }
            const int32_t *codes = seg->codes;
            int n_af = seg->n_frames;
            int32_t *owned_codes = NULL;
            if (!codes && seg->audio_24k && seg->audio_len > 0) {
                if (csm_mimi_encode(e->mimi, seg->audio_24k, seg->audio_len, &owned_codes, &n_af, err, errcap) != 0) {
                    free(tids);
                    for (int j = 0; j < valid_n; j++) { free(prep[j].tids); free(prep[j].owned_codes); }
                    free(gen_ids);
                    pthread_mutex_unlock(&e->mu);
                    return -1;
                }
                codes = owned_codes;
            }
            int64_t fp = csm_segment_token_footprint(tlen, (codes && n_af > 0) ? n_af : 0);
            if (fp <= 0) {
                free(tids);
                free(owned_codes);
                continue;
            }
            prep[valid_n].tids = tids;
            prep[valid_n].tlen = tlen;
            prep[valid_n].codes = codes;
            prep[valid_n].owned_codes = owned_codes;
            prep[valid_n].n_af = (codes && n_af > 0) ? n_af : 0;
            prep[valid_n].footprint = (int)fp;
            fps[valid_n] = fp;
            valid_n++;
        }

        int64_t reserve = 32;
        if (gen_tlen + reserve > CSM_B_MAXSEQ) reserve = 1;
        coax_v_s64 fp_slice = { fps, (int64_t)valid_n };
        int64_t keep_start = csm_evict_segment_ring(fp_slice, (int64_t)gen_tlen, reserve);
        if (keep_start < 0) {
            for (int j = 0; j < valid_n; j++) { free(prep[j].tids); free(prep[j].owned_codes); }
            free(gen_ids);
            pthread_mutex_unlock(&e->mu);
            csm_set_err(err, errcap, "target prompt exceeds CSM-1B 2048 context");
            return -1;
        }
        out_res->evicted_segments = pre_evicted + (int)keep_start;
        for (int j = 0; j < (int)keep_start; j++) {
            free(prep[j].tids);
            free(prep[j].owned_codes);
        }

        for (int s = (int)keep_start; s < valid_n; s++) {
            if (check_barge_in(&o, e, start_epoch)) {
                for (int j = s; j < valid_n; j++) { free(prep[j].tids); free(prep[j].owned_codes); }
                free(gen_ids);
                e->aborted_speaks++;
                sync_info_locked(e);
                pthread_mutex_unlock(&e->mu);
                out_res->aborted = 1;
                return -1;
            }
            int seg_toks = prep[s].footprint;
            float *embs = (float *)malloc((size_t)seg_toks * CSM_B_DIM * sizeof(float));
            for (int i = 0; i < prep[s].tlen; i++) fill_text_embed(e, prep[s].tids[i], embs + (size_t)i * CSM_B_DIM);
            if (prep[s].codes && prep[s].n_af > 0) {
                for (int f = 0; f < prep[s].n_af; f++) {
                    fill_audio_frame_embed(e, prep[s].codes + f * 32, embs + (size_t)(prep[s].tlen + f) * CSM_B_DIM);
                }
                int32_t eos_c[32] = {0};
                fill_audio_frame_embed(e, eos_c, embs + (size_t)(prep[s].tlen + prep[s].n_af) * CSM_B_DIM);
            }
            int rc = prefill_embeddings(e, embs, seg_toks, &cur_pos, 0, err, errcap);
            free(embs);
            free(prep[s].tids);
            free(prep[s].owned_codes);
            if (rc != 0) {
                for (int j = s + 1; j < valid_n; j++) { free(prep[j].tids); free(prep[j].owned_codes); }
                free(gen_ids);
                pthread_mutex_unlock(&e->mu);
                return -1;
            }
        }
    } else if (o.use_default_prompt) {
        CsmPromptCache *pc = select_builtin_prompt(e, o.voice, &speaker_id);
        if (pc) {
            int was_cold = !pc->kv_ready;
            if (ensure_prompt_kv(e, pc, err, errcap) != 0) {
                free(gen_ids);
                pthread_mutex_unlock(&e->mu);
                return -1;
            }
            if (was_cold) sync_info_locked(e);
            size_t kv_bytes = (size_t)pc->kv_len * CSM_B_KVDIM * sizeof(float);
            for (int l = 0; l < CSM_B_LAYERS; l++) {
                memcpy(pm_contents(e->b_kc[l]), pc->k_snap[l], kv_bytes);
                memcpy(pm_contents(e->b_vc[l]), pc->v_snap[l], kv_bytes);
            }
            cur_pos = pc->kv_len;
        }
    }

    /* 2. Prefill target text into backbone */
    int max_frames = (int)csm_plan_max_frames(cur_pos + gen_tlen, o.max_audio_length_ms);
    if (max_frames <= 0) {
        free(gen_ids);
        pthread_mutex_unlock(&e->mu);
        csm_set_err(err, errcap, "prompt too long for CSM-1B 2048 context");
        return -1;
    }

    float *gen_embs = (float *)malloc((size_t)gen_tlen * CSM_B_DIM * sizeof(float));
    for (int i = 0; i < gen_tlen; i++) fill_text_embed(e, gen_ids[i], gen_embs + (size_t)i * CSM_B_DIM);
    free(gen_ids);

    if (o.has_persona_scales) {
        recompose_persona_steering_locked(e, req_persona_scales, e->abliterate_scale);
    }

    if (prefill_embeddings(e, gen_embs, gen_tlen, &cur_pos, 1, err, errcap) != 0) {
        if (o.has_persona_scales) recompose_persona_steering_locked(e, e->persona_scales, e->abliterate_scale);
        free(gen_embs);
        pthread_mutex_unlock(&e->mu);
        return -1;
    }
    free(gen_embs);
    double t_prefill = csm_now_ms();
    out_res->prefill_ms = t_prefill - t0;

    /* 3. Autoregressive frame generation + streaming Mimi 24 kHz decode */
    csm_mimi_stream_reset(e->mimi);
    int32_t *all_codes = (int32_t *)malloc((size_t)max_frames * 32u * sizeof(int32_t));
    float *pcm_cap = capture_pcm ? (float *)malloc((size_t)max_frames * 1920u * sizeof(float)) : NULL;
    float *chunk_pcm = (float *)malloc((size_t)max_chunk_buf * 1920u * sizeof(float));
    if (!all_codes || (capture_pcm && !pcm_cap) || !chunk_pcm) {
        if (o.has_persona_scales) recompose_persona_steering_locked(e, e->persona_scales, e->abliterate_scale);
        free(all_codes); free(pcm_cap); free(chunk_pcm);
        pthread_mutex_unlock(&e->mu);
        csm_set_err(err, errcap, "OOM allocating generation buffers");
        return -1;
    }

    int n_gen = 0;
    int decoded_frames = 0;
    int first_chunk_emitted = 0;
    double mimi_ms = 0.0;
    int hit_eos = 0;
    int aborted = 0;
    int barge_in_cancelled = 0;
    float *d_in_ptr = (float *)pm_contents(e->d_in_2048);

    for (int f = 0; f < max_frames; f++) {
        if (check_barge_in(&o, e, start_epoch)) { aborted = 1; barge_in_cancelled = 1; break; }
        if (f > 0) {
            /* Feed previous audio frame sum embedding into backbone at `cur_pos` */
            fill_audio_frame_embed(e, all_codes + (f - 1) * 32, (float *)pm_contents(e->b_x));
            if (run_backbone_chunk_ex(e, 1, cur_pos, 1, &o, start_epoch, &barge_in_cancelled, NULL, err, errcap) != 0) { aborted = 1; break; }
            cur_pos++;
            if (check_barge_in(&o, e, start_epoch)) { aborted = 1; barge_in_cancelled = 1; break; }
        }

        /* Sample codebook 0 from backbone logits */
        const float *cb0_lg = (const float *)pm_contents(e->b_cb0_logits);
        int32_t frame[32];
        frame[0] = sample_topk_f32(cb0_lg, CSM_AVOCAB, o.topk, o.temperature, &rng);

        /* Depth decoder: pos 0 = last_h, pos 1 = embed_audio(0, c0) -> predicts c1 */
        float dec_temp = o.temperature * 0.8f;
        int dec_topk = o.topk < 30 ? o.topk : 30;
        memcpy(d_in_ptr, pm_contents(e->b_last_h), CSM_B_DIM * sizeof(float));
        int64_t idx0 = csm_audio_embed_index(0, frame[0]);
        memcpy(d_in_ptr + CSM_B_DIM, e->audio_emb_f32 + (size_t)idx0 * CSM_B_DIM, CSM_B_DIM * sizeof(float));
        if (run_decoder_step(e, 2, 0, 0, err, errcap) != 0) { aborted = 1; break; }
        frame[1] = sample_topk_f32((const float *)pm_contents(e->d_logits), CSM_AVOCAB, dec_topk, dec_temp, &rng);

        /* Codebooks 2..31 with <2 ms sub-frame barge-in poll */
        for (int cb = 2; cb < 32; cb++) {
            if ((cb & 1) == 0 && check_barge_in(&o, e, start_epoch)) { aborted = 1; barge_in_cancelled = 1; break; }
            int64_t idx = csm_audio_embed_index(cb - 1, frame[cb - 1]);
            memcpy(d_in_ptr, e->audio_emb_f32 + (size_t)idx * CSM_B_DIM, CSM_B_DIM * sizeof(float));
            if (run_decoder_step(e, 1, cb, cb - 1, err, errcap) != 0) { aborted = 1; break; }
            frame[cb] = sample_topk_f32((const float *)pm_contents(e->d_logits), CSM_AVOCAB, dec_topk, dec_temp, &rng);
        }
        if (aborted) break;

        /* Check Sesame CSM EOS frame: all 32 codebooks == 0 */
        int all_zero = 1;
        for (int cb = 0; cb < 32; cb++) {
            if (frame[cb] != 0) { all_zero = 0; break; }
        }
        if (all_zero) {
            hit_eos = 1;
            break;
        }
        memcpy(all_codes + n_gen * 32, frame, 32 * sizeof(int32_t));
        n_gen++;

        /* Streaming Mimi decode scheduled by #authority csm_schedule_mimi_chunk */
        int target_chunk = (int)csm_schedule_mimi_chunk(
            first_chunk_emitted ? 1 : 0,
            req_chunk_frames,
            max_frames - decoded_frames
        );
        if (target_chunk > 0 && n_gen - decoded_frames >= target_chunk) {
            int cnt = n_gen - decoded_frames;
            double tm0 = csm_now_ms();
            if (csm_mimi_stream_decode_step(e->mimi, all_codes + decoded_frames * 32, cnt, chunk_pcm, err, errcap) != 0) {
                aborted = 1;
                break;
            }
            mimi_ms += (csm_now_ms() - tm0);
            if (!first_chunk_emitted) {
                out_res->ttfa_ms = csm_now_ms() - t0;
                first_chunk_emitted = 1;
            }
            if (pcm_cap) {
                memcpy(pcm_cap + (size_t)decoded_frames * 1920u, chunk_pcm, (size_t)cnt * 1920u * sizeof(float));
            }
            if (chunk_cb) {
                if (chunk_cb(chunk_pcm, (size_t)cnt * 1920u, decoded_frames, chunk_ctx) != 0) {
                    aborted = 1;
                    barge_in_cancelled = 1;
                    break;
                }
            }
            decoded_frames += cnt;
        }
    }

    /* Flush remaining decoded frames */
    if (!aborted && n_gen > decoded_frames) {
        int cnt = n_gen - decoded_frames;
        double tm0 = csm_now_ms();
        if (csm_mimi_stream_decode_step(e->mimi, all_codes + decoded_frames * 32, cnt, chunk_pcm, err, errcap) == 0) {
            mimi_ms += (csm_now_ms() - tm0);
            if (!first_chunk_emitted) {
                out_res->ttfa_ms = csm_now_ms() - t0;
                first_chunk_emitted = 1;
            }
            if (pcm_cap) {
                memcpy(pcm_cap + (size_t)decoded_frames * 1920u, chunk_pcm, (size_t)cnt * 1920u * sizeof(float));
            }
            if (chunk_cb) {
                chunk_cb(chunk_pcm, (size_t)cnt * 1920u, decoded_frames, chunk_ctx);
            }
            decoded_frames += cnt;
        }
    }

    if (o.has_persona_scales) {
        recompose_persona_steering_locked(e, e->persona_scales, e->abliterate_scale);
    }

    double t_end = csm_now_ms();
    free(all_codes);
    free(chunk_pcm);

    out_res->aborted = barge_in_cancelled;
    if (aborted && decoded_frames == 0) {
        if (barge_in_cancelled) e->aborted_speaks++;
        sync_info_locked(e);
        pthread_mutex_unlock(&e->mu);
        free(pcm_cap);
        return -1;
    }

    out_res->pcm_24k = pcm_cap;
    out_res->sample_count = (size_t)decoded_frames * 1920u;
    out_res->num_frames = decoded_frames;
    out_res->mimi_ms = mimi_ms;
    out_res->total_ms = t_end - t0;
    out_res->decode_ms = out_res->total_ms - out_res->prefill_ms - mimi_ms;
    if (out_res->decode_ms < 0.0) out_res->decode_ms = 0.0;
    double audio_ms = (double)decoded_frames * 80.0;
    out_res->rtf = (audio_ms > 0.0) ? (out_res->total_ms / audio_ms) : 0.0;
    out_res->hit_eos = hit_eos;

    if (barge_in_cancelled) {
        e->aborted_speaks++;
    } else {
        e->completed_speaks++;
        e->last_ttfa_ms = out_res->ttfa_ms;
        e->last_rtf = out_res->rtf;
    }
    sync_info_locked(e);
    pthread_mutex_unlock(&e->mu);
    return 0;
}

void csm_speak_result_free(CsmSpeakResult *res) {
    if (!res) return;
    free(res->pcm_24k);
    memset(res, 0, sizeof(*res));
}

int csm_engine_mimi_encode(
    CsmEngine *e,
    const float *pcm_24k,
    size_t sample_count,
    int32_t **out_codes,
    int *out_frames,
    char *err,
    size_t errcap
) {
    pthread_mutex_lock(&e->mu);
    int rc = csm_mimi_encode(e->mimi, pcm_24k, sample_count, out_codes, out_frames, err, errcap);
    pthread_mutex_unlock(&e->mu);
    return rc;
}

int csm_engine_mimi_decode(
    CsmEngine *e,
    const int32_t *codes,
    int n_frames,
    float **out_pcm_24k,
    size_t *out_samples,
    char *err,
    size_t errcap
) {
    if (!e || !codes || n_frames <= 0 || !out_pcm_24k || !out_samples) return -1;
    float *pcm = (float *)malloc((size_t)n_frames * 1920u * sizeof(float));
    if (!pcm) return -1;
    pthread_mutex_lock(&e->mu);
    csm_mimi_stream_reset(e->mimi);
    int rc = csm_mimi_stream_decode_step(e->mimi, codes, n_frames, pcm, err, errcap);
    pthread_mutex_unlock(&e->mu);
    if (rc != 0) { free(pcm); return -1; }
    *out_pcm_24k = pcm;
    *out_samples = (size_t)n_frames * 1920u;
    return 0;
}

/* ---- Attention-Only (Q/K/V/O) LoRA Hot-Swap (SafeTensors & GGUF v3) ---- */

static float sanitize_lora_scale(float scale) {
    int non_fin = (isnan(scale) || isinf(scale)) ? 1 : 0;
    int64_t raw_milli = non_fin ? 0 : (int64_t)llround((double)scale * 1000.0);
    int64_t clamped = csm_clamp_lora_scale_milli(non_fin, raw_milli);
    if (non_fin || clamped <= 0 || scale <= 0.0f) return 0.0f;
    if (clamped >= 2000 || scale >= 2.0f) return 2.0f;
    return scale;
}

static int parse_lora_name(const char *name, int *is_dec, int *layer, int *kind, int *is_b) {
    *is_dec = 0; *layer = -1; *kind = -1; *is_b = -1;
    if (strstr(name, "lora_A") || strstr(name, "lora_a")) *is_b = 0;
    else if (strstr(name, "lora_B") || strstr(name, "lora_b")) *is_b = 1;
    else return -1;

    const char *p = strstr(name, "decoder.layers.");
    if (p) { *is_dec = 1; p += 15; }
    else if ((p = strstr(name, "backbone.layers.")) != NULL) { *is_dec = 0; p += 16; }
    else if ((p = strstr(name, "blk.")) != NULL) { *is_dec = 0; p += 4; }
    else if ((p = strstr(name, "layers.")) != NULL) { *is_dec = 0; p += 7; }
    else return -1;

    if (!isdigit((unsigned char)*p)) return -1;
    *layer = (int)strtol(p, NULL, 10);

    if (strstr(name, "q_proj") || strstr(name, "attn_q")) *kind = 0;
    else if (strstr(name, "k_proj") || strstr(name, "attn_k")) *kind = 1;
    else if (strstr(name, "v_proj") || strstr(name, "attn_v")) *kind = 2;
    else if (strstr(name, "o_proj") || strstr(name, "attn_output") || strstr(name, "attn_o")) *kind = 3;
    else return -1;

    return 0;
}

static float read_adapter_alpha_from_dir(const char *lora_path) {
    char cfg[1024];
    snprintf(cfg, sizeof(cfg), "%s", lora_path);
    char *sl = strrchr(cfg, '/');
    if (!sl) return -1.0f;
    snprintf(sl + 1, sizeof(cfg) - (size_t)(sl + 1 - cfg), "adapter_config.json");
    FILE *fp = fopen(cfg, "rb");
    if (!fp) return -1.0f;
    char buf[4096];
    size_t n = fread(buf, 1, sizeof(buf) - 1, fp);
    fclose(fp);
    buf[n] = '\0';
    const char *p = strstr(buf, "\"lora_alpha\"");
    if (!p) return -1.0f;
    p = strchr(p, ':');
    if (!p) return -1.0f;
    return (float)strtod(p + 1, NULL);
}

/* Minimal GGUF v3 LoRA reader (for attention-only F32/F16/BF16 lora_a/lora_b tensors) */
typedef struct {
    char name[192];
    int64_t dims[2];
    uint32_t ggml_type;
    uint64_t offset;
} GgufLoRaT;

static int load_lora_gguf(CsmEngine *e, const char *path, const char *id, float scale, char *err, size_t errcap) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { csm_set_err(err, errcap, "open gguf lora %s: %s", path, strerror(errno)); return -1; }
    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size < 32) { close(fd); return -1; }
    size_t fsz = (size_t)sb.st_size;
    uint8_t *map = (uint8_t *)mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { close(fd); return -1; }
    if (memcmp(map, "GGUF", 4) != 0) { munmap(map, fsz); close(fd); csm_set_err(err, errcap, "not a GGUF file"); return -1; }

    size_t pos = 8; /* skip magic + version */
    uint64_t n_tensors = 0, n_kv = 0;
    memcpy(&n_tensors, map + pos, 8); pos += 8;
    memcpy(&n_kv, map + pos, 8); pos += 8;
    float gguf_alpha = -1.0f;
    uint32_t alignment = 32;

    for (uint64_t i = 0; i < n_kv && pos + 12 <= fsz; i++) {
        uint64_t klen = 0; memcpy(&klen, map + pos, 8); pos += 8;
        if (pos + klen + 4 > fsz) break;
        const char *ks = (const char *)(map + pos); pos += (size_t)klen;
        uint32_t vt = 0; memcpy(&vt, map + pos, 4); pos += 4;
        if (vt == 8) { /* string */
            uint64_t sl = 0; memcpy(&sl, map + pos, 8); pos += 8 + (size_t)sl;
        } else if (vt == 6) { /* f32 */
            float fv = 0.0f; memcpy(&fv, map + pos, 4); pos += 4;
            if (klen == 18 && memcmp(ks, "adapter.lora.alpha", 18) == 0) gguf_alpha = fv;
        } else if (vt == 4 || vt == 5) { /* u32/i32 */
            uint32_t uv = 0; memcpy(&uv, map + pos, 4); pos += 4;
            if (klen == 17 && memcmp(ks, "general.alignment", 17) == 0 && uv > 0) alignment = uv;
        } else if (vt == 0 || vt == 1 || vt == 7) { pos += 1; }
        else if (vt == 2 || vt == 3) { pos += 2; }
        else if (vt == 10 || vt == 11 || vt == 12) { pos += 8; }
        else if (vt == 9) { /* array */
            uint32_t at = 0; uint64_t alen = 0;
            memcpy(&at, map + pos, 4); pos += 4;
            memcpy(&alen, map + pos, 8); pos += 8;
            for (uint64_t j = 0; j < alen && pos < fsz; j++) {
                if (at == 8) { uint64_t sl = 0; memcpy(&sl, map + pos, 8); pos += 8 + (size_t)sl; }
                else if (at == 0 || at == 1 || at == 7) pos += 1;
                else if (at == 2 || at == 3) pos += 2;
                else if (at == 4 || at == 5 || at == 6) pos += 4;
                else pos += 8;
            }
        }
    }

    GgufLoRaT *ts = (GgufLoRaT *)calloc((size_t)n_tensors, sizeof(GgufLoRaT));
    for (uint64_t i = 0; i < n_tensors && pos + 16 <= fsz; i++) {
        uint64_t nl = 0; memcpy(&nl, map + pos, 8); pos += 8;
        size_t cp = nl < sizeof(ts[i].name) - 1 ? (size_t)nl : sizeof(ts[i].name) - 1;
        memcpy(ts[i].name, map + pos, cp); ts[i].name[cp] = '\0'; pos += (size_t)nl;
        uint32_t nd = 0; memcpy(&nd, map + pos, 4); pos += 4;
        ts[i].dims[0] = ts[i].dims[1] = 1;
        for (uint32_t d = 0; d < nd; d++) {
            uint64_t dm = 0; memcpy(&dm, map + pos, 8); pos += 8;
            if (d < 2) ts[i].dims[d] = (int64_t)dm;
        }
        memcpy(&ts[i].ggml_type, map + pos, 4); pos += 4;
        memcpy(&ts[i].offset, map + pos, 8); pos += 8;
    }
    size_t data_base = (pos + alignment - 1) & ~((size_t)alignment - 1);

    /* Pair A and B tensors */
    typedef struct { int has_a, has_b; int ia, ib; } PairIdx;
    PairIdx b_p[CSM_B_LAYERS][4]; memset(b_p, 0, sizeof(b_p));
    PairIdx d_p[CSM_D_LAYERS][4]; memset(d_p, 0, sizeof(d_p));
    for (uint64_t i = 0; i < n_tensors; i++) {
        int is_d = 0, ly = -1, kd = -1, is_b = -1;
        if (parse_lora_name(ts[i].name, &is_d, &ly, &kd, &is_b) != 0) continue;
        PairIdx *slot = (is_d == 0 && ly >= 0 && ly < CSM_B_LAYERS) ? &b_p[ly][kd] :
                        (is_d == 1 && ly >= 0 && ly < CSM_D_LAYERS) ? &d_p[ly][kd] : NULL;
        if (!slot) continue;
        if (is_b == 0) { slot->has_a = 1; slot->ia = (int)i; }
        else { slot->has_b = 1; slot->ib = (int)i; }
    }

    size_t total_bytes = 0;
    int pairs = 0;
    for (int d = 0; d < 2; d++) {
        int nl = d == 0 ? CSM_B_LAYERS : CSM_D_LAYERS;
        for (int l = 0; l < nl; l++) {
            for (int kd = 0; kd < 4; kd++) {
                PairIdx *p = d == 0 ? &b_p[l][kd] : &d_p[l][kd];
                if (!p->has_a || !p->has_b) continue;
                /* GGUF ne[0]=cols, ne[1]=rows: A is [in_dim, rank], B is [rank, out_dim] */
                int in_d = (int)ts[p->ia].dims[0], rk = (int)ts[p->ia].dims[1];
                int out_d = (int)ts[p->ib].dims[1];
                if (csm_admit_lora_target(d, l, kd, rk, in_d, out_d) != COAX_CsmStatus_ok) continue;
                total_bytes += (((size_t)rk * in_d * 4u + 255u) & ~255u) + (((size_t)out_d * rk * 4u + 255u) & ~255u);
                pairs++;
            }
        }
    }
    if (pairs == 0) {
        free(ts); munmap(map, fsz); close(fd);
        csm_set_err(err, errcap, "no compatible CSM-1B Q/K/V/O LoRA pairs found in GGUF");
        return -1;
    }

    PmBuffer wbuf = NULL;
    if (pm_alloc(total_bytes, &wbuf) != PM_OK) { free(ts); munmap(map, fsz); close(fd); return -1; }
    uint8_t *dst_base = (uint8_t *)pm_contents(wbuf);
    size_t cur = 0;

    CsmLoraSlot nb[CSM_B_LAYERS][4]; memset(nb, 0, sizeof(nb));
    CsmLoraSlot nd[CSM_D_LAYERS][4]; memset(nd, 0, sizeof(nd));
    for (int d = 0; d < 2; d++) {
        int nl = d == 0 ? CSM_B_LAYERS : CSM_D_LAYERS;
        for (int l = 0; l < nl; l++) {
            for (int kd = 0; kd < 4; kd++) {
                PairIdx *p = d == 0 ? &b_p[l][kd] : &d_p[l][kd];
                if (!p->has_a || !p->has_b) continue;
                int in_d = (int)ts[p->ia].dims[0], rk = (int)ts[p->ia].dims[1];
                int out_d = (int)ts[p->ib].dims[1];
                if (csm_admit_lora_target(d, l, kd, rk, in_d, out_d) != COAX_CsmStatus_ok) continue;
                CsmLoraSlot *sl = d == 0 ? &nb[l][kd] : &nd[l][kd];
                sl->active = 1; sl->rank = rk; sl->in_dim = in_d; sl->out_dim = out_d;
                sl->alpha_scale = (gguf_alpha > 0.0f) ? (gguf_alpha / (float)rk) : 1.0f;

                /* Upload A [rk, in_d] */
                size_t ae = (size_t)rk * in_d;
                sl->a_off = cur;
                float *da = (float *)(dst_base + cur);
                const uint8_t *sa = map + data_base + ts[p->ia].offset;
                if (ts[p->ia].ggml_type == 0) memcpy(da, sa, ae * 4u);
                else if (ts[p->ia].ggml_type == 1) for (size_t i = 0; i < ae; i++) { uint16_t hv; memcpy(&hv, sa + i * 2u, 2u); da[i] = csm_f16_to_f32(hv); }
                else if (ts[p->ia].ggml_type == 30) for (size_t i = 0; i < ae; i++) { uint16_t hv; memcpy(&hv, sa + i * 2u, 2u); da[i] = csm_bf16_to_f32(hv); }
                cur = (cur + ae * 4u + 255u) & ~255u;

                /* Upload B [out_d, rk] */
                size_t be = (size_t)out_d * rk;
                sl->b_off = cur;
                float *db = (float *)(dst_base + cur);
                const uint8_t *sb_ptr = map + data_base + ts[p->ib].offset;
                if (ts[p->ib].ggml_type == 0) memcpy(db, sb_ptr, be * 4u);
                else if (ts[p->ib].ggml_type == 1) for (size_t i = 0; i < be; i++) { uint16_t hv; memcpy(&hv, sb_ptr + i * 2u, 2u); db[i] = csm_f16_to_f32(hv); }
                else if (ts[p->ib].ggml_type == 30) for (size_t i = 0; i < be; i++) { uint16_t hv; memcpy(&hv, sb_ptr + i * 2u, 2u); db[i] = csm_bf16_to_f32(hv); }
                cur = (cur + be * 4u + 255u) & ~255u;
            }
        }
    }
    free(ts); munmap(map, fsz); close(fd);

    if (e->lora_w_buf) pm_free(e->lora_w_buf);
    e->lora_w_buf = wbuf;
    memcpy(e->b_lora, nb, sizeof(nb));
    memcpy(e->d_lora, nd, sizeof(nd));
    e->lora_pairs = pairs;
    e->lora_scale = sanitize_lora_scale(scale);
    snprintf(e->active_lora_path, sizeof(e->active_lora_path), "%s", path);
    snprintf(e->active_lora_id, sizeof(e->active_lora_id), "%s", (id && id[0]) ? id : path);
    invalidate_prompt_kv_caches(e);
    sync_info_locked(e);
    return 0;
}

int csm_engine_lora_load(
    CsmEngine *e,
    const char *path,
    const char *id,
    float scale,
    char *err,
    size_t errcap
) {
    if (!e || !path || !path[0]) { csm_set_err(err, errcap, "missing LoRA path"); return -1; }
    pthread_mutex_lock(&e->mu);

    size_t plen = strlen(path);
    if (plen > 5 && strcmp(path + plen - 5, ".gguf") == 0) {
        int rc = load_lora_gguf(e, path, id, scale, err, errcap);
        pthread_mutex_unlock(&e->mu);
        return rc;
    }

    /* SafeTensors PEFT LoRA loader */
    CsmStFile sf;
    if (csm_st_open(&sf, path, err, errcap) != 0) {
        pthread_mutex_unlock(&e->mu);
        return -1;
    }
    float alpha = read_adapter_alpha_from_dir(path);

    typedef struct { const CsmStTensor *a, *b; } StPair;
    StPair bp[CSM_B_LAYERS][4]; memset(bp, 0, sizeof(bp));
    StPair dp[CSM_D_LAYERS][4]; memset(dp, 0, sizeof(dp));
    for (int i = 0; i < sf.count; i++) {
        int is_d = 0, ly = -1, kd = -1, is_b = -1;
        if (parse_lora_name(sf.tensors[i].name, &is_d, &ly, &kd, &is_b) != 0) continue;
        StPair *sl = (is_d == 0 && ly >= 0 && ly < CSM_B_LAYERS) ? &bp[ly][kd] :
                     (is_d == 1 && ly >= 0 && ly < CSM_D_LAYERS) ? &dp[ly][kd] : NULL;
        if (!sl) continue;
        if (is_b == 0) sl->a = &sf.tensors[i]; else sl->b = &sf.tensors[i];
    }

    size_t total_bytes = 0;
    int pairs = 0;
    for (int d = 0; d < 2; d++) {
        int nl = d == 0 ? CSM_B_LAYERS : CSM_D_LAYERS;
        for (int l = 0; l < nl; l++) {
            for (int kd = 0; kd < 4; kd++) {
                StPair *p = d == 0 ? &bp[l][kd] : &dp[l][kd];
                if (!p->a || !p->b || p->a->ndim != 2 || p->b->ndim != 2) continue;
                int rk = (int)p->a->shape[0], in_d = (int)p->a->shape[1];
                int out_d = (int)p->b->shape[0];
                if ((int)p->b->shape[1] != rk) continue;
                if (csm_admit_lora_target(d, l, kd, rk, in_d, out_d) != COAX_CsmStatus_ok) continue;
                total_bytes += (((size_t)rk * in_d * 4u + 255u) & ~255u) + (((size_t)out_d * rk * 4u + 255u) & ~255u);
                pairs++;
            }
        }
    }
    if (pairs == 0) {
        csm_st_close(&sf);
        pthread_mutex_unlock(&e->mu);
        csm_set_err(err, errcap, "no compatible CSM-1B Q/K/V/O LoRA pairs found in safetensors");
        return -1;
    }

    PmBuffer wbuf = NULL;
    if (pm_alloc(total_bytes, &wbuf) != PM_OK) {
        csm_st_close(&sf);
        pthread_mutex_unlock(&e->mu);
        csm_set_err(err, errcap, "Metal alloc failed for LoRA");
        return -1;
    }
    uint8_t *dst_base = (uint8_t *)pm_contents(wbuf);
    size_t cur = 0;
    CsmLoraSlot nb[CSM_B_LAYERS][4]; memset(nb, 0, sizeof(nb));
    CsmLoraSlot nd[CSM_D_LAYERS][4]; memset(nd, 0, sizeof(nd));

    for (int d = 0; d < 2; d++) {
        int nl = d == 0 ? CSM_B_LAYERS : CSM_D_LAYERS;
        for (int l = 0; l < nl; l++) {
            for (int kd = 0; kd < 4; kd++) {
                StPair *p = d == 0 ? &bp[l][kd] : &dp[l][kd];
                if (!p->a || !p->b || p->a->ndim != 2 || p->b->ndim != 2) continue;
                int rk = (int)p->a->shape[0], in_d = (int)p->a->shape[1], out_d = (int)p->b->shape[0];
                if ((int)p->b->shape[1] != rk) continue;
                if (csm_admit_lora_target(d, l, kd, rk, in_d, out_d) != COAX_CsmStatus_ok) continue;
                CsmLoraSlot *sl = d == 0 ? &nb[l][kd] : &nd[l][kd];
                sl->active = 1; sl->rank = rk; sl->in_dim = in_d; sl->out_dim = out_d;
                sl->alpha_scale = (alpha > 0.0f) ? (alpha / (float)rk) : 1.0f;

                size_t ae = (size_t)rk * in_d;
                sl->a_off = cur;
                csm_st_read_f32(&sf, p->a, (float *)(dst_base + cur), ae);
                cur = (cur + ae * 4u + 255u) & ~255u;

                size_t be = (size_t)out_d * rk;
                sl->b_off = cur;
                csm_st_read_f32(&sf, p->b, (float *)(dst_base + cur), be);
                cur = (cur + be * 4u + 255u) & ~255u;
            }
        }
    }
    csm_st_close(&sf);

    if (e->lora_w_buf) pm_free(e->lora_w_buf);
    e->lora_w_buf = wbuf;
    memcpy(e->b_lora, nb, sizeof(nb));
    memcpy(e->d_lora, nd, sizeof(nd));
    e->lora_pairs = pairs;
    e->lora_scale = sanitize_lora_scale(scale);
    snprintf(e->active_lora_path, sizeof(e->active_lora_path), "%s", path);
    snprintf(e->active_lora_id, sizeof(e->active_lora_id), "%s", (id && id[0]) ? id : path);
    invalidate_prompt_kv_caches(e);
    sync_info_locked(e);
    pthread_mutex_unlock(&e->mu);
    return 0;
}

int csm_engine_lora_set_scale(CsmEngine *e, float scale, char *err, size_t errcap) {
    if (!e) return -1;
    pthread_mutex_lock(&e->mu);
    int non_fin = (isnan(scale) || isinf(scale)) ? 1 : 0;
    int64_t raw_milli = non_fin ? 0 : (int64_t)llround((double)scale * 1000.0);
    if (csm_admit_lora_hotswap(e->lora_pairs > 0 ? 1 : 0, 1, 0, raw_milli) < 0) {
        pthread_mutex_unlock(&e->mu);
        csm_set_err(err, errcap, "no active LoRA adapter loaded");
        return -1;
    }
    e->lora_scale = sanitize_lora_scale(scale);
    invalidate_prompt_kv_caches(e);
    sync_info_locked(e);
    pthread_mutex_unlock(&e->mu);
    return 0;
}

void csm_engine_lora_unload(CsmEngine *e) {
    if (!e) return;
    pthread_mutex_lock(&e->mu);
    if (e->lora_w_buf) { pm_free(e->lora_w_buf); e->lora_w_buf = NULL; }
    memset(e->b_lora, 0, sizeof(e->b_lora));
    memset(e->d_lora, 0, sizeof(e->d_lora));
    e->lora_pairs = 0;
    e->lora_scale = 0.0f;
    e->active_lora_id[0] = '\0';
    e->active_lora_path[0] = '\0';
    invalidate_prompt_kv_caches(e);
    sync_info_locked(e);
    pthread_mutex_unlock(&e->mu);
}

int csm_engine_set_steering(CsmEngine *e, int layer_idx, const float *vec_2048, float scale, char *err, size_t errcap) {
    if (!e || layer_idx < 0 || layer_idx >= CSM_B_LAYERS || !vec_2048) {
        csm_set_err(err, errcap, "invalid steering layer or vector");
        return -1;
    }
    if (isnan(scale) || isinf(scale)) {
        csm_set_err(err, errcap, "non-finite steering scale rejected");
        return -1;
    }
    pthread_mutex_lock(&e->mu);
    float *dst = (float *)pm_contents(e->steer_buf) + (size_t)layer_idx * CSM_B_DIM;
    memcpy(dst, vec_2048, CSM_B_DIM * sizeof(float));
    e->steer_scale[layer_idx] = scale;
    e->legacy_steer_active = 1;
    invalidate_prompt_kv_caches(e);
    pthread_mutex_unlock(&e->mu);
    return 0;
}

void csm_engine_clear_steering(CsmEngine *e) {
    if (!e) return;
    pthread_mutex_lock(&e->mu);
    memset(e->steer_scale, 0, sizeof(e->steer_scale));
    e->legacy_steer_active = 0;
    invalidate_prompt_kv_caches(e);
    pthread_mutex_unlock(&e->mu);
}

int csm_engine_set_persona_vector(
    CsmEngine *e,
    int persona_idx,
    int layer_idx,
    const float *vec_2048,
    char *err,
    size_t errcap
) {
    if (!e || persona_idx < 0 || persona_idx >= CSM_PERSONA_COUNT || layer_idx < 0 || layer_idx >= CSM_B_LAYERS || !vec_2048) {
        csm_set_err(err, errcap, "invalid persona_idx, layer_idx, or vector");
        return -1;
    }
    for (int d = 0; d < CSM_B_DIM; d++) {
        if (isnan(vec_2048[d]) || isinf(vec_2048[d])) {
            csm_set_err(err, errcap, "non-finite element in persona vector");
            return -1;
        }
    }
    pthread_mutex_lock(&e->mu);
    if (!e->persona_vecs) {
        e->persona_vecs = (float *)calloc((size_t)CSM_PERSONA_COUNT * CSM_B_LAYERS * CSM_B_DIM, sizeof(float));
        if (!e->persona_vecs) {
            pthread_mutex_unlock(&e->mu);
            csm_set_err(err, errcap, "OOM allocating persona vector table");
            return -1;
        }
    }
    float *dst = e->persona_vecs + ((size_t)persona_idx * CSM_B_LAYERS + (size_t)layer_idx) * CSM_B_DIM;
    memcpy(dst, vec_2048, CSM_B_DIM * sizeof(float));
    e->persona_layer_mask[persona_idx] |= (1u << layer_idx);
    e->legacy_steer_active = 0;
    recompose_persona_steering_locked(e, e->persona_scales, e->abliterate_scale);
    sync_info_locked(e);
    pthread_mutex_unlock(&e->mu);
    return 0;
}

int csm_engine_set_persona_scales(
    CsmEngine *e,
    const float scales[CSM_PERSONA_COUNT],
    char *err,
    size_t errcap
) {
    if (!e || !scales) {
        csm_set_err(err, errcap, "missing engine or persona scales");
        return -1;
    }
    float clamped[CSM_PERSONA_COUNT];
    for (int p = 0; p < CSM_PERSONA_COUNT; p++) {
        if (admit_persona_scale_f32(scales[p], &clamped[p]) != 0) {
            csm_set_err(err, errcap, "non-finite persona_scales[%d] rejected", p);
            return -1;
        }
    }
    pthread_mutex_lock(&e->mu);
    for (int p = 0; p < CSM_PERSONA_COUNT; p++) e->persona_scales[p] = clamped[p];
    e->legacy_steer_active = 0;
    recompose_persona_steering_locked(e, e->persona_scales, e->abliterate_scale);
    sync_info_locked(e);
    pthread_mutex_unlock(&e->mu);
    return 0;
}

int csm_engine_set_abliteration(
    CsmEngine *e,
    int layer_idx,
    const float *vec_2048,
    float scale,
    char *err,
    size_t errcap
) {
    if (!e) { csm_set_err(err, errcap, "missing engine"); return -1; }
    float clamped_scale = 0.0f;
    if (admit_abliterate_scale_f32(scale, &clamped_scale) != 0) {
        csm_set_err(err, errcap, "non-finite abliterate scale rejected");
        return -1;
    }
    if (layer_idx >= 0) {
        if (layer_idx >= CSM_B_LAYERS || !vec_2048) {
            csm_set_err(err, errcap, "invalid abliteration layer or vector");
            return -1;
        }
        for (int d = 0; d < CSM_B_DIM; d++) {
            if (isnan(vec_2048[d]) || isinf(vec_2048[d])) {
                csm_set_err(err, errcap, "non-finite element in abliteration vector");
                return -1;
            }
        }
    }
    pthread_mutex_lock(&e->mu);
    if (layer_idx >= 0) {
        if (!e->abliterate_vecs) {
            e->abliterate_vecs = (float *)calloc((size_t)CSM_B_LAYERS * CSM_B_DIM, sizeof(float));
            if (!e->abliterate_vecs) {
                pthread_mutex_unlock(&e->mu);
                csm_set_err(err, errcap, "OOM allocating abliteration vector table");
                return -1;
            }
        }
        memcpy(e->abliterate_vecs + (size_t)layer_idx * CSM_B_DIM, vec_2048, CSM_B_DIM * sizeof(float));
        e->abliterate_layer_mask |= (1u << layer_idx);
    }
    e->abliterate_scale = clamped_scale;
    e->legacy_steer_active = 0;
    recompose_persona_steering_locked(e, e->persona_scales, e->abliterate_scale);
    sync_info_locked(e);
    pthread_mutex_unlock(&e->mu);
    return 0;
}

int csm_engine_load_steering_bundle(
    CsmEngine *e,
    const char *path,
    char *err,
    size_t errcap
) {
    if (!e || !path || !path[0]) { csm_set_err(err, errcap, "missing steering bundle path"); return -1; }
    FILE *fp = fopen(path, "rb");
    if (!fp) { csm_set_err(err, errcap, "failed to open steering bundle: %s", path); return -1; }

    uint8_t hdr[96];
    if (fread(hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) {
        fclose(fp);
        csm_set_err(err, errcap, "truncated PSV1 header");
        return -1;
    }
    if (memcmp(hdr, "PSV1", 4) != 0) {
        fclose(fp);
        csm_set_err(err, errcap, "invalid steering bundle magic (expected PSV1)");
        return -1;
    }
    uint32_t n_personas = 0, n_layers = 0, dim = 0;
    uint32_t layer_mask = 0, persona_mask = 0, has_ab = 0;
    float def_ab_scale = 0.0f;
    memcpy(&n_personas, hdr + 4, 4);
    memcpy(&n_layers, hdr + 8, 4);
    memcpy(&dim, hdr + 12, 4);
    char bundle_id[65];
    memcpy(bundle_id, hdr + 16, 64);
    bundle_id[64] = '\0';
    memcpy(&layer_mask, hdr + 80, 4);
    memcpy(&persona_mask, hdr + 84, 4);
    memcpy(&has_ab, hdr + 88, 4);
    memcpy(&def_ab_scale, hdr + 92, 4);

    if (n_personas != CSM_PERSONA_COUNT || n_layers != CSM_B_LAYERS || dim != CSM_B_DIM) {
        fclose(fp);
        csm_set_err(err, errcap, "PSV1 shape mismatch (%u, %u, %u)", n_personas, n_layers, dim);
        return -1;
    }
    float clamped_ab = 0.0f;
    if (admit_abliterate_scale_f32(def_ab_scale, &clamped_ab) != 0) {
        fclose(fp);
        csm_set_err(err, errcap, "PSV1 non-finite default_abliterate_scale");
        return -1;
    }

    float *pvecs = (float *)calloc((size_t)CSM_PERSONA_COUNT * CSM_B_LAYERS * CSM_B_DIM, sizeof(float));
    float *abvecs = has_ab ? (float *)calloc((size_t)CSM_B_LAYERS * CSM_B_DIM, sizeof(float)) : NULL;
    if (!pvecs || (has_ab && !abvecs)) {
        free(pvecs); free(abvecs); fclose(fp);
        csm_set_err(err, errcap, "OOM loading PSV1 steering bundle");
        return -1;
    }

    uint32_t pmasks[CSM_PERSONA_COUNT] = {0, 0, 0, 0};
    uint32_t abmask = 0;
    for (int p = 0; p < CSM_PERSONA_COUNT; p++) {
        if (!((persona_mask >> p) & 1u)) continue;
        for (int l = 0; l < CSM_B_LAYERS; l++) {
            if (!((layer_mask >> l) & 1u)) continue;
            float *dst = pvecs + ((size_t)p * CSM_B_LAYERS + (size_t)l) * CSM_B_DIM;
            if (fread(dst, sizeof(float), CSM_B_DIM, fp) != CSM_B_DIM) {
                free(pvecs); free(abvecs); fclose(fp);
                csm_set_err(err, errcap, "truncated PSV1 persona vector (p=%d, l=%d)", p, l);
                return -1;
            }
            for (int d = 0; d < CSM_B_DIM; d++) {
                if (isnan(dst[d]) || isinf(dst[d])) {
                    free(pvecs); free(abvecs); fclose(fp);
                    csm_set_err(err, errcap, "non-finite element in PSV1 persona vector");
                    return -1;
                }
            }
            pmasks[p] |= (1u << l);
        }
    }
    if (has_ab) {
        for (int l = 0; l < CSM_B_LAYERS; l++) {
            if (!((layer_mask >> l) & 1u)) continue;
            float *dst = abvecs + (size_t)l * CSM_B_DIM;
            if (fread(dst, sizeof(float), CSM_B_DIM, fp) != CSM_B_DIM) {
                free(pvecs); free(abvecs); fclose(fp);
                csm_set_err(err, errcap, "truncated PSV1 abliteration vector (l=%d)", l);
                return -1;
            }
            for (int d = 0; d < CSM_B_DIM; d++) {
                if (isnan(dst[d]) || isinf(dst[d])) {
                    free(pvecs); free(abvecs); fclose(fp);
                    csm_set_err(err, errcap, "non-finite element in PSV1 abliteration vector");
                    return -1;
                }
            }
            abmask |= (1u << l);
        }
    }
    fclose(fp);

    pthread_mutex_lock(&e->mu);
    free(e->persona_vecs);
    free(e->abliterate_vecs);
    e->persona_vecs = pvecs;
    e->abliterate_vecs = abvecs;
    for (int p = 0; p < CSM_PERSONA_COUNT; p++) e->persona_layer_mask[p] = pmasks[p];
    e->abliterate_layer_mask = abmask;
    e->abliterate_scale = has_ab ? clamped_ab : 0.0f;
    snprintf(e->steering_bundle_id, sizeof(e->steering_bundle_id), "%s", bundle_id[0] ? bundle_id : path);
    e->legacy_steer_active = 0;
    recompose_persona_steering_locked(e, e->persona_scales, e->abliterate_scale);
    sync_info_locked(e);
    pthread_mutex_unlock(&e->mu);
    return 0;
}

void csm_engine_clear_persona_steering(CsmEngine *e, int unload_vectors) {
    if (!e) return;
    pthread_mutex_lock(&e->mu);
    memset(e->persona_scales, 0, sizeof(e->persona_scales));
    e->abliterate_scale = 0.0f;
    if (unload_vectors) {
        free(e->persona_vecs); e->persona_vecs = NULL;
        free(e->abliterate_vecs); e->abliterate_vecs = NULL;
        memset(e->persona_layer_mask, 0, sizeof(e->persona_layer_mask));
        e->abliterate_layer_mask = 0;
        e->steering_bundle_id[0] = '\0';
    }
    e->legacy_steer_active = 0;
    recompose_persona_steering_locked(e, e->persona_scales, e->abliterate_scale);
    sync_info_locked(e);
    pthread_mutex_unlock(&e->mu);
}

int csm_engine_extract_hidden(
    CsmEngine *e,
    const char *text,
    const CsmSpeakOptions *opts,
    float out_layer_h[CSM_BACKBONE_LAYERS][CSM_BACKBONE_DIM],
    float out_cb0_logits[CSM_AUDIO_VOCAB],
    char *err,
    size_t errcap
) {
    if (!e || !text || !text[0] || !out_layer_h) {
        csm_set_err(err, errcap, "missing engine, text, or out_layer_h");
        return -1;
    }
    CsmSpeakOptions o = {0};
    if (opts) o = *opts;
    else o.use_default_prompt = 1;

    float req_persona_scales[CSM_PERSONA_COUNT] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (o.has_persona_scales) {
        for (int p = 0; p < CSM_PERSONA_COUNT; p++) {
            if (admit_persona_scale_f32(o.persona_scales[p], &req_persona_scales[p]) != 0) {
                csm_set_err(err, errcap, "non-finite persona_scales[%d] rejected", p);
                return -1;
            }
        }
    }

    pthread_mutex_lock(&e->mu);
    int cur_pos = 0;
    int speaker_id = o.speaker_id;

    if (o.use_default_prompt) {
        CsmPromptCache *pc = select_builtin_prompt(e, o.voice, &speaker_id);
        if (pc) {
            if (ensure_prompt_kv(e, pc, err, errcap) != 0) {
                pthread_mutex_unlock(&e->mu);
                return -1;
            }
            size_t kv_bytes = (size_t)pc->kv_len * CSM_B_KVDIM * sizeof(float);
            for (int l = 0; l < CSM_B_LAYERS; l++) {
                memcpy(pm_contents(e->b_kc[l]), pc->k_snap[l], kv_bytes);
                memcpy(pm_contents(e->b_vc[l]), pc->v_snap[l], kv_bytes);
            }
            cur_pos = pc->kv_len;
        }
    }

    int32_t *gen_ids = NULL;
    int gen_tlen = 0;
    if (csm_tok_encode_segment(e->tok, speaker_id, text, &gen_ids, &gen_tlen) != 0 || gen_tlen <= 0) {
        free(gen_ids);
        pthread_mutex_unlock(&e->mu);
        csm_set_err(err, errcap, "failed to tokenize text for hidden extraction");
        return -1;
    }
    if (cur_pos + gen_tlen >= CSM_B_MAXSEQ) {
        free(gen_ids);
        pthread_mutex_unlock(&e->mu);
        csm_set_err(err, errcap, "text exceeds CSM-1B 2048 context");
        return -1;
    }

    float *gen_embs = (float *)malloc((size_t)gen_tlen * CSM_B_DIM * sizeof(float));
    if (!gen_embs) {
        free(gen_ids);
        pthread_mutex_unlock(&e->mu);
        csm_set_err(err, errcap, "OOM allocating hidden extraction embeddings");
        return -1;
    }
    for (int i = 0; i < gen_tlen; i++) fill_text_embed(e, gen_ids[i], gen_embs + (size_t)i * CSM_B_DIM);
    free(gen_ids);

    memset(out_layer_h, 0, sizeof(float) * CSM_B_LAYERS * CSM_B_DIM);
    if (o.has_persona_scales) {
        recompose_persona_steering_locked(e, req_persona_scales, e->abliterate_scale);
    }

    int max_chunk = (gen_tlen <= 32) ? 8 : CSM_MAX_PREFILL_CHUNK;
    int off = 0;
    int rc = 0;
    while (off < gen_tlen) {
        int chunk = gen_tlen - off;
        if (chunk > max_chunk) chunk = max_chunk;
        int is_last = (off + chunk == gen_tlen);
        memcpy(pm_contents(e->b_x), gen_embs + (size_t)off * CSM_B_DIM, (size_t)chunk * CSM_B_DIM * sizeof(float));
        rc = run_backbone_chunk_ex(
            e, chunk, cur_pos, (is_last && out_cb0_logits != NULL) ? 1 : 0,
            NULL, 0, NULL, out_layer_h, err, errcap
        );
        if (rc != 0) break;
        cur_pos += chunk;
        off += chunk;
    }

    if (rc == 0) {
        float inv_n = 1.0f / (float)gen_tlen;
        for (int l = 0; l < CSM_B_LAYERS; l++) {
            for (int d = 0; d < CSM_B_DIM; d++) out_layer_h[l][d] *= inv_n;
        }
        if (out_cb0_logits) {
            memcpy(out_cb0_logits, pm_contents(e->b_cb0_logits), CSM_AVOCAB * sizeof(float));
        }
    }

    if (o.has_persona_scales) {
        recompose_persona_steering_locked(e, e->persona_scales, e->abliterate_scale);
    }
    free(gen_embs);
    pthread_mutex_unlock(&e->mu);
    return rc;
}

int csm_engine_smart_turn(
    CsmEngine *e,
    const float *pcm_16k,
    size_t sample_count,
    CsmSmartTurnResult *out_res,
    char *err,
    size_t errcap
) {
    if (!e || !e->st) { csm_set_err(err, errcap, "Smart Turn v3.2 model not loaded"); return -1; }
    pthread_mutex_lock(&e->mu);
    int rc = csm_smart_turn_infer(e->st, pcm_16k, sample_count, out_res, err, errcap);
    pthread_mutex_unlock(&e->mu);
    return rc;
}
