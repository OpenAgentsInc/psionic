/* GGUF v3 single-file & multi-shard mmap loader, qwen4exp metadata/tensor
   admission, universal GGML CPU row dequantizer, companion MTP & mmproj
   attachment, and host-lazy mmap 20B PLE gather for Psionic Qwen4. */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#else
#define _DEFAULT_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "qwen4-gguf.h"
#ifdef QWEN4_HAS_COAX_BUNDLE
#include "qwen4-coax-bundle.h"
#endif

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <direct.h>
#include <io.h>
#else
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#define QWEN4_GGUF_MAGIC         0x46554747u /* 'GGUF' */
#define QWEN4_MAX_MEMORY_BYTES   1125899906842624ULL /* 1 PiB */

enum {
    QGT_UINT8   = 0,
    QGT_INT8    = 1,
    QGT_UINT16  = 2,
    QGT_INT16   = 3,
    QGT_UINT32  = 4,
    QGT_INT32   = 5,
    QGT_FLOAT32 = 6,
    QGT_BOOL    = 7,
    QGT_STRING  = 8,
    QGT_ARRAY   = 9,
    QGT_UINT64  = 10,
    QGT_INT64   = 11,
    QGT_FLOAT64 = 12
};

static void set_err(char *err, size_t err_bytes, const char *fmt, ...)
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 3, 4)))
#endif
;

static void set_err(char *err, size_t err_bytes, const char *fmt, ...) {
    if (!err || err_bytes == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, err_bytes, fmt, ap);
    va_end(ap);
}

const char *qwen4_admit_code_name(Qwen4AdmitCode code) {
    switch (code) {
        case QWEN4_ADMIT_OK:                 return "ok";
        case QWEN4_ADMIT_BAD_GGUF_VERSION:   return "bad_gguf_version";
        case QWEN4_ADMIT_BAD_ARCH:           return "bad_arch";
        case QWEN4_ADMIT_BAD_SHARDS:         return "bad_shards";
        case QWEN4_ADMIT_BAD_LAYERS:         return "bad_layers";
        case QWEN4_ADMIT_BAD_DIMS:           return "bad_dims";
        case QWEN4_ADMIT_BAD_ATTN:           return "bad_attn";
        case QWEN4_ADMIT_BAD_ROPE:           return "bad_rope";
        case QWEN4_ADMIT_BAD_SSM:            return "bad_ssm";
        case QWEN4_ADMIT_BAD_MOE:            return "bad_moe";
        case QWEN4_ADMIT_BAD_HC:             return "bad_hc";
        case QWEN4_ADMIT_BAD_INDEXER:        return "bad_indexer";
        case QWEN4_ADMIT_BAD_COMPRESS_RATIO: return "bad_compress_ratio";
        case QWEN4_ADMIT_BAD_MTP:            return "bad_mtp";
        case QWEN4_ADMIT_BAD_PLE_COUNT:      return "bad_ple_count";
        case QWEN4_ADMIT_BAD_PLE_LAYER:      return "bad_ple_layer";
        case QWEN4_ADMIT_BAD_PLE_HPARAMS:    return "bad_ple_hparams";
        case QWEN4_ADMIT_BAD_PLE_RANGE:      return "bad_ple_range";
        case QWEN4_ADMIT_BAD_TENSOR_EXTENT:  return "bad_tensor_extent";
        case QWEN4_ADMIT_BAD_TENSOR_SCHEMA:  return "bad_tensor_schema";
        case QWEN4_ADMIT_BAD_MMPROJ:         return "bad_mmproj";
        case QWEN4_ADMIT_IO:                 return "io";
        default:                             return "unknown";
    }
}

/* ---- Platform read-only mmap & lazy madvise helpers ---- */

#ifdef _WIN32
static int qwen4_map_file(const char *path, uint8_t **base, size_t *file_size, size_t *map_size,
                          char *err, size_t err_bytes) {
    HANDLE file = CreateFileA(path, GENERIC_READ,
                              FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                              NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (file == INVALID_HANDLE_VALUE) {
        set_err(err, err_bytes, "open %s: Windows error %lu", path, (unsigned long)GetLastError());
        return QWEN4_ADMIT_IO;
    }
    LARGE_INTEGER size;
    if (!GetFileSizeEx(file, &size) || size.QuadPart < 24) {
        set_err(err, err_bytes, "stat %s failed or file < 24 bytes", path);
        CloseHandle(file);
        return QWEN4_ADMIT_IO;
    }
    HANDLE mapping = CreateFileMappingA(file, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!mapping) {
        set_err(err, err_bytes, "CreateFileMapping %s: Windows error %lu", path, (unsigned long)GetLastError());
        CloseHandle(file);
        return QWEN4_ADMIT_IO;
    }
    void *view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
    unsigned long why = GetLastError();
    CloseHandle(mapping);
    CloseHandle(file);
    if (!view) {
        set_err(err, err_bytes, "MapViewOfFile %s: Windows error %lu", path, why);
        return QWEN4_ADMIT_IO;
    }
    *base = (uint8_t *)view;
    *file_size = (size_t)size.QuadPart;
    *map_size = (size_t)size.QuadPart;
    return QWEN4_ADMIT_OK;
}

static void qwen4_unmap_file(uint8_t *base, size_t map_size) {
    (void)map_size;
    if (base) UnmapViewOfFile(base);
}

static size_t qwen4_os_page_size(void) {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwPageSize ? (size_t)si.dwPageSize : 4096u;
}

static void qwen4_advise_random(const uint8_t *ptr, size_t len) {
    (void)ptr;
    (void)len;
}

static void qwen4_advise_willneed_aligned(uintptr_t lo, uintptr_t hi) {
    if (hi <= lo) return;
    WIN32_MEMORY_RANGE_ENTRY entry;
    entry.VirtualAddress = (PVOID)lo;
    entry.NumberOfBytes = (SIZE_T)(hi - lo);
    PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0);
}
#else
static size_t qwen4_os_page_size(void) {
    long p = sysconf(_SC_PAGESIZE);
    return (p > 0) ? (size_t)p : 4096u;
}

static int qwen4_map_file(const char *path, uint8_t **base, size_t *file_size, size_t *map_size,
                          char *err, size_t err_bytes) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        set_err(err, err_bytes, "open %s: %s", path, strerror(errno));
        return QWEN4_ADMIT_IO;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 24) {
        set_err(err, err_bytes, "stat %s failed or file < 24 bytes", path);
        close(fd);
        return QWEN4_ADMIT_IO;
    }
    size_t page = qwen4_os_page_size();
    size_t fsize = (size_t)st.st_size;
    size_t msize = (fsize + page - 1u) & ~(page - 1u);
    void *map = mmap(NULL, msize, PROT_READ, MAP_PRIVATE, fd, 0);
    int why = errno;
    close(fd);
    if (map == MAP_FAILED) {
        set_err(err, err_bytes, "mmap %s: %s", path, strerror(why));
        return QWEN4_ADMIT_IO;
    }
    *base = (uint8_t *)map;
    *file_size = fsize;
    *map_size = msize;
    return QWEN4_ADMIT_OK;
}

static void qwen4_unmap_file(uint8_t *base, size_t map_size) {
    if (base && map_size > 0) munmap(base, map_size);
}

static void qwen4_advise_random(const uint8_t *ptr, size_t len) {
    if (!ptr || len == 0) return;
    size_t page = qwen4_os_page_size();
    uintptr_t lo = (uintptr_t)ptr & ~(uintptr_t)(page - 1u);
    uintptr_t hi = ((uintptr_t)ptr + len + page - 1u) & ~(uintptr_t)(page - 1u);
    if (hi > lo) {
        (void)madvise((void *)lo, (size_t)(hi - lo), MADV_RANDOM);
    }
}

static void qwen4_advise_willneed_aligned(uintptr_t lo, uintptr_t hi) {
    if (hi > lo) {
        (void)madvise((void *)lo, (size_t)(hi - lo), MADV_WILLNEED);
    }
}
#endif

/* ---- Quantization block traits & universal GGML lookup grids ---- */

int qwen4_type_block_elems(uint32_t type) {
    switch (type) {
        case QWEN4_GGML_F32:
        case QWEN4_GGML_F16:
        case QWEN4_GGML_BF16:    return 1;
        case QWEN4_GGML_Q4_0:
        case QWEN4_GGML_Q4_1:
        case QWEN4_GGML_Q5_0:
        case QWEN4_GGML_Q5_1:
        case QWEN4_GGML_Q8_0:
        case QWEN4_GGML_IQ4_NL:  return 32;
        case QWEN4_GGML_Q2_K:
        case QWEN4_GGML_Q3_K:
        case QWEN4_GGML_Q4_K:
        case QWEN4_GGML_Q5_K:
        case QWEN4_GGML_Q6_K:
        case QWEN4_GGML_IQ2_XXS:
        case QWEN4_GGML_IQ2_XS:
        case QWEN4_GGML_IQ3_XXS:
        case QWEN4_GGML_IQ3_S:
        case QWEN4_GGML_IQ2_S:
        case QWEN4_GGML_IQ4_XS:
        case QWEN4_GGML_Q4_S4:   return 256;
        default:                 return 0;
    }
}

int qwen4_type_block_bytes(uint32_t type) {
    switch (type) {
        case QWEN4_GGML_F32:     return 4;
        case QWEN4_GGML_F16:     return 2;
        case QWEN4_GGML_BF16:    return 2;
        case QWEN4_GGML_Q4_0:    return 18;
        case QWEN4_GGML_Q4_1:    return 20;
        case QWEN4_GGML_Q5_0:    return 22;
        case QWEN4_GGML_Q5_1:    return 24;
        case QWEN4_GGML_Q8_0:    return 34;
        case QWEN4_GGML_Q2_K:    return 84;
        case QWEN4_GGML_Q3_K:    return 110;
        case QWEN4_GGML_Q4_K:    return 144;
        case QWEN4_GGML_Q5_K:    return 176;
        case QWEN4_GGML_Q6_K:    return 210;
        case QWEN4_GGML_IQ2_XXS: return 66;
        case QWEN4_GGML_IQ2_XS:  return 74;
        case QWEN4_GGML_IQ3_XXS: return 98;
        case QWEN4_GGML_IQ4_NL:  return 18;
        case QWEN4_GGML_IQ3_S:   return 110;
        case QWEN4_GGML_IQ2_S:   return 82;
        case QWEN4_GGML_IQ4_XS:  return 136;
        case QWEN4_GGML_Q4_S4:   return 148;
        default:                 return 0;
    }
}

int qwen4_type_supported(uint32_t type) {
    return qwen4_type_block_elems(type) > 0;
}

const char *qwen4_type_name(uint32_t type) {
    switch (type) {
        case QWEN4_GGML_F32:     return "F32";
        case QWEN4_GGML_F16:     return "F16";
        case QWEN4_GGML_Q4_0:    return "Q4_0";
        case QWEN4_GGML_Q4_1:    return "Q4_1";
        case QWEN4_GGML_Q5_0:    return "Q5_0";
        case QWEN4_GGML_Q5_1:    return "Q5_1";
        case QWEN4_GGML_Q8_0:    return "Q8_0";
        case QWEN4_GGML_Q2_K:    return "Q2_K";
        case QWEN4_GGML_Q3_K:    return "Q3_K";
        case QWEN4_GGML_Q4_K:    return "Q4_K";
        case QWEN4_GGML_Q5_K:    return "Q5_K";
        case QWEN4_GGML_Q6_K:    return "Q6_K";
        case QWEN4_GGML_IQ2_XXS: return "IQ2_XXS";
        case QWEN4_GGML_IQ2_XS:  return "IQ2_XS";
        case QWEN4_GGML_IQ3_XXS: return "IQ3_XXS";
        case QWEN4_GGML_IQ4_NL:  return "IQ4_NL";
        case QWEN4_GGML_IQ3_S:   return "IQ3_S";
        case QWEN4_GGML_IQ2_S:   return "IQ2_S";
        case QWEN4_GGML_IQ4_XS:  return "IQ4_XS";
        case QWEN4_GGML_BF16:    return "BF16";
        case QWEN4_GGML_Q4_S4:   return "Q4_S4";
        default:                 return "UNKNOWN";
    }
}

uint64_t qwen4_type_row_bytes(uint32_t type, uint64_t n_elems) {
    int be = qwen4_type_block_elems(type);
    int bb = qwen4_type_block_bytes(type);
    if (be <= 0 || bb <= 0 || n_elems == 0 || (n_elems % (uint64_t)be) != 0) return 0;
    uint64_t blocks = n_elems / (uint64_t)be;
    if (blocks > UINT64_MAX / (uint64_t)bb) return 0;
    return blocks * (uint64_t)bb;
}

uint64_t qwen4_type_tensor_bytes(uint32_t type, uint32_t ndims, const uint64_t dims[4]) {
    if (!dims || ndims < 1 || ndims > 4) return 0;
    uint64_t row_b = qwen4_type_row_bytes(type, dims[0]);
    if (row_b == 0) return 0;
    if (type == QWEN4_GGML_Q4_S4 && ndims >= 2) {
        uint64_t pad_rows = ((dims[1] + 3ULL) / 4ULL) * 4ULL;
        if (pad_rows == 0 || row_b > UINT64_MAX / pad_rows) return 0;
        uint64_t total = row_b * pad_rows;
        for (uint32_t d = 2; d < ndims; d++) {
            if (dims[d] == 0 || total > UINT64_MAX / dims[d]) return 0;
            total *= dims[d];
        }
        return total;
    }
    uint64_t total = row_b;
    for (uint32_t d = 1; d < ndims; d++) {
        if (dims[d] == 0 || total > UINT64_MAX / dims[d]) return 0;
        total *= dims[d];
    }
    return total;
}
static const uint32_t g_ggml_grids[QWEN4_GRID_TOTAL_U32] = {
    0x08080808u, 0x08080808u, 0x0808082bu, 0x08080808u, 0x08081919u, 0x08080808u, 0x08082b08u, 0x08080808u,
    0x08082b2bu, 0x08080808u, 0x08190819u, 0x08080808u, 0x08191908u, 0x08080808u, 0x082b0808u, 0x08080808u,
    0x082b082bu, 0x08080808u, 0x082b2b08u, 0x08080808u, 0x082b2b2bu, 0x08080808u, 0x19080819u, 0x08080808u,
    0x19081908u, 0x08080808u, 0x19190808u, 0x08080808u, 0x19192b08u, 0x08080808u, 0x192b0819u, 0x08080808u,
    0x192b1908u, 0x08080808u, 0x2b080808u, 0x08080808u, 0x2b08082bu, 0x08080808u, 0x2b082b2bu, 0x08080808u,
    0x2b2b082bu, 0x08080808u, 0x08080819u, 0x08080819u, 0x08081908u, 0x08080819u, 0x08190808u, 0x08080819u,
    0x08191919u, 0x08080819u, 0x19080808u, 0x08080819u, 0x2b081908u, 0x08080819u, 0x2b192b08u, 0x08080819u,
    0x08080808u, 0x0808082bu, 0x0808082bu, 0x0808082bu, 0x082b082bu, 0x0808082bu, 0x2b08082bu, 0x0808082bu,
    0x08080819u, 0x08081908u, 0x08081908u, 0x08081908u, 0x08190808u, 0x08081908u, 0x082b0819u, 0x08081908u,
    0x082b1908u, 0x08081908u, 0x19080808u, 0x08081908u, 0x1908082bu, 0x08081908u, 0x19082b08u, 0x08081908u,
    0x192b0808u, 0x08081908u, 0x2b080819u, 0x08081908u, 0x2b081908u, 0x08081908u, 0x2b190808u, 0x08081908u,
    0x2b2b1908u, 0x08081908u, 0x08080808u, 0x08081919u, 0x0808082bu, 0x08081919u, 0x08082b08u, 0x08081919u,
    0x082b0808u, 0x08081919u, 0x1908192bu, 0x08081919u, 0x192b2b19u, 0x08081919u, 0x2b080808u, 0x08081919u,
    0x2b190819u, 0x08081919u, 0x08082b19u, 0x0808192bu, 0x08190808u, 0x0808192bu, 0x19080808u, 0x0808192bu,
    0x2b081908u, 0x0808192bu, 0x2b2b1908u, 0x0808192bu, 0x08080808u, 0x08082b08u, 0x08081919u, 0x08082b08u,
    0x08082b08u, 0x08082b08u, 0x08191908u, 0x08082b08u, 0x082b2b08u, 0x08082b08u, 0x19080819u, 0x08082b08u,
    0x19081908u, 0x08082b08u, 0x19190808u, 0x08082b08u, 0x1919082bu, 0x08082b08u, 0x2b082b08u, 0x08082b08u,
    0x08081908u, 0x08082b19u, 0x19080808u, 0x08082b19u, 0x0808082bu, 0x08082b2bu, 0x08191908u, 0x08082b2bu,
    0x08080819u, 0x08190808u, 0x08081908u, 0x08190808u, 0x08190808u, 0x08190808u, 0x082b0819u, 0x08190808u,
    0x19080808u, 0x08190808u, 0x192b0808u, 0x08190808u, 0x2b081908u, 0x08190808u, 0x2b190808u, 0x08190808u,
    0x2b191919u, 0x08190808u, 0x08080808u, 0x08190819u, 0x08082b08u, 0x08190819u, 0x082b0808u, 0x08190819u,
    0x19190808u, 0x08190819u, 0x19192b2bu, 0x08190819u, 0x2b080808u, 0x08190819u, 0x082b1908u, 0x0819082bu,
    0x19081919u, 0x0819082bu, 0x08080808u, 0x08191908u, 0x08082b08u, 0x08191908u, 0x082b0808u, 0x08191908u,
    0x082b1919u, 0x08191908u, 0x19082b19u, 0x08191908u, 0x2b080808u, 0x08191908u, 0x08192b08u, 0x08191919u,
    0x192b082bu, 0x08191919u, 0x08080808u, 0x0819192bu, 0x0819192bu, 0x0819192bu, 0x08080819u, 0x08192b08u,
    0x08081908u, 0x08192b08u, 0x08190808u, 0x08192b08u, 0x19080808u, 0x08192b08u, 0x2b080819u, 0x08192b08u,
    0x08080808u, 0x08192b19u, 0x08081919u, 0x08192b19u, 0x2b2b0808u, 0x08192b19u, 0x19190819u, 0x08192b2bu,
    0x08080808u, 0x082b0808u, 0x0808082bu, 0x082b0808u, 0x08082b2bu, 0x082b0808u, 0x19081908u, 0x082b0808u,
    0x192b0819u, 0x082b0808u, 0x2b080808u, 0x082b0808u, 0x2b08082bu, 0x082b0808u, 0x082b2b19u, 0x082b0819u,
    0x19082b08u, 0x082b0819u, 0x08080808u, 0x082b082bu, 0x0808082bu, 0x082b082bu, 0x08080819u, 0x082b1908u,
    0x08081908u, 0x082b1908u, 0x08190808u, 0x082b1908u, 0x19080808u, 0x082b1908u, 0x1919192bu, 0x082b1908u,
    0x08080808u, 0x082b1919u, 0x19080819u, 0x082b1919u, 0x192b1908u, 0x082b1919u, 0x2b190808u, 0x082b192bu,
    0x08082b08u, 0x082b2b08u, 0x082b0808u, 0x082b2b08u, 0x2b191908u, 0x082b2b08u, 0x19081908u, 0x082b2b2bu,
    0x08080819u, 0x19080808u, 0x08081908u, 0x19080808u, 0x08190808u, 0x19080808u, 0x08192b08u, 0x19080808u,
    0x082b0819u, 0x19080808u, 0x082b1908u, 0x19080808u, 0x19080808u, 0x19080808u, 0x19082b08u, 0x19080808u,
    0x1919192bu, 0x19080808u, 0x192b0808u, 0x19080808u, 0x2b080819u, 0x19080808u, 0x2b081908u, 0x19080808u,
    0x2b190808u, 0x19080808u, 0x08080808u, 0x19080819u, 0x082b0808u, 0x19080819u, 0x192b0819u, 0x19080819u,
    0x2b080808u, 0x19080819u, 0x2b081919u, 0x19080819u, 0x08080819u, 0x1908082bu, 0x08190808u, 0x1908082bu,
    0x19082b08u, 0x1908082bu, 0x1919192bu, 0x1908082bu, 0x192b2b08u, 0x1908082bu, 0x08080808u, 0x19081908u,
    0x08082b08u, 0x19081908u, 0x082b0808u, 0x19081908u, 0x2b080808u, 0x19081908u, 0x2b192b19u, 0x19081908u,
    0x0819082bu, 0x19081919u, 0x082b1908u, 0x19081919u, 0x08080808u, 0x1908192bu, 0x08080819u, 0x19082b08u,
    0x08081908u, 0x19082b08u, 0x08190808u, 0x19082b08u, 0x19080808u, 0x19082b08u, 0x19081919u, 0x19082b08u,
    0x08080808u, 0x19082b19u, 0x19192b08u, 0x19082b19u, 0x192b0819u, 0x19082b19u, 0x2b08082bu, 0x19082b19u,
    0x19081919u, 0x19082b2bu, 0x2b190808u, 0x19082b2bu, 0x08080808u, 0x19190808u, 0x08082b08u, 0x19190808u,
    0x08190819u, 0x19190808u, 0x08192b19u, 0x19190808u, 0x082b0808u, 0x19190808u, 0x2b080808u, 0x19190808u,
    0x2b082b08u, 0x19190808u, 0x08081908u, 0x19190819u, 0x1908082bu, 0x19190819u, 0x2b2b1908u, 0x19190819u,
    0x2b190819u, 0x1919082bu, 0x2b190808u, 0x19191908u, 0x2b19082bu, 0x19191908u, 0x08082b2bu, 0x19191919u,
    0x08080819u, 0x1919192bu, 0x19191908u, 0x1919192bu, 0x08080808u, 0x19192b08u, 0x08190819u, 0x19192b08u,
    0x08192b19u, 0x19192b08u, 0x192b1908u, 0x19192b08u, 0x19080808u, 0x19192b19u, 0x08082b08u, 0x19192b2bu,
    0x08081908u, 0x192b0808u, 0x08190808u, 0x192b0808u, 0x19080808u, 0x192b0808u, 0x192b2b08u, 0x192b0808u,
    0x08080808u, 0x192b0819u, 0x19191919u, 0x192b0819u, 0x08192b08u, 0x192b082bu, 0x192b0808u, 0x192b082bu,
    0x08080808u, 0x192b1908u, 0x08081919u, 0x192b1908u, 0x08190808u, 0x192b1919u, 0x0819082bu, 0x192b1919u,
    0x2b081908u, 0x192b1919u, 0x1908082bu, 0x192b2b08u, 0x08080808u, 0x2b080808u, 0x0808082bu, 0x2b080808u,
    0x08082b2bu, 0x2b080808u, 0x19080819u, 0x2b080808u, 0x2b08082bu, 0x2b080808u, 0x08081908u, 0x2b080819u,
    0x08192b08u, 0x2b080819u, 0x19080808u, 0x2b080819u, 0x08190819u, 0x2b08082bu, 0x08080819u, 0x2b081908u,
    0x08081908u, 0x2b081908u, 0x08190808u, 0x2b081908u, 0x08191919u, 0x2b081908u, 0x19080808u, 0x2b081908u,
    0x192b0808u, 0x2b081908u, 0x08080808u, 0x2b081919u, 0x1908192bu, 0x2b081919u, 0x2b191908u, 0x2b081919u,
    0x08082b19u, 0x2b08192bu, 0x19080808u, 0x2b08192bu, 0x192b0808u, 0x2b08192bu, 0x0808082bu, 0x2b082b08u,
    0x08081908u, 0x2b082b19u, 0x08190819u, 0x2b082b2bu, 0x08081908u, 0x2b190808u, 0x08190808u, 0x2b190808u,
    0x082b1908u, 0x2b190808u, 0x19080808u, 0x2b190808u, 0x2b2b0819u, 0x2b190808u, 0x0819192bu, 0x2b190819u,
    0x2b080808u, 0x2b190819u, 0x19081919u, 0x2b19082bu, 0x08080808u, 0x2b191908u, 0x082b082bu, 0x2b191908u,
    0x19081908u, 0x2b191908u, 0x19190819u, 0x2b191919u, 0x2b080819u, 0x2b192b08u, 0x082b0808u, 0x2b192b19u,
    0x0808082bu, 0x2b2b0808u, 0x19190808u, 0x2b2b0808u, 0x2b081919u, 0x2b2b0808u, 0x08082b19u, 0x2b2b0819u,
    0x08080808u, 0x2b2b082bu, 0x08192b08u, 0x2b2b1908u, 0x19190808u, 0x2b2b2b08u, 0x08081908u, 0x2b2b2b19u,
    0x08080808u, 0x08080808u, 0x0808082bu, 0x08080808u, 0x08081919u, 0x08080808u, 0x08082b08u, 0x08080808u,
    0x08082b2bu, 0x08080808u, 0x08190819u, 0x08080808u, 0x08191908u, 0x08080808u, 0x0819192bu, 0x08080808u,
    0x08192b19u, 0x08080808u, 0x082b0808u, 0x08080808u, 0x082b082bu, 0x08080808u, 0x082b1919u, 0x08080808u,
    0x082b2b08u, 0x08080808u, 0x19080819u, 0x08080808u, 0x19081908u, 0x08080808u, 0x1908192bu, 0x08080808u,
    0x19082b19u, 0x08080808u, 0x19190808u, 0x08080808u, 0x1919082bu, 0x08080808u, 0x19191919u, 0x08080808u,
    0x19192b08u, 0x08080808u, 0x192b0819u, 0x08080808u, 0x192b1908u, 0x08080808u, 0x2b080808u, 0x08080808u,
    0x2b08082bu, 0x08080808u, 0x2b081919u, 0x08080808u, 0x2b082b08u, 0x08080808u, 0x2b190819u, 0x08080808u,
    0x2b191908u, 0x08080808u, 0x2b192b19u, 0x08080808u, 0x2b2b0808u, 0x08080808u, 0x08080819u, 0x08080819u,
    0x08081908u, 0x08080819u, 0x0808192bu, 0x08080819u, 0x08082b19u, 0x08080819u, 0x08190808u, 0x08080819u,
    0x0819082bu, 0x08080819u, 0x08191919u, 0x08080819u, 0x08192b08u, 0x08080819u, 0x08192b2bu, 0x08080819u,
    0x082b0819u, 0x08080819u, 0x082b1908u, 0x08080819u, 0x19080808u, 0x08080819u, 0x1908082bu, 0x08080819u,
    0x19081919u, 0x08080819u, 0x19082b08u, 0x08080819u, 0x19190819u, 0x08080819u, 0x19191908u, 0x08080819u,
    0x192b0808u, 0x08080819u, 0x192b2b08u, 0x08080819u, 0x2b080819u, 0x08080819u, 0x2b081908u, 0x08080819u,
    0x2b190808u, 0x08080819u, 0x08080808u, 0x0808082bu, 0x0808082bu, 0x0808082bu, 0x08081919u, 0x0808082bu,
    0x08082b08u, 0x0808082bu, 0x08190819u, 0x0808082bu, 0x08191908u, 0x0808082bu, 0x082b0808u, 0x0808082bu,
    0x19080819u, 0x0808082bu, 0x19081908u, 0x0808082bu, 0x19190808u, 0x0808082bu, 0x19191919u, 0x0808082bu,
    0x2b080808u, 0x0808082bu, 0x2b082b2bu, 0x0808082bu, 0x08080819u, 0x08081908u, 0x08081908u, 0x08081908u,
    0x0808192bu, 0x08081908u, 0x08082b19u, 0x08081908u, 0x08190808u, 0x08081908u, 0x0819082bu, 0x08081908u,
    0x08191919u, 0x08081908u, 0x08192b08u, 0x08081908u, 0x082b0819u, 0x08081908u, 0x082b1908u, 0x08081908u,
    0x19080808u, 0x08081908u, 0x1908082bu, 0x08081908u, 0x19081919u, 0x08081908u, 0x19082b08u, 0x08081908u,
    0x19190819u, 0x08081908u, 0x19191908u, 0x08081908u, 0x1919192bu, 0x08081908u, 0x192b0808u, 0x08081908u,
    0x2b080819u, 0x08081908u, 0x2b081908u, 0x08081908u, 0x2b190808u, 0x08081908u, 0x08080808u, 0x08081919u,
    0x0808082bu, 0x08081919u, 0x08081919u, 0x08081919u, 0x08082b08u, 0x08081919u, 0x08190819u, 0x08081919u,
    0x08191908u, 0x08081919u, 0x082b0808u, 0x08081919u, 0x19080819u, 0x08081919u, 0x19081908u, 0x08081919u,
    0x19190808u, 0x08081919u, 0x192b0819u, 0x08081919u, 0x2b080808u, 0x08081919u, 0x08080819u, 0x0808192bu,
    0x08081908u, 0x0808192bu, 0x08190808u, 0x0808192bu, 0x082b192bu, 0x0808192bu, 0x19080808u, 0x0808192bu,
    0x1908082bu, 0x0808192bu, 0x2b081908u, 0x0808192bu, 0x08080808u, 0x08082b08u, 0x0808082bu, 0x08082b08u,
    0x08081919u, 0x08082b08u, 0x08082b08u, 0x08082b08u, 0x08082b2bu, 0x08082b08u, 0x08190819u, 0x08082b08u,
    0x08191908u, 0x08082b08u, 0x082b0808u, 0x08082b08u, 0x082b1919u, 0x08082b08u, 0x19080819u, 0x08082b08u,
    0x19081908u, 0x08082b08u, 0x19190808u, 0x08082b08u, 0x19192b08u, 0x08082b08u, 0x2b080808u, 0x08082b08u,
    0x2b2b0808u, 0x08082b08u, 0x2b2b2b2bu, 0x08082b08u, 0x08080819u, 0x08082b19u, 0x08081908u, 0x08082b19u,
    0x08190808u, 0x08082b19u, 0x19080808u, 0x08082b19u, 0x2b080819u, 0x08082b19u, 0x2b082b19u, 0x08082b19u,
    0x08080808u, 0x08082b2bu, 0x082b0808u, 0x08082b2bu, 0x082b2b08u, 0x08082b2bu, 0x2b19192bu, 0x08082b2bu,
    0x2b2b0808u, 0x08082b2bu, 0x08080819u, 0x08190808u, 0x08081908u, 0x08190808u, 0x0808192bu, 0x08190808u,
    0x08082b19u, 0x08190808u, 0x08190808u, 0x08190808u, 0x0819082bu, 0x08190808u, 0x08191919u, 0x08190808u,
    0x08192b08u, 0x08190808u, 0x082b0819u, 0x08190808u, 0x082b1908u, 0x08190808u, 0x19080808u, 0x08190808u,
    0x1908082bu, 0x08190808u, 0x19081919u, 0x08190808u, 0x19082b08u, 0x08190808u, 0x19190819u, 0x08190808u,
    0x19191908u, 0x08190808u, 0x192b0808u, 0x08190808u, 0x192b2b2bu, 0x08190808u, 0x2b080819u, 0x08190808u,
    0x2b081908u, 0x08190808u, 0x2b190808u, 0x08190808u, 0x08080808u, 0x08190819u, 0x0808082bu, 0x08190819u,
    0x08081919u, 0x08190819u, 0x08082b08u, 0x08190819u, 0x08190819u, 0x08190819u, 0x08191908u, 0x08190819u,
    0x082b0808u, 0x08190819u, 0x19080819u, 0x08190819u, 0x19081908u, 0x08190819u, 0x19190808u, 0x08190819u,
    0x2b080808u, 0x08190819u, 0x2b191908u, 0x08190819u, 0x2b19192bu, 0x08190819u, 0x08080819u, 0x0819082bu,
    0x08081908u, 0x0819082bu, 0x0808192bu, 0x0819082bu, 0x08190808u, 0x0819082bu, 0x19080808u, 0x0819082bu,
    0x192b0808u, 0x0819082bu, 0x08080808u, 0x08191908u, 0x0808082bu, 0x08191908u, 0x08081919u, 0x08191908u,
    0x08082b08u, 0x08191908u, 0x08190819u, 0x08191908u, 0x08191908u, 0x08191908u, 0x082b0808u, 0x08191908u,
    0x19080819u, 0x08191908u, 0x19081908u, 0x08191908u, 0x19082b19u, 0x08191908u, 0x19190808u, 0x08191908u,
    0x192b1908u, 0x08191908u, 0x2b080808u, 0x08191908u, 0x08080819u, 0x08191919u, 0x08081908u, 0x08191919u,
    0x08190808u, 0x08191919u, 0x19080808u, 0x08191919u, 0x08080808u, 0x0819192bu, 0x08191908u, 0x0819192bu,
    0x19082b19u, 0x0819192bu, 0x08080819u, 0x08192b08u, 0x08081908u, 0x08192b08u, 0x08190808u, 0x08192b08u,
    0x0819082bu, 0x08192b08u, 0x19080808u, 0x08192b08u, 0x19191908u, 0x08192b08u, 0x2b08192bu, 0x08192b08u,
    0x08080808u, 0x08192b19u, 0x08081919u, 0x08192b19u, 0x192b192bu, 0x08192b19u, 0x19190819u, 0x08192b2bu,
    0x2b2b2b19u, 0x08192b2bu, 0x08080808u, 0x082b0808u, 0x0808082bu, 0x082b0808u, 0x08081919u, 0x082b0808u,
    0x08082b08u, 0x082b0808u, 0x08082b2bu, 0x082b0808u, 0x08190819u, 0x082b0808u, 0x08191908u, 0x082b0808u,
    0x082b0808u, 0x082b0808u, 0x19080819u, 0x082b0808u, 0x19081908u, 0x082b0808u, 0x19190808u, 0x082b0808u,
    0x2b080808u, 0x082b0808u, 0x2b2b0808u, 0x082b0808u, 0x08080819u, 0x082b0819u, 0x08081908u, 0x082b0819u,
    0x08190808u, 0x082b0819u, 0x19080808u, 0x082b0819u, 0x19082b08u, 0x082b0819u, 0x192b1919u, 0x082b0819u,
    0x08080808u, 0x082b082bu, 0x082b082bu, 0x082b082bu, 0x2b080808u, 0x082b082bu, 0x2b2b2b08u, 0x082b082bu,
    0x08080819u, 0x082b1908u, 0x08081908u, 0x082b1908u, 0x08190808u, 0x082b1908u, 0x082b2b19u, 0x082b1908u,
    0x19080808u, 0x082b1908u, 0x08080808u, 0x082b1919u, 0x19080819u, 0x082b1919u, 0x1919082bu, 0x082b1919u,
    0x2b192b19u, 0x082b1919u, 0x08080819u, 0x082b192bu, 0x08192b2bu, 0x082b192bu, 0x2b2b192bu, 0x082b192bu,
    0x08080808u, 0x082b2b08u, 0x08082b08u, 0x082b2b08u, 0x08082b2bu, 0x082b2b08u, 0x082b0808u, 0x082b2b08u,
    0x19191919u, 0x082b2b08u, 0x2b082b08u, 0x082b2b08u, 0x2b2b082bu, 0x082b2b08u, 0x192b2b08u, 0x082b2b19u,
    0x2b190808u, 0x082b2b19u, 0x08082b08u, 0x082b2b2bu, 0x082b0808u, 0x082b2b2bu, 0x2b08082bu, 0x082b2b2bu,
    0x2b082b08u, 0x082b2b2bu, 0x2b082b2bu, 0x082b2b2bu, 0x08080819u, 0x19080808u, 0x08081908u, 0x19080808u,
    0x0808192bu, 0x19080808u, 0x08082b19u, 0x19080808u, 0x08190808u, 0x19080808u, 0x0819082bu, 0x19080808u,
    0x08191919u, 0x19080808u, 0x08192b08u, 0x19080808u, 0x082b0819u, 0x19080808u, 0x082b1908u, 0x19080808u,
    0x19080808u, 0x19080808u, 0x1908082bu, 0x19080808u, 0x19081919u, 0x19080808u, 0x19082b08u, 0x19080808u,
    0x19082b2bu, 0x19080808u, 0x19190819u, 0x19080808u, 0x19191908u, 0x19080808u, 0x192b0808u, 0x19080808u,
    0x192b1919u, 0x19080808u, 0x2b080819u, 0x19080808u, 0x2b081908u, 0x19080808u, 0x2b190808u, 0x19080808u,
    0x08080808u, 0x19080819u, 0x0808082bu, 0x19080819u, 0x08081919u, 0x19080819u, 0x08082b08u, 0x19080819u,
    0x08190819u, 0x19080819u, 0x08191908u, 0x19080819u, 0x082b0808u, 0x19080819u, 0x19080819u, 0x19080819u,
    0x19081908u, 0x19080819u, 0x19190808u, 0x19080819u, 0x2b080808u, 0x19080819u, 0x2b081919u, 0x19080819u,
    0x2b2b082bu, 0x19080819u, 0x08080819u, 0x1908082bu, 0x08081908u, 0x1908082bu, 0x08190808u, 0x1908082bu,
    0x0819082bu, 0x1908082bu, 0x082b2b19u, 0x1908082bu, 0x19080808u, 0x1908082bu, 0x08080808u, 0x19081908u,
    0x0808082bu, 0x19081908u, 0x08081919u, 0x19081908u, 0x08082b08u, 0x19081908u, 0x08190819u, 0x19081908u,
    0x08191908u, 0x19081908u, 0x08192b19u, 0x19081908u, 0x082b0808u, 0x19081908u, 0x19080819u, 0x19081908u,
    0x19081908u, 0x19081908u, 0x19190808u, 0x19081908u, 0x2b080808u, 0x19081908u, 0x2b191908u, 0x19081908u,
    0x08080819u, 0x19081919u, 0x08081908u, 0x19081919u, 0x08190808u, 0x19081919u, 0x082b1908u, 0x19081919u,
    0x19080808u, 0x19081919u, 0x2b192b2bu, 0x19081919u, 0x08080808u, 0x1908192bu, 0x08082b2bu, 0x1908192bu,
    0x19081908u, 0x1908192bu, 0x19190808u, 0x1908192bu, 0x08080819u, 0x19082b08u, 0x08081908u, 0x19082b08u,
    0x08190808u, 0x19082b08u, 0x19080808u, 0x19082b08u, 0x19081919u, 0x19082b08u, 0x19191908u, 0x19082b08u,
    0x192b082bu, 0x19082b08u, 0x08080808u, 0x19082b19u, 0x08190819u, 0x19082b19u, 0x19081908u, 0x19082b19u,
    0x19190808u, 0x19082b19u, 0x192b2b19u, 0x19082b19u, 0x08081908u, 0x19082b2bu, 0x08080808u, 0x19190808u,
    0x0808082bu, 0x19190808u, 0x08081919u, 0x19190808u, 0x08082b08u, 0x19190808u, 0x08190819u, 0x19190808u,
    0x08191908u, 0x19190808u, 0x082b0808u, 0x19190808u, 0x082b2b08u, 0x19190808u, 0x19080819u, 0x19190808u,
    0x19081908u, 0x19190808u, 0x19190808u, 0x19190808u, 0x2b080808u, 0x19190808u, 0x08080819u, 0x19190819u,
    0x08081908u, 0x19190819u, 0x08190808u, 0x19190819u, 0x08191919u, 0x19190819u, 0x19080808u, 0x19190819u,
    0x1908082bu, 0x19190819u, 0x08080808u, 0x1919082bu, 0x19081908u, 0x1919082bu, 0x2b2b2b2bu, 0x1919082bu,
    0x08080819u, 0x19191908u, 0x08081908u, 0x19191908u, 0x08190808u, 0x19191908u, 0x082b0819u, 0x19191908u,
    0x19080808u, 0x19191908u, 0x192b0808u, 0x19191908u, 0x2b080819u, 0x19191908u, 0x2b2b0819u, 0x19191908u,
    0x08080808u, 0x19191919u, 0x08082b08u, 0x19191919u, 0x2b080808u, 0x19191919u, 0x2b082b08u, 0x19191919u,
    0x082b0819u, 0x1919192bu, 0x192b2b08u, 0x1919192bu, 0x2b2b0819u, 0x1919192bu, 0x08080808u, 0x19192b08u,
    0x08191908u, 0x19192b08u, 0x19080819u, 0x19192b08u, 0x19190808u, 0x19192b08u, 0x2b192b19u, 0x19192b08u,
    0x08192b2bu, 0x19192b19u, 0x19080808u, 0x19192b19u, 0x1908082bu, 0x19192b19u, 0x2b081919u, 0x19192b2bu,
    0x08080819u, 0x192b0808u, 0x08081908u, 0x192b0808u, 0x08190808u, 0x192b0808u, 0x19080808u, 0x192b0808u,
    0x19191908u, 0x192b0808u, 0x192b082bu, 0x192b0808u, 0x2b08192bu, 0x192b0808u, 0x2b2b2b19u, 0x192b0808u,
    0x08080808u, 0x192b0819u, 0x082b1908u, 0x192b082bu, 0x19082b2bu, 0x192b082bu, 0x2b19082bu, 0x192b082bu,
    0x08080808u, 0x192b1908u, 0x0819192bu, 0x192b1908u, 0x08190808u, 0x192b1919u, 0x19080808u, 0x192b1919u,
    0x19081919u, 0x192b1919u, 0x2b2b1908u, 0x192b1919u, 0x08080819u, 0x192b2b08u, 0x192b2b2bu, 0x192b2b08u,
    0x082b1919u, 0x192b2b19u, 0x0808192bu, 0x192b2b2bu, 0x19191908u, 0x192b2b2bu, 0x192b082bu, 0x192b2b2bu,
    0x08080808u, 0x2b080808u, 0x0808082bu, 0x2b080808u, 0x08081919u, 0x2b080808u, 0x08082b08u, 0x2b080808u,
    0x08190819u, 0x2b080808u, 0x08191908u, 0x2b080808u, 0x082b0808u, 0x2b080808u, 0x082b2b2bu, 0x2b080808u,
    0x19080819u, 0x2b080808u, 0x19081908u, 0x2b080808u, 0x19190808u, 0x2b080808u, 0x2b080808u, 0x2b080808u,
    0x2b08082bu, 0x2b080808u, 0x2b2b2b08u, 0x2b080808u, 0x2b2b2b2bu, 0x2b080808u, 0x08080819u, 0x2b080819u,
    0x08081908u, 0x2b080819u, 0x0808192bu, 0x2b080819u, 0x08190808u, 0x2b080819u, 0x19080808u, 0x2b080819u,
    0x19190819u, 0x2b080819u, 0x19192b19u, 0x2b080819u, 0x08080808u, 0x2b08082bu, 0x082b0808u, 0x2b08082bu,
    0x2b080808u, 0x2b08082bu, 0x2b08082bu, 0x2b08082bu, 0x2b2b0808u, 0x2b08082bu, 0x2b2b2b08u, 0x2b08082bu,
    0x08080819u, 0x2b081908u, 0x08081908u, 0x2b081908u, 0x08190808u, 0x2b081908u, 0x0819082bu, 0x2b081908u,
    0x08191919u, 0x2b081908u, 0x19080808u, 0x2b081908u, 0x192b0808u, 0x2b081908u, 0x2b082b19u, 0x2b081908u,
    0x08080808u, 0x2b081919u, 0x19081908u, 0x2b081919u, 0x2b2b1919u, 0x2b081919u, 0x08192b08u, 0x2b08192bu,
    0x192b2b2bu, 0x2b08192bu, 0x08080808u, 0x2b082b08u, 0x08082b08u, 0x2b082b08u, 0x082b1919u, 0x2b082b08u,
    0x19192b2bu, 0x2b082b08u, 0x2b080808u, 0x2b082b08u, 0x2b08082bu, 0x2b082b08u, 0x2b2b2b08u, 0x2b082b08u,
    0x0808192bu, 0x2b082b19u, 0x082b082bu, 0x2b082b2bu, 0x2b080808u, 0x2b082b2bu, 0x2b082b08u, 0x2b082b2bu,
    0x2b19192bu, 0x2b082b2bu, 0x2b2b2b08u, 0x2b082b2bu, 0x08080819u, 0x2b190808u, 0x08081908u, 0x2b190808u,
    0x08190808u, 0x2b190808u, 0x19080808u, 0x2b190808u, 0x1919192bu, 0x2b190808u, 0x2b081908u, 0x2b190808u,
    0x08080808u, 0x2b190819u, 0x082b082bu, 0x2b190819u, 0x192b1908u, 0x2b190819u, 0x1919192bu, 0x2b19082bu,
    0x2b082b19u, 0x2b19082bu, 0x08080808u, 0x2b191908u, 0x08081919u, 0x2b191908u, 0x19081908u, 0x2b191908u,
    0x19190808u, 0x2b191908u, 0x19192b08u, 0x2b191908u, 0x082b2b19u, 0x2b191919u, 0x2b190808u, 0x2b191919u,
    0x2b19082bu, 0x2b191919u, 0x19080819u, 0x2b19192bu, 0x19190819u, 0x2b192b08u, 0x2b2b192bu, 0x2b192b08u,
    0x19082b19u, 0x2b192b19u, 0x08191919u, 0x2b192b2bu, 0x192b0808u, 0x2b192b2bu, 0x08080808u, 0x2b2b0808u,
    0x0808082bu, 0x2b2b0808u, 0x08082b08u, 0x2b2b0808u, 0x08082b2bu, 0x2b2b0808u, 0x082b0808u, 0x2b2b0808u,
    0x082b2b2bu, 0x2b2b0808u, 0x2b2b0808u, 0x2b2b0808u, 0x19190819u, 0x2b2b0819u, 0x19192b19u, 0x2b2b0819u,
    0x2b2b192bu, 0x2b2b0819u, 0x08080808u, 0x2b2b082bu, 0x0808082bu, 0x2b2b082bu, 0x08082b08u, 0x2b2b082bu,
    0x082b2b2bu, 0x2b2b082bu, 0x2b080808u, 0x2b2b082bu, 0x2b2b0808u, 0x2b2b082bu, 0x19080808u, 0x2b2b1908u,
    0x2b191919u, 0x2b2b1908u, 0x192b1919u, 0x2b2b192bu, 0x2b192b08u, 0x2b2b192bu, 0x08082b2bu, 0x2b2b2b08u,
    0x082b0808u, 0x2b2b2b08u, 0x082b082bu, 0x2b2b2b08u, 0x082b2b08u, 0x2b2b2b08u, 0x2b2b0808u, 0x2b2b2b08u,
    0x2b2b2b08u, 0x2b2b2b08u, 0x08081908u, 0x2b2b2b19u, 0x2b081908u, 0x2b2b2b19u, 0x2b08192bu, 0x2b2b2b19u,
    0x082b2b08u, 0x2b2b2b2bu, 0x082b2b2bu, 0x2b2b2b2bu, 0x2b190819u, 0x2b2b2b2bu, 0x2b2b2b2bu, 0x2b2b2b2bu,
    0x08080808u, 0x08080808u, 0x0808082bu, 0x08080808u, 0x08081919u, 0x08080808u, 0x08082b08u, 0x08080808u,
    0x08082b2bu, 0x08080808u, 0x08190819u, 0x08080808u, 0x08191908u, 0x08080808u, 0x0819192bu, 0x08080808u,
    0x08192b19u, 0x08080808u, 0x082b0808u, 0x08080808u, 0x082b082bu, 0x08080808u, 0x082b1919u, 0x08080808u,
    0x082b2b08u, 0x08080808u, 0x19080819u, 0x08080808u, 0x19081908u, 0x08080808u, 0x1908192bu, 0x08080808u,
    0x19082b19u, 0x08080808u, 0x19190808u, 0x08080808u, 0x1919082bu, 0x08080808u, 0x19191919u, 0x08080808u,
    0x19192b08u, 0x08080808u, 0x192b0819u, 0x08080808u, 0x192b1908u, 0x08080808u, 0x192b192bu, 0x08080808u,
    0x192b2b19u, 0x08080808u, 0x2b080808u, 0x08080808u, 0x2b08082bu, 0x08080808u, 0x2b081919u, 0x08080808u,
    0x2b082b08u, 0x08080808u, 0x2b190819u, 0x08080808u, 0x2b191908u, 0x08080808u, 0x2b2b0808u, 0x08080808u,
    0x2b2b1919u, 0x08080808u, 0x2b2b2b2bu, 0x08080808u, 0x08080819u, 0x08080819u, 0x08081908u, 0x08080819u,
    0x0808192bu, 0x08080819u, 0x08082b19u, 0x08080819u, 0x08190808u, 0x08080819u, 0x0819082bu, 0x08080819u,
    0x08191919u, 0x08080819u, 0x08192b08u, 0x08080819u, 0x082b0819u, 0x08080819u, 0x082b1908u, 0x08080819u,
    0x19080808u, 0x08080819u, 0x1908082bu, 0x08080819u, 0x19081919u, 0x08080819u, 0x19082b08u, 0x08080819u,
    0x19190819u, 0x08080819u, 0x19191908u, 0x08080819u, 0x1919192bu, 0x08080819u, 0x19192b19u, 0x08080819u,
    0x192b0808u, 0x08080819u, 0x192b1919u, 0x08080819u, 0x192b2b08u, 0x08080819u, 0x2b080819u, 0x08080819u,
    0x2b081908u, 0x08080819u, 0x2b190808u, 0x08080819u, 0x2b19082bu, 0x08080819u, 0x2b191919u, 0x08080819u,
    0x2b2b0819u, 0x08080819u, 0x2b2b1908u, 0x08080819u, 0x08080808u, 0x0808082bu, 0x0808082bu, 0x0808082bu,
    0x08081919u, 0x0808082bu, 0x08082b08u, 0x0808082bu, 0x08190819u, 0x0808082bu, 0x08191908u, 0x0808082bu,
    0x082b0808u, 0x0808082bu, 0x082b2b2bu, 0x0808082bu, 0x19080819u, 0x0808082bu, 0x19081908u, 0x0808082bu,
    0x1908192bu, 0x0808082bu, 0x19082b19u, 0x0808082bu, 0x19190808u, 0x0808082bu, 0x19191919u, 0x0808082bu,
    0x2b080808u, 0x0808082bu, 0x2b081919u, 0x0808082bu, 0x2b082b2bu, 0x0808082bu, 0x2b191908u, 0x0808082bu,
    0x2b2b082bu, 0x0808082bu, 0x08080819u, 0x08081908u, 0x08081908u, 0x08081908u, 0x0808192bu, 0x08081908u,
    0x08082b19u, 0x08081908u, 0x08190808u, 0x08081908u, 0x0819082bu, 0x08081908u, 0x08191919u, 0x08081908u,
    0x08192b08u, 0x08081908u, 0x082b0819u, 0x08081908u, 0x082b1908u, 0x08081908u, 0x082b192bu, 0x08081908u,
    0x082b2b19u, 0x08081908u, 0x19080808u, 0x08081908u, 0x1908082bu, 0x08081908u, 0x19081919u, 0x08081908u,
    0x19082b08u, 0x08081908u, 0x19082b2bu, 0x08081908u, 0x19190819u, 0x08081908u, 0x19191908u, 0x08081908u,
    0x1919192bu, 0x08081908u, 0x19192b19u, 0x08081908u, 0x192b0808u, 0x08081908u, 0x192b082bu, 0x08081908u,
    0x192b1919u, 0x08081908u, 0x2b080819u, 0x08081908u, 0x2b081908u, 0x08081908u, 0x2b08192bu, 0x08081908u,
    0x2b082b19u, 0x08081908u, 0x2b190808u, 0x08081908u, 0x2b191919u, 0x08081908u, 0x2b192b08u, 0x08081908u,
    0x2b2b0819u, 0x08081908u, 0x2b2b1908u, 0x08081908u, 0x08080808u, 0x08081919u, 0x0808082bu, 0x08081919u,
    0x08081919u, 0x08081919u, 0x08082b08u, 0x08081919u, 0x08082b2bu, 0x08081919u, 0x08190819u, 0x08081919u,
    0x08191908u, 0x08081919u, 0x0819192bu, 0x08081919u, 0x08192b19u, 0x08081919u, 0x082b0808u, 0x08081919u,
    0x082b1919u, 0x08081919u, 0x082b2b08u, 0x08081919u, 0x19080819u, 0x08081919u, 0x19081908u, 0x08081919u,
    0x1908192bu, 0x08081919u, 0x19082b19u, 0x08081919u, 0x19190808u, 0x08081919u, 0x1919082bu, 0x08081919u,
    0x19191919u, 0x08081919u, 0x19192b08u, 0x08081919u, 0x192b0819u, 0x08081919u, 0x192b1908u, 0x08081919u,
    0x2b080808u, 0x08081919u, 0x2b08082bu, 0x08081919u, 0x2b081919u, 0x08081919u, 0x2b082b08u, 0x08081919u,
    0x2b190819u, 0x08081919u, 0x2b191908u, 0x08081919u, 0x2b2b0808u, 0x08081919u, 0x08080819u, 0x0808192bu,
    0x08081908u, 0x0808192bu, 0x0808192bu, 0x0808192bu, 0x08082b19u, 0x0808192bu, 0x08190808u, 0x0808192bu,
    0x08191919u, 0x0808192bu, 0x19080808u, 0x0808192bu, 0x19081919u, 0x0808192bu, 0x19082b08u, 0x0808192bu,
    0x19190819u, 0x0808192bu, 0x19191908u, 0x0808192bu, 0x192b0808u, 0x0808192bu, 0x2b080819u, 0x0808192bu,
    0x2b081908u, 0x0808192bu, 0x2b190808u, 0x0808192bu, 0x08080808u, 0x08082b08u, 0x0808082bu, 0x08082b08u,
    0x08081919u, 0x08082b08u, 0x08082b08u, 0x08082b08u, 0x08190819u, 0x08082b08u, 0x08191908u, 0x08082b08u,
    0x0819192bu, 0x08082b08u, 0x08192b19u, 0x08082b08u, 0x082b0808u, 0x08082b08u, 0x082b1919u, 0x08082b08u,
    0x082b2b2bu, 0x08082b08u, 0x19080819u, 0x08082b08u, 0x19081908u, 0x08082b08u, 0x1908192bu, 0x08082b08u,
    0x19082b19u, 0x08082b08u, 0x19190808u, 0x08082b08u, 0x1919082bu, 0x08082b08u, 0x19191919u, 0x08082b08u,
    0x19192b08u, 0x08082b08u, 0x192b0819u, 0x08082b08u, 0x192b1908u, 0x08082b08u, 0x2b080808u, 0x08082b08u,
    0x2b081919u, 0x08082b08u, 0x2b191908u, 0x08082b08u, 0x2b2b2b2bu, 0x08082b08u, 0x08080819u, 0x08082b19u,
    0x08081908u, 0x08082b19u, 0x08190808u, 0x08082b19u, 0x0819082bu, 0x08082b19u, 0x08191919u, 0x08082b19u,
    0x08192b08u, 0x08082b19u, 0x082b0819u, 0x08082b19u, 0x19080808u, 0x08082b19u, 0x19081919u, 0x08082b19u,
    0x19082b08u, 0x08082b19u, 0x19190819u, 0x08082b19u, 0x19191908u, 0x08082b19u, 0x192b0808u, 0x08082b19u,
    0x2b080819u, 0x08082b19u, 0x2b190808u, 0x08082b19u, 0x08080808u, 0x08082b2bu, 0x08190819u, 0x08082b2bu,
    0x08191908u, 0x08082b2bu, 0x082b082bu, 0x08082b2bu, 0x082b2b08u, 0x08082b2bu, 0x082b2b2bu, 0x08082b2bu,
    0x19190808u, 0x08082b2bu, 0x2b192b19u, 0x08082b2bu, 0x08080819u, 0x08190808u, 0x08081908u, 0x08190808u,
    0x0808192bu, 0x08190808u, 0x08082b19u, 0x08190808u, 0x08190808u, 0x08190808u, 0x0819082bu, 0x08190808u,
    0x08191919u, 0x08190808u, 0x08192b08u, 0x08190808u, 0x082b0819u, 0x08190808u, 0x082b1908u, 0x08190808u,
    0x082b192bu, 0x08190808u, 0x19080808u, 0x08190808u, 0x1908082bu, 0x08190808u, 0x19081919u, 0x08190808u,
    0x19082b08u, 0x08190808u, 0x19190819u, 0x08190808u, 0x19191908u, 0x08190808u, 0x1919192bu, 0x08190808u,
    0x19192b19u, 0x08190808u, 0x192b0808u, 0x08190808u, 0x192b082bu, 0x08190808u, 0x192b1919u, 0x08190808u,
    0x192b2b08u, 0x08190808u, 0x2b080819u, 0x08190808u, 0x2b081908u, 0x08190808u, 0x2b08192bu, 0x08190808u,
    0x2b190808u, 0x08190808u, 0x2b191919u, 0x08190808u, 0x2b192b08u, 0x08190808u, 0x2b2b0819u, 0x08190808u,
    0x2b2b1908u, 0x08190808u, 0x08080808u, 0x08190819u, 0x0808082bu, 0x08190819u, 0x08081919u, 0x08190819u,
    0x08082b08u, 0x08190819u, 0x08082b2bu, 0x08190819u, 0x08190819u, 0x08190819u, 0x08191908u, 0x08190819u,
    0x0819192bu, 0x08190819u, 0x08192b19u, 0x08190819u, 0x082b0808u, 0x08190819u, 0x082b082bu, 0x08190819u,
    0x082b1919u, 0x08190819u, 0x082b2b08u, 0x08190819u, 0x19080819u, 0x08190819u, 0x19081908u, 0x08190819u,
    0x1908192bu, 0x08190819u, 0x19082b19u, 0x08190819u, 0x19190808u, 0x08190819u, 0x1919082bu, 0x08190819u,
    0x19191919u, 0x08190819u, 0x19192b08u, 0x08190819u, 0x192b0819u, 0x08190819u, 0x192b1908u, 0x08190819u,
    0x2b080808u, 0x08190819u, 0x2b08082bu, 0x08190819u, 0x2b081919u, 0x08190819u, 0x2b082b08u, 0x08190819u,
    0x2b190819u, 0x08190819u, 0x2b191908u, 0x08190819u, 0x08080819u, 0x0819082bu, 0x08081908u, 0x0819082bu,
    0x08082b19u, 0x0819082bu, 0x08190808u, 0x0819082bu, 0x08191919u, 0x0819082bu, 0x082b0819u, 0x0819082bu,
    0x082b1908u, 0x0819082bu, 0x19080808u, 0x0819082bu, 0x19081919u, 0x0819082bu, 0x19190819u, 0x0819082bu,
    0x19191908u, 0x0819082bu, 0x2b080819u, 0x0819082bu, 0x2b081908u, 0x0819082bu, 0x2b190808u, 0x0819082bu,
    0x08080808u, 0x08191908u, 0x0808082bu, 0x08191908u, 0x08081919u, 0x08191908u, 0x08082b08u, 0x08191908u,
    0x08190819u, 0x08191908u, 0x08191908u, 0x08191908u, 0x0819192bu, 0x08191908u, 0x08192b19u, 0x08191908u,
    0x082b0808u, 0x08191908u, 0x082b1919u, 0x08191908u, 0x082b2b08u, 0x08191908u, 0x19080819u, 0x08191908u,
    0x19081908u, 0x08191908u, 0x1908192bu, 0x08191908u, 0x19082b19u, 0x08191908u, 0x19190808u, 0x08191908u,
    0x1919082bu, 0x08191908u, 0x19191919u, 0x08191908u, 0x19192b08u, 0x08191908u, 0x192b0819u, 0x08191908u,
    0x192b1908u, 0x08191908u, 0x2b080808u, 0x08191908u, 0x2b08082bu, 0x08191908u, 0x2b081919u, 0x08191908u,
    0x2b082b08u, 0x08191908u, 0x2b190819u, 0x08191908u, 0x2b191908u, 0x08191908u, 0x2b2b0808u, 0x08191908u,
    0x08080819u, 0x08191919u, 0x08081908u, 0x08191919u, 0x0808192bu, 0x08191919u, 0x08082b19u, 0x08191919u,
    0x08190808u, 0x08191919u, 0x0819082bu, 0x08191919u, 0x08191919u, 0x08191919u, 0x08192b08u, 0x08191919u,
    0x082b0819u, 0x08191919u, 0x082b1908u, 0x08191919u, 0x19080808u, 0x08191919u, 0x1908082bu, 0x08191919u,
    0x19081919u, 0x08191919u, 0x19082b08u, 0x08191919u, 0x19190819u, 0x08191919u, 0x19191908u, 0x08191919u,
    0x192b0808u, 0x08191919u, 0x2b080819u, 0x08191919u, 0x2b081908u, 0x08191919u, 0x2b190808u, 0x08191919u,
    0x08080808u, 0x0819192bu, 0x08081919u, 0x0819192bu, 0x08082b08u, 0x0819192bu, 0x08190819u, 0x0819192bu,
    0x08191908u, 0x0819192bu, 0x082b0808u, 0x0819192bu, 0x19080819u, 0x0819192bu, 0x19081908u, 0x0819192bu,
    0x19190808u, 0x0819192bu, 0x2b080808u, 0x0819192bu, 0x2b2b2b2bu, 0x0819192bu, 0x08080819u, 0x08192b08u,
    0x08081908u, 0x08192b08u, 0x0808192bu, 0x08192b08u, 0x08082b19u, 0x08192b08u, 0x08190808u, 0x08192b08u,
    0x08191919u, 0x08192b08u, 0x08192b08u, 0x08192b08u, 0x082b0819u, 0x08192b08u, 0x19080808u, 0x08192b08u,
    0x1908082bu, 0x08192b08u, 0x19081919u, 0x08192b08u, 0x19082b08u, 0x08192b08u, 0x19190819u, 0x08192b08u,
    0x19191908u, 0x08192b08u, 0x192b0808u, 0x08192b08u, 0x2b080819u, 0x08192b08u, 0x2b081908u, 0x08192b08u,
    0x08080808u, 0x08192b19u, 0x0808082bu, 0x08192b19u, 0x08081919u, 0x08192b19u, 0x08082b08u, 0x08192b19u,
    0x08190819u, 0x08192b19u, 0x08191908u, 0x08192b19u, 0x082b0808u, 0x08192b19u, 0x19080819u, 0x08192b19u,
    0x19081908u, 0x08192b19u, 0x19190808u, 0x08192b19u, 0x192b2b19u, 0x08192b19u, 0x2b2b082bu, 0x08192b19u,
    0x08081908u, 0x08192b2bu, 0x08190808u, 0x08192b2bu, 0x19080808u, 0x08192b2bu, 0x1919192bu, 0x08192b2bu,
    0x08080808u, 0x082b0808u, 0x0808082bu, 0x082b0808u, 0x08081919u, 0x082b0808u, 0x08082b08u, 0x082b0808u,
    0x08190819u, 0x082b0808u, 0x08191908u, 0x082b0808u, 0x0819192bu, 0x082b0808u, 0x08192b19u, 0x082b0808u,
    0x082b0808u, 0x082b0808u, 0x082b1919u, 0x082b0808u, 0x082b2b2bu, 0x082b0808u, 0x19080819u, 0x082b0808u,
    0x19081908u, 0x082b0808u, 0x19190808u, 0x082b0808u, 0x1919082bu, 0x082b0808u, 0x19191919u, 0x082b0808u,
    0x192b1908u, 0x082b0808u, 0x2b080808u, 0x082b0808u, 0x2b082b2bu, 0x082b0808u, 0x2b191908u, 0x082b0808u,
    0x2b2b2b2bu, 0x082b0808u, 0x08080819u, 0x082b0819u, 0x08081908u, 0x082b0819u, 0x08190808u, 0x082b0819u,
    0x0819082bu, 0x082b0819u, 0x08191919u, 0x082b0819u, 0x082b0819u, 0x082b0819u, 0x19080808u, 0x082b0819u,
    0x1908082bu, 0x082b0819u, 0x19081919u, 0x082b0819u, 0x19190819u, 0x082b0819u, 0x19191908u, 0x082b0819u,
    0x192b0808u, 0x082b0819u, 0x2b080819u, 0x082b0819u, 0x2b081908u, 0x082b0819u, 0x2b190808u, 0x082b0819u,
    0x08080808u, 0x082b082bu, 0x08082b2bu, 0x082b082bu, 0x082b082bu, 0x082b082bu, 0x082b2b08u, 0x082b082bu,
    0x082b2b2bu, 0x082b082bu, 0x19081908u, 0x082b082bu, 0x19190808u, 0x082b082bu, 0x2b082b08u, 0x082b082bu,
    0x2b082b2bu, 0x082b082bu, 0x2b2b2b08u, 0x082b082bu, 0x08080819u, 0x082b1908u, 0x08081908u, 0x082b1908u,
    0x0808192bu, 0x082b1908u, 0x08082b19u, 0x082b1908u, 0x08190808u, 0x082b1908u, 0x08191919u, 0x082b1908u,
    0x08192b08u, 0x082b1908u, 0x082b0819u, 0x082b1908u, 0x082b1908u, 0x082b1908u, 0x19080808u, 0x082b1908u,
    0x1908082bu, 0x082b1908u, 0x19081919u, 0x082b1908u, 0x19082b08u, 0x082b1908u, 0x19190819u, 0x082b1908u,
    0x19191908u, 0x082b1908u, 0x192b0808u, 0x082b1908u, 0x2b080819u, 0x082b1908u, 0x2b081908u, 0x082b1908u,
    0x2b190808u, 0x082b1908u, 0x08080808u, 0x082b1919u, 0x08081919u, 0x082b1919u, 0x08082b08u, 0x082b1919u,
    0x08190819u, 0x082b1919u, 0x08191908u, 0x082b1919u, 0x082b0808u, 0x082b1919u, 0x19080819u, 0x082b1919u,
    0x19081908u, 0x082b1919u, 0x19190808u, 0x082b1919u, 0x192b192bu, 0x082b1919u, 0x2b080808u, 0x082b1919u,
    0x08080819u, 0x082b192bu, 0x08081908u, 0x082b192bu, 0x08190808u, 0x082b192bu, 0x19080808u, 0x082b192bu,
    0x19192b19u, 0x082b192bu, 0x08080808u, 0x082b2b08u, 0x08081919u, 0x082b2b08u, 0x08190819u, 0x082b2b08u,
    0x08191908u, 0x082b2b08u, 0x19080819u, 0x082b2b08u, 0x19081908u, 0x082b2b08u, 0x19190808u, 0x082b2b08u,
    0x2b082b2bu, 0x082b2b08u, 0x2b2b2b2bu, 0x082b2b08u, 0x08080819u, 0x082b2b19u, 0x08081908u, 0x082b2b19u,
    0x08190808u, 0x082b2b19u, 0x2b191919u, 0x082b2b19u, 0x08082b2bu, 0x082b2b2bu, 0x082b082bu, 0x082b2b2bu,
    0x192b1908u, 0x082b2b2bu, 0x2b082b08u, 0x082b2b2bu, 0x2b082b2bu, 0x082b2b2bu, 0x08080819u, 0x19080808u,
    0x08081908u, 0x19080808u, 0x0808192bu, 0x19080808u, 0x08082b19u, 0x19080808u, 0x08190808u, 0x19080808u,
    0x0819082bu, 0x19080808u, 0x08191919u, 0x19080808u, 0x08192b08u, 0x19080808u, 0x08192b2bu, 0x19080808u,
    0x082b0819u, 0x19080808u, 0x082b1908u, 0x19080808u, 0x082b192bu, 0x19080808u, 0x19080808u, 0x19080808u,
    0x1908082bu, 0x19080808u, 0x19081919u, 0x19080808u, 0x19082b08u, 0x19080808u, 0x19082b2bu, 0x19080808u,
    0x19190819u, 0x19080808u, 0x19191908u, 0x19080808u, 0x1919192bu, 0x19080808u, 0x19192b19u, 0x19080808u,
    0x192b0808u, 0x19080808u, 0x192b082bu, 0x19080808u, 0x192b1919u, 0x19080808u, 0x2b080819u, 0x19080808u,
    0x2b081908u, 0x19080808u, 0x2b190808u, 0x19080808u, 0x2b191919u, 0x19080808u, 0x2b192b08u, 0x19080808u,
    0x2b2b0819u, 0x19080808u, 0x2b2b1908u, 0x19080808u, 0x08080808u, 0x19080819u, 0x0808082bu, 0x19080819u,
    0x08081919u, 0x19080819u, 0x08082b08u, 0x19080819u, 0x08190819u, 0x19080819u, 0x08191908u, 0x19080819u,
    0x0819192bu, 0x19080819u, 0x08192b19u, 0x19080819u, 0x082b0808u, 0x19080819u, 0x082b082bu, 0x19080819u,
    0x082b1919u, 0x19080819u, 0x19080819u, 0x19080819u, 0x19081908u, 0x19080819u, 0x1908192bu, 0x19080819u,
    0x19082b19u, 0x19080819u, 0x19190808u, 0x19080819u, 0x1919082bu, 0x19080819u, 0x19191919u, 0x19080819u,
    0x19192b08u, 0x19080819u, 0x192b0819u, 0x19080819u, 0x192b1908u, 0x19080819u, 0x2b080808u, 0x19080819u,
    0x2b08082bu, 0x19080819u, 0x2b081919u, 0x19080819u, 0x2b082b08u, 0x19080819u, 0x2b190819u, 0x19080819u,
    0x2b191908u, 0x19080819u, 0x2b2b0808u, 0x19080819u, 0x08080819u, 0x1908082bu, 0x08081908u, 0x1908082bu,
    0x08190808u, 0x1908082bu, 0x0819082bu, 0x1908082bu, 0x08191919u, 0x1908082bu, 0x08192b08u, 0x1908082bu,
    0x082b1908u, 0x1908082bu, 0x19080808u, 0x1908082bu, 0x19081919u, 0x1908082bu, 0x19082b08u, 0x1908082bu,
    0x19190819u, 0x1908082bu, 0x19191908u, 0x1908082bu, 0x192b0808u, 0x1908082bu, 0x2b080819u, 0x1908082bu,
    0x2b081908u, 0x1908082bu, 0x08080808u, 0x19081908u, 0x0808082bu, 0x19081908u, 0x08081919u, 0x19081908u,
    0x08082b08u, 0x19081908u, 0x08082b2bu, 0x19081908u, 0x08190819u, 0x19081908u, 0x08191908u, 0x19081908u,
    0x0819192bu, 0x19081908u, 0x08192b19u, 0x19081908u, 0x082b0808u, 0x19081908u, 0x082b082bu, 0x19081908u,
    0x082b1919u, 0x19081908u, 0x082b2b08u, 0x19081908u, 0x19080819u, 0x19081908u, 0x19081908u, 0x19081908u,
    0x1908192bu, 0x19081908u, 0x19082b19u, 0x19081908u, 0x19190808u, 0x19081908u, 0x1919082bu, 0x19081908u,
    0x19191919u, 0x19081908u, 0x19192b08u, 0x19081908u, 0x192b0819u, 0x19081908u, 0x192b1908u, 0x19081908u,
    0x2b080808u, 0x19081908u, 0x2b08082bu, 0x19081908u, 0x2b081919u, 0x19081908u, 0x2b082b08u, 0x19081908u,
    0x2b190819u, 0x19081908u, 0x2b191908u, 0x19081908u, 0x2b2b0808u, 0x19081908u, 0x08080819u, 0x19081919u,
    0x08081908u, 0x19081919u, 0x0808192bu, 0x19081919u, 0x08082b19u, 0x19081919u, 0x08190808u, 0x19081919u,
    0x0819082bu, 0x19081919u, 0x08191919u, 0x19081919u, 0x08192b08u, 0x19081919u, 0x082b0819u, 0x19081919u,
    0x082b1908u, 0x19081919u, 0x19080808u, 0x19081919u, 0x1908082bu, 0x19081919u, 0x19081919u, 0x19081919u,
    0x19082b08u, 0x19081919u, 0x19190819u, 0x19081919u, 0x19191908u, 0x19081919u, 0x192b0808u, 0x19081919u,
    0x192b2b2bu, 0x19081919u, 0x2b080819u, 0x19081919u, 0x2b081908u, 0x19081919u, 0x2b190808u, 0x19081919u,
    0x08080808u, 0x1908192bu, 0x0808082bu, 0x1908192bu, 0x08081919u, 0x1908192bu, 0x08082b08u, 0x1908192bu,
    0x08190819u, 0x1908192bu, 0x08191908u, 0x1908192bu, 0x082b0808u, 0x1908192bu, 0x19080819u, 0x1908192bu,
    0x19081908u, 0x1908192bu, 0x19190808u, 0x1908192bu, 0x2b080808u, 0x1908192bu, 0x2b2b1919u, 0x1908192bu,
    0x08080819u, 0x19082b08u, 0x08081908u, 0x19082b08u, 0x08082b19u, 0x19082b08u, 0x08190808u, 0x19082b08u,
    0x0819082bu, 0x19082b08u, 0x08191919u, 0x19082b08u, 0x08192b08u, 0x19082b08u, 0x082b0819u, 0x19082b08u,
    0x082b1908u, 0x19082b08u, 0x19080808u, 0x19082b08u, 0x1908082bu, 0x19082b08u, 0x19081919u, 0x19082b08u,
    0x19082b08u, 0x19082b08u, 0x19190819u, 0x19082b08u, 0x19191908u, 0x19082b08u, 0x192b0808u, 0x19082b08u,
    0x2b081908u, 0x19082b08u, 0x2b190808u, 0x19082b08u, 0x08080808u, 0x19082b19u, 0x0808082bu, 0x19082b19u,
    0x08081919u, 0x19082b19u, 0x08082b08u, 0x19082b19u, 0x08190819u, 0x19082b19u, 0x08191908u, 0x19082b19u,
    0x082b0808u, 0x19082b19u, 0x19080819u, 0x19082b19u, 0x19081908u, 0x19082b19u, 0x19190808u, 0x19082b19u,
    0x2b080808u, 0x19082b19u, 0x2b19192bu, 0x19082b19u, 0x08080819u, 0x19082b2bu, 0x08081908u, 0x19082b2bu,
    0x08190808u, 0x19082b2bu, 0x19080808u, 0x19082b2bu, 0x08080808u, 0x19190808u, 0x0808082bu, 0x19190808u,
    0x08081919u, 0x19190808u, 0x08082b08u, 0x19190808u, 0x08190819u, 0x19190808u, 0x08191908u, 0x19190808u,
    0x0819192bu, 0x19190808u, 0x08192b19u, 0x19190808u, 0x082b0808u, 0x19190808u, 0x082b082bu, 0x19190808u,
    0x082b1919u, 0x19190808u, 0x082b2b08u, 0x19190808u, 0x19080819u, 0x19190808u, 0x19081908u, 0x19190808u,
    0x1908192bu, 0x19190808u, 0x19082b19u, 0x19190808u, 0x19190808u, 0x19190808u, 0x1919082bu, 0x19190808u,
    0x19191919u, 0x19190808u, 0x19192b08u, 0x19190808u, 0x192b0819u, 0x19190808u, 0x192b1908u, 0x19190808u,
    0x2b080808u, 0x19190808u, 0x2b08082bu, 0x19190808u, 0x2b081919u, 0x19190808u, 0x2b082b08u, 0x19190808u,
    0x2b190819u, 0x19190808u, 0x2b191908u, 0x19190808u, 0x08080819u, 0x19190819u, 0x08081908u, 0x19190819u,
    0x0808192bu, 0x19190819u, 0x08082b19u, 0x19190819u, 0x08190808u, 0x19190819u, 0x0819082bu, 0x19190819u,
    0x08191919u, 0x19190819u, 0x08192b08u, 0x19190819u, 0x082b0819u, 0x19190819u, 0x082b1908u, 0x19190819u,
    0x19080808u, 0x19190819u, 0x1908082bu, 0x19190819u, 0x19081919u, 0x19190819u, 0x19082b08u, 0x19190819u,
    0x19190819u, 0x19190819u, 0x19191908u, 0x19190819u, 0x192b0808u, 0x19190819u, 0x2b080819u, 0x19190819u,
    0x2b081908u, 0x19190819u, 0x2b190808u, 0x19190819u, 0x08080808u, 0x1919082bu, 0x08081919u, 0x1919082bu,
    0x08082b08u, 0x1919082bu, 0x08190819u, 0x1919082bu, 0x08191908u, 0x1919082bu, 0x082b0808u, 0x1919082bu,
    0x19080819u, 0x1919082bu, 0x19081908u, 0x1919082bu, 0x19190808u, 0x1919082bu, 0x192b2b19u, 0x1919082bu,
    0x2b080808u, 0x1919082bu, 0x08080819u, 0x19191908u, 0x08081908u, 0x19191908u, 0x0808192bu, 0x19191908u,
    0x08082b19u, 0x19191908u, 0x08190808u, 0x19191908u, 0x0819082bu, 0x19191908u, 0x08191919u, 0x19191908u,
    0x08192b08u, 0x19191908u, 0x082b0819u, 0x19191908u, 0x082b1908u, 0x19191908u, 0x19080808u, 0x19191908u,
    0x1908082bu, 0x19191908u, 0x19081919u, 0x19191908u, 0x19082b08u, 0x19191908u, 0x19190819u, 0x19191908u,
    0x19191908u, 0x19191908u, 0x192b0808u, 0x19191908u, 0x2b080819u, 0x19191908u, 0x2b081908u, 0x19191908u,
    0x2b190808u, 0x19191908u, 0x08080808u, 0x19191919u, 0x0808082bu, 0x19191919u, 0x08081919u, 0x19191919u,
    0x08082b08u, 0x19191919u, 0x08190819u, 0x19191919u, 0x08191908u, 0x19191919u, 0x082b0808u, 0x19191919u,
    0x19080819u, 0x19191919u, 0x19081908u, 0x19191919u, 0x19190808u, 0x19191919u, 0x2b080808u, 0x19191919u,
    0x08080819u, 0x1919192bu, 0x08081908u, 0x1919192bu, 0x08190808u, 0x1919192bu, 0x082b192bu, 0x1919192bu,
    0x19080808u, 0x1919192bu, 0x08080808u, 0x19192b08u, 0x0808082bu, 0x19192b08u, 0x08081919u, 0x19192b08u,
    0x08082b08u, 0x19192b08u, 0x08190819u, 0x19192b08u, 0x08191908u, 0x19192b08u, 0x082b0808u, 0x19192b08u,
    0x19080819u, 0x19192b08u, 0x19081908u, 0x19192b08u, 0x19190808u, 0x19192b08u, 0x19192b2bu, 0x19192b08u,
    0x2b080808u, 0x19192b08u, 0x08080819u, 0x19192b19u, 0x08081908u, 0x19192b19u, 0x08190808u, 0x19192b19u,
    0x19080808u, 0x19192b19u, 0x08080808u, 0x19192b2bu, 0x08192b19u, 0x19192b2bu, 0x2b081919u, 0x19192b2bu,
    0x2b2b2b08u, 0x19192b2bu, 0x08080819u, 0x192b0808u, 0x08081908u, 0x192b0808u, 0x0808192bu, 0x192b0808u,
    0x08190808u, 0x192b0808u, 0x0819082bu, 0x192b0808u, 0x08191919u, 0x192b0808u, 0x08192b08u, 0x192b0808u,
    0x082b0819u, 0x192b0808u, 0x082b1908u, 0x192b0808u, 0x19080808u, 0x192b0808u, 0x19081919u, 0x192b0808u,
    0x19082b08u, 0x192b0808u, 0x19190819u, 0x192b0808u, 0x19191908u, 0x192b0808u, 0x192b0808u, 0x192b0808u,
    0x2b081908u, 0x192b0808u, 0x2b190808u, 0x192b0808u, 0x08080808u, 0x192b0819u, 0x0808082bu, 0x192b0819u,
    0x08081919u, 0x192b0819u, 0x08082b08u, 0x192b0819u, 0x08190819u, 0x192b0819u, 0x08191908u, 0x192b0819u,
    0x082b0808u, 0x192b0819u, 0x19080819u, 0x192b0819u, 0x19081908u, 0x192b0819u, 0x19190808u, 0x192b0819u,
    0x2b080808u, 0x192b0819u, 0x2b192b19u, 0x192b0819u, 0x08081908u, 0x192b082bu, 0x08190808u, 0x192b082bu,
    0x19080808u, 0x192b082bu, 0x1919192bu, 0x192b082bu, 0x2b2b0819u, 0x192b082bu, 0x08080808u, 0x192b1908u,
    0x08081919u, 0x192b1908u, 0x08082b08u, 0x192b1908u, 0x08190819u, 0x192b1908u, 0x08191908u, 0x192b1908u,
    0x082b0808u, 0x192b1908u, 0x19080819u, 0x192b1908u, 0x19081908u, 0x192b1908u, 0x19190808u, 0x192b1908u,
    0x2b080808u, 0x192b1908u, 0x08080819u, 0x192b1919u, 0x08081908u, 0x192b1919u, 0x08190808u, 0x192b1919u,
    0x19080808u, 0x192b1919u, 0x19082b2bu, 0x192b1919u, 0x192b2b08u, 0x192b1919u, 0x2b19082bu, 0x192b1919u,
    0x08080808u, 0x192b192bu, 0x2b191908u, 0x192b192bu, 0x08080819u, 0x192b2b08u, 0x08081908u, 0x192b2b08u,
    0x08190808u, 0x192b2b08u, 0x192b1919u, 0x192b2b08u, 0x2b192b08u, 0x192b2b08u, 0x08080808u, 0x192b2b19u,
    0x082b2b2bu, 0x192b2b19u, 0x1908082bu, 0x192b2b2bu, 0x2b2b0819u, 0x192b2b2bu, 0x08080808u, 0x2b080808u,
    0x0808082bu, 0x2b080808u, 0x08081919u, 0x2b080808u, 0x08082b08u, 0x2b080808u, 0x08190819u, 0x2b080808u,
    0x08191908u, 0x2b080808u, 0x08192b19u, 0x2b080808u, 0x082b0808u, 0x2b080808u, 0x082b1919u, 0x2b080808u,
    0x19080819u, 0x2b080808u, 0x19081908u, 0x2b080808u, 0x19190808u, 0x2b080808u, 0x1919082bu, 0x2b080808u,
    0x19191919u, 0x2b080808u, 0x19192b08u, 0x2b080808u, 0x192b0819u, 0x2b080808u, 0x2b080808u, 0x2b080808u,
    0x2b081919u, 0x2b080808u, 0x2b190819u, 0x2b080808u, 0x2b191908u, 0x2b080808u, 0x08080819u, 0x2b080819u,
    0x08081908u, 0x2b080819u, 0x08082b19u, 0x2b080819u, 0x08190808u, 0x2b080819u, 0x0819082bu, 0x2b080819u,
    0x08191919u, 0x2b080819u, 0x08192b08u, 0x2b080819u, 0x082b0819u, 0x2b080819u, 0x082b1908u, 0x2b080819u,
    0x19080808u, 0x2b080819u, 0x1908082bu, 0x2b080819u, 0x19081919u, 0x2b080819u, 0x19082b08u, 0x2b080819u,
    0x19190819u, 0x2b080819u, 0x19191908u, 0x2b080819u, 0x2b080819u, 0x2b080819u, 0x2b081908u, 0x2b080819u,
    0x2b190808u, 0x2b080819u, 0x2b2b2b19u, 0x2b080819u, 0x08080808u, 0x2b08082bu, 0x08081919u, 0x2b08082bu,
    0x08082b2bu, 0x2b08082bu, 0x08190819u, 0x2b08082bu, 0x08191908u, 0x2b08082bu, 0x19080819u, 0x2b08082bu,
    0x19081908u, 0x2b08082bu, 0x19190808u, 0x2b08082bu, 0x08080819u, 0x2b081908u, 0x08081908u, 0x2b081908u,
    0x0808192bu, 0x2b081908u, 0x08082b19u, 0x2b081908u, 0x08190808u, 0x2b081908u, 0x0819082bu, 0x2b081908u,
    0x08191919u, 0x2b081908u, 0x08192b08u, 0x2b081908u, 0x082b0819u, 0x2b081908u, 0x19080808u, 0x2b081908u,
    0x1908082bu, 0x2b081908u, 0x19081919u, 0x2b081908u, 0x19082b08u, 0x2b081908u, 0x19190819u, 0x2b081908u,
    0x19191908u, 0x2b081908u, 0x192b0808u, 0x2b081908u, 0x2b080819u, 0x2b081908u, 0x2b081908u, 0x2b081908u,
    0x2b190808u, 0x2b081908u, 0x08080808u, 0x2b081919u, 0x0808082bu, 0x2b081919u, 0x08081919u, 0x2b081919u,
    0x08082b08u, 0x2b081919u, 0x08190819u, 0x2b081919u, 0x08191908u, 0x2b081919u, 0x082b0808u, 0x2b081919u,
    0x19080819u, 0x2b081919u, 0x19081908u, 0x2b081919u, 0x19190808u, 0x2b081919u, 0x2b080808u, 0x2b081919u,
    0x2b082b2bu, 0x2b081919u, 0x08080819u, 0x2b08192bu, 0x08081908u, 0x2b08192bu, 0x08190808u, 0x2b08192bu,
    0x082b2b19u, 0x2b08192bu, 0x19080808u, 0x2b08192bu, 0x08080808u, 0x2b082b08u, 0x08081919u, 0x2b082b08u,
    0x08190819u, 0x2b082b08u, 0x08191908u, 0x2b082b08u, 0x19080819u, 0x2b082b08u, 0x19081908u, 0x2b082b08u,
    0x19190808u, 0x2b082b08u, 0x2b2b082bu, 0x2b082b08u, 0x08080819u, 0x2b082b19u, 0x08081908u, 0x2b082b19u,
    0x19080808u, 0x2b082b19u, 0x192b1919u, 0x2b082b19u, 0x082b082bu, 0x2b082b2bu, 0x19192b08u, 0x2b082b2bu,
    0x19192b2bu, 0x2b082b2bu, 0x2b08082bu, 0x2b082b2bu, 0x2b2b082bu, 0x2b082b2bu, 0x08080819u, 0x2b190808u,
    0x08081908u, 0x2b190808u, 0x08082b19u, 0x2b190808u, 0x08190808u, 0x2b190808u, 0x0819082bu, 0x2b190808u,
    0x08191919u, 0x2b190808u, 0x08192b08u, 0x2b190808u, 0x082b1908u, 0x2b190808u, 0x19080808u, 0x2b190808u,
    0x1908082bu, 0x2b190808u, 0x19081919u, 0x2b190808u, 0x19082b08u, 0x2b190808u, 0x19190819u, 0x2b190808u,
    0x19191908u, 0x2b190808u, 0x192b0808u, 0x2b190808u, 0x2b080819u, 0x2b190808u, 0x2b081908u, 0x2b190808u,
    0x2b190808u, 0x2b190808u, 0x08080808u, 0x2b190819u, 0x08081919u, 0x2b190819u, 0x08190819u, 0x2b190819u,
    0x08191908u, 0x2b190819u, 0x19080819u, 0x2b190819u, 0x19081908u, 0x2b190819u, 0x19190808u, 0x2b190819u,
    0x19192b2bu, 0x2b190819u, 0x08080819u, 0x2b19082bu, 0x08081908u, 0x2b19082bu, 0x08190808u, 0x2b19082bu,
    0x19080808u, 0x2b19082bu, 0x2b2b192bu, 0x2b19082bu, 0x08080808u, 0x2b191908u, 0x0808082bu, 0x2b191908u,
    0x08081919u, 0x2b191908u, 0x08082b08u, 0x2b191908u, 0x08190819u, 0x2b191908u, 0x08191908u, 0x2b191908u,
    0x082b0808u, 0x2b191908u, 0x19080819u, 0x2b191908u, 0x19081908u, 0x2b191908u, 0x19190808u, 0x2b191908u,
    0x2b080808u, 0x2b191908u, 0x2b19192bu, 0x2b191908u, 0x08080819u, 0x2b191919u, 0x08081908u, 0x2b191919u,
    0x08190808u, 0x2b191919u, 0x19080808u, 0x2b191919u, 0x2b192b08u, 0x2b191919u, 0x2b2b0819u, 0x2b191919u,
    0x08080808u, 0x2b19192bu, 0x1908192bu, 0x2b19192bu, 0x192b1908u, 0x2b19192bu, 0x08080819u, 0x2b192b08u,
    0x08081908u, 0x2b192b08u, 0x08190808u, 0x2b192b08u, 0x082b192bu, 0x2b192b08u, 0x19080808u, 0x2b192b08u,
    0x2b2b2b19u, 0x2b192b08u, 0x08080808u, 0x2b192b19u, 0x19082b19u, 0x2b192b19u, 0x1919082bu, 0x2b192b19u,
    0x2b190808u, 0x2b192b2bu, 0x08080808u, 0x2b2b0808u, 0x08081919u, 0x2b2b0808u, 0x08082b2bu, 0x2b2b0808u,
    0x08191908u, 0x2b2b0808u, 0x082b082bu, 0x2b2b0808u, 0x082b2b2bu, 0x2b2b0808u, 0x19080819u, 0x2b2b0808u,
    0x19081908u, 0x2b2b0808u, 0x19190808u, 0x2b2b0808u, 0x2b2b082bu, 0x2b2b0808u, 0x2b2b2b2bu, 0x2b2b0808u,
    0x19080808u, 0x2b2b0819u, 0x192b1919u, 0x2b2b0819u, 0x0808082bu, 0x2b2b082bu, 0x08082b2bu, 0x2b2b082bu,
    0x082b082bu, 0x2b2b082bu, 0x082b2b08u, 0x2b2b082bu, 0x082b2b2bu, 0x2b2b082bu, 0x2b08082bu, 0x2b2b082bu,
    0x2b082b08u, 0x2b2b082bu, 0x2b082b2bu, 0x2b2b082bu, 0x2b2b2b08u, 0x2b2b082bu, 0x08080819u, 0x2b2b1908u,
    0x08081908u, 0x2b2b1908u, 0x08190808u, 0x2b2b1908u, 0x19080808u, 0x2b2b1908u, 0x2b082b19u, 0x2b2b1908u,
    0x2b2b1908u, 0x2b2b1908u, 0x08080808u, 0x2b2b1919u, 0x08192b19u, 0x2b2b1919u, 0x19190819u, 0x2b2b192bu,
    0x08082b2bu, 0x2b2b2b08u, 0x082b2b08u, 0x2b2b2b08u, 0x2b2b082bu, 0x2b2b2b08u, 0x19191908u, 0x2b2b2b19u,
    0x2b08192bu, 0x2b2b2b19u, 0x08082b08u, 0x2b2b2b2bu, 0x08082b2bu, 0x2b2b2b2bu, 0x082b0808u, 0x2b2b2b2bu,
    0x082b082bu, 0x2b2b2b2bu, 0x082b2b08u, 0x2b2b2b2bu, 0x2b082b08u, 0x2b2b2b2bu, 0x2b2b2b2bu, 0x2b2b2b2bu,
    0x04040404u, 0x04040414u, 0x04040424u, 0x04040c0cu, 0x04040c1cu, 0x04040c3eu, 0x04041404u, 0x04041414u,
    0x04041c0cu, 0x04042414u, 0x04043e1cu, 0x04043e2cu, 0x040c040cu, 0x040c041cu, 0x040c0c04u, 0x040c0c14u,
    0x040c140cu, 0x040c142cu, 0x040c1c04u, 0x040c1c14u, 0x040c240cu, 0x040c2c24u, 0x040c3e04u, 0x04140404u,
    0x04140414u, 0x04140424u, 0x04140c0cu, 0x04141404u, 0x04141414u, 0x04141c0cu, 0x04141c1cu, 0x04141c3eu,
    0x04142c0cu, 0x04142c3eu, 0x04143e2cu, 0x041c040cu, 0x041c043eu, 0x041c0c04u, 0x041c0c14u, 0x041c142cu,
    0x041c3e04u, 0x04240c1cu, 0x04241c3eu, 0x04242424u, 0x04242c3eu, 0x04243e1cu, 0x04243e2cu, 0x042c040cu,
    0x042c043eu, 0x042c1c14u, 0x042c2c14u, 0x04341c2cu, 0x04343424u, 0x043e0c04u, 0x043e0c24u, 0x043e0c34u,
    0x043e241cu, 0x043e340cu, 0x0c04040cu, 0x0c04041cu, 0x0c040c04u, 0x0c040c14u, 0x0c04140cu, 0x0c04141cu,
    0x0c041c04u, 0x0c041c14u, 0x0c041c24u, 0x0c04243eu, 0x0c042c04u, 0x0c0c0404u, 0x0c0c0414u, 0x0c0c0c0cu,
    0x0c0c1404u, 0x0c0c1414u, 0x0c14040cu, 0x0c14041cu, 0x0c140c04u, 0x0c140c14u, 0x0c14140cu, 0x0c141c04u,
    0x0c143e14u, 0x0c1c0404u, 0x0c1c0414u, 0x0c1c1404u, 0x0c1c1c0cu, 0x0c1c2434u, 0x0c1c3434u, 0x0c24040cu,
    0x0c24042cu, 0x0c242c04u, 0x0c2c1404u, 0x0c2c1424u, 0x0c2c2434u, 0x0c2c3e0cu, 0x0c34042cu, 0x0c3e1414u,
    0x0c3e2404u, 0x14040404u, 0x14040414u, 0x14040c0cu, 0x14040c1cu, 0x14041404u, 0x14041414u, 0x14041434u,
    0x14041c0cu, 0x14042414u, 0x140c040cu, 0x140c041cu, 0x140c042cu, 0x140c0c04u, 0x140c0c14u, 0x140c140cu,
    0x140c1c04u, 0x140c341cu, 0x140c343eu, 0x140c3e04u, 0x14140404u, 0x14140414u, 0x14140c0cu, 0x14140c3eu,
    0x14141404u, 0x14141414u, 0x14141c3eu, 0x14142404u, 0x14142c2cu, 0x141c040cu, 0x141c0c04u, 0x141c0c24u,
    0x141c3e04u, 0x141c3e24u, 0x14241c2cu, 0x14242c1cu, 0x142c041cu, 0x142c143eu, 0x142c240cu, 0x142c3e24u,
    0x143e040cu, 0x143e041cu, 0x143e0c34u, 0x143e242cu, 0x1c04040cu, 0x1c040c04u, 0x1c040c14u, 0x1c04140cu,
    0x1c04141cu, 0x1c042c04u, 0x1c04342cu, 0x1c043e14u, 0x1c0c0404u, 0x1c0c0414u, 0x1c0c1404u, 0x1c0c1c0cu,
    0x1c0c2424u, 0x1c0c2434u, 0x1c14040cu, 0x1c14041cu, 0x1c140c04u, 0x1c14142cu, 0x1c142c14u, 0x1c143e14u,
    0x1c1c0c0cu, 0x1c1c1c1cu, 0x1c241c04u, 0x1c24243eu, 0x1c243e14u, 0x1c2c0404u, 0x1c2c0434u, 0x1c2c1414u,
    0x1c2c2c2cu, 0x1c340c24u, 0x1c341c34u, 0x1c34341cu, 0x1c3e1c1cu, 0x1c3e3404u, 0x24040424u, 0x24040c3eu,
    0x24041c2cu, 0x24041c3eu, 0x24042c1cu, 0x24042c3eu, 0x240c3e24u, 0x24141404u, 0x24141c3eu, 0x24142404u,
    0x24143404u, 0x24143434u, 0x241c043eu, 0x241c242cu, 0x24240424u, 0x24242c0cu, 0x24243424u, 0x242c142cu,
    0x242c241cu, 0x242c3e04u, 0x243e042cu, 0x243e0c04u, 0x243e0c14u, 0x243e1c04u, 0x2c040c14u, 0x2c04240cu,
    0x2c043e04u, 0x2c0c0404u, 0x2c0c0434u, 0x2c0c1434u, 0x2c0c2c2cu, 0x2c140c24u, 0x2c141c14u, 0x2c143e14u,
    0x2c1c0414u, 0x2c1c2c1cu, 0x2c240c04u, 0x2c24141cu, 0x2c24143eu, 0x2c243e14u, 0x2c2c0414u, 0x2c2c1c0cu,
    0x2c342c04u, 0x2c3e1424u, 0x2c3e2414u, 0x34041424u, 0x34042424u, 0x34042434u, 0x34043424u, 0x340c140cu,
    0x340c340cu, 0x34140c3eu, 0x34143424u, 0x341c1c04u, 0x341c1c34u, 0x34242424u, 0x342c042cu, 0x342c2c14u,
    0x34341c1cu, 0x343e041cu, 0x343e140cu, 0x3e04041cu, 0x3e04042cu, 0x3e04043eu, 0x3e040c04u, 0x3e041c14u,
    0x3e042c14u, 0x3e0c1434u, 0x3e0c2404u, 0x3e140c14u, 0x3e14242cu, 0x3e142c14u, 0x3e1c0404u, 0x3e1c0c2cu,
    0x3e1c1c1cu, 0x3e1c3404u, 0x3e24140cu, 0x3e24240cu, 0x3e2c0404u, 0x3e2c0414u, 0x3e2c1424u, 0x3e341c04u,
    0x01010101u, 0x01010103u, 0x01010105u, 0x0101010bu, 0x0101010fu, 0x01010301u, 0x01010303u, 0x01010305u,
    0x01010309u, 0x0101030du, 0x01010501u, 0x01010503u, 0x0101050bu, 0x01010707u, 0x01010901u, 0x01010905u,
    0x0101090bu, 0x0101090fu, 0x01010b03u, 0x01010b07u, 0x01010d01u, 0x01010d05u, 0x01010f03u, 0x01010f09u,
    0x01010f0fu, 0x01030101u, 0x01030103u, 0x01030105u, 0x01030109u, 0x01030301u, 0x01030303u, 0x0103030bu,
    0x01030501u, 0x01030507u, 0x0103050fu, 0x01030703u, 0x0103070bu, 0x01030909u, 0x01030d03u, 0x01030d0bu,
    0x01030f05u, 0x01050101u, 0x01050103u, 0x0105010bu, 0x0105010fu, 0x01050301u, 0x01050307u, 0x0105030du,
    0x01050503u, 0x0105050bu, 0x01050701u, 0x01050709u, 0x01050905u, 0x0105090bu, 0x0105090fu, 0x01050b03u,
    0x01050b07u, 0x01050f01u, 0x01050f07u, 0x01070107u, 0x01070303u, 0x0107030bu, 0x01070501u, 0x01070505u,
    0x01070703u, 0x01070707u, 0x0107070du, 0x01070909u, 0x01070b01u, 0x01070b05u, 0x01070d0fu, 0x01070f03u,
    0x01070f0bu, 0x01090101u, 0x01090307u, 0x0109030fu, 0x01090503u, 0x01090509u, 0x01090705u, 0x01090901u,
    0x01090907u, 0x01090b03u, 0x01090f01u, 0x010b0105u, 0x010b0109u, 0x010b0501u, 0x010b0505u, 0x010b050du,
    0x010b0707u, 0x010b0903u, 0x010b090bu, 0x010b090fu, 0x010b0d0du, 0x010b0f07u, 0x010d010du, 0x010d0303u,
    0x010d0307u, 0x010d0703u, 0x010d0b05u, 0x010d0f03u, 0x010f0101u, 0x010f0105u, 0x010f0109u, 0x010f0501u,
    0x010f0505u, 0x010f050du, 0x010f0707u, 0x010f0b01u, 0x010f0b09u, 0x03010101u, 0x03010103u, 0x03010105u,
    0x03010109u, 0x03010301u, 0x03010303u, 0x03010307u, 0x0301030bu, 0x0301030fu, 0x03010501u, 0x03010505u,
    0x03010703u, 0x03010709u, 0x0301070du, 0x03010b09u, 0x03010b0du, 0x03010d03u, 0x03010f05u, 0x03030101u,
    0x03030103u, 0x03030107u, 0x0303010du, 0x03030301u, 0x03030309u, 0x03030503u, 0x03030701u, 0x03030707u,
    0x03030903u, 0x03030b01u, 0x03030b05u, 0x03030f01u, 0x03030f0du, 0x03050101u, 0x03050305u, 0x0305030bu,
    0x0305030fu, 0x03050501u, 0x03050509u, 0x03050705u, 0x03050901u, 0x03050907u, 0x03050b0bu, 0x03050d01u,
    0x03050f05u, 0x03070103u, 0x03070109u, 0x0307010fu, 0x03070301u, 0x03070307u, 0x03070503u, 0x0307050fu,
    0x03070701u, 0x03070709u, 0x03070903u, 0x03070d05u, 0x03070f01u, 0x03090107u, 0x0309010bu, 0x03090305u,
    0x03090309u, 0x03090703u, 0x03090707u, 0x03090905u, 0x0309090du, 0x03090b01u, 0x03090b09u, 0x030b0103u,
    0x030b0301u, 0x030b0307u, 0x030b0503u, 0x030b0701u, 0x030b0705u, 0x030b0b03u, 0x030d0501u, 0x030d0509u,
    0x030d050fu, 0x030d0909u, 0x030d090du, 0x030f0103u, 0x030f0107u, 0x030f0301u, 0x030f0305u, 0x030f0503u,
    0x030f070bu, 0x030f0903u, 0x030f0d05u, 0x030f0f01u, 0x05010101u, 0x05010103u, 0x05010107u, 0x0501010bu,
    0x0501010fu, 0x05010301u, 0x05010305u, 0x05010309u, 0x0501030du, 0x05010503u, 0x05010507u, 0x0501050fu,
    0x05010701u, 0x05010705u, 0x05010903u, 0x05010907u, 0x0501090bu, 0x05010b01u, 0x05010b05u, 0x05010d0fu,
    0x05010f01u, 0x05010f07u, 0x05010f0bu, 0x05030101u, 0x05030105u, 0x05030301u, 0x05030307u, 0x0503030fu,
    0x05030505u, 0x0503050bu, 0x05030703u, 0x05030709u, 0x05030905u, 0x05030b03u, 0x05050103u, 0x05050109u,
    0x0505010fu, 0x05050503u, 0x05050507u, 0x05050701u, 0x0505070fu, 0x05050903u, 0x05050b07u, 0x05050b0fu,
    0x05050f03u, 0x05050f09u, 0x05070101u, 0x05070105u, 0x0507010bu, 0x05070303u, 0x05070505u, 0x05070509u,
    0x05070703u, 0x05070707u, 0x05070905u, 0x05070b01u, 0x05070d0du, 0x05090103u, 0x0509010fu, 0x05090501u,
    0x05090507u, 0x05090705u, 0x0509070bu, 0x05090903u, 0x05090f05u, 0x05090f0bu, 0x050b0109u, 0x050b0303u,
    0x050b0505u, 0x050b070fu, 0x050b0901u, 0x050b0b07u, 0x050b0f01u, 0x050d0101u, 0x050d0105u, 0x050d010fu,
    0x050d0503u, 0x050d0b0bu, 0x050d0d03u, 0x050f010bu, 0x050f0303u, 0x050f050du, 0x050f0701u, 0x050f0907u,
    0x050f0b01u, 0x07010105u, 0x07010303u, 0x07010307u, 0x0701030bu, 0x0701030fu, 0x07010505u, 0x07010703u,
    0x07010707u, 0x0701070bu, 0x07010905u, 0x07010909u, 0x0701090fu, 0x07010b03u, 0x07010d07u, 0x07010f03u,
    0x07030103u, 0x07030107u, 0x0703010bu, 0x07030309u, 0x07030503u, 0x07030507u, 0x07030901u, 0x07030d01u,
    0x07030f05u, 0x07030f0du, 0x07050101u, 0x07050305u, 0x07050501u, 0x07050705u, 0x07050709u, 0x07050b01u,
    0x07070103u, 0x07070301u, 0x07070309u, 0x07070503u, 0x07070507u, 0x0707050fu, 0x07070701u, 0x07070903u,
    0x07070907u, 0x0707090fu, 0x07070b0bu, 0x07070f07u, 0x07090107u, 0x07090303u, 0x0709030du, 0x07090505u,
    0x07090703u, 0x07090b05u, 0x07090d01u, 0x07090d09u, 0x070b0103u, 0x070b0301u, 0x070b0305u, 0x070b050bu,
    0x070b0705u, 0x070b0909u, 0x070b0b0du, 0x070b0f07u, 0x070d030du, 0x070d0903u, 0x070f0103u, 0x070f0107u,
    0x070f0501u, 0x070f0505u, 0x070f070bu, 0x09010101u, 0x09010109u, 0x09010305u, 0x09010501u, 0x09010509u,
    0x0901050fu, 0x09010705u, 0x09010903u, 0x09010b01u, 0x09010f01u, 0x09030105u, 0x0903010fu, 0x09030303u,
    0x09030307u, 0x09030505u, 0x09030701u, 0x0903070bu, 0x09030907u, 0x09030b03u, 0x09030b0bu, 0x09050103u,
    0x09050107u, 0x09050301u, 0x0905030bu, 0x09050503u, 0x09050707u, 0x09050901u, 0x09050b0fu, 0x09050d05u,
    0x09050f01u, 0x09070109u, 0x09070303u, 0x09070307u, 0x09070501u, 0x09070505u, 0x09070703u, 0x0907070bu,
    0x09090101u, 0x09090105u, 0x09090509u, 0x0909070fu, 0x09090901u, 0x09090f03u, 0x090b010bu, 0x090b010fu,
    0x090b0503u, 0x090b0d05u, 0x090d0307u, 0x090d0709u, 0x090d0d01u, 0x090f0301u, 0x090f030bu, 0x090f0701u,
    0x090f0907u, 0x090f0b03u, 0x0b010105u, 0x0b010301u, 0x0b010309u, 0x0b010505u, 0x0b010901u, 0x0b010909u,
    0x0b01090fu, 0x0b010b05u, 0x0b010d0du, 0x0b010f09u, 0x0b030103u, 0x0b030107u, 0x0b03010bu, 0x0b030305u,
    0x0b030503u, 0x0b030705u, 0x0b030f05u, 0x0b050101u, 0x0b050303u, 0x0b050507u, 0x0b050701u, 0x0b05070du,
    0x0b050b07u, 0x0b070105u, 0x0b07010fu, 0x0b070301u, 0x0b07050fu, 0x0b070909u, 0x0b070b03u, 0x0b070d0bu,
    0x0b070f07u, 0x0b090103u, 0x0b090109u, 0x0b090501u, 0x0b090705u, 0x0b09090du, 0x0b0b0305u, 0x0b0b050du,
    0x0b0b0b03u, 0x0b0b0b07u, 0x0b0d0905u, 0x0b0f0105u, 0x0b0f0109u, 0x0b0f0505u, 0x0d010303u, 0x0d010307u,
    0x0d01030bu, 0x0d010703u, 0x0d010707u, 0x0d010d01u, 0x0d030101u, 0x0d030501u, 0x0d03050fu, 0x0d030d09u,
    0x0d050305u, 0x0d050709u, 0x0d050905u, 0x0d050b0bu, 0x0d050d05u, 0x0d050f01u, 0x0d070101u, 0x0d070309u,
    0x0d070503u, 0x0d070901u, 0x0d09050bu, 0x0d090907u, 0x0d090d05u, 0x0d0b0101u, 0x0d0b0107u, 0x0d0b0709u,
    0x0d0b0d01u, 0x0d0d010bu, 0x0d0d0901u, 0x0d0f0303u, 0x0d0f0307u, 0x0f010101u, 0x0f010109u, 0x0f01010fu,
    0x0f010501u, 0x0f010505u, 0x0f01070du, 0x0f010901u, 0x0f010b09u, 0x0f010d05u, 0x0f030105u, 0x0f030303u,
    0x0f030509u, 0x0f030907u, 0x0f03090bu, 0x0f050103u, 0x0f050109u, 0x0f050301u, 0x0f05030du, 0x0f050503u,
    0x0f050701u, 0x0f050b03u, 0x0f070105u, 0x0f070705u, 0x0f07070bu, 0x0f070b07u, 0x0f090103u, 0x0f09010bu,
    0x0f090307u, 0x0f090501u, 0x0f090b01u, 0x0f0b0505u, 0x0f0b0905u, 0x0f0d0105u, 0x0f0d0703u, 0x0f0f0101u,
    0x03828100u, 0x87060584u, 0x8b0a0988u, 0x0f8e8d0cu, 0x93121190u, 0x17969514u, 0x1b9a9918u, 0x9f1e1d9cu,
    0xa32221a0u, 0x27a6a524u, 0x2baaa928u, 0xaf2e2dacu, 0x33b2b130u, 0xb73635b4u, 0xbb3a39b8u, 0x3fbebd3cu,
    0xc34241c0u, 0x47c6c544u, 0x4bcac948u, 0xcf4e4dccu, 0x53d2d150u, 0xd75655d4u, 0xdb5a59d8u, 0x5fdedd5cu,
    0x63e2e160u, 0xe76665e4u, 0xeb6a69e8u, 0x6feeed6cu, 0xf37271f0u, 0x77f6f574u, 0x7bfaf978u, 0xff7e7dfcu,
};

static const int8_t g_kvalues_iq4nl[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

const uint32_t *qwen4_type_grid_table(size_t *out_u32_count) {
    if (out_u32_count) *out_u32_count = QWEN4_GRID_TOTAL_U32;
    return g_ggml_grids;
}

const int8_t *qwen4_type_iq4nl_table(void) {
    return g_kvalues_iq4nl;
}

static inline float qwen4_fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {
            float v = ldexpf((float)m, -24);
            return s ? -v : v;
        }
    } else if (e == 31) {
        bits = s | 0x7f800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static float qwen4_bf16_to_f32(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static uint16_t rd_le16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t rd_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static float rd_le_f32(const uint8_t *p) {
    uint32_t bits = rd_le32(p);
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0fu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)    | ((q[j]     >> 6) << 4));
    }
}

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
#define QWEN4_TARGET_SIMD __attribute__((target_clones("default","avx2,fma")))
#else
#define QWEN4_TARGET_SIMD
#endif

QWEN4_TARGET_SIMD
int qwen4_dequant_row_f32(uint32_t type, const uint8_t *src, float *dst, int64_t n) {
    int be = qwen4_type_block_elems(type);
    int bb = qwen4_type_block_bytes(type);
    if (be <= 0 || bb <= 0 || n < 0 || (n % be) != 0) return 1;
    if (n == 0) return 0;
    if (!src || !dst) return 1;

    int64_t nb = n / be;
    const uint8_t *ksigns = (const uint8_t *)(g_ggml_grids + QWEN4_GRID_OFF_KSIGNS);

    switch (type) {
        case QWEN4_GGML_F32:
            for (int64_t i = 0; i < n; i++) dst[i] = rd_le_f32(src + i * 4);
            return 0;
        case QWEN4_GGML_F16:
            for (int64_t i = 0; i < n; i++) dst[i] = qwen4_fp16_to_f32(rd_le16(src + i * 2));
            return 0;
        case QWEN4_GGML_BF16:
            for (int64_t i = 0; i < n; i++) dst[i] = qwen4_bf16_to_f32(rd_le16(src + i * 2));
            return 0;
        case QWEN4_GGML_Q8_0:
            for (int64_t i = 0; i < nb; i++) {
                const uint8_t *b = src + i * 34;
                float d = qwen4_fp16_to_f32(rd_le16(b));
                for (int j = 0; j < 32; j++) dst[i * 32 + j] = (float)((int8_t)b[2 + j]) * d;
            }
            return 0;
        case QWEN4_GGML_Q4_0:
            for (int64_t i = 0; i < nb; i++) {
                const uint8_t *b = src + i * 18;
                float d = qwen4_fp16_to_f32(rd_le16(b));
                for (int j = 0; j < 16; j++) {
                    dst[i * 32 + j]      = (float)((int)(b[2 + j] & 0x0fu) - 8) * d;
                    dst[i * 32 + j + 16] = (float)((int)(b[2 + j] >> 4)    - 8) * d;
                }
            }
            return 0;
        case QWEN4_GGML_Q4_1:
            for (int64_t i = 0; i < nb; i++) {
                const uint8_t *b = src + i * 20;
                float d = qwen4_fp16_to_f32(rd_le16(b));
                float m = qwen4_fp16_to_f32(rd_le16(b + 2));
                for (int j = 0; j < 16; j++) {
                    dst[i * 32 + j]      = (float)(b[4 + j] & 0x0fu) * d + m;
                    dst[i * 32 + j + 16] = (float)(b[4 + j] >> 4)    * d + m;
                }
            }
            return 0;
        case QWEN4_GGML_Q5_0:
            for (int64_t i = 0; i < nb; i++) {
                const uint8_t *b = src + i * 22;
                float d = qwen4_fp16_to_f32(rd_le16(b));
                uint32_t qh = rd_le32(b + 2);
                const uint8_t *qs = b + 6;
                for (int j = 0; j < 16; j++) {
                    uint8_t xh0 = (uint8_t)(((qh >> j) << 4) & 0x10u);
                    uint8_t xh1 = (uint8_t)((qh >> (j + 12)) & 0x10u);
                    dst[i * 32 + j]      = (float)((int)((qs[j] & 0x0fu) | xh0) - 16) * d;
                    dst[i * 32 + j + 16] = (float)((int)((qs[j] >> 4)    | xh1) - 16) * d;
                }
            }
            return 0;
        case QWEN4_GGML_Q5_1:
            for (int64_t i = 0; i < nb; i++) {
                const uint8_t *b = src + i * 24;
                float d = qwen4_fp16_to_f32(rd_le16(b));
                float m = qwen4_fp16_to_f32(rd_le16(b + 2));
                uint32_t qh = rd_le32(b + 4);
                const uint8_t *qs = b + 8;
                for (int j = 0; j < 16; j++) {
                    uint8_t xh0 = (uint8_t)(((qh >> j) << 4) & 0x10u);
                    uint8_t xh1 = (uint8_t)((qh >> (j + 12)) & 0x10u);
                    dst[i * 32 + j]      = (float)((qs[j] & 0x0fu) | xh0) * d + m;
                    dst[i * 32 + j + 16] = (float)((qs[j] >> 4)    | xh1) * d + m;
                }
            }
            return 0;
        case QWEN4_GGML_IQ4_NL:
            for (int64_t i = 0; i < nb; i++) {
                const uint8_t *b = src + i * 18;
                float d = qwen4_fp16_to_f32(rd_le16(b));
                for (int j = 0; j < 16; j++) {
                    dst[i * 32 + j]      = (float)g_kvalues_iq4nl[b[2 + j] & 0x0fu] * d;
                    dst[i * 32 + j + 16] = (float)g_kvalues_iq4nl[b[2 + j] >> 4]    * d;
                }
            }
            return 0;
        case QWEN4_GGML_Q2_K:
            for (int64_t i = 0; i < nb; i++) {
                const uint8_t *b = src + i * 84;
                const uint8_t *scales = b;
                const uint8_t *q = b + 16;
                float d = qwen4_fp16_to_f32(rd_le16(b + 80));
                float dmin = qwen4_fp16_to_f32(rd_le16(b + 82));
                float *y = dst + i * 256;
                int is = 0;
                for (int half = 0; half < 2; half++) {
                    for (int j = 0; j < 4; j++) {
                        int shift = j * 2;
                        uint8_t sc = scales[is++];
                        float dl = d * (float)(sc & 0x0fu), ml = dmin * (float)(sc >> 4);
                        for (int l = 0; l < 16; l++) *y++ = dl * (float)((q[l] >> shift) & 3u) - ml;
                        sc = scales[is++];
                        dl = d * (float)(sc & 0x0fu);
                        ml = dmin * (float)(sc >> 4);
                        for (int l = 0; l < 16; l++) *y++ = dl * (float)((q[l + 16] >> shift) & 3u) - ml;
                    }
                    q += 32;
                }
            }
            return 0;
        case QWEN4_GGML_Q3_K:
            for (int64_t i = 0; i < nb; i++) {
                const uint8_t *b = src + i * 110;
                const uint8_t *hm = b;
                const uint8_t *q = b + 32;
                uint32_t aux[4];
                aux[0] = rd_le32(b + 96);
                aux[1] = rd_le32(b + 100);
                aux[2] = rd_le32(b + 104);
                uint32_t tmp = aux[2];
                const uint32_t km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
                aux[2] = ((aux[0] >> 4) & km2) | (((tmp >> 4) & km1) << 4);
                aux[3] = ((aux[1] >> 4) & km2) | (((tmp >> 6) & km1) << 4);
                aux[0] = (aux[0] & km2) | (((tmp >> 0) & km1) << 4);
                aux[1] = (aux[1] & km2) | (((tmp >> 2) & km1) << 4);
                const int8_t *sc = (const int8_t *)aux;
                float d_all = qwen4_fp16_to_f32(rd_le16(b + 108));
                float *y = dst + i * 256;
                uint8_t m = 1;
                int is = 0;
                for (int half = 0; half < 2; half++) {
                    for (int j = 0; j < 4; j++) {
                        int shift = j * 2;
                        float dl = d_all * (float)((int)sc[is++] - 32);
                        for (int l = 0; l < 16; l++) {
                            int qv = (int)((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
                            *y++ = dl * (float)qv;
                        }
                        dl = d_all * (float)((int)sc[is++] - 32);
                        for (int l = 0; l < 16; l++) {
                            int qv = (int)((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4);
                            *y++ = dl * (float)qv;
                        }
                        m <<= 1;
                    }
                    q += 32;
                }
            }
            return 0;
        case QWEN4_GGML_Q4_K:
            for (int64_t i = 0; i < nb; i++) {
                const uint8_t *b = src + i * 144;
                float d = qwen4_fp16_to_f32(rd_le16(b));
                float dmin = qwen4_fp16_to_f32(rd_le16(b + 2));
                const uint8_t *scales = b + 4;
                const uint8_t *q = b + 16;
                float *y = dst + i * 256;
                for (int j = 0; j < 4; j++) {
                    uint8_t sc1, m1b, sc2, m2b;
                    get_scale_min_k4(j * 2 + 0, scales, &sc1, &m1b);
                    get_scale_min_k4(j * 2 + 1, scales, &sc2, &m2b);
                    float d1 = d * (float)sc1, m1 = dmin * (float)m1b;
                    float d2 = d * (float)sc2, m2 = dmin * (float)m2b;
                    for (int l = 0; l < 32; l++) *y++ = d1 * (float)(q[l] & 0x0fu) - m1;
                    for (int l = 0; l < 32; l++) *y++ = d2 * (float)(q[l] >> 4)    - m2;
                    q += 32;
                }
            }
            return 0;
        case QWEN4_GGML_Q5_K:
            for (int64_t i = 0; i < nb; i++) {
                const uint8_t *b = src + i * 176;
                float d = qwen4_fp16_to_f32(rd_le16(b));
                float dmin = qwen4_fp16_to_f32(rd_le16(b + 2));
                const uint8_t *scales = b + 4;
                const uint8_t *qh = b + 16;
                const uint8_t *ql = b + 48;
                float *y = dst + i * 256;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 4; j++) {
                    uint8_t sc1, m1b, sc2, m2b;
                    get_scale_min_k4(j * 2 + 0, scales, &sc1, &m1b);
                    get_scale_min_k4(j * 2 + 1, scales, &sc2, &m2b);
                    float d1 = d * (float)sc1, m1 = dmin * (float)m1b;
                    float d2 = d * (float)sc2, m2 = dmin * (float)m2b;
                    for (int l = 0; l < 32; l++) *y++ = d1 * (float)((ql[l] & 0x0fu) + ((qh[l] & u1) ? 16 : 0)) - m1;
                    for (int l = 0; l < 32; l++) *y++ = d2 * (float)((ql[l] >> 4)    + ((qh[l] & u2) ? 16 : 0)) - m2;
                    ql += 32;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            return 0;
        case QWEN4_GGML_Q6_K:
            for (int64_t i = 0; i < nb; i++) {
                const uint8_t *b = src + i * 210;
                const uint8_t *ql = b;
                const uint8_t *qh = b + 128;
                const int8_t *sc = (const int8_t *)(b + 192);
                float d = qwen4_fp16_to_f32(rd_le16(b + 208));
                float *y = dst + i * 256;
                for (int half = 0; half < 2; half++) {
                    for (int l = 0; l < 32; l++) {
                        int is = l / 16;
                        int q1 = (int)((ql[l]      & 0x0fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                        int q2 = (int)((ql[l + 32] & 0x0fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                        int q3 = (int)((ql[l]      >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                        int q4 = (int)((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                        y[l +  0] = d * (float)sc[is + 0] * (float)q1;
                        y[l + 32] = d * (float)sc[is + 2] * (float)q2;
                        y[l + 64] = d * (float)sc[is + 4] * (float)q3;
                        y[l + 96] = d * (float)sc[is + 6] * (float)q4;
                    }
                    y += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return 0;
        case QWEN4_GGML_IQ2_XXS:
            for (int64_t i = 0; i < nb; i++) {
                const uint8_t *b = src + i * 66;
                float d = qwen4_fp16_to_f32(rd_le16(b));
                float *y = dst + i * 256;
                for (int ib32 = 0; ib32 < 8; ib32++) {
                    uint32_t a0 = rd_le32(b + 2 + ib32 * 8);
                    uint32_t a1 = rd_le32(b + 2 + ib32 * 8 + 4);
                    float db = d * (0.5f + (float)(a1 >> 28)) * 0.25f;
                    for (int l = 0; l < 4; l++) {
                        uint32_t gidx = (a0 >> (l * 8)) & 0xffu;
                        uint8_t signs = ksigns[(a1 >> (7 * l)) & 127u];
                        uint32_t lo = g_ggml_grids[QWEN4_GRID_OFF_IQ2XXS + gidx * 2];
                        uint32_t hi = g_ggml_grids[QWEN4_GRID_OFF_IQ2XXS + gidx * 2 + 1];
                        for (int j = 0; j < 4; j++) {
                            float gv0 = (float)((lo >> (j * 8)) & 0xffu);
                            float gv1 = (float)((hi >> (j * 8)) & 0xffu);
                            y[j]     = db * gv0 * ((signs & (1u << j))       ? -1.0f : 1.0f);
                            y[j + 4] = db * gv1 * ((signs & (1u << (j + 4))) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                }
            }
            return 0;
        case QWEN4_GGML_IQ2_XS:
            for (int64_t i = 0; i < nb; i++) {
                const uint8_t *b = src + i * 74;
                float d = qwen4_fp16_to_f32(rd_le16(b));
                const uint8_t *scales = b + 66;
                float *y = dst + i * 256;
                for (int ib32 = 0; ib32 < 8; ib32++) {
                    float db0 = d * (0.5f + (float)(scales[ib32] & 0x0fu)) * 0.25f;
                    float db1 = d * (0.5f + (float)(scales[ib32] >> 4))    * 0.25f;
                    for (int l = 0; l < 4; l++) {
                        uint16_t qw = rd_le16(b + 2 + (ib32 * 4 + l) * 2);
                        uint32_t gidx = qw & 511u;
                        uint8_t signs = ksigns[qw >> 9];
                        float db = (l < 2) ? db0 : db1;
                        uint32_t lo = g_ggml_grids[QWEN4_GRID_OFF_IQ2XS + gidx * 2];
                        uint32_t hi = g_ggml_grids[QWEN4_GRID_OFF_IQ2XS + gidx * 2 + 1];
                        for (int j = 0; j < 4; j++) {
                            float gv0 = (float)((lo >> (j * 8)) & 0xffu);
                            float gv1 = (float)((hi >> (j * 8)) & 0xffu);
                            y[j]     = db * gv0 * ((signs & (1u << j))       ? -1.0f : 1.0f);
                            y[j + 4] = db * gv1 * ((signs & (1u << (j + 4))) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                }
            }
            return 0;
        case QWEN4_GGML_IQ2_S:
            for (int64_t i = 0; i < nb; i++) {
                const uint8_t *b = src + i * 82;
                float d = qwen4_fp16_to_f32(rd_le16(b));
                const uint8_t *qs = b + 2;
                const uint8_t *signs_p = b + 34;
                const uint8_t *qh = b + 66;
                const uint8_t *scales = b + 74;
                float *y = dst + i * 256;
                for (int ib32 = 0; ib32 < 8; ib32++) {
                    float db0 = d * (0.5f + (float)(scales[ib32] & 0x0fu)) * 0.25f;
                    float db1 = d * (0.5f + (float)(scales[ib32] >> 4))    * 0.25f;
                    for (int l = 0; l < 4; l++) {
                        uint32_t gidx = (uint32_t)qs[l] | (((uint32_t)qh[ib32] << (8 - 2 * l)) & 0x300u);
                        uint8_t signs = signs_p[l];
                        float db = (l < 2) ? db0 : db1;
                        uint32_t lo = g_ggml_grids[QWEN4_GRID_OFF_IQ2S + gidx * 2];
                        uint32_t hi = g_ggml_grids[QWEN4_GRID_OFF_IQ2S + gidx * 2 + 1];
                        for (int j = 0; j < 4; j++) {
                            float gv0 = (float)((lo >> (j * 8)) & 0xffu);
                            float gv1 = (float)((hi >> (j * 8)) & 0xffu);
                            y[j]     = db * gv0 * ((signs & (1u << j))       ? -1.0f : 1.0f);
                            y[j + 4] = db * gv1 * ((signs & (1u << (j + 4))) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                    qs += 4;
                    signs_p += 4;
                }
            }
            return 0;
        case QWEN4_GGML_IQ3_XXS:
            for (int64_t i = 0; i < nb; i++) {
                const uint8_t *b = src + i * 98;
                float d = qwen4_fp16_to_f32(rd_le16(b));
                const uint8_t *qs = b + 2;
                const uint8_t *sas = b + 66;
                float *y = dst + i * 256;
                for (int ib32 = 0; ib32 < 8; ib32++) {
                    uint32_t aux32 = rd_le32(sas + ib32 * 4);
                    float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
                    for (int l = 0; l < 4; l++) {
                        uint8_t signs = ksigns[(aux32 >> (7 * l)) & 127u];
                        uint32_t g1 = g_ggml_grids[QWEN4_GRID_OFF_IQ3XXS + qs[2 * l]];
                        uint32_t g2 = g_ggml_grids[QWEN4_GRID_OFF_IQ3XXS + qs[2 * l + 1]];
                        for (int j = 0; j < 4; j++) {
                            y[j]     = db * (float)((g1 >> (j * 8)) & 0xffu) * ((signs & (1u << j))       ? -1.0f : 1.0f);
                            y[j + 4] = db * (float)((g2 >> (j * 8)) & 0xffu) * ((signs & (1u << (j + 4))) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                    qs += 8;
                }
            }
            return 0;
        case QWEN4_GGML_IQ3_S:
            for (int64_t i = 0; i < nb; i++) {
                const uint8_t *b = src + i * 110;
                float d = qwen4_fp16_to_f32(rd_le16(b));
                const uint8_t *qs = b + 2;
                const uint8_t *qh = b + 66;
                const uint8_t *signs_p = b + 74;
                const uint8_t *scales = b + 106;
                float *y = dst + i * 256;
                for (int ib32 = 0; ib32 < 8; ib32++) {
                    int s_nib = (ib32 & 1) ? (scales[ib32 >> 1] >> 4) : (scales[ib32 >> 1] & 0x0fu);
                    float db = d * (float)(1 + 2 * s_nib);
                    uint8_t qhb = qh[ib32];
                    for (int l = 0; l < 4; l++) {
                        uint32_t idx1 = (uint32_t)qs[2 * l]     | (((uint32_t)qhb << (8 - 2 * l)) & 256u);
                        uint32_t idx2 = (uint32_t)qs[2 * l + 1] | (((uint32_t)qhb << (7 - 2 * l)) & 256u);
                        uint8_t signs = signs_p[l];
                        uint32_t g1 = g_ggml_grids[QWEN4_GRID_OFF_IQ3S + idx1];
                        uint32_t g2 = g_ggml_grids[QWEN4_GRID_OFF_IQ3S + idx2];
                        for (int j = 0; j < 4; j++) {
                            y[j]     = db * (float)((g1 >> (j * 8)) & 0xffu) * ((signs & (1u << j))       ? -1.0f : 1.0f);
                            y[j + 4] = db * (float)((g2 >> (j * 8)) & 0xffu) * ((signs & (1u << (j + 4))) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                    qs += 8;
                    signs_p += 4;
                }
            }
            return 0;
        case QWEN4_GGML_IQ4_XS:
            for (int64_t i = 0; i < nb; i++) {
                const uint8_t *b = src + i * 136;
                float d = qwen4_fp16_to_f32(rd_le16(b));
                uint16_t sh = rd_le16(b + 2);
                const uint8_t *sl = b + 4;
                const uint8_t *qs = b + 8;
                float *y = dst + i * 256;
                for (int ib = 0; ib < 8; ib++) {
                    int ls = (int)(((sl[ib >> 1] >> (4 * (ib & 1))) & 0x0fu) | (((sh >> (2 * ib)) & 3u) << 4));
                    float dl = d * (float)(ls - 32);
                    for (int j = 0; j < 16; j++) {
                        y[j]      = dl * (float)g_kvalues_iq4nl[qs[j] & 0x0fu];
                        y[j + 16] = dl * (float)g_kvalues_iq4nl[qs[j] >> 4];
                    }
                    y += 32;
                    qs += 16;
                }
            }
            return 0;
        case QWEN4_GGML_Q4_S4:
            return qwen4_dequant_q4s4_row_f32(src, 0, dst, n);
        default:
            return 1;
    }
}

static inline uint16_t qwen4_f32_to_fp16(float f) {
    uint32_t bits = 0;
    memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t abs_bits = bits & 0x7fffffffu;

    if (abs_bits >= 0x7f800000u) {
        return (uint16_t)(sign | (abs_bits > 0x7f800000u ? 0x7e00u : 0x7c00u));
    }
    if (abs_bits >= 0x477fe000u) {
        return (uint16_t)(sign | 0x7bffu);
    }
    if (abs_bits < 0x33000000u) {
        return (uint16_t)sign;
    }
    if (abs_bits < 0x38800000u) {
        uint32_t exp = abs_bits >> 23;
        uint32_t mant = (abs_bits & 0x7fffffu) | 0x800000u;
        uint32_t shift = 126u - exp;
        uint32_t half_bit = 1u << (shift - 1u);
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t res = mant >> shift;
        if (rem > half_bit || (rem == half_bit && (res & 1u))) res++;
        return (uint16_t)(sign | res);
    }
    uint32_t exp16 = ((abs_bits >> 23) - 112u) << 10;
    uint32_t mant = abs_bits & 0x7fffffu;
    uint32_t res = exp16 + (mant >> 13);
    uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) res++;
    if (res >= 0x7c00u) res = 0x7bffu;
    return (uint16_t)(sign | res);
}

static inline void quantize_block_q4_K_inner(const float *x, uint8_t *out) {
    static const float k_steps[5]     = { 14.3f, 14.7f, 15.0f, 15.4f, 15.9f };
    static const float k_sigma_mul[4] = { 3.2f, 2.75f, 2.45f, 2.20f };

    float scales_f[8];
    float mins_f[8];
    float mean_q[8];

    for (int j = 0; j < 8; j++) {
        const float *xb = x + 32 * j;
        float min_x = xb[0];
        float max_x = xb[0];
        float sx0 = 0.0f, sx1 = 0.0f, sx2 = 0.0f, sx3 = 0.0f;
        float q2_0 = 0.0f, q2_1 = 0.0f;
        for (int l = 0; l < 32; l += 4) {
            float v0 = xb[l + 0], v1 = xb[l + 1], v2 = xb[l + 2], v3 = xb[l + 3];
            min_x = (v0 < min_x) ? v0 : min_x;
            max_x = (v0 > max_x) ? v0 : max_x;
            min_x = (v1 < min_x) ? v1 : min_x;
            max_x = (v1 > max_x) ? v1 : max_x;
            min_x = (v2 < min_x) ? v2 : min_x;
            max_x = (v2 > max_x) ? v2 : max_x;
            min_x = (v3 < min_x) ? v3 : min_x;
            max_x = (v3 > max_x) ? v3 : max_x;
            sx0 += v0; sx1 += v1; sx2 += v2; sx3 += v3;
            q2_0 += v0 * v0 + v1 * v1;
            q2_1 += v2 * v2 + v3 * v3;
        }
        float sum_x  = (sx0 + sx1) + (sx2 + sx3);
        float sum_x2 = q2_0 + q2_1;
        float mx     = sum_x * (1.0f / 32.0f);
        float min_c  = (min_x < 0.0f) ? min_x : 0.0f;
        if (!(max_x > min_c) || !(sum_x2 > 0.0f)) {
            scales_f[j] = 0.0f;
            mins_f[j]   = (min_c < 0.0f) ? -min_c : 0.0f;
            mean_q[j]   = 0.0f;
            continue;
        }

        /* 1. Fast integer-q L2 projection LSQ:
              ||sc*q + mn - x||_2^2 = ||x||_2^2 - (sc * sum_xl + mn * sum_x) */
        float inv_range = 1.0f / (max_x - min_c);
        float best_score = -1e38f;
        float best_scale = (max_x - min_c) * (1.0f / 15.0f);
        float best_min   = min_c;
        int   best_sum_l = 0;

        for (int is = 0; is < 5; is++) {
            float iscale = k_steps[is] * inv_range;
            int sum_l = 0, sum_l2 = 0;
            float xl0 = 0.0f, xl1 = 0.0f, xl2 = 0.0f, xl3 = 0.0f;
            for (int l = 0; l < 32; l += 4) {
                float f0 = iscale * (xb[l + 0] - min_c);
                float f1 = iscale * (xb[l + 1] - min_c);
                float f2 = iscale * (xb[l + 2] - min_c);
                float f3 = iscale * (xb[l + 3] - min_c);
                f0 = (f0 > 0.0f) ? f0 : 0.0f; f0 = (f0 < 15.0f) ? f0 : 15.0f;
                f1 = (f1 > 0.0f) ? f1 : 0.0f; f1 = (f1 < 15.0f) ? f1 : 15.0f;
                f2 = (f2 > 0.0f) ? f2 : 0.0f; f2 = (f2 < 15.0f) ? f2 : 15.0f;
                f3 = (f3 > 0.0f) ? f3 : 0.0f; f3 = (f3 < 15.0f) ? f3 : 15.0f;
                int q0 = (int)(f0 + 0.5f), q1 = (int)(f1 + 0.5f);
                int q2 = (int)(f2 + 0.5f), q3 = (int)(f3 + 0.5f);
                sum_l  += (q0 + q1) + (q2 + q3);
                sum_l2 += (q0 * q0 + q1 * q1) + (q2 * q2 + q3 * q3);
                xl0 += (float)q0 * xb[l + 0];
                xl1 += (float)q1 * xb[l + 1];
                xl2 += (float)q2 * xb[l + 2];
                xl3 += (float)q3 * xb[l + 3];
            }
            int Di = 32 * sum_l2 - sum_l * sum_l;
            if (Di <= 0) continue;
            float sum_xl = (xl0 + xl1) + (xl2 + xl3);
            float fl = (float)sum_l, fl2 = (float)sum_l2;
            float inv_D = 1.0f / (float)Di;
            float sc = (32.0f * sum_xl - sum_x * fl) * inv_D;
            float mn = (fl2 * sum_x - fl * sum_xl) * inv_D;
            if (mn > 0.0f) {
                mn = 0.0f;
                sc = (sum_l2 > 0) ? (sum_xl / fl2) : 0.0f;
            }
            if (!(sc > 0.0f)) continue;
            float score = sc * sum_xl + mn * sum_x;
            if (score > best_score) {
                best_score = score;
                best_scale = sc;
                best_min   = mn;
                best_sum_l = sum_l;
            }
        }

        /* Single alternating Lloyd-Max polish step */
        if (best_scale > 0.0f) {
            float inv_sc = 1.0f / best_scale;
            int sum_l = 0, sum_l2 = 0;
            float xl0 = 0.0f, xl1 = 0.0f, xl2 = 0.0f, xl3 = 0.0f;
            for (int l = 0; l < 32; l += 4) {
                float f0 = (xb[l + 0] - best_min) * inv_sc;
                float f1 = (xb[l + 1] - best_min) * inv_sc;
                float f2 = (xb[l + 2] - best_min) * inv_sc;
                float f3 = (xb[l + 3] - best_min) * inv_sc;
                f0 = (f0 > 0.0f) ? f0 : 0.0f; f0 = (f0 < 15.0f) ? f0 : 15.0f;
                f1 = (f1 > 0.0f) ? f1 : 0.0f; f1 = (f1 < 15.0f) ? f1 : 15.0f;
                f2 = (f2 > 0.0f) ? f2 : 0.0f; f2 = (f2 < 15.0f) ? f2 : 15.0f;
                f3 = (f3 > 0.0f) ? f3 : 0.0f; f3 = (f3 < 15.0f) ? f3 : 15.0f;
                int q0 = (int)(f0 + 0.5f), q1 = (int)(f1 + 0.5f);
                int q2 = (int)(f2 + 0.5f), q3 = (int)(f3 + 0.5f);
                sum_l  += (q0 + q1) + (q2 + q3);
                sum_l2 += (q0 * q0 + q1 * q1) + (q2 * q2 + q3 * q3);
                xl0 += (float)q0 * xb[l + 0];
                xl1 += (float)q1 * xb[l + 1];
                xl2 += (float)q2 * xb[l + 2];
                xl3 += (float)q3 * xb[l + 3];
            }
            int Di = 32 * sum_l2 - sum_l * sum_l;
            if (Di > 0) {
                float sum_xl = (xl0 + xl1) + (xl2 + xl3);
                float fl = (float)sum_l, fl2 = (float)sum_l2;
                float inv_D = 1.0f / (float)Di;
                float sc2 = (32.0f * sum_xl - sum_x * fl) * inv_D;
                float mn2 = (fl2 * sum_x - fl * sum_xl) * inv_D;
                if (mn2 > 0.0f) {
                    mn2 = 0.0f;
                    sc2 = (sum_l2 > 0) ? (sum_xl / fl2) : 0.0f;
                }
                if (sc2 > 0.0f && (sc2 * sum_xl + mn2 * sum_x) >= best_score) {
                    best_score = sc2 * sum_xl + mn2 * sum_x;
                    best_scale = sc2;
                    best_min   = mn2;
                    best_sum_l = sum_l;
                }
            }
        }

        /* 2. Only on heavy-tailed sub-blocks (> 2.45 sigma), check symmetric clipping */
        float var = sum_x2 * (1.0f / 32.0f) - mx * mx;
        float sigma = (var > 0.0f) ? sqrtf(var) : 0.0f;
        if (sigma > 0.0f && (max_x - mx > 2.45f * sigma || mx - min_x > 2.45f * sigma)) {
            float best_err = sum_x2 - best_score;
            if (best_scale > 0.0f) {
                float inv_sc = 1.0f / best_scale;
                float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
                for (int l = 0; l < 32; l += 4) {
                    float f0 = (xb[l + 0] - best_min) * inv_sc;
                    float f1 = (xb[l + 1] - best_min) * inv_sc;
                    float f2 = (xb[l + 2] - best_min) * inv_sc;
                    float f3 = (xb[l + 3] - best_min) * inv_sc;
                    f0 = (f0 > 0.0f) ? f0 : 0.0f; f0 = (f0 < 15.0f) ? f0 : 15.0f;
                    f1 = (f1 > 0.0f) ? f1 : 0.0f; f1 = (f1 < 15.0f) ? f1 : 15.0f;
                    f2 = (f2 > 0.0f) ? f2 : 0.0f; f2 = (f2 < 15.0f) ? f2 : 15.0f;
                    f3 = (f3 > 0.0f) ? f3 : 0.0f; f3 = (f3 < 15.0f) ? f3 : 15.0f;
                    float d0 = best_scale * (float)(int)(f0 + 0.5f) + best_min - xb[l + 0];
                    float d1 = best_scale * (float)(int)(f1 + 0.5f) + best_min - xb[l + 1];
                    float d2 = best_scale * (float)(int)(f2 + 0.5f) + best_min - xb[l + 2];
                    float d3 = best_scale * (float)(int)(f3 + 0.5f) + best_min - xb[l + 3];
                    e0 += d0 * d0; e1 += d1 * d1; e2 += d2 * d2; e3 += d3 * d3;
                }
                best_err = (e0 + e1) + (e2 + e3);
            }
            for (int k = 0; k < 4; k++) {
                float rad = k_sigma_mul[k] * sigma;
                float lo = mx - rad;
                float hi = mx + rad;
                if (lo < min_x) lo = min_x;
                if (lo > 0.0f)  lo = 0.0f;
                if (hi > max_x) hi = max_x;
                if (hi <= lo + 1e-12f) continue;
                float sc = (hi - lo) * (1.0f / 15.0f);
                float inv_sc = 1.0f / sc;
                float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
                int ql_sum = 0;
                for (int l = 0; l < 32; l += 4) {
                    float f0 = (xb[l + 0] - lo) * inv_sc;
                    float f1 = (xb[l + 1] - lo) * inv_sc;
                    float f2 = (xb[l + 2] - lo) * inv_sc;
                    float f3 = (xb[l + 3] - lo) * inv_sc;
                    f0 = (f0 > 0.0f) ? f0 : 0.0f; f0 = (f0 < 15.0f) ? f0 : 15.0f;
                    f1 = (f1 > 0.0f) ? f1 : 0.0f; f1 = (f1 < 15.0f) ? f1 : 15.0f;
                    f2 = (f2 > 0.0f) ? f2 : 0.0f; f2 = (f2 < 15.0f) ? f2 : 15.0f;
                    f3 = (f3 > 0.0f) ? f3 : 0.0f; f3 = (f3 < 15.0f) ? f3 : 15.0f;
                    int q0 = (int)(f0 + 0.5f), q1 = (int)(f1 + 0.5f);
                    int q2 = (int)(f2 + 0.5f), q3 = (int)(f3 + 0.5f);
                    ql_sum += (q0 + q1) + (q2 + q3);
                    float d0 = sc * (float)q0 + lo - xb[l + 0];
                    float d1 = sc * (float)q1 + lo - xb[l + 1];
                    float d2 = sc * (float)q2 + lo - xb[l + 2];
                    float d3 = sc * (float)q3 + lo - xb[l + 3];
                    e0 += d0 * d0; e1 += d1 * d1; e2 += d2 * d2; e3 += d3 * d3;
                }
                float err = (e0 + e1) + (e2 + e3);
                if (err < best_err) {
                    best_err   = err;
                    best_scale = sc;
                    best_min   = lo;
                    best_sum_l = ql_sum;
                }
            }
        }

        scales_f[j] = best_scale;
        mins_f[j]   = (best_min < 0.0f) ? -best_min : 0.0f;
        mean_q[j]   = (float)best_sum_l * (1.0f / 32.0f);
    }

    float max_scale = 0.0f, sum_scale = 0.0f;
    float max_min   = 0.0f;
    for (int j = 0; j < 8; j++) {
        if (scales_f[j] > max_scale) max_scale = scales_f[j];
        if (mins_f[j] > max_min)     max_min   = mins_f[j];
        sum_scale += scales_f[j];
    }
    float avg_scale = sum_scale * 0.125f;

    uint16_t d_cands[2];
    int n_dc = 1;
    d_cands[0] = (max_scale > 0.0f) ? qwen4_f32_to_fp16(max_scale * (1.0f / 63.0f)) : 0u;
    if (max_scale > 1.35f * avg_scale && avg_scale > 0.0f) {
        uint16_t d_alt = qwen4_f32_to_fp16((0.80f * max_scale) * (1.0f / 63.0f));
        if (d_alt != 0u && d_alt != d_cands[0]) d_cands[n_dc++] = d_alt;
    }

    uint16_t dmin_f16 = (max_min > 0.0f) ? qwen4_f32_to_fp16(max_min * (1.0f / 63.0f)) : 0u;
    float dmin_eff = qwen4_fp16_to_f32(dmin_f16);
    float idm_eff  = (dmin_eff > 0.0f) ? (1.0f / dmin_eff) : 0.0f;

    uint16_t d_f16 = d_cands[0];
    uint8_t ls[8], lm[8];
    float best_blk_err = 1e38f;

    for (int di = 0; di < n_dc; di++) {
        float d_eff  = qwen4_fp16_to_f32(d_cands[di]);
        float id_eff = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
        uint8_t cur_ls[8], cur_lm[8];
        float blk_err = 0.0f;

        for (int j = 0; j < 8; j++) {
            const float *xb = x + 32 * j;
            float sv = scales_f[j] * id_eff;
            sv = (sv > 0.0f) ? sv : 0.0f;
            int cs_lo = (sv >= 63.0f) ? 63 : (int)sv;
            int cs_hi = (cs_lo < 63 && sv > (float)cs_lo) ? (cs_lo + 1) : cs_lo;

            float best_sb_err = 1e38f;
            int best_cs = cs_lo, best_cm = 0;
            for (int cs = cs_lo; cs <= cs_hi; cs++) {
                float dl = d_eff * (float)cs;
                float t_ml = mins_f[j] + (dl - scales_f[j]) * mean_q[j];
                t_ml = (t_ml > 0.0f) ? t_ml : 0.0f;
                float mv = t_ml * idm_eff;
                mv = (mv < 63.0f) ? mv : 63.0f;
                int cm0   = (int)(mv + 0.5f);
                int cm_lo = (cm0 > 0)  ? (cm0 - 1) : 0;
                int cm_hi = (cm0 < 63) ? (cm0 + 1) : 63;

                for (int cm = cm_lo; cm <= cm_hi; cm++) {
                    float ml = dmin_eff * (float)cm;
                    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
                    if (dl > 0.0f) {
                        float idl = 1.0f / dl;
                        for (int l = 0; l < 32; l += 4) {
                            float f0 = (xb[l + 0] + ml) * idl;
                            float f1 = (xb[l + 1] + ml) * idl;
                            float f2 = (xb[l + 2] + ml) * idl;
                            float f3 = (xb[l + 3] + ml) * idl;
                            f0 = (f0 > 0.0f) ? f0 : 0.0f; f0 = (f0 < 15.0f) ? f0 : 15.0f;
                            f1 = (f1 > 0.0f) ? f1 : 0.0f; f1 = (f1 < 15.0f) ? f1 : 15.0f;
                            f2 = (f2 > 0.0f) ? f2 : 0.0f; f2 = (f2 < 15.0f) ? f2 : 15.0f;
                            f3 = (f3 > 0.0f) ? f3 : 0.0f; f3 = (f3 < 15.0f) ? f3 : 15.0f;
                            float d0 = dl * (float)(int)(f0 + 0.5f) - ml - xb[l + 0];
                            float d1 = dl * (float)(int)(f1 + 0.5f) - ml - xb[l + 1];
                            float d2 = dl * (float)(int)(f2 + 0.5f) - ml - xb[l + 2];
                            float d3 = dl * (float)(int)(f3 + 0.5f) - ml - xb[l + 3];
                            e0 += d0 * d0; e1 += d1 * d1; e2 += d2 * d2; e3 += d3 * d3;
                        }
                    } else {
                        for (int l = 0; l < 32; l += 4) {
                            float d0 = -ml - xb[l + 0];
                            float d1 = -ml - xb[l + 1];
                            float d2 = -ml - xb[l + 2];
                            float d3 = -ml - xb[l + 3];
                            e0 += d0 * d0; e1 += d1 * d1; e2 += d2 * d2; e3 += d3 * d3;
                        }
                    }
                    float err = (e0 + e1) + (e2 + e3);
                    if (err < best_sb_err) {
                        best_sb_err = err;
                        best_cs = cs;
                        best_cm = cm;
                    }
                }
            }
            cur_ls[j] = (uint8_t)best_cs;
            cur_lm[j] = (uint8_t)best_cm;
            blk_err += best_sb_err;
        }
        if (blk_err < best_blk_err) {
            best_blk_err = blk_err;
            d_f16 = d_cands[di];
            memcpy(ls, cur_ls, 8);
            memcpy(lm, cur_lm, 8);
        }
    }

    float d_eff = qwen4_fp16_to_f32(d_f16);
    uint8_t L[256];
    for (int j = 0; j < 8; j++) {
        const float *xb = x + 32 * j;
        uint8_t *Lb = L + 32 * j;
        float dl = d_eff * (float)ls[j];
        float ml = dmin_eff * (float)lm[j];
        if (dl > 0.0f) {
            float idl = 1.0f / dl;
            for (int l = 0; l < 32; l++) {
                float fv = (xb[l] + ml) * idl;
                fv = (fv > 0.0f) ? fv : 0.0f;
                fv = (fv < 15.0f) ? fv : 15.0f;
                Lb[l] = (uint8_t)(int)(fv + 0.5f);
            }
        } else {
            memset(Lb, 0, 32);
        }
    }

    out[0] = (uint8_t)(d_f16 & 0xffu);
    out[1] = (uint8_t)(d_f16 >> 8);
    out[2] = (uint8_t)(dmin_f16 & 0xffu);
    out[3] = (uint8_t)(dmin_f16 >> 8);

    uint8_t *sc_out = out + 4;
    for (int j = 0; j < 4; j++) {
        sc_out[j]     = (uint8_t)((ls[j] & 63u) | ((ls[j + 4] >> 4) << 6));
        sc_out[j + 4] = (uint8_t)((lm[j] & 63u) | ((lm[j + 4] >> 4) << 6));
        sc_out[j + 8] = (uint8_t)((ls[j + 4] & 0x0fu) | ((lm[j + 4] & 0x0fu) << 4));
    }

    uint8_t *qs_out = out + 16;
    for (int j = 0; j < 4; j++) {
        const uint8_t *l0 = L + 64 * j;
        const uint8_t *l1 = l0 + 32;
        for (int l = 0; l < 32; l++) {
            qs_out[l] = (uint8_t)((l0[l] & 0x0fu) | ((l1[l] & 0x0fu) << 4));
        }
        qs_out += 32;
    }
}

QWEN4_TARGET_SIMD
int qwen4_quantize_row_q4_K(const float *src, uint8_t *dst, int64_t n) {
    if (n < 0 || (n % 256) != 0) return 1;
    if (n == 0) return 0;
    if (!src || !dst) return 1;
    int64_t nb = n / 256;
    for (int64_t i = 0; i < nb; i++) {
        quantize_block_q4_K_inner(src + i * 256, dst + i * 144);
    }
    return 0;
}

/* ---- Safe bounded GGUF v3 binary cursor ---- */

typedef struct {
    const uint8_t *p;
    const uint8_t *end;
} GgufReader;

static int gr_bytes(GgufReader *r, void *dst, size_t n) {
    if ((size_t)(r->end - r->p) < n) return 1;
    if (dst) memcpy(dst, r->p, n);
    r->p += n;
    return 0;
}

static int gr_u32(GgufReader *r, uint32_t *v) {
    uint8_t b[4];
    if (gr_bytes(r, b, 4)) return 1;
    *v = rd_le32(b);
    return 0;
}

static int gr_u64(GgufReader *r, uint64_t *v) {
    uint8_t b[8];
    if (gr_bytes(r, b, 8)) return 1;
    *v = (uint64_t)rd_le32(b) | ((uint64_t)rd_le32(b + 4) << 32);
    return 0;
}

static int gr_str_view(GgufReader *r, const char **ptr, uint64_t *len) {
    if (gr_u64(r, len)) return 1;
    if (*len > (uint64_t)(r->end - r->p)) return 1;
    *ptr = (const char *)r->p;
    r->p += (size_t)(*len);
    return 0;
}

static int gr_copy_cstr(GgufReader *r, uint32_t vt, char *dst, size_t dst_cap) {
    if (vt != QGT_STRING || dst_cap == 0) return 1;
    const char *s = NULL;
    uint64_t sl = 0;
    if (gr_str_view(r, &s, &sl)) return 1;
    size_t n = (sl < (uint64_t)(dst_cap - 1)) ? (size_t)sl : (dst_cap - 1);
    memcpy(dst, s, n);
    dst[n] = '\0';
    return 0;
}

static int gr_scalar_i64(GgufReader *r, uint32_t t, int64_t *out) {
    uint8_t b[8];
    switch (t) {
        case QGT_UINT8:  if (gr_bytes(r, b, 1)) return 1; *out = (int64_t)b[0]; return 0;
        case QGT_INT8:   if (gr_bytes(r, b, 1)) return 1; *out = (int64_t)(int8_t)b[0]; return 0;
        case QGT_UINT16: if (gr_bytes(r, b, 2)) return 1; *out = (int64_t)rd_le16(b); return 0;
        case QGT_INT16:  if (gr_bytes(r, b, 2)) return 1; *out = (int64_t)(int16_t)rd_le16(b); return 0;
        case QGT_UINT32: if (gr_bytes(r, b, 4)) return 1; *out = (int64_t)rd_le32(b); return 0;
        case QGT_INT32:  if (gr_bytes(r, b, 4)) return 1; *out = (int64_t)(int32_t)rd_le32(b); return 0;
        case QGT_UINT64: {
            uint64_t u = 0;
            if (gr_u64(r, &u) || u > (uint64_t)INT64_MAX) return 1;
            *out = (int64_t)u;
            return 0;
        }
        case QGT_INT64: {
            uint64_t u = 0;
            if (gr_u64(r, &u)) return 1;
            int64_t v = 0;
            memcpy(&v, &u, 8);
            *out = v;
            return 0;
        }
        case QGT_BOOL: if (gr_bytes(r, b, 1)) return 1; *out = (b[0] != 0) ? 1 : 0; return 0;
        default: return 1;
    }
}

static int gr_scalar_u64(GgufReader *r, uint32_t t, uint64_t *out) {
    if (t == QGT_UINT64) return gr_u64(r, out);
    int64_t iv = 0;
    if (gr_scalar_i64(r, t, &iv) || iv < 0) return 1;
    *out = (uint64_t)iv;
    return 0;
}

static int gr_scalar_f32(GgufReader *r, uint32_t t, float *out) {
    uint8_t b[8];
    if (t == QGT_FLOAT32) {
        if (gr_bytes(r, b, 4)) return 1;
        *out = rd_le_f32(b);
        return 0;
    }
    if (t == QGT_FLOAT64) {
        uint64_t u = 0;
        if (gr_u64(r, &u)) return 1;
        double d = 0.0;
        memcpy(&d, &u, 8);
        *out = (float)d;
        return 0;
    }
    int64_t iv = 0;
    if (gr_scalar_i64(r, t, &iv) == 0) {
        *out = (float)iv;
        return 0;
    }
    return 1;
}

static int gr_skip_val(GgufReader *r, uint32_t t) {
    switch (t) {
        case QGT_UINT8:
        case QGT_INT8:
        case QGT_BOOL:    return gr_bytes(r, NULL, 1);
        case QGT_UINT16:
        case QGT_INT16:   return gr_bytes(r, NULL, 2);
        case QGT_UINT32:
        case QGT_INT32:
        case QGT_FLOAT32: return gr_bytes(r, NULL, 4);
        case QGT_UINT64:
        case QGT_INT64:
        case QGT_FLOAT64: return gr_bytes(r, NULL, 8);
        case QGT_STRING: {
            const char *s = NULL;
            uint64_t l = 0;
            return gr_str_view(r, &s, &l);
        }
        case QGT_ARRAY: {
            uint32_t at = 0;
            uint64_t al = 0;
            if (gr_u32(r, &at) || gr_u64(r, &al)) return 1;
            for (uint64_t i = 0; i < al; i++) {
                if (gr_skip_val(r, at)) return 1;
            }
            return 0;
        }
        default:
            return 1;
    }
}

static int key_eq(const char *k, uint64_t kl, const char *lit) {
    size_t ll = strlen(lit);
    return kl == ll && memcmp(k, lit, ll) == 0;
}

static uint64_t fnv1a_bytes(const char *s, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

/* ---- Duplicate-tensor hash set ---- */

typedef struct {
    const char *name;
    uint64_t    len;
    uint64_t    hash;
} NameSlot;

typedef struct {
    NameSlot *slots;
    size_t    cap;
} NameSet;

static int nameset_init(NameSet *ns, size_t expected) {
    size_t cap = 64;
    while (cap < expected * 2 + 16) cap <<= 1;
    ns->slots = (NameSlot *)calloc(cap, sizeof(NameSlot));
    ns->cap = ns->slots ? cap : 0;
    return ns->slots ? 0 : 1;
}

static void nameset_free(NameSet *ns) {
    free(ns->slots);
    ns->slots = NULL;
    ns->cap = 0;
}

/* Returns 0 if newly inserted, 1 if duplicate already exists. */
static int nameset_insert(NameSet *ns, const char *name, uint64_t len) {
    uint64_t h = fnv1a_bytes(name, (size_t)len);
    size_t mask = ns->cap - 1;
    size_t idx = (size_t)h & mask;
    for (;;) {
        NameSlot *sl = &ns->slots[idx];
        if (sl->hash == 0) {
            sl->name = name;
            sl->len = len;
            sl->hash = h;
            return 0;
        }
        if (sl->hash == h && sl->len == len && memcmp(sl->name, name, (size_t)len) == 0) {
            return 1;
        }
        idx = (idx + 1) & mask;
    }
}

/* ---- Multi-shard path auto-discovery (-00001-of-0000N.gguf) ---- */

static int discover_split_paths(const char *primary_path,
                                char out_paths[QWEN4_MAX_SHARDS][1024],
                                int *out_count) {
    size_t len = strlen(primary_path);
    if (len < 16 || strcmp(primary_path + len - 5, ".gguf") != 0) return 0;

    size_t p_end = len - 5;
    size_t p = p_end;
    while (p > 0 && isdigit((unsigned char)primary_path[p - 1])) p--;
    size_t count_digits = p_end - p;
    if (count_digits < 1 || count_digits > 8 || p < 4) return 0;
    if (memcmp(primary_path + p - 4, "-of-", 4) != 0) return 0;

    size_t idx_end = p - 4;
    size_t idx_start = idx_end;
    while (idx_start > 0 && isdigit((unsigned char)primary_path[idx_start - 1])) idx_start--;
    size_t idx_digits = idx_end - idx_start;
    if (idx_digits != count_digits || idx_start == 0 || primary_path[idx_start - 1] != '-') return 0;

    unsigned long idx_val = 0, cnt_val = 0;
    for (size_t i = idx_start; i < idx_end; i++) idx_val = idx_val * 10ul + (unsigned long)(primary_path[i] - '0');
    for (size_t i = p; i < p_end; i++) cnt_val = cnt_val * 10ul + (unsigned long)(primary_path[i] - '0');

    if (cnt_val < 2 || cnt_val > QWEN4_MAX_SHARDS || idx_val < 1 || idx_val > cnt_val) return 0;

    size_t prefix_len = idx_start - 1;
    if (prefix_len + 2u * count_digits + 12u >= 1024u) return -1;

    for (unsigned long k = 1; k <= cnt_val; k++) {
        memcpy(out_paths[k - 1], primary_path, prefix_len);
        int w = (int)count_digits;
        int n = snprintf(out_paths[k - 1] + prefix_len, 1024u - prefix_len,
                         "-%0*lu-of-%0*lu.gguf", w, k, w, cnt_val);
        if (n < 0 || (size_t)n >= 1024u - prefix_len) return -1;
    }
    *out_count = (int)cnt_val;
    return 1;
}

/* ---- Raw tensor entry parsed from a GGUF shard ---- */

typedef struct {
    const char *name;
    uint64_t    nlen;
    Qwen4Tensor t;
} RawGgufTensor;

typedef struct {
    int      has_arch;
    int      arch_is_qwen4exp;
    int      has_recr_arr;
    uint64_t recr_arr_len;
    uint64_t rope_sec_len;
    uint64_t compress_arr_len;
    int      has_compress_scalar;
    int64_t  compress_scalar;
    uint64_t ple_mult_len;
    uint64_t ple_off_len;
    uint64_t ple_voc_len;
    const uint8_t *tok_types_ptr;
    uint32_t       tok_types_at;
    uint64_t       tok_types_len;
} Qwen4ParseMeta;

static int parse_i64_or_arr(GgufReader *r, uint32_t vt, int64_t *scalar_out,
                            int64_t *arr_out, size_t arr_cap, uint64_t *out_len) {
    if (vt == QGT_ARRAY) {
        uint32_t at = 0;
        uint64_t al = 0;
        if (gr_u32(r, &at) || gr_u64(r, &al)) return 1;
        if (out_len) *out_len = al;
        for (uint64_t i = 0; i < al; i++) {
            int64_t v = 0;
            if (gr_scalar_i64(r, at, &v)) return 1;
            if (i == 0 && scalar_out) *scalar_out = v;
            if (arr_out && i < arr_cap) arr_out[i] = v;
        }
        return 0;
    }
    int64_t v = 0;
    if (gr_scalar_i64(r, vt, &v)) return 1;
    if (scalar_out) *scalar_out = v;
    if (arr_out) {
        for (size_t i = 0; i < arr_cap; i++) arr_out[i] = v;
    }
    if (out_len) *out_len = 1;
    return 0;
}

static Qwen4AdmitCode parse_qwen4_shard(Qwen4Shard *sh,
                                        int shard_idx,
                                        int is_primary,
                                        int header_only,
                                        Qwen4GGUF *g,
                                        Qwen4ParseMeta *meta,
                                        RawGgufTensor **out_tensors,
                                        char *err,
                                        size_t err_bytes) {
    GgufReader r = { sh->map, sh->map + sh->file_size };
    uint32_t magic = 0, ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (gr_u32(&r, &magic) || magic != QWEN4_GGUF_MAGIC) {
        set_err(err, err_bytes, "invalid GGUF magic in %s", sh->path);
        return QWEN4_ADMIT_IO;
    }
    if (gr_u32(&r, &ver)) {
        set_err(err, err_bytes, "truncated GGUF version in %s", sh->path);
        return QWEN4_ADMIT_IO;
    }
    if (ver != 3u) {
        set_err(err, err_bytes, "unsupported GGUF version %u in %s (expected v3)", ver, sh->path);
        return QWEN4_ADMIT_BAD_GGUF_VERSION;
    }
    if (gr_u64(&r, &n_tensors) || gr_u64(&r, &n_kv) || n_tensors > (1ULL << 20) || n_kv > (1ULL << 20)) {
        set_err(err, err_bytes, "corrupt GGUF counts in %s", sh->path);
        return QWEN4_ADMIT_IO;
    }

    sh->version = ver;
    sh->n_tensors = n_tensors;
    sh->n_kv = n_kv;
    sh->alignment = 32;

    Qwen4GGUFHParams *hp = &g->hp;

    for (uint64_t i = 0; i < n_kv; i++) {
        const char *k = NULL;
        uint64_t kl = 0;
        uint32_t vt = 0;
        if (gr_str_view(&r, &k, &kl) || gr_u32(&r, &vt)) {
            set_err(err, err_bytes, "truncated GGUF KV entry %llu in %s", (unsigned long long)i, sh->path);
            return QWEN4_ADMIT_IO;
        }

        if (key_eq(k, kl, "general.alignment")) {
            uint64_t a = 0;
            if (gr_scalar_u64(&r, vt, &a) || a == 0 || (a & (a - 1u)) != 0) {
                set_err(err, err_bytes, "invalid general.alignment in %s", sh->path);
                return QWEN4_ADMIT_IO;
            }
            sh->alignment = a;
        } else if (key_eq(k, kl, "split.no")) {
            uint64_t v = 0;
            if (gr_scalar_u64(&r, vt, &v) || v > UINT32_MAX) {
                set_err(err, err_bytes, "invalid split.no in %s", sh->path);
                return QWEN4_ADMIT_BAD_SHARDS;
            }
            sh->split_no = (uint32_t)v;
        } else if (key_eq(k, kl, "split.count")) {
            uint64_t v = 0;
            if (gr_scalar_u64(&r, vt, &v) || v > UINT32_MAX) {
                set_err(err, err_bytes, "invalid split.count in %s", sh->path);
                return QWEN4_ADMIT_BAD_SHARDS;
            }
            sh->split_count = (uint32_t)v;
            sh->has_split_count = 1;
        } else if (key_eq(k, kl, "split.tensors.count")) {
            uint64_t v = 0;
            if (gr_scalar_u64(&r, vt, &v) || v > UINT32_MAX) {
                set_err(err, err_bytes, "invalid split.tensors.count in %s", sh->path);
                return QWEN4_ADMIT_BAD_SHARDS;
            }
            sh->split_tensors_count = (uint32_t)v;
        } else if (key_eq(k, kl, "general.architecture")) {
            if (vt != QGT_STRING) return QWEN4_ADMIT_BAD_ARCH;
            const char *sv = NULL;
            uint64_t sl = 0;
            if (gr_str_view(&r, &sv, &sl)) return QWEN4_ADMIT_IO;
            int is_q4 = key_eq(sv, sl, "qwen4exp");
            if (is_primary) {
                meta->has_arch = 1;
                meta->arch_is_qwen4exp = is_q4;
            } else if (!is_q4) {
                set_err(err, err_bytes, "mismatched shard architecture in %s", sh->path);
                return QWEN4_ADMIT_BAD_ARCH;
            }
        } else if (!is_primary) {
            if (gr_skip_val(&r, vt)) return QWEN4_ADMIT_IO;
        } else if (key_eq(k, kl, "general.name")) {
            if (gr_copy_cstr(&r, vt, hp->name, sizeof hp->name)) return QWEN4_ADMIT_IO;
        } else if (key_eq(k, kl, "general.size_label")) {
            if (gr_copy_cstr(&r, vt, hp->size_label, sizeof hp->size_label)) return QWEN4_ADMIT_IO;
        } else if (key_eq(k, kl, "general.file_type")) {
            uint64_t v = 0;
            if (gr_scalar_u64(&r, vt, &v)) return QWEN4_ADMIT_IO;
            hp->file_type = (uint32_t)v;
        } else if (key_eq(k, kl, "qwen4exp.block_count")) {
            if (gr_scalar_i64(&r, vt, &hp->n_layer_all)) return QWEN4_ADMIT_BAD_LAYERS;
        } else if (key_eq(k, kl, "qwen4exp.nextn_predict_layers")) {
            if (gr_scalar_i64(&r, vt, &hp->n_layer_nextn)) return QWEN4_ADMIT_BAD_LAYERS;
        } else if (key_eq(k, kl, "qwen4exp.context_length")) {
            if (gr_scalar_i64(&r, vt, &hp->context_length)) return QWEN4_ADMIT_BAD_DIMS;
        } else if (key_eq(k, kl, "qwen4exp.embedding_length")) {
            if (gr_scalar_i64(&r, vt, &hp->n_embd)) return QWEN4_ADMIT_BAD_DIMS;
        } else if (key_eq(k, kl, "qwen4exp.attention.head_count")) {
            if (parse_i64_or_arr(&r, vt, &hp->n_head, NULL, 0, NULL)) return QWEN4_ADMIT_BAD_ATTN;
        } else if (key_eq(k, kl, "qwen4exp.attention.head_count_kv")) {
            if (parse_i64_or_arr(&r, vt, &hp->n_head_kv, NULL, 0, NULL)) return QWEN4_ADMIT_BAD_ATTN;
        } else if (key_eq(k, kl, "qwen4exp.attention.key_length")) {
            if (gr_scalar_i64(&r, vt, &hp->key_length)) return QWEN4_ADMIT_BAD_ATTN;
        } else if (key_eq(k, kl, "qwen4exp.attention.value_length")) {
            if (gr_scalar_i64(&r, vt, &hp->value_length)) return QWEN4_ADMIT_BAD_ATTN;
        } else if (key_eq(k, kl, "qwen4exp.attention.layer_norm_rms_epsilon")) {
            if (gr_scalar_f32(&r, vt, &hp->rms_eps)) return QWEN4_ADMIT_BAD_ATTN;
        } else if (key_eq(k, kl, "qwen4exp.rope.dimension_count")) {
            if (gr_scalar_i64(&r, vt, &hp->rope_dim)) return QWEN4_ADMIT_BAD_ROPE;
        } else if (key_eq(k, kl, "qwen4exp.rope.freq_base")) {
            if (gr_scalar_f32(&r, vt, &hp->rope_freq_base)) return QWEN4_ADMIT_BAD_ROPE;
        } else if (key_eq(k, kl, "qwen4exp.rope.dimension_sections")) {
            if (vt != QGT_ARRAY) return QWEN4_ADMIT_BAD_ROPE;
            if (parse_i64_or_arr(&r, vt, NULL, hp->rope_sections, 4, &meta->rope_sec_len)) return QWEN4_ADMIT_BAD_ROPE;
        } else if (key_eq(k, kl, "qwen4exp.expert_count")) {
            if (gr_scalar_i64(&r, vt, &hp->n_expert)) return QWEN4_ADMIT_BAD_MOE;
        } else if (key_eq(k, kl, "qwen4exp.expert_used_count")) {
            if (gr_scalar_i64(&r, vt, &hp->n_expert_used)) return QWEN4_ADMIT_BAD_MOE;
        } else if (key_eq(k, kl, "qwen4exp.expert_feed_forward_length")) {
            if (parse_i64_or_arr(&r, vt, &hp->n_ff_exp, hp->n_ff_exp_arr, QWEN4_MAX_LAYERS, NULL)) return QWEN4_ADMIT_BAD_MOE;
        } else if (key_eq(k, kl, "qwen4exp.expert_shared_feed_forward_length")) {
            if (gr_scalar_i64(&r, vt, &hp->n_ff_shexp)) return QWEN4_ADMIT_BAD_MOE;
        } else if (key_eq(k, kl, "qwen4exp.expert_weights_scale")) {
            if (gr_scalar_f32(&r, vt, &hp->expert_weights_scale)) return QWEN4_ADMIT_BAD_MOE;
            hp->has_expert_weights_scale = 1;
        } else if (key_eq(k, kl, "qwen4exp.ssm.conv_kernel")) {
            if (gr_scalar_i64(&r, vt, &hp->ssm_conv_kernel)) return QWEN4_ADMIT_BAD_SSM;
        } else if (key_eq(k, kl, "qwen4exp.ssm.state_size")) {
            if (gr_scalar_i64(&r, vt, &hp->ssm_state_size)) return QWEN4_ADMIT_BAD_SSM;
        } else if (key_eq(k, kl, "qwen4exp.ssm.group_count")) {
            if (gr_scalar_i64(&r, vt, &hp->ssm_group_count)) return QWEN4_ADMIT_BAD_SSM;
        } else if (key_eq(k, kl, "qwen4exp.ssm.time_step_rank")) {
            if (gr_scalar_i64(&r, vt, &hp->ssm_dt_rank)) return QWEN4_ADMIT_BAD_SSM;
        } else if (key_eq(k, kl, "qwen4exp.ssm.inner_size")) {
            if (gr_scalar_i64(&r, vt, &hp->ssm_inner_size)) return QWEN4_ADMIT_BAD_SSM;
        } else if (key_eq(k, kl, "qwen4exp.full_attention_interval")) {
            if (gr_scalar_i64(&r, vt, &hp->full_attention_interval)) return QWEN4_ADMIT_BAD_ATTN;
        } else if (key_eq(k, kl, "qwen4exp.attention.recurrent_layers")) {
            int64_t tmp_rec[QWEN4_MAX_LAYERS] = {0};
            uint64_t al = 0;
            if (vt != QGT_ARRAY || parse_i64_or_arr(&r, vt, NULL, tmp_rec, QWEN4_MAX_LAYERS, &al)) {
                return QWEN4_ADMIT_BAD_LAYERS;
            }
            meta->has_recr_arr = 1;
            meta->recr_arr_len = al;
            for (size_t j = 0; j < QWEN4_MAX_LAYERS && j < al; j++) {
                hp->is_recurrent[j] = tmp_rec[j] ? 1u : 0u;
            }
        } else if (key_eq(k, kl, "qwen4exp.hyper_connection.count")) {
            if (gr_scalar_i64(&r, vt, &hp->hc_count)) return QWEN4_ADMIT_BAD_HC;
        } else if (key_eq(k, kl, "qwen4exp.hyper_connection.low_rank")) {
            if (gr_scalar_i64(&r, vt, &hp->hc_lowrank)) return QWEN4_ADMIT_BAD_HC;
        } else if (key_eq(k, kl, "qwen4exp.attention.indexer.head_count")) {
            if (gr_scalar_i64(&r, vt, &hp->indexer_head_count)) return QWEN4_ADMIT_BAD_INDEXER;
        } else if (key_eq(k, kl, "qwen4exp.attention.indexer.key_length")) {
            if (gr_scalar_i64(&r, vt, &hp->indexer_key_length)) return QWEN4_ADMIT_BAD_INDEXER;
        } else if (key_eq(k, kl, "qwen4exp.attention.indexer.top_k")) {
            if (gr_scalar_i64(&r, vt, &hp->indexer_top_k)) return QWEN4_ADMIT_BAD_INDEXER;
        } else if (key_eq(k, kl, "qwen4exp.attention.compress_ratios")) {
            if (vt == QGT_ARRAY) {
                if (parse_i64_or_arr(&r, vt, NULL, hp->compress_ratios, QWEN4_MAX_LAYERS, &meta->compress_arr_len)) {
                    return QWEN4_ADMIT_BAD_COMPRESS_RATIO;
                }
            } else {
                if (gr_scalar_i64(&r, vt, &meta->compress_scalar)) return QWEN4_ADMIT_BAD_COMPRESS_RATIO;
                meta->has_compress_scalar = 1;
            }
        } else if (key_eq(k, kl, "qwen4exp.ple.layers")) {
            if (vt != QGT_ARRAY) return QWEN4_ADMIT_BAD_PLE_COUNT;
            uint32_t at = 0;
            uint64_t al = 0;
            if (gr_u32(&r, &at) || gr_u64(&r, &al)) return QWEN4_ADMIT_IO;
            hp->n_ple = (int64_t)al;
            for (uint64_t j = 0; j < al; j++) {
                int64_t lv = 0;
                if (gr_scalar_i64(&r, at, &lv)) return QWEN4_ADMIT_BAD_PLE_LAYER;
                if (j == 0) hp->ple_layer = lv;
            }
        } else if (key_eq(k, kl, "qwen4exp.ple.ngram_size")) {
            if (gr_scalar_i64(&r, vt, &hp->ple_ngram_size)) return QWEN4_ADMIT_BAD_PLE_HPARAMS;
        } else if (key_eq(k, kl, "qwen4exp.ple.heads_per_ngram")) {
            if (gr_scalar_i64(&r, vt, &hp->ple_heads_per_ngram)) return QWEN4_ADMIT_BAD_PLE_HPARAMS;
        } else if (key_eq(k, kl, "qwen4exp.ple.conv_kernel")) {
            if (gr_scalar_i64(&r, vt, &hp->ple_conv_kernel)) return QWEN4_ADMIT_BAD_PLE_HPARAMS;
        } else if (key_eq(k, kl, "qwen4exp.ple.eos_token_id")) {
            if (gr_scalar_i64(&r, vt, &hp->ple_eos_token_id)) return QWEN4_ADMIT_BAD_PLE_HPARAMS;
        } else if (key_eq(k, kl, "qwen4exp.ple.image_token_id")) {
            if (gr_scalar_i64(&r, vt, &hp->ple_image_token_id)) return QWEN4_ADMIT_BAD_PLE_HPARAMS;
        } else if (key_eq(k, kl, "qwen4exp.embedding_length_per_layer_input") ||
                   key_eq(k, kl, "qwen4exp.embedding_length_per_layer")) {
            if (gr_scalar_i64(&r, vt, &hp->ple_head_dim)) return QWEN4_ADMIT_BAD_PLE_HPARAMS;
        } else if (key_eq(k, kl, "qwen4exp.ple.layer_multipliers")) {
            if (vt != QGT_ARRAY) return QWEN4_ADMIT_BAD_PLE_HPARAMS;
            uint32_t at = 0;
            uint64_t al = 0;
            if (gr_u32(&r, &at) || gr_u64(&r, &al)) return QWEN4_ADMIT_IO;
            meta->ple_mult_len = al;
            for (uint64_t j = 0; j < al; j++) {
                uint64_t mv = 0;
                if (gr_scalar_u64(&r, at, &mv)) return QWEN4_ADMIT_BAD_PLE_HPARAMS;
                if (j < QWEN4_MAX_PLE_NGRAM) hp->ple_layer_multipliers[j] = mv;
            }
        } else if (key_eq(k, kl, "qwen4exp.ple.head_offsets")) {
            if (vt != QGT_ARRAY) return QWEN4_ADMIT_BAD_PLE_RANGE;
            uint32_t at = 0;
            uint64_t al = 0;
            if (gr_u32(&r, &at) || gr_u64(&r, &al)) return QWEN4_ADMIT_IO;
            meta->ple_off_len = al;
            for (uint64_t j = 0; j < al; j++) {
                int64_t ov = 0;
                if (gr_scalar_i64(&r, at, &ov) || ov < 0 || ov > INT32_MAX) {
                    set_err(err, err_bytes, "PLE head_offsets[%llu] out of int32 range", (unsigned long long)j);
                    return QWEN4_ADMIT_BAD_PLE_RANGE;
                }
                if (j < QWEN4_MAX_PLE_HEADS) hp->ple_head_offsets[j] = (uint32_t)ov;
            }
        } else if (key_eq(k, kl, "qwen4exp.ple.head_vocab_sizes")) {
            if (vt != QGT_ARRAY) return QWEN4_ADMIT_BAD_PLE_RANGE;
            uint32_t at = 0;
            uint64_t al = 0;
            if (gr_u32(&r, &at) || gr_u64(&r, &al)) return QWEN4_ADMIT_IO;
            meta->ple_voc_len = al;
            for (uint64_t j = 0; j < al; j++) {
                int64_t vv = 0;
                if (gr_scalar_i64(&r, at, &vv) || vv <= 0 || vv > INT32_MAX) {
                    set_err(err, err_bytes, "PLE head_vocab_sizes[%llu] out of int32 range", (unsigned long long)j);
                    return QWEN4_ADMIT_BAD_PLE_RANGE;
                }
                if (j < QWEN4_MAX_PLE_HEADS) hp->ple_head_vocab_sizes[j] = (uint32_t)vv;
            }
        } else if (key_eq(k, kl, "tokenizer.ggml.model")) {
            if (gr_copy_cstr(&r, vt, hp->tokenizer_model, sizeof hp->tokenizer_model)) return QWEN4_ADMIT_IO;
        } else if (key_eq(k, kl, "tokenizer.ggml.pre")) {
            if (gr_copy_cstr(&r, vt, hp->tokenizer_pre, sizeof hp->tokenizer_pre)) return QWEN4_ADMIT_IO;
        } else if (key_eq(k, kl, "tokenizer.chat_template")) {
            if (vt != QGT_STRING || gr_str_view(&r, &hp->chat_template, &hp->chat_template_len)) return QWEN4_ADMIT_IO;
        } else if (key_eq(k, kl, "tokenizer.ggml.eos_token_id")) {
            int64_t v = -1;
            if (gr_scalar_i64(&r, vt, &v)) return QWEN4_ADMIT_IO;
            hp->eos_token_id = (int32_t)v;
        } else if (key_eq(k, kl, "tokenizer.ggml.padding_token_id")) {
            int64_t v = -1;
            if (gr_scalar_i64(&r, vt, &v)) return QWEN4_ADMIT_IO;
            hp->padding_token_id = (int32_t)v;
        } else if (key_eq(k, kl, "tokenizer.ggml.add_bos_token")) {
            int64_t v = 0;
            if (gr_scalar_i64(&r, vt, &v)) return QWEN4_ADMIT_IO;
            hp->add_bos_token = v ? 1 : 0;
        } else if (key_eq(k, kl, "tokenizer.ggml.add_eos_token")) {
            int64_t v = 0;
            if (gr_scalar_i64(&r, vt, &v)) return QWEN4_ADMIT_IO;
            hp->add_eos_token = v ? 1 : 0;
        } else if (key_eq(k, kl, "tokenizer.ggml.tokens")) {
            if (vt != QGT_ARRAY) return QWEN4_ADMIT_IO;
            uint32_t at = 0;
            uint64_t al = 0;
            if (gr_u32(&r, &at) || gr_u64(&r, &al) || at != QGT_STRING || al == 0 || al > (1ULL << 24)) {
                return QWEN4_ADMIT_BAD_DIMS;
            }
            hp->n_vocab = (int64_t)al;
            g->n_vocab_entries = (int64_t)al;
            g->vocab = (Qwen4VocabEntry *)calloc((size_t)al, sizeof(Qwen4VocabEntry));
            if (!g->vocab) return QWEN4_ADMIT_IO;
            for (uint64_t j = 0; j < al; j++) {
                const char *sp = NULL;
                uint64_t sl = 0;
                if (gr_str_view(&r, &sp, &sl)) return QWEN4_ADMIT_IO;
                g->vocab[j].text = sp;
                g->vocab[j].len = (uint32_t)sl;
                g->vocab[j].type = 1;
            }
        } else if (key_eq(k, kl, "tokenizer.ggml.token_type")) {
            if (vt != QGT_ARRAY) return QWEN4_ADMIT_IO;
            uint32_t at = 0;
            uint64_t al = 0;
            if (gr_u32(&r, &at) || gr_u64(&r, &al)) return QWEN4_ADMIT_IO;
            meta->tok_types_ptr = r.p;
            meta->tok_types_at = at;
            meta->tok_types_len = al;
            for (uint64_t j = 0; j < al; j++) {
                if (gr_skip_val(&r, at)) return QWEN4_ADMIT_IO;
            }
        } else {
            if (gr_skip_val(&r, vt)) return QWEN4_ADMIT_IO;
        }
    }

    RawGgufTensor *raw = NULL;
    if (n_tensors > 0) {
        raw = (RawGgufTensor *)calloc((size_t)n_tensors, sizeof(RawGgufTensor));
        if (!raw) return QWEN4_ADMIT_IO;
    }

    for (uint64_t i = 0; i < n_tensors; i++) {
        const char *name = NULL;
        uint64_t nlen = 0;
        uint32_t nd = 0, tt = 0;
        uint64_t rel_off = 0;
        if (gr_str_view(&r, &name, &nlen) || nlen == 0 || nlen >= 128 || gr_u32(&r, &nd) || nd < 1 || nd > 4) {
            free(raw);
            set_err(err, err_bytes, "malformed tensor header %llu in %s", (unsigned long long)i, sh->path);
            return QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
        }
        Qwen4Tensor t;
        memset(&t, 0, sizeof t);
        t.ndims = nd;
        t.dims[0] = t.dims[1] = t.dims[2] = t.dims[3] = 1;
        for (uint32_t d = 0; d < nd; d++) {
            if (gr_u64(&r, &t.dims[d]) || t.dims[d] == 0) {
                free(raw);
                return QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
            }
        }
        if (gr_u32(&r, &tt) || gr_u64(&r, &rel_off)) {
            free(raw);
            return QWEN4_ADMIT_IO;
        }
        uint64_t nb = qwen4_type_tensor_bytes(tt, nd, t.dims);
        if (nb == 0) {
            free(raw);
            set_err(err, err_bytes, "unsupported tensor type %u or non-block-aligned shape on %.*s",
                    tt, (int)nlen, name);
            return QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
        }
        t.type = tt;
        t.rel_offset = rel_off;
        t.nbytes = nb;
        t.shard_idx = shard_idx;
        t.present = 1;
        raw[i].name = name;
        raw[i].nlen = nlen;
        raw[i].t = t;
    }

    uint64_t hdr_pos = (uint64_t)(r.p - sh->map);
    uint64_t align = sh->alignment;
    if (hdr_pos > UINT64_MAX - align) {
        free(raw);
        return QWEN4_ADMIT_BAD_TENSOR_EXTENT;
    }
    sh->data_offset = (hdr_pos + align - 1u) & ~(align - 1u);
    if (!header_only && sh->data_offset > sh->file_size) {
        free(raw);
        set_err(err, err_bytes, "GGUF data_offset %llu exceeds file size %llu in %s",
                (unsigned long long)sh->data_offset, (unsigned long long)sh->file_size, sh->path);
        return QWEN4_ADMIT_BAD_TENSOR_EXTENT;
    }

    for (uint64_t i = 0; i < n_tensors; i++) {
        Qwen4Tensor *t = &raw[i].t;
        if (t->rel_offset > QWEN4_MAX_MEMORY_BYTES || t->nbytes > QWEN4_MAX_MEMORY_BYTES ||
            sh->data_offset > QWEN4_MAX_MEMORY_BYTES) {
            free(raw);
            return QWEN4_ADMIT_BAD_TENSOR_EXTENT;
        }
        t->offset = sh->data_offset + t->rel_offset;
        if (t->offset + t->nbytes <= sh->file_size) {
            t->data = sh->map + t->offset;
        } else if (!header_only) {
            set_err(err, err_bytes, "tensor %.*s extent [%llu, %llu) exceeds shard %s size %llu",
                    (int)raw[i].nlen, raw[i].name,
                    (unsigned long long)t->offset,
                    (unsigned long long)(t->offset + t->nbytes),
                    sh->path, (unsigned long long)sh->file_size);
            free(raw);
            return QWEN4_ADMIT_BAD_TENSOR_EXTENT;
        } else {
            t->data = NULL;
        }
    }

    *out_tensors = raw;
    return QWEN4_ADMIT_OK;
}

/* ---- Exact tensor binding & shape checks ---- */

static int shape_eq_1d(const Qwen4Tensor *t, int64_t d0) {
    return t->present && t->ndims == 1 && (int64_t)t->dims[0] == d0;
}

static int shape_eq_2d(const Qwen4Tensor *t, int64_t d0, int64_t d1) {
    return t->present && t->ndims == 2 && (int64_t)t->dims[0] == d0 && (int64_t)t->dims[1] == d1;
}

static int shape_eq_3d(const Qwen4Tensor *t, int64_t d0, int64_t d1, int64_t d2) {
    return t->present && t->ndims == 3 &&
           (int64_t)t->dims[0] == d0 && (int64_t)t->dims[1] == d1 && (int64_t)t->dims[2] == d2;
}

/* Grouped RMSNorm gammas are stored either 1D [hc * n_embd] or 2D [n_embd, hc]. */
static int shape_eq_hc_norm(const Qwen4Tensor *t, int64_t n_embd, int64_t hc) {
    return shape_eq_1d(t, n_embd * hc) || shape_eq_2d(t, n_embd, hc);
}

/* Depthwise conv1d weights are stored either 2D [kernel, channels] or 3D [kernel, 1, channels]. */
static int shape_eq_conv1d(const Qwen4Tensor *t, int64_t kern, int64_t channels) {
    return shape_eq_2d(t, kern, channels) || shape_eq_3d(t, kern, 1, channels);
}

static int parse_block_index(const char *s, int *out_il, const char **out_rest) {
    if (!isdigit((unsigned char)s[0])) return 1;
    int val = 0;
    const char *p = s;
    while (isdigit((unsigned char)*p)) {
        val = val * 10 + (*p - '0');
        if (val > 10000) return 1;
        p++;
    }
    if (*p != '.') return 1;
    *out_il = val;
    *out_rest = p + 1;
    return 0;
}

static int bind_layer_tensor(Qwen4LayerTensors *L, const char *s, const Qwen4Tensor *t) {
    if (!strcmp(s, "hc_attn_norm.weight"))             L->hc_attn_norm = *t;
    else if (!strcmp(s, "hc_attn_up.weight"))          L->hc_attn_up = *t;
    else if (!strcmp(s, "hc_attn_down_inject.weight")) L->hc_attn_down_inject = *t;
    else if (!strcmp(s, "hc_attn_down.weight"))        L->hc_attn_down = *t;
    else if (!strcmp(s, "hc_attn_inject.weight"))      L->hc_attn_inject = *t;
    else if (!strcmp(s, "hc_ffn_norm.weight"))         L->hc_ffn_norm = *t;
    else if (!strcmp(s, "hc_ffn_up.weight"))           L->hc_ffn_up = *t;
    else if (!strcmp(s, "hc_ffn_down_inject.weight"))  L->hc_ffn_down_inject = *t;
    else if (!strcmp(s, "hc_ffn_down.weight"))         L->hc_ffn_down = *t;
    else if (!strcmp(s, "hc_ffn_inject.weight"))       L->hc_ffn_inject = *t;
    else if (!strcmp(s, "attn_qkv_gate.weight"))       L->attn_qkv_gate = *t;
    else if (!strcmp(s, "attn_qkv.weight"))            L->attn_qkv = *t;
    else if (!strcmp(s, "attn_gate.weight"))           L->attn_gate = *t;
    else if (!strcmp(s, "ssm_a"))                      L->ssm_a = *t;
    else if (!strcmp(s, "ssm_beta_alpha.weight"))      L->ssm_beta_alpha = *t;
    else if (!strcmp(s, "ssm_beta.weight"))            L->ssm_beta = *t;
    else if (!strcmp(s, "ssm_alpha.weight"))           L->ssm_alpha = *t;
    else if (!strcmp(s, "ssm_conv1d.weight"))          L->ssm_conv1d = *t;
    else if (!strcmp(s, "ssm_dt.bias"))                L->ssm_dt_bias = *t;
    else if (!strcmp(s, "ssm_norm.weight"))            L->ssm_norm = *t;
    else if (!strcmp(s, "ssm_out.weight"))             L->ssm_out = *t;
    else if (!strcmp(s, "attn_q.weight"))              L->attn_q = *t;
    else if (!strcmp(s, "attn_k.weight"))              L->attn_k = *t;
    else if (!strcmp(s, "attn_v.weight"))              L->attn_v = *t;
    else if (!strcmp(s, "attn_output.weight"))         L->attn_output = *t;
    else if (!strcmp(s, "attn_q_norm.weight"))         L->attn_q_norm = *t;
    else if (!strcmp(s, "attn_k_norm.weight"))         L->attn_k_norm = *t;
    else if (!strcmp(s, "indexer.q_proj.weight"))      L->indexer_q_proj = *t;
    else if (!strcmp(s, "indexer.k_proj.weight"))      L->indexer_k_proj = *t;
    else if (!strcmp(s, "indexer.q_norm.weight"))      L->indexer_q_norm = *t;
    else if (!strcmp(s, "indexer.k_norm.weight"))      L->indexer_k_norm = *t;
    else if (!strcmp(s, "ple_conv1d.weight"))          L->ple_conv1d = *t;
    else if (!strcmp(s, "ple_key.weight"))             L->ple_key = *t;
    else if (!strcmp(s, "ple_value.weight"))           L->ple_value = *t;
    else if (!strcmp(s, "ple_norm_conv.weight"))       L->ple_norm_conv = *t;
    else if (!strcmp(s, "ple_norm_key.weight"))        L->ple_norm_key = *t;
    else if (!strcmp(s, "ple_norm_query.weight"))      L->ple_norm_query = *t;
    else if (!strcmp(s, "ffn_gate_inp.weight"))        L->ffn_gate_inp = *t;
    else if (!strcmp(s, "ffn_gate_exps.weight"))       L->ffn_gate_exps = *t;
    else if (!strcmp(s, "ffn_up_exps.weight"))         L->ffn_up_exps = *t;
    else if (!strcmp(s, "ffn_gate_up_exps.weight"))    L->ffn_gate_up_exps = *t;
    else if (!strcmp(s, "ffn_down_exps.weight"))       L->ffn_down_exps = *t;
    else if (!strcmp(s, "ffn_gate_inp_shexp.weight"))  L->ffn_gate_inp_shexp = *t;
    else if (!strcmp(s, "ffn_gate_shexp.weight"))      L->ffn_gate_shexp = *t;
    else if (!strcmp(s, "ffn_up_shexp.weight"))        L->ffn_up_shexp = *t;
    else if (!strcmp(s, "ffn_down_shexp.weight"))      L->ffn_down_shexp = *t;
    else if (!strcmp(s, "ffn_gate.weight"))            L->ffn_gate = *t;
    else if (!strcmp(s, "ffn_up.weight"))              L->ffn_up = *t;
    else if (!strcmp(s, "ffn_down.weight"))            L->ffn_down = *t;
    else if (!strcmp(s, "nextn.eh_proj.weight"))       L->nextn.eh_proj = *t;
    else if (!strcmp(s, "nextn.enorm.weight"))         L->nextn.enorm = *t;
    else if (!strcmp(s, "nextn.hnorm.weight"))         L->nextn.hnorm = *t;
    else if (!strcmp(s, "nextn.hc_head_norm.weight"))  L->nextn.hc_head_norm = *t;
    else if (!strcmp(s, "nextn.hc_head_down.weight"))  L->nextn.hc_head_down = *t;
    else if (!strcmp(s, "nextn.hc_head_up.weight"))    L->nextn.hc_head_up = *t;
    else return 1;
    return 0;
}

static int bind_qwen4_tensor(Qwen4GGUF *g, const char *name, uint64_t nlen,
                             const Qwen4Tensor *tin, char *err, size_t err_bytes) {
    char buf[128];
    if (nlen >= sizeof buf) return 1;
    memcpy(buf, name, (size_t)nlen);
    buf[nlen] = '\0';

    Qwen4Tensor t = *tin;
    if (!strcmp(buf, "token_embd.weight")) {
        g->tok_embd = t;
        g->trunk_gpu_bytes += t.nbytes;
        return 0;
    }
    if (!strcmp(buf, "output.weight")) {
        g->output = t;
        g->trunk_gpu_bytes += t.nbytes;
        return 0;
    }
    if (!strcmp(buf, "output_hc_norm.weight")) {
        g->output_hc_norm = t;
        g->trunk_gpu_bytes += t.nbytes;
        return 0;
    }
    if (!strcmp(buf, "output_hc_down.weight")) {
        g->output_hc_down = t;
        g->trunk_gpu_bytes += t.nbytes;
        return 0;
    }
    if (!strcmp(buf, "output_hc_up.weight")) {
        g->output_hc_up = t;
        g->trunk_gpu_bytes += t.nbytes;
        return 0;
    }
    if (!strcmp(buf, "per_layer_token_embd.weight")) {
        t.host_lazy = 1;
        g->per_layer_tok_embd = t;
        g->ple_mmap_bytes += t.nbytes;
        if (t.data) qwen4_advise_random(t.data, (size_t)t.nbytes);
        return 0;
    }
    if (!strcmp(buf, "per_layer_token_embd.scale")) {
        t.host_lazy = 1;
        g->per_layer_tok_embd_scale = t;
        g->ple_mmap_bytes += t.nbytes;
        return 0;
    }

    if (strncmp(buf, "blk.", 4) != 0) {
        set_err(err, err_bytes, "unknown root tensor %s", buf);
        return 1;
    }
    int il = -1;
    const char *rest = NULL;
    if (parse_block_index(buf + 4, &il, &rest) || il < 0 || il >= g->hp.n_layer_all) {
        set_err(err, err_bytes, "out-of-range block index in tensor %s (n_layer_all=%lld)",
                buf, (long long)g->hp.n_layer_all);
        return 1;
    }
    if (bind_layer_tensor(&g->layers[il], rest, &t) != 0) {
        set_err(err, err_bytes, "unknown layer tensor %s", buf);
        return 1;
    }
    if (il < g->hp.n_layer) {
        g->trunk_gpu_bytes += t.nbytes;
    } else {
        g->mtp_gpu_bytes += t.nbytes;
    }
    return 0;
}

static Qwen4AdmitCode validate_layer_shapes(const Qwen4GGUF *g, int il, int is_mtp,
                                            char *err, size_t err_bytes) {
    const Qwen4GGUFHParams *hp = &g->hp;
    const Qwen4LayerTensors *L = &g->layers[il];
    const int64_t n_embd = hp->n_embd;
    const int64_t hc = hp->hc_count;
    const int64_t hc_dim = hp->hc_dim;
    const int64_t hc_lr = hp->hc_lowrank;

    if (!shape_eq_hc_norm(&L->hc_attn_norm, n_embd, hc) ||
        !shape_eq_2d(&L->hc_attn_up, hc_lr, hc_dim) ||
        !shape_eq_hc_norm(&L->hc_ffn_norm, n_embd, hc) ||
        !shape_eq_2d(&L->hc_ffn_up, hc_lr, hc_dim)) {
        set_err(err, err_bytes, "blk.%d hyper-connection norm/up missing or wrong shape", il);
        return QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
    }

    int hc_attn_merged = L->hc_attn_down_inject.present;
    if (hc_attn_merged) {
        if (!shape_eq_2d(&L->hc_attn_down_inject, hc_dim, hc_lr + hc)) {
            set_err(err, err_bytes, "blk.%d.hc_attn_down_inject bad shape", il);
            return QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
        }
    } else if (!shape_eq_2d(&L->hc_attn_down, hc_dim, hc_lr) ||
               !shape_eq_2d(&L->hc_attn_inject, hc_dim, hc)) {
        set_err(err, err_bytes, "blk.%d missing hc_attn_down_inject or split down+inject", il);
        return QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
    }

    int hc_ffn_merged = L->hc_ffn_down_inject.present;
    if (hc_ffn_merged) {
        if (!shape_eq_2d(&L->hc_ffn_down_inject, hc_dim, hc_lr + hc)) {
            set_err(err, err_bytes, "blk.%d.hc_ffn_down_inject bad shape", il);
            return QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
        }
    } else if (!shape_eq_2d(&L->hc_ffn_down, hc_dim, hc_lr) ||
               !shape_eq_2d(&L->hc_ffn_inject, hc_dim, hc)) {
        set_err(err, err_bytes, "blk.%d missing hc_ffn_down_inject or split down+inject", il);
        return QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
    }

    if (hp->is_recurrent[il]) {
        const int64_t key_dim = hp->ssm_state_size * hp->ssm_group_count;
        const int64_t val_dim = hp->ssm_state_size * hp->ssm_dt_rank;
        const int64_t conv_dim = key_dim * 2 + val_dim;

        if (L->attn_qkv_gate.present) {
            if (!shape_eq_2d(&L->attn_qkv_gate, n_embd, conv_dim + val_dim)) {
                set_err(err, err_bytes, "blk.%d.attn_qkv_gate bad shape", il);
                return QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
            }
        } else if (!shape_eq_2d(&L->attn_qkv, n_embd, conv_dim) ||
                   !shape_eq_2d(&L->attn_gate, n_embd, val_dim)) {
            set_err(err, err_bytes, "blk.%d missing attn_qkv_gate or split attn_qkv+attn_gate", il);
            return QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
        }

        if (L->ssm_beta_alpha.present) {
            if (!shape_eq_2d(&L->ssm_beta_alpha, n_embd, 2 * hp->ssm_dt_rank)) {
                set_err(err, err_bytes, "blk.%d.ssm_beta_alpha bad shape", il);
                return QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
            }
        } else if (!shape_eq_2d(&L->ssm_beta, n_embd, hp->ssm_dt_rank) ||
                   !shape_eq_2d(&L->ssm_alpha, n_embd, hp->ssm_dt_rank)) {
            set_err(err, err_bytes, "blk.%d missing ssm_beta_alpha or split ssm_beta+ssm_alpha", il);
            return QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
        }

        if (!shape_eq_conv1d(&L->ssm_conv1d, hp->ssm_conv_kernel, conv_dim) ||
            !shape_eq_1d(&L->ssm_dt_bias, hp->ssm_dt_rank) ||
            !shape_eq_1d(&L->ssm_a, hp->ssm_dt_rank) ||
            !shape_eq_1d(&L->ssm_norm, hp->ssm_state_size) ||
            !shape_eq_2d(&L->ssm_out, val_dim, n_embd)) {
            set_err(err, err_bytes, "blk.%d recurrent SSM tensor missing or bad shape", il);
            return QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
        }
    } else {
        const int64_t q_gate_dim = hp->key_length * hp->n_head * 2;
        const int64_t k_dim = hp->key_length * hp->n_head_kv;
        const int64_t v_dim = hp->value_length * hp->n_head_kv;
        const int64_t out_in = hp->key_length * hp->n_head;

        if (L->attn_qkv.present) {
            if (!shape_eq_2d(&L->attn_qkv, n_embd, q_gate_dim + k_dim + v_dim)) {
                set_err(err, err_bytes, "blk.%d merged attn_qkv bad shape", il);
                return QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
            }
        } else if (!shape_eq_2d(&L->attn_q, n_embd, q_gate_dim) ||
                   !shape_eq_2d(&L->attn_k, n_embd, k_dim) ||
                   !shape_eq_2d(&L->attn_v, n_embd, v_dim)) {
            set_err(err, err_bytes, "blk.%d full-attention Q/K/V missing or bad shape", il);
            return QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
        }

        if (!shape_eq_2d(&L->attn_output, out_in, n_embd) ||
            !shape_eq_1d(&L->attn_q_norm, hp->key_length) ||
            !shape_eq_1d(&L->attn_k_norm, hp->key_length)) {
            set_err(err, err_bytes, "blk.%d attn_output / q_norm / k_norm missing or bad shape", il);
            return QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
        }

        if (hp->compress_ratios[il] > 0 || L->indexer_q_proj.present) {
            const int64_t idx_dim = hp->indexer_key_length;
            if (!shape_eq_2d(&L->indexer_q_proj, n_embd, hp->indexer_head_count * idx_dim) ||
                !shape_eq_2d(&L->indexer_k_proj, n_embd, idx_dim) ||
                !shape_eq_1d(&L->indexer_q_norm, idx_dim) ||
                !shape_eq_1d(&L->indexer_k_norm, idx_dim)) {
                set_err(err, err_bytes, "blk.%d QSA indexer tensors missing or bad shape", il);
                return QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
            }
        }
    }

    if (hp->n_ple == 1 && il == hp->ple_layer) {
        const int64_t ple_emb_dim = hp->ple_head_dim * hp->ple_n_heads;
        if (!shape_eq_2d(&L->ple_key, ple_emb_dim, hc_dim) ||
            !shape_eq_2d(&L->ple_value, ple_emb_dim, n_embd) ||
            !shape_eq_hc_norm(&L->ple_norm_key, n_embd, hc) ||
            !shape_eq_hc_norm(&L->ple_norm_query, n_embd, hc) ||
            !shape_eq_hc_norm(&L->ple_norm_conv, n_embd, hc) ||
            !shape_eq_conv1d(&L->ple_conv1d, hp->ple_conv_kernel, hc_dim)) {
            set_err(err, err_bytes, "blk.%d PLE projection/norm/conv tensors missing or bad shape", il);
            return QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
        }
    }

    const int64_t n_ff_exp = hp->n_ff_exp_arr[il] > 0 ? hp->n_ff_exp_arr[il] : hp->n_ff_exp;
    if (hp->n_expert == 0) {
        if (!shape_eq_2d(&L->ffn_gate, n_embd, n_ff_exp) ||
            !shape_eq_2d(&L->ffn_up, n_embd, n_ff_exp) ||
            !shape_eq_2d(&L->ffn_down, n_ff_exp, n_embd)) {
            set_err(err, err_bytes, "blk.%d dense FFN tensors missing or bad shape", il);
            return QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
        }
    } else {
        if (!shape_eq_2d(&L->ffn_gate_inp, n_embd, hp->n_expert) ||
            !shape_eq_3d(&L->ffn_down_exps, n_ff_exp, n_embd, hp->n_expert)) {
            set_err(err, err_bytes, "blk.%d MoE router / down_exps missing or bad shape", il);
            return QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
        }
        if (L->ffn_gate_up_exps.present) {
            if (!shape_eq_3d(&L->ffn_gate_up_exps, n_embd, 2 * n_ff_exp, hp->n_expert)) {
                set_err(err, err_bytes, "blk.%d.ffn_gate_up_exps bad shape", il);
                return QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
            }
        } else if (!shape_eq_3d(&L->ffn_gate_exps, n_embd, n_ff_exp, hp->n_expert) ||
                   !shape_eq_3d(&L->ffn_up_exps, n_embd, n_ff_exp, hp->n_expert)) {
            set_err(err, err_bytes, "blk.%d MoE gate_exps / up_exps missing or bad shape", il);
            return QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
        }
        if (hp->n_ff_shexp > 0) {
            if (!shape_eq_1d(&L->ffn_gate_inp_shexp, n_embd) ||
                !shape_eq_2d(&L->ffn_gate_shexp, n_embd, hp->n_ff_shexp) ||
                !shape_eq_2d(&L->ffn_up_shexp, n_embd, hp->n_ff_shexp) ||
                !shape_eq_2d(&L->ffn_down_shexp, hp->n_ff_shexp, n_embd)) {
                set_err(err, err_bytes, "blk.%d shared expert tensors missing or bad shape", il);
                return QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
            }
        }
    }

    if (is_mtp) {
        const Qwen4NextNTensors *N = &L->nextn;
        if (!shape_eq_2d(&N->eh_proj, 2 * n_embd, n_embd) ||
            !shape_eq_1d(&N->enorm, n_embd) ||
            !shape_eq_hc_norm(&N->hnorm, n_embd, hc) ||
            !shape_eq_hc_norm(&N->hc_head_norm, n_embd, hc) ||
            !shape_eq_2d(&N->hc_head_down, hc_dim, hc_lr) ||
            !shape_eq_2d(&N->hc_head_up, hc_lr, hc_dim)) {
            set_err(err, err_bytes, "blk.%d.nextn MTP head tensors missing or bad shape", il);
            return QWEN4_ADMIT_BAD_MTP;
        }
    }
    return QWEN4_ADMIT_OK;
}

/* ---- Deterministic hyperparameter & shard admission (mirrors gguf-admit.coax) ---- */

static Qwen4AdmitCode admit_hparams_and_shards(Qwen4GGUF *g, const Qwen4ParseMeta *meta,
                                               char *err, size_t err_bytes) {
    Qwen4GGUFHParams *hp = &g->hp;
    if (!meta->has_arch || !meta->arch_is_qwen4exp) {
        set_err(err, err_bytes, "general.architecture must be 'qwen4exp'");
        return QWEN4_ADMIT_BAD_ARCH;
    }

    uint32_t split_cnt = g->shards[0].has_split_count ? g->shards[0].split_count : 0u;
    uint32_t expected_tensors = g->shards[0].split_tensors_count;
    if (g->n_shards < 1 || g->n_shards > QWEN4_MAX_SHARDS) {
        set_err(err, err_bytes, "invalid shard count %d", g->n_shards);
        return QWEN4_ADMIT_BAD_SHARDS;
    }
    if (split_cnt == 0) {
        if (g->n_shards != 1 || g->shards[0].split_no != 0 || g->shards[0].split_count != 0) {
            set_err(err, err_bytes, "unsplit GGUF has inconsistent shard metadata");
            return QWEN4_ADMIT_BAD_SHARDS;
        }
    } else {
        if ((int)split_cnt != g->n_shards) {
            set_err(err, err_bytes, "expected %u shards from split.count, opened %d", split_cnt, g->n_shards);
            return QWEN4_ADMIT_BAD_SHARDS;
        }
        for (int i = 0; i < g->n_shards; i++) {
            if (g->shards[i].split_no != (uint32_t)i || g->shards[i].split_count != split_cnt) {
                set_err(err, err_bytes, "shard %d has split.no=%u split.count=%u (expected %d of %u)",
                        i, g->shards[i].split_no, g->shards[i].split_count, i, split_cnt);
                return QWEN4_ADMIT_BAD_SHARDS;
            }
        }
    }

    uint64_t sum_tensors = 0;
    for (int i = 0; i < g->n_shards; i++) {
        if (g->shards[i].n_tensors == 0 && !(i == 0 && g->n_shards > 1)) {
            set_err(err, err_bytes, "shard %d contains zero tensors", i);
            return QWEN4_ADMIT_BAD_SHARDS;
        }
        sum_tensors += g->shards[i].n_tensors;
    }
    if (expected_tensors > 0 && sum_tensors != expected_tensors) {
        set_err(err, err_bytes, "total tensors across shards (%llu) != split.tensors.count (%u)",
                (unsigned long long)sum_tensors, expected_tensors);
        return QWEN4_ADMIT_BAD_SHARDS;
    }
    g->total_tensors = sum_tensors;

    if (hp->n_layer_nextn < 0 || hp->n_layer_nextn > 1 ||
        hp->n_layer_all < 1 + hp->n_layer_nextn || hp->n_layer_all > QWEN4_MAX_LAYERS) {
        set_err(err, err_bytes, "invalid layer counts: block_count=%lld nextn=%lld",
                (long long)hp->n_layer_all, (long long)hp->n_layer_nextn);
        return QWEN4_ADMIT_BAD_LAYERS;
    }
    hp->n_layer = hp->n_layer_all - hp->n_layer_nextn;

    if (meta->has_recr_arr) {
        if ((int64_t)meta->recr_arr_len < hp->n_layer_all) {
            set_err(err, err_bytes, "recurrent_layers array length %llu < block_count %lld",
                    (unsigned long long)meta->recr_arr_len, (long long)hp->n_layer_all);
            return QWEN4_ADMIT_BAD_LAYERS;
        }
    } else {
        if (hp->full_attention_interval < 1) {
            set_err(err, err_bytes, "full_attention_interval must be >= 1");
            return QWEN4_ADMIT_BAD_ATTN;
        }
        for (int64_t i = 0; i < hp->n_layer_all; i++) {
            hp->is_recurrent[i] = (i < hp->n_layer && ((i + 1) % hp->full_attention_interval != 0)) ? 1u : 0u;
        }
    }

    if (meta->has_compress_scalar) {
        for (int64_t i = 0; i < hp->n_layer_all; i++) {
            hp->compress_ratios[i] = hp->is_recurrent[i] ? 0 : meta->compress_scalar;
        }
    } else if (meta->compress_arr_len > 0 && (int64_t)meta->compress_arr_len < hp->n_layer_all) {
        set_err(err, err_bytes, "compress_ratios array length %llu < block_count %lld",
                (unsigned long long)meta->compress_arr_len, (long long)hp->n_layer_all);
        return QWEN4_ADMIT_BAD_COMPRESS_RATIO;
    }

    if (hp->context_length < 1 || hp->n_embd < 1) {
        set_err(err, err_bytes, "invalid context_length=%lld or n_embd=%lld",
                (long long)hp->context_length, (long long)hp->n_embd);
        return QWEN4_ADMIT_BAD_DIMS;
    }
    if (hp->n_head < 1 || hp->n_head_kv < 1 || (hp->n_head % hp->n_head_kv) != 0 ||
        hp->key_length < 1 || hp->value_length != hp->key_length) {
        set_err(err, err_bytes, "invalid GQA attention hyperparameters");
        return QWEN4_ADMIT_BAD_ATTN;
    }
    if (meta->rope_sec_len < 4 || hp->rope_dim < 2 || (hp->rope_dim % 2) != 0 || hp->rope_dim > hp->key_length ||
        hp->rope_sections[0] < 0 || hp->rope_sections[1] < 0 || hp->rope_sections[2] < 0 || hp->rope_sections[3] < 0 ||
        2 * (hp->rope_sections[0] + hp->rope_sections[1] + hp->rope_sections[2] + hp->rope_sections[3]) != hp->rope_dim) {
        set_err(err, err_bytes, "invalid IMRoPE dimension_count / dimension_sections");
        return QWEN4_ADMIT_BAD_ROPE;
    }
    if (hp->ssm_conv_kernel < 1 || hp->ssm_state_size < 1 || hp->ssm_group_count < 1 ||
        hp->ssm_dt_rank < 1 || hp->ssm_inner_size < 1 ||
        (hp->ssm_dt_rank % hp->ssm_group_count) != 0 ||
        hp->ssm_state_size * hp->ssm_dt_rank != hp->ssm_inner_size) {
        set_err(err, err_bytes, "invalid Gated DeltaNet SSM hyperparameters");
        return QWEN4_ADMIT_BAD_SSM;
    }
    if (hp->n_expert < 0 || hp->n_ff_exp < 1 || hp->n_ff_shexp < 0 ||
        (hp->n_expert > 0 && (hp->n_expert_used < 1 || hp->n_expert_used > hp->n_expert))) {
        set_err(err, err_bytes, "invalid MoE hyperparameters");
        return QWEN4_ADMIT_BAD_MOE;
    }
    if (hp->hc_count <= 1 || hp->hc_count > 16 || hp->hc_lowrank < 1) {
        set_err(err, err_bytes, "invalid hyper_connection count=%lld low_rank=%lld",
                (long long)hp->hc_count, (long long)hp->hc_lowrank);
        return QWEN4_ADMIT_BAD_HC;
    }
    hp->hc_dim = hp->hc_count * hp->n_embd;

    if (hp->indexer_head_count < 1 || hp->indexer_key_length < 1 || hp->indexer_top_k < 1) {
        set_err(err, err_bytes, "invalid QSA indexer hyperparameters");
        return QWEN4_ADMIT_BAD_INDEXER;
    }

    for (int64_t il = hp->n_layer; il < hp->n_layer_all; il++) {
        if (hp->is_recurrent[il]) {
            set_err(err, err_bytes, "MTP NextN layer %lld cannot be recurrent", (long long)il);
            return QWEN4_ADMIT_BAD_MTP;
        }
    }

    int64_t kpool = 0;
    for (int64_t il = 0; il < hp->n_layer_all; il++) {
        int64_t r = hp->compress_ratios[il];
        if (r < 0) return QWEN4_ADMIT_BAD_COMPRESS_RATIO;
        if (r == 0) continue;
        if (hp->is_recurrent[il] || r == 1 || (hp->indexer_top_k % r) != 0 || (kpool != 0 && r != kpool)) {
            set_err(err, err_bytes, "invalid QSA compress_ratio=%lld on layer %lld (top_k=%lld, kpool=%lld)",
                    (long long)r, (long long)il, (long long)hp->indexer_top_k, (long long)kpool);
            return QWEN4_ADMIT_BAD_COMPRESS_RATIO;
        }
        kpool = r;
    }
    hp->indexer_kpool = kpool;

    if (hp->n_ple < 0 || hp->n_ple > 1) {
        set_err(err, err_bytes, "qwen4exp.ple.layers count %lld unsupported (at most 1 PLE layer)", (long long)hp->n_ple);
        return QWEN4_ADMIT_BAD_PLE_COUNT;
    }
    if (hp->n_ple == 0) {
        hp->ple_layer = -1;
        hp->ple_n_heads = 0;
        hp->ple_min_rows = 0;
    } else {
        if (hp->ple_layer < 0 || hp->ple_layer >= hp->n_layer || !hp->is_recurrent[hp->ple_layer]) {
            set_err(err, err_bytes, "PLE layer %lld must be a trunk recurrent layer (< %lld)",
                    (long long)hp->ple_layer, (long long)hp->n_layer);
            return QWEN4_ADMIT_BAD_PLE_LAYER;
        }
        if (hp->ple_ngram_size < 2 || hp->ple_ngram_size > QWEN4_MAX_PLE_NGRAM ||
            hp->ple_heads_per_ngram < 1 || hp->ple_heads_per_ngram > QWEN4_MAX_PLE_HEADS) {
            set_err(err, err_bytes, "PLE ngram_size=%lld heads_per_ngram=%lld out of range",
                    (long long)hp->ple_ngram_size, (long long)hp->ple_heads_per_ngram);
            return QWEN4_ADMIT_BAD_PLE_HPARAMS;
        }
        int64_t n_heads = (hp->ple_ngram_size - 1) * hp->ple_heads_per_ngram;
        if (n_heads < 1 || n_heads > QWEN4_MAX_PLE_HEADS ||
            hp->ple_conv_kernel < 1 || hp->ple_head_dim < 1 ||
            hp->ple_eos_token_id < 0 || hp->ple_image_token_id < 0 ||
            (int64_t)meta->ple_mult_len < hp->ple_ngram_size ||
            (int64_t)meta->ple_off_len < n_heads ||
            (int64_t)meta->ple_voc_len < n_heads) {
            set_err(err, err_bytes, "incomplete or invalid PLE hyperparameters / array lengths");
            return QWEN4_ADMIT_BAD_PLE_HPARAMS;
        }
        hp->ple_n_heads = n_heads;
        hp->ple_embd_token = (int32_t)(hp->ple_image_token_id != 0 ? hp->ple_image_token_id : hp->ple_eos_token_id);

        int64_t min_rows = 0;
        for (int64_t h = 0; h < n_heads; h++) {
            int64_t off = (int64_t)hp->ple_head_offsets[h];
            int64_t voc = (int64_t)hp->ple_head_vocab_sizes[h];
            if (off < 0 || voc < 1 || off > (int64_t)INT32_MAX - voc) {
                set_err(err, err_bytes, "PLE head %lld range [%lld, %lld+%lld) overflows int32",
                        (long long)h, (long long)off, (long long)off, (long long)voc);
                return QWEN4_ADMIT_BAD_PLE_RANGE;
            }
            if (off + voc > min_rows) min_rows = off + voc;
        }
        hp->ple_min_rows = min_rows;
    }

    return QWEN4_ADMIT_OK;
}

/* ---- Automatic 16 GB 2D Trunk Planar Q4S4 ("Q4R2" v2) Repack & Zero-Copy Mmap Disk Cache ---- */

#define QWEN4_REPACK_MAGIC          0x32523451u /* "Q4R2" little-endian */
#define QWEN4_REPACK_VERSION        2u
#define QWEN4_REPACK_ALIGN          64ULL
#define QWEN4_REPACK_PAGE_ALIGN     16384ULL
#define QWEN4_REPACK_CHUNK_ROWS     128u

/* 64-byte aligned file header ("Q4R2" v2) */
typedef struct {
    uint8_t  magic[4];
    uint32_t version;
    uint32_t n_tensors;
    uint32_t flags;
    uint64_t key_hash;
    uint64_t total_payload_bytes;
    uint64_t file_bytes;
    uint8_t  reserved[24];
} Qwen4RepackHeader;

/* 64-byte aligned tensor directory entry */
typedef struct {
    uint64_t name_hash;
    uint32_t orig_type;
    uint32_t new_type;
    uint64_t rows;
    uint64_t cols;
    uint64_t offset;
    uint64_t byte_len;
    uint64_t reserved[2];
} Qwen4RepackEntry;

_Static_assert(sizeof(Qwen4RepackHeader) == 64, "Qwen4RepackHeader must be 64 bytes");
_Static_assert(sizeof(Qwen4RepackEntry)  == 64, "Qwen4RepackEntry must be 64 bytes");

typedef struct {
    Qwen4Tensor *t;
    char         name[96];
    uint64_t     name_hash;
    uint32_t     orig_type;
    uint64_t     cols;
    uint64_t     rows;
    uint64_t     orig_bytes;
    uint64_t     new_bytes;
    uint64_t     dst_offset;
    int          is_mtp;
} Qwen4RepackCand;

typedef struct {
    uint32_t cand_idx;
    uint32_t row_start;
    uint32_t row_count;
} Qwen4RepackChunk;

static void wr_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu);
    p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static void wr_le64(uint8_t *p, uint64_t v) {
    wr_le32(p, (uint32_t)(v & 0xffffffffu));
    wr_le32(p + 4, (uint32_t)(v >> 32));
}

static uint64_t rd_le64(const uint8_t *p) {
    return (uint64_t)rd_le32(p) | ((uint64_t)rd_le32(p + 4) << 32);
}

static uint64_t fnv1a_mix(uint64_t h, const void *data, size_t n) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t fnv1a_mix_u64(uint64_t h, uint64_t v) {
    uint8_t b[8];
    wr_le64(b, v);
    return fnv1a_mix(h, b, sizeof(b));
}

void qwen4_pack_4rows_q4k_to_q4s4(const uint8_t *const q4k_rows[4], uint8_t *dst_4rows, uint64_t cols) {
    uint64_t steps = cols / 256ULL;
    for (uint64_t st = 0; st < steps; st++) {
        uint8_t *tile = dst_4rows + (size_t)st * 592u;
        uint8_t  sc[4][8];
        uint8_t  mn[4][8];
        uint16_t d16[4];
        uint16_t dm16[4];
        for (int dr = 0; dr < 4; dr++) {
            const uint8_t *b = q4k_rows[dr] + (size_t)st * 144u;
            d16[dr]  = rd_le16(b + 0);
            dm16[dr] = rd_le16(b + 2);
            const uint8_t *sc12  = b + 4;
            const uint8_t *qs128 = b + 16;
            for (int is = 0; is < 4; is++) {
                sc[dr][is] = sc12[is] & 63u;
                mn[dr][is] = sc12[is + 4] & 63u;
            }
            for (int is = 4; is < 8; is++) {
                sc[dr][is] = (uint8_t)((sc12[is + 4] & 15u) | ((sc12[is - 4] >> 6) << 4));
                mn[dr][is] = (uint8_t)((sc12[is + 4] >> 4)  | ((sc12[is]     >> 6) << 4));
            }
            for (int lane = 0; lane < 32; lane++) {
                int is   = lane >> 2;
                int sub4 = lane & 3;
                uint32_t sh = (uint32_t)((is & 1) * 4);
                const uint8_t *qp = qs128 + (size_t)(is >> 1) * 32u + (size_t)sub4 * 8u;
                uint32_t lo = (rd_le32(qp + 0) >> sh) & 0x0f0f0f0fu;
                uint32_t hi = (rd_le32(qp + 4) >> sh) & 0x0f0f0f0fu;
                wr_le32(tile + (size_t)(lane * 4 + dr) * 4u, lo | (hi << 4));
            }
        }
        for (int is = 0; is < 8; is++) {
            wr_le32(tile + (size_t)(128 + is) * 4u,
                    (uint32_t)sc[0][is] | ((uint32_t)sc[1][is] << 8) |
                    ((uint32_t)sc[2][is] << 16) | ((uint32_t)sc[3][is] << 24));
            wr_le32(tile + (size_t)(136 + is) * 4u,
                    (uint32_t)mn[0][is] | ((uint32_t)mn[1][is] << 8) |
                    ((uint32_t)mn[2][is] << 16) | ((uint32_t)mn[3][is] << 24));
        }
        for (int dr = 0; dr < 4; dr++) {
            wr_le32(tile + (size_t)(144 + dr) * 4u, (uint32_t)d16[dr] | ((uint32_t)dm16[dr] << 16));
        }
    }
}

int qwen4_dequant_q4s4_row_f32(const uint8_t *strip_base, int dr, float *dst, int64_t cols) {
    if (!strip_base || !dst || dr < 0 || dr > 3 || cols < 0 || (cols % 256) != 0) return 1;
    int64_t steps = cols / 256;
    for (int64_t st = 0; st < steps; st++) {
        const uint8_t *tile = strip_base + (size_t)st * 592u;
        uint32_t dmw  = rd_le32(tile + (size_t)(144 + dr) * 4u);
        float    d    = qwen4_fp16_to_f32((uint16_t)(dmw & 0xffffu));
        float    dmin = qwen4_fp16_to_f32((uint16_t)(dmw >> 16));
        for (int is = 0; is < 8; is++) {
            uint32_t sc = (rd_le32(tile + (size_t)(128 + is) * 4u) >> (dr * 8)) & 0xffu;
            uint32_t mn = (rd_le32(tile + (size_t)(136 + is) * 4u) >> (dr * 8)) & 0xffu;
            float dl = d * (float)sc;
            float ml = dmin * (float)mn;
            for (int sub4 = 0; sub4 < 4; sub4++) {
                int lane = is * 4 + sub4;
                uint32_t qw = rd_le32(tile + (size_t)(lane * 4 + dr) * 4u);
                float *y = dst + st * 256 + is * 32 + sub4 * 8;
                for (int b = 0; b < 4; b++) {
                    y[b]     = dl * (float)((qw >> (b * 8))     & 0x0fu) - ml;
                    y[b + 4] = dl * (float)((qw >> (b * 8 + 4)) & 0x0fu) - ml;
                }
            }
        }
    }
    return 0;
}

static int qwen4_is_sub4b_expert_type(uint32_t t) {
    return t == QWEN4_GGML_IQ2_XXS ||
           t == QWEN4_GGML_IQ2_XS  ||
           t == QWEN4_GGML_IQ2_S   ||
           t == QWEN4_GGML_IQ3_XXS ||
           t == QWEN4_GGML_IQ3_S;
}

static int qwen4_is_oversized_trunk_type(uint32_t t) {
    return t == QWEN4_GGML_Q8_0 ||
           t == QWEN4_GGML_Q6_K ||
           t == QWEN4_GGML_Q5_K ||
           t == QWEN4_GGML_Q5_0 ||
           t == QWEN4_GGML_Q5_1 ||
           t == QWEN4_GGML_BF16;
}

static void qwen4_repack_add_cand(Qwen4RepackCand *cands, int *n_cands, int cap,
                                  Qwen4Tensor *t, const char *name, int is_mtp, int q4k_only) {
    if (!t || !t->present || !t->data || t->host_lazy || *n_cands >= cap) return;
    if (t->ndims != 2 || t->dims[0] < 256ULL || (t->dims[0] % 256ULL) != 0 || t->dims[1] < 1ULL) return;
    int is_q4k = (t->type == QWEN4_GGML_Q4_K);
    if (q4k_only && !is_q4k) return;
    if (!is_q4k && !qwen4_is_oversized_trunk_type(t->type)) return;

    uint64_t new_bytes = qwen4_type_tensor_bytes(QWEN4_GGML_Q4_S4, 2, t->dims);
    if (new_bytes == 0 || (!is_q4k && new_bytes >= t->nbytes)) return;

    Qwen4RepackCand *c = &cands[(*n_cands)++];
    memset(c, 0, sizeof(*c));
    c->t = t;
    snprintf(c->name, sizeof(c->name), "%s", name);
    c->name_hash = fnv1a_bytes(c->name, strlen(c->name));
    c->orig_type = t->type;
    c->cols = t->dims[0];
    c->rows = t->dims[1];
    c->orig_bytes = t->nbytes;
    c->new_bytes = new_bytes;
    c->is_mtp = is_mtp;
}

static int qwen4_mkdir_p(const char *dir) {
    if (!dir || !dir[0]) return -1;
    char tmp[1024];
    size_t len = strlen(dir);
    if (len >= sizeof(tmp)) return -1;
    memcpy(tmp, dir, len + 1);

    while (len > 1 && (tmp[len - 1] == '/' || tmp[len - 1] == '\\')) {
        tmp[--len] = '\0';
    }

    for (size_t i = 1; i <= len; i++) {
        char ch = tmp[i];
        if (ch == '/' || ch == '\\' || ch == '\0') {
#ifdef _WIN32
            if (i == 2 && tmp[1] == ':') continue;
            tmp[i] = '\0';
            if (_mkdir(tmp) != 0 && errno != EEXIST) {
                DWORD attr = GetFileAttributesA(tmp);
                if (attr == INVALID_FILE_ATTRIBUTES || !(attr & FILE_ATTRIBUTE_DIRECTORY)) return -1;
            }
#else
            tmp[i] = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) {
                struct stat st;
                if (stat(tmp, &st) != 0 || !S_ISDIR(st.st_mode)) return -1;
            }
#endif
            tmp[i] = ch;
        }
    }
    return 0;
}

static int qwen4_resolve_repack_cache_dir(char *out, size_t cap) {
    const char *envs[3] = {
        getenv("QWEN4_REPACK_CACHE_DIR"),
        getenv("QWEN4_CACHE_DIR"),
        getenv("QWEN4_PREFIX_CACHE_DIR")
    };
    for (int i = 0; i < 3; i++) {
        if (envs[i] && envs[i][0]) {
            int n = snprintf(out, cap, "%s", envs[i]);
            return (n > 0 && (size_t)n < cap) ? 0 : -1;
        }
    }
    const char *home = getenv("HOME");
#ifdef _WIN32
    if (!home || !home[0]) home = getenv("USERPROFILE");
#endif
    if (!home || !home[0]) return -1;
    int n = snprintf(out, cap, "%s/.openagents/cache/psionic", home);
    return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

static uint64_t qwen4_mix_shard_identity(uint64_t h, const Qwen4Shard *sh) {
#ifdef _WIN32
    h = fnv1a_mix(h, sh->path, strlen(sh->path));
    WIN32_FILE_ATTRIBUTE_DATA fad;
    if (GetFileAttributesExA(sh->path, GetFileExInfoStandard, &fad)) {
        h = fnv1a_mix_u64(h, (uint64_t)fad.ftLastWriteTime.dwLowDateTime |
                             ((uint64_t)fad.ftLastWriteTime.dwHighDateTime << 32));
    }
#else
    char resolved[PATH_MAX];
    const char *canon = realpath(sh->path, resolved);
    const char *use_p = canon ? canon : sh->path;
    h = fnv1a_mix(h, use_p, strlen(use_p));
    struct stat st;
    if (stat(sh->path, &st) == 0) {
        h = fnv1a_mix_u64(h, (uint64_t)st.st_mtime);
#ifdef __APPLE__
        h = fnv1a_mix_u64(h, (uint64_t)st.st_mtimespec.tv_nsec);
#else
        h = fnv1a_mix_u64(h, (uint64_t)st.st_mtim.tv_nsec);
#endif
    }
#endif
    h = fnv1a_mix_u64(h, (uint64_t)sh->file_size);
    h = fnv1a_mix_u64(h, sh->data_offset);
    if (sh->map && sh->file_size > 0) {
        size_t hdr_n = (size_t)(sh->data_offset < sh->file_size ? sh->data_offset : sh->file_size);
        if (hdr_n > 65536u) hdr_n = 65536u;
        h = fnv1a_mix(h, sh->map, hdr_n);
    }
    return h;
}

static void qwen4_emit_repack_progress(int pct, uint64_t done_bytes, uint64_t total_bytes) {
    const char *st_env = getenv("PSIONIC_QWEN4_STATUS");
    if (st_env && strcmp(st_env, "0") == 0) return;
    uint64_t total_mb = (total_bytes + 524288ULL) >> 20;
    if (total_mb == 0 && total_bytes > 0) total_mb = 1;
    uint64_t done_mb = (pct >= 100) ? total_mb : ((done_bytes + 524288ULL) >> 20);
    if (done_mb > total_mb) done_mb = total_mb;
    fprintf(stderr,
            "[psionic-qwen4-status] {\"phase\":\"repack\",\"repack_pct\":%d,\"repack_done_mb\":%llu,\"repack_total_mb\":%llu}\n",
            pct,
            (unsigned long long)done_mb,
            (unsigned long long)total_mb);
    fflush(stderr);
}

static int qwen4_try_map_repack_cache(const char *cache_path,
                                      uint64_t expected_key,
                                      const Qwen4RepackCand *cands,
                                      int n_cands,
                                      uint64_t expected_payload_bytes,
                                      uint64_t expected_file_bytes,
                                      Qwen4Map *out_map) {
    uint8_t *base = NULL;
    size_t fsize = 0, msize = 0;
    if (qwen4_map_file(cache_path, &base, &fsize, &msize, NULL, 0) != QWEN4_ADMIT_OK) {
        return -1;
    }
    size_t table_bytes = 64u + (size_t)n_cands * 64u;
    if (fsize != (size_t)expected_file_bytes || fsize < table_bytes) {
        qwen4_unmap_file(base, msize);
        return -1;
    }

    uint32_t magic     = rd_le32(base + 0);
    uint32_t version   = rd_le32(base + 4);
    uint32_t n_tensors = rd_le32(base + 8);
    uint64_t key_hash  = rd_le64(base + 16);
    uint64_t payload_b = rd_le64(base + 24);
    uint64_t file_b    = rd_le64(base + 32);

    if (magic != QWEN4_REPACK_MAGIC ||
        version != QWEN4_REPACK_VERSION ||
        n_tensors != (uint32_t)n_cands ||
        key_hash != expected_key ||
        payload_b != expected_payload_bytes ||
        file_b != expected_file_bytes) {
        qwen4_unmap_file(base, msize);
        return -1;
    }

    uint64_t sum_payload = 0;
    for (int i = 0; i < n_cands; i++) {
        const uint8_t *ep = base + 64u + (size_t)i * 64u;
        uint64_t name_h    = rd_le64(ep + 0);
        uint32_t orig_type = rd_le32(ep + 8);
        uint32_t new_type  = rd_le32(ep + 12);
        uint64_t rows      = rd_le64(ep + 16);
        uint64_t cols      = rd_le64(ep + 24);
        uint64_t offset    = rd_le64(ep + 32);
        uint64_t byte_len  = rd_le64(ep + 40);

        if (name_h != cands[i].name_hash ||
            orig_type != cands[i].orig_type ||
            new_type != QWEN4_GGML_Q4_S4 ||
            rows != cands[i].rows ||
            cols != cands[i].cols ||
            offset != cands[i].dst_offset ||
            (offset & (QWEN4_REPACK_ALIGN - 1ULL)) != 0 ||
            byte_len != cands[i].new_bytes ||
            offset < (uint64_t)table_bytes ||
            offset > (uint64_t)fsize ||
            byte_len > (uint64_t)fsize - offset) {
            qwen4_unmap_file(base, msize);
            return -1;
        }
        sum_payload += byte_len;
    }
    if (sum_payload != expected_payload_bytes) {
        qwen4_unmap_file(base, msize);
        return -1;
    }

    memset(out_map, 0, sizeof(*out_map));
    out_map->base = base;
    out_map->file_size = fsize;
    out_map->map_size = msize;
    snprintf(out_map->path, sizeof(out_map->path), "%s", cache_path);
    return 0;
}

#ifndef _WIN32
static int qwen4_pwrite_all(int fd, const uint8_t *buf, size_t len, uint64_t offset) {
    size_t done = 0;
    while (done < len) {
        ssize_t w = pwrite(fd, buf + done, len - done, (off_t)(offset + (uint64_t)done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        done += (size_t)w;
    }
    return 0;
}

typedef struct {
    int                     fd;
    const Qwen4RepackCand  *cands;
    const Qwen4RepackChunk *chunks;
    size_t                  n_chunks;
    size_t                  next_chunk;
    uint64_t                max_cols;
    size_t                  max_chunk_dst_bytes;
    uint64_t                total_src_bytes;
    uint64_t                done_src_bytes;
    int                     next_milestone;
    int                     failed;
    pthread_mutex_t         mu;
} Qwen4RepackShared;

static void *qwen4_repack_worker(void *arg) {
    Qwen4RepackShared *sh = (Qwen4RepackShared *)arg;
    size_t max_q4k_rb = (size_t)(sh->max_cols / 256ULL) * 144u;
    float   *row_f32  = (float *)malloc((size_t)sh->max_cols * sizeof(float));
    uint8_t *q4k_tmp  = (uint8_t *)calloc(5u, max_q4k_rb ? max_q4k_rb : 144u);
    uint8_t *q4_buf   = (uint8_t *)malloc(sh->max_chunk_dst_bytes);
    if (!row_f32 || !q4k_tmp || !q4_buf) {
        free(row_f32);
        free(q4k_tmp);
        free(q4_buf);
        pthread_mutex_lock(&sh->mu);
        sh->failed = 1;
        pthread_mutex_unlock(&sh->mu);
        return NULL;
    }
    const uint8_t *zero_q4k = q4k_tmp + 4u * max_q4k_rb;

    for (;;) {
        pthread_mutex_lock(&sh->mu);
        if (sh->failed || sh->next_chunk >= sh->n_chunks) {
            pthread_mutex_unlock(&sh->mu);
            break;
        }
        size_t idx = sh->next_chunk++;
        pthread_mutex_unlock(&sh->mu);

        const Qwen4RepackChunk *ck = &sh->chunks[idx];
        const Qwen4RepackCand  *c  = &sh->cands[ck->cand_idx];
        uint64_t src_rb  = qwen4_type_row_bytes(c->orig_type, c->cols);
        uint64_t q4k_rb  = (c->cols / 256ULL) * 144ULL;
        uint64_t dst_rb  = (c->cols / 256ULL) * 148ULL;
        uint32_t pad_cnt = ((ck->row_count + 3u) / 4u) * 4u;
        const uint8_t *src_base = c->t->data + (uint64_t)ck->row_start * src_rb;

        int local_err = 0;
        for (uint32_t r = 0; r < pad_cnt && !local_err; r += 4u) {
            const uint8_t *ptrs[4];
            if (c->orig_type == QWEN4_GGML_Q4_K) {
                for (uint32_t dr = 0; dr < 4u; dr++) {
                    ptrs[dr] = (r + dr < ck->row_count) ? (src_base + (uint64_t)(r + dr) * src_rb) : zero_q4k;
                }
            } else {
                for (uint32_t dr = 0; dr < 4u; dr++) {
                    if (r + dr < ck->row_count) {
                        uint8_t *trow = q4k_tmp + (size_t)dr * (size_t)q4k_rb;
                        if (qwen4_dequant_row_f32(c->orig_type, src_base + (uint64_t)(r + dr) * src_rb,
                                                  row_f32, (int64_t)c->cols) != 0 ||
                            qwen4_quantize_row_q4_K(row_f32, trow, (int64_t)c->cols) != 0) {
                            local_err = 1;
                            break;
                        }
                        ptrs[dr] = trow;
                    } else {
                        ptrs[dr] = zero_q4k;
                    }
                }
            }
            if (!local_err) {
                qwen4_pack_4rows_q4k_to_q4s4(ptrs, q4_buf + (size_t)r * (size_t)dst_rb, c->cols);
            }
        }
        if (!local_err) {
            uint64_t dst_off = c->dst_offset + (uint64_t)ck->row_start * dst_rb;
            size_t   dst_len = (size_t)pad_cnt * (size_t)dst_rb;
            if (qwen4_pwrite_all(sh->fd, q4_buf, dst_len, dst_off) != 0) {
                local_err = 1;
            }
        }

        uint64_t chunk_src_b = (uint64_t)ck->row_count * src_rb;
        pthread_mutex_lock(&sh->mu);
        if (local_err) {
            sh->failed = 1;
        } else {
            sh->done_src_bytes += chunk_src_b;
            while (sh->next_milestone <= 3 &&
                   sh->done_src_bytes * 4ULL >= sh->total_src_bytes * (uint64_t)sh->next_milestone) {
                qwen4_emit_repack_progress(sh->next_milestone * 25,
                                           sh->done_src_bytes,
                                           sh->total_src_bytes);
                sh->next_milestone++;
            }
        }
        pthread_mutex_unlock(&sh->mu);
    }

    free(row_f32);
    free(q4k_tmp);
    free(q4_buf);
    return NULL;
}
#endif

static int qwen4_build_repack_cache_file(const char *cache_path,
                                         uint64_t key_hash,
                                         uint32_t flags,
                                         const Qwen4RepackCand *cands,
                                         int n_cands,
                                         uint64_t total_src_bytes,
                                         uint64_t total_payload_bytes,
                                         uint64_t total_file_bytes) {
    static unsigned int s_tmp_seq = 0;
    unsigned int seq = ++s_tmp_seq;
    char tmp_path[1100];
#ifdef _WIN32
    unsigned long pid = (unsigned long)GetCurrentProcessId();
#else
    unsigned long pid = (unsigned long)getpid();
#endif
    int tn = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%lu.%u", cache_path, pid, seq);
    if (tn <= 0 || (size_t)tn >= sizeof(tmp_path)) return -1;

    size_t hdr_table_bytes = 64u + (size_t)n_cands * 64u;
    uint8_t *hdr_buf = (uint8_t *)calloc(1, hdr_table_bytes);
    if (!hdr_buf) return -1;

    wr_le32(hdr_buf + 0,  QWEN4_REPACK_MAGIC);
    wr_le32(hdr_buf + 4,  QWEN4_REPACK_VERSION);
    wr_le32(hdr_buf + 8,  (uint32_t)n_cands);
    wr_le32(hdr_buf + 12, flags);
    wr_le64(hdr_buf + 16, key_hash);
    wr_le64(hdr_buf + 24, total_payload_bytes);
    wr_le64(hdr_buf + 32, total_file_bytes);

    for (int i = 0; i < n_cands; i++) {
        uint8_t *ep = hdr_buf + 64u + (size_t)i * 64u;
        wr_le64(ep + 0,  cands[i].name_hash);
        wr_le32(ep + 8,  cands[i].orig_type);
        wr_le32(ep + 12, QWEN4_GGML_Q4_S4);
        wr_le64(ep + 16, cands[i].rows);
        wr_le64(ep + 24, cands[i].cols);
        wr_le64(ep + 32, cands[i].dst_offset);
        wr_le64(ep + 40, cands[i].new_bytes);
    }

#ifdef _WIN32
    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) {
        free(hdr_buf);
        return -1;
    }
    uint64_t max_cols = 256;
    for (int i = 0; i < n_cands; i++) {
        if (cands[i].cols > max_cols) max_cols = cands[i].cols;
    }
    size_t   max_q4k_rb = (size_t)(max_cols / 256ULL) * 144u;
    float   *row_f32 = (float *)malloc((size_t)max_cols * sizeof(float));
    uint8_t *q4k_tmp = (uint8_t *)calloc(5u, max_q4k_rb ? max_q4k_rb : 144u);
    uint8_t *row_s4  = (uint8_t *)malloc((size_t)(max_cols / 256ULL) * 592u);
    uint8_t  zeros[4096];
    memset(zeros, 0, sizeof(zeros));

    int ok = (row_f32 != NULL && q4k_tmp != NULL && row_s4 != NULL);
    const uint8_t *zero_q4k = q4k_tmp ? (q4k_tmp + 4u * max_q4k_rb) : NULL;
    if (ok && fwrite(hdr_buf, 1, hdr_table_bytes, fp) != hdr_table_bytes) ok = 0;
    free(hdr_buf);

    if (ok) qwen4_emit_repack_progress(0, 0, total_src_bytes);
    uint64_t cur_pos = (uint64_t)hdr_table_bytes;
    uint64_t done_src = 0;
    int next_ms = 1;

    for (int i = 0; i < n_cands && ok; i++) {
        const Qwen4RepackCand *c = &cands[i];
        while (cur_pos < c->dst_offset) {
            size_t pad = (size_t)(c->dst_offset - cur_pos);
            if (pad > sizeof(zeros)) pad = sizeof(zeros);
            if (fwrite(zeros, 1, pad, fp) != pad) { ok = 0; break; }
            cur_pos += pad;
        }
        if (!ok) break;
        uint64_t src_rb  = qwen4_type_row_bytes(c->orig_type, c->cols);
        uint64_t q4k_rb  = (c->cols / 256ULL) * 144ULL;
        uint64_t tile_rb = (c->cols / 256ULL) * 592ULL;
        for (uint64_t r = 0; r < c->rows; r += 4ULL) {
            const uint8_t *ptrs[4];
            for (uint64_t dr = 0; dr < 4ULL; dr++) {
                if (r + dr < c->rows) {
                    if (c->orig_type == QWEN4_GGML_Q4_K) {
                        ptrs[dr] = c->t->data + (r + dr) * src_rb;
                    } else {
                        uint8_t *trow = q4k_tmp + (size_t)dr * (size_t)q4k_rb;
                        if (qwen4_dequant_row_f32(c->orig_type, c->t->data + (r + dr) * src_rb, row_f32, (int64_t)c->cols) != 0 ||
                            qwen4_quantize_row_q4_K(row_f32, trow, (int64_t)c->cols) != 0) {
                            ok = 0;
                            break;
                        }
                        ptrs[dr] = trow;
                    }
                    done_src += src_rb;
                } else {
                    ptrs[dr] = zero_q4k;
                }
            }
            if (!ok) break;
            qwen4_pack_4rows_q4k_to_q4s4(ptrs, row_s4, c->cols);
            if (fwrite(row_s4, 1, (size_t)tile_rb, fp) != (size_t)tile_rb) {
                ok = 0;
                break;
            }
            cur_pos += tile_rb;
            while (next_ms <= 3 && done_src * 4ULL >= total_src_bytes * (uint64_t)next_ms) {
                qwen4_emit_repack_progress(next_ms * 25, done_src, total_src_bytes);
                next_ms++;
            }
        }
    }
    while (ok && cur_pos < total_file_bytes) {
        size_t pad = (size_t)(total_file_bytes - cur_pos);
        if (pad > sizeof(zeros)) pad = sizeof(zeros);
        if (fwrite(zeros, 1, pad, fp) != pad) { ok = 0; break; }
        cur_pos += pad;
    }
    free(row_f32);
    free(q4k_tmp);
    free(row_s4);
    if (ok && fflush(fp) != 0) ok = 0;
    if (ok && _commit(_fileno(fp)) != 0) ok = 0;
    if (fclose(fp) != 0) ok = 0;
    if (!ok || !MoveFileExA(tmp_path, cache_path, MOVEFILE_REPLACE_EXISTING)) {
        _unlink(tmp_path);
        return -1;
    }
    qwen4_emit_repack_progress(100, total_src_bytes, total_src_bytes);
    return 0;
#else
    int fd = open(tmp_path, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        free(hdr_buf);
        return -1;
    }
    if (ftruncate(fd, (off_t)total_file_bytes) != 0 ||
        qwen4_pwrite_all(fd, hdr_buf, hdr_table_bytes, 0) != 0) {
        free(hdr_buf);
        close(fd);
        unlink(tmp_path);
        return -1;
    }
    free(hdr_buf);

    size_t n_chunks = 0;
    uint64_t max_cols = 256;
    size_t max_chunk_dst = 592;
    for (int i = 0; i < n_cands; i++) {
        uint64_t rows = cands[i].rows;
        n_chunks += (size_t)((rows + QWEN4_REPACK_CHUNK_ROWS - 1ULL) / QWEN4_REPACK_CHUNK_ROWS);
        if (cands[i].cols > max_cols) max_cols = cands[i].cols;
        uint32_t rc = (rows < QWEN4_REPACK_CHUNK_ROWS) ? (uint32_t)rows : QWEN4_REPACK_CHUNK_ROWS;
        uint32_t rc_pad = ((rc + 3u) / 4u) * 4u;
        size_t cb = (size_t)rc_pad * (size_t)((cands[i].cols / 256ULL) * 148ULL);
        if (cb > max_chunk_dst) max_chunk_dst = cb;
    }

    Qwen4RepackChunk *chunks = (Qwen4RepackChunk *)malloc((n_chunks ? n_chunks : 1u) * sizeof(Qwen4RepackChunk));
    if (!chunks) {
        close(fd);
        unlink(tmp_path);
        return -1;
    }
    size_t ci = 0;
    for (int i = 0; i < n_cands; i++) {
        uint64_t rows = cands[i].rows;
        for (uint64_t r0 = 0; r0 < rows; r0 += QWEN4_REPACK_CHUNK_ROWS) {
            uint64_t rem = rows - r0;
            chunks[ci].cand_idx  = (uint32_t)i;
            chunks[ci].row_start = (uint32_t)r0;
            chunks[ci].row_count = (uint32_t)(rem < QWEN4_REPACK_CHUNK_ROWS ? rem : QWEN4_REPACK_CHUNK_ROWS);
            ci++;
        }
    }

    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    int n_threads = (ncpu > 1) ? (ncpu > 16 ? 16 : (int)ncpu) : 1;
    const char *th_env = getenv("QWEN4_REPACK_THREADS");
    if (th_env && atoi(th_env) > 0) {
        n_threads = atoi(th_env);
        if (n_threads > 32) n_threads = 32;
    }
    if ((size_t)n_threads > n_chunks && n_chunks > 0) n_threads = (int)n_chunks;

    qwen4_emit_repack_progress(0, 0, total_src_bytes);

    Qwen4RepackShared sh;
    memset(&sh, 0, sizeof(sh));
    sh.fd = fd;
    sh.cands = cands;
    sh.chunks = chunks;
    sh.n_chunks = n_chunks;
    sh.max_cols = max_cols;
    sh.max_chunk_dst_bytes = max_chunk_dst;
    sh.total_src_bytes = total_src_bytes;
    sh.next_milestone = 1;
    pthread_mutex_init(&sh.mu, NULL);

    if (n_threads <= 1) {
        (void)qwen4_repack_worker(&sh);
    } else {
        pthread_t tids[32];
        int spawned = 0;
        for (int t = 0; t < n_threads; t++) {
            if (pthread_create(&tids[t], NULL, qwen4_repack_worker, &sh) == 0) {
                spawned++;
            } else {
                break;
            }
        }
        if (spawned == 0) {
            (void)qwen4_repack_worker(&sh);
        } else {
            for (int t = 0; t < spawned; t++) {
                pthread_join(tids[t], NULL);
            }
        }
    }

    pthread_mutex_destroy(&sh.mu);
    free(chunks);

    if (sh.failed || fsync(fd) != 0) {
        close(fd);
        unlink(tmp_path);
        return -1;
    }
    if (close(fd) != 0) {
        unlink(tmp_path);
        return -1;
    }
    if (rename(tmp_path, cache_path) != 0) {
        unlink(tmp_path);
        return -1;
    }

    qwen4_emit_repack_progress(100, total_src_bytes, total_src_bytes);
    return 0;
#endif
}

static void qwen4_maybe_repack_trunk(Qwen4GGUF *g, int repack_lm_head_opt) {
    if (!g || g->header_only) return;

    const char *no_env = getenv("QWEN4_NO_TRUNK_REPACK");
    if (no_env && strcmp(no_env, "1") == 0) return;

    const char *force_env = getenv("QWEN4_FORCE_TRUNK_REPACK");
    int force = (force_env && strcmp(force_env, "1") == 0);

#ifdef __APPLE__
    if (!force) return;
#endif

    const char *lm_env = getenv("QWEN4_REPACK_LM_HEAD");
    int include_lm_head = 1;
    if (lm_env && lm_env[0]) {
        include_lm_head = (strcmp(lm_env, "0") != 0) ? 1 : 0;
    } else if (repack_lm_head_opt != 0) {
        include_lm_head = (repack_lm_head_opt > 0) ? 1 : 0;
    }

    int has_sub4b_experts = 0;
    for (int il = 0; il < (int)g->hp.n_layer_all; il++) {
        const Qwen4LayerTensors *L = &g->layers[il];
        if ((L->ffn_gate_exps.present    && qwen4_is_sub4b_expert_type(L->ffn_gate_exps.type)) ||
            (L->ffn_up_exps.present      && qwen4_is_sub4b_expert_type(L->ffn_up_exps.type)) ||
            (L->ffn_gate_up_exps.present && qwen4_is_sub4b_expert_type(L->ffn_gate_up_exps.type))) {
            has_sub4b_experts = 1;
            break;
        }
    }
    /* On sub-4b models (UD-IQ2_XS) or explicit force, repack Q4_K + oversized Q5/Q6/Q8 trunk tensors.
       On Q4_K_M / Q5_K / Q6_K / Q8_0 (!has_sub4b_experts), losslessly repack all Q4_K trunk matrices
       into planar Q4_S4 (0-bit error) while preserving Q5_K/Q6_K/Q8_0 precision for GPU Q8S repacking! */
    int q4k_only = (!force && !has_sub4b_experts) ? 1 : 0;
    if (!(lm_env && lm_env[0]) && repack_lm_head_opt <= 0) {
        include_lm_head = (g->output.type == QWEN4_GGML_Q4_K) ? 1 : 0;
    }

    const int cap = 1024;
    Qwen4RepackCand *cands = (Qwen4RepackCand *)calloc((size_t)cap, sizeof(Qwen4RepackCand));
    if (!cands) return;
    int n_cands = 0;

    if (include_lm_head && !g->output_tied) {
        qwen4_repack_add_cand(cands, &n_cands, cap, &g->output, "output.weight", 0, q4k_only);
    }

    for (int il = 0; il < (int)g->hp.n_layer_all; il++) {
        int is_mtp = (il >= (int)g->hp.n_layer) ? 1 : 0;
        Qwen4LayerTensors *L = &g->layers[il];
        char nm[96];

        if (g->hp.is_recurrent[il]) {
            snprintf(nm, sizeof(nm), "blk.%d.attn_qkv_gate.weight", il);
            qwen4_repack_add_cand(cands, &n_cands, cap, &L->attn_qkv_gate, nm, is_mtp, q4k_only);
            snprintf(nm, sizeof(nm), "blk.%d.attn_qkv.weight", il);
            qwen4_repack_add_cand(cands, &n_cands, cap, &L->attn_qkv, nm, is_mtp, q4k_only);
            snprintf(nm, sizeof(nm), "blk.%d.attn_gate.weight", il);
            qwen4_repack_add_cand(cands, &n_cands, cap, &L->attn_gate, nm, is_mtp, q4k_only);
            snprintf(nm, sizeof(nm), "blk.%d.ssm_out.weight", il);
            qwen4_repack_add_cand(cands, &n_cands, cap, &L->ssm_out, nm, is_mtp, q4k_only);
        } else {
            snprintf(nm, sizeof(nm), "blk.%d.attn_qkv.weight", il);
            qwen4_repack_add_cand(cands, &n_cands, cap, &L->attn_qkv, nm, is_mtp, q4k_only);
            snprintf(nm, sizeof(nm), "blk.%d.attn_q.weight", il);
            qwen4_repack_add_cand(cands, &n_cands, cap, &L->attn_q, nm, is_mtp, q4k_only);
            snprintf(nm, sizeof(nm), "blk.%d.attn_k.weight", il);
            qwen4_repack_add_cand(cands, &n_cands, cap, &L->attn_k, nm, is_mtp, q4k_only);
            snprintf(nm, sizeof(nm), "blk.%d.attn_v.weight", il);
            qwen4_repack_add_cand(cands, &n_cands, cap, &L->attn_v, nm, is_mtp, q4k_only);
            snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight", il);
            qwen4_repack_add_cand(cands, &n_cands, cap, &L->attn_output, nm, is_mtp, q4k_only);
        }

        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_shexp.weight", il);
        qwen4_repack_add_cand(cands, &n_cands, cap, &L->ffn_gate_shexp, nm, is_mtp, q4k_only);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up_shexp.weight", il);
        qwen4_repack_add_cand(cands, &n_cands, cap, &L->ffn_up_shexp, nm, is_mtp, q4k_only);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down_shexp.weight", il);
        qwen4_repack_add_cand(cands, &n_cands, cap, &L->ffn_down_shexp, nm, is_mtp, q4k_only);

        if (is_mtp && L->nextn.eh_proj.present) {
            snprintf(nm, sizeof(nm), "blk.%d.nextn.eh_proj.weight", il);
            qwen4_repack_add_cand(cands, &n_cands, cap, &L->nextn.eh_proj, nm, is_mtp, q4k_only);
        }

        if (g->hp.n_expert == 0) {
            snprintf(nm, sizeof(nm), "blk.%d.ffn_gate.weight", il);
            qwen4_repack_add_cand(cands, &n_cands, cap, &L->ffn_gate, nm, is_mtp, q4k_only);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_up.weight", il);
            qwen4_repack_add_cand(cands, &n_cands, cap, &L->ffn_up, nm, is_mtp, q4k_only);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_down.weight", il);
            qwen4_repack_add_cand(cands, &n_cands, cap, &L->ffn_down, nm, is_mtp, q4k_only);
        }
    }

    if (n_cands == 0) {
        free(cands);
        return;
    }

    uint64_t table_end = 64ULL + (uint64_t)n_cands * 64ULL;
    uint64_t cur_off = (table_end + QWEN4_REPACK_PAGE_ALIGN - 1ULL) & ~(QWEN4_REPACK_PAGE_ALIGN - 1ULL);
    uint64_t total_payload_bytes = 0;
    uint64_t total_src_bytes = 0;

    for (int i = 0; i < n_cands; i++) {
        cur_off = (cur_off + QWEN4_REPACK_ALIGN - 1ULL) & ~(QWEN4_REPACK_ALIGN - 1ULL);
        cands[i].dst_offset = cur_off;
        cur_off += cands[i].new_bytes;
        total_payload_bytes += cands[i].new_bytes;
        total_src_bytes += cands[i].orig_bytes;
    }
    uint64_t total_file_bytes = (cur_off + QWEN4_REPACK_PAGE_ALIGN - 1ULL) & ~(QWEN4_REPACK_PAGE_ALIGN - 1ULL);

    uint64_t key_hash = 14695981039346656037ULL;
    key_hash = fnv1a_mix(key_hash, "Q4R2_CACHE_V2", 13);
    key_hash = fnv1a_mix_u64(key_hash, QWEN4_REPACK_VERSION);
    key_hash = fnv1a_mix_u64(key_hash, (uint64_t)(include_lm_head ? 1u : 0u));
    key_hash = fnv1a_mix_u64(key_hash, (uint64_t)g->n_shards);
    for (int s = 0; s < g->n_shards; s++) {
        key_hash = qwen4_mix_shard_identity(key_hash, &g->shards[s]);
    }
    key_hash = fnv1a_mix_u64(key_hash, (uint64_t)n_cands);
    for (int i = 0; i < n_cands; i++) {
        key_hash = fnv1a_mix(key_hash, cands[i].name, strlen(cands[i].name) + 1u);
        key_hash = fnv1a_mix_u64(key_hash, cands[i].orig_type);
        key_hash = fnv1a_mix_u64(key_hash, QWEN4_GGML_Q4_S4);
        key_hash = fnv1a_mix_u64(key_hash, cands[i].rows);
        key_hash = fnv1a_mix_u64(key_hash, cands[i].cols);
        key_hash = fnv1a_mix_u64(key_hash, (uint64_t)(uint32_t)cands[i].t->shard_idx);
        key_hash = fnv1a_mix_u64(key_hash, cands[i].t->offset);
        key_hash = fnv1a_mix_u64(key_hash, cands[i].orig_bytes);
        key_hash = fnv1a_mix_u64(key_hash, cands[i].new_bytes);
    }

    char cache_dir[960];
    if (qwen4_resolve_repack_cache_dir(cache_dir, sizeof(cache_dir)) != 0 ||
        qwen4_mkdir_p(cache_dir) != 0) {
        free(cands);
        return;
    }

    char cache_path[1024];
    int cn = snprintf(cache_path, sizeof(cache_path), "%s/repack-%016llx.bin",
                      cache_dir, (unsigned long long)key_hash);
    if (cn <= 0 || (size_t)cn >= sizeof(cache_path)) {
        free(cands);
        return;
    }

    Qwen4Map rmap;
    if (qwen4_try_map_repack_cache(cache_path, key_hash, cands, n_cands,
                                   total_payload_bytes, total_file_bytes, &rmap) != 0) {
        uint32_t flags = include_lm_head ? 1u : 0u;
        if (qwen4_build_repack_cache_file(cache_path, key_hash, flags, cands, n_cands,
                                          total_src_bytes, total_payload_bytes, total_file_bytes) != 0 ||
            qwen4_try_map_repack_cache(cache_path, key_hash, cands, n_cands,
                                       total_payload_bytes, total_file_bytes, &rmap) != 0) {
            free(cands);
            return;
        }
    }

    g->repack_map = rmap;
    int32_t repack_shard_idx = -1;
    if (g->n_shards < QWEN4_MAX_SHARDS) {
        repack_shard_idx = (int32_t)g->n_shards++;
        Qwen4Shard *rsh = &g->shards[repack_shard_idx];
        memset(rsh, 0, sizeof(*rsh));
        snprintf(rsh->path, sizeof(rsh->path), "%s", rmap.path);
        rsh->map = rmap.base;
        rsh->file_size = rmap.file_size;
        rsh->map_size = rmap.map_size;
        rsh->alignment = QWEN4_REPACK_ALIGN;
        rsh->n_tensors = (uint64_t)n_cands;
        rsh->version = 3u;
    }

    for (int i = 0; i < n_cands; i++) {
        Qwen4Tensor *t = cands[i].t;
        int64_t delta = (int64_t)cands[i].orig_bytes - (int64_t)cands[i].new_bytes;
        t->type       = QWEN4_GGML_Q4_S4;
        t->nbytes     = cands[i].new_bytes;
        t->data       = rmap.base + cands[i].dst_offset;
        t->offset     = cands[i].dst_offset;
        t->rel_offset = cands[i].dst_offset;
        if (repack_shard_idx >= 0) {
            t->shard_idx = repack_shard_idx;
        }
        if (cands[i].is_mtp) {
            if (delta >= 0) {
                uint64_t sv = (uint64_t)delta;
                if (g->mtp_gpu_bytes >= sv) g->mtp_gpu_bytes -= sv;
            } else {
                g->mtp_gpu_bytes += (uint64_t)(-delta);
            }
        } else {
            if (delta >= 0) {
                uint64_t sv = (uint64_t)delta;
                if (g->trunk_gpu_bytes >= sv) g->trunk_gpu_bytes -= sv;
            } else {
                g->trunk_gpu_bytes += (uint64_t)(-delta);
            }
        }
        g->repacked_tensors++;
        if (delta > 0) g->repacked_saved_bytes += (uint64_t)delta;
    }

    free(cands);
}

/* ---- Public open / close API ---- */

int qwen4_gguf_open(const char *path, Qwen4GGUF *g, char *err, size_t err_bytes) {
    Qwen4OpenOpts opts;
    memset(&opts, 0, sizeof opts);
    opts.path = path;
    return qwen4_gguf_open_ex(&opts, g, err, err_bytes);
}

int qwen4_gguf_open_ex(const Qwen4OpenOpts *opts, Qwen4GGUF *g, char *err, size_t err_bytes) {
    if (err && err_bytes > 0) err[0] = '\0';
    if (!g) return QWEN4_ADMIT_IO;
    memset(g, 0, sizeof *g);

    if (!opts || (!opts->path && opts->n_shard_paths <= 0)) {
        set_err(err, err_bytes, "missing GGUF path");
        return QWEN4_ADMIT_IO;
    }

    g->header_only = opts->header_only ? 1 : 0;
    g->hp.rms_eps = 1e-6f;
    g->hp.rope_freq_base = 10000000.0f;
    g->hp.expert_weights_scale = 1.0f;
    g->hp.full_attention_interval = 4;
    g->hp.ple_layer = -1;
    g->hp.ple_embd_scale = 1.0f;
    g->hp.eos_token_id = -1;
    g->hp.padding_token_id = -1;

    char auto_paths[QWEN4_MAX_SHARDS][1024];
    int n_paths = 0;

    if (opts->n_shard_paths > 0) {
        if (!opts->shard_paths || opts->n_shard_paths > QWEN4_MAX_SHARDS) {
            set_err(err, err_bytes, "invalid explicit shard_paths count %d", opts->n_shard_paths);
            return QWEN4_ADMIT_BAD_SHARDS;
        }
        n_paths = opts->n_shard_paths;
        for (int i = 0; i < n_paths; i++) {
            if (!opts->shard_paths[i] || strlen(opts->shard_paths[i]) >= sizeof(g->shards[i].path)) {
                set_err(err, err_bytes, "invalid shard path at index %d", i);
                return QWEN4_ADMIT_BAD_SHARDS;
            }
            snprintf(g->shards[i].path, sizeof(g->shards[i].path), "%s", opts->shard_paths[i]);
        }
    } else {
        int disc = discover_split_paths(opts->path, auto_paths, &n_paths);
        if (disc < 0) {
            set_err(err, err_bytes, "shard path too long for %s", opts->path);
            return QWEN4_ADMIT_BAD_SHARDS;
        }
        if (disc > 0) {
            for (int i = 0; i < n_paths; i++) {
                memcpy(g->shards[i].path, auto_paths[i], sizeof(g->shards[i].path));
            }
        } else {
            if (strlen(opts->path) >= sizeof(g->shards[0].path)) {
                set_err(err, err_bytes, "path too long");
                return QWEN4_ADMIT_IO;
            }
            n_paths = 1;
            snprintf(g->shards[0].path, sizeof(g->shards[0].path), "%s", opts->path);
        }
    }
    g->n_shards = n_paths;

    RawGgufTensor *shard_raw[QWEN4_MAX_SHARDS] = {0};
    Qwen4ParseMeta meta;
    memset(&meta, 0, sizeof meta);
    Qwen4AdmitCode rc = QWEN4_ADMIT_OK;

    for (int i = 0; i < n_paths; i++) {
        int mrc = qwen4_map_file(g->shards[i].path, &g->shards[i].map,
                                 &g->shards[i].file_size, &g->shards[i].map_size,
                                 err, err_bytes);
        if (mrc != QWEN4_ADMIT_OK) {
            rc = (Qwen4AdmitCode)mrc;
            goto fail;
        }
        rc = parse_qwen4_shard(&g->shards[i], i, i == 0, g->header_only, g, &meta,
                               &shard_raw[i], err, err_bytes);
        if (rc != QWEN4_ADMIT_OK) goto fail;
    }

    if (meta.tok_types_ptr && g->vocab && meta.tok_types_len > 0) {
        GgufReader tr = { meta.tok_types_ptr, g->shards[0].map + g->shards[0].file_size };
        for (uint64_t j = 0; j < meta.tok_types_len && (int64_t)j < g->n_vocab_entries; j++) {
            int64_t tv = 1;
            if (gr_scalar_i64(&tr, meta.tok_types_at, &tv)) break;
            g->vocab[j].type = (int32_t)tv;
        }
    }

    rc = admit_hparams_and_shards(g, &meta, err, err_bytes);
    if (rc != QWEN4_ADMIT_OK) goto fail;

    NameSet seen;
    if (nameset_init(&seen, (size_t)g->total_tensors) != 0) {
        rc = QWEN4_ADMIT_IO;
        goto fail;
    }

    for (int i = 0; i < n_paths; i++) {
        for (uint64_t ti = 0; ti < g->shards[i].n_tensors; ti++) {
            const RawGgufTensor *rt = &shard_raw[i][ti];
            if (nameset_insert(&seen, rt->name, rt->nlen)) {
                set_err(err, err_bytes, "duplicate tensor %.*s across GGUF shards",
                        (int)rt->nlen, rt->name);
                nameset_free(&seen);
                rc = QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
                goto fail;
            }
            if (bind_qwen4_tensor(g, rt->name, rt->nlen, &rt->t, err, err_bytes) != 0) {
                nameset_free(&seen);
                rc = QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
                goto fail;
            }
        }
    }
    nameset_free(&seen);

    /* Infer or verify n_vocab against token_embd.weight. */
    if (!g->tok_embd.present || g->tok_embd.ndims != 2 || (int64_t)g->tok_embd.dims[0] != g->hp.n_embd) {
        set_err(err, err_bytes, "missing or malformed token_embd.weight");
        rc = QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
        goto fail;
    }
    if (g->hp.n_vocab == 0) {
        g->hp.n_vocab = (int64_t)g->tok_embd.dims[1];
    } else if ((int64_t)g->tok_embd.dims[1] != g->hp.n_vocab) {
        set_err(err, err_bytes, "token_embd.weight vocab dim %llu != tokenizer vocab %lld",
                (unsigned long long)g->tok_embd.dims[1], (long long)g->hp.n_vocab);
        rc = QWEN4_ADMIT_BAD_DIMS;
        goto fail;
    }
    if (g->hp.n_vocab < 1) {
        rc = QWEN4_ADMIT_BAD_DIMS;
        goto fail;
    }
    if (g->hp.n_ple == 1 &&
        (g->hp.ple_eos_token_id >= g->hp.n_vocab || g->hp.ple_image_token_id >= g->hp.n_vocab)) {
        set_err(err, err_bytes, "PLE token id exceeds vocab size %lld", (long long)g->hp.n_vocab);
        rc = QWEN4_ADMIT_BAD_PLE_HPARAMS;
        goto fail;
    }

    if (!g->output.present) {
        g->output = g->tok_embd;
        g->output_tied = 1;
    } else if (!shape_eq_2d(&g->output, g->hp.n_embd, g->hp.n_vocab)) {
        set_err(err, err_bytes, "output.weight bad shape");
        rc = QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
        goto fail;
    }

    if (!shape_eq_hc_norm(&g->output_hc_norm, g->hp.n_embd, g->hp.hc_count) ||
        !shape_eq_2d(&g->output_hc_down, g->hp.hc_dim, g->hp.hc_lowrank) ||
        !shape_eq_2d(&g->output_hc_up, g->hp.hc_lowrank, g->hp.hc_dim)) {
        set_err(err, err_bytes, "output_hc_{norm,down,up}.weight missing or bad shape");
        rc = QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
        goto fail;
    }

    if (g->hp.n_ple == 1) {
        if (!g->per_layer_tok_embd.present || g->per_layer_tok_embd.ndims != 2 ||
            (int64_t)g->per_layer_tok_embd.dims[0] != g->hp.ple_head_dim) {
            set_err(err, err_bytes, "per_layer_token_embd.weight missing or bad head_dim");
            rc = QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
            goto fail;
        }
        int64_t rows = (int64_t)g->per_layer_tok_embd.dims[1];
        if (rows < g->hp.ple_min_rows) {
            set_err(err, err_bytes, "per_layer_token_embd.weight rows %lld < required PLE range %lld",
                    (long long)rows, (long long)g->hp.ple_min_rows);
            rc = QWEN4_ADMIT_BAD_PLE_RANGE;
            goto fail;
        }
        g->hp.ple_rows = rows;

        if (g->per_layer_tok_embd_scale.present) {
            if (g->per_layer_tok_embd_scale.type != QWEN4_GGML_F32 ||
                !shape_eq_1d(&g->per_layer_tok_embd_scale, 1)) {
                set_err(err, err_bytes, "per_layer_token_embd.scale must be 1-element F32");
                rc = QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
                goto fail;
            }
            if (g->per_layer_tok_embd_scale.data) {
                g->hp.ple_embd_scale = rd_le_f32(g->per_layer_tok_embd_scale.data);
            }
        }
    } else if (g->per_layer_tok_embd.present) {
        set_err(err, err_bytes, "per_layer_token_embd.weight present without qwen4exp.ple.layers");
        rc = QWEN4_ADMIT_BAD_PLE_COUNT;
        goto fail;
    }

    for (int il = 0; il < (int)g->hp.n_layer_all; il++) {
        rc = validate_layer_shapes(g, il, il >= (int)g->hp.n_layer, err, err_bytes);
        if (rc != QWEN4_ADMIT_OK) goto fail;
    }

    if (!g->header_only) {
        qwen4_maybe_repack_trunk(g, opts->repack_lm_head);
    }

    g->gpu_resident_weights_bytes = g->trunk_gpu_bytes + g->mtp_gpu_bytes + g->mmproj_gpu_bytes;

    for (int i = 0; i < n_paths; i++) free(shard_raw[i]);
    return QWEN4_ADMIT_OK;

fail:
    for (int i = 0; i < n_paths; i++) free(shard_raw[i]);
    qwen4_gguf_close(g);
    return rc;
}

void qwen4_gguf_close(Qwen4GGUF *g) {
    if (!g) return;
    for (int i = 0; i < g->n_shards; i++) {
        if (g->shards[i].map && g->shards[i].map != g->repack_map.base && g->shards[i].map_size > 0) {
            qwen4_unmap_file(g->shards[i].map, g->shards[i].map_size);
        }
    }
    if (g->repack_map.base && g->repack_map.map_size > 0) {
        qwen4_unmap_file(g->repack_map.base, g->repack_map.map_size);
    }
    if (g->mtp_shard.map && g->mtp_shard.map_size > 0) {
        qwen4_unmap_file(g->mtp_shard.map, g->mtp_shard.map_size);
    }
    if (g->has_mmproj) {
        qwen4_mmproj_close(&g->mmproj);
    }
    free(g->vocab);
    memset(g, 0, sizeof *g);
}

/* ---- Companion MTP GGUF attachment (mtp-Qwen4-35B-A3B-*.gguf) ---- */

int qwen4_gguf_attach_mtp(Qwen4GGUF *g, const char *mtp_path, int header_only,
                          char *err, size_t err_bytes) {
    if (err && err_bytes > 0) err[0] = '\0';
    if (!g || g->n_shards < 1 || !mtp_path) {
        set_err(err, err_bytes, "invalid arguments to qwen4_gguf_attach_mtp");
        return QWEN4_ADMIT_IO;
    }
    if (g->hp.n_layer_nextn > 0 || g->has_companion_mtp) {
        set_err(err, err_bytes, "model already has a NextN MTP block");
        return QWEN4_ADMIT_BAD_MTP;
    }
    if (g->hp.n_layer + 1 > QWEN4_MAX_LAYERS || strlen(mtp_path) >= sizeof(g->mtp_shard.path)) {
        set_err(err, err_bytes, "cannot attach MTP: layer cap or path length exceeded");
        return QWEN4_ADMIT_BAD_MTP;
    }

    Qwen4Shard sh;
    memset(&sh, 0, sizeof sh);
    snprintf(sh.path, sizeof sh.path, "%s", mtp_path);
    int mrc = qwen4_map_file(sh.path, &sh.map, &sh.file_size, &sh.map_size, err, err_bytes);
    if (mrc != QWEN4_ADMIT_OK) return mrc;

    Qwen4GGUF tmp;
    memset(&tmp, 0, sizeof tmp);
    tmp.hp.full_attention_interval = 4;
    Qwen4ParseMeta meta;
    memset(&meta, 0, sizeof meta);
    RawGgufTensor *raw = NULL;

    Qwen4AdmitCode rc = parse_qwen4_shard(&sh, -1, 1, header_only ? 1 : 0, &tmp, &meta, &raw, err, err_bytes);
    free(tmp.vocab);
    if (rc != QWEN4_ADMIT_OK) {
        qwen4_unmap_file(sh.map, sh.map_size);
        return rc;
    }

    int mtp_il = (int)g->hp.n_layer;
    if (!meta.has_arch || !meta.arch_is_qwen4exp ||
        tmp.hp.n_layer_nextn != 1 || tmp.hp.n_layer_all != g->hp.n_layer + 1 ||
        tmp.hp.n_embd != g->hp.n_embd || tmp.hp.n_head != g->hp.n_head ||
        tmp.hp.n_head_kv != g->hp.n_head_kv || tmp.hp.key_length != g->hp.key_length ||
        tmp.hp.hc_count != g->hp.hc_count || tmp.hp.hc_lowrank != g->hp.hc_lowrank ||
        tmp.hp.n_expert != g->hp.n_expert) {
        set_err(err, err_bytes, "companion MTP %s hyperparameters do not match base model", mtp_path);
        free(raw);
        qwen4_unmap_file(sh.map, sh.map_size);
        return QWEN4_ADMIT_BAD_MTP;
    }

    uint8_t mtp_rec = meta.has_recr_arr ? tmp.hp.is_recurrent[mtp_il] : 0u;
    int64_t mtp_cr = meta.has_compress_scalar ? meta.compress_scalar : tmp.hp.compress_ratios[mtp_il];
    if (mtp_rec || mtp_cr < 0 || mtp_cr == 1 ||
        (mtp_cr > 0 && (g->hp.indexer_top_k % mtp_cr) != 0) ||
        (mtp_cr > 0 && g->hp.indexer_kpool != 0 && mtp_cr != g->hp.indexer_kpool)) {
        set_err(err, err_bytes, "companion MTP %s has incompatible recurrent/QSA config", mtp_path);
        free(raw);
        qwen4_unmap_file(sh.map, sh.map_size);
        return QWEN4_ADMIT_BAD_MTP;
    }

    Qwen4LayerTensors staged_layer;
    memset(&staged_layer, 0, sizeof staged_layer);
    uint64_t unique_blk_bytes = 0;
    uint64_t all_file_bytes = 0;
    char prefix[32];
    int plen = snprintf(prefix, sizeof prefix, "blk.%d.", mtp_il);

    NameSet seen;
    if (nameset_init(&seen, (size_t)sh.n_tensors) != 0) {
        free(raw);
        qwen4_unmap_file(sh.map, sh.map_size);
        return QWEN4_ADMIT_IO;
    }

    for (uint64_t i = 0; i < sh.n_tensors; i++) {
        char buf[128];
        if (raw[i].nlen >= sizeof buf || nameset_insert(&seen, raw[i].name, raw[i].nlen)) {
            set_err(err, err_bytes, "duplicate or oversize tensor in MTP %s", mtp_path);
            nameset_free(&seen);
            free(raw);
            qwen4_unmap_file(sh.map, sh.map_size);
            return QWEN4_ADMIT_BAD_MTP;
        }
        memcpy(buf, raw[i].name, (size_t)raw[i].nlen);
        buf[raw[i].nlen] = '\0';
        all_file_bytes += raw[i].t.nbytes;

        if (!strcmp(buf, "token_embd.weight") || !strcmp(buf, "output.weight")) {
            /* Shared with trunk; verify shape matches trunk vocabulary & embedding dim. */
            if (!shape_eq_2d(&raw[i].t, g->hp.n_embd, g->hp.n_vocab)) {
                set_err(err, err_bytes, "MTP %s %s shape mismatch", mtp_path, buf);
                nameset_free(&seen);
                free(raw);
                qwen4_unmap_file(sh.map, sh.map_size);
                return QWEN4_ADMIT_BAD_MTP;
            }
            continue;
        }
        if (strncmp(buf, prefix, (size_t)plen) != 0 ||
            bind_layer_tensor(&staged_layer, buf + plen, &raw[i].t) != 0) {
            set_err(err, err_bytes, "unexpected tensor %s in companion MTP %s", buf, mtp_path);
            nameset_free(&seen);
            free(raw);
            qwen4_unmap_file(sh.map, sh.map_size);
            return QWEN4_ADMIT_BAD_MTP;
        }
        unique_blk_bytes += raw[i].t.nbytes;
    }
    nameset_free(&seen);
    free(raw);

    /* Stage into g->layers[mtp_il], validate, and roll back cleanly on failure. */
    g->layers[mtp_il] = staged_layer;
    g->hp.is_recurrent[mtp_il] = 0u;
    g->hp.compress_ratios[mtp_il] = mtp_cr;
    g->hp.n_ff_exp_arr[mtp_il] = tmp.hp.n_ff_exp_arr[mtp_il];

    rc = validate_layer_shapes(g, mtp_il, 1, err, err_bytes);
    if (rc != QWEN4_ADMIT_OK) {
        memset(&g->layers[mtp_il], 0, sizeof(g->layers[mtp_il]));
        g->hp.compress_ratios[mtp_il] = 0;
        qwen4_unmap_file(sh.map, sh.map_size);
        return QWEN4_ADMIT_BAD_MTP;
    }

    g->mtp_shard = sh;
    g->has_companion_mtp = 1;
    g->hp.n_layer_nextn = 1;
    g->hp.n_layer_all = g->hp.n_layer + 1;
    if (g->hp.indexer_kpool == 0 && mtp_cr > 0) g->hp.indexer_kpool = mtp_cr;
    g->mtp_gpu_bytes = unique_blk_bytes;
    g->mtp_file_tensor_bytes = all_file_bytes;
    g->gpu_resident_weights_bytes = g->trunk_gpu_bytes + g->mtp_gpu_bytes + g->mmproj_gpu_bytes;
    return QWEN4_ADMIT_OK;
}

/* ---- Companion mmproj CLIP/Qwen3-VL merger GGUF loader & attacher ---- */

void qwen4_mmproj_close(Qwen4MMProj *mm) {
    if (!mm) return;
    if (mm->shard.map && mm->shard.map_size > 0) {
        qwen4_unmap_file(mm->shard.map, mm->shard.map_size);
    }
    memset(mm, 0, sizeof *mm);
}

int qwen4_mmproj_open(const char *path, int header_only, Qwen4MMProj *mm,
                      char *err, size_t err_bytes) {
    if (err && err_bytes > 0) err[0] = '\0';
    if (!mm || !path || strlen(path) >= sizeof(mm->shard.path)) {
        set_err(err, err_bytes, "invalid arguments to qwen4_mmproj_open");
        return QWEN4_ADMIT_IO;
    }
    memset(mm, 0, sizeof *mm);
    mm->header_only = header_only ? 1 : 0;
    mm->hp.ln_eps = 1e-6f;
    snprintf(mm->shard.path, sizeof(mm->shard.path), "%s", path);

    int mrc = qwen4_map_file(mm->shard.path, &mm->shard.map,
                             &mm->shard.file_size, &mm->shard.map_size,
                             err, err_bytes);
    if (mrc != QWEN4_ADMIT_OK) return mrc;

    GgufReader r = { mm->shard.map, mm->shard.map + mm->shard.file_size };
    uint32_t magic = 0, ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (gr_u32(&r, &magic) || magic != QWEN4_GGUF_MAGIC) {
        set_err(err, err_bytes, "invalid GGUF magic in %s", path);
        qwen4_mmproj_close(mm);
        return QWEN4_ADMIT_IO;
    }
    if (gr_u32(&r, &ver)) {
        qwen4_mmproj_close(mm);
        return QWEN4_ADMIT_IO;
    }
    if (ver != 3u) {
        set_err(err, err_bytes, "unsupported mmproj GGUF version %u in %s", ver, path);
        qwen4_mmproj_close(mm);
        return QWEN4_ADMIT_BAD_GGUF_VERSION;
    }
    if (gr_u64(&r, &n_tensors) || gr_u64(&r, &n_kv) || n_tensors == 0 || n_tensors > (1ULL << 18)) {
        qwen4_mmproj_close(mm);
        return QWEN4_ADMIT_BAD_MMPROJ;
    }
    mm->shard.version = ver;
    mm->shard.n_tensors = n_tensors;
    mm->shard.n_kv = n_kv;
    mm->shard.alignment = 32;

    int arch_clip = 0;
    int type_mmproj = 0;
    int has_type = 0;

    for (uint64_t i = 0; i < n_kv; i++) {
        const char *k = NULL;
        uint64_t kl = 0;
        uint32_t vt = 0;
        if (gr_str_view(&r, &k, &kl) || gr_u32(&r, &vt)) {
            qwen4_mmproj_close(mm);
            return QWEN4_ADMIT_IO;
        }
        if (key_eq(k, kl, "general.alignment")) {
            uint64_t a = 0;
            if (gr_scalar_u64(&r, vt, &a) || a == 0 || (a & (a - 1u)) != 0) {
                qwen4_mmproj_close(mm);
                return QWEN4_ADMIT_BAD_MMPROJ;
            }
            mm->shard.alignment = a;
        } else if (key_eq(k, kl, "general.architecture")) {
            const char *sv = NULL;
            uint64_t sl = 0;
            if (vt != QGT_STRING || gr_str_view(&r, &sv, &sl)) {
                qwen4_mmproj_close(mm);
                return QWEN4_ADMIT_BAD_MMPROJ;
            }
            arch_clip = key_eq(sv, sl, "clip");
        } else if (key_eq(k, kl, "general.type")) {
            const char *sv = NULL;
            uint64_t sl = 0;
            if (vt != QGT_STRING || gr_str_view(&r, &sv, &sl)) {
                qwen4_mmproj_close(mm);
                return QWEN4_ADMIT_BAD_MMPROJ;
            }
            has_type = 1;
            type_mmproj = key_eq(sv, sl, "mmproj");
        } else if (key_eq(k, kl, "clip.has_vision_encoder")) {
            int64_t v = 0;
            if (gr_scalar_i64(&r, vt, &v)) { qwen4_mmproj_close(mm); return QWEN4_ADMIT_BAD_MMPROJ; }
            mm->hp.has_vision_encoder = v ? 1 : 0;
        } else if (key_eq(k, kl, "clip.use_gelu")) {
            int64_t v = 0;
            if (gr_scalar_i64(&r, vt, &v)) { qwen4_mmproj_close(mm); return QWEN4_ADMIT_BAD_MMPROJ; }
            mm->hp.use_gelu = v ? 1 : 0;
        } else if (key_eq(k, kl, "clip.projector_type")) {
            if (gr_copy_cstr(&r, vt, mm->hp.projector_type, sizeof mm->hp.projector_type)) {
                qwen4_mmproj_close(mm);
                return QWEN4_ADMIT_BAD_MMPROJ;
            }
        } else if (key_eq(k, kl, "clip.vision.projection_dim")) {
            if (gr_scalar_i64(&r, vt, &mm->hp.projection_dim)) { qwen4_mmproj_close(mm); return QWEN4_ADMIT_BAD_MMPROJ; }
        } else if (key_eq(k, kl, "clip.vision.image_size")) {
            if (gr_scalar_i64(&r, vt, &mm->hp.image_size)) { qwen4_mmproj_close(mm); return QWEN4_ADMIT_BAD_MMPROJ; }
        } else if (key_eq(k, kl, "clip.vision.patch_size")) {
            if (gr_scalar_i64(&r, vt, &mm->hp.patch_size)) { qwen4_mmproj_close(mm); return QWEN4_ADMIT_BAD_MMPROJ; }
        } else if (key_eq(k, kl, "clip.vision.embedding_length")) {
            if (gr_scalar_i64(&r, vt, &mm->hp.embedding_length)) { qwen4_mmproj_close(mm); return QWEN4_ADMIT_BAD_MMPROJ; }
        } else if (key_eq(k, kl, "clip.vision.feed_forward_length")) {
            if (gr_scalar_i64(&r, vt, &mm->hp.feed_forward_length)) { qwen4_mmproj_close(mm); return QWEN4_ADMIT_BAD_MMPROJ; }
        } else if (key_eq(k, kl, "clip.vision.block_count")) {
            if (gr_scalar_i64(&r, vt, &mm->hp.block_count)) { qwen4_mmproj_close(mm); return QWEN4_ADMIT_BAD_MMPROJ; }
        } else if (key_eq(k, kl, "clip.vision.attention.head_count")) {
            if (gr_scalar_i64(&r, vt, &mm->hp.head_count)) { qwen4_mmproj_close(mm); return QWEN4_ADMIT_BAD_MMPROJ; }
        } else if (key_eq(k, kl, "clip.vision.spatial_merge_size")) {
            if (gr_scalar_i64(&r, vt, &mm->hp.spatial_merge_size)) { qwen4_mmproj_close(mm); return QWEN4_ADMIT_BAD_MMPROJ; }
        } else if (key_eq(k, kl, "clip.vision.attention.layer_norm_epsilon")) {
            if (gr_scalar_f32(&r, vt, &mm->hp.ln_eps)) { qwen4_mmproj_close(mm); return QWEN4_ADMIT_BAD_MMPROJ; }
        } else if (key_eq(k, kl, "clip.vision.image_mean") || key_eq(k, kl, "clip.vision.image_std")) {
            float *dst = key_eq(k, kl, "clip.vision.image_mean") ? mm->hp.image_mean : mm->hp.image_std;
            uint32_t at = 0;
            uint64_t al = 0;
            if (vt != QGT_ARRAY || gr_u32(&r, &at) || gr_u64(&r, &al) || al < 3) {
                qwen4_mmproj_close(mm);
                return QWEN4_ADMIT_BAD_MMPROJ;
            }
            for (uint64_t j = 0; j < al; j++) {
                float fv = 0.0f;
                if (gr_scalar_f32(&r, at, &fv)) { qwen4_mmproj_close(mm); return QWEN4_ADMIT_BAD_MMPROJ; }
                if (j < 3) dst[j] = fv;
            }
        } else if (key_eq(k, kl, "clip.vision.is_deepstack_layers")) {
            int64_t ds[QWEN4_MAX_VIS_LAYERS] = {0};
            uint64_t al = 0;
            if (vt != QGT_ARRAY || parse_i64_or_arr(&r, vt, NULL, ds, QWEN4_MAX_VIS_LAYERS, &al)) {
                qwen4_mmproj_close(mm);
                return QWEN4_ADMIT_BAD_MMPROJ;
            }
            for (size_t j = 0; j < QWEN4_MAX_VIS_LAYERS && j < al; j++) mm->hp.is_deepstack[j] = ds[j] ? 1u : 0u;
        } else {
            if (gr_skip_val(&r, vt)) { qwen4_mmproj_close(mm); return QWEN4_ADMIT_IO; }
        }
    }

    if (!arch_clip || (has_type && !type_mmproj) || !mm->hp.has_vision_encoder ||
        mm->hp.block_count < 1 || mm->hp.block_count > QWEN4_MAX_VIS_LAYERS ||
        mm->hp.embedding_length < 1 || mm->hp.feed_forward_length < 1 ||
        mm->hp.projection_dim < 1 || mm->hp.patch_size < 1 || mm->hp.head_count < 1) {
        set_err(err, err_bytes, "invalid clip/mmproj metadata in %s", path);
        qwen4_mmproj_close(mm);
        return QWEN4_ADMIT_BAD_MMPROJ;
    }

    RawGgufTensor *raw = (RawGgufTensor *)calloc((size_t)n_tensors, sizeof(RawGgufTensor));
    if (!raw) { qwen4_mmproj_close(mm); return QWEN4_ADMIT_IO; }

    for (uint64_t i = 0; i < n_tensors; i++) {
        const char *name = NULL;
        uint64_t nlen = 0;
        uint32_t nd = 0, tt = 0;
        uint64_t rel_off = 0;
        if (gr_str_view(&r, &name, &nlen) || nlen == 0 || nlen >= 128 || gr_u32(&r, &nd) || nd < 1 || nd > 4) {
            free(raw); qwen4_mmproj_close(mm); return QWEN4_ADMIT_BAD_MMPROJ;
        }
        Qwen4Tensor t;
        memset(&t, 0, sizeof t);
        t.ndims = nd;
        t.dims[0] = t.dims[1] = t.dims[2] = t.dims[3] = 1;
        for (uint32_t d = 0; d < nd; d++) {
            if (gr_u64(&r, &t.dims[d]) || t.dims[d] == 0) {
                free(raw); qwen4_mmproj_close(mm); return QWEN4_ADMIT_BAD_MMPROJ;
            }
        }
        if (gr_u32(&r, &tt) || gr_u64(&r, &rel_off)) {
            free(raw); qwen4_mmproj_close(mm); return QWEN4_ADMIT_IO;
        }
        uint64_t nb = qwen4_type_tensor_bytes(tt, nd, t.dims);
        if (nb == 0) { free(raw); qwen4_mmproj_close(mm); return QWEN4_ADMIT_BAD_MMPROJ; }
        t.type = tt;
        t.rel_offset = rel_off;
        t.nbytes = nb;
        t.shard_idx = -2;
        t.present = 1;
        raw[i].name = name;
        raw[i].nlen = nlen;
        raw[i].t = t;
    }

    uint64_t hdr_pos = (uint64_t)(r.p - mm->shard.map);
    uint64_t align = mm->shard.alignment;
    mm->shard.data_offset = (hdr_pos + align - 1u) & ~(align - 1u);
    if (!mm->header_only && mm->shard.data_offset > mm->shard.file_size) {
        free(raw); qwen4_mmproj_close(mm); return QWEN4_ADMIT_BAD_TENSOR_EXTENT;
    }

    NameSet seen;
    if (nameset_init(&seen, (size_t)n_tensors) != 0) {
        free(raw); qwen4_mmproj_close(mm); return QWEN4_ADMIT_IO;
    }

    for (uint64_t i = 0; i < n_tensors; i++) {
        Qwen4Tensor *t = &raw[i].t;
        t->offset = mm->shard.data_offset + t->rel_offset;
        if (t->offset + t->nbytes <= mm->shard.file_size) {
            t->data = mm->shard.map + t->offset;
        } else if (!mm->header_only) {
            nameset_free(&seen); free(raw); qwen4_mmproj_close(mm);
            return QWEN4_ADMIT_BAD_TENSOR_EXTENT;
        }
        if (nameset_insert(&seen, raw[i].name, raw[i].nlen)) {
            nameset_free(&seen); free(raw); qwen4_mmproj_close(mm);
            return QWEN4_ADMIT_BAD_MMPROJ;
        }
        char buf[128];
        memcpy(buf, raw[i].name, (size_t)raw[i].nlen);
        buf[raw[i].nlen] = '\0';

        if (!strcmp(buf, "v.patch_embd.weight"))        mm->patch_embd_weight = *t;
        else if (!strcmp(buf, "v.patch_embd.weight.1")) mm->patch_embd_weight_1 = *t;
        else if (!strcmp(buf, "v.patch_embd.bias"))     mm->patch_embd_bias = *t;
        else if (!strcmp(buf, "v.position_embd.weight")) mm->position_embd_weight = *t;
        else if (!strcmp(buf, "v.post_ln.weight"))      mm->post_ln_weight = *t;
        else if (!strcmp(buf, "v.post_ln.bias"))        mm->post_ln_bias = *t;
        else if (!strcmp(buf, "mm.0.weight"))           mm->mm_0_weight = *t;
        else if (!strcmp(buf, "mm.0.bias"))             mm->mm_0_bias = *t;
        else if (!strcmp(buf, "mm.2.weight"))           mm->mm_2_weight = *t;
        else if (!strcmp(buf, "mm.2.bias"))             mm->mm_2_bias = *t;
        else if (strncmp(buf, "v.blk.", 6) == 0) {
            int il = -1;
            const char *s = NULL;
            if (parse_block_index(buf + 6, &il, &s) || il < 0 || il >= mm->hp.block_count) {
                set_err(err, err_bytes, "out-of-range vision block tensor %s", buf);
                nameset_free(&seen); free(raw); qwen4_mmproj_close(mm);
                return QWEN4_ADMIT_BAD_MMPROJ;
            }
            Qwen4VisionLayerTensors *VL = &mm->layers[il];
            if (!strcmp(s, "ln1.weight"))           VL->ln1_weight = *t;
            else if (!strcmp(s, "ln1.bias"))        VL->ln1_bias = *t;
            else if (!strcmp(s, "ln2.weight"))      VL->ln2_weight = *t;
            else if (!strcmp(s, "ln2.bias"))        VL->ln2_bias = *t;
            else if (!strcmp(s, "attn_qkv.weight")) VL->attn_qkv_weight = *t;
            else if (!strcmp(s, "attn_qkv.bias"))   VL->attn_qkv_bias = *t;
            else if (!strcmp(s, "attn_q.weight"))   VL->attn_q_weight = *t;
            else if (!strcmp(s, "attn_q.bias"))     VL->attn_q_bias = *t;
            else if (!strcmp(s, "attn_k.weight"))   VL->attn_k_weight = *t;
            else if (!strcmp(s, "attn_k.bias"))     VL->attn_k_bias = *t;
            else if (!strcmp(s, "attn_v.weight"))   VL->attn_v_weight = *t;
            else if (!strcmp(s, "attn_v.bias"))     VL->attn_v_bias = *t;
            else if (!strcmp(s, "attn_out.weight")) VL->attn_out_weight = *t;
            else if (!strcmp(s, "attn_out.bias"))   VL->attn_out_bias = *t;
            else if (!strcmp(s, "ffn_up.weight"))   VL->ffn_up_weight = *t;
            else if (!strcmp(s, "ffn_up.bias"))     VL->ffn_up_bias = *t;
            else if (!strcmp(s, "ffn_down.weight")) VL->ffn_down_weight = *t;
            else if (!strcmp(s, "ffn_down.bias"))   VL->ffn_down_bias = *t;
            else {
                set_err(err, err_bytes, "unknown vision block tensor %s", buf);
                nameset_free(&seen); free(raw); qwen4_mmproj_close(mm);
                return QWEN4_ADMIT_BAD_MMPROJ;
            }
        } else {
            set_err(err, err_bytes, "unknown mmproj tensor %s", buf);
            nameset_free(&seen); free(raw); qwen4_mmproj_close(mm);
            return QWEN4_ADMIT_BAD_MMPROJ;
        }
        mm->total_bytes += t->nbytes;
    }
    nameset_free(&seen);
    free(raw);

    const int64_t vd = mm->hp.embedding_length;
    const int64_t vff = mm->hp.feed_forward_length;
    if (!mm->patch_embd_weight.present || !mm->position_embd_weight.present ||
        !shape_eq_1d(&mm->post_ln_weight, vd) || !mm->mm_0_weight.present ||
        !mm->mm_2_weight.present || (int64_t)mm->mm_2_weight.dims[1] != mm->hp.projection_dim) {
        set_err(err, err_bytes, "mmproj %s missing required patch/post_ln/merger tensors", path);
        qwen4_mmproj_close(mm);
        return QWEN4_ADMIT_BAD_MMPROJ;
    }

    for (int il = 0; il < (int)mm->hp.block_count; il++) {
        const Qwen4VisionLayerTensors *VL = &mm->layers[il];
        int qkv_ok = shape_eq_2d(&VL->attn_qkv_weight, vd, 3 * vd) ||
                     (shape_eq_2d(&VL->attn_q_weight, vd, vd) &&
                      shape_eq_2d(&VL->attn_k_weight, vd, vd) &&
                      shape_eq_2d(&VL->attn_v_weight, vd, vd));
        if (!shape_eq_1d(&VL->ln1_weight, vd) || !shape_eq_1d(&VL->ln2_weight, vd) ||
            !qkv_ok || !shape_eq_2d(&VL->attn_out_weight, vd, vd) ||
            !shape_eq_2d(&VL->ffn_up_weight, vd, vff) ||
            !shape_eq_2d(&VL->ffn_down_weight, vff, vd)) {
            set_err(err, err_bytes, "mmproj v.blk.%d missing or malformed vision layer tensors", il);
            qwen4_mmproj_close(mm);
            return QWEN4_ADMIT_BAD_MMPROJ;
        }
    }

    return QWEN4_ADMIT_OK;
}

int qwen4_gguf_attach_mmproj(Qwen4GGUF *g, const char *mmproj_path, int header_only,
                             char *err, size_t err_bytes) {
    if (err && err_bytes > 0) err[0] = '\0';
    if (!g || g->n_shards < 1 || !mmproj_path) {
        set_err(err, err_bytes, "invalid arguments to qwen4_gguf_attach_mmproj");
        return QWEN4_ADMIT_IO;
    }
    if (g->has_mmproj) {
        set_err(err, err_bytes, "mmproj already attached");
        return QWEN4_ADMIT_BAD_MMPROJ;
    }
    Qwen4MMProj mm;
    int rc = qwen4_mmproj_open(mmproj_path, header_only, &mm, err, err_bytes);
    if (rc != QWEN4_ADMIT_OK) return rc;
    if (mm.hp.projection_dim != g->hp.n_embd) {
        set_err(err, err_bytes, "mmproj projection_dim %lld != model n_embd %lld",
                (long long)mm.hp.projection_dim, (long long)g->hp.n_embd);
        qwen4_mmproj_close(&mm);
        return QWEN4_ADMIT_BAD_MMPROJ;
    }
    g->mmproj = mm;
    g->has_mmproj = 1;
    g->mmproj_gpu_bytes = mm.total_bytes;
    g->gpu_resident_weights_bytes = g->trunk_gpu_bytes + g->mtp_gpu_bytes + g->mmproj_gpu_bytes;
    return QWEN4_ADMIT_OK;
}

/* ---- GPU-resident vs host-lazy PLE mmap budget planner ---- */

Qwen4BudgetCode qwen4_gguf_plan_budget(const Qwen4GGUF *g,
                                       uint64_t gpu_vram_limit_bytes,
                                       uint64_t host_mmap_limit_bytes,
                                       int64_t  context_tokens,
                                       int      kv_elem_bytes,
                                       int      idx_elem_bytes,
                                       uint64_t scratch_gpu_bytes,
                                       uint64_t margin_gpu_bytes,
                                       Qwen4MemoryBudget *out) {
    if (!out) return QWEN4_BUDGET_SHAPE;
    memset(out, 0, sizeof *out);
    if (!g || g->n_shards < 1 || g->trunk_gpu_bytes == 0 ||
        gpu_vram_limit_bytes == 0 || gpu_vram_limit_bytes > QWEN4_MAX_MEMORY_BYTES ||
        host_mmap_limit_bytes > QWEN4_MAX_MEMORY_BYTES ||
        context_tokens < 1 || kv_elem_bytes < 1 || idx_elem_bytes < 1 ||
        scratch_gpu_bytes > QWEN4_MAX_MEMORY_BYTES || margin_gpu_bytes > QWEN4_MAX_MEMORY_BYTES) {
        out->status = QWEN4_BUDGET_SHAPE;
        return QWEN4_BUDGET_SHAPE;
    }

    const Qwen4GGUFHParams *hp = &g->hp;
    int64_t recr_layers = 0;
    for (int64_t i = 0; i < hp->n_layer_all; i++) {
        if (hp->is_recurrent[i]) recr_layers++;
    }
    int64_t full_layers = hp->n_layer_all - recr_layers;

    uint64_t kv_per_tok = (uint64_t)(2 * hp->n_head_kv * hp->key_length * kv_elem_bytes +
                                     2 * hp->indexer_key_length * idx_elem_bytes);
    uint64_t attn_bytes = (uint64_t)full_layers * (uint64_t)context_tokens * kv_per_tok;

    uint64_t conv_ch = (uint64_t)(hp->ssm_state_size * (hp->ssm_group_count * 2 + hp->ssm_dt_rank));
    uint64_t ssm_per_layer = (uint64_t)(hp->ssm_state_size * hp->ssm_state_size * hp->ssm_dt_rank) * 4ULL +
                             (uint64_t)(hp->ssm_conv_kernel - 1) * conv_ch * 4ULL;
    uint64_t recr_bytes = (uint64_t)recr_layers * ssm_per_layer;

    uint64_t ple_state_bytes = 0;
    if (hp->n_ple == 1) {
        ple_state_bytes = (uint64_t)(hp->ple_conv_kernel - 1) *
                          (uint64_t)hp->ple_ngram_size *
                          (uint64_t)hp->hc_dim * 4ULL;
    }

    uint64_t kv_state_bytes = attn_bytes + recr_bytes + ple_state_bytes;
    uint64_t gpu_weights = g->trunk_gpu_bytes + g->mtp_gpu_bytes + g->mmproj_gpu_bytes;
    uint64_t gpu_total = gpu_weights + kv_state_bytes + scratch_gpu_bytes + margin_gpu_bytes;

    if (gpu_total > gpu_vram_limit_bytes) {
        out->status = QWEN4_BUDGET_GPU_EXCEEDED;
        return QWEN4_BUDGET_GPU_EXCEEDED;
    }
    if (host_mmap_limit_bytes > 0 && g->ple_mmap_bytes > host_mmap_limit_bytes) {
        out->status = QWEN4_BUDGET_MMAP_EXCEEDED;
        return QWEN4_BUDGET_MMAP_EXCEEDED;
    }

    out->status = QWEN4_BUDGET_OK;
    out->gpu_resident_weights_bytes = gpu_weights;
    out->gpu_kv_state_bytes = kv_state_bytes;
    out->gpu_resident_bytes = gpu_total;
    out->gpu_headroom_bytes = gpu_vram_limit_bytes - gpu_total;
    out->ple_mmap_bytes = g->ple_mmap_bytes;
    out->total_checkpoint_bytes = gpu_weights + g->ple_mmap_bytes;
    return QWEN4_BUDGET_OK;
}

/* ---- Host-side PLE n-gram hash, MADV_WILLNEED page prefetch, and lazy mmap F32 gather ---- */

int qwen4_ple_hash_ngram_rows(const Qwen4GGUF *g,
                              const int32_t *tokens,
                              const uint8_t *is_embd,
                              size_t n_tokens,
                              const int32_t *prev_tokens,
                              int32_t *out_rows) {
    if (!g || g->hp.n_ple != 1 || g->hp.ple_n_heads < 1) return QWEN4_ADMIT_BAD_PLE_COUNT;
    if (n_tokens == 0) return QWEN4_ADMIT_OK;
    if (!out_rows || (!tokens && !is_embd)) return QWEN4_ADMIT_BAD_PLE_HPARAMS;

    const Qwen4GGUFHParams *hp = &g->hp;
    const int64_t n_gram = hp->ple_ngram_size;
    const int64_t n_heads = hp->ple_n_heads;
    const int64_t per_gram = hp->ple_heads_per_ngram;
    const int32_t eos = (int32_t)hp->ple_eos_token_id;
    const int32_t img_tok = hp->ple_embd_token;
    const size_t n_prev = (size_t)(n_gram - 1);
    if (n_prev > 0 && !prev_tokens) return QWEN4_ADMIT_BAD_PLE_HPARAMS;

    /* Validate all token IDs before writing out_rows. */
    for (size_t i = 0; i < n_tokens; i++) {
        int emb = (!tokens) || (is_embd && is_embd[i] != 0);
        if (!emb && (tokens[i] < 0 || tokens[i] >= hp->n_vocab)) {
            return QWEN4_ADMIT_BAD_PLE_RANGE;
        }
    }

    for (size_t i = 0; i < n_tokens; i++) {
        int emb = (!tokens) || (is_embd && is_embd[i] != 0);
        int64_t ctx[QWEN4_MAX_PLE_NGRAM];
        ctx[0] = emb ? (int64_t)img_tok : (int64_t)tokens[i];
        int cut = 0;
        for (int64_t s = 1; s < n_gram; s++) {
            int32_t pt = cut ? -1 : prev_tokens[i * n_prev + (n_prev - (size_t)s)];
            if (pt < 0 || pt == eos || pt >= hp->n_vocab) cut = 1;
            ctx[s] = cut ? (int64_t)eos : (int64_t)pt;
        }
        for (int64_t n = 2; n <= n_gram; n++) {
            uint64_t mixed = (uint64_t)ctx[0] * hp->ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; j++) {
                mixed ^= (uint64_t)ctx[j] * hp->ple_layer_multipliers[j];
            }
            int64_t base = (n - 2) * per_gram;
            for (int64_t gh = 0; gh < per_gram; gh++) {
                int64_t h_i = base + gh;
                uint64_t row = (mixed % (uint64_t)hp->ple_head_vocab_sizes[h_i]) +
                               (uint64_t)hp->ple_head_offsets[h_i];
                out_rows[i * (size_t)n_heads + (size_t)h_i] = (int32_t)row;
            }
        }
    }
    return QWEN4_ADMIT_OK;
}

int qwen4_ple_prefetch_rows(const Qwen4GGUF *g, const int32_t *row_indices, size_t n_rows) {
    if (!g || g->hp.n_ple != 1 || !g->per_layer_tok_embd.present) return QWEN4_ADMIT_BAD_PLE_COUNT;
    if (!g->per_layer_tok_embd.data) return QWEN4_ADMIT_BAD_TENSOR_EXTENT;
    if (n_rows == 0) return QWEN4_ADMIT_OK;
    if (!row_indices) return QWEN4_ADMIT_BAD_PLE_RANGE;

    uint64_t row_bytes = qwen4_type_row_bytes(g->per_layer_tok_embd.type,
                                              (uint64_t)g->hp.ple_head_dim);
    if (row_bytes == 0) return QWEN4_ADMIT_BAD_TENSOR_SCHEMA;

    for (size_t i = 0; i < n_rows; i++) {
        if (row_indices[i] < 0 || (int64_t)row_indices[i] >= g->hp.ple_rows) {
            return QWEN4_ADMIT_BAD_PLE_RANGE;
        }
    }

    size_t page = qwen4_os_page_size();
    uintptr_t base = (uintptr_t)g->per_layer_tok_embd.data;
    uintptr_t prev_lo = 0, prev_hi = 0;

    for (size_t i = 0; i < n_rows; i++) {
        uint64_t off = (uint64_t)row_indices[i] * row_bytes;
        uintptr_t lo = (base + (uintptr_t)off) & ~(uintptr_t)(page - 1u);
        uintptr_t hi = (base + (uintptr_t)(off + row_bytes) + page - 1u) & ~(uintptr_t)(page - 1u);
        if (lo == prev_lo && hi == prev_hi) continue;
        if (prev_hi > prev_lo && lo == prev_hi) {
            prev_hi = hi;
            continue;
        }
        if (prev_hi > prev_lo) qwen4_advise_willneed_aligned(prev_lo, prev_hi);
        prev_lo = lo;
        prev_hi = hi;
    }
    if (prev_hi > prev_lo) qwen4_advise_willneed_aligned(prev_lo, prev_hi);
    return QWEN4_ADMIT_OK;
}

int qwen4_ple_gather_f32(const Qwen4GGUF *g,
                         const int32_t *row_indices,
                         size_t n_rows,
                         int prefetch,
                         float *dst,
                         char *err,
                         size_t err_bytes) {
    if (err && err_bytes > 0) err[0] = '\0';
    if (!g || g->hp.n_ple != 1 || !g->per_layer_tok_embd.present) {
        set_err(err, err_bytes, "model has no PLE embedding table");
        return QWEN4_ADMIT_BAD_PLE_COUNT;
    }
    if (!g->per_layer_tok_embd.data) {
        set_err(err, err_bytes, "PLE gather unavailable in header_only mode");
        return QWEN4_ADMIT_BAD_TENSOR_EXTENT;
    }
    if (n_rows == 0) return QWEN4_ADMIT_OK;
    if (!row_indices || !dst) {
        set_err(err, err_bytes, "null row_indices or dst in qwen4_ple_gather_f32");
        return QWEN4_ADMIT_BAD_PLE_RANGE;
    }

    const int64_t head_dim = g->hp.ple_head_dim;
    const uint64_t row_bytes = qwen4_type_row_bytes(g->per_layer_tok_embd.type, (uint64_t)head_dim);
    if (row_bytes == 0) {
        set_err(err, err_bytes, "unsupported PLE quant type %u", g->per_layer_tok_embd.type);
        return QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
    }

    /* Validate all row indices upfront so dst is untouched on any invalid index. */
    for (size_t i = 0; i < n_rows; i++) {
        if (row_indices[i] < 0 || (int64_t)row_indices[i] >= g->hp.ple_rows) {
            set_err(err, err_bytes, "PLE row index %d out of bounds [0, %lld)",
                    row_indices[i], (long long)g->hp.ple_rows);
            return QWEN4_ADMIT_BAD_PLE_RANGE;
        }
    }

    if (prefetch) {
        int prc = qwen4_ple_prefetch_rows(g, row_indices, n_rows);
        if (prc != QWEN4_ADMIT_OK) return prc;
    }

    const uint8_t *base = g->per_layer_tok_embd.data;
    const float scale = g->per_layer_tok_embd_scale.present ? g->hp.ple_embd_scale : 1.0f;
    const int apply_scale = (scale != 1.0f);

    for (size_t i = 0; i < n_rows; i++) {
        const uint8_t *src_row = base + (uint64_t)row_indices[i] * row_bytes;
        float *dst_row = dst + i * (size_t)head_dim;
        if (qwen4_dequant_row_f32(g->per_layer_tok_embd.type, src_row, dst_row, head_dim) != 0) {
            set_err(err, err_bytes, "PLE dequant failed at row %d", row_indices[i]);
            return QWEN4_ADMIT_BAD_TENSOR_SCHEMA;
        }
        if (apply_scale) {
            for (int64_t d = 0; d < head_dim; d++) {
                dst_row[d] *= scale;
            }
        }
    }

    return QWEN4_ADMIT_OK;
}

/* ============================================================================
 * Zero-Tensor Streaming GGUF v3 Header Inspector (`--inspect-gguf <path>`)
 * Reads ONLY the GGUF v3 header + KV metadata + tensor info via bounded pread/ReadFile
 * rolling window (zero mmap, zero tensor payload reads, O(1) fixed-width array skip).
 * ============================================================================ */

#ifdef QWEN4_HAS_COAX_BUNDLE

#define Q4_INSPECT_WIN_BYTES (256u * 1024u)

typedef struct {
#ifdef _WIN32
    HANDLE   fh;
#else
    int      fd;
#endif
    int64_t  file_size;
    int64_t  cursor;
    uint8_t *win;
    int64_t  win_off;
    int64_t  win_len;
} GgufStream;

static int gs_pread_raw(GgufStream *s, int64_t off, void *dst, size_t len) {
    uint8_t *p = (uint8_t *)dst;
    size_t rem = len;
    int64_t cur = off;
    while (rem > 0) {
#ifdef _WIN32
        LARGE_INTEGER li;
        li.QuadPart = cur;
        if (!SetFilePointerEx(s->fh, li, NULL, FILE_BEGIN)) return -1;
        DWORD chunk = (rem > (1u << 20)) ? (DWORD)(1u << 20) : (DWORD)rem;
        DWORD got = 0;
        if (!ReadFile(s->fh, p, chunk, &got, NULL) || got == 0) return -1;
        p += (size_t)got;
        cur += (int64_t)got;
        rem -= (size_t)got;
#else
        ssize_t got = pread(s->fd, p, rem, (off_t)cur);
        if (got < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (got == 0) return -1;
        p += (size_t)got;
        cur += (int64_t)got;
        rem -= (size_t)got;
#endif
    }
    return 0;
}

static int gs_read(GgufStream *s, void *dst, size_t len) {
    if (len == 0) return 0;
    if (s->cursor < 0 || (uint64_t)len > (uint64_t)(s->file_size - s->cursor)) return -1;

    if (s->cursor >= s->win_off && s->cursor + (int64_t)len <= s->win_off + s->win_len) {
        if (dst) memcpy(dst, s->win + (s->cursor - s->win_off), len);
        s->cursor += (int64_t)len;
        return 0;
    }

    if (len > Q4_INSPECT_WIN_BYTES / 2u) {
        if (dst && gs_pread_raw(s, s->cursor, dst, len) != 0) return -1;
        s->cursor += (int64_t)len;
        return 0;
    }

    int64_t rem_file = s->file_size - s->cursor;
    size_t fill = (rem_file < (int64_t)Q4_INSPECT_WIN_BYTES) ? (size_t)rem_file : (size_t)Q4_INSPECT_WIN_BYTES;
    if (gs_pread_raw(s, s->cursor, s->win, fill) != 0) return -1;
    s->win_off = s->cursor;
    s->win_len = (int64_t)fill;
    if (dst) memcpy(dst, s->win, len);
    s->cursor += (int64_t)len;
    return 0;
}

static int gs_u32(GgufStream *s, uint32_t *out) {
    uint8_t b[4];
    if (gs_read(s, b, 4) != 0) return -1;
    *out = rd_le32(b);
    return 0;
}

static int gs_u64(GgufStream *s, uint64_t *out) {
    uint8_t b[8];
    if (gs_read(s, b, 8) != 0) return -1;
    *out = (uint64_t)rd_le32(b) | ((uint64_t)rd_le32(b + 4) << 32);
    return 0;
}

static int gs_scalar_i64(GgufStream *s, uint32_t vt, int64_t *out) {
    uint8_t b[8];
    switch (vt) {
        case QGT_UINT8:  if (gs_read(s, b, 1) != 0) return -1; *out = (int64_t)b[0]; return 0;
        case QGT_INT8:   if (gs_read(s, b, 1) != 0) return -1; *out = (int64_t)(int8_t)b[0]; return 0;
        case QGT_UINT16: if (gs_read(s, b, 2) != 0) return -1; *out = (int64_t)rd_le16(b); return 0;
        case QGT_INT16:  if (gs_read(s, b, 2) != 0) return -1; *out = (int64_t)(int16_t)rd_le16(b); return 0;
        case QGT_UINT32: if (gs_read(s, b, 4) != 0) return -1; *out = (int64_t)rd_le32(b); return 0;
        case QGT_INT32:  if (gs_read(s, b, 4) != 0) return -1; *out = (int64_t)(int32_t)rd_le32(b); return 0;
        case QGT_UINT64: {
            uint64_t u = 0;
            if (gs_u64(s, &u) != 0 || u > (uint64_t)INT64_MAX) return -1;
            *out = (int64_t)u;
            return 0;
        }
        case QGT_INT64: {
            uint64_t u = 0;
            if (gs_u64(s, &u) != 0) return -1;
            int64_t v = 0;
            memcpy(&v, &u, 8);
            *out = v;
            return 0;
        }
        case QGT_BOOL:   if (gs_read(s, b, 1) != 0) return -1; *out = (b[0] != 0) ? 1 : 0; return 0;
        default:         return -1;
    }
}

static int gs_skip_val(GgufStream *s, uint32_t vt, int64_t depth, coax_t_GgufInspectStatus *st_out) {
    int64_t w = gi_scalar_width((int64_t)vt);
    if (w > 0) {
        if (s->cursor > s->file_size - w) {
            *st_out = COAX_GgufInspectStatus_truncated;
            return -1;
        }
        s->cursor += w;
        return 0;
    }
    if (vt == QGT_STRING) {
        uint64_t slen = 0;
        if (gs_u64(s, &slen) != 0) {
            *st_out = COAX_GgufInspectStatus_truncated;
            return -1;
        }
        if (slen > (uint64_t)INT64_MAX) {
            *st_out = COAX_GgufInspectStatus_bad_string_bounds;
            return -1;
        }
        coax_t_GgufInspectStatus sst = gi_admit_string_span(s->cursor, (int64_t)slen, s->file_size);
        if (sst != COAX_GgufInspectStatus_ok) {
            *st_out = sst;
            return -1;
        }
        s->cursor += (int64_t)slen;
        return 0;
    }
    if (vt == QGT_ARRAY) {
        int64_t next_depth = depth + 1;
        coax_t_GgufInspectStatus ast = gi_admit_array_depth(next_depth);
        if (ast != COAX_GgufInspectStatus_ok) {
            *st_out = ast;
            return -1;
        }
        uint32_t elem_vt = 0;
        uint64_t elem_cnt = 0;
        if (gs_u32(s, &elem_vt) != 0 || gs_u64(s, &elem_cnt) != 0) {
            *st_out = COAX_GgufInspectStatus_truncated;
            return -1;
        }
        if (elem_cnt > (uint64_t)INT64_MAX) {
            *st_out = COAX_GgufInspectStatus_overflow;
            return -1;
        }
        if (elem_vt != QGT_STRING && elem_vt != QGT_ARRAY) {
            if (gi_scalar_width((int64_t)elem_vt) <= 0) {
                *st_out = COAX_GgufInspectStatus_bad_value_type;
                return -1;
            }
            int64_t skip = gi_scalar_array_skip_bytes((int64_t)elem_vt, (int64_t)elem_cnt, s->file_size - s->cursor);
            if (skip < 0) {
                *st_out = COAX_GgufInspectStatus_truncated;
                return -1;
            }
            s->cursor += skip;
            return 0;
        }
        for (uint64_t i = 0; i < elem_cnt; i++) {
            if (gs_skip_val(s, elem_vt, next_depth, st_out) != 0) return -1;
        }
        return 0;
    }
    *st_out = COAX_GgufInspectStatus_bad_value_type;
    return -1;
}

static int gs_read_max_i64_or_arr(GgufStream *s, uint32_t vt, int64_t *out_max,
                                  int64_t *opt_arr, size_t arr_cap, uint64_t *opt_len,
                                  coax_t_GgufInspectStatus *st_out) {
    if (vt == QGT_ARRAY) {
        coax_t_GgufInspectStatus ast = gi_admit_array_depth(1);
        if (ast != COAX_GgufInspectStatus_ok) { *st_out = ast; return -1; }
        uint32_t at = 0;
        uint64_t al = 0;
        if (gs_u32(s, &at) != 0 || gs_u64(s, &al) != 0) { *st_out = COAX_GgufInspectStatus_truncated; return -1; }
        if (al > (uint64_t)INT64_MAX || al > (1ULL << 20)) { *st_out = COAX_GgufInspectStatus_bad_counts; return -1; }
        if (opt_len) *opt_len = al;
        int64_t mx = 0;
        for (uint64_t i = 0; i < al; i++) {
            int64_t v = 0;
            if (gs_scalar_i64(s, at, &v) != 0) { *st_out = COAX_GgufInspectStatus_bad_value_type; return -1; }
            if (i == 0 || v > mx) mx = v;
            if (opt_arr && i < arr_cap) opt_arr[i] = v;
        }
        if (out_max) *out_max = mx;
        return 0;
    }
    int64_t v = 0;
    if (gs_scalar_i64(s, vt, &v) != 0) { *st_out = COAX_GgufInspectStatus_bad_value_type; return -1; }
    if (out_max) *out_max = v;
    if (opt_arr) {
        for (size_t i = 0; i < arr_cap; i++) opt_arr[i] = v;
    }
    if (opt_len) *opt_len = 1;
    return 0;
}

static int str_ends_with(const char *s, size_t n, const char *suf) {
    size_t sn = strlen(suf);
    return n >= sn && memcmp(s + (n - sn), suf, sn) == 0;
}

static const char *quant_code_str(coax_t_GgufQuantCode qc) {
    switch (qc) {
        case COAX_GgufQuantCode_f32_q:   return "F32";
        case COAX_GgufQuantCode_f16_q:   return "F16";
        case COAX_GgufQuantCode_q4_0:    return "Q4_0";
        case COAX_GgufQuantCode_q4_1:    return "Q4_1";
        case COAX_GgufQuantCode_q8_0:    return "Q8_0";
        case COAX_GgufQuantCode_q5_0:    return "Q5_0";
        case COAX_GgufQuantCode_q5_1:    return "Q5_1";
        case COAX_GgufQuantCode_q2_k:    return "Q2_K";
        case COAX_GgufQuantCode_q3_k_s:  return "Q3_K_S";
        case COAX_GgufQuantCode_q3_k_m:  return "Q3_K_M";
        case COAX_GgufQuantCode_q3_k_l:  return "Q3_K_L";
        case COAX_GgufQuantCode_q4_k_s:  return "Q4_K_S";
        case COAX_GgufQuantCode_q4_k_m:  return "Q4_K_M";
        case COAX_GgufQuantCode_q5_k_s:  return "Q5_K_S";
        case COAX_GgufQuantCode_q5_k_m:  return "Q5_K_M";
        case COAX_GgufQuantCode_q6_k:    return "Q6_K";
        case COAX_GgufQuantCode_iq2_xxs: return "IQ2_XXS";
        case COAX_GgufQuantCode_iq2_xs:  return "IQ2_XS";
        case COAX_GgufQuantCode_q2_k_s:  return "Q2_K_S";
        case COAX_GgufQuantCode_iq3_xs:  return "IQ3_XS";
        case COAX_GgufQuantCode_iq3_xxs: return "IQ3_XXS";
        case COAX_GgufQuantCode_iq1_s:   return "IQ1_S";
        case COAX_GgufQuantCode_iq4_nl:  return "IQ4_NL";
        case COAX_GgufQuantCode_iq3_s:   return "IQ3_S";
        case COAX_GgufQuantCode_iq3_m:   return "IQ3_M";
        case COAX_GgufQuantCode_iq2_s:   return "IQ2_S";
        case COAX_GgufQuantCode_iq2_m:   return "IQ2_M";
        case COAX_GgufQuantCode_iq4_xs:  return "IQ4_XS";
        case COAX_GgufQuantCode_iq1_m:   return "IQ1_M";
        case COAX_GgufQuantCode_bf16_q:  return "BF16";
        default:                         return "UNKNOWN";
    }
}

static const char *inspect_status_msg(coax_t_GgufInspectStatus st) {
    switch (st) {
        case COAX_GgufInspectStatus_bad_magic:            return "not a GGUF file (bad magic)";
        case COAX_GgufInspectStatus_bad_version:          return "unsupported GGUF version (expected v3)";
        case COAX_GgufInspectStatus_bad_counts:           return "GGUF header tensor/KV count out of bounds";
        case COAX_GgufInspectStatus_bad_alignment:        return "invalid GGUF general.alignment";
        case COAX_GgufInspectStatus_bad_value_type:       return "invalid GGUF metadata value type";
        case COAX_GgufInspectStatus_bad_string_bounds:    return "GGUF string length exceeds header/file bounds";
        case COAX_GgufInspectStatus_array_depth_exceeded: return "GGUF array nesting depth exceeds maximum (64)";
        case COAX_GgufInspectStatus_overflow:             return "GGUF arithmetic overflow in header bounds";
        case COAX_GgufInspectStatus_truncated:            return "truncated GGUF header";
        case COAX_GgufInspectStatus_bad_tensor_shape:     return "invalid GGUF tensor shape or type";
        case COAX_GgufInspectStatus_bad_tensor_extent:    return "GGUF tensor payload extends past EOF or misaligns";
        default:                                          return "GGUF inspection failed";
    }
}

typedef struct {
    int64_t rel_off;
    int64_t nbytes;
} GiTensorSpan;

int qwen4_gguf_inspect_file(const char *path, Qwen4GgufInspect *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    snprintf(out->template_thinking_mode, sizeof(out->template_thinking_mode), "none");
    if (!path || !path[0]) {
        snprintf(out->error, sizeof(out->error), "empty GGUF path");
        return -1;
    }
    snprintf(out->path, sizeof(out->path), "%s", path);

    GgufStream s;
    memset(&s, 0, sizeof(s));
#ifdef _WIN32
    s.fh = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                       NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (s.fh == INVALID_HANDLE_VALUE) {
        snprintf(out->error, sizeof(out->error), "cannot open file (%lu)", (unsigned long)GetLastError());
        return -1;
    }
    LARGE_INTEGER fsz;
    if (!GetFileSizeEx(s.fh, &fsz) || fsz.QuadPart < 0) {
        CloseHandle(s.fh);
        snprintf(out->error, sizeof(out->error), "cannot stat file size");
        return -1;
    }
    s.file_size = (int64_t)fsz.QuadPart;
#else
    s.fd = open(path, O_RDONLY);
    if (s.fd < 0) {
        snprintf(out->error, sizeof(out->error), "cannot open file: %s", strerror(errno));
        return -1;
    }
    struct stat st;
    if (fstat(s.fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        close(s.fd);
        snprintf(out->error, sizeof(out->error), "path is not a regular file");
        return -1;
    }
    s.file_size = (int64_t)st.st_size;
#endif
    out->size_bytes = s.file_size;

    s.win = (uint8_t *)malloc(Q4_INSPECT_WIN_BYTES);
    char *tpl_buf = NULL;
    size_t tpl_len = 0;
    int tpl_present = 0;
    GiTensorSpan *tspans = NULL;

    if (!s.win) {
        snprintf(out->error, sizeof(out->error), "out of memory");
        goto fail;
    }
    if (s.file_size < 24) {
        snprintf(out->error, sizeof(out->error), "%s",
                 s.file_size >= 4 ? "truncated GGUF header (< 24 bytes)" : "not a GGUF file (too small)");
        goto fail;
    }

    uint32_t magic = 0, ver = 0;
    uint64_t n_tensors_u = 0, n_kv_u = 0;
    if (gs_u32(&s, &magic) != 0 || gs_u32(&s, &ver) != 0 ||
        gs_u64(&s, &n_tensors_u) != 0 || gs_u64(&s, &n_kv_u) != 0) {
        snprintf(out->error, sizeof(out->error), "truncated GGUF header");
        goto fail;
    }
    if (n_tensors_u > (uint64_t)INT64_MAX || n_kv_u > (uint64_t)INT64_MAX) {
        snprintf(out->error, sizeof(out->error), "GGUF header counts overflow int64");
        goto fail;
    }

    coax_t_GgufInspectStatus hst = gi_admit_header(magic, (int64_t)ver, (int64_t)n_tensors_u, (int64_t)n_kv_u);
    if (hst != COAX_GgufInspectStatus_ok) {
        snprintf(out->error, sizeof(out->error), "%s", inspect_status_msg(hst));
        goto fail;
    }
    out->gguf_version = (int)ver;

    coax_t_GgufKindSpec kind_spec;
    memset(&kind_spec, 0, sizeof(kind_spec));
    kind_spec.pooling_type = -1;

    int64_t alignment = 32;
    int has_file_type = 0;
    int64_t file_type = -1;
    int64_t split_count_raw = 0;
    int64_t full_attn_interval = 0;
    int has_rec_arr = 0;
    int64_t rec_arr[QWEN4_MAX_LAYERS];
    memset(rec_arr, 0, sizeof(rec_arr));
    uint64_t rec_arr_len = 0;
    int64_t ssm_conv_kernel = 0, ssm_state_size = 0, ssm_group_count = 0, ssm_dt_rank = 0;

    for (uint64_t i = 0; i < n_kv_u; i++) {
        uint64_t klen = 0;
        if (gs_u64(&s, &klen) != 0) {
            snprintf(out->error, sizeof(out->error), "truncated GGUF KV key length");
            goto fail;
        }
        if (klen == 0 || klen > 1024u) {
            snprintf(out->error, sizeof(out->error), "invalid GGUF KV key length");
            goto fail;
        }
        coax_t_GgufInspectStatus kst = gi_admit_string_span(s.cursor, (int64_t)klen, s.file_size);
        if (kst != COAX_GgufInspectStatus_ok) {
            snprintf(out->error, sizeof(out->error), "%s", inspect_status_msg(kst));
            goto fail;
        }
        char kbuf[1025];
        if (gs_read(&s, kbuf, (size_t)klen) != 0) {
            snprintf(out->error, sizeof(out->error), "truncated GGUF KV key");
            goto fail;
        }
        kbuf[klen] = '\0';

        uint32_t vt = 0;
        if (gs_u32(&s, &vt) != 0) {
            snprintf(out->error, sizeof(out->error), "truncated GGUF KV value type");
            goto fail;
        }

        if (strncmp(kbuf, "clip.", 5) == 0) kind_spec.has_clip_prefix = 1;
        if (strncmp(kbuf, "adapter.lora", 12) == 0) kind_spec.has_lora_keys = 1;
        if (strcmp(kbuf, "tokenizer.chat_template.rerank") == 0) kind_spec.has_rerank_template = 1;
        if (str_ends_with(kbuf, (size_t)klen, ".classifier.output_labels") ||
            str_ends_with(kbuf, (size_t)klen, ".classifier_labels")) {
            kind_spec.has_classifier_labels = 1;
        }

        coax_t_GgufInspectStatus sk_st = COAX_GgufInspectStatus_ok;
        if (strcmp(kbuf, "general.architecture") == 0 && vt == QGT_STRING) {
            uint64_t sl = 0;
            if (gs_u64(&s, &sl) != 0 || sl > (uint64_t)INT64_MAX ||
                gi_admit_string_span(s.cursor, (int64_t)sl, s.file_size) != COAX_GgufInspectStatus_ok) {
                snprintf(out->error, sizeof(out->error), "invalid general.architecture string");
                goto fail;
            }
            size_t cp = (sl < sizeof(out->architecture) - 1u) ? (size_t)sl : (sizeof(out->architecture) - 1u);
            if (cp > 0 && gs_read(&s, out->architecture, cp) != 0) {
                snprintf(out->error, sizeof(out->error), "truncated general.architecture");
                goto fail;
            }
            out->architecture[cp] = '\0';
            if (sl > cp) s.cursor += (int64_t)(sl - cp);
            if (strcmp(out->architecture, "clip") == 0) kind_spec.arch_is_clip = 1;
        } else if (strcmp(kbuf, "general.type") == 0 && vt == QGT_STRING) {
            uint64_t sl = 0;
            if (gs_u64(&s, &sl) != 0 || sl > (uint64_t)INT64_MAX ||
                gi_admit_string_span(s.cursor, (int64_t)sl, s.file_size) != COAX_GgufInspectStatus_ok) {
                snprintf(out->error, sizeof(out->error), "invalid general.type string");
                goto fail;
            }
            char gt[64];
            size_t cp = (sl < sizeof(gt) - 1u) ? (size_t)sl : (sizeof(gt) - 1u);
            if (cp > 0 && gs_read(&s, gt, cp) != 0) { snprintf(out->error, sizeof(out->error), "truncated general.type"); goto fail; }
            gt[cp] = '\0';
            if (sl > cp) s.cursor += (int64_t)(sl - cp);
            if (strcmp(gt, "mmproj") == 0) kind_spec.general_type_is_mmproj = 1;
            if (strcmp(gt, "adapter") == 0) kind_spec.general_type_is_adapter = 1;
        } else if (strcmp(kbuf, "adapter.type") == 0 && vt == QGT_STRING) {
            uint64_t sl = 0;
            if (gs_u64(&s, &sl) != 0 || sl > (uint64_t)INT64_MAX ||
                gi_admit_string_span(s.cursor, (int64_t)sl, s.file_size) != COAX_GgufInspectStatus_ok) {
                snprintf(out->error, sizeof(out->error), "invalid adapter.type string");
                goto fail;
            }
            char atp[64];
            size_t cp = (sl < sizeof(atp) - 1u) ? (size_t)sl : (sizeof(atp) - 1u);
            if (cp > 0 && gs_read(&s, atp, cp) != 0) { snprintf(out->error, sizeof(out->error), "truncated adapter.type"); goto fail; }
            atp[cp] = '\0';
            if (sl > cp) s.cursor += (int64_t)(sl - cp);
            if (strcmp(atp, "lora") == 0) kind_spec.adapter_type_is_lora = 1;
        } else if (strcmp(kbuf, "general.alignment") == 0) {
            if (gs_scalar_i64(&s, vt, &alignment) != 0 ||
                gi_admit_alignment(alignment) != COAX_GgufInspectStatus_ok) {
                snprintf(out->error, sizeof(out->error), "invalid GGUF general.alignment");
                goto fail;
            }
        } else if (strcmp(kbuf, "general.file_type") == 0) {
            if (gs_scalar_i64(&s, vt, &file_type) != 0) {
                snprintf(out->error, sizeof(out->error), "invalid general.file_type");
                goto fail;
            }
            has_file_type = 1;
        } else if (strcmp(kbuf, "split.no") == 0) {
            int64_t v = 0;
            if (gs_scalar_i64(&s, vt, &v) != 0 || v < 0 || v > 65535) {
                snprintf(out->error, sizeof(out->error), "invalid split.no");
                goto fail;
            }
            out->split_no = (int)v;
        } else if (strcmp(kbuf, "split.count") == 0) {
            if (gs_scalar_i64(&s, vt, &split_count_raw) != 0 || split_count_raw < 0 || split_count_raw > 65535) {
                snprintf(out->error, sizeof(out->error), "invalid split.count");
                goto fail;
            }
        } else if (strcmp(kbuf, "tokenizer.chat_template") == 0 && vt == QGT_STRING) {
            uint64_t sl = 0;
            if (gs_u64(&s, &sl) != 0 || sl > (uint64_t)INT64_MAX || sl > (16ULL << 20) ||
                gi_admit_string_span(s.cursor, (int64_t)sl, s.file_size) != COAX_GgufInspectStatus_ok) {
                snprintf(out->error, sizeof(out->error), "invalid tokenizer.chat_template bounds");
                goto fail;
            }
            free(tpl_buf);
            tpl_buf = (char *)malloc((size_t)sl + 1u);
            if (!tpl_buf) { snprintf(out->error, sizeof(out->error), "out of memory"); goto fail; }
            if (sl > 0 && gs_read(&s, tpl_buf, (size_t)sl) != 0) {
                snprintf(out->error, sizeof(out->error), "truncated tokenizer.chat_template");
                goto fail;
            }
            tpl_buf[sl] = '\0';
            tpl_len = (size_t)sl;
            tpl_present = 1;
        } else if (str_ends_with(kbuf, (size_t)klen, ".pooling_type")) {
            if (gs_scalar_i64(&s, vt, &kind_spec.pooling_type) != 0) {
                snprintf(out->error, sizeof(out->error), "invalid pooling_type");
                goto fail;
            }
        } else if (str_ends_with(kbuf, (size_t)klen, ".attention.causal")) {
            int64_t cv = 1;
            if (gs_scalar_i64(&s, vt, &cv) != 0) {
                snprintf(out->error, sizeof(out->error), "invalid attention.causal");
                goto fail;
            }
            if (cv == 0) kind_spec.attention_causal_false = 1;
        } else if (strncmp(kbuf, "tokenizer.", 10) != 0 && strncmp(kbuf, "general.", 8) != 0 &&
                   str_ends_with(kbuf, (size_t)klen, ".block_count")) {
            if (gs_scalar_i64(&s, vt, &out->block_count) != 0) { snprintf(out->error, sizeof(out->error), "invalid block_count"); goto fail; }
        } else if (strncmp(kbuf, "tokenizer.", 10) != 0 && strncmp(kbuf, "general.", 8) != 0 &&
                   str_ends_with(kbuf, (size_t)klen, ".embedding_length")) {
            if (gs_scalar_i64(&s, vt, &out->embedding_length) != 0) { snprintf(out->error, sizeof(out->error), "invalid embedding_length"); goto fail; }
        } else if (strncmp(kbuf, "tokenizer.", 10) != 0 && strncmp(kbuf, "general.", 8) != 0 &&
                   str_ends_with(kbuf, (size_t)klen, ".context_length")) {
            if (gs_scalar_i64(&s, vt, &out->context_length) != 0) { snprintf(out->error, sizeof(out->error), "invalid context_length"); goto fail; }
        } else if (str_ends_with(kbuf, (size_t)klen, ".nextn_predict_layers") ||
                   str_ends_with(kbuf, (size_t)klen, ".n_layer_nextn")) {
            if (gs_scalar_i64(&s, vt, &out->n_layer_nextn) != 0) { snprintf(out->error, sizeof(out->error), "invalid n_layer_nextn"); goto fail; }
        } else if (str_ends_with(kbuf, (size_t)klen, ".attention.head_count") &&
                   !str_ends_with(kbuf, (size_t)klen, ".indexer.head_count")) {
            if (gs_read_max_i64_or_arr(&s, vt, &out->head_count, NULL, 0, NULL, &sk_st) != 0) {
                snprintf(out->error, sizeof(out->error), "%s", inspect_status_msg(sk_st));
                goto fail;
            }
        } else if (str_ends_with(kbuf, (size_t)klen, ".attention.head_count_kv")) {
            if (gs_read_max_i64_or_arr(&s, vt, &out->head_count_kv, NULL, 0, NULL, &sk_st) != 0) {
                snprintf(out->error, sizeof(out->error), "%s", inspect_status_msg(sk_st));
                goto fail;
            }
        } else if (str_ends_with(kbuf, (size_t)klen, ".attention.key_length") &&
                   !str_ends_with(kbuf, (size_t)klen, ".indexer.key_length")) {
            if (gs_read_max_i64_or_arr(&s, vt, &out->key_length, NULL, 0, NULL, &sk_st) != 0) {
                snprintf(out->error, sizeof(out->error), "%s", inspect_status_msg(sk_st));
                goto fail;
            }
        } else if (str_ends_with(kbuf, (size_t)klen, ".attention.value_length")) {
            if (gs_read_max_i64_or_arr(&s, vt, &out->value_length, NULL, 0, NULL, &sk_st) != 0) {
                snprintf(out->error, sizeof(out->error), "%s", inspect_status_msg(sk_st));
                goto fail;
            }
        } else if (str_ends_with(kbuf, (size_t)klen, ".attention.sliding_window")) {
            if (gs_read_max_i64_or_arr(&s, vt, &out->sliding_window, NULL, 0, NULL, &sk_st) != 0) {
                snprintf(out->error, sizeof(out->error), "%s", inspect_status_msg(sk_st));
                goto fail;
            }
        } else if (str_ends_with(kbuf, (size_t)klen, ".full_attention_interval")) {
            if (gs_scalar_i64(&s, vt, &full_attn_interval) != 0) { snprintf(out->error, sizeof(out->error), "invalid full_attention_interval"); goto fail; }
        } else if (str_ends_with(kbuf, (size_t)klen, ".attention.recurrent_layers") && vt == QGT_ARRAY) {
            if (gs_read_max_i64_or_arr(&s, vt, NULL, rec_arr, QWEN4_MAX_LAYERS, &rec_arr_len, &sk_st) != 0) {
                snprintf(out->error, sizeof(out->error), "%s", inspect_status_msg(sk_st));
                goto fail;
            }
            has_rec_arr = 1;
        } else if (str_ends_with(kbuf, (size_t)klen, ".ssm.conv_kernel")) {
            if (gs_scalar_i64(&s, vt, &ssm_conv_kernel) != 0) { snprintf(out->error, sizeof(out->error), "invalid ssm.conv_kernel"); goto fail; }
        } else if (str_ends_with(kbuf, (size_t)klen, ".ssm.state_size")) {
            if (gs_scalar_i64(&s, vt, &ssm_state_size) != 0) { snprintf(out->error, sizeof(out->error), "invalid ssm.state_size"); goto fail; }
        } else if (str_ends_with(kbuf, (size_t)klen, ".ssm.group_count")) {
            if (gs_scalar_i64(&s, vt, &ssm_group_count) != 0) { snprintf(out->error, sizeof(out->error), "invalid ssm.group_count"); goto fail; }
        } else if (str_ends_with(kbuf, (size_t)klen, ".ssm.time_step_rank")) {
            if (gs_scalar_i64(&s, vt, &ssm_dt_rank) != 0) { snprintf(out->error, sizeof(out->error), "invalid ssm.time_step_rank"); goto fail; }
        } else if (str_ends_with(kbuf, (size_t)klen, ".ple.layers") && vt == QGT_ARRAY) {
            int64_t ple_l = -1;
            uint64_t ple_cnt = 0;
            if (gs_read_max_i64_or_arr(&s, vt, &ple_l, NULL, 0, &ple_cnt, &sk_st) != 0) {
                snprintf(out->error, sizeof(out->error), "%s", inspect_status_msg(sk_st));
                goto fail;
            }
            if (ple_cnt > 0) out->ple_enabled = 1;
        } else {
            if (gs_skip_val(&s, vt, 0, &sk_st) != 0) {
                snprintf(out->error, sizeof(out->error), "%s", inspect_status_msg(sk_st));
                goto fail;
            }
        }
    }

    if (n_tensors_u > 0) {
        tspans = (GiTensorSpan *)calloc((size_t)n_tensors_u, sizeof(GiTensorSpan));
        if (!tspans) { snprintf(out->error, sizeof(out->error), "out of memory"); goto fail; }
    }

    int64_t type_bytes_hist[64];
    memset(type_bytes_hist, 0, sizeof(type_bytes_hist));

    for (uint64_t ti = 0; ti < n_tensors_u; ti++) {
        uint64_t nlen = 0;
        if (gs_u64(&s, &nlen) != 0) {
            snprintf(out->error, sizeof(out->error), "truncated GGUF tensor info");
            goto fail;
        }
        if (nlen == 0 || nlen > 256u ||
            gi_admit_string_span(s.cursor, (int64_t)nlen, s.file_size) != COAX_GgufInspectStatus_ok) {
            snprintf(out->error, sizeof(out->error), "invalid GGUF tensor name bounds");
            goto fail;
        }
        char tname[257];
        if (gs_read(&s, tname, (size_t)nlen) != 0) {
            snprintf(out->error, sizeof(out->error), "truncated GGUF tensor name");
            goto fail;
        }
        tname[nlen] = '\0';

        uint32_t ndims = 0, ggml_type = 0;
        if (gs_u32(&s, &ndims) != 0 || ndims < 1 || ndims > 4) {
            snprintf(out->error, sizeof(out->error), "invalid GGUF tensor ndims");
            goto fail;
        }
        coax_a4_s64 dims4 = {{ 1, 1, 1, 1 }};
        for (uint32_t d = 0; d < ndims; d++) {
            uint64_t dv = 0;
            if (gs_u64(&s, &dv) != 0 || dv == 0 || dv > (uint64_t)INT64_MAX) {
                snprintf(out->error, sizeof(out->error), "invalid GGUF tensor dimension");
                goto fail;
            }
            dims4.e[d] = (int64_t)dv;
        }
        uint64_t rel_off_u = 0;
        if (gs_u32(&s, &ggml_type) != 0 || gs_u64(&s, &rel_off_u) != 0 || rel_off_u > (uint64_t)INT64_MAX) {
            snprintf(out->error, sizeof(out->error), "truncated GGUF tensor descriptor");
            goto fail;
        }

        int64_t nb = gi_tensor_bytes((int64_t)ggml_type, (int64_t)ndims, dims4);
        if (nb <= 0) {
            snprintf(out->error, sizeof(out->error), "unsupported or misaligned GGML tensor type %u on %.160s", ggml_type, tname);
            goto fail;
        }
        tspans[ti].rel_off = (int64_t)rel_off_u;
        tspans[ti].nbytes = nb;

        if (strncmp(tname, "clip.", 5) == 0) kind_spec.has_clip_prefix = 1;
        if (str_ends_with(tname, (size_t)nlen, ".lora_a") ||
            str_ends_with(tname, (size_t)nlen, ".lora_b") ||
            strstr(tname, "lora_A") != NULL || strstr(tname, "lora_B") != NULL) {
            kind_spec.has_lora_keys = 1;
        }

        if (strncmp(tname, "per_layer_token_embd.", 21) == 0) {
            out->ple_enabled = 1;
            out->ple_mmap_bytes += nb;
        } else {
            out->gpu_resident_bytes += nb;
            if (ggml_type < 64u && ndims >= 2) {
                type_bytes_hist[ggml_type] += nb;
            }
        }
    }

    int64_t data_offset = gi_align_offset(s.cursor, alignment);
    if (data_offset < 0 || data_offset > s.file_size) {
        snprintf(out->error, sizeof(out->error), "truncated GGUF file before aligned data_offset");
        goto fail;
    }

    for (uint64_t ti = 0; ti < n_tensors_u; ti++) {
        coax_t_GgufInspectStatus est = gi_admit_tensor_extent(data_offset, tspans[ti].rel_off,
                                                              tspans[ti].nbytes, s.file_size, alignment);
        if (est != COAX_GgufInspectStatus_ok) {
            snprintf(out->error, sizeof(out->error), "%s", inspect_status_msg(est));
            goto fail;
        }
    }

    coax_t_GgufArtifactKind akind = gi_classify_kind(kind_spec);
    switch (akind) {
        case COAX_GgufArtifactKind_vision_projector: snprintf(out->kind, sizeof(out->kind), "vision_projector"); break;
        case COAX_GgufArtifactKind_lora_adapter:     snprintf(out->kind, sizeof(out->kind), "lora_adapter"); break;
        case COAX_GgufArtifactKind_embedding:        snprintf(out->kind, sizeof(out->kind), "embedding"); break;
        case COAX_GgufArtifactKind_reranker:         snprintf(out->kind, sizeof(out->kind), "reranker"); break;
        default:                                     snprintf(out->kind, sizeof(out->kind), "chat"); break;
    }

    int64_t best_ggml = -1, best_bytes = 0;
    for (int t = 0; t < 64; t++) {
        if (type_bytes_hist[t] > best_bytes) {
            best_bytes = type_bytes_hist[t];
            best_ggml = t;
        }
    }
    coax_t_GgufQuantCode qc = has_file_type ? gi_file_type_to_quant(file_type) : COAX_GgufQuantCode_unknown;
    if (qc == COAX_GgufQuantCode_unknown && best_ggml >= 0) {
        qc = gi_ggml_type_to_quant(best_ggml);
    }
    snprintf(out->quantization, sizeof(out->quantization), "%s", quant_code_str(qc));

    if (out->key_length == 0 && out->head_count > 0 && out->embedding_length > 0 &&
        (out->embedding_length % out->head_count) == 0) {
        out->key_length = out->embedding_length / out->head_count;
    }
    if (out->value_length == 0 && out->key_length > 0) {
        out->value_length = out->key_length;
    }

    int64_t trunk_blocks = out->block_count;
    if (out->n_layer_nextn > 0 && trunk_blocks > out->n_layer_nextn) {
        trunk_blocks -= out->n_layer_nextn;
        out->block_count = trunk_blocks;
    }
    if (trunk_blocks > 0 && akind != COAX_GgufArtifactKind_lora_adapter) {
        if (has_rec_arr) {
            int64_t rc = 0;
            for (int64_t l = 0; l < trunk_blocks && l < QWEN4_MAX_LAYERS && (uint64_t)l < rec_arr_len; l++) {
                if (rec_arr[l] != 0) rc++;
            }
            out->recurrent_layer_count = rc;
            out->attention_layer_count = trunk_blocks - rc;
        } else if (full_attn_interval > 1) {
            int64_t rc = 0;
            for (int64_t l = 0; l < trunk_blocks; l++) {
                if (((l + 1) % full_attn_interval) != 0) rc++;
            }
            out->recurrent_layer_count = rc;
            out->attention_layer_count = trunk_blocks - rc;
        } else if (ssm_state_size > 0 && out->head_count == 0) {
            out->recurrent_layer_count = trunk_blocks;
            out->attention_layer_count = 0;
        } else {
            out->recurrent_layer_count = 0;
            out->attention_layer_count = trunk_blocks;
        }
    }

    if (out->recurrent_layer_count > 0 && ssm_conv_kernel > 0 && ssm_state_size > 0 &&
        ssm_group_count > 0 && ssm_dt_rank > 0) {
        coax_t_GgufSsmStateSpec sspec;
        sspec.recurrent_layer_count = out->recurrent_layer_count;
        sspec.ssm_conv_kernel = ssm_conv_kernel;
        sspec.ssm_state_size = ssm_state_size;
        sspec.ssm_group_count = ssm_group_count;
        sspec.ssm_dt_rank = ssm_dt_rank;
        int64_t sb = gi_ssm_state_bytes_per_seq(sspec);
        out->ssm_state_bytes_per_seq = (sb > 0) ? sb : 0;
    }

    out->split_count = (split_count_raw > 0) ? (int)split_count_raw : 1;

    uint8_t hex64[64];
    memset(hex64, 0, sizeof(hex64));
    coax_string tpl_cs = { tpl_present ? tpl_buf : "", tpl_present ? (int64_t)tpl_len : 0 };
    coax_v_u8 hex_v = { hex64, 64 };
    coax_t_GgufTemplateInfo tinfo = gi_analyze_template(tpl_present != 0, tpl_cs, hex_v);
    out->template_present = tinfo.present ? 1 : 0;
    out->template_supports_tools = tinfo.supports_tools ? 1 : 0;
    if (tinfo.present) {
        memcpy(out->template_sha256, hex64, 64);
        out->template_sha256[64] = '\0';
    }
    switch (tinfo.thinking_mode) {
        case COAX_GgufThinkingMode_enable_thinking:
            snprintf(out->template_thinking_mode, sizeof(out->template_thinking_mode), "enable_thinking");
            break;
        case COAX_GgufThinkingMode_reasoning_effort:
            snprintf(out->template_thinking_mode, sizeof(out->template_thinking_mode), "reasoning_effort");
            break;
        case COAX_GgufThinkingMode_always:
            snprintf(out->template_thinking_mode, sizeof(out->template_thinking_mode), "always");
            break;
        default:
            snprintf(out->template_thinking_mode, sizeof(out->template_thinking_mode), "none");
            break;
    }

    out->ok = 1;
    free(tspans);
    free(tpl_buf);
    free(s.win);
#ifdef _WIN32
    CloseHandle(s.fh);
#else
    close(s.fd);
#endif
    return 0;

fail:
    out->ok = 0;
    free(tspans);
    free(tpl_buf);
    free(s.win);
#ifdef _WIN32
    if (s.fh != INVALID_HANDLE_VALUE) CloseHandle(s.fh);
#else
    if (s.fd >= 0) close(s.fd);
#endif
    return -1;
}

#else /* !QWEN4_HAS_COAX_BUNDLE */

int qwen4_gguf_inspect_file(const char *path, Qwen4GgufInspect *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (path) snprintf(out->path, sizeof(out->path), "%s", path);
    snprintf(out->error, sizeof(out->error), "built without Coax bundle");
    return -1;
}

#endif /* QWEN4_HAS_COAX_BUNDLE */

/* ============================================================================
 * Inference-Only Low-Rank LoRA Adapter Loader (GGUF v3 & Safetensors)
 * ============================================================================ */

static const Qwen4Tensor *find_base_linear_tensor(const Qwen4GGUF *g, const char *name) {
    if (!g || !name) return NULL;
    if (strcmp(name, "output.weight") == 0) return g->output.present ? &g->output : NULL;
    if (strcmp(name, "output_hc_down.weight") == 0) return g->output_hc_down.present ? &g->output_hc_down : NULL;
    if (strcmp(name, "output_hc_up.weight") == 0) return g->output_hc_up.present ? &g->output_hc_up : NULL;

    if (strncmp(name, "blk.", 4) != 0) return NULL;
    int il = -1;
    const char *rest = NULL;
    if (parse_block_index(name + 4, &il, &rest) != 0 || il < 0 || il >= g->hp.n_layer_all) return NULL;
    const Qwen4LayerTensors *L = &g->layers[il];

    const Qwen4Tensor *t = NULL;
    if      (strcmp(rest, "hc_attn_up.weight") == 0)          t = &L->hc_attn_up;
    else if (strcmp(rest, "hc_attn_down_inject.weight") == 0) t = &L->hc_attn_down_inject;
    else if (strcmp(rest, "hc_attn_down.weight") == 0)        t = &L->hc_attn_down;
    else if (strcmp(rest, "hc_attn_inject.weight") == 0)      t = &L->hc_attn_inject;
    else if (strcmp(rest, "hc_ffn_up.weight") == 0)           t = &L->hc_ffn_up;
    else if (strcmp(rest, "hc_ffn_down_inject.weight") == 0)  t = &L->hc_ffn_down_inject;
    else if (strcmp(rest, "hc_ffn_down.weight") == 0)         t = &L->hc_ffn_down;
    else if (strcmp(rest, "hc_ffn_inject.weight") == 0)       t = &L->hc_ffn_inject;
    else if (strcmp(rest, "attn_qkv_gate.weight") == 0)       t = &L->attn_qkv_gate;
    else if (strcmp(rest, "attn_qkv.weight") == 0)            t = &L->attn_qkv;
    else if (strcmp(rest, "attn_gate.weight") == 0)           t = &L->attn_gate;
    else if (strcmp(rest, "ssm_beta_alpha.weight") == 0)      t = &L->ssm_beta_alpha;
    else if (strcmp(rest, "ssm_beta.weight") == 0)            t = &L->ssm_beta;
    else if (strcmp(rest, "ssm_alpha.weight") == 0)           t = &L->ssm_alpha;
    else if (strcmp(rest, "ssm_out.weight") == 0)             t = &L->ssm_out;
    else if (strcmp(rest, "attn_q.weight") == 0)              t = &L->attn_q;
    else if (strcmp(rest, "attn_k.weight") == 0)              t = &L->attn_k;
    else if (strcmp(rest, "attn_v.weight") == 0)              t = &L->attn_v;
    else if (strcmp(rest, "attn_output.weight") == 0)         t = &L->attn_output;
    else if (strcmp(rest, "indexer.q_proj.weight") == 0)      t = &L->indexer_q_proj;
    else if (strcmp(rest, "indexer.k_proj.weight") == 0)      t = &L->indexer_k_proj;
    else if (strcmp(rest, "ple_key.weight") == 0)             t = &L->ple_key;
    else if (strcmp(rest, "ple_value.weight") == 0)           t = &L->ple_value;
    else if (strcmp(rest, "ffn_gate_inp.weight") == 0)        t = &L->ffn_gate_inp;
    else if (strcmp(rest, "ffn_gate_shexp.weight") == 0)      t = &L->ffn_gate_shexp;
    else if (strcmp(rest, "ffn_up_shexp.weight") == 0)        t = &L->ffn_up_shexp;
    else if (strcmp(rest, "ffn_down_shexp.weight") == 0)      t = &L->ffn_down_shexp;
    else if (strcmp(rest, "ffn_gate_up_exps.weight") == 0)    t = &L->ffn_gate_up_exps;
    else if (strcmp(rest, "ffn_gate_exps.weight") == 0)       t = &L->ffn_gate_exps;
    else if (strcmp(rest, "ffn_up_exps.weight") == 0)         t = &L->ffn_up_exps;
    else if (strcmp(rest, "ffn_down_exps.weight") == 0)       t = &L->ffn_down_exps;
    else if (strcmp(rest, "ffn_gate.weight") == 0)            t = &L->ffn_gate;
    else if (strcmp(rest, "ffn_up.weight") == 0)              t = &L->ffn_up;
    else if (strcmp(rest, "ffn_down.weight") == 0)            t = &L->ffn_down;
    else if (strcmp(rest, "nextn.eh_proj.weight") == 0)       t = &L->nextn.eh_proj;
    else if (strcmp(rest, "nextn.hc_head_down.weight") == 0)  t = &L->nextn.hc_head_down;
    else if (strcmp(rest, "nextn.hc_head_up.weight") == 0)    t = &L->nextn.hc_head_up;

    return (t && t->present && (t->ndims == 2 || t->ndims == 3)) ? t : NULL;
}

typedef struct {
    char           target[128];
    int            has_a;
    int            has_b;
    const uint8_t *a_ptr;
    uint32_t       a_type;
    int            a_ndims;
    int            a_n_experts;
    int            a_in_dim;
    int            a_rank;
    const uint8_t *b_ptr;
    uint32_t       b_type;
    int            b_ndims;
    int            b_n_experts;
    int            b_rank;
    int            b_out_dim;
} RawLoraEntry;

static int find_lora_entry_index(const RawLoraEntry *arr, int cnt, const char *target) {
    for (int i = 0; i < cnt; i++) {
        if (strcmp(arr[i].target, target) == 0) return i;
    }
    return -1;
}

static int find_or_add_lora_entry(RawLoraEntry **arr, int *cnt, int *cap, const char *target) {
    int existing = find_lora_entry_index(*arr, *cnt, target);
    if (existing >= 0) return existing;
    if (*cnt >= *cap) {
        int ncap = (*cap == 0) ? 32 : (*cap * 2);
        RawLoraEntry *p = (RawLoraEntry *)realloc(*arr, (size_t)ncap * sizeof(RawLoraEntry));
        if (!p) return -1;
        memset(p + *cap, 0, (size_t)(ncap - *cap) * sizeof(RawLoraEntry));
        *arr = p;
        *cap = ncap;
    }
    int idx = (*cnt)++;
    snprintf((*arr)[idx].target, sizeof((*arr)[idx].target), "%s", target);
    return idx;
}

static int resolve_split_to_fused_lora(const Qwen4GGUF *g, const char *target,
                                       char *out_fused, size_t fused_cap,
                                       char *out_partner, size_t partner_cap,
                                       int *out_slot, int *out_rows0, int *out_rows1) {
    if (!g || !target || strncmp(target, "blk.", 4) != 0) return -1;
    int il = -1;
    const char *rest = NULL;
    if (parse_block_index(target + 4, &il, &rest) != 0 || il < 0 || il >= g->hp.n_layer_all) return -1;

    const Qwen4GGUFHParams *hp = &g->hp;
    const char *fused_suf = NULL;
    const char *part_suf = NULL;
    int slot = 0, r0 = 0, r1 = 0;

    if (strcmp(rest, "hc_attn_down.weight") == 0) {
        fused_suf = "hc_attn_down_inject.weight"; part_suf = "hc_attn_inject.weight";
        slot = 0; r0 = (int)hp->hc_lowrank; r1 = (int)hp->hc_count;
    } else if (strcmp(rest, "hc_attn_inject.weight") == 0) {
        fused_suf = "hc_attn_down_inject.weight"; part_suf = "hc_attn_down.weight";
        slot = 1; r0 = (int)hp->hc_lowrank; r1 = (int)hp->hc_count;
    } else if (strcmp(rest, "hc_ffn_down.weight") == 0) {
        fused_suf = "hc_ffn_down_inject.weight"; part_suf = "hc_ffn_inject.weight";
        slot = 0; r0 = (int)hp->hc_lowrank; r1 = (int)hp->hc_count;
    } else if (strcmp(rest, "hc_ffn_inject.weight") == 0) {
        fused_suf = "hc_ffn_down_inject.weight"; part_suf = "hc_ffn_down.weight";
        slot = 1; r0 = (int)hp->hc_lowrank; r1 = (int)hp->hc_count;
    } else if (il < hp->n_layer && hp->is_recurrent[il] && strcmp(rest, "attn_qkv.weight") == 0) {
        int conv_dim = (int)(hp->ssm_inner_size + 2 * hp->ssm_group_count * hp->ssm_state_size);
        fused_suf = "attn_qkv_gate.weight"; part_suf = "attn_gate.weight";
        slot = 0; r0 = conv_dim; r1 = (int)hp->ssm_inner_size;
    } else if (il < hp->n_layer && hp->is_recurrent[il] && strcmp(rest, "attn_gate.weight") == 0) {
        int conv_dim = (int)(hp->ssm_inner_size + 2 * hp->ssm_group_count * hp->ssm_state_size);
        fused_suf = "attn_qkv_gate.weight"; part_suf = "attn_qkv.weight";
        slot = 1; r0 = conv_dim; r1 = (int)hp->ssm_inner_size;
    } else if (strcmp(rest, "ssm_beta.weight") == 0) {
        fused_suf = "ssm_beta_alpha.weight"; part_suf = "ssm_alpha.weight";
        slot = 0; r0 = (int)hp->ssm_dt_rank; r1 = (int)hp->ssm_dt_rank;
    } else if (strcmp(rest, "ssm_alpha.weight") == 0) {
        fused_suf = "ssm_beta_alpha.weight"; part_suf = "ssm_beta.weight";
        slot = 1; r0 = (int)hp->ssm_dt_rank; r1 = (int)hp->ssm_dt_rank;
    } else if (strcmp(rest, "ffn_gate_exps.weight") == 0) {
        int ff = (int)(hp->n_ff_exp_arr[il] > 0 ? hp->n_ff_exp_arr[il] : hp->n_ff_exp);
        fused_suf = "ffn_gate_up_exps.weight"; part_suf = "ffn_up_exps.weight";
        slot = 0; r0 = ff; r1 = ff;
    } else if (strcmp(rest, "ffn_up_exps.weight") == 0) {
        int ff = (int)(hp->n_ff_exp_arr[il] > 0 ? hp->n_ff_exp_arr[il] : hp->n_ff_exp);
        fused_suf = "ffn_gate_up_exps.weight"; part_suf = "ffn_gate_exps.weight";
        slot = 1; r0 = ff; r1 = ff;
    } else {
        return -1;
    }

    snprintf(out_fused, fused_cap, "blk.%d.%s", il, fused_suf);
    snprintf(out_partner, partner_cap, "blk.%d.%s", il, part_suf);
    if (!find_base_linear_tensor(g, out_fused)) return -1;
    *out_slot = slot;
    *out_rows0 = r0;
    *out_rows1 = r1;
    return 0;
}

static int is_optional_unbound_mtp_lora(const Qwen4GGUF *g, const char *target) {
    if (!g || !target || strncmp(target, "blk.", 4) != 0) return 0;
    int il = -1;
    const char *rest = NULL;
    if (parse_block_index(target + 4, &il, &rest) != 0) return 0;
    return (il == g->hp.n_layer && g->hp.n_layer_all == g->hp.n_layer) ? 1 : 0;
}

static int normalize_safetensors_lora_key(const char *key, char *out_target, size_t cap, char *out_side) {
    const char *la = strstr(key, ".lora_A");
    const char *lb = strstr(key, ".lora_B");
    char side = 0;
    size_t prefix_len = 0;
    if (la) { side = 'a'; prefix_len = (size_t)(la - key); }
    else if (lb) { side = 'b'; prefix_len = (size_t)(lb - key); }
    else if (strlen(key) > 7 && strcmp(key + strlen(key) - 7, ".lora_a") == 0) {
        side = 'a'; prefix_len = strlen(key) - 7u;
    } else if (strlen(key) > 7 && strcmp(key + strlen(key) - 7, ".lora_b") == 0) {
        side = 'b'; prefix_len = strlen(key) - 7u;
    } else {
        return -1;
    }
    *out_side = side;

    char pfx[256];
    if (prefix_len == 0 || prefix_len >= sizeof(pfx)) return -1;
    memcpy(pfx, key, prefix_len);
    pfx[prefix_len] = '\0';

    const char *p = pfx;
    if (strncmp(p, "base_model.model.", 17) == 0) p += 17;
    if (strncmp(p, "model.", 6) == 0) p += 6;
    if (strncmp(p, "language_model.", 15) == 0) p += 15;

    if (strcmp(p, "lm_head") == 0 || strcmp(p, "output") == 0 || strcmp(p, "output.weight") == 0) {
        snprintf(out_target, cap, "output.weight");
        return 0;
    }
    if (strcmp(p, "output_hc.pre_proj_down") == 0 || strcmp(p, "output_hc_down") == 0 || strcmp(p, "output_hc_down.weight") == 0) {
        snprintf(out_target, cap, "output_hc_down.weight");
        return 0;
    }
    if (strcmp(p, "output_hc.pre_proj_up") == 0 || strcmp(p, "output_hc_up") == 0 || strcmp(p, "output_hc_up.weight") == 0) {
        snprintf(out_target, cap, "output_hc_up.weight");
        return 0;
    }
    if (strncmp(p, "blk.", 4) == 0) {
        if (strlen(p) > 7 && strcmp(p + strlen(p) - 7, ".weight") == 0) snprintf(out_target, cap, "%.120s", p);
        else snprintf(out_target, cap, "%.116s.weight", p);
        return 0;
    }
    if (strncmp(p, "layers.", 7) == 0) {
        int il = -1;
        const char *rest = NULL;
        if (parse_block_index(p + 7, &il, &rest) != 0 || il < 0) return -1;
        const char *mapped = NULL;
        if      (strcmp(rest, "self_attn.q_proj") == 0)              mapped = "attn_q.weight";
        else if (strcmp(rest, "self_attn.k_proj") == 0)              mapped = "attn_k.weight";
        else if (strcmp(rest, "self_attn.v_proj") == 0)              mapped = "attn_v.weight";
        else if (strcmp(rest, "self_attn.o_proj") == 0)              mapped = "attn_output.weight";
        else if (strcmp(rest, "self_attn.indexer.q_proj") == 0)      mapped = "indexer.q_proj.weight";
        else if (strcmp(rest, "self_attn.indexer.k_proj") == 0)      mapped = "indexer.k_proj.weight";
        else if (strcmp(rest, "linear_attn.in_proj_qkvz") == 0)      mapped = "attn_qkv_gate.weight";
        else if (strcmp(rest, "linear_attn.in_proj_qkv") == 0)       mapped = "attn_qkv.weight";
        else if (strcmp(rest, "linear_attn.in_proj_z") == 0)         mapped = "attn_gate.weight";
        else if (strcmp(rest, "linear_attn.in_proj_ba") == 0)        mapped = "ssm_beta_alpha.weight";
        else if (strcmp(rest, "linear_attn.in_proj_b") == 0)         mapped = "ssm_beta.weight";
        else if (strcmp(rest, "linear_attn.in_proj_a") == 0)         mapped = "ssm_alpha.weight";
        else if (strcmp(rest, "linear_attn.out_proj") == 0)          mapped = "ssm_out.weight";
        else if (strcmp(rest, "input_hc.pre_proj_down") == 0)        mapped = "hc_attn_down.weight";
        else if (strcmp(rest, "input_hc.pre_proj_up") == 0)          mapped = "hc_attn_up.weight";
        else if (strcmp(rest, "input_hc.post_proj") == 0)            mapped = "hc_attn_inject.weight";
        else if (strcmp(rest, "post_attention_hc.pre_proj_down") == 0) mapped = "hc_ffn_down.weight";
        else if (strcmp(rest, "post_attention_hc.pre_proj_up") == 0) mapped = "hc_ffn_up.weight";
        else if (strcmp(rest, "post_attention_hc.post_proj") == 0)   mapped = "hc_ffn_inject.weight";
        else if (strcmp(rest, "ple.key_proj") == 0)                  mapped = "ple_key.weight";
        else if (strcmp(rest, "ple.value_proj") == 0)                mapped = "ple_value.weight";
        else if (strcmp(rest, "mlp.shared_expert.gate_proj") == 0)   mapped = "ffn_gate_shexp.weight";
        else if (strcmp(rest, "mlp.shared_expert.up_proj") == 0)     mapped = "ffn_up_shexp.weight";
        else if (strcmp(rest, "mlp.shared_expert.down_proj") == 0)   mapped = "ffn_down_shexp.weight";
        else if (strcmp(rest, "mlp.experts.gate_proj") == 0)         mapped = "ffn_gate_exps.weight";
        else if (strcmp(rest, "mlp.experts.up_proj") == 0)           mapped = "ffn_up_exps.weight";
        else if (strcmp(rest, "mlp.experts.down_proj") == 0)         mapped = "ffn_down_exps.weight";
        else if (strcmp(rest, "mlp.gate_proj") == 0)                 mapped = "ffn_gate.weight";
        else if (strcmp(rest, "mlp.up_proj") == 0)                   mapped = "ffn_up.weight";
        else if (strcmp(rest, "mlp.down_proj") == 0)                 mapped = "ffn_down.weight";
        if (!mapped) return -1;
        snprintf(out_target, cap, "blk.%d.%s", il, mapped);
        return 0;
    }
    return -1;
}

static const char *st_skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static const char *st_parse_str(const char *p, const char *end, char *dst, size_t cap) {
    if (p >= end || *p != '"') return NULL;
    p++;
    size_t w = 0;
    while (p < end && *p != '"') {
        char c = *p++;
        if (c == '\\') {
            if (p >= end) return NULL;
            c = *p++;
        }
        if (w + 1u < cap) dst[w++] = c;
    }
    if (p >= end || *p != '"') return NULL;
    if (cap > 0) dst[w] = '\0';
    return p + 1;
}

static const char *st_skip_json_val(const char *p, const char *end, int depth) {
    if (depth > 32) return NULL;
    p = st_skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') {
        char dummy[4];
        return st_parse_str(p, end, dummy, sizeof(dummy));
    }
    if (*p == '{' || *p == '[') {
        char close_c = (*p == '{') ? '}' : ']';
        p++;
        for (;;) {
            p = st_skip_ws(p, end);
            if (p >= end) return NULL;
            if (*p == close_c) return p + 1;
            if (close_c == '}') {
                char dummy[4];
                p = st_parse_str(p, end, dummy, sizeof(dummy));
                if (!p) return NULL;
                p = st_skip_ws(p, end);
                if (p >= end || *p != ':') return NULL;
                p++;
            }
            p = st_skip_json_val(p, end, depth + 1);
            if (!p) return NULL;
            p = st_skip_ws(p, end);
            if (p < end && *p == ',') p++;
        }
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' &&
           *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') p++;
    return p;
}

static int parse_safetensors_lora(const uint8_t *map, size_t file_size,
                                  RawLoraEntry **entries, int *n_entries, int *cap_entries,
                                  char *err, size_t err_bytes) {
    if (file_size < 16) {
        set_err(err, err_bytes, "truncated Safetensors header");
        return -1;
    }
    uint64_t hdr_len = (uint64_t)rd_le32(map) | ((uint64_t)rd_le32(map + 4) << 32);
    if (hdr_len < 2 || hdr_len > (16ULL << 20) || 8ULL + hdr_len > (uint64_t)file_size) {
        set_err(err, err_bytes, "invalid Safetensors header length");
        return -1;
    }
    const char *p = (const char *)(map + 8);
    const char *end = p + (size_t)hdr_len;
    const uint8_t *data_base = map + 8 + (size_t)hdr_len;
    const size_t data_avail = file_size - (8u + (size_t)hdr_len);

    p = st_skip_ws(p, end);
    if (p >= end || *p != '{') {
        set_err(err, err_bytes, "Safetensors header is not a JSON object");
        return -1;
    }
    p++;
    for (;;) {
        p = st_skip_ws(p, end);
        if (p >= end) { set_err(err, err_bytes, "unterminated Safetensors header"); return -1; }
        if (*p == '}') break;
        char tkey[256];
        p = st_parse_str(p, end, tkey, sizeof(tkey));
        if (!p) { set_err(err, err_bytes, "malformed key in Safetensors header"); return -1; }
        p = st_skip_ws(p, end);
        if (p >= end || *p != ':') { set_err(err, err_bytes, "expected ':' in Safetensors header"); return -1; }
        p = st_skip_ws(p + 1, end);

        if (strcmp(tkey, "__metadata__") == 0) {
            p = st_skip_json_val(p, end, 1);
            if (!p) { set_err(err, err_bytes, "invalid __metadata__ in Safetensors header"); return -1; }
        } else {
            if (p >= end || *p != '{') { set_err(err, err_bytes, "expected tensor object for %s", tkey); return -1; }
            p++;
            char dtype_s[16] = {0};
            int64_t shape[4] = {0};
            int nd = 0;
            uint64_t off0 = 0, off1 = 0;
            int has_offs = 0;
            for (;;) {
                p = st_skip_ws(p, end);
                if (p >= end) { set_err(err, err_bytes, "truncated tensor object"); return -1; }
                if (*p == '}') { p++; break; }
                char fk[32];
                p = st_parse_str(p, end, fk, sizeof(fk));
                if (!p) { set_err(err, err_bytes, "bad field in tensor object"); return -1; }
                p = st_skip_ws(p, end);
                if (p >= end || *p != ':') { set_err(err, err_bytes, "expected ':'"); return -1; }
                p = st_skip_ws(p + 1, end);
                if (strcmp(fk, "dtype") == 0) {
                    p = st_parse_str(p, end, dtype_s, sizeof(dtype_s));
                    if (!p) { set_err(err, err_bytes, "bad dtype string"); return -1; }
                } else if (strcmp(fk, "shape") == 0 && p < end && *p == '[') {
                    p++;
                    while (p < end) {
                        p = st_skip_ws(p, end);
                        if (p < end && *p == ']') { p++; break; }
                        char *ep = NULL;
                        long long v = strtoll(p, &ep, 10);
                        if (ep == p || v <= 0 || nd >= 4) { set_err(err, err_bytes, "bad shape in %s", tkey); return -1; }
                        shape[nd++] = (int64_t)v;
                        p = st_skip_ws(ep, end);
                        if (p < end && *p == ',') p++;
                    }
                } else if (strcmp(fk, "data_offsets") == 0 && p < end && *p == '[') {
                    char *ep1 = NULL, *ep2 = NULL;
                    off0 = strtoull(p + 1, &ep1, 10);
                    ep1 = (char *)st_skip_ws(ep1, end);
                    if (!ep1 || ep1 >= end || *ep1 != ',') { set_err(err, err_bytes, "bad data_offsets"); return -1; }
                    off1 = strtoull(ep1 + 1, &ep2, 10);
                    ep2 = (char *)st_skip_ws(ep2, end);
                    if (!ep2 || ep2 >= end || *ep2 != ']') { set_err(err, err_bytes, "bad data_offsets end"); return -1; }
                    p = ep2 + 1;
                    has_offs = 1;
                } else {
                    p = st_skip_json_val(p, end, 2);
                    if (!p) return -1;
                }
                p = st_skip_ws(p, end);
                if (p < end && *p == ',') p++;
            }

            uint32_t gtype = UINT32_MAX;
            uint64_t elem_b = 0;
            if      (strcmp(dtype_s, "F32") == 0)  { gtype = QWEN4_GGML_F32;  elem_b = 4; }
            else if (strcmp(dtype_s, "F16") == 0)  { gtype = QWEN4_GGML_F16;  elem_b = 2; }
            else if (strcmp(dtype_s, "BF16") == 0) { gtype = QWEN4_GGML_BF16; elem_b = 2; }
            else {
                set_err(err, err_bytes, "unsupported Safetensors LoRA dtype '%s' on %s", dtype_s, tkey);
                return -1;
            }
            uint64_t expected_elems = (nd == 3)
                ? ((uint64_t)shape[0] * (uint64_t)shape[1] * (uint64_t)shape[2])
                : ((uint64_t)shape[0] * (uint64_t)shape[1]);
            if ((nd != 2 && nd != 3) || !has_offs || off1 < off0 || off1 > (uint64_t)data_avail ||
                expected_elems * elem_b != (off1 - off0)) {
                set_err(err, err_bytes, "invalid Safetensors 2D/3D shape or byte extent on %s", tkey);
                return -1;
            }

            char target[128] = {0}, side = 0;
            if (normalize_safetensors_lora_key(tkey, target, sizeof(target), &side) != 0) {
                set_err(err, err_bytes, "unrecognized Safetensors LoRA target key '%s'", tkey);
                return -1;
            }
            int idx = find_or_add_lora_entry(entries, n_entries, cap_entries, target);
            if (idx < 0) { set_err(err, err_bytes, "out of memory"); return -1; }
            if (side == 'a') {
                (*entries)[idx].has_a = 1;
                (*entries)[idx].a_ptr = data_base + (size_t)off0;
                (*entries)[idx].a_type = gtype;
                (*entries)[idx].a_ndims = nd;
                (*entries)[idx].a_n_experts = (nd == 3) ? (int)shape[0] : 1;
                (*entries)[idx].a_rank = (int)shape[nd == 3 ? 1 : 0];
                (*entries)[idx].a_in_dim = (int)shape[nd == 3 ? 2 : 1];
            } else {
                (*entries)[idx].has_b = 1;
                (*entries)[idx].b_ptr = data_base + (size_t)off0;
                (*entries)[idx].b_type = gtype;
                (*entries)[idx].b_ndims = nd;
                (*entries)[idx].b_n_experts = (nd == 3) ? (int)shape[0] : 1;
                (*entries)[idx].b_out_dim = (int)shape[nd == 3 ? 1 : 0];
                (*entries)[idx].b_rank = (int)shape[nd == 3 ? 2 : 1];
            }
        }
        p = st_skip_ws(p, end);
        if (p < end && *p == ',') p++;
    }
    return 0;
}

static int parse_gguf_lora(const uint8_t *map, size_t file_size,
                           float *out_alpha, float *out_alpha_exp,
                           RawLoraEntry **entries, int *n_entries, int *cap_entries,
                           char *err, size_t err_bytes) {
    GgufReader r = { map, map + file_size };
    uint32_t magic = 0, ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (gr_u32(&r, &magic) || magic != QWEN4_GGUF_MAGIC || gr_u32(&r, &ver) || ver != 3u ||
        gr_u64(&r, &n_tensors) || gr_u64(&r, &n_kv) || n_tensors == 0 || n_tensors > 16384u || n_kv > 65536u) {
        set_err(err, err_bytes, "invalid GGUF v3 LoRA header");
        return -1;
    }
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; i++) {
        const char *k = NULL;
        uint64_t kl = 0;
        uint32_t vt = 0;
        if (gr_str_view(&r, &k, &kl) || gr_u32(&r, &vt)) {
            set_err(err, err_bytes, "truncated GGUF LoRA KV header");
            return -1;
        }
        if (key_eq(k, kl, "general.alignment")) {
            if (gr_scalar_u64(&r, vt, &alignment) || alignment == 0 || (alignment & (alignment - 1u)) != 0) {
                set_err(err, err_bytes, "bad GGUF LoRA alignment");
                return -1;
            }
        } else if (key_eq(k, kl, "adapter.lora.alpha") || key_eq(k, kl, "adapter.lora_alpha")) {
            if (gr_scalar_f32(&r, vt, out_alpha)) {
                set_err(err, err_bytes, "invalid adapter.lora.alpha");
                return -1;
            }
        } else if (key_eq(k, kl, "psionic.lora.alpha_exp")) {
            if (gr_scalar_f32(&r, vt, out_alpha_exp)) {
                set_err(err, err_bytes, "invalid psionic.lora.alpha_exp");
                return -1;
            }
        } else {
            if (gr_skip_val(&r, vt)) {
                set_err(err, err_bytes, "corrupt KV entry in GGUF LoRA");
                return -1;
            }
        }
    }

    typedef struct {
        char     name[160];
        uint32_t ndims;
        uint64_t dims[4];
        uint32_t type;
        uint64_t rel_off;
    } TmpDesc;

    TmpDesc *descs = (TmpDesc *)calloc((size_t)n_tensors, sizeof(TmpDesc));
    if (!descs) { set_err(err, err_bytes, "out of memory"); return -1; }

    for (uint64_t i = 0; i < n_tensors; i++) {
        const char *nm = NULL;
        uint64_t nl = 0;
        if (gr_str_view(&r, &nm, &nl) || nl == 0 || nl >= sizeof(descs[i].name) ||
            gr_u32(&r, &descs[i].ndims) || (descs[i].ndims != 2 && descs[i].ndims != 3)) {
            free(descs);
            set_err(err, err_bytes, "LoRA tensor must have valid name and 2D/3D shape");
            return -1;
        }
        memcpy(descs[i].name, nm, (size_t)nl);
        descs[i].name[nl] = '\0';
        for (uint32_t d = 0; d < descs[i].ndims; d++) {
            if (gr_u64(&r, &descs[i].dims[d]) || descs[i].dims[d] == 0 || descs[i].dims[d] > (1ULL << 24)) {
                set_err(err, err_bytes, "invalid LoRA tensor dimension on %s", descs[i].name);
                free(descs);
                return -1;
            }
        }
        if (gr_u32(&r, &descs[i].type) || gr_u64(&r, &descs[i].rel_off)) {
            free(descs);
            set_err(err, err_bytes, "truncated LoRA tensor descriptor");
            return -1;
        }
    }

    size_t hdr_bytes = (size_t)(r.p - map);
    size_t data_off = (hdr_bytes + (size_t)alignment - 1u) & ~((size_t)alignment - 1u);
    if (data_off > file_size) {
        free(descs);
        set_err(err, err_bytes, "truncated GGUF LoRA before tensor payload");
        return -1;
    }

    for (uint64_t i = 0; i < n_tensors; i++) {
        uint64_t d4[4] = {
            descs[i].dims[0],
            descs[i].dims[1],
            (descs[i].ndims >= 3) ? descs[i].dims[2] : 1ULL,
            1ULL
        };
        uint64_t nb = qwen4_type_tensor_bytes(descs[i].type, descs[i].ndims, d4);
        if (nb == 0 || descs[i].rel_off > (uint64_t)(file_size - data_off) ||
            nb > (uint64_t)(file_size - data_off) - descs[i].rel_off) {
            set_err(err, err_bytes, "LoRA tensor %s out of file bounds or unsupported dtype %u",
                    descs[i].name, descs[i].type);
            free(descs);
            return -1;
        }
        size_t sl = strlen(descs[i].name);
        int is_a = (sl > 7 && strcmp(descs[i].name + sl - 7, ".lora_a") == 0);
        int is_b = (sl > 7 && strcmp(descs[i].name + sl - 7, ".lora_b") == 0);
        if (!is_a && !is_b) {
            set_err(err, err_bytes, "unexpected non-LoRA tensor '%s' in adapter", descs[i].name);
            free(descs);
            return -1;
        }
        char target[128];
        if (sl - 7 >= sizeof(target)) { free(descs); set_err(err, err_bytes, "LoRA target name too long"); return -1; }
        memcpy(target, descs[i].name, sl - 7);
        target[sl - 7] = '\0';

        int idx = find_or_add_lora_entry(entries, n_entries, cap_entries, target);
        if (idx < 0) { free(descs); set_err(err, err_bytes, "out of memory"); return -1; }
        const uint8_t *ptr = map + data_off + (size_t)descs[i].rel_off;
        int n_exp = (descs[i].ndims == 3) ? (int)descs[i].dims[2] : 1;
        if (is_a) {
            (*entries)[idx].has_a = 1;
            (*entries)[idx].a_ptr = ptr;
            (*entries)[idx].a_type = descs[i].type;
            (*entries)[idx].a_ndims = (int)descs[i].ndims;
            (*entries)[idx].a_n_experts = n_exp;
            (*entries)[idx].a_in_dim = (int)descs[i].dims[0];
            (*entries)[idx].a_rank = (int)descs[i].dims[1];
        } else {
            (*entries)[idx].has_b = 1;
            (*entries)[idx].b_ptr = ptr;
            (*entries)[idx].b_type = descs[i].type;
            (*entries)[idx].b_ndims = (int)descs[i].ndims;
            (*entries)[idx].b_n_experts = n_exp;
            (*entries)[idx].b_rank = (int)descs[i].dims[0];
            (*entries)[idx].b_out_dim = (int)descs[i].dims[1];
        }
    }
    free(descs);
    return 0;
}

void qwen4_lora_free(Qwen4LoraAdapter *a) {
    if (!a) return;
    if (a->pairs) {
        for (int i = 0; i < a->n_pairs; i++) {
            free(a->pairs[i].a_pad);
            free(a->pairs[i].b_pad);
        }
        free(a->pairs);
    }
    memset(a, 0, sizeof(*a));
}

static int validate_raw_lora_entry(const RawLoraEntry *e, char *err, size_t err_bytes) {
    if (!e->has_a || !e->has_b) {
        set_err(err, err_bytes, "incomplete LoRA pair for '%s' (missing %s)",
                e->target, !e->has_a ? "lora_a" : "lora_b");
        return -1;
    }
    if (e->a_ndims != e->b_ndims || (e->a_ndims != 2 && e->a_ndims != 3) ||
        e->a_n_experts != e->b_n_experts || e->a_n_experts < 1) {
        set_err(err, err_bytes, "LoRA ndims/expert mismatch on '%s'", e->target);
        return -1;
    }
    if (e->a_rank != e->b_rank || e->a_rank < 1 || e->a_rank > 1024) {
        set_err(err, err_bytes, "LoRA rank mismatch or out-of-range on '%s' (a_rank=%d, b_rank=%d)",
                e->target, e->a_rank, e->b_rank);
        return -1;
    }
    return 0;
}

static int dequant_lora_slice_into_padded(const RawLoraEntry *e,
                                          float user_scale,
                                          float alpha_val,
                                          int exp_in,
                                          int n_exp,
                                          int r_pad,
                                          int rank_off,
                                          int out_off,
                                          int total_out,
                                          float *a_pad,
                                          float *b_pad,
                                          float **io_row_tmp,
                                          size_t *io_row_tmp_cap,
                                          char *err,
                                          size_t err_bytes) {
    const int r = e->a_rank;
    const int part_out = e->b_out_dim;
    uint64_t a_row_bytes = qwen4_type_row_bytes(e->a_type, (uint64_t)exp_in);
    uint64_t b_row_bytes = qwen4_type_row_bytes(e->b_type, (uint64_t)r);
    if (a_row_bytes == 0 || b_row_bytes == 0) {
        set_err(err, err_bytes, "unsupported LoRA quantization row layout on '%s'", e->target);
        return -1;
    }
    if ((size_t)r > *io_row_tmp_cap) {
        float *np = (float *)realloc(*io_row_tmp, (size_t)r * sizeof(float));
        if (!np) { set_err(err, err_bytes, "out of memory"); return -1; }
        *io_row_tmp = np;
        *io_row_tmp_cap = (size_t)r;
    }
    float *row_tmp = *io_row_tmp;
    float eff_scale = user_scale * ((alpha_val > 0.0f) ? (alpha_val / (float)r) : 1.0f);

    for (int ex = 0; ex < n_exp; ex++) {
        float *a_ex = a_pad + (size_t)ex * (size_t)r_pad * (size_t)exp_in;
        float *b_ex = b_pad + (size_t)ex * (size_t)total_out * (size_t)r_pad;
        for (int ri = 0; ri < r; ri++) {
            float *arow = a_ex + (size_t)(rank_off + ri) * (size_t)exp_in;
            uint64_t src_row = (uint64_t)ex * (uint64_t)r + (uint64_t)ri;
            if (qwen4_dequant_row_f32(e->a_type, e->a_ptr + src_row * a_row_bytes, arow, exp_in) != 0) {
                set_err(err, err_bytes, "failed to dequantize LoRA A row on '%s'", e->target);
                return -1;
            }
            for (int c = 0; c < exp_in; c++) {
                if (!isfinite(arow[c])) {
                    set_err(err, err_bytes, "non-finite weight in LoRA A on '%s'", e->target);
                    return -1;
                }
            }
        }
        for (int oi = 0; oi < part_out; oi++) {
            uint64_t src_row = (uint64_t)ex * (uint64_t)part_out + (uint64_t)oi;
            if (qwen4_dequant_row_f32(e->b_type, e->b_ptr + src_row * b_row_bytes, row_tmp, r) != 0) {
                set_err(err, err_bytes, "failed to dequantize LoRA B row on '%s'", e->target);
                return -1;
            }
            float *brow = b_ex + (size_t)(out_off + oi) * (size_t)r_pad + (size_t)rank_off;
            for (int ri = 0; ri < r; ri++) {
                float v = row_tmp[ri] * eff_scale;
                if (!isfinite(v)) {
                    set_err(err, err_bytes, "non-finite weight in LoRA B on '%s'", e->target);
                    return -1;
                }
                brow[ri] = v;
            }
        }
    }
    return 0;
}

int qwen4_lora_load_file(const char *path,
                         float user_scale,
                         const Qwen4GGUF *base_gguf,
                         Qwen4LoraAdapter *out,
                         char *err,
                         size_t err_bytes) {
    if (err && err_bytes > 0) err[0] = '\0';
    if (!out || !base_gguf || !path || !path[0]) {
        set_err(err, err_bytes, "invalid arguments to qwen4_lora_load_file");
        return -1;
    }
    memset(out, 0, sizeof(*out));
    if (!isfinite(user_scale)) {
        set_err(err, err_bytes, "LoRA scale must be finite");
        return -1;
    }
    snprintf(out->path, sizeof(out->path), "%s", path);
    out->user_scale = user_scale;

    uint8_t *map = NULL;
    size_t file_size = 0, map_size = 0;
    if (qwen4_map_file(path, &map, &file_size, &map_size, err, err_bytes) != 0) {
        return -1;
    }
    if (file_size < 16) {
        qwen4_unmap_file(map, map_size);
        set_err(err, err_bytes, "LoRA adapter file is too small (%zu bytes)", file_size);
        return -1;
    }

    RawLoraEntry *entries = NULL;
    int n_entries = 0, cap_entries = 0;
    float alpha = 0.0f, alpha_exp = 0.0f;
    int prc = 0;

    if (rd_le32(map) == QWEN4_GGUF_MAGIC) {
        prc = parse_gguf_lora(map, file_size, &alpha, &alpha_exp, &entries, &n_entries, &cap_entries, err, err_bytes);
    } else {
        prc = parse_safetensors_lora(map, file_size, &entries, &n_entries, &cap_entries, err, err_bytes);
    }
    if (prc != 0 || n_entries == 0) {
        if (prc == 0) set_err(err, err_bytes, "LoRA adapter contains zero tensor pairs");
        free(entries);
        qwen4_unmap_file(map, map_size);
        return -1;
    }

    out->alpha = alpha;
    out->alpha_exp = (alpha_exp > 0.0f) ? alpha_exp : alpha;
    out->pairs = (Qwen4LoraPair *)calloc((size_t)n_entries, sizeof(Qwen4LoraPair));
    uint8_t *consumed = (uint8_t *)calloc((size_t)n_entries, sizeof(uint8_t));
    if (!out->pairs || !consumed) {
        free(consumed);
        free(entries);
        qwen4_unmap_file(map, map_size);
        set_err(err, err_bytes, "out of memory allocating LoRA pairs");
        return -1;
    }

    float *row_tmp = NULL;
    size_t row_tmp_cap = 0;
    int out_idx = 0;

    for (int i = 0; i < n_entries; i++) {
        if (consumed[i]) continue;
        const RawLoraEntry *e = &entries[i];
        if (validate_raw_lora_entry(e, err, err_bytes) != 0) goto fail;

        if (is_optional_unbound_mtp_lora(base_gguf, e->target)) {
            consumed[i] = 1;
            out->skipped_mtp_pairs++;
            continue;
        }

        const Qwen4Tensor *base_t = find_base_linear_tensor(base_gguf, e->target);
        if (base_t) {
            consumed[i] = 1;
            int exp_in = (int)base_t->dims[0];
            int exp_out = (int)base_t->dims[1];
            int exp_ne = (base_t->ndims == 3) ? (int)base_t->dims[2] : 1;
            if ((int)base_t->ndims != e->a_ndims || e->a_in_dim != exp_in ||
                e->b_out_dim != exp_out || e->a_n_experts != exp_ne) {
                set_err(err, err_bytes, "LoRA dimension mismatch on '%s': adapter [%d -> %d x %d] vs model [%d -> %d x %d]",
                        e->target, e->a_in_dim, e->b_out_dim, e->a_n_experts, exp_in, exp_out, exp_ne);
                goto fail;
            }

            int r = e->a_rank;
            int r_pad = (e->a_ndims == 3) ? (((r + 7) / 8) * 8) : (((r + 31) / 32) * 32);
            Qwen4LoraPair *dst = &out->pairs[out_idx++];
            snprintf(dst->target_name, sizeof(dst->target_name), "%s", e->target);
            dst->ndims = e->a_ndims;
            dst->n_experts = exp_ne;
            dst->in_dim = exp_in;
            dst->out_dim = exp_out;
            dst->rank = r;
            dst->rank_pad = r_pad;
            if (r_pad > out->max_rank_pad) out->max_rank_pad = r_pad;

            size_t a_elems = (size_t)exp_ne * (size_t)r_pad * (size_t)exp_in;
            size_t b_elems = (size_t)exp_ne * (size_t)exp_out * (size_t)r_pad;
            dst->a_pad = (float *)calloc(a_elems, sizeof(float));
            dst->b_pad = (float *)calloc(b_elems, sizeof(float));
            if (!dst->a_pad || !dst->b_pad) {
                set_err(err, err_bytes, "out of memory allocating padded LoRA matrices");
                goto fail;
            }

            float pair_alpha = (e->a_ndims == 3) ? out->alpha_exp : out->alpha;
            if (dequant_lora_slice_into_padded(e, user_scale, pair_alpha, exp_in, exp_ne, r_pad,
                                               0, 0, exp_out, dst->a_pad, dst->b_pad,
                                               &row_tmp, &row_tmp_cap, err, err_bytes) != 0) {
                goto fail;
            }
            out->total_gpu_bytes += (uint64_t)(a_elems + b_elems) * sizeof(float);
            continue;
        }

        /* Lossless block-diagonal fusion for split LoRA targets onto fused base GGUF tensors */
        char fused_name[128] = {0}, partner_name[128] = {0};
        int slot = 0, rows0 = 0, rows1 = 0;
        if (resolve_split_to_fused_lora(base_gguf, e->target, fused_name, sizeof(fused_name),
                                        partner_name, sizeof(partner_name), &slot, &rows0, &rows1) == 0) {
            const Qwen4Tensor *fused_t = find_base_linear_tensor(base_gguf, fused_name);
            int partner_idx = find_lora_entry_index(entries, n_entries, partner_name);
            const RawLoraEntry *e_part = (partner_idx >= 0 && !consumed[partner_idx]) ? &entries[partner_idx] : NULL;
            if (e_part && validate_raw_lora_entry(e_part, err, err_bytes) != 0) goto fail;

            consumed[i] = 1;
            if (e_part) consumed[partner_idx] = 1;

            const RawLoraEntry *e0 = (slot == 0) ? e : e_part;
            const RawLoraEntry *e1 = (slot == 0) ? e_part : e;
            int exp_in = (int)fused_t->dims[0];
            int exp_out = (int)fused_t->dims[1];
            int exp_ne = (fused_t->ndims == 3) ? (int)fused_t->dims[2] : 1;

            if (rows0 + rows1 != exp_out) {
                set_err(err, err_bytes, "fused LoRA target '%s' row split (%d + %d) != %d",
                        fused_name, rows0, rows1, exp_out);
                goto fail;
            }
            if (e0 && (e0->a_ndims != (int)fused_t->ndims || e0->a_in_dim != exp_in ||
                       e0->b_out_dim != rows0 || e0->a_n_experts != exp_ne)) {
                set_err(err, err_bytes, "LoRA split-0 '%s' mismatch vs fused '%s'", e0->target, fused_name);
                goto fail;
            }
            if (e1 && (e1->a_ndims != (int)fused_t->ndims || e1->a_in_dim != exp_in ||
                       e1->b_out_dim != rows1 || e1->a_n_experts != exp_ne)) {
                set_err(err, err_bytes, "LoRA split-1 '%s' mismatch vs fused '%s'", e1->target, fused_name);
                goto fail;
            }

            int r0 = e0 ? e0->a_rank : 0;
            int r1 = e1 ? e1->a_rank : 0;
            int r_tot = r0 + r1;
            if (r_tot < 1 || r_tot > 2048) {
                set_err(err, err_bytes, "fused LoRA rank %d out of range on '%s'", r_tot, fused_name);
                goto fail;
            }
            int r_pad = ((int)fused_t->ndims == 3) ? (((r_tot + 7) / 8) * 8) : (((r_tot + 31) / 32) * 32);
            Qwen4LoraPair *dst = &out->pairs[out_idx++];
            snprintf(dst->target_name, sizeof(dst->target_name), "%s", fused_name);
            dst->ndims = (int)fused_t->ndims;
            dst->n_experts = exp_ne;
            dst->in_dim = exp_in;
            dst->out_dim = exp_out;
            dst->rank = r_tot;
            dst->rank_pad = r_pad;
            if (r_pad > out->max_rank_pad) out->max_rank_pad = r_pad;

            size_t a_elems = (size_t)exp_ne * (size_t)r_pad * (size_t)exp_in;
            size_t b_elems = (size_t)exp_ne * (size_t)exp_out * (size_t)r_pad;
            dst->a_pad = (float *)calloc(a_elems, sizeof(float));
            dst->b_pad = (float *)calloc(b_elems, sizeof(float));
            if (!dst->a_pad || !dst->b_pad) {
                set_err(err, err_bytes, "out of memory allocating fused LoRA matrices");
                goto fail;
            }

            float pair_alpha = (dst->ndims == 3) ? out->alpha_exp : out->alpha;
            if (e0 && dequant_lora_slice_into_padded(e0, user_scale, pair_alpha, exp_in, exp_ne, r_pad,
                                                     0, 0, exp_out, dst->a_pad, dst->b_pad,
                                                     &row_tmp, &row_tmp_cap, err, err_bytes) != 0) {
                goto fail;
            }
            if (e1 && dequant_lora_slice_into_padded(e1, user_scale, pair_alpha, exp_in, exp_ne, r_pad,
                                                     r0, rows0, exp_out, dst->a_pad, dst->b_pad,
                                                     &row_tmp, &row_tmp_cap, err, err_bytes) != 0) {
                goto fail;
            }
            out->total_gpu_bytes += (uint64_t)(a_elems + b_elems) * sizeof(float);
            continue;
        }

        set_err(err, err_bytes, "LoRA target '%s' [in=%d, out=%d] does not exist in loaded %s trunk",
                e->target, e->a_in_dim, e->b_out_dim, base_gguf->hp.name[0] ? base_gguf->hp.name : "qwen4exp");
        goto fail;
    }

    out->n_pairs = out_idx;
    if (out->n_pairs == 0) {
        set_err(err, err_bytes, "LoRA adapter matched zero active tensors in loaded %s trunk",
                base_gguf->hp.name[0] ? base_gguf->hp.name : "qwen4exp");
        goto fail;
    }

    free(consumed);
    free(row_tmp);
    free(entries);
    qwen4_unmap_file(map, map_size);
    return 0;

fail:
    free(consumed);
    free(row_tmp);
    free(entries);
    qwen4_unmap_file(map, map_size);
    qwen4_lora_free(out);
    return -1;
}
