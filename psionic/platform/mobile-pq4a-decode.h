// Firm reason: 5 (POSIX mmap/madvise/open/fstat C11 platform layer for compact offline PQ4A/IQ4_NL/GGUF edge decoders with CPU-lazy-mmap PLE; #15081).
#ifndef PSIONIC_PLATFORM_MOBILE_PQ4A_DECODE_H
#define PSIONIC_PLATFORM_MOBILE_PQ4A_DECODE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mpd_pack_info {
  bool valid;
  int32_t container_kind; // 1 = GGUF v3, 2 = PMW1 v1
  int32_t quant_format;   // 1 = PQ4A, 2 = IQ4_NL, 3 = Q8_0, 4 = F16/BF16/other
  int64_t file_bytes;
  int64_t trunk_gpu_bytes;
  int64_t ple_mmap_bytes;
  int64_t parameter_count;
  int64_t tensor_count;
  int32_t n_layers;
  int32_t n_embd;
  int32_t n_head_kv;
  char arch[32];
} mpd_pack_info_t;

typedef struct mpd_decoder mpd_decoder_t;

typedef struct mpd_decoder_stats {
  bool loaded;
  int32_t container_kind;
  int32_t quant_format;
  int64_t pack_bytes;
  int64_t dirty_gpu_bytes;
  int64_t wired_gpu_ple_bytes;
  int64_t cpu_lazy_ple_mmap_bytes;
  int64_t safe_budget_bytes;
  int32_t max_safe_ctx_tokens;
  int64_t bg_fg_cycles;
  int64_t gpu_kill_count;
  int64_t last_drain_ms;
  int64_t max_drain_ms;
  int64_t parameter_count;
  char arch[32];
} mpd_decoder_stats_t;

// Computes lowercase 64-hex SHA-256 of `file_path` via bounded 4 KiB streaming reads.
bool mpd_sha256_file_hex(const char *file_path, char out_hex65[65], int64_t *out_bytes);

// Inspects GGUF v3 or PMW1 v1 header/KV metadata via read-only mmap without dirtying heap.
bool mpd_inspect_pack(
    const char *pack_path,
    int64_t explicit_ple_bytes,
    mpd_pack_info_t *out_info
);

// Opens a compact offline decoder after #authority admission (wired_gpu_ple_bytes == 0).
mpd_decoder_t *mpd_open_decoder(
    const char *pack_path,
    const char *optional_ple_path,
    int64_t explicit_ple_bytes,
    int64_t dirty_gpu_bytes,
    int64_t safe_budget_bytes,
    int32_t max_safe_ctx_tokens
);

void mpd_close_decoder(mpd_decoder_t *dec);

void mpd_get_stats(const mpd_decoder_t *dec, mpd_decoder_stats_t *out_stats);

// Drains active work and advises clean OS page reclamation within <= 150 ms on willResignActive.
bool mpd_drain_background(mpd_decoder_t *dec, int64_t *out_drain_ms);

bool mpd_resume_foreground(mpd_decoder_t *dec);

// Executes deterministic offline diff-review summarization over mmap'd trunk + CPU-lazy-mmap PLE.
size_t mpd_summarize_diff(
    mpd_decoder_t *dec,
    const char *diff_utf8,
    size_t diff_len,
    char *out_buf,
    size_t out_cap,
    int64_t *out_ple_rows_gathered
);

#ifdef __cplusplus
}
#endif

#endif
