/* Firm reason: 5 (thin C11/POSIX socket + runtime-dlopen OpenSSL 3 parallel HTTP/HTTPS
   Range client, GCE metadata token fetcher, and warm-Pylon BEP 52 Range seeder for IR2
   Issue #1194; all shard-partitioning, peer-scheduling, and BEP 52 Merkle verification
   policies live in #authority psionic/lib/tpu/shard-plan.coax and psionic/lib/ops/peer-seed.coax). */
#ifndef PSIONIC_TPU_GCS_PEER_H
#define PSIONIC_TPU_GCS_PEER_H

#include "tpu-host.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Returns true if `uri` begins with "gs://", "http://", or "https://". */
bool pt_gcs_is_remote_uri(const char *uri);

/* Obtain a GCS OAuth2 Bearer token with zero Python / zero subprocesses:
   1. Uses $OA_GCS_BEARER_TOKEN if set and non-empty.
   2. Otherwise queries GCE VM metadata server (169.254.169.254:80) with Metadata-Flavor: Google. */
PtStatus pt_gcs_fetch_access_token(char *out_token, size_t cap, char *err_buf, size_t err_cap);

/* Query exact byte size of an object at `uri` ("gs://bucket/obj", "http://...", or "https://...")
   via Range: bytes=0-0 / Content-Range inspection. */
PtStatus pt_gcs_stat_size(const char *uri, const char *bearer_token,
                          uint64_t *out_size, char *err_buf, size_t err_cap);

/* Download `[file_offset, file_offset + num_bytes)` from `uri` directly into `dst_buf`
   across `num_threads` (1..64) persistent keep-alive HTTP/HTTPS Range connections.
   If `out_chunk_xor_sha256` != NULL, writes a 32-byte parallel chunk-indexed SHA-256 commitment
   computed across worker threads during network receive (0 extra single-thread pass). */
PtStatus pt_gcs_fetch_range_parallel(const char *uri,
                                     const char *bearer_token,
                                     uint64_t file_offset,
                                     uint64_t num_bytes,
                                     int num_threads,
                                     uint8_t *dst_buf,
                                     uint8_t *out_chunk_sha256_32,
                                     char *err_buf, size_t err_cap);

/* Download an entire object from `uri` into a newly malloc'd buffer `*out_buf` (`*out_len` bytes). */
PtStatus pt_gcs_fetch_object_alloc(const char *uri,
                                   const char *bearer_token,
                                   int num_threads,
                                   uint8_t **out_buf,
                                   size_t *out_len,
                                   char *err_buf, size_t err_cap);

/* Pure-C SHA-256 over arbitrary memory span (used for shard integrity check before ICI broadcast). */
void pt_sha256_bytes(const void *data, size_t len, uint8_t out32[32]);

/* Warm Pylon peer endpoint descriptor for BEP 52 HTTP-Range swarm seeding. */
typedef struct {
    const char *base_url; /* e.g. "http://10.128.0.5:18080/v1/swarm/shard/model.safetensors" */
    bool online;
    bool has_btmh;
    uint8_t tier;         /* 0 = LAN, 1 = same-zone VPC, 2 = WAN */
    int bw_mbps;
    int max_streams;
    int inflight;
} PtSwarmPeerDesc;

/* Coax #authority callbacks from psionic/lib/ops/peer-seed.coax so tpu-gcs-peer.c
   stays decoupled from specific generated Coax header names. */
typedef struct {
    int (*hash_piece)(const uint8_t *piece_bytes, size_t n_bytes, int64_t piece_len, uint8_t out_hash32[32]);
    int (*verify_file_pieces)(uint8_t *piece_hashes32, size_t n_hashes_bytes, int64_t file_bytes,
                              int64_t piece_len, const uint8_t expected_root32[32]);
    int (*plan_ranges)(int64_t file_bytes, int64_t piece_len, int64_t max_pieces_per_req,
                       const PtSwarmPeerDesc *peers, size_t num_peers, uint64_t failed_mask,
                       int *out_peer_idx, int64_t *out_piece_start, int64_t *out_piece_cnt,
                       int64_t *out_byte_start, int64_t *out_byte_end_incl,
                       size_t cap_tasks, size_t *out_num_tasks);
} PtPeerSeedAuthorityOps;

/* Stream a weight file of `file_bytes` from warm LAN/co-zoned Pylons over parallel HTTP Range,
   verifying every piece on the fly against BEP 52 `expected_pieces_root32`, quarantining any
   corrupt or unreachable peer in `failed_peer_mask`, and falling back cleanly to `origin_uri`
   (GCS / Hugging Face) for any remaining ranges. Atomic fail-closed: `dst_buf` is zeroed on
   digest mismatch. */
PtStatus pt_peer_seed_fetch_verified(const char *origin_uri,
                                     const char *origin_bearer_token,
                                     uint64_t file_bytes,
                                     int64_t piece_length,
                                     const uint8_t expected_pieces_root32[32],
                                     const PtSwarmPeerDesc *peers,
                                     size_t num_peers,
                                     const PtPeerSeedAuthorityOps *auth_ops,
                                     int num_threads,
                                     uint8_t *dst_buf,
                                     uint64_t *out_peer_bytes,
                                     uint64_t *out_origin_bytes,
                                     uint64_t *out_quarantined_mask,
                                     char *err_buf, size_t err_cap);

/* Serve an RFC 9110 HTTP/1.1 206 Partial Content (or 200 OK full) response from an in-memory
   or mmap'd verified shard buffer `shard_data[0..shard_len)` on connected socket `client_fd`. */
bool pt_peer_seed_serve_http_range(int client_fd,
                                   const char *raw_req_headers,
                                   const uint8_t *shard_data,
                                   size_t shard_len);

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_TPU_GCS_PEER_H */
