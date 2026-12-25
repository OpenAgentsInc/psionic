/* Firm reason: 5 (thin C11 dlopen("libtpu.so") OpenXLA PJRT C API runtime host;
   holds no ML arithmetic, sharding policy, or scheduling decisions — Coax owns
   placement, admission, and StableHLO emission in psionic/lib/tpu/).

   Mirrors psionic/platform/cuda-host.h and psionic/platform/metal-host.h:
   - Includes the vendored official OpenXLA pjrt_c_api.h header
     (psionic/platform/third_party/pjrt_c_api.h, openxla/xla@7569bb963f90,
     Apache-2.0, PJRT C API 0.120) with zero hand-transcribed ABI structs.
   - Opens libtpu.so at run time via dlopen (OA_LIBTPU_PATH -> TPU_LIBRARY_PATH
     -> /lib/libtpu.so -> libtpu.so) and resolves GetPjrtApi.
   - Zero build-time vendor SDK link dependency.
   - No silent CPU fallback: when libtpu.so, GetPjrtApi, or addressable TPU
     devices are absent, every entry point returns PT_ABSENT cleanly. */
#ifndef PSIONIC_TPU_HOST_H
#define PSIONIC_TPU_HOST_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "third_party/pjrt_c_api.h"
#include "third_party/pjrt_c_api_layouts_extension.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PT_API_MAJOR_EXPECTED 0

enum {
    PT_API_MIN_STRUCT_SIZE = PJRT_STRUCT_SIZE(PJRT_Api, PJRT_Buffer_ToHostBuffer)
};

typedef const PJRT_Api *(*PJRT_GetPjrtApi_Fn)(void);

/* ==========================================================================
   Psionic Thin TPU Runtime Host Surface
   ========================================================================== */

typedef enum {
    PT_OK = 0,
    PT_ABSENT = 1,        /* libtpu.so, GetPjrtApi, or addressable TPU devices absent */
    PT_ABI = 2,           /* PJRT API major version or struct_size mismatch */
    PT_COMPILE = 3,       /* StableHLO compile or deserialize failed; see pt_log */
    PT_DEVICE = 4,        /* PJRT runtime / transfer / execute error; see pt_log */
    PT_ARGUMENT = 5,      /* malformed host call arguments */
    PT_MEMORY = 6,        /* host memory allocation failed */
    PT_UNIMPLEMENTED = 7  /* optional PJRT call unimplemented by loaded plugin */
} PtStatus;

typedef PJRT_Buffer *PtBuffer;
typedef PJRT_LoadedExecutable *PtExecutable;
typedef PJRT_Event *PtEvent;

typedef struct {
    int64_t bytes_in_use;
    int64_t bytes_limit;           /* real user-allocatable HBM if bytes_limit_is_set */
    int64_t peak_bytes_in_use;
    int64_t bytes_reserved;
    int64_t largest_free_block_bytes;
    bool bytes_limit_is_set;
    bool peak_bytes_in_use_is_set;
    bool bytes_reserved_is_set;
    bool largest_free_block_bytes_is_set;
    bool available;                /* false when plugin returns UNIMPLEMENTED */
} PtMemoryStats;

typedef struct {
    int api_major;
    int api_minor;
    int process_index;
    int num_devices;
    int num_addressable_devices;
    int64_t hbm_allocatable_bytes; /* live PJRT_Device_MemoryStats bytes_limit on dev 0, or 0 */
    bool memory_stats_available;
    char platform_name[64];
    char platform_version[256];
    char device_kind[128];
    char library_path[512];
} PtDeviceInfo;

typedef struct {
    int num_replicas;              /* <= 0 defaults to 1 */
    int num_partitions;            /* <= 0 defaults to 1 */
    bool use_spmd_partitioning;    /* false for pmap-style */
    const int64_t *device_ids;     /* optional [num_replicas * num_partitions] device IDs */
    size_t num_device_ids;         /* 0 => XLA default device assignment */
} PtCompileOptions;

/* Optional multi-host PJRT coordination config (for 2-host v5p-16 TP=8 slices).
   When num_nodes <= 1, pt_open_distributed behaves identically to pt_open. */
typedef struct {
    int node_id;                   /* 0..num_nodes-1 */
    int num_nodes;                 /* <= 1 => single-host */
    const char *coord_host;        /* IPv4 address of node 0 */
    int coord_port;                /* TCP port on node 0 (e.g. 8476) */
} PtDistributedConfig;

#define PT_MAX_LAYOUT_DIMS 8
#define PT_MAX_LAYOUT_TILES 8
#define PT_MAX_TILE_DIMS 16

/* Parsed XLA/PJRT device memory layout (minor-to-major order + optional tiling). */
typedef struct {
    bool valid;
    size_t minor_to_major_size;
    int64_t minor_to_major[PT_MAX_LAYOUT_DIMS];
    size_t num_tiles;
    size_t tile_dim_sizes[PT_MAX_LAYOUT_TILES];
    int64_t tile_dims[PT_MAX_TILE_DIMS];
    char serialized[128];          /* XLA layout string, e.g. "{2,3,1,0:T(8,128)(4,1)}" */
} PtMemoryLayout;

typedef struct {
    int64_t generated_code_bytes;
    int64_t argument_bytes;
    int64_t output_bytes;
    int64_t alias_bytes;
    int64_t temp_bytes;
    int64_t peak_memory_bytes;
} PtCompiledMemoryStats;

/* Open libtpu.so, negotiate PJRT ABI, create PJRT_Client, enumerate addressable
   devices, and probe live allocatable HBM via PJRT_Device_MemoryStats.
   Returns PT_ABSENT cleanly when libtpu.so or devices are missing. */
PtStatus pt_open(PtDeviceInfo *info);
PtStatus pt_open_distributed(const PtDistributedConfig *dist, PtDeviceInfo *info);
PtStatus pt_close(void);
const char *pt_log(void);
int pt_addressable_device_count(void);
int pt_global_device_count(void);
PtStatus pt_device_id(int device_index, int *out_id);
PtStatus pt_device_memory_stats_full(int device_index, PtMemoryStats *out_stats);
PtStatus pt_device_memory_stats(int device_index, int64_t *bytes_in_use, int64_t *bytes_limit);
bool pt_has_layouts_extension(void);

/* Multi-host TCP key-value coordinator helpers (active when opened with num_nodes > 1). */
PtStatus pt_coord_put(const char *key, const void *val, size_t val_len);
PtStatus pt_coord_get(const char *key, int timeout_ms, void **out_val, size_t *out_len);

/* Parse XLA textual layout strings such as "{2,3,1,0:T(8,128)(4,1)}" into PtMemoryLayout. */
PtStatus pt_parse_xla_layout_string(const char *str, size_t len, PtMemoryLayout *out);

/* Serialize an xla::CompileOptionsProto (ExecutableBuildOptionsProto + optional
   DeviceAssignmentProto) for PJRT_Client_Compile. */
PtStatus pt_serialize_compile_options(const PtCompileOptions *opts,
                                      uint8_t *out, size_t cap, size_t *out_len);

/* Host <-> TPU HBM transfers (synchronous wait on host-buffer release / D2H event).
   When device_layout != NULL && device_layout->valid, uploads directly into XLA's
   expected tiled/permuted device layout with zero HBM layout-copy overhead. */
PtStatus pt_upload_buffer(int device_index, const void *host_data, PJRT_Buffer_Type dtype,
                          const int64_t *dims, size_t num_dims, PtBuffer *out_buffer);
PtStatus pt_upload_buffer_with_layout(int device_index, const void *host_data,
                                      PJRT_Buffer_Type dtype, const int64_t *dims,
                                      size_t num_dims, const PtMemoryLayout *device_layout,
                                      PtBuffer *out_buffer);
PtStatus pt_download_buffer(PtBuffer buffer, void *host_dst, size_t host_bytes);
PtStatus pt_buffer_size_bytes(PtBuffer buffer, size_t *out_bytes);
PtStatus pt_buffer_get_memory_layout(PtBuffer buffer, PtMemoryLayout *out_layout);
PtStatus pt_buffer_is_deleted(PtBuffer buffer, bool *out_deleted);
PtStatus pt_buffer_destroy(PtBuffer buffer);

/* Replicated per-device buffer array across N addressable TPU devices (for pmap TP=N). */
typedef struct {
    size_t num_devices;
    PtBuffer *dev;                 /* [num_devices] handles, one per addressable device */
} PtReplicatedBuffer;

typedef struct {
    int64_t arg_index;             /* donated input argument index in @main */
    int64_t out_index;             /* aliased output index returned by @main */
} PtDonationPair;

PtStatus pt_replicated_alloc(size_t num_devices, PtReplicatedBuffer *out);
PtStatus pt_replicated_destroy(PtReplicatedBuffer *buf);
PtStatus pt_upload_replicated(size_t num_devices, const void *host_data,
                              PJRT_Buffer_Type dtype, const int64_t *dims,
                              size_t num_dims, PtReplicatedBuffer *out);
PtStatus pt_upload_replicated_with_layout(size_t num_devices, const void *host_data,
                                          PJRT_Buffer_Type dtype, const int64_t *dims,
                                          size_t num_dims, const PtMemoryLayout *device_layout,
                                          PtReplicatedBuffer *out);
PtStatus pt_upload_sharded(size_t num_devices, const void *const *host_shards,
                           PJRT_Buffer_Type dtype, const int64_t *dims,
                           size_t num_dims, PtReplicatedBuffer *out);
PtStatus pt_upload_sharded_with_layout(size_t num_devices, const void *const *host_shards,
                                       PJRT_Buffer_Type dtype, const int64_t *dims,
                                       size_t num_dims, const PtMemoryLayout *device_layout,
                                       PtReplicatedBuffer *out);

/* ZP-01 (`psionic#1299`): Stage host buffers into a persistent pre-allocated
   PtReplicatedBuffer (`dst` allocated once via pt_replicated_alloc) with zero
   per-step pt_replicated_alloc / pt_replicated_destroy calls. When `out_events`
   is non-NULL (`[num_devices]`), returns H2D host-buffer completion events for
   overlapped DMA staging while the companion ring slot executes on MXU. */
PtStatus pt_stage_replicated_async(size_t num_devices, const void *host_data,
                                   PJRT_Buffer_Type dtype, const int64_t *dims,
                                   size_t num_dims, PtReplicatedBuffer *dst,
                                   PtEvent *out_events);
PtStatus pt_stage_sharded_async(size_t num_devices, const void *const *host_shards,
                                PJRT_Buffer_Type dtype, const int64_t *dims,
                                size_t num_dims, PtReplicatedBuffer *dst,
                                PtEvent *out_events);

/* Compile textual/bytecode StableHLO MLIR (format = "mlir"), serialize for disk
   cache, deserialize+load without recompiling, and inspect compiled parameter
   layouts, memory stats, optimized HLO, and logical replica assignments. */
PtStatus pt_compile_mlir(const char *mlir_code, size_t mlir_len,
                         const uint8_t *compile_options, size_t compile_options_len,
                         PtExecutable *out_exec, double *seconds);
PtStatus pt_compile_mlir_pmap(const char *mlir_code, size_t mlir_len,
                              int num_replicas, PtExecutable *out_exec, double *seconds);
PtStatus pt_compile_mlir_pmap_ordered(const char *mlir_code, size_t mlir_len,
                                      int num_replicas, const int64_t *device_ids,
                                      size_t num_device_ids, PtExecutable *out_exec,
                                      double *seconds);
/* Build a physical-topology-aligned global device_ids[0..num_devices-1] ordering for
   ExecutableBuildOptionsProto.device_assignment so every tp_ways group is a compact
   intra-host (tp_ways <= local_devs) or minimal-diameter 2D/3D physical sub-cube. */
PtStatus pt_build_topology_device_ids(int tp_ways, int64_t *out_ids, size_t cap,
                                      size_t *out_count);
PtStatus pt_executable_serialize(PtExecutable exec, uint8_t **out_bytes, size_t *out_len);
PtStatus pt_executable_deserialize_and_load(const uint8_t *bytes, size_t len,
                                            PtExecutable *out_exec, double *seconds);
/* ZP-01 (`psionic#1299`): Deterministic PJRT executable disk cache keyed by
   SHA256("psionic.pjrt.exec.v1" || mlir_bytes || platform_version || device_kind || num_replicas_le64)
   stored atomically (.tmp -> rename + .sha256 sidecar) under `cache_dir`, failing closed to a
   fresh XLA compile if absent, truncated, SHA-256-mismatched, or rejected by PJRT deserialize. */
PtStatus pt_compute_exec_cache_key(const char *mlir_code, size_t mlir_len,
                                   int num_replicas, uint8_t out_key32[32],
                                   char out_hex64[65]);
PtStatus pt_compile_or_load_cached_pmap(const char *mlir_code, size_t mlir_len,
                                        int num_replicas, const char *cache_dir,
                                        PtExecutable *out_exec, bool *out_cache_hit,
                                        double *seconds);
PtStatus pt_executable_get_parameter_layouts(PtExecutable exec, PtMemoryLayout *out_layouts,
                                             size_t cap, size_t *out_count);
PtStatus pt_executable_get_compiled_memory_stats(PtExecutable exec,
                                                 PtCompiledMemoryStats *out_stats);
PtStatus pt_executable_get_optimized_hlo(PtExecutable exec, char **out_hlo, size_t *out_len);
PtStatus pt_executable_replica_map(PtExecutable exec, int *out_replica_for_local_dev,
                                   size_t cap, size_t *out_count);
PtStatus pt_executable_destroy(PtExecutable exec);

/* Non-blocking execution across num_devices addressable devices.
   If out_events != NULL, writes num_devices completion events (caller awaits/destroys
   each via pt_event_await / pt_event_destroy). If out_events == NULL, executes
   non-blocking without returning event handles. */
PtStatus pt_execute_async(PtExecutable exec, size_t num_devices, size_t num_args,
                          PtBuffer const *const *argument_lists, size_t num_outputs,
                          PtBuffer *const *output_lists,
                          const int64_t *non_donatable_indices, size_t num_non_donatable,
                          int launch_id, PtEvent *out_events);
PtStatus pt_event_is_ready(PtEvent event, bool *out_ready);
PtStatus pt_event_await(PtEvent event);
PtStatus pt_event_destroy(PtEvent event);

/* Synchronous convenience wrapper: calls pt_execute_async and awaits all devices. */
PtStatus pt_execute(PtExecutable exec, size_t num_devices, size_t num_args,
                    PtBuffer const *const *argument_lists, size_t num_outputs,
                    PtBuffer *const *output_lists,
                    const int64_t *non_donatable_indices, size_t num_non_donatable,
                    int launch_id, double *seconds);

/* Non-blocking multi-device pmap execution over PtReplicatedBuffer arrays with
   in-place donated KV handle swap. Allows chaining dspark_draft_b8 -> verify_step_b8
   directly on TPU device queues without any host stall between launches. */
PtStatus pt_execute_replicated_async(PtExecutable exec, size_t num_devices,
                                     size_t num_args, PtReplicatedBuffer **args,
                                     size_t num_outputs, PtReplicatedBuffer **outputs,
                                     const PtDonationPair *donations, size_t num_donations,
                                     const int64_t *non_donatable_indices,
                                     size_t num_non_donatable,
                                     int launch_id, PtEvent *out_events);

/* Synchronous multi-device pmap execution wrapper around pt_execute_replicated_async. */
PtStatus pt_execute_replicated(PtExecutable exec, size_t num_devices,
                               size_t num_args, PtReplicatedBuffer **args,
                               size_t num_outputs, PtReplicatedBuffer **outputs,
                               const PtDonationPair *donations, size_t num_donations,
                               const int64_t *non_donatable_indices,
                               size_t num_non_donatable,
                               int launch_id, double *seconds);

double pt_seconds(void);

/* ---- SYB-07 (`psionic#1286`): Identity-Keyed Persistent Binary Cache & Low-RAM Compile Throttle ---- */
int    pt_last_kernel_cache_hit(void);
double pt_last_compile_ms(void);
int    pt_last_compile_workers(void);

/* ---- PBD-07 (`psionic#1291`): Bounded 120s Fail-Open PSKCACH1 Cache Lock ---- */
int    pt_cache_timeout_fallbacks(void);

/* ---- ZP-01 (`psionic#1299`): Ring Allocation & Compile Telemetry Counters ---- */
uint64_t pt_replicated_alloc_count(void);
uint64_t pt_replicated_destroy_count(void);
uint64_t pt_pjrt_compile_count(void);
uint64_t pt_pjrt_deserialize_count(void);
void     pt_reset_zp01_counters(void);

/* Static stack-frame upper bounds (bytes, verified via -fstack-usage with zero
   VLAs/alloca; mirrored in psionic/lib/device/host-shims-stack.coax).
   Largest self-frames in tpu-host.c: pt_serialize_compile_options (~12.8 KiB),
   pt_compile_mlir_pmap_ordered (~5.1 KiB), pt_consume_error_code (~1.3 KiB). */
#define PT_HOST_MAX_SELF_STACK_BYTES   16384u
#define PT_GETTER_STACK_BOUND_BYTES     1024u
#define PT_QUERY_STACK_BOUND_BYTES      4096u
#define PT_RUNTIME_STACK_BOUND_BYTES    8192u
#define PT_OPTIONS_STACK_BOUND_BYTES   24576u
#define PT_COMPILE_STACK_BOUND_BYTES   32768u

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_TPU_HOST_H */
