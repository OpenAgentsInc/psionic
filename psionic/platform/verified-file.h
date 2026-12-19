/* Verified-file records for a session's mapped weights: the host's effects
   only. Coax (psionic/lib/model-io/access.coax) writes each record and
   decides whether one admits a file; the host stats the file and keeps the
   records, one per file identity, in PSIONIC_VERIFIED_DIR (default
   $XDG_CACHE_HOME/psionic/verified, else ~/.cache/psionic/verified). */
#ifndef PSIONIC_VERIFIED_FILE_H
#define PSIONIC_VERIFIED_FILE_H
#include <stdint.h>
/* Include the generated header that declares coax_t_PaFile and
   coax_t_PaStat before this one. */

typedef struct {
    coax_t_PaStat stat;
    uint8_t record[512];
    int64_t length;
    int found;
    int64_t cached_pages,total_pages; /* mincore observation before authentication */
    char path[4096];
} VfEntry;

/* Observe the descriptor which supplied f->data, never re-stat its pathname.
   Caller keeps it open through this observation and its mapping immutable. */
void vf_attach_fd(VfEntry *e, int fd, coax_t_PaFile *f);
/* Open, fstat, map and attach on the same descriptor; caller owns the mapping.
   Returns 0 on success, -1 on I/O failure. No failed result is published. */
int vf_map_file(VfEntry *e, const char *path, coax_t_PaFile *f);
/* After a session opened: keep the record Coax writes for shard `shard` of
   target `kind`, unless the attached one already is it. Returns 1 if a record
   was written, 0 if none was needed, -1 if it could not be written. */
int vf_keep(VfEntry *e, uint8_t kind, int64_t capacity, int64_t shard);

/* Static stack-frame upper bounds (bytes, verified via -fstack-usage with zero
   VLAs/alloca; mirrored in psionic/lib/device/host-shims-stack.coax).
   vf_attach_fd holds a fixed 64 KiB mincore page-residency vector + 3,800 B
   cache-dir buffer (~69.7 KiB at -O0, ~65.9 KiB at -O2). */
#define VF_MINCORE_VEC_BYTES          65536u
#define VF_DIR_BUF_BYTES              3800u
#define VF_MAX_SELF_STACK_BYTES       73728u
#define VF_ATTACH_FD_STACK_BOUND_BYTES 81920u
#define VF_MAP_FILE_STACK_BOUND_BYTES  81920u
#define VF_KEEP_STACK_BOUND_BYTES      24576u

#endif
