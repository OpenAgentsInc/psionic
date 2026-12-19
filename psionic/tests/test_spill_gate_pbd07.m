/* Firm reason: 5 (native Objective-C/C11 Metal 4 hardware & #authority parity harness
   for PBD-07 psionic#1291: compiles all 4 production Metal suites — Qwen4, Glimmer 1.5,
   Inkling, and NemoChonk — plus synthetic spilling kernels to verify 0 unwaived spill
   bytes on real Apple Silicon AGX hardware and deterministic gate rejection). */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "metal-host.h"
#include "pbd07_coax.h"

#define CHECK(cond)                                                                     \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            fprintf(stderr, "FAIL %s:%d: %s (pm_log=%s)\n",                             \
                    __FILE__, __LINE__, #cond, pm_log());                               \
            return 1;                                                                   \
        }                                                                               \
    } while (0)

static char *slurp_file(const char *path, size_t *out_len) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return NULL;
    }
    size_t n = (size_t)st.st_size;
    char *buf = (char *)malloc(n + 1);
    if (!buf) {
        close(fd);
        return NULL;
    }
    size_t got = 0;
    while (got < n) {
        ssize_t r = read(fd, buf + got, n - got);
        if (r < 0) { if (errno == EINTR) continue; break; }
        if (r == 0) break;
        got += (size_t)r;
    }
    close(fd);
    if (got != n) {
        free(buf);
        return NULL;
    }
    buf[n] = '\0';
    if (out_len) *out_len = n;
    return buf;
}

static int audit_metal_suite(id<MTLDevice> dev, const char *label, const char *metal_path,
                             const char *const *hot_names, int n_hot,
                             const char *tmp_dir, int min_expected_kernels) {
    @autoreleasepool {
        size_t slen = 0;
        char *src = slurp_file(metal_path, &slen);
        CHECK(src != NULL && slen > 0);

        NSString *text = [[NSString alloc] initWithBytes:src length:slen encoding:NSUTF8StringEncoding];
        CHECK(text != nil);

        MTLCompileOptions *opts = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
            opts.preprocessorMacros = @{ @"COAX_METAL_FAST_MATH": @1 };
        }
        if (@available(macOS 26.0, *)) opts.languageVersion = MTLLanguageVersion4_0;
        else opts.languageVersion = MTLLanguageVersion3_1;

        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:text options:opts error:&err];
        CHECK(lib != nil);

        MTLBinaryArchiveDescriptor *bad = [MTLBinaryArchiveDescriptor new];
        id<MTLBinaryArchive> arch = [dev newBinaryArchiveWithDescriptor:bad error:&err];
        CHECK(arch != nil);

        NSArray<NSString *> *fnames = lib.functionNames;
        CHECK((int)fnames.count >= min_expected_kernels);
        for (NSString *fn_name in fnames) {
            id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
            CHECK(fn != nil);
            MTLComputePipelineDescriptor *pd = [MTLComputePipelineDescriptor new];
            pd.computeFunction = fn;
            BOOL ok = [arch addComputePipelineFunctionsWithDescriptor:pd error:&err];
            CHECK(ok);
        }

        char arch_path[512];
        snprintf(arch_path, sizeof arch_path, "%s/%s.binarch", tmp_dir, label);
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:arch_path]];
        CHECK([arch serializeToURL:url error:&err]);

        size_t blen = 0;
        char *bdata = slurp_file(arch_path, &blen);
        unlink(arch_path);
        CHECK(bdata != NULL && blen > 64u);

        PmSpillSummary sum;
        CHECK(pm_verify_archive_zero_spill(bdata, blen, 1, &sum) == PM_OK);
        free(bdata);
        CHECK(sum.total_kernels >= min_expected_kernels);
        CHECK(sum.unwaived_spilling_kernels == 0);

        /* Also verify hot decode / GDN / MoE / sampling kernels directly via pm_kernels_batch
           under PSIONIC_STRICT_SPILL_GATE=1: MUST have 0 spilling_kernels & 0 waived_kernels! */
        setenv("PSIONIC_KERNEL_CACHE", "0", 1);
        setenv("PSIONIC_STRICT_SPILL_GATE", "1", 1);
        PmModule pmod = NULL;
        double csec = 0.0;
        CHECK(pm_compile_fast(src, slen, label, &pmod, &csec) == PM_OK);
        PmKernel *ks = (PmKernel *)calloc((size_t)n_hot, sizeof(PmKernel));
        CHECK(ks != NULL);
        CHECK(pm_kernels_batch(pmod, hot_names, n_hot, ks) == PM_OK);

        PmSpillSummary hot_sum;
        pm_get_spill_summary(&hot_sum);
        CHECK(hot_sum.total_kernels == n_hot);
        CHECK(hot_sum.spilling_kernels == 0);
        CHECK(hot_sum.waived_kernels == 0);
        CHECK(hot_sum.unwaived_spilling_kernels == 0);
        CHECK(hot_sum.total_spill_stores_bytes == 0);
        CHECK(hot_sum.total_spill_loads_bytes == 0);
        CHECK(hot_sum.total_stack_frame_bytes == 0);
        CHECK(hot_sum.min_max_threads_per_tg >= 128);

        for (int i = 0; i < n_hot; i++) {
            int64_t wmax = -1;
            CHECK(ksp_lookup_waiver((coax_rv_u8){(const uint8_t *)hot_names[i], (int64_t)strlen(hot_names[i])},
                                    (coax_v_s64){&wmax, 1}) == false && wmax == 0);
            pm_kernel_free(ks[i]);
        }
        free(ks);
        pm_unload(pmod);
        free(src);

        printf("[PBD-07 Metal Suite %-9s] total=%3d spilling=%2d waived=%2d unwaived=%d max_regs=%3d | %d/%d hot kernels 0-spill 0-waiver\n",
               label, sum.total_kernels, sum.spilling_kernels, sum.waived_kernels,
               sum.unwaived_spilling_kernels, sum.max_regs, n_hot, n_hot);
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 6) {
        fprintf(stderr, "usage: %s <qwen4.metal> <glimmer.metal> <inkling.metal> <nemochonk.metal> <work-dir>\n", argv[0]);
        return 2;
    }
    const char *qwen4_metal     = argv[1];
    const char *glimmer_metal   = argv[2];
    const char *inkling_metal   = argv[3];
    const char *nemochonk_metal = argv[4];
    const char *work_dir        = argv[5];

    PmDeviceInfo info;
    if (pm_open(&info) == PM_ABSENT) {
        printf("SKIP: no Metal device present\n");
        return 0;
    }
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    CHECK(dev != nil);

    /* 1. Verify all 4 production Metal suites pass strict zero-spill gate with 0 unwaived spills! */
    static const char *const k_qwen4_hot[] = {
        "q4k_gdn_recurrence", "q4k_gdn_rec_fast", "q4k_m5_gemv_i4b_1",
        "q4k_moe_gu_q4s4_q8_1", "q4k_moe_gu_q4s4_q8_nb", "q4k_argmax_s1", "q4k_gumbel_s1"
    };
    static const char *const k_glimmer_hot[] = {
        "gl_gemv_i4b", "gl_qknorm_rope_kv", "gl_attn_trunk_reduce", "gl_logits_softcap_topk"
    };
    static const char *const k_inkling_hot[] = {
        "ink_moe_gu_q2s4", "ink_moe_gu_q3s4", "ink_dv_q8", "ink_argmax_s1"
    };
    static const char *const k_nemochonk_hot[] = {
        "nc_iq4s_proj_nb", "nc_q4s_proj_nb", "nc_argmax_s1"
    };

    CHECK(audit_metal_suite(dev, "qwen4",     qwen4_metal,     k_qwen4_hot,     7, work_dir, 250) == 0);
    CHECK(audit_metal_suite(dev, "glimmer",   glimmer_metal,   k_glimmer_hot,   4, work_dir, 20)  == 0);
    CHECK(audit_metal_suite(dev, "inkling",   inkling_metal,   k_inkling_hot,   4, work_dir, 240) == 0);
    CHECK(audit_metal_suite(dev, "nemochonk", nemochonk_metal, k_nemochonk_hot, 3, work_dir, 40)  == 0);

    /* 2. Synthetic spilling Metal kernels MUST deterministically FAIL PSIONIC_STRICT_SPILL_GATE=1! */
    static const char *k_synth_msl =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "kernel void pbd07_synth_clean(device float *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {\n"
        "  out[tid] = float(tid) * 0.5f;\n"
        "}\n"
        "kernel void pbd07_synth_stack_spill(device float *out [[buffer(0)]], constant uint &n [[buffer(1)]],\n"
        "                                    uint tid [[thread_position_in_grid]]) {\n"
        "  float arr[64];\n"
        "  for (uint i = 0; i < 64; i++) arr[i] = float(tid + i) * 1.1f;\n"
        "  float acc = 0.0f;\n"
        "  for (uint j = 0; j < n; j++) acc += arr[(j * 7u + tid) & 63u];\n"
        "  out[tid] = acc;\n"
        "}\n"
        "kernel void pbd07_synth_reg_spill(device const float4 *inp [[buffer(0)]], device float4 *out [[buffer(1)]],\n"
        "                                  constant uint &iters [[buffer(2)]], uint tid [[thread_position_in_grid]]) {\n"
        "  float4 r0=inp[tid+0], r1=inp[tid+1], r2=inp[tid+2], r3=inp[tid+3];\n"
        "  float4 r4=inp[tid+4], r5=inp[tid+5], r6=inp[tid+6], r7=inp[tid+7];\n"
        "  float4 r8=inp[tid+8], r9=inp[tid+9], r10=inp[tid+10], r11=inp[tid+11];\n"
        "  float4 r12=inp[tid+12], r13=inp[tid+13], r14=inp[tid+14], r15=inp[tid+15];\n"
        "  float4 r16=inp[tid+16], r17=inp[tid+17], r18=inp[tid+18], r19=inp[tid+19];\n"
        "  float4 r20=inp[tid+20], r21=inp[tid+21], r22=inp[tid+22], r23=inp[tid+23];\n"
        "  float4 r24=inp[tid+24], r25=inp[tid+25], r26=inp[tid+26], r27=inp[tid+27];\n"
        "  float4 r28=inp[tid+28], r29=inp[tid+29], r30=inp[tid+30], r31=inp[tid+31];\n"
        "  float4 r32=inp[tid+32], r33=inp[tid+33], r34=inp[tid+34], r35=inp[tid+35];\n"
        "  float4 r36=inp[tid+36], r37=inp[tid+37], r38=inp[tid+38], r39=inp[tid+39];\n"
        "  for (uint k = 0; k < iters; k++) {\n"
        "    float4 f = inp[k];\n"
        "    r0=fma(r0,f,r39); r1=fma(r1,f,r0); r2=fma(r2,f,r1); r3=fma(r3,f,r2);\n"
        "    r4=fma(r4,f,r3); r5=fma(r5,f,r4); r6=fma(r6,f,r5); r7=fma(r7,f,r6);\n"
        "    r8=fma(r8,f,r7); r9=fma(r9,f,r8); r10=fma(r10,f,r9); r11=fma(r11,f,r10);\n"
        "    r12=fma(r12,f,r11); r13=fma(r13,f,r12); r14=fma(r14,f,r13); r15=fma(r15,f,r14);\n"
        "    r16=fma(r16,f,r15); r17=fma(r17,f,r16); r18=fma(r18,f,r17); r19=fma(r19,f,r18);\n"
        "    r20=fma(r20,f,r19); r21=fma(r21,f,r20); r22=fma(r22,f,r21); r23=fma(r23,f,r22);\n"
        "    r24=fma(r24,f,r23); r25=fma(r25,f,r24); r26=fma(r26,f,r25); r27=fma(r27,f,r26);\n"
        "    r28=fma(r28,f,r27); r29=fma(r29,f,r28); r30=fma(r30,f,r29); r31=fma(r31,f,r30);\n"
        "    r32=fma(r32,f,r31); r33=fma(r33,f,r32); r34=fma(r34,f,r33); r35=fma(r35,f,r34);\n"
        "    r36=fma(r36,f,r35); r37=fma(r37,f,r36); r38=fma(r38,f,r37); r39=fma(r39,f,r38);\n"
        "  }\n"
        "  out[tid] = r0+r1+r2+r3+r4+r5+r6+r7+r8+r9+r10+r11+r12+r13+r14+r15+r16+r17+r18+r19\n"
        "           + r20+r21+r22+r23+r24+r25+r26+r27+r28+r29+r30+r31+r32+r33+r34+r35+r36+r37+r38+r39;\n"
        "}\n";

    setenv("PSIONIC_KERNEL_CACHE", "0", 1);
    setenv("PSIONIC_STRICT_SPILL_GATE", "1", 1);
    PmModule smod = NULL;
    double csec = 0.0;
    CHECK(pm_compile(k_synth_msl, strlen(k_synth_msl), "synth_spill.metal", &smod, &csec) == PM_OK);

    /* Clean synthetic kernel succeeds */
    PmKernel k_clean = NULL;
    CHECK(pm_kernel(smod, "pbd07_synth_clean", &k_clean) == PM_OK && k_clean != NULL);
    pm_kernel_free(k_clean);

    /* Register-spilling synthetic kernel deterministically FAILS pm_kernel & pm_kernels_batch! */
    PmKernel k_bad = NULL;
    CHECK(pm_kernel(smod, "pbd07_synth_reg_spill", &k_bad) == PM_COMPILE && k_bad == NULL);
    PmSpillSummary rsum;
    pm_get_spill_summary(&rsum);
    CHECK(rsum.unwaived_spilling_kernels == 1);
    CHECK(strcmp(rsum.first_bad_kernel, "pbd07_synth_reg_spill") == 0);
    CHECK(rsum.first_bad_regs >= 124 && rsum.first_bad_spill_stores >= 512 && rsum.first_bad_spill_loads >= 512);
    char expected_diag[256];
    snprintf(expected_diag, sizeof expected_diag,
             "(kernel=pbd07_synth_reg_spill, regs=%d, spill_stores=%d, spill_loads=%d, stack_frame=%d)",
             rsum.first_bad_regs, rsum.first_bad_spill_stores, rsum.first_bad_spill_loads, rsum.first_bad_stack_frame);
    CHECK(strstr(pm_log(), expected_diag) != NULL);

    /* Cross-verify #authority ksp_classify_metal_binary_stats & ksp_evaluate_kernel_spill on exact hardware numbers */
    int64_t kst[3] = {0}, kverd[2] = {0};
    CHECK(ksp_classify_metal_binary_stats(rsum.first_bad_regs, rsum.first_bad_spill_stores, 0, (coax_v_s64){kst, 3}) == true);
    CHECK(kst[0] == rsum.first_bad_spill_stores && kst[1] == rsum.first_bad_spill_loads && kst[2] == rsum.first_bad_stack_frame);
    CHECK(ksp_evaluate_kernel_spill(1, 1,
                                    (coax_rv_u8){(const uint8_t *)"pbd07_synth_reg_spill", 21},
                                    rsum.first_bad_regs, kst[0], kst[1], kst[2],
                                    (coax_v_s64){kverd, 2}) == false && kverd[0] == 2);

    /* Batch containing [clean, stack_spill] ALSO deterministically FAILS under PSIONIC_ASSERT_ZERO_SPILL=1! */
    unsetenv("PSIONIC_STRICT_SPILL_GATE");
    setenv("PSIONIC_ASSERT_ZERO_SPILL", "1", 1);
    const char *batch_names[2] = { "pbd07_synth_clean", "pbd07_synth_stack_spill" };
    PmKernel batch_out[2] = { NULL, NULL };
    CHECK(pm_kernels_batch(smod, batch_names, 2, batch_out) == PM_COMPILE);
    CHECK(batch_out[0] == NULL && batch_out[1] == NULL);
    PmSpillSummary ssum;
    pm_get_spill_summary(&ssum);
    CHECK(ssum.unwaived_spilling_kernels == 1 && strcmp(ssum.first_bad_kernel, "pbd07_synth_stack_spill") == 0);
    CHECK(ssum.first_bad_stack_frame >= 256);
    CHECK(strstr(pm_log(), "kernel=pbd07_synth_stack_spill") != NULL);

    unsetenv("PSIONIC_ASSERT_ZERO_SPILL");
    pm_unload(smod);

    printf("[PBD-07 Synthetic Rejection] pbd07_synth_reg_spill %s and pbd07_synth_stack_spill (stack=%dB) deterministically rejected\n",
           expected_diag, ssum.first_bad_stack_frame);
    printf("ALL PBD-07 ZERO-REGISTER-SPILL & CACHE WATCHDOG CHECKS PASSED\n");
    return 0;
}
