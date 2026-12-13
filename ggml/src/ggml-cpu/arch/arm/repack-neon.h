#pragma once

// Q4_0 4x4 kernels for builds without DotProd (ARMv7 with VFPv4, ARMv8.0), included by repack.cpp
// every block adds float(integer dot product) * (weight scale * input scale) with one FMA, as the DotProd kernels do,
// so the results are the same bit for bit
// a 32-bit build finds out at run time whether the CPU has SDOT (Cortex-A55 and later run 32-bit code too) and then
// uses the kernels at the end of this file

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FMA) && !defined(__ARM_FEATURE_DOTPROD) && !defined(_MSC_VER)

#define GGML_Q4_0_4X4_NEON

#if defined(__arm__) && defined(__linux__) && (defined(__GNUC__) || defined(__clang__))
#include <sys/auxv.h>
#define GGML_Q4_0_4X4_A32_SDOT
static bool ggml_a32_has_dotprod(void);
static void ggml_gemv_q4_0_4x4_q8_0_a32_sdot(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nc);
static void ggml_gemm_q4_0_4x4_q8_0_a32_sdot(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
#endif

// row sums of two int16x8 accumulators: lo holds rows 0 and 1, hi holds rows 2 and 3, four lanes per row
static inline int32x4_t ggml_q4_0_4x4_row_sums(int16x8_t lo, int16x8_t hi) {
    const int32x4_t pl = vpaddlq_s16(lo);
    const int32x4_t ph = vpaddlq_s16(hi);
#if defined(__aarch64__)
    return vpaddq_s32(pl, ph);
#else
    return vcombine_s32(vpadd_s32(vget_low_s32(pl), vget_high_s32(pl)), vpadd_s32(vget_low_s32(ph), vget_high_s32(ph)));
#endif
}

static inline float32x4_t ggml_q4_0_4x4_scales(const ggml_half * d) {
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d)));
}

// 16 bytes of weights hold 4 bytes of each of the 4 rows, the low nibbles are the first half of the block
// a 16-bit lane takes at most 8 products of a 4-bit weight and an 8-bit input, which cannot overflow
static void ggml_gemv_q4_0_4x4_q8_0_neon(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nc) {
#if defined(GGML_Q4_0_4X4_A32_SDOT)
    if (ggml_a32_has_dotprod()) {
        ggml_gemv_q4_0_4x4_q8_0_a32_sdot(n, s, vx, vy, nc);
        return;
    }
#endif
    const int nb = n / QK8_0;

    const block_q4_0x4 * b_ptr = (const block_q4_0x4 *) vx;

    for (int c = 0; c < nc; c += 4) {
        const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
        float32x4_t acc = vdupq_n_f32(0);
        for (int b = 0; b < nb; b++) {
            const int32x4_t a0 = vreinterpretq_s32_s8(vld1q_s8(a_ptr->qs));
            const int32x4_t a1 = vreinterpretq_s32_s8(vld1q_s8(a_ptr->qs + QK8_0/2));

            int16x8_t lo = vdupq_n_s16(0);
            int16x8_t hi = vdupq_n_s16(0);

#define GGML_Q4_0_4X4_STEP(k, half, lane)                                                         \
            {                                                                                     \
                const int8x16_t w  = vld1q_s8((const int8_t *) b_ptr->qs + 16*(k));               \
                const int8x16_t wl = vshrq_n_s8(vshlq_n_s8(w, 4), 4);                             \
                const int8x16_t wh = vshrq_n_s8(w, 4);                                            \
                const int8x8_t  y0 = vreinterpret_s8_s32(vdup_lane_s32(half(a0), lane));          \
                const int8x8_t  y1 = vreinterpret_s8_s32(vdup_lane_s32(half(a1), lane));          \
                lo = vmlal_s8(lo, vget_low_s8(wl),  y0);                                          \
                hi = vmlal_s8(hi, vget_high_s8(wl), y0);                                          \
                lo = vmlal_s8(lo, vget_low_s8(wh),  y1);                                          \
                hi = vmlal_s8(hi, vget_high_s8(wh), y1);                                          \
            }

            GGML_Q4_0_4X4_STEP(0, vget_low_s32,  0)
            GGML_Q4_0_4X4_STEP(1, vget_low_s32,  1)
            GGML_Q4_0_4X4_STEP(2, vget_high_s32, 0)
            GGML_Q4_0_4X4_STEP(3, vget_high_s32, 1)

#undef GGML_Q4_0_4X4_STEP

            const float32x4_t ad = vcvt_f32_f16(vreinterpret_f16_u16(vld1_dup_u16(&a_ptr->d)));
            const float32x4_t bd = ggml_q4_0_4x4_scales(b_ptr->d);

            acc = vfmaq_f32(acc, vcvtq_f32_s32(ggml_q4_0_4x4_row_sums(lo, hi)), vmulq_f32(ad, bd));
            a_ptr++;
            b_ptr++;
        }
        vst1q_f32(s, acc);
        s += 4;
    }
}

// 4 input vectors per pass (interleaved as block_q8_0x4), the weights of a block are unpacked once for all of them
// only two unpacked weight vectors are live at a time, so that the 16 registers of ARMv7 are enough
static void ggml_gemm_q4_0_4x4_q8_0_neon(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
#if defined(GGML_Q4_0_4X4_A32_SDOT)
    if (ggml_a32_has_dotprod()) {
        ggml_gemm_q4_0_4x4_q8_0_a32_sdot(n, s, bs, vx, vy, nr, nc);
        return;
    }
#endif
    const int nb = n / QK8_0;

    for (int y = 0; y < nr / 4; y++) {
        const block_q4_0x4 * b_ptr = (const block_q4_0x4 *) vx;
        for (int x = 0; x < nc / 4; x++) {
            const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);

            float32x4_t acc0 = vdupq_n_f32(0);
            float32x4_t acc1 = vdupq_n_f32(0);
            float32x4_t acc2 = vdupq_n_f32(0);
            float32x4_t acc3 = vdupq_n_f32(0);

            for (int b = 0; b < nb; b++) {
                int16x8_t lo0 = vdupq_n_s16(0), hi0 = vdupq_n_s16(0);
                int16x8_t lo1 = vdupq_n_s16(0), hi1 = vdupq_n_s16(0);
                int16x8_t lo2 = vdupq_n_s16(0), hi2 = vdupq_n_s16(0);
                int16x8_t lo3 = vdupq_n_s16(0), hi3 = vdupq_n_s16(0);

                for (int k = 0; k < 4; k++) {
                    const int8x16_t w  = vld1q_s8((const int8_t *) b_ptr->qs + 16*k);
                    const int8x16_t wl = vshrq_n_s8(vshlq_n_s8(w, 4), 4);
                    const int8x16_t wh = vshrq_n_s8(w, 4);

                    const int8x8_t wll = vget_low_s8(wl), wlh = vget_high_s8(wl);
                    const int8x8_t whl = vget_low_s8(wh), whh = vget_high_s8(wh);

                    // first half of the block, the 4 bytes of each input vector are broadcast to both row pairs
                    const int32x4_t a0  = vreinterpretq_s32_s8(vld1q_s8(a_ptr->qs + 16*k));
                    const int8x8_t  y00 = vreinterpret_s8_s32(vdup_lane_s32(vget_low_s32(a0),  0));
                    const int8x8_t  y01 = vreinterpret_s8_s32(vdup_lane_s32(vget_low_s32(a0),  1));
                    const int8x8_t  y02 = vreinterpret_s8_s32(vdup_lane_s32(vget_high_s32(a0), 0));
                    const int8x8_t  y03 = vreinterpret_s8_s32(vdup_lane_s32(vget_high_s32(a0), 1));

                    lo0 = vmlal_s8(lo0, wll, y00); hi0 = vmlal_s8(hi0, wlh, y00);
                    lo1 = vmlal_s8(lo1, wll, y01); hi1 = vmlal_s8(hi1, wlh, y01);
                    lo2 = vmlal_s8(lo2, wll, y02); hi2 = vmlal_s8(hi2, wlh, y02);
                    lo3 = vmlal_s8(lo3, wll, y03); hi3 = vmlal_s8(hi3, wlh, y03);

                    // second half of the block
                    const int32x4_t a1  = vreinterpretq_s32_s8(vld1q_s8(a_ptr->qs + 4*QK8_0/2 + 16*k));
                    const int8x8_t  y10 = vreinterpret_s8_s32(vdup_lane_s32(vget_low_s32(a1),  0));
                    const int8x8_t  y11 = vreinterpret_s8_s32(vdup_lane_s32(vget_low_s32(a1),  1));
                    const int8x8_t  y12 = vreinterpret_s8_s32(vdup_lane_s32(vget_high_s32(a1), 0));
                    const int8x8_t  y13 = vreinterpret_s8_s32(vdup_lane_s32(vget_high_s32(a1), 1));

                    lo0 = vmlal_s8(lo0, whl, y10); hi0 = vmlal_s8(hi0, whh, y10);
                    lo1 = vmlal_s8(lo1, whl, y11); hi1 = vmlal_s8(hi1, whh, y11);
                    lo2 = vmlal_s8(lo2, whl, y12); hi2 = vmlal_s8(hi2, whh, y12);
                    lo3 = vmlal_s8(lo3, whl, y13); hi3 = vmlal_s8(hi3, whh, y13);
                }

                const float32x4_t ad = ggml_q4_0_4x4_scales(a_ptr->d);
                const float32x4_t bd = ggml_q4_0_4x4_scales(b_ptr->d);

                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(ggml_q4_0_4x4_row_sums(lo0, hi0)), vmulq_n_f32(bd, vgetq_lane_f32(ad, 0)));
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(ggml_q4_0_4x4_row_sums(lo1, hi1)), vmulq_n_f32(bd, vgetq_lane_f32(ad, 1)));
                acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(ggml_q4_0_4x4_row_sums(lo2, hi2)), vmulq_n_f32(bd, vgetq_lane_f32(ad, 2)));
                acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(ggml_q4_0_4x4_row_sums(lo3, hi3)), vmulq_n_f32(bd, vgetq_lane_f32(ad, 3)));

                a_ptr++;
                b_ptr++;
            }

            vst1q_f32(s + (y * 4 + 0) * bs + x * 4, acc0);
            vst1q_f32(s + (y * 4 + 1) * bs + x * 4, acc1);
            vst1q_f32(s + (y * 4 + 2) * bs + x * 4, acc2);
            vst1q_f32(s + (y * 4 + 3) * bs + x * 4, acc3);
        }
    }
}

#if defined(GGML_Q4_0_4X4_A32_SDOT)

// SDOT in 32-bit code. Older 32-bit kernels do not report it in the hardware capabilities, there the CPU part numbers
// decide: all of the listed cores have it, and they only share a chip with each other
static bool ggml_a32_has_dotprod(void) {
    static int has = -1;
    if (has >= 0) {
        return has != 0;
    }
    int res = (getauxval(AT_HWCAP) & (1UL << 24)) != 0; // HWCAP_ASIMDDP
    if (!res) {
        FILE * f = fopen("/proc/cpuinfo", "r");
        if (f) {
            char line[256];
            unsigned implementer = 0;
            int n_ok  = 0;
            int n_bad = 0;
            while (fgets(line, sizeof(line), f)) {
                unsigned v = 0;
                if (sscanf(line, "CPU implementer : %x", &v) == 1) {
                    implementer = v;
                } else if (sscanf(line, "CPU part : %x", &v) == 1) {
                    const bool arm      = implementer == 0x41 && (v == 0xd05 || v == 0xd0a || v == 0xd0b || v == 0xd0d || v == 0xd41); // Cortex-A55, A75, A76, A77, A78
                    const bool qualcomm = implementer == 0x51 && (v >= 0x802 && v <= 0x805);                                           // Kryo 385 and 485
                    if (arm || qualcomm) {
                        n_ok++;
                    } else {
                        n_bad++;
                    }
                }
            }
            fclose(f);
            res = n_ok > 0 && n_bad == 0;
        }
    }
    has = res;
    return res;
}

// SDOT by element as an encoded word, so that the file builds with the flags of an ARMv7 build
// vsdot.s8 q<qd>, q<qn>, d<dm>[i] with dm in 0..15
#if defined(__thumb__)
#define GGML_A32_INST ".inst.w"
#else
#define GGML_A32_INST ".inst"
#endif
#define GGML_A32_SDOT(qd, qn, dm, i) GGML_A32_INST " 0xfe200d40 | ((((2*" #qd ")>>4)&1)<<22) | (((2*" #qn ")&15)<<16) | (((2*" #qd ")&15)<<12) | ((((2*" #qn ")>>4)&1)<<7) | ((" #i ")<<5) | (" #dm ")\n"

// the kernels are written for cores that run the instructions in order (Cortex-A55): the loads of what comes next
// stand between the operations on what is already loaded, and a register is not used right after it is written

// one block of 4 rows: q8..q11 hold the weights, q0 and q1 the input, d8 and d9 the scales as half floats
// q2 gets the dot products of the low nibbles and q3 of the high nibbles, both times 16; q5 and q6 the scales as floats
#define GGML_A32_GEMV_BLOCK                     \
            "vld1.8   {d18, d19}, [%[b]]!\n"    \
            "vshl.i8  q12, q8, #4\n"            \
            "vand     q8, q8, q15\n"            \
            "vld1.8   {d20, d21}, [%[b]]!\n"    \
            "vshl.i8  q13, q9, #4\n"            \
            GGML_A32_SDOT(2, 12, 0, 0)          \
            "vand     q9, q9, q15\n"            \
            GGML_A32_SDOT(3, 8, 2, 0)           \
            "vld1.8   {d22, d23}, [%[b]]!\n"    \
            "vshl.i8  q12, q10, #4\n"           \
            GGML_A32_SDOT(2, 13, 0, 1)          \
            "vand     q10, q10, q15\n"          \
            GGML_A32_SDOT(3, 9, 2, 1)           \
            "vshl.i8  q13, q11, #4\n"           \
            GGML_A32_SDOT(2, 12, 1, 0)          \
            "vand     q11, q11, q15\n"          \
            GGML_A32_SDOT(3, 10, 3, 0)          \
            "vcvt.f32.f16 q5, d8\n"             \
            GGML_A32_SDOT(2, 13, 1, 1)          \
            "vcvt.f32.f16 q6, d9\n"             \
            GGML_A32_SDOT(3, 11, 3, 1)

static void ggml_gemv_q4_0_4x4_q8_0_a32_sdot(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nc) {
    const int nb = n / QK8_0;

    const void * b_ptr = vx;

    for (int c = 0; c < nc; c += 4) {
        const void * a_ptr = vy;
        int nleft = nb;
        __asm__ __volatile__(
            "vmov.i32 q14, #0\n"
            "vmov.i8  q15, #0xf0\n"
            "vmov.i32 q2, #0\n"
            "vmov.i32 q3, #0\n"
            "vld1.16  {d8}, [%[b]]!\n"
            "vld1.16  {d9[]}, [%[a]]!\n"
            "vld1.8   {d0-d3}, [%[a]]!\n"
            "vld1.8   {d16, d17}, [%[b]]!\n"
            "subs     %[n], %[n], #1\n"
            "beq      2f\n"
            "1:\n"
            GGML_A32_GEMV_BLOCK
            // the end of the block, between the first loads of the next one
            "vld1.16  {d8}, [%[b]]!\n"
            "vmul.f32 q5, q6, q5\n"
            "vld1.16  {d9[]}, [%[a]]!\n"
            "vadd.i32 q7, q2, q3\n"
            "vld1.8   {d0, d1}, [%[a]]!\n"
            "vmov.i32 q2, #0\n"
            "vld1.8   {d2, d3}, [%[a]]!\n"
            "vcvt.f32.s32 q7, q7, #4\n"
            "vld1.8   {d16, d17}, [%[b]]!\n"
            "vmov.i32 q3, #0\n"
            "subs     %[n], %[n], #1\n"
            "vfma.f32 q14, q7, q5\n"
            "bne      1b\n"
            "2:\n"
            GGML_A32_GEMV_BLOCK
            "vmul.f32 q5, q6, q5\n"
            "vadd.i32 q7, q2, q3\n"
            "vcvt.f32.s32 q7, q7, #4\n"
            "vfma.f32 q14, q7, q5\n"
            "vst1.32  {d28, d29}, [%[s]]\n"
            : [b] "+r" (b_ptr), [a] "+r" (a_ptr), [n] "+r" (nleft)
            : [s] "r" (s)
            : "cc", "memory", "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9", "q10", "q11", "q12", "q13", "q14", "q15"
        );
        s += 4;
    }
}

// a quarter of a block for 4 input vectors: w holds 16 bytes of weights, d<x0>, d<x1> the first halves and d<x2>, d<x3>
// the second halves of the 4 vectors; the three loads fetch what the next quarter needs
#define GGML_A32_GEMM_QUARTER(w, wi, x0, x1, x2, x3, load_w, load_a0, load_a1) \
            "vshl.i8  q4, " w ", #4\n"          \
            load_w                              \
            "vand     " w ", " w ", q7\n"       \
            GGML_A32_SDOT(8, 4, x0, 0)          \
            load_a0                             \
            GGML_A32_SDOT(9, 4, x0, 1)          \
            GGML_A32_SDOT(10, 4, x1, 0)         \
            GGML_A32_SDOT(11, 4, x1, 1)         \
            load_a1                             \
            GGML_A32_SDOT(8, wi, x2, 0)         \
            GGML_A32_SDOT(9, wi, x2, 1)         \
            GGML_A32_SDOT(10, wi, x3, 0)        \
            GGML_A32_SDOT(11, wi, x3, 1)

static void ggml_gemm_q4_0_4x4_q8_0_a32_sdot(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int nb = n / QK8_0;

    for (int y = 0; y < nr / 4; y++) {
        const void * b_ptr = vx;
        for (int x = 0; x < nc / 4; x++) {
            // a block of 4 input vectors: 4 scales, then the first halves and the second halves, 4 bytes per vector in turn
            const int8_t * a_ptr  = (const int8_t *) ((const block_q8_0x4 *) vy + (y * nb));
            const int8_t * a0_ptr = a_ptr + 8;
            const int8_t * a1_ptr = a_ptr + 8 + 4*QK8_0/2;
            int nleft = nb;
            float res[16];
            __asm__ __volatile__(
                "vmov.i32 q12, #0\n"
                "vmov.i32 q13, #0\n"
                "vmov.i32 q14, #0\n"
                "vmov.i32 q15, #0\n"
                "vmov.i8  q7, #0xf0\n"
                "1:\n"
                "add      %[b], %[b], #8\n"
                "vld1.8   {d10, d11}, [%[b]]!\n"
                "vmov.i32 q8, #0\n"
                "vld1.8   {d0, d1}, [%[a0]]!\n"
                "vmov.i32 q9, #0\n"
                "vld1.8   {d2, d3}, [%[a1]]!\n"
                "vmov.i32 q10, #0\n"
                "vmov.i32 q11, #0\n"
                GGML_A32_GEMM_QUARTER("q5", 5, 0, 1, 2, 3, "vld1.8 {d12, d13}, [%[b]]!\n", "vld1.8 {d4, d5}, [%[a0]]!\n", "vld1.8 {d6, d7}, [%[a1]]!\n")
                GGML_A32_GEMM_QUARTER("q6", 6, 4, 5, 6, 7, "vld1.8 {d10, d11}, [%[b]]!\n", "vld1.8 {d0, d1}, [%[a0]]!\n", "vld1.8 {d2, d3}, [%[a1]]!\n")
                GGML_A32_GEMM_QUARTER("q5", 5, 0, 1, 2, 3, "vld1.8 {d12, d13}, [%[b]]!\n", "vld1.8 {d4, d5}, [%[a0]]!\n", "vld1.8 {d6, d7}, [%[a1]]!\n")
                // the last quarter loads the scales: of the weights into d0 and of the inputs into d2
                GGML_A32_GEMM_QUARTER("q6", 6, 4, 5, 6, 7, "sub r12, %[b], #72\n", "vld1.16 {d0}, [r12]\n", "vld1.16 {d2}, [%[a]]\n")
                "vcvt.f32.s32 q8, q8, #4\n"
                "vcvt.f32.f16 q0, d0\n"
                "vcvt.f32.s32 q9, q9, #4\n"
                "vcvt.f32.f16 q1, d2\n"
                "vcvt.f32.s32 q10, q10, #4\n"
                "mov      %[a], %[a1]\n"
                "vcvt.f32.s32 q11, q11, #4\n"
                "add      %[a0], %[a1], #8\n"
                "vmul.f32 q4, q0, d2[0]\n"
                "add      %[a1], %[a1], #72\n"
                "vmul.f32 q5, q0, d2[1]\n"
                "vmul.f32 q6, q0, d3[0]\n"
                "vmul.f32 q2, q0, d3[1]\n"
                "vfma.f32 q12, q8, q4\n"
                "vfma.f32 q13, q9, q5\n"
                "subs     %[n], %[n], #1\n"
                "vfma.f32 q14, q10, q6\n"
                "vfma.f32 q15, q11, q2\n"
                "bne      1b\n"
                "vst1.32  {d24-d27}, [%[r0]]\n"
                "vst1.32  {d28-d31}, [%[r1]]\n"
                : [b] "+r" (b_ptr), [a] "+r" (a_ptr), [a0] "+r" (a0_ptr), [a1] "+r" (a1_ptr), [n] "+r" (nleft)
                : [r0] "r" (res), [r1] "r" (res + 8)
                : "cc", "memory", "r12", "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9", "q10", "q11", "q12", "q13", "q14", "q15"
            );
            for (int j = 0; j < 4; j++) {
                memcpy(s + (y * 4 + j) * bs + x * 4, res + 4*j, 4*sizeof(float));
            }
        }
    }
}

#endif // GGML_Q4_0_4X4_A32_SDOT

#endif // NEON with FMA, without DotProd
