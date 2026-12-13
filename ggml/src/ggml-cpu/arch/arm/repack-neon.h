#pragma once

// Q4_0 4x4 kernels for NEON without DotProd (ARMv7 with VFPv4, ARMv8.0), included by repack.cpp
// every block adds float(integer dot product) * (weight scale * input scale) with one FMA, as the DotProd kernels do,
// so the results are the same bit for bit

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FMA) && !defined(__ARM_FEATURE_DOTPROD) && !defined(_MSC_VER)

#define GGML_Q4_0_4X4_NEON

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

#endif // NEON with FMA, without DotProd
