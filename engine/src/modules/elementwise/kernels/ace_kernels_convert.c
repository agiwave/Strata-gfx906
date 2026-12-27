/* 通用宽格式转换与拷贝的 ACE_KERNEL 实现。 */
#include "ace.h"

/* float 行总和转 fp16（hf_sat：±65504 clamp + RNE）。grid=blocks_for(n)、block=256。 */
ACE_KERNEL(ace_sums_to_f16,
    void ace_sums_to_f16(const float* x, unsigned short* y, long long n) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i < n) y[i] = strata_ace_hf_sat(x[i]);
    }
)

/* fp16 宽向量转 float：每线程 8 值（与原 float4/uint4 版本等价，NaN quiet 对齐硬件语义）。
 * grid=blocks_for(n/8)、block=256。 */
ACE_KERNEL(ace_f16_to_f32_wide,
    void ace_f16_to_f32_wide(float* dst, const unsigned short* src, long long n8) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= n8) return;
        const long long b = i * 8;
        for (int k = 0; k < 8; ++k) {
            float f = k_f16_to_f32(src[b + k]);
            unsigned int u = strata_ace_f32_bits(f);
            if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u)
                u |= 0x00400000u;
            dst[b + k] = strata_ace_u32_as_f32(u);
        }
    }
)

/* float4 宽拷贝：每线程处理 4 个 float，网格跨步。grid=min((n4+255)/256,4096)、block=256。 */
ACE_KERNEL(ace_copy_f4,
    void ace_copy_f4(float* dst, const float* src, long long n4) {
        const long long stride = (long long)GRID_X * BSIZE_X;
        for (long long i = (long long)BID_X * BSIZE_X + LID_X; i < n4; i += stride) {
            const long long b = i * 4;
            dst[b] = src[b];
            dst[b + 1] = src[b + 1];
            dst[b + 2] = src[b + 2];
            dst[b + 3] = src[b + 3];
        }
    }
)

ace_kernel_t strata_ace_get_sums_to_f16(void) { return _ace_get_ace_sums_to_f16(); }
ace_kernel_t strata_ace_get_f16_to_f32_wide(void) { return _ace_get_ace_f16_to_f32_wide(); }
ace_kernel_t strata_ace_get_copy_f4(void) { return _ace_get_ace_copy_f4(); }
