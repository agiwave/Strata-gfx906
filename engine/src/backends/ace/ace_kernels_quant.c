/* src/backends/ace/ace_kernels_quant.c - Strata 推理算子的 ACE_KERNEL 移植（按功能域拆分）。
 * 本文件只含 ACE_KERNEL 与 getter，公共设备库统一由 ace_kernels.c 注入，
 * 保证跨翻译单元的 helper 注册顺序与单一文件实现完全一致。 */
#include "ace.h"
#include <math.h>

/* ============================================================================
 * Q8_0 (GGUF 34B/32) × Q8_1 激活 (36B/32) 的量化 GEMV。
 *
 * 对齐 strata::kernels::native_q8_0_mmvq 的公式（int8 dp4a 整数点积后乘两个 fp16 缩放）：
 *   y[row] = sum_b d_w[b] * d_x[b] * sum_{j=0..7} dp4a(w_qs[b][4j], x_qs[b][4j])
 * grid=(n_out), block=(64)：每线程负责一个 32 元素权重块，跨 64 线程块级归约。
 * ============================================================================ */
ACE_KERNEL(ace_mmvq_q8_0_q8_1,
    void ace_mmvq_q8_0_q8_1(const unsigned char* w, const unsigned char* x, float* y,
                            int n_in, int n_out, int ncols) {
        const int row = BID_X;
        if (row >= n_out) return;
        const int nb = n_in / 32;
        const int lane = LID;
        ACE_SHARED(float, work, 64);    /* block=64 */

        const unsigned char* wrow = w + (size_t)row * (size_t)nb * 34;
        for (int c = 0; c < ncols; ++c) {
            const unsigned char* xcol = x + (size_t)c * (size_t)nb * 36;
            float acc = 0.0f;
            for (int b = lane; b < nb; b += BSIZE) {
                const unsigned char* wb = wrow + (size_t)b * 34;
                const unsigned char* xb = xcol + (size_t)b * 36;
                const float dw = k_f16_to_f32((unsigned short)(wb[0] | (wb[1] << 8)));
                const float dx = k_f16_to_f32((unsigned short)(xb[0] | (xb[1] << 8)));
                int s = 0;
                for (int j = 0; j < 8; ++j) {
                    const unsigned int wv = strata_ace_ld_u32(wb + 2 + j * 4);
                    const unsigned int xv = strata_ace_ld_u32(xb + 4 + j * 4);
                    s = k_dot4_i8((int)wv, (int)xv, s);
                }
                acc += dw * dx * (float)s;
            }
            k_reduce_sum(acc, work);
            if (LID == 0) y[(size_t)c * n_out + row] = work[0];
            BARRIER();
        }
    }
)

/* ============================================================================
 * 与 Strata 热点内核位级对齐的 ACE_KERNEL（按 profile 启动次数优先移植）。
 *
 *  widen: rdna2_f16_to_f32_kernel / rdna2_bf16_to_f32_kernel (710 / 446 次)
 *  swiglu: swiglu_entries_kernel (194 次)
 *  参数顺序、grid/block 与原内核完全一致，网关零拷贝转发，按符号名登记迁移。
 * ============================================================================ */
/* 硬件 __half2float 把 NaN 强制为 quiet（置 f32 bit22），k_f16_to_f32 则原样保留
 * 载荷（sNaN -> f32 sNaN，如 0x7C01 -> 0x7f802000 而硬件为 0x7fc02000）。
 * 这里在 Strata 内核对齐硬件语义（不改框架原语）：结果为 NaN（exp 全 1 且尾数非 0）
 * 时补 quiet 位；inf / 有限值 / 零不受影响。 */
ACE_KERNEL(ace_rdna2_f16_to_f32,
    void ace_rdna2_f16_to_f32(const unsigned short* in, float* out, long long n) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= n) return;
        unsigned b = __float_as_uint(k_f16_to_f32(in[i]));
        if ((b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) != 0u) b |= 0x00400000u;
        out[i] = __uint_as_float(b);
    }
)

ACE_KERNEL(ace_rdna2_bf16_to_f32,
    void ace_rdna2_bf16_to_f32(const unsigned short* in, float* out, long long n) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i < n) out[i] = k_bf16_to_f32(in[i]);
    }
)

ACE_KERNEL(ace_swiglu_entries,
    void ace_swiglu_entries(const float* gate, const float* up, float* h, long long n) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= n) return;
        const float g = gate[i];
        h[i] = (g / (1.0f + strata_ace_exp_fast(-g))) * up[i];
    }
)

/* copy_i32_kernel (120 次)：网格跨步拷贝，int32 元素 */
ACE_KERNEL(ace_copy_i32,
    void ace_copy_i32(int* dst, const int* src, long long n) {
        const long long stride = (long long)GRID_X * BSIZE_X;
        for (long long i = (long long)BID_X * BSIZE_X + LID_X; i < n; i += stride)
            dst[i] = src[i];
    }
)

/* q8_1 量化内核：每个 warp 拥有一个 32 元素块（block_q8_1 / Q81Block 同为 36 字节：
 * half2 ds + int8_t qs[32]）。覆盖 quantize_q8_1_kernel (312) 与
 * native_quantize_q8_1_kernel (242)，仅 n 类型与块索引基不同。 */
ACE_KERNEL(ace_quantize_q8_1,
    void ace_quantize_q8_1(const float* x, unsigned char* y, long long n) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= n) return;
        const float xi = x[i];
        const float amax = strata_ace_warp_max_xor(kabs(xi));
        const float sum = strata_ace_warp_sum_xor(xi);
        const float d = strata_ace_q8_1_finite(amax / 127.0f);
        const int q = strata_ace_q8_1_quant(xi, d, amax);
        const long long ib = i >> 5;
        const long long iqs = i & 31;
        unsigned char* blk = y + ib * 36;
        blk[4 + iqs] = (unsigned char)(signed char)q;
        if (iqs == 0) {
            const unsigned int ds = strata_ace_q8_1_ds(d, sum);
            blk[0] = (unsigned char)(ds & 0xffu);
            blk[1] = (unsigned char)((ds >> 8) & 0xffu);
            blk[2] = (unsigned char)((ds >> 16) & 0xffu);
            blk[3] = (unsigned char)((ds >> 24) & 0xffu);
        }
    }
)

/* native_quantize_q8_1_kernel 的第三个参数是 int n_in（4 字节），而上面的
 * ace_quantize_q8_1 为 long long n（8 字节）。hipModuleLaunchKernel 按内核
 * 声明的形参宽度读取 kernelParams，若二者不匹配会多读 4 字节栈上脏值；
 * 当高 4 字节为负时 n 变成巨大负数，所有线程 i>=n 直接 return，输出缓冲
 * 保持全 0，进而 head GEMV 与 logits 全 0（偶发 0 0 0 0 的根因）。
 * 因此必须为 int 形参提供 ABI 逐位一致的内核变体。 */
ACE_KERNEL(ace_quantize_q8_1_i32,
    void ace_quantize_q8_1_i32(const float* x, unsigned char* y, int n) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= (long long)n) return;
        const float xi = x[i];
        const float amax = strata_ace_warp_max_xor(kabs(xi));
        const float sum = strata_ace_warp_sum_xor(xi);
        const float d = strata_ace_q8_1_finite(amax / 127.0f);
        const int q = strata_ace_q8_1_quant(xi, d, amax);
        const long long ib = i >> 5;
        const long long iqs = i & 31;
        unsigned char* blk = y + ib * 36;
        blk[4 + iqs] = (unsigned char)(signed char)q;
        if (iqs == 0) {
            const unsigned int ds = strata_ace_q8_1_ds(d, sum);
            blk[0] = (unsigned char)(ds & 0xffu);
            blk[1] = (unsigned char)((ds >> 8) & 0xffu);
            blk[2] = (unsigned char)((ds >> 16) & 0xffu);
            blk[3] = (unsigned char)((ds >> 24) & 0xffu);
        }
    }
)

/* ============================================================================
 * 第二批按 profile 热点移植的简单算子（逐元素 / 行缩放 / SwiGLU 量化）
 * ============================================================================ */

/* gate<false> (native_qsa.cu:94)：attn[i] * sigmoid(q_full[head*2*head_dim + head_dim + channel]) */
ACE_KERNEL(ace_gate,
    void ace_gate(const float* attn, const float* q_full, float* output, int n_head, int head_dim) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= (long long)n_head * head_dim) return;
        const long long head = i / head_dim;
        const long long channel = i % head_dim;
        const float raw = q_full[head * 2 * head_dim + head_dim + channel];
        /* 原生 gate：attn[i] * (1.0f / (1.0f + expf(-raw)))；乘法与除法
         * 末位舍入不同，保持与原生一致的乘法形式。 */
        const float sigmoid = 1.0f / (1.0f + kexp(-raw));
        output[i] = attn[i] * sigmoid;
    }
)

/* sigmoid_scale_rows_vec4_kernel (shared_expert.cu:195)：按 token 行门控缩放 float4 输出。
 * 参数 out4 以 float* 承接，按 4 分量跨度访问，保持 CPU/CUDA/HIP/OpenCL/Vulkan 可移植。 */
ACE_KERNEL(ace_sigmoid_scale_rows_vec4,
    void ace_sigmoid_scale_rows_vec4(float* out4, const float* g, int n4) {
        const int t = BID_Y;
        const int i = BID_X * BSIZE_X + LID_X;
        if (i < n4) {
            const float gt = 1.0f / (1.0f + strata_ace_exp_fast(-g[t]));
            const long long base = ((long long)t * n4 + i) * 4;
            for (int k = 0; k < 4; ++k) out4[base + k] *= gt;
        }
    }
)

/* broadcast_kernel (native_ple_postops.cu:71)：gated[i] = value[i%N] * gate[i/N]（i<D=N*H）。
 * N/H 为编译期常量、无运行时几何参数：内核烘入 q4_lite 编译几何（N=2048, H=4, D=8192），
 * 网关 broadcast_filter 校验宿主编译几何一致后才放行，否则回退原生。
 * `*` 与原生 __fmul_rn 同为 IEEE 最近舍入乘（无加数、不发生 FMA 收缩），逐位一致。 */
ACE_KERNEL(ace_broadcast,
    void ace_broadcast(const float* value, const float* gate, float* gated) {
        const int i = BID_X * BSIZE_X + LID_X;
        if (i < 8192) gated[i] = value[i % 2048] * gate[i / 2048];
    }
)

/* post (native_gr_postops.cu:69)：残差 + 门控块输出（grid.y = token）。 */
ACE_KERNEL(ace_post,
    void ace_post(const float* residual, const float* block_out, const float* inject,
                  float* output, int n_embd, int hc, float scale) {
        const int t = BID_Y;
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        const long long total = (long long)n_embd * hc;
        if (i >= total) return;
        const long long c = i / n_embd;
        const long long d = i % n_embd;
        const long long base = (long long)t * total;
        const float z = k_fma(scale, inject[(long long)t * hc + c], 0.0f);
        const float weight = k_fma(2.0f, 1.0f / (1.0f + kexp(-z)), 0.0f);
        output[base + i] = k_fma(block_out[(long long)t * n_embd + d], weight, residual[base + i]);
    }
)

/* swiglu_il_kernel (prefill/kernels.cu:3958)：h16[i] = hf_sat(g/(1+exp(-g))*u)。
 * gu 读取下标 r*(2F)+2k ≡ 2i 与 FFC 无关、输出下标即 i，故烘入 FFC=640 只影响行边界
 * （网关 swiglu_il_filter 要求编译几何 n_ff ≤ 640 且启动覆盖恰为 n*n_ff 后放行）。
 * hf_sat (kernels.cu:85)：NaN 原样直通（kmin/kmax 三目比较会把 NaN 钳成 ±65504，
 * 掩盖来源），有限值饱和到 ±65504 再转 FP16；`v != v` 为 JIT 安全的 NaN 判定。 */
ACE_KERNEL(ace_swiglu_il,
    void ace_swiglu_il(const float* gu, unsigned short* h16, long long n) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= n * 640) return;
        const long long r = i / 640;
        const long long k = i % 640;
        const float g = gu[r * 1280 + 2 * k];
        const float u = gu[r * 1280 + 2 * k + 1];
        const float v = (g / (1.0f + strata_ace_exp_fast(-g))) * u;
        const float s = (v != v) ? v : kmin(kmax(v, -65504.0f), 65504.0f);
        h16[i] = (unsigned short)k_f32_to_f16(s);
    }
)

/* native_swiglu_quantize_q8_1_kernel (native_mmvq.cu:233)：SwiGLU + 32-lane q8_1 量化。 */
ACE_KERNEL(ace_native_swiglu_quantize_q8_1,
    void ace_native_swiglu_quantize_q8_1(const float* gate, const float* up, unsigned char* y, int n_in) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= n_in) return;
        const float gi = gate[i];
        const float xi = strata_ace_swiglu_q8_1(gi, up[i]);
        const float amax = strata_ace_warp_max_xor(kabs(xi));
        const float sum = strata_ace_warp_sum_xor(xi);
        const float d = strata_ace_q8_1_finite(amax / 127.0f);
        const int q = strata_ace_q8_1_quant(xi, d, amax);
        const long long ib = i >> 5;
        const long long iqs = i & 31;
        unsigned char* blk = y + ib * 36;
        blk[4 + iqs] = (unsigned char)(signed char)q;
        if (iqs == 0) {
            const unsigned int ds = strata_ace_q8_1_ds(d, sum);
            blk[0] = (unsigned char)(ds & 0xffu);
            blk[1] = (unsigned char)((ds >> 8) & 0xffu);
            blk[2] = (unsigned char)((ds >> 16) & 0xffu);
            blk[3] = (unsigned char)((ds >> 24) & 0xffu);
        }
    }
)


/* ============================================================================
 * 第三批（按 profile 启动次数）：dequant_q8_0_packed<H16,true>
 *
 * 原生：strata::kernels::{anonymous}::dequant_q8_0_packed_kernel<H16,true>
 * 参数：qs(int8*), dpl(__half*), row0, rows, cols, groups_per_row, ld (均 int64_t), out(H16*)
 * 每线程处理 32 元素块中的 8 个值（piece = i & 3），输出 8 个 fp16。
 * ============================================================================ */
ACE_KERNEL(ace_dequant_q8_0_packed_h16,
    void ace_dequant_q8_0_packed_h16(const signed char* qs, const unsigned short* dpl,
                                     long long row0, long long rows, long long cols,
                                     long long gpr, long long ld, unsigned short* out) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= rows * gpr * 4) return;
        const long long g = i >> 2;
        const long long r = g / gpr;
        const long long gi = g % gpr;
        const int piece = (int)(i & 3);
        const float d = k_f16_to_f32(dpl[(row0 + r) * gpr + gi]);
        const unsigned char* qp = (const unsigned char*)qs +
            (row0 + r) * cols + gi * 32 + 8 * piece;
        unsigned short* dst = out + r * ld + gi * 32 + 8 * piece;
        for (int k = 0; k < 8; ++k) {
            const int q = (int)(signed char)qp[k];
            dst[k] = k_f32_to_f16((float)q * d);
        }
    }
)

/* ============================================================================
 * 第三批：native_q8_0_packed_wave<NC,1,L>
 * gfx906 Q8_PACKED（int8 行主序 + fp16 每 32 元素缩放）x Q8_1 激活。
 * 逐位对齐原生模板实例；按 NCOLS(1..8) 与 L(2/4) 生成薄包装。
 * ============================================================================ */
ACE_KERNEL(ace_q8p_wave_nc1_l2,
    void ace_q8p_wave_nc1_l2(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 1, 1, 2);
    }
)
ACE_KERNEL(ace_q8p_wave_nc2_l2,
    void ace_q8p_wave_nc2_l2(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 2, 1, 2);
    }
)
ACE_KERNEL(ace_q8p_wave_nc3_l2,
    void ace_q8p_wave_nc3_l2(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 3, 1, 2);
    }
)
ACE_KERNEL(ace_q8p_wave_nc4_l2,
    void ace_q8p_wave_nc4_l2(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 4, 1, 2);
    }
)
ACE_KERNEL(ace_q8p_wave_nc5_l2,
    void ace_q8p_wave_nc5_l2(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 5, 1, 2);
    }
)
ACE_KERNEL(ace_q8p_wave_nc6_l2,
    void ace_q8p_wave_nc6_l2(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 6, 1, 2);
    }
)
ACE_KERNEL(ace_q8p_wave_nc7_l2,
    void ace_q8p_wave_nc7_l2(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 7, 1, 2);
    }
)
ACE_KERNEL(ace_q8p_wave_nc8_l2,
    void ace_q8p_wave_nc8_l2(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 8, 1, 2);
    }
)
ACE_KERNEL(ace_q8p_wave_nc1_l4,
    void ace_q8p_wave_nc1_l4(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 1, 1, 4);
    }
)
ACE_KERNEL(ace_q8p_wave_nc2_l4,
    void ace_q8p_wave_nc2_l4(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 2, 1, 4);
    }
)
ACE_KERNEL(ace_q8p_wave_nc3_l4,
    void ace_q8p_wave_nc3_l4(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 3, 1, 4);
    }
)
ACE_KERNEL(ace_q8p_wave_nc4_l4,
    void ace_q8p_wave_nc4_l4(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 4, 1, 4);
    }
)
ACE_KERNEL(ace_q8p_wave_nc5_l4,
    void ace_q8p_wave_nc5_l4(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 5, 1, 4);
    }
)
ACE_KERNEL(ace_q8p_wave_nc6_l4,
    void ace_q8p_wave_nc6_l4(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 6, 1, 4);
    }
)
ACE_KERNEL(ace_q8p_wave_nc7_l4,
    void ace_q8p_wave_nc7_l4(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 7, 1, 4);
    }
)
ACE_KERNEL(ace_q8p_wave_nc8_l4,
    void ace_q8p_wave_nc8_l4(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 8, 1, 4);
    }
)
ace_kernel_t strata_ace_get_mmvq_q8_0_q8_1(void) { return _ace_get_ace_mmvq_q8_0_q8_1(); }
ace_kernel_t strata_ace_get_rdna2_f16_to_f32(void) { return _ace_get_ace_rdna2_f16_to_f32(); }
ace_kernel_t strata_ace_get_rdna2_bf16_to_f32(void) { return _ace_get_ace_rdna2_bf16_to_f32(); }
ace_kernel_t strata_ace_get_swiglu_entries(void) { return _ace_get_ace_swiglu_entries(); }
ace_kernel_t strata_ace_get_copy_i32(void) { return _ace_get_ace_copy_i32(); }
ace_kernel_t strata_ace_get_quantize_q8_1(void) { return _ace_get_ace_quantize_q8_1(); }
ace_kernel_t strata_ace_get_quantize_q8_1_i32(void) { return _ace_get_ace_quantize_q8_1_i32(); }
ace_kernel_t strata_ace_get_gate(void) { return _ace_get_ace_gate(); }
ace_kernel_t strata_ace_get_sigmoid_scale_rows_vec4(void) { return _ace_get_ace_sigmoid_scale_rows_vec4(); }
ace_kernel_t strata_ace_get_broadcast(void) { return _ace_get_ace_broadcast(); }
ace_kernel_t strata_ace_get_post(void) { return _ace_get_ace_post(); }
ace_kernel_t strata_ace_get_swiglu_il(void) { return _ace_get_ace_swiglu_il(); }
/* swiglu_q8_1_entries_kernel (iq_kernels.cu:3727)：SwiGLU + q8_1 量化，仅处理
 * [grp_start[0], grp_start[*n_groups]) 范围。SwiGLU 乘积独立舍入、q8_1_store 逐位一致；
 * n_ff 为 32 倍数且 lo/hi 为 n_ff 倍数、stride=GRID_X*BSIZE_X 为 32 倍数，
 * 故同一 warp 的 32 lane 恒落在同一 32 元素块，XOR 归约与原生 warp_sum/warp_max 一致。 */
ACE_KERNEL(ace_swiglu_q8_1_entries,
    void ace_swiglu_q8_1_entries(const float* gate, const float* up, const int* grp_start,
                                 const int* n_groups, int n_ff, unsigned char* hq) {
        const long long lo = (long long)grp_start[0] * n_ff;
        const long long hi = (long long)grp_start[*n_groups] * n_ff;
        const long long stride = (long long)GRID_X * BSIZE_X;
        for (long long i = lo + (long long)BID_X * BSIZE_X + LID_X; i < hi; i += stride) {
            const float xi = strata_ace_swiglu_q8_1(gate[i], up[i]);
            const float amax = strata_ace_warp_max_xor(kabs(xi));
            const float sum = strata_ace_warp_sum_xor(xi);
            const float d = strata_ace_q8_1_finite(amax / 127.0f);
            const int q = strata_ace_q8_1_quant(xi, d, amax);
            const long long ib = i >> 5;
            const long long iqs = i & 31;
            unsigned char* blk = hq + ib * 36;
            blk[4 + iqs] = (unsigned char)(signed char)q;
            if (iqs == 0) {
                const unsigned int ds = strata_ace_q8_1_ds(d, sum);
                blk[0] = (unsigned char)(ds & 0xffu);
                blk[1] = (unsigned char)((ds >> 8) & 0xffu);
                blk[2] = (unsigned char)((ds >> 16) & 0xffu);
                blk[3] = (unsigned char)((ds >> 24) & 0xffu);
            }
        }
    }
)

ace_kernel_t strata_ace_get_native_swiglu_quantize_q8_1(void) { return _ace_get_ace_native_swiglu_quantize_q8_1(); }
ace_kernel_t strata_ace_get_swiglu_q8_1_entries(void) { return _ace_get_ace_swiglu_q8_1_entries(); }
ace_kernel_t strata_ace_get_dequant_q8_0_packed_h16(void) { return _ace_get_ace_dequant_q8_0_packed_h16(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc1_l2(void) { return _ace_get_ace_q8p_wave_nc1_l2(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc2_l2(void) { return _ace_get_ace_q8p_wave_nc2_l2(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc3_l2(void) { return _ace_get_ace_q8p_wave_nc3_l2(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc4_l2(void) { return _ace_get_ace_q8p_wave_nc4_l2(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc5_l2(void) { return _ace_get_ace_q8p_wave_nc5_l2(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc6_l2(void) { return _ace_get_ace_q8p_wave_nc6_l2(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc7_l2(void) { return _ace_get_ace_q8p_wave_nc7_l2(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc8_l2(void) { return _ace_get_ace_q8p_wave_nc8_l2(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc1_l4(void) { return _ace_get_ace_q8p_wave_nc1_l4(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc2_l4(void) { return _ace_get_ace_q8p_wave_nc2_l4(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc3_l4(void) { return _ace_get_ace_q8p_wave_nc3_l4(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc4_l4(void) { return _ace_get_ace_q8p_wave_nc4_l4(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc5_l4(void) { return _ace_get_ace_q8p_wave_nc5_l4(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc6_l4(void) { return _ace_get_ace_q8p_wave_nc6_l4(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc7_l4(void) { return _ace_get_ace_q8p_wave_nc7_l4(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc8_l4(void) { return _ace_get_ace_q8p_wave_nc8_l4(); }
ACE_KERNEL(ace_i8_tiles,
    void ace_i8_tiles(const int* grp_start, const int* n_groups, int bm, int* tile_off) {
        ACE_SHARED(int, s, 256);
        const int ng = *n_groups;
        const int tid = LID_X;
        const int per = (ng + 255) / 256;
        const int g0 = (ng < tid * per) ? ng : (tid * per);
        const int g1 = (ng < g0 + per) ? ng : (g0 + per);
        int sum = 0;
        for (int g = g0; g < g1; ++g) sum += (grp_start[g + 1] - grp_start[g] + bm - 1) / bm;
        s[tid] = sum;
        BARRIER();
        for (int o = 1; o < 256; o <<= 1) {
            const int v = (tid >= o) ? s[tid - o] : 0;
            BARRIER();
            s[tid] += v;
            BARRIER();
        }
        int run = s[tid] - sum;
        for (int g = g0; g < g1; ++g) {
            tile_off[g] = run;
            run += (grp_start[g + 1] - grp_start[g] + bm - 1) / bm;
        }
        if (tid == 255) tile_off[ng] = s[255];
    }
)

ACE_KERNEL(ace_i8_quantize,
    void ace_i8_quantize(const float* x, unsigned char* y, long long n) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= n) return;
        const float xi = x[i];
        float amax = kabs(xi);
        for (int o = 16; o > 0; o >>= 1)
            amax = kmax(amax, strata_ace_shfl_xor(amax, o));
        const float d_inv = 127.0f / amax;
        const long long ib = i / 32;
        const int iqs = (int)(i % 32);
        unsigned char* b = y + ib * 36;
        const int code = (amax == 0.0f) ? 0 : (int)roundf(xi * d_inv);
        b[4 + iqs] = (unsigned char)(signed char)code;
        if (iqs == 0) {
            union { float f; unsigned int u; } cv;
            cv.f = (amax == 0.0f) ? 0.0f : (1.0f / d_inv);
            b[0] = (unsigned char)(cv.u & 0xffu);
            b[1] = (unsigned char)((cv.u >> 8) & 0xffu);
            b[2] = (unsigned char)((cv.u >> 16) & 0xffu);
            b[3] = (unsigned char)((cv.u >> 24) & 0xffu);
        }
    }
)

ace_kernel_t strata_ace_get_i8_tiles(void) { return _ace_get_ace_i8_tiles(); }
ace_kernel_t strata_ace_get_i8_quantize(void) { return _ace_get_ace_i8_quantize(); }
ACE_KERNEL(ace_dequant_flat_h16,
    void ace_dequant_flat_h16(int ty, const void* vx, unsigned short* y, const float* scale) {
        const long long i = (long long)BID_X;
        const int tid = LID_X;
        unsigned short* dst = y + i * 256;
        strata_ace_dequant_f16(ty, (const unsigned char*)vx, i, dst, tid);
        if (scale) {
            BARRIER();
            const float sc = strata_ace_u32_as_f32(strata_ace_ld_u32((const unsigned char*)scale));
            for (int k = 0; k < 8; ++k) {
                const int j = tid * 8 + k;
                dst[j] = (unsigned short)k_f32_to_f16(k_f16_to_f32(dst[j]) * sc);
            }
        }
    }
)

ACE_KERNEL(ace_dequant_gu_h16,
    void ace_dequant_gu_h16(int ty, const void* gate, const void* up, long long per_row,
                            unsigned short* y, const float* tail) {
        const long long i = (long long)BID_X;
        const int parity = BID_Y;
        const long long r = i / per_row;
        const long long c = i % per_row;
        unsigned short* dst = y + ((2 * r + parity) * per_row + c) * 256;
        strata_ace_dequant_f16(ty, (const unsigned char*)(parity ? up : gate), i, dst, LID_X);
        if (tail) {
            BARRIER();
            const float sc = strata_ace_u32_as_f32(strata_ace_ld_u32((const unsigned char*)tail + (parity ? 4u : 0u)));
            for (int k = 0; k < 8; ++k) {
                const int j = LID_X * 8 + k;
                dst[j] = (unsigned short)k_f32_to_f16(k_f16_to_f32(dst[j]) * sc);
            }
        }
    }
)

ace_kernel_t strata_ace_get_dequant_flat_h16(void) { return _ace_get_ace_dequant_flat_h16(); }
ace_kernel_t strata_ace_get_dequant_gu_h16(void) { return _ace_get_ace_dequant_gu_h16(); }

/* 9m：to_bf16 / gr_norm_rs 的 prompt_f16 路径（act16=hf_sat）+ q8p_repack +
 * conv_residual_batch + gdn_conv_commit_layers */
ACE_KERNEL(ace_q8p_repack,
    void ace_q8p_repack(const unsigned char* src, signed char* qs,
                        unsigned short* d, long long count) {
        const long long b = (long long)BID_X * BSIZE_X + LID_X;
        if (b >= count) return;
        const unsigned char* sb = src + b * 34;
        unsigned short* o = (unsigned short*)(qs + b * 32);
        for (int i = 0; i < 16; ++i) o[i] = strata_ace_ld_u16(sb + 2 + 2 * i);
        d[b] = strata_ace_ld_u16(sb);
    }
)

ace_kernel_t strata_ace_get_q8p_repack(void) { return _ace_get_ace_q8p_repack(); }

/* 9q：embed_rows_kernel（iq_kernels.cu:6557，token embedding 反量化到 fp32）。
 * grid=(n_embd/256, n_tok)，block=32；每 block 经 dq_dispatch<float> 处理一个 256 元素
 * 超块。ty 仅放行 Q4_K/Q5_K/Q6_K/IQ4_XS（Qwen4 生产 token embedding 为 Q5_K）。 */
ACE_KERNEL(ace_embed_rows,
    void ace_embed_rows(int ty, const unsigned char* table, unsigned long row_bytes,
                        const int* tokens, long long n_embd, float* y) {
        const int t = BID_Y;
        const long long b = BID_X;
        const unsigned char* row = table + (size_t)tokens[t] * row_bytes;
        strata_ace_embed_f32(ty, row, b, y + (size_t)t * (size_t)n_embd + b * 256, LID_X);
    }
)
ace_kernel_t strata_ace_get_embed_rows(void) { return _ace_get_ace_embed_rows(); }

/* 9x：native_mmvq_wave_kernel<SmallTraits<Q80Block,8>, 7, 1>（gfx906 wave64 的
 * Q8_0 7-column GEMV，native_mmvq.cu:3685 实例）。Q80Block { half d; int8_t qs[32]; }
 * 34B；Q81Block { half2 ds; int8_t qs[32]; } 36B。每 64-lane wave 负责一行 7 列，
 * 每 lane 载入 2 个相邻的 4B 权重字与 2 个激活字，两个 k_dot4_i8 链（与原
 * STRATA_DP4A 顺序一致）后 d0*d1*(float)sumi 累加；末尾 64-lane XOR 归约
 * （32-lane 后端回退 32 子组归约）。 */
ACE_KERNEL(ace_mmvq_wave_q80_nc7_r1,
    void ace_mmvq_wave_q80_nc7_r1(const unsigned char* w, const unsigned char* x,
                                  float* y, int n_in, int n_out) {
        const int lane = (int)(LID_X & 63);
        const int row0 = (int)(BID_X * 4 + (LID_X >> 6));
        if (row0 >= n_out) return;
        const int blocks_per_row = n_in / 32;
        const int x_stride = n_in / 32;
        const int kqs = 2 * (lane % 4);
        float tmp[7];
        for (int j = 0; j < 7; ++j) tmp[j] = 0.0f;
        for (int kbx = lane / 4; kbx < blocks_per_row; kbx += 16) {
            const int kby = kbx;
            const unsigned char* wb = w + ((long long)row0 * blocks_per_row + kbx) * 34;
            int v0 = (int)strata_ace_ld_u32(wb + 2 + 4 * (kqs + 0));
            int v1 = (int)strata_ace_ld_u32(wb + 2 + 4 * (kqs + 1));
            const float d0 = k_f16_to_f32(strata_ace_ld_u16(wb));
            for (int j = 0; j < 7; ++j) {
                const unsigned char* xb = x + ((long long)j * x_stride + kby) * 36;
                int sumi = 0;
                const int u0 = (int)strata_ace_ld_u32(xb + 4 + 4 * (kqs + 0));
                const int u1 = (int)strata_ace_ld_u32(xb + 4 + 4 * (kqs + 1));
                sumi = k_dot4_i8(v0, u0, sumi);
                sumi = k_dot4_i8(v1, u1, sumi);
                const float d1 = k_f16_to_f32(strata_ace_ld_u16(xb));
                tmp[j] += d0 * d1 * (float)sumi;
            }
        }
        for (int j = 0; j < 7; ++j) {
            float v = tmp[j];
            if (k_wave_size() >= 64) {
                for (int off = 32; off > 0; off >>= 1)
                    v += k_shuffle_xor_w(v, off, 64);
            } else {
                v = k_subgroup_reduce_sum(v, 32);
            }
            if (lane == 0) y[(long long)j * n_out + row0] = v;
        }
    }
)
ace_kernel_t strata_ace_get_mmvq_wave_q80_nc7_r1(void) { return _ace_get_ace_mmvq_wave_q80_nc7_r1(); }
