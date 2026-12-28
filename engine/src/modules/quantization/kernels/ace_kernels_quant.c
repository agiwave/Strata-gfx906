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
        unsigned b = strata_ace_f32_bits(k_f16_to_f32(in[i]));
        if ((b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) != 0u) b |= 0x00400000u;
        out[i] = strata_ace_u32_as_f32(b);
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
        const unsigned long long in_addr = (unsigned long long)(unsigned long)qs |
                                           (unsigned long long)cols;
        const unsigned long long out_addr = (unsigned long long)(unsigned long)out |
                                            (unsigned long long)(ld * 2) |
                                            (unsigned long long)(gi * 64);
        if ((in_addr & 7ULL) == 0ULL && (out_addr & 15ULL) == 0ULL) {
            const unsigned int w0 = strata_ace_ld_u32(qp);
            const unsigned int w1 = strata_ace_ld_u32(qp + 4);
            unsigned short h0;
            unsigned short h1;
            unsigned short h2;
            unsigned short h3;
            unsigned short h4;
            unsigned short h5;
            unsigned short h6;
            unsigned short h7;
            h0 = k_f32_to_f16((float)(int)(signed char)(w0 & 0xFFu) * d);
            h1 = k_f32_to_f16((float)(int)(signed char)((w0 >> 8) & 0xFFu) * d);
            h2 = k_f32_to_f16((float)(int)(signed char)((w0 >> 16) & 0xFFu) * d);
            h3 = k_f32_to_f16((float)(int)(signed char)((w0 >> 24) & 0xFFu) * d);
            h4 = k_f32_to_f16((float)(int)(signed char)(w1 & 0xFFu) * d);
            h5 = k_f32_to_f16((float)(int)(signed char)((w1 >> 8) & 0xFFu) * d);
            h6 = k_f32_to_f16((float)(int)(signed char)((w1 >> 16) & 0xFFu) * d);
            h7 = k_f32_to_f16((float)(int)(signed char)((w1 >> 24) & 0xFFu) * d);
            const unsigned int u0 = (unsigned int)h0 | ((unsigned int)h1 << 16);
            const unsigned int u1 = (unsigned int)h2 | ((unsigned int)h3 << 16);
            const unsigned int u2 = (unsigned int)h4 | ((unsigned int)h5 << 16);
            const unsigned int u3 = (unsigned int)h6 | ((unsigned int)h7 << 16);
            k_vstore4u_a(dst, 0, u0, u1, u2, u3);
        } else {
            for (int k = 0; k < 8; ++k) {
                const int q = (int)(signed char)qp[k];
                dst[k] = k_f32_to_f16((float)q * d);
            }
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
ACE_KERNEL(ace_q8p_smem_nc2_l2,
    void ace_q8p_smem_nc2_l2(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        ACE_SHARED(unsigned int, sq, 2 * 32 * 8);
        ACE_SHARED(float, sd, 2 * 32);
        strata_ace_q8p_wave_smem(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 2, 1, 2, sq, sd);
    }
)
ACE_KERNEL(ace_q8p_smem_nc3_l2,
    void ace_q8p_smem_nc3_l2(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        ACE_SHARED(unsigned int, sq, 3 * 32 * 8);
        ACE_SHARED(float, sd, 3 * 32);
        strata_ace_q8p_wave_smem(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 3, 1, 2, sq, sd);
    }
)
ACE_KERNEL(ace_q8p_smem_nc4_l2,
    void ace_q8p_smem_nc4_l2(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        ACE_SHARED(unsigned int, sq, 4 * 32 * 8);
        ACE_SHARED(float, sd, 4 * 32);
        strata_ace_q8p_wave_smem(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 4, 1, 2, sq, sd);
    }
)
ACE_KERNEL(ace_q8p_smem_nc5_l2,
    void ace_q8p_smem_nc5_l2(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        ACE_SHARED(unsigned int, sq, 5 * 32 * 8);
        ACE_SHARED(float, sd, 5 * 32);
        strata_ace_q8p_wave_smem(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 5, 1, 2, sq, sd);
    }
)
ACE_KERNEL(ace_q8p_smem_nc6_l2,
    void ace_q8p_smem_nc6_l2(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        ACE_SHARED(unsigned int, sq, 6 * 32 * 8);
        ACE_SHARED(float, sd, 6 * 32);
        strata_ace_q8p_wave_smem(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 6, 1, 2, sq, sd);
    }
)
ACE_KERNEL(ace_q8p_smem_nc7_l2,
    void ace_q8p_smem_nc7_l2(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        ACE_SHARED(unsigned int, sq, 7 * 32 * 8);
        ACE_SHARED(float, sd, 7 * 32);
        strata_ace_q8p_wave_smem(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 7, 1, 2, sq, sd);
    }
)
ACE_KERNEL(ace_q8p_smem_nc8_l2,
    void ace_q8p_smem_nc8_l2(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        ACE_SHARED(unsigned int, sq, 8 * 32 * 8);
        ACE_SHARED(float, sd, 8 * 32);
        strata_ace_q8p_wave_smem(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 8, 1, 2, sq, sd);
    }
)
ACE_KERNEL(ace_q8p_smem_nc2_l4,
    void ace_q8p_smem_nc2_l4(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        ACE_SHARED(unsigned int, sq, 2 * 16 * 8);
        ACE_SHARED(float, sd, 2 * 16);
        strata_ace_q8p_wave_smem(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 2, 1, 4, sq, sd);
    }
)
ACE_KERNEL(ace_q8p_smem_nc3_l4,
    void ace_q8p_smem_nc3_l4(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        ACE_SHARED(unsigned int, sq, 3 * 16 * 8);
        ACE_SHARED(float, sd, 3 * 16);
        strata_ace_q8p_wave_smem(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 3, 1, 4, sq, sd);
    }
)
ACE_KERNEL(ace_q8p_smem_nc4_l4,
    void ace_q8p_smem_nc4_l4(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        ACE_SHARED(unsigned int, sq, 4 * 16 * 8);
        ACE_SHARED(float, sd, 4 * 16);
        strata_ace_q8p_wave_smem(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 4, 1, 4, sq, sd);
    }
)
ACE_KERNEL(ace_q8p_smem_nc5_l4,
    void ace_q8p_smem_nc5_l4(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        ACE_SHARED(unsigned int, sq, 5 * 16 * 8);
        ACE_SHARED(float, sd, 5 * 16);
        strata_ace_q8p_wave_smem(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 5, 1, 4, sq, sd);
    }
)
ACE_KERNEL(ace_q8p_smem_nc6_l4,
    void ace_q8p_smem_nc6_l4(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        ACE_SHARED(unsigned int, sq, 6 * 16 * 8);
        ACE_SHARED(float, sd, 6 * 16);
        strata_ace_q8p_wave_smem(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 6, 1, 4, sq, sd);
    }
)
ACE_KERNEL(ace_q8p_smem_nc7_l4,
    void ace_q8p_smem_nc7_l4(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        ACE_SHARED(unsigned int, sq, 7 * 16 * 8);
        ACE_SHARED(float, sd, 7 * 16);
        strata_ace_q8p_wave_smem(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 7, 1, 4, sq, sd);
    }
)
ACE_KERNEL(ace_q8p_smem_nc8_l4,
    void ace_q8p_smem_nc8_l4(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        ACE_SHARED(unsigned int, sq, 8 * 16 * 8);
        ACE_SHARED(float, sd, 8 * 16);
        strata_ace_q8p_wave_smem(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 8, 1, 4, sq, sd);
    }
)
ace_kernel_t strata_ace_get_q8p_smem_nc2_l2(void) { return _ace_get_ace_q8p_smem_nc2_l2(); }
ace_kernel_t strata_ace_get_q8p_smem_nc3_l2(void) { return _ace_get_ace_q8p_smem_nc3_l2(); }
ace_kernel_t strata_ace_get_q8p_smem_nc4_l2(void) { return _ace_get_ace_q8p_smem_nc4_l2(); }
ace_kernel_t strata_ace_get_q8p_smem_nc5_l2(void) { return _ace_get_ace_q8p_smem_nc5_l2(); }
ace_kernel_t strata_ace_get_q8p_smem_nc6_l2(void) { return _ace_get_ace_q8p_smem_nc6_l2(); }
ace_kernel_t strata_ace_get_q8p_smem_nc7_l2(void) { return _ace_get_ace_q8p_smem_nc7_l2(); }
ace_kernel_t strata_ace_get_q8p_smem_nc8_l2(void) { return _ace_get_ace_q8p_smem_nc8_l2(); }
ace_kernel_t strata_ace_get_q8p_smem_nc2_l4(void) { return _ace_get_ace_q8p_smem_nc2_l4(); }
ace_kernel_t strata_ace_get_q8p_smem_nc3_l4(void) { return _ace_get_ace_q8p_smem_nc3_l4(); }
ace_kernel_t strata_ace_get_q8p_smem_nc4_l4(void) { return _ace_get_ace_q8p_smem_nc4_l4(); }
ace_kernel_t strata_ace_get_q8p_smem_nc5_l4(void) { return _ace_get_ace_q8p_smem_nc5_l4(); }
ace_kernel_t strata_ace_get_q8p_smem_nc6_l4(void) { return _ace_get_ace_q8p_smem_nc6_l4(); }
ace_kernel_t strata_ace_get_q8p_smem_nc7_l4(void) { return _ace_get_ace_q8p_smem_nc7_l4(); }
ace_kernel_t strata_ace_get_q8p_smem_nc8_l4(void) { return _ace_get_ace_q8p_smem_nc8_l4(); }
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

/* i8_expert 预填充专家内核（i8_expert.cuh:566 i8_kernel / :940 i8b_kernel）。
 * 覆盖 Qwen4 UD-Q4_K_XL 实际使用的格式 T=12(Q4_K)/13(Q5_K)/14(Q6_K)/23(IQ4_XS)，
 * GU 与 TM 来自适配器。NR 变体与常规 TM=2 输出逐位一致，直接复用常规路径。 */
/* prefill i8 专家内核：按 (FT, GU, TM, NR) 编译期特化。
 * 与原生 i8_kernel<T, GU, TM, NR> 的线程映射、展开、LDS 向量访存逐位一致；
 * 编译期常量消除所有格式/几何运行期分支，数组全驻留寄存器。 */
#define STRATA_ACE_I8_DEFINE(NAME, FT_C, GU_C, TM_C, NR_C) \
ACE_KERNEL(NAME, \
    typedef struct { \
        const unsigned long long* __restrict__ grp_ptr; \
        const int* __restrict__ grp_start; \
        const int* n_groups; \
        const int* tile_off; \
        const int* __restrict__ ent_idx; \
        const unsigned char* __restrict__ A; \
        unsigned char* hq; \
        float* __restrict__ out; \
        long long n_embd; \
        long long n_ff; \
        unsigned long long gu_row; \
        unsigned long long d_row; \
        unsigned long long up_off; \
        unsigned long long down_off; \
        int bisect; \
        int ft; \
        int gu; \
        int tm; \
    } strata_ace_i8_t; \
    void NAME(strata_ace_i8_t a) { \
        ACE_SHARED(unsigned int, s_w, 2 * 64 * 36); \
        ACE_SHARED(unsigned int, s_a, 2 * (16 * TM_C) * 36); \
        ACE_SHARED(unsigned int, s_r, 2 * 64 * 20); \
        ACE_SHARED(float, s_ad, 2 * (16 * TM_C) * 4); \
        ACE_SHARED(float, s_as, 2 * (16 * TM_C) * 4); \
        ACE_SHARED(int, s_src, 16 * TM_C); \
        const int FT = FT_C; \
        const int GU = GU_C; \
        const int TM = TM_C; \
        const int NR = NR_C; \
        const int BM = 16 * TM; \
        const int SZW = 64 * 36; \
        const int SZA = BM * 36; \
        const int SZR = 64 * 20; \
        const int SZD = BM * 4; \
        const int tid = LID_X; \
        const int tx = tid & 15; \
        const int ty = tid >> 4; \
        const int ng = a.n_groups[0]; \
        const int ti = BID_X; \
        if (ti >= a.tile_off[ng]) return; \
        int lo = 0; \
        int hi = ng - 1; \
        while (lo < hi) { \
            const int mid = (lo + hi + 1) >> 1; \
            if (a.tile_off[mid] <= ti) lo = mid; \
            else hi = mid - 1; \
        } \
        const int g = lo; \
        const int e_lo = a.grp_start[g] + (ti - a.tile_off[g]) * BM; \
        const int e_hi = (a.grp_start[g + 1] < e_lo + BM) ? a.grp_start[g + 1] : (e_lo + BM); \
        const int nv = e_hi - e_lo; \
        const unsigned char* blob = (const unsigned char*)(size_t)a.grp_ptr[g]; \
        const int K = (GU != 0) ? (int)a.n_embd : (int)a.n_ff; \
        const int ns = K / 128; \
        const unsigned long long wrb = (GU != 0) ? a.gu_row : a.d_row; \
        if (tid < BM) \
            s_src[tid] = (e_lo + tid < e_hi) ? ((GU != 0) ? a.ent_idx[e_lo + tid] : e_lo + tid) : -1; \
        BARRIER(); \
        const int wr = tid >> 2; \
        const int wp = tid & 3; \
        unsigned long long row_off; \
        if (GU != 0) \
            row_off = (wr >= 32 ? a.up_off : 0ull) + (unsigned long long)(BID_Y * 32 + (wr & 31)) * wrb; \
        else \
            row_off = a.down_off + (unsigned long long)(BID_Y * 64 + wr) * wrb; \
        const unsigned char* abase = a.A; \
        const int a_thr = (tid < 4 * BM) ? 1 : 0; \
        unsigned long long a_vo = 0; \
        if (a_thr) { \
            const int src = s_src[tid >> 2]; \
            a_vo = (unsigned long long)(src >= 0 ? src : 0) * (unsigned long long)((K / 32) * 36) + \
                   (unsigned long long)(tid & 3) * 36ull; \
        } \
        auto sb_of = [&](const unsigned int (&r)[20], int j) -> unsigned int { \
            const int jw = j >> 2; \
            const unsigned int ww = (jw == 0) ? r[9] : ((jw == 1) ? r[10] : r[11]); \
            return (ww >> (8 * (j & 3))) & 255u; \
        }; \
        auto load_w = [&](int st, unsigned int (&r)[20]) { \
            const int bi = st >> 1; \
            const int par = st & 1; \
            const int ib = 4 * par + wp; \
            if (FT == 12 || FT == 13) { \
                const unsigned int BB = (FT == 12) ? 144u : 176u; \
                const unsigned int QS = (FT == 12) ? 16u : 48u; \
                const unsigned char* b = blob + (unsigned long long)bi * BB + row_off; \
                const unsigned char* q = b + QS + 32 * (ib >> 1); \
                for (int k = 0; k < 8; ++k) r[k] = strata_ace_ld_u32(q + 4 * k); \
                r[8] = strata_ace_ld_u32(b); \
                r[9] = strata_ace_ld_u32(b + 4); \
                r[10] = strata_ace_ld_u32(b + 8); \
                r[11] = strata_ace_ld_u32(b + 12); \
                if (FT == 13) { \
                    for (int k = 0; k < 8; ++k) r[12 + k] = strata_ace_ld_u32(b + 16 + 4 * k); \
                } \
            } else if (FT == 14) { \
                const unsigned char* b = blob + (unsigned long long)bi * 210u + row_off; \
                const int h = ib >> 2; \
                const int k4 = ib & 3; \
                const unsigned char* ql = b + 64 * h + 32 * (k4 & 1); \
                const unsigned char* qh = b + 128 + 32 * h; \
                for (int k = 0; k < 8; ++k) { \
                    r[k] = strata_ace_ld_u32(ql + 4 * k); \
                    r[8 + k] = strata_ace_ld_u32(qh + 4 * k); \
                } \
                r[16] = (unsigned int)strata_ace_ld_u16(b + 192 + 2 * ib); \
                r[17] = (unsigned int)strata_ace_ld_u16(b + 208); \
            } else { \
                const unsigned char* p = blob + \
                    (unsigned long long)(bi * 136u + 8u + 64u * (unsigned int)par) + row_off + 16 * wp; \
                r[0] = strata_ace_ld_u32(p); \
                r[1] = strata_ace_ld_u32(p + 4); \
                r[2] = strata_ace_ld_u32(p + 8); \
                r[3] = strata_ace_ld_u32(p + 12); \
                r[4] = strata_ace_ld_u32(blob + (unsigned long long)bi * 136u + row_off); \
                r[5] = strata_ace_ld_u32(blob + (unsigned long long)bi * 136u + 4u + row_off); \
            } \
        }; \
        auto load_a = [&](int st, unsigned int (&ar)[9]) { \
            if (a_thr) { \
                const unsigned char* p = abase + (unsigned long long)st * 144ull + a_vo; \
                for (int k = 0; k < 9; ++k) ar[k] = strata_ace_ld_u32(p + 4 * k); \
            } \
        }; \
        auto store_w = [&](int b, int st, const unsigned int (&r)[20]) { \
            unsigned int w[20]; \
            unsigned int q[8]; \
            int m0 = 0; \
            int m1 = 0; \
            float base = 0.0f; \
            float minv = 0.0f; \
            const int ib = (st * 4 + wp) & 7; \
            if (FT == 12 || FT == 13) { \
                unsigned int sc; \
                unsigned int m; \
                if (ib < 4) { \
                    sc = sb_of(r, ib) & 63u; \
                    m = sb_of(r, ib + 4) & 63u; \
                } else { \
                    sc = (sb_of(r, ib + 4) & 15u) | ((sb_of(r, ib - 4) >> 6) << 4); \
                    m = (sb_of(r, ib + 4) >> 4) | ((sb_of(r, ib) >> 6) << 4); \
                } \
                for (int k = 0; k < 8; ++k) w[k] = r[k]; \
                if (FT == 12) { \
                    w[8] = r[8]; \
                    w[9] = sc | (m << 8); \
                } else { \
                    for (int k = 0; k < 8; ++k) w[8 + k] = r[12 + k]; \
                    w[16] = r[8]; \
                    w[17] = sc | (m << 8); \
                } \
                for (int k = 0; k < 8; ++k) { \
                    unsigned int v = (w[k] >> (4 * (ib & 1))) & 0x0f0f0f0fu; \
                    if (FT == 13) v |= ((w[8 + k] >> ib) & 0x01010101u) << 4; \
                    q[k] = v; \
                } \
                const int D = (FT == 12) ? 8 : 16; \
                m0 = (int)(w[D + 1] & 255u); \
                m1 = m0; \
                base = k_f16_to_f32((unsigned short)(w[D] & 0xffffu)); \
                minv = -k_f16_to_f32((unsigned short)(w[D] >> 16)) * (float)(w[D + 1] >> 8); \
            } else if (FT == 14) { \
                for (int k = 0; k < 16; ++k) w[k] = r[k]; \
                w[16] = r[16]; \
                w[17] = r[17]; \
                const int k4 = ib & 3; \
                for (int k = 0; k < 8; ++k) { \
                    const unsigned int lo = (w[k] >> (4 * (k4 >> 1))) & 0x0f0f0f0fu; \
                    const unsigned int hi = ((w[8 + k] >> (2 * k4)) & 0x03030303u) << 4; \
                    q[k] = ((((lo | hi) | 0x80808080u) - 0x20202020u) ^ 0x80808080u); \
                } \
                m0 = (int)(signed char)(w[16] & 255u); \
                m1 = (int)(signed char)((w[16] >> 8) & 255u); \
                base = k_f16_to_f32((unsigned short)(w[17] & 0xffffu)); \
                minv = 0.0f; \
            } else { \
                const int sh = 4 * (ib & 1) + 8 * (ib >> 1); \
                const unsigned int ls = ((r[5] >> sh) & 15u) | (((r[4] >> (16 + 2 * ib)) & 3u) << 4); \
                w[0] = r[0]; \
                w[1] = r[1]; \
                w[2] = r[2]; \
                w[3] = r[3]; \
                w[4] = (r[4] & 0xffffu) | (ls << 16); \
                for (int k = 0; k < 4; ++k) { \
                    unsigned int lo; \
                    unsigned int hi; \
                    strata_ace_iq4xs_pair(w[k], &lo, &hi); \
                    q[k] = lo; \
                    q[4 + k] = hi; \
                } \
                m0 = (int)(w[4] >> 16) - 32; \
                m1 = m0; \
                base = k_f16_to_f32((unsigned short)(w[4] & 0xffffu)); \
                minv = 0.0f; \
            } \
            unsigned int* dst = s_w + b * SZW + wr * 36 + wp * 8; \
            k_vstore4u_a(dst, 0, q[0], q[1], q[2], q[3]); \
            k_vstore4u_a(dst, 1, q[4], q[5], q[6], q[7]); \
            unsigned int* rr = s_r + b * SZR + wr * 20 + wp * 4; \
            k_vstore4u_a(rr, 0, (unsigned int)m0, (unsigned int)m1, \
                       strata_ace_f32_bits(base), strata_ace_f32_bits(minv)); \
        }; \
        auto store_a = [&](int b, const unsigned int (&ar)[9]) { \
            if (a_thr) { \
                const int row = tid >> 2; \
                const int blk = tid & 3; \
                const int base = b * SZA + row * 36 + blk * 8; \
                k_vstore4u_a(s_a + base, 0, ar[1], ar[2], ar[3], ar[4]); \
                k_vstore4u_a(s_a + base, 1, ar[5], ar[6], ar[7], ar[8]); \
                s_ad[b * SZD + tid] = strata_ace_u32_as_f32(ar[0]); \
                if (FT == 12 || FT == 13) { \
                    int sum = k_dot4_i8((int)ar[1], 0x01010101, 0); \
                    for (int k = 2; k < 9; ++k) sum = k_dot4_i8((int)ar[k], 0x01010101, sum); \
                    s_as[b * SZD + tid] = strata_ace_u32_as_f32(ar[0]) * (float)sum; \
                } \
            } \
        }; \
        const int NJ = (NR != 0) ? 2 * TM : TM; \
        const int NI = (NR != 0) ? 2 : 4; \
        const int half = ty >> 3; \
        const int ey = ty & 7; \
        float acc[8][4]; \
        for (int j = 0; j < 8; ++j) { \
            for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f; \
        } \
        unsigned int wraw[20]; \
        unsigned int ar[9]; \
        for (int k = 0; k < 9; ++k) ar[k] = 0; \
        load_w(0, wraw); \
        load_a(0, ar); \
        store_w(0, 0, wraw); \
        store_a(0, ar); \
        BARRIER(); \
        for (int st = 0; st < ns; ++st) { \
            const int b = st & 1; \
            if (st + 1 < ns) { \
                load_w(st + 1, wraw); \
                load_a(st + 1, ar); \
            } \
            const unsigned int* W = s_w + b * SZW; \
            const unsigned int* Ab = s_a + b * SZA; \
            const unsigned int* Rb = s_r + b * SZR; \
            const float* Db = s_ad + b * SZD; \
            const float* Sb = s_as + b * SZD; \
            if (NR != 0) { \
                for (int blk = 0; blk < 4; ++blk) { \
                    unsigned int rc[2][4]; \
                    unsigned int wv0[2][4]; \
                    unsigned int wv1[2][4]; \
                    for (int i = 0; i < 2; ++i) { \
                        const int row = tx + 16 * (2 * half + i); \
                        k_vload4u_a(Rb, row * 5 + blk, rc[i][0], rc[i][1], rc[i][2], rc[i][3]); \
                        k_vload4u_a(W, row * 9 + blk * 2, wv0[i][0], wv0[i][1], wv0[i][2], wv0[i][3]); \
                        k_vload4u_a(W, row * 9 + blk * 2 + 1, wv1[i][0], wv1[i][1], wv1[i][2], wv1[i][3]); \
                    } \
                    for (int j = 0; j < NJ; ++j) { \
                        if (8 * j >= nv) break; \
                        { \
                            const int arow = ey + 8 * j; \
                            const float ax = Db[arow * 4 + blk]; \
                            unsigned int a0[4]; \
                            unsigned int a1[4]; \
                            k_vload4u_a(Ab, arow * 9 + blk * 2, a0[0], a0[1], a0[2], a0[3]); \
                            k_vload4u_a(Ab, arow * 9 + blk * 2 + 1, a1[0], a1[1], a1[2], a1[3]); \
                            for (int i = 0; i < 2; ++i) { \
                                int s0 = k_dot4_i8((int)wv0[i][0], (int)a0[0], 0); \
                                s0 = k_dot4_i8((int)wv0[i][1], (int)a0[1], s0); \
                                s0 = k_dot4_i8((int)wv0[i][2], (int)a0[2], s0); \
                                s0 = k_dot4_i8((int)wv0[i][3], (int)a0[3], s0); \
                                int t; \
                                if (FT == 14) { \
                                    int s1 = k_dot4_i8((int)wv1[i][0], (int)a1[0], 0); \
                                    s1 = k_dot4_i8((int)wv1[i][1], (int)a1[1], s1); \
                                    s1 = k_dot4_i8((int)wv1[i][2], (int)a1[2], s1); \
                                    s1 = k_dot4_i8((int)wv1[i][3], (int)a1[3], s1); \
                                    t = strata_ace_mul24(s1, (int)rc[i][1]) + strata_ace_mul24(s0, (int)rc[i][0]); \
                                } else { \
                                    s0 = k_dot4_i8((int)wv1[i][0], (int)a1[0], s0); \
                                    s0 = k_dot4_i8((int)wv1[i][1], (int)a1[1], s0); \
                                    s0 = k_dot4_i8((int)wv1[i][2], (int)a1[2], s0); \
                                    s0 = k_dot4_i8((int)wv1[i][3], (int)a1[3], s0); \
                                    t = strata_ace_mul24(s0, (int)rc[i][0]); \
                                } \
                                const float scale = strata_ace_fmul_rn(strata_ace_u32_as_f32(rc[i][2]), ax); \
                                acc[j][i] = k_fma((float)t, scale, acc[j][i]); \
                                if (FT == 12 || FT == 13) \
                                    acc[j][i] = k_fma(strata_ace_u32_as_f32(rc[i][3]), Sb[arow * 4 + blk], acc[j][i]); \
                            } \
                        } \
                    } \
                } \
            } else { \
                for (int blk = 0; blk < 4; ++blk) { \
                    unsigned int rc[4][4]; \
                    unsigned int wv0[4][4]; \
                    unsigned int wv1[4][4]; \
                    for (int i = 0; i < 4; ++i) { \
                        const int row = tx + 16 * i; \
                        k_vload4u_a(Rb, row * 5 + blk, rc[i][0], rc[i][1], rc[i][2], rc[i][3]); \
                        k_vload4u_a(W, row * 9 + blk * 2, wv0[i][0], wv0[i][1], wv0[i][2], wv0[i][3]); \
                        k_vload4u_a(W, row * 9 + blk * 2 + 1, wv1[i][0], wv1[i][1], wv1[i][2], wv1[i][3]); \
                    } \
                    for (int j = 0; j < TM; ++j) { \
                        if (16 * j >= nv) break; \
                        { \
                            const int arow = ty + 16 * j; \
                            const float ax = Db[arow * 4 + blk]; \
                            unsigned int a0[4]; \
                            unsigned int a1[4]; \
                            k_vload4u_a(Ab, arow * 9 + blk * 2, a0[0], a0[1], a0[2], a0[3]); \
                            k_vload4u_a(Ab, arow * 9 + blk * 2 + 1, a1[0], a1[1], a1[2], a1[3]); \
                            for (int i = 0; i < 4; ++i) { \
                                int s0 = k_dot4_i8((int)wv0[i][0], (int)a0[0], 0); \
                                s0 = k_dot4_i8((int)wv0[i][1], (int)a0[1], s0); \
                                s0 = k_dot4_i8((int)wv0[i][2], (int)a0[2], s0); \
                                s0 = k_dot4_i8((int)wv0[i][3], (int)a0[3], s0); \
                                int t; \
                                if (FT == 14) { \
                                    int s1 = k_dot4_i8((int)wv1[i][0], (int)a1[0], 0); \
                                    s1 = k_dot4_i8((int)wv1[i][1], (int)a1[1], s1); \
                                    s1 = k_dot4_i8((int)wv1[i][2], (int)a1[2], s1); \
                                    s1 = k_dot4_i8((int)wv1[i][3], (int)a1[3], s1); \
                                    t = strata_ace_mul24(s1, (int)rc[i][1]) + strata_ace_mul24(s0, (int)rc[i][0]); \
                                } else { \
                                    s0 = k_dot4_i8((int)wv1[i][0], (int)a1[0], s0); \
                                    s0 = k_dot4_i8((int)wv1[i][1], (int)a1[1], s0); \
                                    s0 = k_dot4_i8((int)wv1[i][2], (int)a1[2], s0); \
                                    s0 = k_dot4_i8((int)wv1[i][3], (int)a1[3], s0); \
                                    t = strata_ace_mul24(s0, (int)rc[i][0]); \
                                } \
                                const float scale = strata_ace_fmul_rn(strata_ace_u32_as_f32(rc[i][2]), ax); \
                                acc[j][i] = k_fma((float)t, scale, acc[j][i]); \
                                if (FT == 12 || FT == 13) \
                                    acc[j][i] = k_fma(strata_ace_u32_as_f32(rc[i][3]), Sb[arow * 4 + blk], acc[j][i]); \
                            } \
                        } \
                    } \
                } \
            } \
            if (st + 1 < ns) { \
                store_w(b ^ 1, st + 1, wraw); \
                store_a(b ^ 1, ar); \
            } \
            BARRIER(); \
        } \
        if (NR != 0) { \
            if (GU != 0) { \
                float* ex = (float*)s_w; \
                for (int j = 0; j < NJ; ++j) { \
                    if (8 * j >= nv) continue; \
                    if (half == 1) { \
                        const int idx = ((j * 8 + ey) * 16 + tx) * 2; \
                        ex[idx] = acc[j][0]; \
                        ex[idx + 1] = acc[j][1]; \
                    } \
                } \
                BARRIER(); \
                if (half == 0) { \
                    const int nb = (int)(a.n_ff / 32); \
                    for (int j = 0; j < NJ; ++j) { \
                        if (8 * j >= nv) break; \
                        { \
                            const int e = e_lo + ey + 8 * j; \
                            const int idx = ((j * 8 + ey) * 16 + tx) * 2; \
                            const float u0 = ex[idx]; \
                            const float u1 = ex[idx + 1]; \
                            const float g0 = acc[j][0]; \
                            const float g1 = acc[j][1]; \
                            const float h0 = (g0 / (1.0f + strata_ace_exp_fast(-g0))) * u0; \
                            const float h1 = (g1 / (1.0f + strata_ace_exp_fast(-g1))) * u1; \
                            float amax = fmaxf(fabsf(h0), fabsf(h1)); \
                            for (int o = 8; o > 0; o >>= 1) \
                                amax = fmaxf(amax, strata_ace_shfl_xor(amax, o)); \
                            if (e < e_hi) { \
                                const float d_inv = 127.0f / amax; \
                                const int c0 = (amax == 0.0f) ? 0 : (int)roundf(h0 * d_inv); \
                                const int c1 = (amax == 0.0f) ? 0 : (int)roundf(h1 * d_inv); \
                                unsigned char* hb = a.hq + ((size_t)e * nb + BID_Y) * 36; \
                                hb[4 + tx] = (unsigned char)c0; \
                                hb[4 + tx + 16] = (unsigned char)c1; \
                                if (tx == 0) { \
                                    const unsigned int bits = (amax == 0.0f) ? 0u : strata_ace_f32_bits(1.0f / d_inv); \
                                    strata_ace_st_u32(hb, bits); \
                                } \
                            } \
                        } \
                    } \
                } \
            } else { \
                for (int j = 0; j < NJ; ++j) { \
                    { \
                        const int e = e_lo + ey + 8 * j; \
                        if (e < e_hi) { \
                            float* o = a.out + (size_t)a.ent_idx[e] * (size_t)a.n_embd + \
                                       (size_t)BID_Y * 64 + tx + 32 * half; \
                            o[0] = acc[j][0]; \
                            o[16] = acc[j][1]; \
                        } \
                    } \
                } \
            } \
        } else { \
            if (GU != 0) { \
                const int nb = (int)(a.n_ff / 32); \
                for (int j = 0; j < TM; ++j) { \
                    if (16 * j >= nv) continue; \
                    { \
                        const int e = e_lo + ty + 16 * j; \
                        const float g0 = acc[j][0]; \
                        const float g1 = acc[j][1]; \
                        const float h0 = (g0 / (1.0f + strata_ace_exp_fast(-g0))) * acc[j][2]; \
                        const float h1 = (g1 / (1.0f + strata_ace_exp_fast(-g1))) * acc[j][3]; \
                        float amax = fmaxf(fabsf(h0), fabsf(h1)); \
                        for (int o = 8; o > 0; o >>= 1) \
                            amax = fmaxf(amax, strata_ace_shfl_xor(amax, o)); \
                        if (e < e_hi) { \
                            const float d_inv = 127.0f / amax; \
                            const int c0 = (amax == 0.0f) ? 0 : (int)roundf(h0 * d_inv); \
                            const int c1 = (amax == 0.0f) ? 0 : (int)roundf(h1 * d_inv); \
                            unsigned char* hb = a.hq + ((size_t)e * nb + BID_Y) * 36; \
                            hb[4 + tx] = (unsigned char)c0; \
                            hb[4 + tx + 16] = (unsigned char)c1; \
                            if (tx == 0) { \
                                const unsigned int bits = (amax == 0.0f) ? 0u : strata_ace_f32_bits(1.0f / d_inv); \
                                strata_ace_st_u32(hb, bits); \
                            } \
                        } \
                    } \
                } \
            } else { \
                for (int j = 0; j < TM; ++j) { \
                    { \
                        const int e = e_lo + ty + 16 * j; \
                        if (e < e_hi) { \
                            float* o = a.out + (size_t)a.ent_idx[e] * (size_t)a.n_embd + \
                                       (size_t)BID_Y * 64 + tx; \
                            o[0] = acc[j][0]; \
                            o[16] = acc[j][1]; \
                            o[32] = acc[j][2]; \
                            o[48] = acc[j][3]; \
                        } \
                    } \
                } \
            } \
        } \
    } \
)

#define STRATA_ACE_I8_DEF_NR(T, GU, TM) \
STRATA_ACE_I8_DEFINE(ace_i8_t##T##_gu##GU##_tm##TM##_nr0, T, GU, TM, 0) \
STRATA_ACE_I8_DEFINE(ace_i8_t##T##_gu##GU##_tm##TM##_nr1, T, GU, TM, 1)
#define STRATA_ACE_I8_DEF_TM(T, GU) \
STRATA_ACE_I8_DEF_NR(T, GU, 2) \
STRATA_ACE_I8_DEF_NR(T, GU, 3) \
STRATA_ACE_I8_DEF_NR(T, GU, 4)
#define STRATA_ACE_I8_DEF_GU(T) \
STRATA_ACE_I8_DEF_TM(T, 0) \
STRATA_ACE_I8_DEF_TM(T, 1)
STRATA_ACE_I8_DEF_GU(12)
STRATA_ACE_I8_DEF_GU(13)
STRATA_ACE_I8_DEF_GU(14)
STRATA_ACE_I8_DEF_GU(23)

#define STRATA_ACE_I8_GETTER(NAME) \
ace_kernel_t strata_ace_get_##NAME(void) { return _ace_get_ace_##NAME(); }
#define STRATA_ACE_I8_GET_NR(T, GU, TM) \
STRATA_ACE_I8_GETTER(i8_t##T##_gu##GU##_tm##TM##_nr0) \
STRATA_ACE_I8_GETTER(i8_t##T##_gu##GU##_tm##TM##_nr1)
#define STRATA_ACE_I8_GET_TM(T, GU) \
STRATA_ACE_I8_GET_NR(T, GU, 2) \
STRATA_ACE_I8_GET_NR(T, GU, 3) \
STRATA_ACE_I8_GET_NR(T, GU, 4)
#define STRATA_ACE_I8_GET_GU(T) \
STRATA_ACE_I8_GET_TM(T, 0) \
STRATA_ACE_I8_GET_TM(T, 1)
STRATA_ACE_I8_GET_GU(12)
STRATA_ACE_I8_GET_GU(13)
STRATA_ACE_I8_GET_GU(14)
STRATA_ACE_I8_GET_GU(23)

/* i8b 预填充专家内核：按 (FT, GU) 编译期特化生成 8 个版本。
 * 原生 i8b_kernel<T, GU> 的模板常量改为字面量生成进 ACE 内核源码，
 * 配合循环展开与数组引用（寄存器驻留）避免局部内存溢出，与原生逐位一致。 */
#define STRATA_ACE_I8B_DEFINE(NAME, FT_C, GU_C) \
ACE_KERNEL(NAME, \
    typedef struct { \
        const unsigned long long* __restrict__ grp_ptr; \
        const int* __restrict__ grp_start; \
        const int* n_groups; \
        const int* tile_off; \
        const int* __restrict__ ent_idx; \
        const unsigned char* __restrict__ A; \
        unsigned char* hq; \
        float* __restrict__ out; \
        long long n_embd; \
        long long n_ff; \
        unsigned long long gu_row; \
        unsigned long long d_row; \
        unsigned long long up_off; \
        unsigned long long down_off; \
        int bisect; \
        int ft; \
        int gu; \
        int tm; \
    } strata_ace_i8b_t; \
    void NAME(strata_ace_i8b_t a) { \
        ACE_SHARED(unsigned int, s_w, 2 * 128 * 20); \
        ACE_SHARED(unsigned int, s_a, 2 * 128 * 20); \
        ACE_SHARED(unsigned int, s_r, 2 * 2 * 128 * 4); \
        ACE_SHARED(float, s_ad, 2 * 2 * 128); \
        ACE_SHARED(float, s_as, 2 * 2 * 128); \
        ACE_SHARED(int, s_src, 128); \
        const int FT = FT_C; \
        const int GU = GU_C; \
        const int tid = LID_X; \
        const int lane = tid & 31; \
        const int wave = tid >> 5; \
        const int ng = a.n_groups[0]; \
        const int ti = BID_X; \
        if (ti >= a.tile_off[ng]) return; \
        int lo = 0; \
        int hi = ng - 1; \
        while (lo < hi) { \
            const int mid = (lo + hi + 1) >> 1; \
            if (a.tile_off[mid] <= ti) lo = mid; \
            else hi = mid - 1; \
        } \
        const int g = lo; \
        const int e_lo = a.grp_start[g] + (ti - a.tile_off[g]) * 128; \
        const int e_hi = (a.grp_start[g + 1] < e_lo + 128) ? a.grp_start[g + 1] : (e_lo + 128); \
        const int nv = e_hi - e_lo; \
        const unsigned char* blob = (const unsigned char*)(size_t)a.grp_ptr[g]; \
        const int K = (GU != 0) ? (int)a.n_embd : (int)a.n_ff; \
        const int ns = K / 64; \
        const unsigned long long wrb = (GU != 0) ? a.gu_row : a.d_row; \
        if (tid < 128) \
            s_src[tid] = (e_lo + tid < e_hi) ? ((GU != 0) ? a.ent_idx[e_lo + tid] : e_lo + tid) : -1; \
        BARRIER(); \
        const int wr = tid >> 1; \
        const int wp = tid & 1; \
        unsigned long long row_off; \
        if (GU != 0) \
            row_off = (wr >= 64 ? a.up_off : 0ull) + (unsigned long long)(BID_Y * 64 + (wr & 63)) * wrb; \
        else \
            row_off = a.down_off + (unsigned long long)(BID_Y * 128 + wr) * wrb; \
        const unsigned char* wrowb = blob + row_off; \
        const int ea = tid >> 1; \
        const int ba = tid & 1; \
        const unsigned char* abase = a.A; \
        unsigned long long a_vo; \
        { \
            const int src = s_src[ea]; \
            a_vo = (unsigned long long)(src >= 0 ? src : 0) * (unsigned long long)((K / 32) * 36) + \
                   (unsigned long long)ba * 36ull; \
        } \
        auto sb_of = [&](const unsigned int (&r)[20], int j) -> unsigned int { \
            const int jw = j >> 2; \
            const unsigned int ww = (jw == 0) ? r[9] : ((jw == 1) ? r[10] : r[11]); \
            return (ww >> (8 * (j & 3))) & 255u; \
        }; \
        auto load_w = [&](int st, unsigned int (&r)[20]) { \
            const int sb = 2 * st + wp; \
            const int bi = sb >> 3; \
            const int ib = sb & 7; \
            if (FT == 12 || FT == 13) { \
                const unsigned int BB = (FT == 12) ? 144u : 176u; \
                const unsigned int QS = (FT == 12) ? 16u : 48u; \
                const unsigned char* b = wrowb + (unsigned long long)bi * BB; \
                const unsigned char* q = b + QS + 32 * (ib >> 1); \
                for (int k = 0; k < 8; ++k) r[k] = strata_ace_ld_u32(q + 4 * k); \
                r[8] = strata_ace_ld_u32(b); \
                r[9] = strata_ace_ld_u32(b + 4); \
                r[10] = strata_ace_ld_u32(b + 8); \
                r[11] = strata_ace_ld_u32(b + 12); \
                if (FT == 13) { \
                    for (int k = 0; k < 8; ++k) r[12 + k] = strata_ace_ld_u32(b + 16 + 4 * k); \
                } \
            } else if (FT == 14) { \
                const unsigned char* b = wrowb + (unsigned long long)bi * 210u; \
                const int h = ib >> 2; \
                const int k4 = ib & 3; \
                const unsigned char* ql = b + 64 * h + 32 * (k4 & 1); \
                const unsigned char* qh = b + 128 + 32 * h; \
                for (int k = 0; k < 8; ++k) { \
                    r[k] = strata_ace_ld_u32(ql + 4 * k); \
                    r[8 + k] = strata_ace_ld_u32(qh + 4 * k); \
                } \
                r[16] = (unsigned int)strata_ace_ld_u16(b + 192 + 2 * ib); \
                r[17] = (unsigned int)strata_ace_ld_u16(b + 208); \
            } else { \
                const unsigned char* b = wrowb + (unsigned long long)bi * 136u; \
                r[0] = strata_ace_ld_u32(b + 8 + 16 * ib); \
                r[1] = strata_ace_ld_u32(b + 12 + 16 * ib); \
                r[2] = strata_ace_ld_u32(b + 16 + 16 * ib); \
                r[3] = strata_ace_ld_u32(b + 20 + 16 * ib); \
                r[4] = strata_ace_ld_u32(b); \
                r[5] = strata_ace_ld_u32(b + 4); \
            } \
        }; \
        auto load_a = [&](int st, unsigned int (&ar)[9]) { \
            const unsigned char* p = abase + (unsigned long long)st * 72ull + a_vo; \
            for (int k = 0; k < 9; ++k) ar[k] = strata_ace_ld_u32(p + 4 * k); \
        }; \
        auto store_w = [&](int b, int st, const unsigned int (&r)[20]) { \
            unsigned int w[20]; \
            unsigned int q[8]; \
            int m0 = 0; \
            int m1 = 0; \
            float base = 0.0f; \
            float minv = 0.0f; \
            const int ib = (2 * st + wp) & 7; \
            if (FT == 12 || FT == 13) { \
                unsigned int sc; \
                unsigned int m; \
                if (ib < 4) { \
                    sc = sb_of(r, ib) & 63u; \
                    m = sb_of(r, ib + 4) & 63u; \
                } else { \
                    sc = (sb_of(r, ib + 4) & 15u) | ((sb_of(r, ib - 4) >> 6) << 4); \
                    m = (sb_of(r, ib + 4) >> 4) | ((sb_of(r, ib) >> 6) << 4); \
                } \
                for (int k = 0; k < 8; ++k) w[k] = r[k]; \
                if (FT == 12) { \
                    w[8] = r[8]; \
                    w[9] = sc | (m << 8); \
                } else { \
                    for (int k = 0; k < 8; ++k) w[8 + k] = r[12 + k]; \
                    w[16] = r[8]; \
                    w[17] = sc | (m << 8); \
                } \
                for (int k = 0; k < 8; ++k) { \
                    unsigned int v = (w[k] >> (4 * (ib & 1))) & 0x0f0f0f0fu; \
                    if (FT == 13) v |= ((w[8 + k] >> ib) & 0x01010101u) << 4; \
                    q[k] = v; \
                } \
                const int D = (FT == 12) ? 8 : 16; \
                m0 = (int)(w[D + 1] & 255u); \
                m1 = m0; \
                base = k_f16_to_f32((unsigned short)(w[D] & 0xffffu)); \
                minv = -k_f16_to_f32((unsigned short)(w[D] >> 16)) * (float)(w[D + 1] >> 8); \
            } else if (FT == 14) { \
                for (int k = 0; k < 16; ++k) w[k] = r[k]; \
                w[16] = r[16]; \
                w[17] = r[17]; \
                const int k4 = ib & 3; \
                for (int k = 0; k < 8; ++k) { \
                    const unsigned int lo = (w[k] >> (4 * (k4 >> 1))) & 0x0f0f0f0fu; \
                    const unsigned int hi = ((w[8 + k] >> (2 * k4)) & 0x03030303u) << 4; \
                    q[k] = ((((lo | hi) | 0x80808080u) - 0x20202020u) ^ 0x80808080u); \
                } \
                m0 = (int)(signed char)(w[16] & 255u); \
                m1 = (int)(signed char)((w[16] >> 8) & 255u); \
                base = k_f16_to_f32((unsigned short)(w[17] & 0xffffu)); \
                minv = 0.0f; \
            } else { \
                const int sh = 4 * (ib & 1) + 8 * (ib >> 1); \
                const unsigned int ls = ((r[5] >> sh) & 15u) | (((r[4] >> (16 + 2 * ib)) & 3u) << 4); \
                w[0] = r[0]; \
                w[1] = r[1]; \
                w[2] = r[2]; \
                w[3] = r[3]; \
                w[4] = (r[4] & 0xffffu) | (ls << 16); \
                for (int k = 0; k < 4; ++k) { \
                    unsigned int lo; \
                    unsigned int hi; \
                    strata_ace_iq4xs_pair(w[k], &lo, &hi); \
                    q[k] = lo; \
                    q[4 + k] = hi; \
                } \
                m0 = (int)(w[4] >> 16) - 32; \
                m1 = m0; \
                base = k_f16_to_f32((unsigned short)(w[4] & 0xffffu)); \
                minv = 0.0f; \
            } \
            unsigned int* dst = s_w + b * 2560 + wr * 20 + wp * 8; \
            k_vstore4u_a(dst, 0, q[0], q[1], q[2], q[3]); \
            k_vstore4u_a(dst, 1, q[4], q[5], q[6], q[7]); \
            unsigned int* rr = s_r + b * 1024 + (wp * 128 + wr) * 4; \
            k_vstore4u_a(rr, 0, (unsigned int)m0, (unsigned int)m1, \
                       strata_ace_f32_bits(base), strata_ace_f32_bits(minv)); \
        }; \
        auto store_a = [&](int b, const unsigned int (&ar)[9]) { \
            const int base = b * 2560 + ea * 20 + ba * 8; \
            k_vstore4u_a(s_a + base, 0, ar[1], ar[2], ar[3], ar[4]); \
            k_vstore4u_a(s_a + base, 1, ar[5], ar[6], ar[7], ar[8]); \
            const int idx = b * 256 + ba * 128 + ea; \
            s_ad[idx] = strata_ace_u32_as_f32(ar[0]); \
            if (FT == 12 || FT == 13) { \
                int sum = k_dot4_i8((int)ar[1], 0x01010101, 0); \
                for (int k = 2; k < 9; ++k) sum = k_dot4_i8((int)ar[k], 0x01010101, sum); \
                s_as[idx] = strata_ace_u32_as_f32(ar[0]) * (float)sum; \
            } \
        }; \
        float acc[16][4]; \
        for (int j = 0; j < 16; ++j) { \
            for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f; \
        } \
        unsigned int wraw[20]; \
        unsigned int ar[9]; \
        load_w(0, wraw); \
        load_a(0, ar); \
        store_w(0, 0, wraw); \
        store_a(0, ar); \
        BARRIER(); \
        const int ebase = 16 * wave; \
        for (int st = 0; st < ns; ++st) { \
            const int b = st & 1; \
            if (st + 1 < ns) { \
                load_w(st + 1, wraw); \
                load_a(st + 1, ar); \
            } \
            const unsigned int* W = s_w + b * 2560; \
            const unsigned int* Ab = s_a + b * 2560; \
            const unsigned int* Rb = s_r + b * 1024; \
            const float* Db = s_ad + b * 256; \
            const float* Sb = s_as + b * 256; \
            for (int blk = 0; blk < 2; ++blk) { \
                unsigned int rc[4][4]; \
                unsigned int wv0[4][4]; \
                unsigned int wv1[4][4]; \
                for (int i = 0; i < 4; ++i) { \
                    const int row = lane + 32 * i; \
                    k_vload4u_a(Rb, blk * 128 + row, rc[i][0], rc[i][1], rc[i][2], rc[i][3]); \
                    k_vload4u_a(W + row * 20, blk * 2, wv0[i][0], wv0[i][1], wv0[i][2], wv0[i][3]); \
                    k_vload4u_a(W + row * 20, blk * 2 + 1, wv1[i][0], wv1[i][1], wv1[i][2], wv1[i][3]); \
                } \
                for (int j = 0; j < 16; ++j) { \
                    if (ebase + j < nv) { \
                        const int e = ebase + j; \
                        const float ax = Db[blk * 128 + e]; \
                        unsigned int a0[4]; \
                        unsigned int a1[4]; \
                        k_vload4u_a(Ab + e * 20, blk * 2, a0[0], a0[1], a0[2], a0[3]); \
                        k_vload4u_a(Ab + e * 20, blk * 2 + 1, a1[0], a1[1], a1[2], a1[3]); \
                        for (int i = 0; i < 4; ++i) { \
                            int s0 = k_dot4_i8((int)wv0[i][0], (int)a0[0], 0); \
                            s0 = k_dot4_i8((int)wv0[i][1], (int)a0[1], s0); \
                            s0 = k_dot4_i8((int)wv0[i][2], (int)a0[2], s0); \
                            s0 = k_dot4_i8((int)wv0[i][3], (int)a0[3], s0); \
                            int t; \
                            if (FT == 14) { \
                                int s1 = k_dot4_i8((int)wv1[i][0], (int)a1[0], 0); \
                                s1 = k_dot4_i8((int)wv1[i][1], (int)a1[1], s1); \
                                s1 = k_dot4_i8((int)wv1[i][2], (int)a1[2], s1); \
                                s1 = k_dot4_i8((int)wv1[i][3], (int)a1[3], s1); \
                                t = strata_ace_mul24(s1, (int)rc[i][1]) + strata_ace_mul24(s0, (int)rc[i][0]); \
                            } else { \
                                s0 = k_dot4_i8((int)wv1[i][0], (int)a1[0], s0); \
                                s0 = k_dot4_i8((int)wv1[i][1], (int)a1[1], s0); \
                                s0 = k_dot4_i8((int)wv1[i][2], (int)a1[2], s0); \
                                s0 = k_dot4_i8((int)wv1[i][3], (int)a1[3], s0); \
                                t = strata_ace_mul24(s0, (int)rc[i][0]); \
                            } \
                            const float scale = strata_ace_fmul_rn(strata_ace_u32_as_f32(rc[i][2]), ax); \
                            acc[j][i] = k_fma((float)t, scale, acc[j][i]); \
                            if (FT == 12 || FT == 13) \
                                acc[j][i] = k_fma(strata_ace_u32_as_f32(rc[i][3]), Sb[blk * 128 + e], acc[j][i]); \
                        } \
                    } \
                } \
            } \
            if (st + 1 < ns) { \
                store_w(b ^ 1, st + 1, wraw); \
                store_a(b ^ 1, ar); \
            } \
            BARRIER(); \
        } \
        if (GU != 0) { \
            const int nb = (int)(a.n_ff / 32); \
            for (int j = 0; j < 16; ++j) { \
                if (ebase + j < nv) { \
                    const int e = e_lo + ebase + j; \
                    for (int half = 0; half < 2; ++half) { \
                        const float g0 = acc[j][half]; \
                        const float u0 = acc[j][2 + half]; \
                        const float h0 = (g0 / (1.0f + strata_ace_exp_fast(-g0))) * u0; \
                        float amax = fabsf(h0); \
                        for (int o = 16; o > 0; o >>= 1) \
                            amax = fmaxf(amax, strata_ace_shfl_xor(amax, o)); \
                        const float d_inv = 127.0f / amax; \
                        const int code = (amax == 0.0f) ? 0 : (int)roundf(h0 * d_inv); \
                        unsigned char* hb = a.hq + ((size_t)e * nb + 2 * BID_Y + half) * 36; \
                        hb[4 + lane] = (unsigned char)code; \
                        if (lane == 0) { \
                            const unsigned int bits = (amax == 0.0f) ? 0u : strata_ace_f32_bits(1.0f / d_inv); \
                            strata_ace_st_u32(hb, bits); \
                        } \
                    } \
                } \
            } \
        } else { \
            for (int j = 0; j < 16; ++j) { \
                if (ebase + j < nv) { \
                    const int e = e_lo + ebase + j; \
                    float* o = a.out + (size_t)a.ent_idx[e] * (size_t)a.n_embd + (size_t)BID_Y * 128 + lane; \
                    o[0] = acc[j][0]; \
                    o[32] = acc[j][1]; \
                    o[64] = acc[j][2]; \
                    o[96] = acc[j][3]; \
                } \
            } \
        } \
    } \
)

STRATA_ACE_I8B_DEFINE(ace_i8b_t12_gu0, 12, 0)
STRATA_ACE_I8B_DEFINE(ace_i8b_t12_gu1, 12, 1)
STRATA_ACE_I8B_DEFINE(ace_i8b_t13_gu0, 13, 0)
STRATA_ACE_I8B_DEFINE(ace_i8b_t13_gu1, 13, 1)
STRATA_ACE_I8B_DEFINE(ace_i8b_t14_gu0, 14, 0)
STRATA_ACE_I8B_DEFINE(ace_i8b_t14_gu1, 14, 1)
STRATA_ACE_I8B_DEFINE(ace_i8b_t23_gu0, 23, 0)
STRATA_ACE_I8B_DEFINE(ace_i8b_t23_gu1, 23, 1)

ace_kernel_t strata_ace_get_i8b_t12_gu0(void) { return _ace_get_ace_i8b_t12_gu0(); }
ace_kernel_t strata_ace_get_i8b_t12_gu1(void) { return _ace_get_ace_i8b_t12_gu1(); }
ace_kernel_t strata_ace_get_i8b_t13_gu0(void) { return _ace_get_ace_i8b_t13_gu0(); }
ace_kernel_t strata_ace_get_i8b_t13_gu1(void) { return _ace_get_ace_i8b_t13_gu1(); }
ace_kernel_t strata_ace_get_i8b_t14_gu0(void) { return _ace_get_ace_i8b_t14_gu0(); }
ace_kernel_t strata_ace_get_i8b_t14_gu1(void) { return _ace_get_ace_i8b_t14_gu1(); }
ace_kernel_t strata_ace_get_i8b_t23_gu0(void) { return _ace_get_ace_i8b_t23_gu0(); }
ace_kernel_t strata_ace_get_i8b_t23_gu1(void) { return _ace_get_ace_i8b_t23_gu1(); }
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

/* 9x：native_mmvq_wave_kernel<SmallTraits<Q80Block,8>, NCOLS, 1>（gfx906 wave64 的
 * Q8_0 GEMV，native_mmvq.cu:3685 实例）。Q80Block { half d; int8_t qs[32]; }
 * 34B；Q81Block { half2 ds; int8_t qs[32]; } 36B。每 64-lane wave 负责一行 NCOLS 列，
 * 每 lane 载入 2 个相邻的 4B 权重字与 2 个激活字，两个 k_dot4_i8 链（与原
 * STRATA_DP4A 顺序一致）后 d0*d1*(float)sumi 累加；末尾 64-lane XOR 归约。
 * 32-lane 后端（CUDA warp32）：一个 warp 负责一行，每个物理 lane 以交错步长
 * 覆盖逻辑 lane l 与 l+32 的块序列（tmp[0]/tmp[1]），最后 tmp[0]+tmp[1] 后再做
 * 32-lane XOR 归约，与 wave64 的 off=32,16,..,1 归约树逐位一致。 */
#define DEF_MMVQ_WAVE_Q80_R1(NC) \
ACE_KERNEL(ace_mmvq_wave_q80_nc##NC##_r1, \
    void ace_mmvq_wave_q80_nc##NC##_r1(const unsigned char* w, const unsigned char* x, \
                                       float* y, int n_in, int n_out) { \
        const int blocks_per_row = n_in / 32; \
        const int x_stride = n_in / 32; \
        if (k_wave_size() >= 64) { \
            const int lane = (int)(LID_X & 63); \
            const int row0 = (int)(BID_X * 4 + (LID_X >> 6)); \
            if (row0 >= n_out) return; \
            const int kqs = 2 * (lane % 4); \
            float tmp[NC]; \
            for (int j = 0; j < NC; ++j) tmp[j] = 0.0f; \
            for (int kbx = lane / 4; kbx < blocks_per_row; kbx += 16) { \
                const unsigned char* wb = w + ((long long)row0 * blocks_per_row + kbx) * 34; \
                int v0 = (int)strata_ace_ld_u32(wb + 2 + 4 * (kqs + 0)); \
                int v1 = (int)strata_ace_ld_u32(wb + 2 + 4 * (kqs + 1)); \
                const float d0 = k_f16_to_f32(strata_ace_ld_u16(wb)); \
                for (int j = 0; j < NC; ++j) { \
                    const unsigned char* xb = x + ((long long)j * x_stride + kbx) * 36; \
                    int sumi = 0; \
                    const int u0 = (int)strata_ace_ld_u32(xb + 4 + 4 * (kqs + 0)); \
                    const int u1 = (int)strata_ace_ld_u32(xb + 4 + 4 * (kqs + 1)); \
                    sumi = k_dot4_i8(v0, u0, sumi); \
                    sumi = k_dot4_i8(v1, u1, sumi); \
                    const float d1 = k_f16_to_f32(strata_ace_ld_u16(xb)); \
                    tmp[j] += d0 * d1 * (float)sumi; \
                } \
            } \
            for (int j = 0; j < NC; ++j) { \
                float v = tmp[j]; \
                for (int off = 32; off > 0; off >>= 1) \
                    v += k_shuffle_xor_w(v, off, 64); \
                if (lane == 0) y[(long long)j * n_out + row0] = v; \
            } \
            return; \
        } \
        const int lane = (int)(LID_X & 31); \
        const int row0 = (int)(BID_X * 8 + (LID_X >> 5)); \
        if (row0 >= n_out) return; \
        const int kqs = 2 * (lane % 4); \
        const int base = lane / 4; \
        float tmp[2][NC]; \
        for (int p = 0; p < 2; ++p) \
            for (int j = 0; j < NC; ++j) tmp[p][j] = 0.0f; \
        int pass = 0; \
        for (int kbx = base; kbx < blocks_per_row; kbx += 8, pass ^= 1) { \
            const unsigned char* wb = w + ((long long)row0 * blocks_per_row + kbx) * 34; \
            int v0 = (int)strata_ace_ld_u32(wb + 2 + 4 * (kqs + 0)); \
            int v1 = (int)strata_ace_ld_u32(wb + 2 + 4 * (kqs + 1)); \
            const float d0 = k_f16_to_f32(strata_ace_ld_u16(wb)); \
            for (int j = 0; j < NC; ++j) { \
                const unsigned char* xb = x + ((long long)j * x_stride + kbx) * 36; \
                int sumi = 0; \
                const int u0 = (int)strata_ace_ld_u32(xb + 4 + 4 * (kqs + 0)); \
                const int u1 = (int)strata_ace_ld_u32(xb + 4 + 4 * (kqs + 1)); \
                sumi = k_dot4_i8(v0, u0, sumi); \
                sumi = k_dot4_i8(v1, u1, sumi); \
                const float d1 = k_f16_to_f32(strata_ace_ld_u16(xb)); \
                tmp[pass][j] += d0 * d1 * (float)sumi; \
            } \
        } \
        for (int j = 0; j < NC; ++j) { \
            float v = tmp[0][j] + tmp[1][j]; \
            v = k_subgroup_reduce_sum(v, 32); \
            if (lane == 0) y[(long long)j * n_out + row0] = v; \
        } \
    } \
)
DEF_MMVQ_WAVE_Q80_R1(7)
ace_kernel_t strata_ace_get_mmvq_wave_q80_nc7_r1(void) { return _ace_get_ace_mmvq_wave_q80_nc7_r1(); }

DEF_MMVQ_WAVE_Q80_R1(1)
DEF_MMVQ_WAVE_Q80_R1(2)
DEF_MMVQ_WAVE_Q80_R1(3)
DEF_MMVQ_WAVE_Q80_R1(4)
DEF_MMVQ_WAVE_Q80_R1(5)
DEF_MMVQ_WAVE_Q80_R1(6)
DEF_MMVQ_WAVE_Q80_R1(8)
#undef DEF_MMVQ_WAVE_Q80_R1
ace_kernel_t strata_ace_get_mmvq_wave_q80_nc1_r1(void) { return _ace_get_ace_mmvq_wave_q80_nc1_r1(); }
ace_kernel_t strata_ace_get_mmvq_wave_q80_nc2_r1(void) { return _ace_get_ace_mmvq_wave_q80_nc2_r1(); }
ace_kernel_t strata_ace_get_mmvq_wave_q80_nc3_r1(void) { return _ace_get_ace_mmvq_wave_q80_nc3_r1(); }
ace_kernel_t strata_ace_get_mmvq_wave_q80_nc4_r1(void) { return _ace_get_ace_mmvq_wave_q80_nc4_r1(); }
ace_kernel_t strata_ace_get_mmvq_wave_q80_nc5_r1(void) { return _ace_get_ace_mmvq_wave_q80_nc5_r1(); }
ace_kernel_t strata_ace_get_mmvq_wave_q80_nc6_r1(void) { return _ace_get_ace_mmvq_wave_q80_nc6_r1(); }
ace_kernel_t strata_ace_get_mmvq_wave_q80_nc8_r1(void) { return _ace_get_ace_mmvq_wave_q80_nc8_r1(); }

/* ============================================================================
 * 运行时 ncols 的 wave MMVQ：非 Q8_0 的 9 种 GGUF 类型每类型一个内核（第 6 实参
 * ncols 按值传入），grid=(ceil(n_out/4))、block=256、无共享内存。各列相互独立，
 * 运行时 ncols 不改变每列的累加顺序（与 Q8_0 的编译期 NC 实例化同一语义）。
 *
 * lane 映射沿用 Q8_0 wave 内核的位一致归约：s = lane % SUBS 决定负责的块内子点积
 * （SUBS 整除 32），块索引 u 跨步 64/SUBS；32-lane 后端以交错步长 32/SUBS 的双 pass
 * tmp[0]/tmp[1] 覆盖逻辑 lane l 与 l+32 的块序列，tmp[0]+tmp[1] 后再做 32-lane 归约，
 * 与 wave64 的 XOR 蝶形 off=32,16,..,1 归约树逐位一致。
 *
 * 点积表达式由设备库 helper（strata_ace_dot_*）逐字对齐参考 native_mmvq.cu 的
 * small_q8_dot / q2_q8_dot / q3_q8_dot / q4/q5/q6/iq4xs 点积实现。
 * ============================================================================ */
#define DEF_MMVQ_DYN(NAME, SUBS, ELEMS, BYTES, IQS, DOT) \
ACE_KERNEL(NAME, \
    void NAME(const unsigned char* w, const unsigned char* x, float* y, \
              int n_in, int n_out, int ncols) { \
        const int blocks_per_row = n_in / (ELEMS); \
        const int x_stride = (n_in / 32) * 36; \
        if (k_wave_size() >= 64) { \
            const int lane = (int)(LID_X & 63); \
            const int row0 = (int)(BID_X * 4 + (LID_X >> 6)); \
            if (row0 >= n_out) return; \
            const int s = lane % (SUBS); \
            const int iqs = (IQS); \
            const int base = lane / (SUBS); \
            const unsigned char* wrow = w + (long long)row0 * blocks_per_row * (long long)(BYTES); \
            float tmp[16]; \
            for (int j = 0; j < ncols; ++j) tmp[j] = 0.0f; \
            for (int u = base; u < blocks_per_row; u += 64 / (SUBS)) { \
                for (int j = 0; j < ncols; ++j) { \
                    const unsigned char* xcol = x + (long long)j * x_stride; \
                    tmp[j] += DOT(wrow, xcol, u, iqs); \
                } \
            } \
            for (int j = 0; j < ncols; ++j) { \
                float v = tmp[j]; \
                for (int off = 32; off > 0; off >>= 1) \
                    v += k_shuffle_xor_w(v, off, 64); \
                if (lane == 0) y[(long long)j * n_out + row0] = v; \
            } \
            return; \
        } \
        const int lane = (int)(LID_X & 31); \
        const int row0 = (int)(BID_X * 8 + (LID_X >> 5)); \
        if (row0 >= n_out) return; \
        const int s = lane % (SUBS); \
        const int iqs = (IQS); \
        const int base = lane / (SUBS); \
        const unsigned char* wrow = w + (long long)row0 * blocks_per_row * (long long)(BYTES); \
        float tmp[2][16]; \
        for (int p = 0; p < 2; ++p) \
            for (int j = 0; j < ncols; ++j) tmp[p][j] = 0.0f; \
        int pass = 0; \
        for (int u = base; u < blocks_per_row; u += 32 / (SUBS), pass ^= 1) { \
            for (int j = 0; j < ncols; ++j) { \
                const unsigned char* xcol = x + (long long)j * x_stride; \
                tmp[pass][j] += DOT(wrow, xcol, u, iqs); \
            } \
        } \
        for (int j = 0; j < ncols; ++j) { \
            float v = tmp[0][j] + tmp[1][j]; \
            v = k_subgroup_reduce_sum(v, 32); \
            if (lane == 0) y[(long long)j * n_out + row0] = v; \
        } \
    } \
)

/* GGUF 类型 → (SUBS, 块元素数, 块字节数, iqs 映射, 点积 helper)：
 *   Q4_0/Q5_0/IQ4_NL：32 元素/块，2 个子点积（iqs=2s，各 16 元素）；
 *   Q3_K：256 元素/块，16 个子点积（iqs=s，各 16 元素）；
 *   Q4_K/Q5_K：256 元素/块，16 个子点积（iqs=2s，各 16 元素）；
 *   Q6_K：256 元素/块，32 个子点积（iqs=s，各 8 元素）；
 *   IQ4_XS：256 元素/块，8 个子点积（iqs=4s，各 32 元素）；
 *   Q2_0：64 元素/块，2 个子点积（iqs=s，各 32 元素）；
 *   Q5_1：32 元素/块，2 个子点积（iqs=2s，各 16 元素）；
 *   IQ2_XXS/IQ2_XS/IQ3_XXS/IQ3_S/IQ2_S：256 元素/块，8 个子点积（iqs=2s，各 32 元素）；
 *   IQ1_S/IQ1_M：256 元素/块，8 个子点积（iqs=s，各 32 元素）。 */
DEF_MMVQ_DYN(ace_mmvq_dyn_q4_0,   2,  32,  18, 2 * (s), strata_ace_dot_q40)
DEF_MMVQ_DYN(ace_mmvq_dyn_q5_0,   2,  32,  22, 2 * (s), strata_ace_dot_q50)
DEF_MMVQ_DYN(ace_mmvq_dyn_q3_k,   16, 256, 110, (s),    strata_ace_dot_q3k)
DEF_MMVQ_DYN(ace_mmvq_dyn_q4_k,   16, 256, 144, 2 * (s), strata_ace_dot_q4k)
DEF_MMVQ_DYN(ace_mmvq_dyn_q5_k,   16, 256, 176, 2 * (s), strata_ace_dot_q5k)
DEF_MMVQ_DYN(ace_mmvq_dyn_q6_k,   32, 256, 210, (s),    strata_ace_dot_q6k)
DEF_MMVQ_DYN(ace_mmvq_dyn_iq4_nl, 2,  32,  18, 2 * (s), strata_ace_dot_iq4nl)
DEF_MMVQ_DYN(ace_mmvq_dyn_iq4_xs, 8,  256, 136, 4 * (s), strata_ace_dot_iq4xs)
DEF_MMVQ_DYN(ace_mmvq_dyn_q2_0,   2,  64,  18, (s),    strata_ace_dot_q20)
DEF_MMVQ_DYN(ace_mmvq_dyn_q5_1,   2,  32,  24, 2 * (s), strata_ace_dot_q51)
DEF_MMVQ_DYN(ace_mmvq_dyn_iq2_xxs, 8, 256, 66, 2 * (s), strata_ace_dot_iq2xxs)
DEF_MMVQ_DYN(ace_mmvq_dyn_iq2_xs,  8, 256, 74, 2 * (s), strata_ace_dot_iq2xs)
DEF_MMVQ_DYN(ace_mmvq_dyn_iq3_xxs, 8, 256, 98, 2 * (s), strata_ace_dot_iq3xxs)
DEF_MMVQ_DYN(ace_mmvq_dyn_iq1_s,   8, 256, 50, (s),    strata_ace_dot_iq1s)
DEF_MMVQ_DYN(ace_mmvq_dyn_iq3_s,   8, 256, 110, 2 * (s), strata_ace_dot_iq3s)
DEF_MMVQ_DYN(ace_mmvq_dyn_iq2_s,   8, 256, 82, 2 * (s), strata_ace_dot_iq2s)
DEF_MMVQ_DYN(ace_mmvq_dyn_iq1_m,   8, 256, 56, (s),    strata_ace_dot_iq1m)
#undef DEF_MMVQ_DYN

ace_kernel_t strata_ace_get_mmvq_dyn_q4_0(void) { return _ace_get_ace_mmvq_dyn_q4_0(); }
ace_kernel_t strata_ace_get_mmvq_dyn_q5_0(void) { return _ace_get_ace_mmvq_dyn_q5_0(); }
ace_kernel_t strata_ace_get_mmvq_dyn_q3_k(void) { return _ace_get_ace_mmvq_dyn_q3_k(); }
ace_kernel_t strata_ace_get_mmvq_dyn_q4_k(void) { return _ace_get_ace_mmvq_dyn_q4_k(); }
ace_kernel_t strata_ace_get_mmvq_dyn_q5_k(void) { return _ace_get_ace_mmvq_dyn_q5_k(); }
ace_kernel_t strata_ace_get_mmvq_dyn_q6_k(void) { return _ace_get_ace_mmvq_dyn_q6_k(); }
ace_kernel_t strata_ace_get_mmvq_dyn_iq4_nl(void) { return _ace_get_ace_mmvq_dyn_iq4_nl(); }
ace_kernel_t strata_ace_get_mmvq_dyn_iq4_xs(void) { return _ace_get_ace_mmvq_dyn_iq4_xs(); }
ace_kernel_t strata_ace_get_mmvq_dyn_q2_0(void) { return _ace_get_ace_mmvq_dyn_q2_0(); }
ace_kernel_t strata_ace_get_mmvq_dyn_q5_1(void) { return _ace_get_ace_mmvq_dyn_q5_1(); }
ace_kernel_t strata_ace_get_mmvq_dyn_iq2_xxs(void) { return _ace_get_ace_mmvq_dyn_iq2_xxs(); }
ace_kernel_t strata_ace_get_mmvq_dyn_iq2_xs(void) { return _ace_get_ace_mmvq_dyn_iq2_xs(); }
ace_kernel_t strata_ace_get_mmvq_dyn_iq3_xxs(void) { return _ace_get_ace_mmvq_dyn_iq3_xxs(); }
ace_kernel_t strata_ace_get_mmvq_dyn_iq1_s(void) { return _ace_get_ace_mmvq_dyn_iq1_s(); }
ace_kernel_t strata_ace_get_mmvq_dyn_iq3_s(void) { return _ace_get_ace_mmvq_dyn_iq3_s(); }
ace_kernel_t strata_ace_get_mmvq_dyn_iq2_s(void) { return _ace_get_ace_mmvq_dyn_iq2_s(); }
ace_kernel_t strata_ace_get_mmvq_dyn_iq1_m(void) { return _ace_get_ace_mmvq_dyn_iq1_m(); }
