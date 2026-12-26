/* src/backends/ace/ace_kernels_gdn.c - Strata 推理算子的 ACE_KERNEL 移植（按功能域拆分）。
 * 本文件只含 ACE_KERNEL 与 getter，公共设备库统一由 ace_kernels.c 注入，
 * 保证跨翻译单元的 helper 注册顺序与单一文件实现完全一致。 */
#include "ace.h"
#include <math.h>

/* ============================================================================
 * GDN 递推 + 输出归一化（对齐 strata::kernels::gdn_step_norm_multi）
 *
 * 几何：grid=(h_v), block=(S, 4)（S=128，4 个 row-group，每线程 32 行 state 常驻寄存器）。
 * state[r][head][col] = state[r * h_v * S + head * S + col]；
 * h[t] = [q(S*h_k) | k(S*h_k) | v(S*h_v)]，C = 2*S*h_k + S*h_v；
 * gate/beta[t][head]，z[t][head*S+col]，gamma[col]，y[t][head*S+col]。
 * 每个 token：g=exp(gate)、kv=sum_r s[r]*k[r]、delta=(v-g*kv)*beta、
 * s[r]=g*s[r]+k[r]*delta、o=sum_r s[r]*q[r]，
 * oc=o*rsqrt(S)、scale=rsqrt(sum(oc^2)/S+eps)、y=oc*scale*gamma*sigmoid(z)。
 * ============================================================================ */
/* 参数顺序与 Strata 原生 gdn_step_norm_multi_kernel 的前 14 个参数逐位一致，
 * 因而 ACE 统一网关可直接零拷贝转发原生启动参数，无需任何参数重排。 */
ACE_KERNEL(ace_gdn_step_norm_multi,
    void ace_gdn_step_norm_multi(float* state, const float* h, int C,
                                 const float* gate, const float* beta, const float* z,
                                 const float* gamma, float eps, float* y,
                                 int h_k, int h_v, int n_tok_arg,
                                 const int* n_keep, int t_out_begin) {
        (void)n_keep;
        (void)t_out_begin;
        const int S = 128;
        const int pair_mode = 0;   /* STRATA_GDN_PAIR_GROUPED 关闭时的默认 head 配对 */
        const int col = LID_X;
        const int rg = LID_Y;
        const int head = BID_X;
        const int RPG = S / 4;
        const int qh = pair_mode ? (head / (h_v / h_k)) : (head % h_k);
        const int qk = S * h_k;
        const int value_dim = S * h_v;
        const int row_stride = h_v * S;

        ACE_SHARED(float, sk, 256);     /* sk[2][S] 双缓冲预取 */
        ACE_SHARED(float, sq, 256);
        ACE_SHARED(float, red_kv, 512);
        ACE_SHARED(float, red_o, 512);
        ACE_SHARED(float, wsum, 4);

        float* base = state + ((size_t)(rg * RPG) * h_v + head) * S + col;
        const float gam = (rg == 0) ? gamma[col] : 0.0f;
        float s[32];
        for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];

        if (rg == 0) sk[col] = h[qk + qh * S + col];
        else if (rg == 1) sq[col] = h[qh * S + col];

        for (int t = 0; t < n_tok_arg; ++t) {
            const int cur = t & 1;
            const int nxt = (t + 1) & 1;
            const float* ht = h + (size_t)t * C;
            BARRIER();
            if (t + 1 < n_tok_arg) {
                const float* ht_next = ht + C;
                if (rg == 0) sk[nxt * 128 + col] = ht_next[qk + qh * S + col];
                else if (rg == 1) sq[nxt * 128 + col] = ht_next[qh * S + col];
            }

            const float g = strata_ace_exp_fast(gate[(size_t)t * h_v + head]);
            float kv = 0.0f;
            for (int r = 0; r < RPG; ++r) kv = k_fma(s[r], sk[cur * 128 + rg * RPG + r], kv);
            red_kv[rg * 128 + col] = kv;
            BARRIER();
            const float kv_col = red_kv[col] + red_kv[S + col] +
                                 red_kv[2 * S + col] + red_kv[3 * S + col];
            const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t)t * h_v + head];

            float o = 0.0f;
            for (int r = 0; r < RPG; ++r) {
                s[r] = k_fma(g, s[r], sk[cur * 128 + rg * RPG + r] * delta);
                o = k_fma(s[r], sq[cur * 128 + rg * RPG + r], o);
            }
            red_o[rg * 128 + col] = o;
            BARRIER();
            float oc = 0.0f;
            float sq_part = 0.0f;
            if (rg == 0) {
                oc = (red_o[col] + red_o[S + col] + red_o[2 * S + col] + red_o[3 * S + col]) * krsqrt((float)S);
                sq_part = oc * oc;
            }
            for (int o2 = 16; o2 > 0; o2 >>= 1)
                sq_part += strata_ace_shfl_xor(sq_part, o2);
            if (rg == 0 && (col & 31) == 0) wsum[col >> 5] = sq_part;
            BARRIER();
            if (rg == 0) {
                const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
                const float scale = krsqrt(ss / (float)S + eps);
                const float zz = z[(size_t)t * value_dim + head * S + col];
                y[(size_t)t * value_dim + head * S + col] =
                    oc * scale * gam * strata_ace_sigmoid(zz);
            }
        }
        /* 与原生 gdn_step_norm_multi_kernel<true,false> 一致：ALL_OUT 路径不写回 state，
         * state 由 gdn_step_commit 单独提交，避免破坏窗口/并行提交语义。 */
        (void)base;
    }
)

/* ============================================================================
 * 第六批：GDN groups 路径（原生 gdn_step_norm_multi_kernel<ALL_OUT,Q> 逐位移植）
 *
 * 生产 batch decode（STRATA_BATCH_GDN_GROUPS=1 默认开启）走 groups 路径：
 * grid=(h_v, n_groups)、block=(S,4)，第 1 参 state=nullptr，每组从
 * grp.state[gi] 重指派、T/n_keep 取 grp.ntok/keep（verify_kernels.cu:589-600
 * 的 groups 分支）。4 个模板实例（ALL_OUT x Q）共享本内核：all_out/qout
 * 运行期分支与模板版数值等价——
 *   all_out=1 窗口形态（n=T、只写 y、不写回 state）；
 *   all_out=0 commit 形态（n=*n_keep、写回 state、y 可为 scratch）；
 *   qout=1 融合 q8_1 输出（gdn_q8_1_store：XOR 树 amax/sum、d=amax/127、
 *          roundf(xi/d) 量化、ds=(d,sum) fp16 对）。
 * q8_1 的 sum 累加链经 strata_ace_fadd_rn（contract(off)）阻断 fma 融合，
 * 与原生 gdn_q8_1_store 的 #pragma clang fp contract(off) 区逐位等价
 * （原生注释：xi 为乘积时 fma(a,b,shfl) 会让首个和舍入不同）。
 * state 写回恒为 FP32：STRATA_GDN_STATE_ROUND（质量探针）由网关 filter 拒绝。
 * ============================================================================ */
ACE_KERNEL(ace_gdn_step_norm_groups,
    void ace_gdn_step_norm_groups(strata_ace_gdn_t a) {
        const int S = 128;
        const int RPG = 32;              /* S / RG，RG=4 row-group */
        float* state = a.state;
        const float* hbuf = a.hbuf;
        const float* gate = a.gate;
        const float* beta = a.beta;
        const float* z = a.z;
        const float* gamma = a.gamma;
        float* y = a.y;
        strata_ace_gdn_q81_t* xq = (strata_ace_gdn_q81_t*)a.xq;
        const int C = a.C;
        const int h_k = a.h_k;
        const int h_v = a.h_v;
        int ntok = a.ntok;
        const int* n_keep = a.n_keep;
        const int t_out_begin = a.t_out_begin;
        const int all_out = a.all_out;
        const int qout = a.qout;
        if (a.grp_n > 0) {               /* groups 形态：blockIdx.y = 组号 */
            const int gi = BID_Y;
            const int f = a.grp_first[gi];
            state = a.grp_state[gi];
            hbuf += (size_t) f * C;
            gate += (size_t) f * h_v;
            beta += (size_t) f * h_v;
            z += (size_t) f * S * h_v;
            y += (size_t) f * S * h_v;
            if (qout && xq) xq += (size_t) f * (size_t) (S * h_v / 32);
            ntok = a.grp_ntok[gi];
            n_keep = a.grp_keep[gi];
        }
        ACE_SHARED(float, sk, 256);      /* sk[2][S] 双缓冲预取 */
        ACE_SHARED(float, sq, 256);
        ACE_SHARED(float, red_kv, 512);
        ACE_SHARED(float, red_o, 512);
        ACE_SHARED(float, wsum, 4);
        const int head = BID_X;
        const int col = LID_X;
        const int rg = LID_Y;
        const int qh = head % h_k;       /* STRATA_GDN_PAIR_GROUPED 关闭时的默认 head 配对 */
        const int qk = S * h_k;          /* q at [0, qk), k at [qk, 2qk), v at [2qk, ...) */
        const int value_dim = S * h_v;
        const int n = all_out ? ntok : (n_keep ? *n_keep : ntok);
        if (n > 0) {
            if (rg == 0) sk[col] = hbuf[qk + qh * S + col];
            else if (rg == 1 && (all_out || 0 >= t_out_begin)) sq[col] = hbuf[qh * S + col];
        }
        const float gam = (rg == 0) ? gamma[col] : 0.0f;
        float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
        const size_t row_stride = (size_t) h_v * S;
        float s[32];
        for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
        for (int t = 0; t < n; ++t) {
            /* ACE_KERNEL 宏实参内花括号不保护逗号（clang 预处理按参数分隔），
             * 内核体内禁止多声明符/顶层逗号——拆成独立语句 */
            const int cur = t & 1;
            const int nxt = (t + 1) & 1;
            const float* ht = hbuf + (size_t) t * C;
            const int need_out = all_out || (t >= t_out_begin);
            BARRIER();
            if (t + 1 < n) {
                const float* ht_next = ht + C;
                const int need_next = all_out || (t + 1 >= t_out_begin);
                if (rg == 0) sk[nxt * 128 + col] = ht_next[qk + qh * S + col];
                else if (rg == 1 && need_next) sq[nxt * 128 + col] = ht_next[qh * S + col];
            }
            const float g = strata_ace_exp_fast(gate[(size_t) t * h_v + head]);
            float kv = 0.0f;
            for (int r = 0; r < RPG; ++r) kv = k_fma(s[r], sk[cur * 128 + rg * RPG + r], kv);
            red_kv[rg * 128 + col] = kv;
            BARRIER();
            const float kv_col = red_kv[col] + red_kv[128 + col] +
                                 red_kv[256 + col] + red_kv[384 + col];
            const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
            if (!need_out) {
                for (int r = 0; r < RPG; ++r) s[r] = k_fma(g, s[r], sk[cur * 128 + rg * RPG + r] * delta);
                continue;
            }
            float o = 0.0f;
            for (int r = 0; r < RPG; ++r) {
                s[r] = k_fma(g, s[r], sk[cur * 128 + rg * RPG + r] * delta);
                o = k_fma(s[r], sq[cur * 128 + rg * RPG + r], o);
            }
            red_o[rg * 128 + col] = o;
            BARRIER();
            float oc = 0.0f;
            float sq_part = 0.0f;
            if (rg == 0) {
                oc = (red_o[col] + red_o[128 + col] + red_o[256 + col] + red_o[384 + col]) * krsqrt((float) S);
                sq_part = oc * oc;
            }
            /* 所有线程都参与 shuffle（原生注释：放进 rg==0 分支内曾在
             * gfx1151 的 hipcc 上给 3% 输出带来另一种舍入） */
            for (int o2 = 16; o2 > 0; o2 >>= 1)
                sq_part += strata_ace_shfl_xor(sq_part, o2);
            if (rg == 0 && (col & 31) == 0) wsum[col >> 5] = sq_part;
            BARRIER();
            if (rg == 0) {
                const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
                const float scale = krsqrt(ss / (float) S + a.eps);
                const float zz = z[(size_t) t * value_dim + head * S + col];
                const float yv = oc * scale * gam * strata_ace_sigmoid(zz);
                y[(size_t) t * value_dim + head * S + col] = yv;
                if (qout) {
                    /* gdn_q8_1_store：原生 contract(off) 区——amax 为 32-lane
                     * XOR 树最大（与原生 warp_max 同，有限值下序无关），
                     * sum 累加链逐位镜像原生 o=16..1 顺序且不得融合 */
                    const size_t idx = (size_t) (t - t_out_begin) * value_dim + head * S + col;
                    const float amax = strata_ace_warp_max_xor(kabs(yv));
                    float sum = yv;
                    for (int o = 16; o > 0; o >>= 1)
                        sum = strata_ace_fadd_rn(sum, strata_ace_shfl_xor(sum, o));
                    const float d = strata_ace_q8_1_finite(amax / 127.0f);
                    const int q = strata_ace_q8_1_quant(yv, d, amax);
                    xq[idx / 32].qs[idx % 32] = (signed char) q;
                    if (idx % 32 == 0) xq[idx / 32].ds = strata_ace_q8_1_ds(d, sum);
                }
            }
        }
        if (!all_out && n_keep && n > 0) {
            /* commit 形态写回 state（FP32 直接存储；round 探针已由 filter 拒绝） */
            for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
        }
    }
)

/* ============================================================================
 * 第七批：GDN conv_l2 族（gdn_conv_l2_multi_kernel + gdn_conv_l2_groups_kernel
 * 共享 gdn_conv_l2_body 的逐位镜像，单内核运行期 grp_n 分支承载两形态）。
 *
 * 原生语义（verify_kernels.cu gdn_conv_l2_body）：
 *   - 3 帧滑窗：win[j] = src<3 ? hist[c*3+src] : qkv[(src-3)*C+c]，src=t+j；
 *   - commit（单 token 解码步）先读 v1/v2/x 再写 hist（先读后写序保持一致）；
 *   - 4-tap 卷积 sum 为裸乘加表达式（不得改写为 fma/收缩形式——原生同为裸
 *     表达式，HIP fp-contract 行为一致已由第六批先例实证）；
 *   - SiLU 为除法形式 y = sum/(1+__expf(-sum))，与 step_norm 输出的乘积形式
 *     不同（sum/d 与 sum*(1/d) 双重舍入差可达 1 ULP），必须保持除法；
 *   - bx<qk_heads 时对 128 维做 L2 归一化：4 warp 内 sq 平方和 XOR 树
 *     （o=16..1）→ lane0 写 part[warp] → __syncthreads → part[0..3] 求和
 *     → y *= rsqrtf(ss+eps)。
 *
 * 启动形态：
 *   multi： grid=(C/128, n_tok), block=128，t = t_begin + BID_Y；
 *   groups：grid=(C/128, n, max_tok)，g=BID_Y、t=BID_Z，
 *           t>=grp_ntok[g] 早退（块一致分支，BARRIER 无发散），
 *           off=grp_first[g]*C、hist=grp_conv[g]、t_begin=0。
 * 注意：ACE_KERNEL 宏实参内花括号不保护顶层逗号——v0/v1/v2 拆独立语句；
 *       T/T2 为 ACE #define 保留泛型宏，字段名已避开。
 * ============================================================================ */
ACE_KERNEL(ace_gdn_conv_l2,

    void ace_gdn_conv_l2(strata_ace_conv_t a) {
        const int S = 128;
        ACE_SHARED(float, part, 4);

        const int bx = BID_X;
        const int c = bx * S + LID_X;

        float* hist;
        const float* qkv;
        const float* w = a.w;
        float* h;
        int t;
        if (a.grp_n > 0) {
            const int g = BID_Y;
            if (BID_Z >= a.grp_ntok[g]) return;
            const size_t off = (size_t) a.grp_first[g] * a.C;
            hist = a.grp_conv[g];
            qkv = a.qkv + off;
            h = a.h + off;
            t = BID_Z;
        } else {
            hist = a.hist;
            qkv = a.qkv;
            h = a.h;
            t = a.t_begin + BID_Y;
        }

        float win[3];
        for (int j = 0; j < 3; ++j) {
            const int src = t + j;
            win[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * a.C + c];
        }
        const float v0 = win[0];
        const float v1 = win[1];
        const float v2 = win[2];
        const float x = qkv[(size_t) t * a.C + c];

        if (a.commit) {
            hist[c * 3] = v1;
            hist[c * 3 + 1] = v2;
            hist[c * 3 + 2] = x;
        }

        /* 4-tap 卷积：与原生同形裸表达式（不得收缩为 fma） */
        const float sum = v0 * w[c * 4] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] + x * w[c * 4 + 3];

        /* SiLU：除法形式（与原生 __expf 除法逐位一致） */
        float y = sum / (1.0f + strata_ace_exp_fast(-sum));

        if (bx < a.qk_heads) {
            float sq = y * y;
            for (int o = 16; o > 0; o >>= 1)
                sq += strata_ace_shfl_xor(sq, o);
            if ((LID_X & 31) == 0) part[LID_X >> 5] = sq;
            BARRIER();
            const float ss = part[0] + part[1] + part[2] + part[3];
            y = y * krsqrt(ss + a.eps);
        }

        h[(size_t) t * a.C + c] = y;
    }
)

/* ============================================================================
 * 第八批：GDN ab 投影 + prefill GDN 小内核族（Qwen4 实测启动清单收敛：
 * 只迁 Qwen4 实际启动的内核，迁移表其余实例不启动、无需迁移）。
 *
 * ace_gdn_ab：gdn_ab_multi_kernel<NARROW,true> 的逐位镜像（通用循环路径，
 * 三条原生路径按位一致故单路径承载全部实例；NARROW 由 max_t 承载）。
 *   row = bx*2 + warp（0..2*h_v-1，前 h_v 为 alpha、后 h_v 为 beta）；
 *   bf16 权重左移 16 位还原 fp32，与 x 的 8-fma 链逐 token 累加（k_fma）；
 *   32-lane XOR 树（o=16..1 裸加，与原生 += shfl 一致）；
 *   beta = 1/(1+expf(-a))（除法形式）；gate = softplus(a+dt)*ssm_a，
 *   softplus = v>20 ? v : log1pf(expf(v))。
 *
 * ace_gdn_gates4 / ace_gdn_conv_pre / ace_gdn_l2_pre：strata::prefill 的
 * prefill GDN 三内核，编译期几何烘入 q4_lite（static_assert 强制：
 * S=128、HK=16、HV=32 -> HV4=8、C=2*128*16+128*32=8192），filter 校验
 * kCompiledGeometry 与烘焙值一致，不一致回退原生（broadcast 先例）。
 * 注意：ACE_KERNEL 宏实参内花括号不保护顶层逗号；T/T2 为保留泛型宏。
 * ============================================================================ */
ACE_KERNEL(ace_gdn_ab,

    void ace_gdn_ab(strata_ace_ab_t a) {
        const int row = BID_X * 2 + (LID_X >> 5);
        const int lane = LID_X & 31;
        if (row >= 2 * a.h_v) return;
        const int is_beta = row >= a.h_v;
        const int r = is_beta ? row - a.h_v : row;
        const int nt = a.t_n < a.max_t ? a.t_n : a.max_t;   /* EXACT_T=false: t < min(T, MAX_T) */
        const unsigned int* wu = (const unsigned int*)((const unsigned short*)(is_beta ? a.wb : a.wa) + (size_t) r * a.n);
        float acc[8];
        ACE_LOOP_UNROLL
        for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
        /* 权重 16B（8 个 bf16）一次 uint4 读取，激活两次 float4 读取；
         * 每 pass 内按 t 升序执行同序 8-fma 链（token 循环展开，保证 ILP 与
         * 寄存器累加器，避免 acc[t] 运行期下标）。n=2048 走 8 pass 定长展开，
         * 对齐原生 q4_lite 快路径。 */
        const int n_pass = a.n / 8;
        if (n_pass == 256) {
            ACE_LOOP_UNROLL
            for (int jj = 0; jj < 8; ++jj) {
                const int j = lane + 32 * jj;
                unsigned int w0;
                unsigned int w1;
                unsigned int w2;
                unsigned int w3;
                k_vload4u_a(wu, j, w0, w1, w2, w3);
                const float f0 = strata_ace_u32_as_f32(w0 << 16);
                const float f1 = strata_ace_u32_as_f32(w0 & 0xffff0000u);
                const float f2 = strata_ace_u32_as_f32(w1 << 16);
                const float f3 = strata_ace_u32_as_f32(w1 & 0xffff0000u);
                const float f4 = strata_ace_u32_as_f32(w2 << 16);
                const float f5 = strata_ace_u32_as_f32(w2 & 0xffff0000u);
                const float f6 = strata_ace_u32_as_f32(w3 << 16);
                const float f7 = strata_ace_u32_as_f32(w3 & 0xffff0000u);
                ACE_LOOP_UNROLL
                for (int t = 0; t < 8; ++t) {
                    if (t >= nt) break;
                    const float* xt = a.x + (size_t) t * a.n + j * 8;
                    float x0;
                    float x1;
                    float x2;
                    float x3;
                    float x4;
                    float x5;
                    float x6;
                    float x7;
                    k_vload4f_a(xt, 0, x0, x1, x2, x3);
                    k_vload4f_a(xt, 1, x4, x5, x6, x7);
                    float av = acc[t];
                    av = k_fma(f0, x0, av);
                    av = k_fma(f1, x1, av);
                    av = k_fma(f2, x2, av);
                    av = k_fma(f3, x3, av);
                    av = k_fma(f4, x4, av);
                    av = k_fma(f5, x5, av);
                    av = k_fma(f6, x6, av);
                    av = k_fma(f7, x7, av);
                    acc[t] = av;
                }
            }
        } else {
            for (int j = lane; j < n_pass; j += 32) {
                unsigned int w0;
                unsigned int w1;
                unsigned int w2;
                unsigned int w3;
                k_vload4u_a(wu, j, w0, w1, w2, w3);
                const float f0 = strata_ace_u32_as_f32(w0 << 16);
                const float f1 = strata_ace_u32_as_f32(w0 & 0xffff0000u);
                const float f2 = strata_ace_u32_as_f32(w1 << 16);
                const float f3 = strata_ace_u32_as_f32(w1 & 0xffff0000u);
                const float f4 = strata_ace_u32_as_f32(w2 << 16);
                const float f5 = strata_ace_u32_as_f32(w2 & 0xffff0000u);
                const float f6 = strata_ace_u32_as_f32(w3 << 16);
                const float f7 = strata_ace_u32_as_f32(w3 & 0xffff0000u);
                ACE_LOOP_UNROLL
                for (int t = 0; t < 8; ++t) {
                    if (t >= nt) break;
                    const float* xt = a.x + (size_t) t * a.n + j * 8;
                    float x0;
                    float x1;
                    float x2;
                    float x3;
                    float x4;
                    float x5;
                    float x6;
                    float x7;
                    k_vload4f_a(xt, 0, x0, x1, x2, x3);
                    k_vload4f_a(xt, 1, x4, x5, x6, x7);
                    float av = acc[t];
                    av = k_fma(f0, x0, av);
                    av = k_fma(f1, x1, av);
                    av = k_fma(f2, x2, av);
                    av = k_fma(f3, x3, av);
                    av = k_fma(f4, x4, av);
                    av = k_fma(f5, x5, av);
                    av = k_fma(f6, x6, av);
                    av = k_fma(f7, x7, av);
                    acc[t] = av;
                }
            }
        }
        ACE_LOOP_UNROLL
        for (int t = 0; t < 8; ++t) {
            if (t >= nt) break;
            float v = acc[t];
            ACE_LOOP_UNROLL
            for (int o = 16; o > 0; o >>= 1)
                v += strata_ace_shfl_xor(v, o);
            if (lane != 0) continue;
            if (is_beta) {
                a.beta[(size_t) t * a.h_v + r] = 1.0f / (1.0f + strata_ace_exp_fast(-v));
            } else {
                const float vv = v + a.dt[r];
                const float sp = vv > 20.0f ? vv : log1pf(strata_ace_exp_fast(vv));
                a.gate[(size_t) t * a.h_v + r] = sp * a.ssm_a[r];
            }
        }
    }
)

ACE_KERNEL(ace_gdn_gates4,

    void ace_gdn_gates4(const float* ab, const float* dt, const float* ssm_a,
                        float* gate, float* beta, long long tn) {
        /* HV=32 烘入（q4_lite）：HV4=8，float4 视角等价于连续 4 个 float */
        const long long i = (long long) BID_X * 256 + LID_X;
        if (i >= tn * 8) return;
        const long long t = i / 8;
        const int h = (int) (i % 8) * 4;
        /* ab 为 (T, 2, HV) float：原生 float4 下标 ab[t*2*HV4+h4] 的 float
         * 偏移 = (t*16+h4)*4 = 64t + h（h=4*h4）；beta 段再 +HV=32 */
        const float* a4 = ab + t * 64 + h;
        const float* b4 = ab + t * 64 + 32 + h;
        for (int q = 0; q < 4; ++q) {
            const float v = a4[q] + dt[h + q];
            const float g = (v > 20.0f ? v : log1pf(strata_ace_exp_fast(v))) * ssm_a[h + q];
            gate[i * 4 + q] = g;
            beta[i * 4 + q] = 1.0f / (1.0f + strata_ace_exp_fast(-b4[q]));
        }
    }
)

ACE_KERNEL(ace_gdn_conv_pre,

    void ace_gdn_conv_pre(float* hist, const float* qkv, const float* w, float* h, long long tn) {
        /* C=8192 烘入（q4_lite）；单线程逐通道走 T，4-tap 裸乘加 + SiLU 除法 */
        const int c = BID_X * 128 + LID_X;
        if (c >= 8192) return;
        float v0 = hist[c * 3];
        float v1 = hist[c * 3 + 1];
        float v2 = hist[c * 3 + 2];
        const float w0 = w[c * 4];
        const float w1 = w[c * 4 + 1];
        const float w2 = w[c * 4 + 2];
        const float w3 = w[c * 4 + 3];
        for (long long t = 0; t < tn; ++t) {
            const float x = qkv[(size_t) t * 8192 + c];
            const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
            h[(size_t) t * 8192 + c] = s / (1.0f + strata_ace_exp_fast(-s));
            v0 = v1;
            v1 = v2;
            v2 = x;
        }
        hist[c * 3] = v0;
        hist[c * 3 + 1] = v1;
        hist[c * 3 + 2] = v2;
    }
)

ACE_KERNEL(ace_gdn_l2_pre,

    void ace_gdn_l2_pre(float* h, float eps) {
        /* C=8192、S=128 烘入（q4_lite）；block (t, head)，q/k 头 2*HK=32 块 */
        ACE_SHARED(float, part, 4);
        float* x = h + (size_t) BID_Y * 8192 + BID_X * 128;
        const float v = x[LID_X];
        float sq = v * v;
        for (int o = 16; o > 0; o >>= 1)
            sq += strata_ace_shfl_xor(sq, o);
        if ((LID_X & 31) == 0) part[LID_X >> 5] = sq;
        BARRIER();
        const float ss = part[0] + part[1] + part[2] + part[3];
        x[LID_X] = v * krsqrt(ss + eps);
    }
)

/* ============================================================================
 * 8b：GDN prefill 递归两内核（STRATA_GDN_HEAD=1 + STRATA_GDN_PP=1 +
 * STRATA_GDN_NOY=1 的 gfx906 默认生产路径，gdn_recurrence_impl variant 1）。
 *
 * ace_gdn_rec_quad_pp：gdn_rec_quad_pp_kernel 逐位镜像（S23 PP 版）。
 * 几何烘入 q4_lite：S=128、HK=16、HV=32、C=8192、HT=4、QCB=32、QTH=128、
 * QRS=36、QPF=2（kCompiledGeometry 一致由网关 filter 校验）。
 * 与原生逐行对应：32 状态行寄存器 s[]、双缓冲 chunk 流水线（buffer = c&1）、
 * 8-lane 行组（g = lane>>3，原生 wave64 上为 4 个硬件 wave x 8 个逻辑组）、
 * 4 次 lane 广播求和（src0 / +8 / +16 / +24）、状态末写回。
 * 两处非算术差异（数值恒等，见函数内注释）：
 *  - 状态末写回不加 asm volatile("" : "+v")（原生为 VGPR 压力手段，语义无影响）；
 *  - pp 的双寄存器组交替（nt==HT 时 s/s2 交替）简化为单组原地更新——
 *    与基础版 gdn_rec_quad_kernel 相同，逐位语义一致。
 * ============================================================================ */
ACE_KERNEL(ace_gdn_rec_quad_pp,

    void ace_gdn_rec_quad_pp(float* state, const float* h,
                             const float* gate, const float* beta,
                             float* oc_out, long long Tlen) {
        /* 烘入几何（q4_lite）：S=128、HK=16、HV=32、C=8192、HT=4、QCB=32、
         * QTH=128、QRS=36、QPF=2；LDS：sqk 2*4*2*144 + sgb 2*2*4 + sv 2*4*32
         * = 3120 floats（原生 12480 B，静态 shared 均可容纳） */
        ACE_SHARED(float, sqk, (2 * 4 * 2 * 4 * 36));  /* [buffer][token][q|k][group][row padded] */
        ACE_SHARED(float, sgb, 2 * 2 * 4);             /* [buffer][gate|beta][token] */
        ACE_SHARED(float, sv, 2 * 4 * 32);             /* [buffer][token][column] */
        /* 注意：ACE_KERNEL 的 code 实参中一切逗号都是宏参数分隔符
         *（仅圆括号可保护；声明中的逗号必须拆成独立语句） */
        const int head = BID_X / 4;                    /* S/QCB = 128/32 = 4 */
        const int cb = BID_X % 4;
        const int tid = LID_X;
        const int lane = tid & 31;
        const int wave = tid >> 5;
        const int g = lane >> 3;
        const int cl = wave * 8 + (lane & 7);
        const int col = cb * 32 + cl;
        const int qh = head % 16;                      /* head % HK */
        float s[32];
        {
            const float* sb = state + (size_t) head * 128;
            const unsigned int voff = (unsigned int) ((g * 32) * 32 * 128 + col);
            for (int r = 0; r < 32; ++r) s[r] = sb[(size_t) r * 32 * 128 + voff];
        }
        float pf[2][4];                                /* QPF=2 个 float4 */
        float pv[4];
        float pgb = 0.0f;
        /* chunk c 的输入进寄存器：q/k（chunk 的 [token][q|k][S/4] 块第 tid+u*QTH
         * 个 float4）、组 0 lane 的列 v、tid<2*HT 线程的 gate/beta（token tid%HT） */
        {
            const long long t0 = 0;
            for (int u = 0; u < 2; ++u) {
                const int i = tid + u * 128;
                const int tt = i / (2 * 128 / 4);
                const int rem = i % (2 * 128 / 4);
                const int part = rem / (128 / 4);
                const int r4 = rem % (128 / 4);
                const long long t = t0 + tt;
                if (t < Tlen) {
                    const float* p = h + t * 8192 + (long long) part * 16 * 128 + qh * 128 + r4 * 4;
                    pf[u][0] = p[0]; pf[u][1] = p[1]; pf[u][2] = p[2]; pf[u][3] = p[3];
                } else {
                    pf[u][0] = pf[u][1] = pf[u][2] = pf[u][3] = 0.0f;
                }
            }
            if (g == 0) {
                for (int tt = 0; tt < 4; ++tt) {
                    const long long t = t0 + tt;
                    pv[tt] = t < Tlen ? h[t * 8192 + 2 * 16 * 128 + head * 128 + col] : 0.0f;
                }
            }
            if (tid < 2 * 4) {
                const long long t = t0 + (tid % 4);
                pgb = t < Tlen ? (tid < 4 ? gate : beta)[t * 32 + head] : 0.0f;
            }
        }
        const float rs_s = krsqrt(128.0f);             /* rsqrtf((float)S) */
        const int src0 = lane & 7;                     /* 组 0 中本列的 lane；组 j 为 src0+8j */
        const long long nch = (Tlen + 4 - 1) / 4;
        for (long long c = 0; c < nch; ++c) {
            const int b = (int) (c & 1);
            if (g == 0) {
                for (int tt = 0; tt < 4; ++tt) sv[b * 4 * 32 + tt * 32 + cl] = pv[tt];
            }
            for (int u = 0; u < 2; ++u) {
                const int i = tid + u * 128;
                const int tt = i / (2 * 128 / 4);
                const int rem = i % (2 * 128 / 4);
                const int part = rem / (128 / 4);
                const int r4 = rem % (128 / 4);
                const int row = r4 * 4;
                float* dst = &sqk[((b * 4 + tt) * 2 + part) * 4 * 36 + (row >> 5) * 36 + (row & 31)];
                dst[0] = pf[u][0]; dst[1] = pf[u][1]; dst[2] = pf[u][2]; dst[3] = pf[u][3];
            }
            if (tid < 2 * 4) sgb[(b * 2 + tid / 4) * 4 + tid % 4] = pgb;
            BARRIER();                                 /* chunk c 已入 shared */
            /* 预取下一 chunk（原生在 barrier 后、compute 前；寄存器写，顺序无关） */
            if (c + 1 < nch) {
                const long long t0 = (c + 1) * 4;
                for (int u = 0; u < 2; ++u) {
                    const int i = tid + u * 128;
                    const int tt = i / (2 * 128 / 4);
                    const int rem = i % (2 * 128 / 4);
                    const int part = rem / (128 / 4);
                    const int r4 = rem % (128 / 4);
                    const long long t = t0 + tt;
                    if (t < Tlen) {
                        const float* p = h + t * 8192 + (long long) part * 16 * 128 + qh * 128 + r4 * 4;
                        pf[u][0] = p[0]; pf[u][1] = p[1]; pf[u][2] = p[2]; pf[u][3] = p[3];
                    } else {
                        pf[u][0] = pf[u][1] = pf[u][2] = pf[u][3] = 0.0f;
                    }
                }
                if (g == 0) {
                    for (int tt = 0; tt < 4; ++tt) {
                        const long long t = t0 + tt;
                        pv[tt] = t < Tlen ? h[t * 8192 + 2 * 16 * 128 + head * 128 + col] : 0.0f;
                    }
                }
                if (tid < 2 * 4) {
                    const long long t = t0 + (tid % 4);
                    pgb = t < Tlen ? (tid < 4 ? gate : beta)[t * 32 + head] : 0.0f;
                }
            }
            const long long t0 = c * 4;
            const int nt = (int) (Tlen - t0 < 4 ? Tlen - t0 : 4);
            for (int tt = 0; tt < nt; ++tt) {
                /* 局部数组命名避开 k 与 q 单字母前缀：ACE GPU 翻译器按全小写 k
                 * 开头标识符紧跟左括号做内核算子注入，k 与 q 数组名会被误改写 */
                float kk[32];
                float qq[32];
                {
                    const float* k4 = &sqk[((b * 4 + tt) * 2 + 1) * 4 * 36 + g * 36];
                    const float* q4 = &sqk[((b * 4 + tt) * 2 + 0) * 4 * 36 + g * 36];
                    for (int j = 0; j < 8; ++j) {
                        kk[4 * j] = k4[j * 4]; kk[4 * j + 1] = k4[j * 4 + 1];
                        kk[4 * j + 2] = k4[j * 4 + 2]; kk[4 * j + 3] = k4[j * 4 + 3];
                        qq[4 * j] = q4[j * 4]; qq[4 * j + 1] = q4[j * 4 + 1];
                        qq[4 * j + 2] = q4[j * 4 + 2]; qq[4 * j + 3] = q4[j * 4 + 3];
                    }
                }
                const float g_exp = strata_ace_exp_fast(sgb[(b * 2 + 0) * 4 + tt]);
                float kv = 0.0f;
                for (int r = 0; r < 32; ++r) kv = k_fma(s[r], kk[r], kv);
                const float p0 = strata_ace_shfl_lane32(kv, src0);
                const float p1 = strata_ace_shfl_lane32(kv, src0 + 8);
                const float p2 = strata_ace_shfl_lane32(kv, src0 + 16);
                const float p3 = strata_ace_shfl_lane32(kv, src0 + 24);
                const float kv_col = p0 + p1 + p2 + p3;
                const float cvt = sv[b * 4 * 32 + tt * 32 + cl];
                const float cbt = sgb[(b * 2 + 1) * 4 + tt];
                const float delta = (cvt - g_exp * kv_col) * cbt;
                float o = 0.0f;
                for (int r = 0; r < 32; ++r) {
                    s[r] = k_fma(g_exp, s[r], kk[r] * delta);
                    o = k_fma(s[r], qq[r], o);
                }
                const float o0 = strata_ace_shfl_lane32(o, src0);
                const float o1 = strata_ace_shfl_lane32(o, src0 + 8);
                const float o2 = strata_ace_shfl_lane32(o, src0 + 16);
                const float o3 = strata_ace_shfl_lane32(o, src0 + 24);
                if (g == 0) oc_out[(t0 + tt) * 32 * 128 + head * 128 + col] = (o0 + o1 + o2 + o3) * rs_s;
            }
        }
        {
            float* sb = state + (size_t) head * 128;
            unsigned int voff = (unsigned int) ((g * 32) * 32 * 128 + col);
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
            asm volatile("" : "+v"(voff));
#elif defined(__CUDACC__)
            asm volatile("" : "+r"(voff));
#endif
            for (int r = 0; r < 32; ++r) sb[(size_t) r * 32 * 128 + voff] = s[r];
        }
    }
)

/* ============================================================================
 * ace_gdn_out_norm_loop：gdn_out_norm_loop_kernel<false> 逐位镜像
 * （STRATA_GDN_NOY=1：只写 FP16 输出 y16，不写 FP32 y）。
 * 几何烘入 q4_lite：S=128、HV=32（wsum[4]、rsqrtf(ss/S+eps)）；
 * grid-stride 行遍历（rows = T*HV）、每行一个 128 线程块语义。
 * 与原生逐位对齐要点：
 *  - 首步平方项显式 fma（v_fma_mixlo 路径前 oc*oc 不得被重结合）；
 *  - 归约树 16,8,4,2,1 用显式舍入（strata_ace_fadd_rn / strata_ace_fmul_rn，
 *    contract(off) pragma 阻断 LLVM 收缩——gr_pre_gated_plain 同款教训）；
 *  - wsum[4] 的 0+1+2+3 顺序求和（跨 32-lane 子组部分和，逐位同原生）；
 *  - sigmoid 用 __expf（strata_ace_exp_fast），不得用 kexp；
 *  - 输出经 v_fma_mixlo_f16 内联汇编（gfx906+ 分支，与原生一致：
 *    fp32 乘积一次性舍入到 fp16 的低半）。
 * ============================================================================ */
ACE_KERNEL(ace_gdn_out_norm_loop,

    void ace_gdn_out_norm_loop(const float* z, const float* gamma, float eps,
                               float* y, unsigned short* y16, long long rows, long long ld16) {
        ACE_SHARED(float, wsum, 4);
        const int col = LID_X;
        for (long long row = BID_X; row < rows; row += GRID_X) {
            const size_t at = (size_t) row * 128 + col;
            const float oc = y[at];
            /* (warp_sum 原样：首步是 fma(oc, oc, 对方舍入平方)——自身平方不先舍入；
             * 经显式舍入辅助（contract-off）阻断 LLVM 收缩，与原生 __fmaf_rn/__fmul_rn
             * 逐位一致。注意首步不能用 fadd(fmul, shfl)：那会多一次自身平方舍入，
             * 在特定值上产生 1-ULP fp16 差异——T=200 实测教训) */
            float sp = strata_ace_fmadd_rn(oc, oc,
                                           strata_ace_shfl_xor(strata_ace_fmul_rn(oc, oc), 16));
            for (int o = 8; o > 0; o >>= 1)
                sp = strata_ace_fadd_rn(sp, strata_ace_shfl_xor(sp, o));
            BARRIER();
            if ((col & 31) == 0) wsum[col >> 5] = sp;
            BARRIER();
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float bp = oc * krsqrt(ss / 128.0f + eps) * gamma[col];
            /* 原生 sigm(x) = 1/(1+__expf(-x))：必须用 strata_ace_exp_fast（__expf），
             * 不得用 kexp（=expf）——两者在 gfx906 上并非逐位一致 */
            const float sg = 1.0f / (1.0f + strata_ace_exp_fast(-z[at]));
            const size_t o16 = (size_t) (row / 32) * (size_t) ld16 + (size_t) (row % 32) * 128 + col;
#if defined(__gfx900__) || defined(__gfx801__) || defined(__gfx802__) || defined(__gfx803__) || defined(__gfx810__)
            y16[o16] = k_f32_to_f16(bp * sg);
#else
            unsigned r;
            asm("v_fma_mixlo_f16 %0, %1, %2, 0" : "=v"(r) : "v"(sg), "v"(bp));
            y16[o16] = (unsigned short) r;
#endif
        }
    }
)

ace_kernel_t strata_ace_get_gdn_step_norm_multi(void) { return _ace_get_ace_gdn_step_norm_multi(); }
ace_kernel_t strata_ace_get_gdn_step_norm_groups(void) { return _ace_get_ace_gdn_step_norm_groups(); }
ace_kernel_t strata_ace_get_gdn_conv_l2(void) { return _ace_get_ace_gdn_conv_l2(); }
ace_kernel_t strata_ace_get_gdn_ab(void) { return _ace_get_ace_gdn_ab(); }
ace_kernel_t strata_ace_get_gdn_gates4(void) { return _ace_get_ace_gdn_gates4(); }
ace_kernel_t strata_ace_get_gdn_conv_pre(void) { return _ace_get_ace_gdn_conv_pre(); }
ace_kernel_t strata_ace_get_gdn_l2_pre(void) { return _ace_get_ace_gdn_l2_pre(); }
ace_kernel_t strata_ace_get_gdn_rec_quad_pp(void) { return _ace_get_ace_gdn_rec_quad_pp(); }
ace_kernel_t strata_ace_get_gdn_out_norm_loop(void) { return _ace_get_ace_gdn_out_norm_loop(); }
ACE_KERNEL(ace_gdn_conv_commit_layers,
    void ace_gdn_conv_commit_layers(float* hist0, long long hist_stride,
                                    const float* qkv0, long long qkv_stride,
                                    int C, const int* n_keep) {
        const int c = BID_X * BSIZE_X + LID_X;
        if (c >= C) return;
        const int n = *n_keep;
        if (n <= 0) return;
        float* hist = hist0 + (long long)BID_Y * hist_stride;
        const float* qkv = qkv0 + (long long)BID_Y * qkv_stride;
        float seq[3];
        for (int j = 0; j < 3; ++j) {
            const int src = n + j;
            seq[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t)(src - 3) * C + c];
        }
        hist[c * 3] = seq[0];
        hist[c * 3 + 1] = seq[1];
        hist[c * 3 + 2] = seq[2];
    }
)

ace_kernel_t strata_ace_get_gdn_conv_commit_layers(void) { return _ace_get_ace_gdn_conv_commit_layers(); }

ACE_KERNEL(ace_gdn_step_commit_layers_hi,
    void ace_gdn_step_commit_layers_hi(float* state, long long state_stride,
                                       const float* hbuf, long long h_stride,
                                       int C, const float* gate, const float* beta, long long gb_stride,
                                       int h_k, int h_v, const int* n_keep) {
        const int n = *n_keep;
        if (n <= 0) return;
        const long long z = BID_Z;
        float* st = state + z * state_stride;
        const float* hb = hbuf + z * h_stride;
        const float* g = gate + z * gb_stride;
        const float* b = beta + z * gb_stride;
        ACE_SHARED(float, sk, 128);
        ACE_SHARED(float, red, 128);
        const int head = BID_X;
        const int col_local = LID_X;
        const int col = BID_Y * 32 + col_local;
        const int rg = LID_Y;
        const int tid = rg * 32 + col_local;
#if defined(STRATA_GDN_PAIR_GROUPED)
        const int qh = head / (h_v / h_k);
#else
        const int qh = head % h_k;
#endif
        const int qk = 128 * h_k;
        float s[32];
        float* base = st + ((size_t)(rg * 32) * h_v + head) * 128 + col;
        const size_t row_stride = (size_t) h_v * 128;
        for (int r = 0; r < 32; ++r) s[r] = base[r * row_stride];
        for (int t = 0; t < n; ++t) {
            const float* ht = hb + (size_t) t * C;
            BARRIER();
            sk[tid] = ht[qk + qh * 128 + tid];
            BARRIER();
            const float gg = __expf(g[(size_t) t * h_v + head]);
            float kv = 0.0f;
            for (int r = 0; r < 32; ++r) kv = fmaf(s[r], sk[rg * 32 + r], kv);
            red[rg * 32 + col_local] = kv;
            BARRIER();
            const float kv_col = red[0 * 32 + col_local] + red[1 * 32 + col_local] + red[2 * 32 + col_local] + red[3 * 32 + col_local];
            const float delta = (ht[2 * qk + head * 128 + col] - gg * kv_col) * b[(size_t) t * h_v + head];
            for (int r = 0; r < 32; ++r) s[r] = fmaf(gg, s[r], sk[rg * 32 + r] * delta);
        }
        for (int r = 0; r < 32; ++r) base[r * row_stride] = s[r];
    }
)

ace_kernel_t strata_ace_get_gdn_step_commit_layers_hi(void) { return _ace_get_ace_gdn_step_commit_layers_hi(); }

/* 9n：dflash2 topk_part / topk_merge / select_pair<true>（Q4_0 码本）。
 * gfx906 原生 xmov 为 __shfl_xor_sync(...,32)，与 k_shuffle_xor_w(...,32) 等价。 */
