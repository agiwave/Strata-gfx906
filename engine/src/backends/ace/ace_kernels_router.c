/* router_top10(softmax/top-k/renormalize) 的 ACE 实现。
 * 语义与原生 router_top10_wave_kernel 一致：每个 token 一个 64 线程块，
 * p = softmax(全部专家)（double 求和，升序），稳定 top-k（同值取小索引），
 * 权重和下限 clamp 2^-14 后归一化。全程用共享内存 + BARRIER，便于 ACE 各后端统一执行。 */
#include "ace.h"
#include <math.h>

ACE_KERNEL(ace_router_top10_wave,
    void ace_router_top10_wave(const float* logits, int n_tokens, int n_expert, int k,
                               int* ids, float* weights) {
        /* 每个 token 一个线程块；块大小由宿主取 ceil(n_expert/64)*64（<=512）。
         * 256 专家时 256 线程占满 gfx906 一个 CU 的 4 个 SIMD，指数并行计算；
         * softmax 的升序 double 求和仍由线程 0 串行完成（逐位保持），top-k 用
         * rank = #(p[f] > p[e]) + #(f < e && p[f] == p[e]) 一次并行求出，
         * 与重复取最大值的稳定选择顺序逐位等价。 */
        ACE_SHARED(double, s_ex, 512);
        ACE_SHARED(double, s_tree, 512);
        ACE_SHARED(float, s_p, 512);
        ACE_SHARED(float, s_max, 512);
        ACE_SHARED(double, s_sum, 1);
        ACE_SHARED(float, s_w, 64);
        ACE_SHARED(int, s_id, 64);
        const int t = BID_X;
        if (t >= n_tokens) return;
        const int tid = LID_X;
        const int nthreads = BSIZE_X;
        const float* l = logits + (size_t) t * (size_t) n_expert;
        const float neg_inf = strata_ace_u32_as_f32(0xff800000u);
        const float lv = tid < n_expert ? l[tid] : neg_inf;
        if (tid < k) { s_w[tid] = 0.0f; s_id[tid] = 0; }
        const float mxl = k_wave_size() >= 64
            ? k_subgroup_reduce_max(lv, 64) : k_subgroup_reduce_max(lv, 32);
        const int wave = k_wave_size() >= 64 ? 64 : 32;
        const int nwarps = nthreads / wave;
        const int nlane = tid % wave;
        const int wid = tid / wave;
        if (nlane == 0) s_max[wid] = mxl;
        BARRIER();
        float mx = s_max[0];
        for (int i = 1; i < nwarps; ++i) if (s_max[i] > mx) mx = s_max[i];
        double ex = 0.0;
        if (tid < n_expert) {
            ex = exp((double) lv - (double) mx);
            s_ex[tid] = ex;
        }
        double dsum = ex;
        if (k_wave_size() >= 64) {
            for (int off = 32; off > 0; off >>= 1)
                dsum += k_shuffle_xor_w(dsum, off, 64);
        } else {
            for (int off = 16; off > 0; off >>= 1)
                dsum += k_shuffle_xor_w(dsum, off, 32);
        }
        if (nlane == 0) s_tree[wid] = dsum;
        BARRIER();
        double tsum = s_tree[0];
        for (int i = 1; i < nwarps; ++i) tsum += s_tree[i];
        const double eps = 1.0 / 1099511627776.0;   /* 2^-40，远大于 512 项树归约误差 */
        const float ilo = (float) (1.0 / (tsum * (1.0 - eps)));
        const float ihi = (float) (1.0 / (tsum * (1.0 + eps)));
        const bool fast_ok = (tsum > 0.0 && tsum < 1.0e300 && ilo == ihi);
        if (!fast_ok) {
            if (tid == 0) {
                double sum = 0.0;
                for (int e = 0; e < n_expert; ++e) sum += s_ex[e];
                s_sum[0] = sum;
            }
            BARRIER();
        }
        const float inv = fast_ok ? ilo : (float) (1.0 / s_sum[0]);
        const float pe = tid < n_expert ? (float) (ex * inv) : neg_inf;
        if (tid < n_expert) s_p[tid] = pe;
        BARRIER();
        if (tid < n_expert) {
            int rank = 0;
            if (pe == pe) {
                const int split = tid < n_expert ? tid : n_expert;
                int f = 0;
                for (; f + 7 < split; f += 8) {
                    const float p0 = s_p[f + 0]; const float p1 = s_p[f + 1];
                    const float p2 = s_p[f + 2]; const float p3 = s_p[f + 3];
                    const float p4 = s_p[f + 4]; const float p5 = s_p[f + 5];
                    const float p6 = s_p[f + 6]; const float p7 = s_p[f + 7];
                    rank += (p0 >= pe) + (p1 >= pe) + (p2 >= pe) + (p3 >= pe) +
                            (p4 >= pe) + (p5 >= pe) + (p6 >= pe) + (p7 >= pe);
                }
                for (; f < split; ++f) rank += (s_p[f] >= pe);
                for (; f + 7 < n_expert; f += 8) {
                    const float p0 = s_p[f + 0]; const float p1 = s_p[f + 1];
                    const float p2 = s_p[f + 2]; const float p3 = s_p[f + 3];
                    const float p4 = s_p[f + 4]; const float p5 = s_p[f + 5];
                    const float p6 = s_p[f + 6]; const float p7 = s_p[f + 7];
                    rank += (p0 > pe) + (p1 > pe) + (p2 > pe) + (p3 > pe) +
                            (p4 > pe) + (p5 > pe) + (p6 > pe) + (p7 > pe);
                }
                for (; f < n_expert; ++f) rank += (s_p[f] > pe);
            } else {
                rank = n_expert;
            }
            if (rank < k) {
                s_w[rank] = pe;
                s_id[rank] = tid;
            }
        }
        BARRIER();
        if (tid == 0) {
            double s = 0.0;
            for (int i = 0; i < k; ++i) s += (double) s_w[i];
            const double sc = s > 6.103515625e-05 ? s : 6.103515625e-05;
            for (int i = 0; i < k; ++i) {
                ids[(size_t) t * (size_t) k + (size_t) i] = s_id[i];
                weights[(size_t) t * (size_t) k + (size_t) i] =
                    (float) ((double) s_w[i] / sc);
            }
        }
    }
)

ace_kernel_t strata_ace_get_ace_router_top10_wave(void) { return _ace_get_ace_router_top10_wave(); }
