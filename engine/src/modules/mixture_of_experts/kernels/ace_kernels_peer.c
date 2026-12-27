/* peer 专家 prefill/decode 汇总与合并的 ACE_KERNEL 实现。
 * 几何常量烘入：q4_lite（N=2048、KU=8），与模块内其他 ACE 内核一致。 */
#include "ace.h"

/* 跨设备 peer 汇总行写回：按 tok[b] 归约 rows 追加到 sum。
 * grid=((N+255)/256, n_tok)、block=256。 */
ACE_KERNEL(ace_peer_gather_add,
    void ace_peer_gather_add(float* sum, const float* rows, long long r0,
                             const float* wk, const int* pair, const int* tok,
                             const int* start, const int* list) {
        const long long d = (long long)BID_X * BSIZE_X + LID_X;
        if (d >= 2048) return;
        const long long b = BID_Y;
        float* o = sum + (long long)tok[b] * 2048 + d;
        float s = *o;
        for (int i = start[b]; i < start[b + 1]; ++i) {
            const int r = list[i];
            s = k_fma(wk[pair[r]], rows[(long long)(r - r0) * 2048 + d], s);
        }
        *o = s;
    }
)

/* peer 行累加到目标 token 的 sum。grid=blocks_for(n*N)、block=256。 */
ACE_KERNEL(ace_peer_scatter_add,
    void ace_peer_scatter_add(float* sum, const float* rows, const float* wk,
                              const int* pair, long long n) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= n * 2048) return;
        const long long r = i / 2048;
        const long long d = i % 2048;
        const int p = pair[r];
        float* o = sum + (long long)(p / 8) * 2048 + d;
        *o = k_fma(wk[p], rows[i], *o);
    }
)

/* peer 专家合并（float32 peer 行）：本地 slot 权重和 + peer + shared*sigm(sg)。
 * grid=blocks_for(T*N)、block=256。 */
ACE_KERNEL(ace_moe_combine_peer,
    void ace_moe_combine_peer(const float* Dm, const int* slot, const float* w,
                              const float* shared, const float* sg, const float* peer,
                              long long rows_local, float* bo, long long ntok) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= ntok * 2048) return;
        const long long t = i / 2048;
        const long long d = i % 2048;
        float s = 0.0f;
        for (int k = 0; k < 8; ++k) {
            const int r = slot[t * 8 + k];
            if (r < rows_local) s = k_fma(w[t * 8 + k], Dm[(long long)r * 2048 + d], s);
        }
        bo[i] = (s + peer[i]) + shared[i] * strata_ace_sigmoid(sg[t]);
    }
)

/* peer 专家合并（fp16 peer 行，位于映射宿主内存）。grid=blocks_for(T*N)、block=256。 */
ACE_KERNEL(ace_moe_combine_peer16,
    void ace_moe_combine_peer16(const float* Dm, const int* slot, const float* w,
                                const float* shared, const float* sg,
                                const unsigned short* peer16, long long rows_local,
                                float* bo, long long ntok) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= ntok * 2048) return;
        const long long t = i / 2048;
        const long long d = i % 2048;
        float s = 0.0f;
        for (int k = 0; k < 8; ++k) {
            const int r = slot[t * 8 + k];
            if (r < rows_local) s = k_fma(w[t * 8 + k], Dm[(long long)r * 2048 + d], s);
        }
        bo[i] = (s + k_f16_to_f32(peer16[i])) + shared[i] * strata_ace_sigmoid(sg[t]);
    }
)

ace_kernel_t strata_ace_get_peer_gather_add(void) { return _ace_get_ace_peer_gather_add(); }
ace_kernel_t strata_ace_get_peer_scatter_add(void) { return _ace_get_ace_peer_scatter_add(); }
ace_kernel_t strata_ace_get_moe_combine_peer(void) { return _ace_get_ace_moe_combine_peer(); }
ace_kernel_t strata_ace_get_moe_combine_peer16(void) { return _ace_get_ace_moe_combine_peer16(); }
