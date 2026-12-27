/* 由混合 ACE_KERNEL 编译单元按模块拆分：模块私有 ACE 内核与 getter。 */
#include "ace.h"
#include <math.h>
extern "C" int strata_ace_prefill_f16_active(void);

ACE_KERNEL(ace_sampler_greedy,
    static int ace_history_count(const int* h, int n, int v) {
        int c = 0;
        for (int i = 0; i < n; ++i) if (h[i] == v) ++c;
        return c;
    }
    static float ace_apply_penalties(float logit, int count, strata_ace_sampler_greedy_args_t a) {
        if (count <= 0) return logit;
        if (logit <= 0.0f) logit *= a.penalty_repeat;
        else               logit /= a.penalty_repeat;
        logit -= (float) count * a.penalty_freq + (count > 0 ? 1.0f : 0.0f) * a.penalty_present;
        return logit;
    }
    void ace_sampler_greedy(strata_ace_sampler_greedy_args_t a) {
        const int t = BID_X;
        const float* l = a.logits + (size_t) t * a.n_vocab;
        const int* hrow_in = a.history ? a.history + (size_t) t * a.history_len : 0;
        int hlen = 0;
        const int* hrow = hrow_in;
        if (hrow) {
            hlen = a.plen < a.history_len ? a.plen : a.history_len;
            if (hlen < 0) hlen = 0;
            hrow = hrow_in + a.history_len - hlen;
        }
        ACE_SHARED(unsigned int, penal_bits, 8192);
        const int bits_words = (a.n_vocab + 31) / 32;
        const int use_bits = (hrow != 0 && hlen > 0 && bits_words > 0) ? 1 : 0;
        if (use_bits) {
            for (int w = LID_X; w < bits_words; w += BSIZE_X) penal_bits[w] = 0u;
            BARRIER();
            for (int i = LID_X; i < hlen; i += BSIZE_X)
                if (hrow[i] >= 0 && hrow[i] < a.n_vocab)
                    atomic_or(&penal_bits[hrow[i] >> 5], 1u << (hrow[i] & 31));
            BARRIER();
        }
        float bv = strata_ace_u32_as_f32(0xff800000);
        int best = a.n_vocab;
        for (int v = LID_X; v < a.n_vocab; v += BSIZE_X) {
            float s = a.logit_bias ? l[v] + a.logit_bias[v] : l[v];
            int cnt = 0;
            if (use_bits && (penal_bits[v >> 5] & (1u << (v & 31)))) {
                cnt = ace_history_count(hrow, hlen, v);
            }
            s = ace_apply_penalties(s, cnt, a);
            if (s > bv) { bv = s; best = v; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = k_shuffle_down(bv, off);
            int oi = k_shuffle_down(best, off);
            if (ov > bv || (ov == bv && oi < best)) { bv = ov; best = oi; }
        }
        ACE_SHARED(float, sv, 32);
        ACE_SHARED(int, si, 32);
        const int warp = (int)(LID_X >> 5);
        const int lane = (int)(LID_X & 31);
        if (lane == 0) { sv[warp] = bv; si[warp] = best; }
        BARRIER();
        if (warp == 0) {
            const int nw = (BSIZE_X + 31) >> 5;
            float wv = lane < nw ? sv[lane] : strata_ace_u32_as_f32(0xff800000);
            int wi = lane < nw ? si[lane] : a.n_vocab;
            for (int off = 16; off > 0; off >>= 1) {
                float ov = k_shuffle_down(wv, off);
                int oi = k_shuffle_down(wi, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) a.out[t] = (wi < a.n_vocab) ? wi : 0;
        }
    }
)

ace_kernel_t strata_ace_get_sampler_greedy(void) { return _ace_get_ace_sampler_greedy(); }

