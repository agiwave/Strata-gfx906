/* src/backends/ace/ace_kernels_sampler.c - sampled-token kernels ported from the native sampler.
 *
 * 覆盖非贪心采样默认路径（split top_k + merge，以及 one_block 回退）：penalties -> top_k -> top_p ->
 * min_p -> temperature -> Philox/gumbel pick。数值顺序与原生 sampler.cu 一致；warp 归约固定 32-lane
 * 子组宽度（k_shuffle_*_w），兼容 wave64 与 Vulkan/OpenCL 子组。
 * 公共设备 helper（history_count / Philox / gumbel）由 ace_kernels.c 的 strata_ace_sampler 设备库注入。
 */
#include "ace.h"
#include <math.h>

ACE_KERNEL(ace_sampler_split_part,
    typedef struct {
        const float* logits;
        int n_vocab;
        const int* history;
        int history_len;
        int penalty_last_n;
        float penalty_repeat;
        float penalty_freq;
        float penalty_present;
        const float* logit_bias;
        int k;
        int n_blocks;
        int* cand;
    } strata_ace_sampler_split_part_args_t;

    void ace_sampler_split_part(strata_ace_sampler_split_part_args_t a) {
        const int t = BID_Y;
        const int warp = (int) (LID_X >> 5);
        const int lane = (int) (LID_X & 31);
        const int blo = (int) BID_X * 4096;
        const float* l = a.logits + (size_t) t * (size_t) a.n_vocab;

        const int* hrow = 0;
        int hlen = 0;
        if (a.history) {
            hrow = a.history + (size_t) t * (size_t) a.history_len;
            hlen = a.penalty_last_n < a.history_len ? a.penalty_last_n : a.history_len;
            if (hlen < 0) hlen = 0;
            hrow += a.history_len - hlen;
        }

        ACE_SHARED(unsigned int, bits, 128);
        const int use_bits = (hrow != 0 && hlen > 0) ? 1 : 0;
        if (use_bits) {
            for (int w = LID_X; w < 128; w += BSIZE_X) bits[w] = 0u;
            BARRIER();
            for (int i = LID_X; i < hlen; i += BSIZE_X) {
                const int h = hrow[i];
                if (h >= 0 && h < a.n_vocab && h >= blo && h - blo < 4096)
                    atomicOr(&bits[(h - blo) >> 5], 1u << ((h - blo) & 31));
            }
            BARRIER();
        }

        const float NEG = __int_as_float((int) 0xff800000u);
        const float POS = __int_as_float((int) 0x7f800000u);
        const int lo = blo + warp * 1024;
        float s[32];
        for (int j = 0; j < 32; ++j) {
            const int v = lo + 32 * j + lane;
            float x = NEG;
            if (v < a.n_vocab) {
                x = l[v];
                if (a.logit_bias) x += a.logit_bias[v];
            }
            s[j] = x;
        }
        if (use_bits) {
            for (int j = 0; j < 32; ++j) {
                const int v = lo + 32 * j + lane;
                const int b = v - blo;
                if (v < a.n_vocab && (bits[b >> 5] & (1u << (b & 31)))) {
                    const int cnt = strata_ace_sampler_hist_count(hrow, hlen, v);
                    if (cnt > 0) {
                        float x = s[j];
                        if (x <= 0.0f) x *= a.penalty_repeat;
                        else           x /= a.penalty_repeat;
                        x -= (float) cnt * a.penalty_freq + a.penalty_present;
                        s[j] = x;
                    }
                }
            }
        }

        ACE_SHARED(int, wl_ids, 256);
        ACE_SHARED(float, wl_vals, 256);
        float prev_v = POS;
        int prev_i = -1;
        int i = 0;
        for (; i < a.k; ++i) {
            float b0 = NEG;
            float b1 = NEG;
            int i0 = a.n_vocab;
            int i1 = a.n_vocab;
            for (int j = 0; j < 32; j += 2) {
                const int v0 = lo + 32 * j + lane;
                const int v1 = v0 + 32;
                const float x0 = s[j];
                const float x1 = s[j + 1];
                if ((x0 < prev_v || (x0 == prev_v && v0 > prev_i)) && x0 > b0) { b0 = x0; i0 = v0; }
                if ((x1 < prev_v || (x1 == prev_v && v1 > prev_i)) && x1 > b1) { b1 = x1; i1 = v1; }
            }
            if (b1 > b0 || (b1 == b0 && i1 < i0)) { b0 = b1; i0 = i1; }
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = k_shuffle_xor_w(b0, off, 32);
                const int oi = k_shuffle_xor_w(i0, off, 32);
                if (ov > b0 || (ov == b0 && oi < i0)) { b0 = ov; i0 = oi; }
            }
            if (i0 >= a.n_vocab) break;
            if (lane == 0) {
                wl_ids[warp * 64 + i] = i0;
                wl_vals[warp * 64 + i] = b0;
            }
            prev_v = b0;
            prev_i = i0;
        }
        for (int r = i + lane; r < a.k; r += 32) {
            wl_ids[warp * 64 + r] = a.n_vocab;
            wl_vals[warp * 64 + r] = NEG;
        }
        BARRIER();

        /* 所有 32-lane 子组都执行同样的合并循环（不产生子组内分支），仅线程 0 写回全局 cand。 */
        float hv0 = NEG;
        float hv1 = NEG;
        int hi0 = a.n_vocab;
        int hi1 = a.n_vocab;
        int pos0 = 0;
        int pos1 = 0;
        if (lane < 4) {
            hi0 = wl_ids[lane * 64];
            hv0 = wl_vals[lane * 64];
        }
        const size_t base = ((size_t) t * (size_t) a.n_blocks + (size_t) BID_X) * (size_t) a.k;
        int* cid = a.cand;
        float* cv = (float*) (cid + 1);
        for (int r = 0; r < a.k; ++r) {
            float bv = hv0;
            int bi = hi0;
            if (hv1 > bv || (hv1 == bv && hi1 < bi)) { bv = hv1; bi = hi1; }
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = k_shuffle_xor_w(bv, off, 32);
                const int oi = k_shuffle_xor_w(bi, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (LID_X == 0) {
                cid[2 * (base + (size_t) r)] = bi;
                cv[2 * (base + (size_t) r)] = bv;
            }
            if (bi < a.n_vocab) {
                if (hi0 == bi) {
                    ++pos0;
                    if (pos0 < a.k) {
                        hi0 = wl_ids[lane * 64 + pos0];
                        hv0 = wl_vals[lane * 64 + pos0];
                    } else {
                        hi0 = a.n_vocab;
                        hv0 = NEG;
                    }
                }
                if (hi1 == bi) {
                    ++pos1;
                    if (pos1 < a.k) {
                        hi1 = wl_ids[(lane + 32) * 64 + pos1];
                        hv1 = wl_vals[(lane + 32) * 64 + pos1];
                    } else {
                        hi1 = a.n_vocab;
                        hv1 = NEG;
                    }
                }
            }
        }
    }
)

ace_kernel_t strata_ace_get_sampler_split_part(void) { return _ace_get_ace_sampler_split_part(); }


ACE_KERNEL(ace_sampler_split_merge,
    typedef struct {
        const int* cand;
        int n_blocks;
        int n_vocab;
        float top_p;
        float min_p;
        float temperature;
        int min_keep;
        unsigned long long seed;
        unsigned long long counter;
        int gumbel;
        int k;
        int* out;
    } strata_ace_sampler_split_merge_args_t;

    void ace_sampler_split_merge(strata_ace_sampler_split_merge_args_t a) {
        const int t = BID_X;
        const int lane = (int) (LID_X & 31);
        const float NEG = __int_as_float((int) 0xff800000u);
        ACE_SHARED(int, sel_ids, 64);
        ACE_SHARED(float, sel_logit, 64);

        const int* cid = a.cand;
        const float* cv = (const float*) (cid + 1);
        const size_t base = (size_t) t * (size_t) a.n_blocks * (size_t) a.k;
        float hv0 = NEG;
        float hv1 = NEG;
        int hi0 = a.n_vocab;
        int hi1 = a.n_vocab;
        int pos0 = 0;
        int pos1 = 0;
        if (lane < a.n_blocks) {
            const size_t idx = base + (size_t) lane * (size_t) a.k;
            hi0 = cid[2 * idx];
            hv0 = cv[2 * idx];
        }
        if (lane + 32 < a.n_blocks) {
            const size_t idx = base + (size_t) (lane + 32) * (size_t) a.k;
            hi1 = cid[2 * idx];
            hv1 = cv[2 * idx];
        }
        for (int r = 0; r < a.k; ++r) {
            float bv = hv0;
            int bi = hi0;
            if (hv1 > bv || (hv1 == bv && hi1 < bi)) { bv = hv1; bi = hi1; }
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = k_shuffle_xor_w(bv, off, 32);
                const int oi = k_shuffle_xor_w(bi, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                sel_ids[r] = (bi < a.n_vocab) ? bi : 0;
                sel_logit[r] = bv;
            }
            if (bi < a.n_vocab) {
                if (hi0 == bi) {
                    ++pos0;
                    if (pos0 < a.k && lane < a.n_blocks) {
                        const size_t idx = base + (size_t) lane * (size_t) a.k + (size_t) pos0;
                        hi0 = cid[2 * idx];
                        hv0 = cv[2 * idx];
                    } else {
                        hi0 = a.n_vocab;
                        hv0 = NEG;
                    }
                }
                if (hi1 == bi) {
                    ++pos1;
                    if (pos1 < a.k && lane + 32 < a.n_blocks) {
                        const size_t idx = base + (size_t) (lane + 32) * (size_t) a.k + (size_t) pos1;
                        hi1 = cid[2 * idx];
                        hv1 = cv[2 * idx];
                    } else {
                        hi1 = a.n_vocab;
                        hv1 = NEG;
                    }
                }
            }
        }

        if (lane == 0) {
            const int k = a.k;
            const float inv_t = a.temperature > 0.0f ? 1.0f / a.temperature : 0.0f;
            int n_keep = k;
            float mx = sel_logit[0];
            for (int i = 1; i < k; ++i) mx = fmaxf(mx, sel_logit[i]);
            if (a.top_p < 1.0f) {
                double sum = 0.0;
                for (int i = 0; i < k; ++i) sum += exp((double) sel_logit[i] - (double) mx);
                double cum = 0.0;
                int cut = k;
                for (int i = 0; i < k; ++i) {
                    cum += exp((double) sel_logit[i] - (double) mx) / sum;
                    if (cum >= (double) a.top_p) { cut = i + 1; break; }
                }
                if (cut < a.min_keep) cut = a.min_keep < k ? a.min_keep : k;
                n_keep = cut;
            }
            if (a.min_p > 0.0f) {
                const float thresh = sel_logit[0] + klog(a.min_p);
                for (int i = 0; i < n_keep; ++i) {
                    if (sel_logit[i] < thresh) { n_keep = i; break; }
                }
            }
            float smx = sel_logit[0] * inv_t;
            for (int i = 1; i < n_keep; ++i) smx = fmaxf(smx, sel_logit[i] * inv_t);
            double sum = 0.0;
            for (int i = 0; i < n_keep; ++i) sum += exp((double) (sel_logit[i] * inv_t) - (double) smx);
            int pi = n_keep > 0 ? n_keep - 1 : 0;
            int pick = sel_ids[pi];
            if (a.gumbel) {
                double best = -1.0;
                for (int i = 0; i < n_keep; ++i) {
                    const double r = exp((double) (sel_logit[i] * inv_t) - (double) smx) / sum /
                                     strata_ace_sampler_gumbel_exp(a.seed, a.counter + (unsigned long long) t,
                                                                   (unsigned int) sel_ids[i]);
                    if (r > best) { best = r; pick = sel_ids[i]; pi = i; }
                }
            } else {
                const float u = strata_ace_sampler_philox_uniform(a.seed, a.counter + (unsigned long long) t);
                double cum = 0.0;
                for (int i = 0; i < n_keep; ++i) {
                    cum += exp((double) (sel_logit[i] * inv_t) - (double) smx) / sum;
                    if ((double) u < cum) { pick = sel_ids[i]; break; }
                }
            }
            a.out[t] = pick;
        }
    }
)

ace_kernel_t strata_ace_get_sampler_split_merge(void) { return _ace_get_ace_sampler_split_merge(); }


ACE_KERNEL(ace_sampler_one_block,
    typedef struct {
        const float* logits;
        int n_vocab;
        const int* history;
        int history_len;
        int top_k;
        float top_p;
        float min_p;
        float temperature;
        int min_keep;
        int penalty_last_n;
        float penalty_repeat;
        float penalty_freq;
        float penalty_present;
        unsigned long long seed;
        unsigned long long counter;
        const float* logit_bias;
        int gumbel;
        int* out;
    } strata_ace_sampler_one_block_args_t;

    void ace_sampler_one_block(strata_ace_sampler_one_block_args_t a) {
        const int t = BID_X;
        const float* l = a.logits + (size_t) t * (size_t) a.n_vocab;
        const int* hrow_in = a.history ? a.history + (size_t) t * (size_t) a.history_len : 0;
        const int* hrow = hrow_in;
        int hlen = 0;
        if (hrow) {
            hlen = a.penalty_last_n < a.history_len ? a.penalty_last_n : a.history_len;
            if (hlen < 0) hlen = 0;
            hrow = hrow_in + a.history_len - hlen;
        }

        ACE_SHARED(unsigned int, penal_bits, 8192);
        const int bits_words = (a.n_vocab + 31) / 32;
        const int use_bits = (hrow != 0 && hlen > 0 && bits_words > 0) ? 1 : 0;
        if (use_bits) {
            for (int w = LID_X; w < bits_words; w += BSIZE_X) penal_bits[w] = 0u;
            BARRIER();
            for (int i = LID_X; i < hlen; i += BSIZE_X) {
                const int h = hrow[i];
                if (h >= 0 && h < a.n_vocab)
                    atomicOr(&penal_bits[h >> 5], 1u << (h & 31));
            }
            BARRIER();
        }

        const float NEG = __int_as_float((int) 0xff800000u);
        const float POS = __int_as_float((int) 0x7f800000u);
        int k = (a.top_k > 0 && a.top_k < 64) ? a.top_k : 64;
        if (k > a.n_vocab) k = a.n_vocab;

        ACE_SHARED(int, sel_ids, 64);
        ACE_SHARED(float, sel_logit, 64);
        ACE_SHARED(float, sv, 32);
        ACE_SHARED(int, si, 32);
        const int warp = (int) (LID_X >> 5);
        const int lane = (int) (LID_X & 31);
        float prev_v = POS;
        int prev_i = -1;
        for (int i = 0; i < k; ++i) {
            float bv = NEG;
            int best = a.n_vocab;
            for (int v = LID_X; v < a.n_vocab; v += BSIZE_X) {
                float s = a.logit_bias ? l[v] + a.logit_bias[v] : l[v];
                if (use_bits && (penal_bits[v >> 5] & (1u << (v & 31)))) {
                    const int cnt = strata_ace_sampler_hist_count(hrow, hlen, v);
                    if (cnt > 0) {
                        if (s <= 0.0f) s *= a.penalty_repeat;
                        else           s /= a.penalty_repeat;
                        s -= (float) cnt * a.penalty_freq + a.penalty_present;
                    }
                }
                if ((s < prev_v || (s == prev_v && v > prev_i)) && s > bv) { bv = s; best = v; }
            }
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = k_shuffle_down_w(bv, off, 32);
                const int oi = k_shuffle_down_w(best, off, 32);
                if (ov > bv || (ov == bv && oi < best)) { bv = ov; best = oi; }
            }
            if (lane == 0) { sv[warp] = bv; si[warp] = best; }
            BARRIER();
            const int nw = (BSIZE_X + 31) >> 5;
            float wv = lane < nw ? sv[lane] : NEG;
            int wi = lane < nw ? si[lane] : a.n_vocab;
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = k_shuffle_down_w(wv, off, 32);
                const int oi = k_shuffle_down_w(wi, off, 32);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (LID_X == 0) {
                sel_ids[i] = (wi < a.n_vocab) ? wi : 0;
                sel_logit[i] = wv;
            }
            BARRIER();
            prev_v = sel_logit[i];
            prev_i = sel_ids[i];
        }

        if (LID_X == 0) {
            const float inv_t = a.temperature > 0.0f ? 1.0f / a.temperature : 0.0f;
            int n_keep = k;
            float mx = sel_logit[0];
            for (int i = 1; i < k; ++i) mx = fmaxf(mx, sel_logit[i]);
            if (a.top_p < 1.0f) {
                double sum = 0.0;
                for (int i = 0; i < k; ++i) sum += exp((double) sel_logit[i] - (double) mx);
                double cum = 0.0;
                int cut = k;
                for (int i = 0; i < k; ++i) {
                    cum += exp((double) sel_logit[i] - (double) mx) / sum;
                    if (cum >= (double) a.top_p) { cut = i + 1; break; }
                }
                if (cut < a.min_keep) cut = a.min_keep < k ? a.min_keep : k;
                n_keep = cut;
            }
            if (a.min_p > 0.0f) {
                const float thresh = sel_logit[0] + klog(a.min_p);
                for (int i = 0; i < n_keep; ++i) {
                    if (sel_logit[i] < thresh) { n_keep = i; break; }
                }
            }
            float smx = sel_logit[0] * inv_t;
            for (int i = 1; i < n_keep; ++i) smx = fmaxf(smx, sel_logit[i] * inv_t);
            double sum = 0.0;
            for (int i = 0; i < n_keep; ++i) sum += exp((double) (sel_logit[i] * inv_t) - (double) smx);
            int pi = n_keep > 0 ? n_keep - 1 : 0;
            int pick = sel_ids[pi];
            if (a.gumbel) {
                double best = -1.0;
                for (int i = 0; i < n_keep; ++i) {
                    const double r = exp((double) (sel_logit[i] * inv_t) - (double) smx) / sum /
                                     strata_ace_sampler_gumbel_exp(a.seed, a.counter + (unsigned long long) t,
                                                                   (unsigned int) sel_ids[i]);
                    if (r > best) { best = r; pick = sel_ids[i]; pi = i; }
                }
            } else {
                const float u = strata_ace_sampler_philox_uniform(a.seed, a.counter + (unsigned long long) t);
                double cum = 0.0;
                for (int i = 0; i < n_keep; ++i) {
                    cum += exp((double) (sel_logit[i] * inv_t) - (double) smx) / sum;
                    if ((double) u < cum) { pick = sel_ids[i]; break; }
                }
            }
            a.out[t] = pick;
        }
    }
)

ace_kernel_t strata_ace_get_sampler_one_block(void) { return _ace_get_ace_sampler_one_block(); }
