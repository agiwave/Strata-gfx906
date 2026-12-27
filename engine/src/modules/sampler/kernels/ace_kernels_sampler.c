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
        const int wave = k_wave_size() > 0 ? k_wave_size() : 1;
        const int lane = (int) (LID_X % wave);
        const int warp = (int) (LID_X / wave);
        const int blo = (int) BID_X * 4096;
        const int nwarps = (int) (BSIZE_X / wave);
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
                    atomic_or(&bits[(h - blo) >> 5], 1u << ((h - blo) & 31));
            }
            BARRIER();
        }

        const float NEG = strata_ace_u32_as_f32((int) 0xff800000u);
        const float POS = strata_ace_u32_as_f32((int) 0x7f800000u);
        /* 块跨 4096 logits、每线程固定 8 个值；warp 宽度取自 ACE k_wave_size()。 */
        const int lo = blo + warp * (8 * wave);
        float s[8];
        for (int j = 0; j < 8; ++j) {
            const int v = lo + wave * j + lane;
            float x = NEG;
            if (v < a.n_vocab) {
                x = l[v];
                if (a.logit_bias) x += a.logit_bias[v];
            }
            if (!(x == x)) x = NEG;
            s[j] = x;
        }
        if (use_bits) {
            for (int j = 0; j < 8; ++j) {
                const int v = lo + wave * j + lane;
                const int b = v - blo;
                if (v < a.n_vocab && (bits[b >> 5] & (1u << (b & 31)))) {
                    int cnt = 0;
                    for (int hist_i = 0; hist_i < hlen; ++hist_i) if (hrow[hist_i] == v) ++cnt;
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

        ACE_SHARED(int, wl_ids, 1024);
        ACE_SHARED(float, wl_vals, 1024);
        /* 每 lane 8 个值先做 8 元素 bitonic 排序（值降序、下标升序），再在 warp 内
         * 做整波前归并：每轮只需 log2(wave) 步 shuffle + 获胜 lane 寄存器移位。 */
        float v0 = s[0];
        float v1 = s[1];
        float v2 = s[2];
        float v3 = s[3];
        float v4 = s[4];
        float v5 = s[5];
        float v6 = s[6];
        float v7 = s[7];
        int id0 = lo + 0 * wave + lane;
        int id1 = lo + 1 * wave + lane;
        int id2 = lo + 2 * wave + lane;
        int id3 = lo + 3 * wave + lane;
        int id4 = lo + 4 * wave + lane;
        int id5 = lo + 5 * wave + lane;
        int id6 = lo + 6 * wave + lane;
        int id7 = lo + 7 * wave + lane;
        if ((v1 > v0 || (v1 == v0 && id1 < id0))) { float tv=v0; v0=v1; v1=tv; int ti=id0; id0=id1; id1=ti; }
        if ((v2 > v3 || (v2 == v3 && id2 < id3))) { float tv=v2; v2=v3; v3=tv; int ti=id2; id2=id3; id3=ti; }
        if ((v5 > v4 || (v5 == v4 && id5 < id4))) { float tv=v4; v4=v5; v5=tv; int ti=id4; id4=id5; id5=ti; }
        if ((v6 > v7 || (v6 == v7 && id6 < id7))) { float tv=v6; v6=v7; v7=tv; int ti=id6; id6=id7; id7=ti; }
        if ((v2 > v0 || (v2 == v0 && id2 < id0))) { float tv=v0; v0=v2; v2=tv; int ti=id0; id0=id2; id2=ti; }
        if ((v3 > v1 || (v3 == v1 && id3 < id1))) { float tv=v1; v1=v3; v3=tv; int ti=id1; id1=id3; id3=ti; }
        if ((v4 > v6 || (v4 == v6 && id4 < id6))) { float tv=v4; v4=v6; v6=tv; int ti=id4; id4=id6; id6=ti; }
        if ((v5 > v7 || (v5 == v7 && id5 < id7))) { float tv=v5; v5=v7; v7=tv; int ti=id5; id5=id7; id7=ti; }
        if ((v1 > v0 || (v1 == v0 && id1 < id0))) { float tv=v0; v0=v1; v1=tv; int ti=id0; id0=id1; id1=ti; }
        if ((v3 > v2 || (v3 == v2 && id3 < id2))) { float tv=v2; v2=v3; v3=tv; int ti=id2; id2=id3; id3=ti; }
        if ((v4 > v5 || (v4 == v5 && id4 < id5))) { float tv=v4; v4=v5; v5=tv; int ti=id4; id4=id5; id5=ti; }
        if ((v6 > v7 || (v6 == v7 && id6 < id7))) { float tv=v6; v6=v7; v7=tv; int ti=id6; id6=id7; id7=ti; }
        if ((v4 > v0 || (v4 == v0 && id4 < id0))) { float tv=v0; v0=v4; v4=tv; int ti=id0; id0=id4; id4=ti; }
        if ((v5 > v1 || (v5 == v1 && id5 < id1))) { float tv=v1; v1=v5; v5=tv; int ti=id1; id1=id5; id5=ti; }
        if ((v6 > v2 || (v6 == v2 && id6 < id2))) { float tv=v2; v2=v6; v6=tv; int ti=id2; id2=id6; id6=ti; }
        if ((v7 > v3 || (v7 == v3 && id7 < id3))) { float tv=v3; v3=v7; v7=tv; int ti=id3; id3=id7; id7=ti; }
        if ((v2 > v0 || (v2 == v0 && id2 < id0))) { float tv=v0; v0=v2; v2=tv; int ti=id0; id0=id2; id2=ti; }
        if ((v3 > v1 || (v3 == v1 && id3 < id1))) { float tv=v1; v1=v3; v3=tv; int ti=id1; id1=id3; id3=ti; }
        if ((v6 > v4 || (v6 == v4 && id6 < id4))) { float tv=v4; v4=v6; v6=tv; int ti=id4; id4=id6; id6=ti; }
        if ((v7 > v5 || (v7 == v5 && id7 < id5))) { float tv=v5; v5=v7; v7=tv; int ti=id5; id5=id7; id7=ti; }
        if ((v1 > v0 || (v1 == v0 && id1 < id0))) { float tv=v0; v0=v1; v1=tv; int ti=id0; id0=id1; id1=ti; }
        if ((v3 > v2 || (v3 == v2 && id3 < id2))) { float tv=v2; v2=v3; v3=tv; int ti=id2; id2=id3; id3=ti; }
        if ((v5 > v4 || (v5 == v4 && id5 < id4))) { float tv=v4; v4=v5; v5=tv; int ti=id4; id4=id5; id5=ti; }
        if ((v7 > v6 || (v7 == v6 && id7 < id6))) { float tv=v6; v6=v7; v7=tv; int ti=id6; id6=id7; id7=ti; }
        int i = 0;
        for (; i < a.k; ++i) {
            float b0 = v0;
            int i0 = id0;
            for (int off = wave >> 1; off > 0; off >>= 1) {
                const float ov = k_shuffle_xor(b0, off);
                const int oi = k_shuffle_xor(i0, off);
                if (ov > b0 || (ov == b0 && oi < i0)) { b0 = ov; i0 = oi; }
            }
            if (i0 >= a.n_vocab) break;
            if (lane == 0) {
                wl_ids[warp * 64 + i] = i0;
                wl_vals[warp * 64 + i] = b0;
            }
            if (id0 == i0) {
                v0 = v1; v1 = v2; v2 = v3; v3 = v4;
                v4 = v5; v5 = v6; v6 = v7; v7 = NEG;
                id0 = id1; id1 = id2; id2 = id3; id3 = id4;
                id4 = id5; id5 = id6; id6 = id7; id7 = a.n_vocab;
            }
        }
        for (int r = i + lane; r < a.k; r += wave) {
            wl_ids[warp * 64 + r] = a.n_vocab;
            wl_vals[warp * 64 + r] = NEG;
        }
        BARRIER();

        if (LID_X >= wave) return;
        float hv0 = NEG;
        int hi0 = a.n_vocab;
        int pos0 = 0;
        if (lane < nwarps) {
            hi0 = wl_ids[lane * 64];
            hv0 = wl_vals[lane * 64];
        }
        const size_t base = ((size_t) t * (size_t) a.n_blocks + (size_t) BID_X) * (size_t) a.k;
        int* cid = a.cand;
        float* cv = (float*) (cid + 1);
        for (int r = 0; r < a.k; ++r) {
            float bv = hv0;
            int bi = hi0;
            for (int off = wave >> 1; off > 0; off >>= 1) {
                const float ov = k_shuffle_xor(bv, off);
                const int oi = k_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (LID_X == 0) {
                cid[2 * (base + (size_t) r)] = bi;
                cv[2 * (base + (size_t) r)] = bv;
            }
            if (bi < a.n_vocab && hi0 == bi) {
                ++pos0;
                if (pos0 < a.k) {
                    hi0 = wl_ids[lane * 64 + pos0];
                    hv0 = wl_vals[lane * 64 + pos0];
                } else {
                    hi0 = a.n_vocab;
                    hv0 = NEG;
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
        const int tid = LID_X;
        const int wave = k_wave_size() > 0 ? k_wave_size() : 1;
        const int lane = tid % wave;
        const float NEG = strata_ace_u32_as_f32((int) 0xff800000u);
        ACE_SHARED(int, s_id, 4096);
        ACE_SHARED(float, s_val, 4096);
        ACE_SHARED(int, sel_ids, 64);
        ACE_SHARED(float, sel_logit, 64);
        ACE_SHARED(double, s_ex, 64);
        ACE_SHARED(float, s_bcast, 8);
        ACE_SHARED(double, s_d, 2);
        ACE_SHARED(int, s_keep, 1);

        const int* cid = a.cand;
        const float* cv = (const float*) (cid + 1);
        const size_t base = (size_t) t * (size_t) a.n_blocks * (size_t) a.k;
        const int total = a.n_blocks * a.k;
        for (int q = tid; q < total; q += (int) BSIZE_X) {
            s_id[q] = cid[2 * (base + (size_t) q)];
            s_val[q] = cv[2 * (base + (size_t) q)];
        }
        BARRIER();

        if (tid < wave) {
            const int nb = a.n_blocks;
            const int kk = a.k;
            float hv0 = NEG;
            float hv1 = NEG;
            int hi0 = a.n_vocab;
            int hi1 = a.n_vocab;
            int pos0 = 0;
            int pos1 = 0;
            if (lane < nb) {
                hi0 = s_id[lane * kk];
                hv0 = s_val[lane * kk];
            }
            if (lane + wave < nb) {
                hi1 = s_id[(lane + wave) * kk];
                hv1 = s_val[(lane + wave) * kk];
            }
            for (int r = 0; r < kk; ++r) {
                float bv = hv0;
                int bi = hi0;
                if (hv1 > bv || (hv1 == bv && hi1 < bi)) { bv = hv1; bi = hi1; }
                for (int off = wave >> 1; off > 0; off >>= 1) {
                    const float ov = k_shuffle_xor(bv, off);
                    const int oi = (int) k_shuffle_xor(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) {
                    sel_ids[r] = (bi < a.n_vocab) ? bi : 0;
                    sel_logit[r] = bv;
                }
                if (bi < a.n_vocab) {
                    if (hi0 == bi) {
                        ++pos0;
                        if (pos0 < kk && lane < nb) {
                            hi0 = s_id[lane * kk + pos0];
                            hv0 = s_val[lane * kk + pos0];
                        } else {
                            hi0 = a.n_vocab;
                            hv0 = NEG;
                        }
                    }
                    if (hi1 == bi) {
                        ++pos1;
                        if (pos1 < kk && lane + wave < nb) {
                            hi1 = s_id[(lane + wave) * kk + pos1];
                            hv1 = s_val[(lane + wave) * kk + pos1];
                        } else {
                            hi1 = a.n_vocab;
                            hv1 = NEG;
                        }
                    }
                }
            }
        }
        BARRIER();

        const int k = a.k;
        const float inv_t = a.temperature > 0.0f ? 1.0f / a.temperature : 0.0f;
        if (tid == 0) {
            s_keep[0] = k;
            if (a.top_p < 1.0f) {
                float mx = sel_logit[0];
                for (int i = 1; i < k; ++i) mx = fmaxf(mx, sel_logit[i]);
                s_bcast[0] = mx;
            }
        }
        BARRIER();
        if (a.top_p < 1.0f) {
            if (tid < k) s_ex[tid] = exp((double) sel_logit[tid] - (double) s_bcast[0]);
            BARRIER();
            if (tid == 0) {
                double sum = 0.0;
                for (int i = 0; i < k; ++i) sum += s_ex[i];
                double cum = 0.0;
                int cut = k;
                for (int i = 0; i < k; ++i) {
                    cum += s_ex[i] / sum;
                    if (cum >= (double) a.top_p) { cut = i + 1; break; }
                }
                if (cut < a.min_keep) cut = a.min_keep < k ? a.min_keep : k;
                s_keep[0] = cut;
            }
            BARRIER();
        }
        if (a.min_p > 0.0f) {
            if (tid == 0) {
                int nk = s_keep[0];
                const float thresh = sel_logit[0] + klog(a.min_p);
                for (int i = 0; i < nk; ++i) {
                    if (sel_logit[i] < thresh) { nk = i; break; }
                }
                s_keep[0] = nk;
            }
            BARRIER();
        }
        if (tid == 0) {
            const int nk = s_keep[0];
            float smx = sel_logit[0] * inv_t;
            for (int i = 1; i < nk; ++i) smx = fmaxf(smx, sel_logit[i] * inv_t);
            s_bcast[1] = smx;
        }
        BARRIER();
        const int n_keep = s_keep[0];
        if (tid < n_keep) s_ex[tid] = exp((double) (sel_logit[tid] * inv_t) - (double) s_bcast[1]);
        BARRIER();
        if (tid == 0) {
            double sum = 0.0;
            for (int i = 0; i < n_keep; ++i) sum += s_ex[i];
            s_d[0] = sum;
        }
        BARRIER();
        if (a.gumbel) {
            if (tid < n_keep) {
                s_ex[tid] = s_ex[tid] / s_d[0] /
                            strata_ace_sampler_gumbel_exp(a.seed, a.counter + (unsigned long long) t,
                                                          (unsigned int) sel_ids[tid]);
            }
            BARRIER();
            if (tid == 0) {
                double best = -1.0;
                int pick = sel_ids[n_keep > 0 ? n_keep - 1 : 0];
                for (int i = 0; i < n_keep; ++i) {
                    const double r = s_ex[i];
                    if (r > best) { best = r; pick = sel_ids[i]; }
                }
                a.out[t] = pick;
            }
        } else {
            if (tid < n_keep) s_ex[tid] = s_ex[tid] / s_d[0];
            BARRIER();
            if (tid == 0) {
                const float u = strata_ace_sampler_philox_uniform(a.seed, a.counter + (unsigned long long) t);
                double cum = 0.0;
                int pick = sel_ids[n_keep > 0 ? n_keep - 1 : 0];
                for (int i = 0; i < n_keep; ++i) {
                    cum += s_ex[i];
                    if ((double) u < cum) { pick = sel_ids[i]; break; }
                }
                a.out[t] = pick;
            }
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
                    atomic_or(&penal_bits[h >> 5], 1u << (h & 31));
            }
            BARRIER();
        }

        const float NEG = strata_ace_u32_as_f32((int) 0xff800000u);
        const float POS = strata_ace_u32_as_f32((int) 0x7f800000u);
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
                    int cnt = 0;
                    for (int hist_i = 0; hist_i < hlen; ++hist_i) if (hrow[hist_i] == v) ++cnt;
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

ACE_KERNEL(ace_sampler_greedy_merge,
    void ace_sampler_greedy_merge(const int* cand, int n_blocks, int n_vocab, int* out) {
        const int t = BID_X;
        const int tid = LID_X;
        const int wave = k_wave_size() > 0 ? k_wave_size() : 1;
        const float NEG = strata_ace_u32_as_f32(0xff800000u);
        const int* row = cand + (size_t) t * (size_t) n_blocks * 2;
        float bv = NEG;
        int best = n_vocab;
        for (int i = tid; i < n_blocks; i += BSIZE_X) {
            const int id = row[2 * i];
            const float v = strata_ace_u32_as_f32((unsigned int) row[2 * i + 1]);
            if (v > NEG && (v > bv || (v == bv && id < best))) { bv = v; best = id; }
        }
        for (int off = wave >> 1; off >= 1; off >>= 1) {
            const float ov = k_shuffle_xor(bv, off);
            const int oi = (int) k_shuffle_xor(best, off);
            if (ov > bv || (ov == bv && oi < best)) { bv = ov; best = oi; }
        }
        if (tid == 0) out[t] = (best < n_vocab && bv > NEG) ? best : 0;
    }
)

ace_kernel_t strata_ace_get_sampler_greedy_merge(void) { return _ace_get_ace_sampler_greedy_merge(); }

/* 非贪心投机验证窗口（sample_tokens_spec）：把 split top_k 的块候选合并成每行分布 p，
 * 按 spec_prob.hpp 的拒绝采样规则对草稿逐行接受/拒绝并采样残差；最后一行做普通采样。
 * 所有 double 运算顺序与原生 sampler 链一致，保证跨后端可复现。 */
ACE_KERNEL(ace_sampler_spec_verify_merge,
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
        int k;
        int n_tokens;
        const int* dtok;
        const int* qbuf;
        int n_q;
        int* out;
        int augmented;
    } strata_ace_sampler_spec_verify_merge_args_t;

    void ace_sampler_spec_verify_merge(strata_ace_sampler_spec_verify_merge_args_t a) {
        const int t = BID_X;
        const int tid = LID_X;
        const int wave = k_wave_size() > 0 ? k_wave_size() : 1;
        const int lane = tid % wave;
        const float NEG = strata_ace_u32_as_f32((int) 0xff800000u);
        ACE_SHARED(int, s_id, 4096);
        ACE_SHARED(float, s_val, 4096);
        ACE_SHARED(int, sel_ids, 64);
        ACE_SHARED(float, sel_logit, 64);
        ACE_SHARED(double, ex, 64);
        ACE_SHARED(double, rw, 64);
        ACE_SHARED(float, s_bcast, 8);
        ACE_SHARED(double, s_d, 2);
        ACE_SHARED(int, s_keep, 1);

        const int* cid = a.cand;
        const float* cv = (const float*) (cid + 1);
        const size_t base = (size_t) t * (size_t) a.n_blocks * (size_t) a.k;
        const int total = a.n_blocks * a.k;
        for (int q = tid; q < total; q += (int) BSIZE_X) {
            s_id[q] = cid[2 * (base + (size_t) q)];
            s_val[q] = cv[2 * (base + (size_t) q)];
        }
        BARRIER();

        if (tid < wave) {
            const int nb = a.n_blocks;
            const int kk = a.k;
            float hv0 = NEG;
            float hv1 = NEG;
            int hi0 = a.n_vocab;
            int hi1 = a.n_vocab;
            int pos0 = 0;
            int pos1 = 0;
            if (lane < nb) { hi0 = s_id[lane * kk]; hv0 = s_val[lane * kk]; }
            if (lane + wave < nb) { hi1 = s_id[(lane + wave) * kk]; hv1 = s_val[(lane + wave) * kk]; }
            for (int r = 0; r < kk; ++r) {
                float bv = hv0;
                int bi = hi0;
                if (hv1 > bv || (hv1 == bv && hi1 < bi)) { bv = hv1; bi = hi1; }
                for (int off = wave >> 1; off > 0; off >>= 1) {
                    const float ov = k_shuffle_xor(bv, off);
                    const int oi = (int) k_shuffle_xor(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) {
                    sel_ids[r] = (bi < a.n_vocab) ? bi : 0;
                    sel_logit[r] = bv;
                }
                if (bi < a.n_vocab) {
                    if (hi0 == bi) {
                        ++pos0;
                        if (pos0 < kk && lane < nb) {
                            hi0 = s_id[lane * kk + pos0];
                            hv0 = s_val[lane * kk + pos0];
                        } else { hi0 = a.n_vocab; hv0 = NEG; }
                    }
                    if (hi1 == bi) {
                        ++pos1;
                        if (pos1 < kk && lane + wave < nb) {
                            hi1 = s_id[(lane + wave) * kk + pos1];
                            hv1 = s_val[(lane + wave) * kk + pos1];
                        } else { hi1 = a.n_vocab; hv1 = NEG; }
                    }
                }
            }
        }
        BARRIER();

        const int k = a.k;
        const float inv_t = a.temperature > 0.0f ? 1.0f / a.temperature : 0.0f;
        if (tid == 0) {
            s_keep[0] = k;
            if (a.top_p < 1.0f) {
                float mx = sel_logit[0];
                for (int i = 1; i < k; ++i) mx = fmaxf(mx, sel_logit[i]);
                s_bcast[0] = mx;
            }
        }
        BARRIER();
        if (a.top_p < 1.0f) {
            if (tid < k) ex[tid] = exp((double) sel_logit[tid] - (double) s_bcast[0]);
            BARRIER();
            if (tid == 0) {
                double sum = 0.0;
                for (int i = 0; i < k; ++i) sum += ex[i];
                double cum = 0.0;
                int cut = k;
                for (int i = 0; i < k; ++i) {
                    cum += ex[i] / sum;
                    if (cum >= (double) a.top_p) { cut = i + 1; break; }
                }
                if (cut < a.min_keep) cut = a.min_keep < k ? a.min_keep : k;
                s_keep[0] = cut;
            }
            BARRIER();
        }
        if (a.min_p > 0.0f) {
            if (tid == 0) {
                int nk = s_keep[0];
                const float thresh = sel_logit[0] + klog(a.min_p);
                for (int i = 0; i < nk; ++i) {
                    if (sel_logit[i] < thresh) { nk = i; break; }
                }
                s_keep[0] = nk;
            }
            BARRIER();
        }
        if (tid == 0) {
            const int nk = s_keep[0];
            float smx = sel_logit[0] * inv_t;
            for (int i = 1; i < nk; ++i) smx = fmaxf(smx, sel_logit[i] * inv_t);
            s_bcast[1] = smx;
        }
        BARRIER();
        const int n_keep = s_keep[0];
        if (tid < n_keep) ex[tid] = exp((double) (sel_logit[tid] * inv_t) - (double) s_bcast[1]);
        BARRIER();
        if (tid == 0) {
            double sum = 0.0;
            for (int i = 0; i < n_keep; ++i) sum += ex[i];
            s_d[0] = sum;
        }
        BARRIER();
        if (tid < n_keep) ex[tid] = ex[tid] / s_d[0];
        BARRIER();

        if (tid != 0) return;
        const unsigned long long pos = a.counter + (unsigned long long) t;
        const int d = (t < a.n_tokens - 1 && a.dtok) ? a.dtok[t] : -1;
        const int has_q = t < a.n_q;
        const int* qid = 0;
        const float* qpr = 0;
        if (a.qbuf && has_q) {
            qid = a.qbuf + (size_t) t * 128;
            qpr = (const float*) (qid + 64);
        }
        /* proposal 行类型：0=PlainBonus, 1=MuOffer, 2=PointOffer, 3=NullTail */
        int kind = 0;
        if (a.augmented) {
            if (t == a.n_tokens - 1) kind = (a.n_q == a.n_tokens) ? 3 : 0;
            else kind = has_q ? 1 : 2;
        }
        const int kProposalError = (int) 0x80000001u;
        int dec = 0; /* 0=plain, 1=accept, 2=reject, 3=error packet */
        int point = 1;
        if (d >= 0) {
            double pd = 0.0;
            for (int i = 0; i < n_keep; ++i)
                if (sel_ids[i] == d) { pd = ex[i]; break; }
            double qd = -1.0;
            if (qid) {
                for (int i = 0; i < 64 && qid[i] >= 0; ++i)
                    if (qid[i] == d) { qd = (double) qpr[i]; break; }
            }
            point = qd > 0.0 ? 0 : 1;
            const float u = strata_ace_sampler_philox_uniform(a.seed, pos | (1ull << 62));
            dec = (pd > 0.0 && (point ? (double) u < pd : (double) u * qd < pd)) ? 1 : 2;
            if (a.augmented && has_q && !(qd > 0.0 && qd <= 1.0e300)) dec = 3;
        }
        if (a.augmented) {
            if (kind == 1 && (d < 0 || d >= a.n_vocab)) dec = 3;
            if (kind == 3) { dec = 2; point = 0; }
        }
        int tok = 0;
        if (dec == 3) {
            tok = kProposalError;
        } else if (dec == 0) {
            const float u = strata_ace_sampler_philox_uniform(a.seed, pos);
            double cum = 0.0;
            tok = sel_ids[n_keep > 0 ? n_keep - 1 : 0];
            for (int i = 0; i < n_keep; ++i) {
                cum += ex[i];
                if ((double) u < cum) { tok = sel_ids[i]; break; }
            }
        } else if (dec == 1) {
            tok = d;
        } else {
            double sum = 0.0;
            for (int i = 0; i < n_keep; ++i) {
                double wi;
                if (point) {
                    wi = sel_ids[i] == d ? 0.0 : ex[i];
                } else {
                    double qi = 0.0;
                    if (qid) {
                        for (int j = 0; j < 64 && qid[j] >= 0; ++j)
                            if (qid[j] == sel_ids[i]) { qi = (double) qpr[j]; break; }
                    }
                    wi = ex[i] - qi;
                    if (wi < 0.0) wi = 0.0;
                }
                rw[i] = wi;
                sum += wi;
            }
            if (!(sum > 0.0)) {
                if (a.augmented) tok = kind == 3 ? kProposalError : d;
                else tok = d;
            } else {
                const float u = strata_ace_sampler_philox_uniform(a.seed, pos | (1ull << 63));
                double cum = 0.0;
                int last = -1;
                tok = sel_ids[0];
                int done = 0;
                for (int i = 0; i < n_keep; ++i) {
                    if (!(rw[i] > 0.0)) continue;
                    last = i;
                    cum += rw[i] / sum;
                    if ((double) u < cum) { tok = sel_ids[i]; done = 1; break; }
                }
                if (!done && last >= 0) tok = sel_ids[last];
            }
        }
        a.out[t] = tok;
    }
)

ace_kernel_t strata_ace_get_sampler_spec_verify_merge(void) { return _ace_get_ace_sampler_spec_verify_merge(); }

/* COUPLED DRAFT SAMPLING（STRATA_SPEC_COUPLED / STRATA_SPEC_PROB）：
 * stage 把映射宿主内存里的 SamplerParams/历史基座拷入设备；penalize 在原 logits 上按草稿链
 * 施加 penalties；merge 合并 split top_k 候选，按与验证行共享的 Philox counter 抽样，输出
 * id/prob（prob 模式同时写出 q 列表）。SamplerParams 设备布局与主机一致（80 字节）。 */
ACE_KERNEL(ace_sampler_coupled_stage,
    void ace_sampler_coupled_stage(const int* mapped_params, const int* mapped_hist,
                                   int* params, int* ring, int cap, int gumbel) {
        const volatile int* s = (const volatile int*) mapped_params;
        int* d = (int*) params;
        for (int i = (int) LID_X; i < 20; i += (int) BSIZE_X) d[i] = s[i];
        if (gumbel) ((unsigned char*) d)[72] = 1;
        const int plen = s[5];
        int h = 0;
        if (plen > 0) h = plen < cap ? plen : cap;
        const volatile int* vh = (const volatile int*) mapped_hist;
        int* r = (int*) ring;
        for (int i = cap - h + (int) LID_X; i < cap; i += (int) BSIZE_X) r[i] = vh[i];
    }
)

ace_kernel_t strata_ace_get_sampler_coupled_stage(void) { return _ace_get_ace_sampler_coupled_stage(); }

ACE_KERNEL(ace_sampler_coupled_penalize,
    void ace_sampler_coupled_penalize(float* logits, int nv, const int* id_to_sub, int id_vocab,
                                      const int* params, const int* ring, int cap, int j) {
        const int* pb = (const int*) params;
        const int plen = pb[5];
        int h = 0;
        if (plen > 0) h = plen < cap ? plen : cap;
        if (h <= 0) return;
        const float rep = ((const float*) pb)[6];
        const float freq = ((const float*) pb)[7];
        const float pres = ((const float*) pb)[8];
        const int* hrow = ring + cap + j - h;
        ACE_SHARED(unsigned int, seen, 8192);
        const int words = nv > 0 ? (nv + 31) / 32 : 0;
        for (int w = (int) LID_X; w < words; w += (int) BSIZE_X) seen[w] = 0u;
        BARRIER();
        for (int i = (int) LID_X; i < h; i += (int) BSIZE_X) {
            const int v = hrow[i];
            if (v < 0 || v >= id_vocab) continue;
            const int s = id_to_sub ? id_to_sub[v] : v;
            if (s < 0 || s >= nv) continue;
            const int w = s >> 5;
            if (w >= 8192) continue;
            const unsigned int bit = 1u << (s & 31);
            if (atomic_or(&seen[w], bit) & bit) continue;
            int cnt = 0;
            for (int hist_i = 0; hist_i < h; ++hist_i) if (hrow[hist_i] == v) ++cnt;
            if (cnt > 0) {
                float x = logits[s];
                if (x <= 0.0f) x *= rep;
                else x /= rep;
                x -= (float) cnt * freq + pres;
                logits[s] = x;
            }
        }
    }
)

ace_kernel_t strata_ace_get_sampler_coupled_penalize(void) { return _ace_get_ace_sampler_coupled_penalize(); }

ACE_KERNEL(ace_sampler_coupled_merge,
    void ace_sampler_coupled_merge(const int* cand, int n_blocks, int nv, int kpart,
                                   const int* params, const int* step_rec, const int* sub_to_id,
                                   int* ring, int cap, int j, int* out_id, float* out_prob,
                                   int prob_mode, int gate_pick, float tscale, int* qrow) {
        const int tid = (int) LID_X;
        const int wave = k_wave_size() > 0 ? k_wave_size() : 1;
        const int lane = tid % wave;
        const float NEG = strata_ace_u32_as_f32((int) 0xff800000u);
        const int* pb = (const int*) params;
        const int top_k = pb[0];
        int k = (top_k > 0 && top_k < 64) ? top_k : 64;
        if (k > nv) k = nv;
        ACE_SHARED(int, s_id, 4096);
        ACE_SHARED(float, s_val, 4096);
        ACE_SHARED(int, sel_ids, 64);
        ACE_SHARED(float, sel_logit, 64);
        ACE_SHARED(double, ex, 64);

        const int* cid = cand;
        const float* cv = (const float*) (cid + 1);
        const int total = n_blocks * kpart;
        for (int q = tid; q < total; q += (int) BSIZE_X) {
            s_id[q] = cid[2 * q];
            s_val[q] = cv[2 * q];
        }
        BARRIER();

        if (tid < wave) {
            float hv0 = NEG;
            float hv1 = NEG;
            int hi0 = nv;
            int hi1 = nv;
            int pos0 = 0;
            int pos1 = 0;
            if (lane < n_blocks) { hi0 = s_id[lane * kpart]; hv0 = s_val[lane * kpart]; }
            if (lane + wave < n_blocks) { hi1 = s_id[(lane + wave) * kpart]; hv1 = s_val[(lane + wave) * kpart]; }
            for (int r = 0; r < k; ++r) {
                float bv = hv0;
                int bi = hi0;
                if (hv1 > bv || (hv1 == bv && hi1 < bi)) { bv = hv1; bi = hi1; }
                for (int off = wave >> 1; off > 0; off >>= 1) {
                    const float ov = k_shuffle_xor(bv, off);
                    const int oi = (int) k_shuffle_xor(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) {
                    sel_ids[r] = (bi < nv) ? bi : 0;
                    sel_logit[r] = bv;
                }
                if (bi < nv) {
                    if (hi0 == bi) {
                        ++pos0;
                        if (pos0 < kpart && lane < n_blocks) {
                            hi0 = s_id[lane * kpart + pos0];
                            hv0 = s_val[lane * kpart + pos0];
                        } else { hi0 = nv; hv0 = NEG; }
                    }
                    if (hi1 == bi) {
                        ++pos1;
                        if (pos1 < kpart && lane + wave < n_blocks) {
                            hi1 = s_id[(lane + wave) * kpart + pos1];
                            hv1 = s_val[(lane + wave) * kpart + pos1];
                        } else { hi1 = nv; hv1 = NEG; }
                    }
                }
            }
        }
        BARRIER();
        if (tid != 0) return;

        const float top_p = ((const float*) pb)[1];
        const float min_p = ((const float*) pb)[2];
        float temperature = ((const float*) pb)[3];
        const int min_keep = pb[4];
        const unsigned long long seed = *(const unsigned long long*) ((const char*) pb + 40);
        const int greedy = (int) ((const unsigned char*) pb)[56];
        if (prob_mode) temperature *= tscale;
        const int use_greedy = greedy != 0 || temperature <= 0.0f;
        const float inv_t = temperature > 0.0f ? 1.0f / temperature : 0.0f;
        int n_keep = k;
        int pi = 0;
        int tok_sub = sel_ids[0];
        float prob = 1.0f;
        if (use_greedy) {
            ex[0] = 1.0;
            n_keep = 1;
        } else {
            float mx = sel_logit[0];
            for (int i = 1; i < k; ++i) mx = fmaxf(mx, sel_logit[i]);
            if (top_p < 1.0f) {
                double sum = 0.0;
                for (int i = 0; i < k; ++i) {
                    ex[i] = exp((double) sel_logit[i] - (double) mx);
                    sum += ex[i];
                }
                double cum = 0.0;
                int cut = k;
                for (int i = 0; i < k; ++i) {
                    if (sum > 0.0) cum += ex[i] / sum;
                    if (cum >= (double) top_p) { cut = i + 1; break; }
                }
                if (cut < min_keep) cut = min_keep < k ? min_keep : k;
                n_keep = cut;
            }
            if (min_p > 0.0f) {
                const float thresh = sel_logit[0] + klog(min_p);
                for (int i = 0; i < n_keep; ++i) {
                    if (sel_logit[i] < thresh) { n_keep = i; break; }
                }
            }
            float smx = sel_logit[0] * inv_t;
            for (int i = 1; i < n_keep; ++i) smx = fmaxf(smx, sel_logit[i] * inv_t);
            double sum = 0.0;
            for (int i = 0; i < n_keep; ++i) {
                ex[i] = exp((double) (sel_logit[i] * inv_t) - (double) smx);
                sum += ex[i];
            }
            if (sum > 0.0) {
                for (int i = 0; i < n_keep; ++i) ex[i] = ex[i] / sum;
            }
            unsigned long long pos = (unsigned long long) step_rec[0] + 1ull;
            if (prob_mode) pos |= (1ull << 61);
            const float u = strata_ace_sampler_philox_uniform(seed, pos);
            double cum = 0.0;
            pi = n_keep > 0 ? n_keep - 1 : 0;
            tok_sub = sel_ids[pi];
            for (int i = 0; i < n_keep; ++i) {
                cum += ex[i];
                if ((double) u < cum) { tok_sub = sel_ids[i]; pi = i; break; }
            }
            prob = n_keep > 0 ? (float) ex[pi] : 1.0f;
        }
        if (prob_mode && !gate_pick) prob = n_keep > 0 ? (float) ex[0] : 1.0f;
        const int tok_id = sub_to_id ? sub_to_id[tok_sub] : tok_sub;
        out_id[0] = tok_id;
        out_prob[0] = prob;
        ring[cap + j] = tok_id;
        if (prob_mode && qrow) {
            float* qpr = (float*) (qrow + 64);
            for (int i = 0; i < 64; ++i) {
                if (i < n_keep) {
                    const int s = sel_ids[i];
                    qrow[i] = sub_to_id ? sub_to_id[s] : s;
                    qpr[i] = (float) ex[i];
                } else {
                    qrow[i] = -1;
                    qpr[i] = 0.0f;
                }
            }
        }
    }
)

ace_kernel_t strata_ace_get_sampler_coupled_merge(void) { return _ace_get_ace_sampler_coupled_merge(); }
