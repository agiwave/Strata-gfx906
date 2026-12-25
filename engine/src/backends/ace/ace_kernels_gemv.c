/* src/backends/ace/ace_kernels_gemv.c - Strata 推理算子的 ACE_KERNEL 移植（按功能域拆分）。
 * 本文件只含 ACE_KERNEL 与 getter，公共设备库统一由 ace_kernels.c 注入，
 * 保证跨翻译单元的 helper 注册顺序与单一文件实现完全一致。 */
#include "ace.h"
#include <math.h>

/* ============================================================================
 * 9i：bf16 GEMV NT=8 / resident_plan / apply<false> / rms_rope_rows<false>
 *
 * ace_bf16_mmvf_multi256_nt8：bf16_f32_mmvf_multi_kernel<256,8,false,false>，
 *   每 block 256 线程处理一行权重、最多 8 个 token 激活；fast 路径与原生一致。
 * ace_resident_plan：resident_plan_kernel<128,false>，128 线程单块生成
 *   all-resident 专家计划（分组、起始偏移、指针与 token 映射）。
 * ace_apply_rope：native_rope.cu apply<false>，按行做双段 RoPE（32 对）。
 * ace_rms_rope_rows：prefill rms_rope_rows_kernel<false>，RMSNorm + 前 64 维
 *   RoPE；block_sum 顺序与原生一致（平方先舍入，再 32-lane XOR 归约）。
 * ========================================================================== */
ACE_KERNEL(ace_bf16_mmvf_multi256_nt8,
    void ace_bf16_mmvf_multi256_nt8(const float* x, long long ldx,
                                    const unsigned short* w, float* y,
                                    long long ldy, int n_in, int n_tok, int fast) {
        const int t = LID_X;
        const unsigned int* weights2 = (const unsigned int*)(w + (long long)BID_X * n_in);
        ACE_SHARED(float, partials, 256);
        if (t < 32) {
            for (int k = 0; k < 8; ++k) partials[k * 32 + t] = 0.0f;
        }
        BARRIER();
        float acc[8];
        for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
        if ((fast & 4) != 0 && n_in == 2048) {
            /* 展开顺序与原生相同：外层 qq，内层 k */
            for (int qq = 0; qq < 4; ++qq) {
                const unsigned int weight = weights2[t + qq * 256];
                const float w0 = strata_ace_u32_as_f32((weight & 0xffffu) << 16);
                const float w1 = strata_ace_u32_as_f32(weight & 0xffff0000u);
                for (int k = 0; k < 8; ++k) {
                    if (k < n_tok) {
                        const long long at = (long long)k * ldx + (t + qq * 256) * 2;
                        acc[k] = k_fma(w0, x[at], acc[k]);
                        acc[k] = k_fma(w1, x[at + 1], acc[k]);
                    }
                }
            }
        } else if (fast != 0 && n_in == 2560) {
            for (int qq = 0; qq < 5; ++qq) {
                const unsigned int weight = weights2[t + qq * 256];
                const float w0 = strata_ace_u32_as_f32((weight & 0xffffu) << 16);
                const float w1 = strata_ace_u32_as_f32(weight & 0xffff0000u);
                for (int k = 0; k < 8; ++k) {
                    if (k < n_tok) {
                        const long long at = (long long)k * ldx + (t + qq * 256) * 2;
                        acc[k] = k_fma(w0, x[at], acc[k]);
                        acc[k] = k_fma(w1, x[at + 1], acc[k]);
                    }
                }
            }
        } else {
            for (int pair = t; pair < n_in / 2; pair += 256) {
                const unsigned int weight = weights2[pair];
                const float w0 = strata_ace_u32_as_f32((weight & 0xffffu) << 16);
                const float w1 = strata_ace_u32_as_f32(weight & 0xffff0000u);
                for (int k = 0; k < 8; ++k) {
                    if (k < n_tok) {
                        const long long at = (long long)k * ldx + pair * 2;
                        acc[k] = k_fma(w0, x[at], acc[k]);
                        acc[k] = k_fma(w1, x[at + 1], acc[k]);
                    }
                }
            }
        }
        for (int k = 0; k < 8; ++k) {
            if (k < n_tok) acc[k] = strata_ace_warp_sum_xor(acc[k]);
        }
        if ((t & 31) == 0) {
            for (int k = 0; k < 8; ++k) {
                if (k < n_tok) partials[k * 32 + t / 32] = acc[k];
            }
        }
        BARRIER();
        if (t < 32) {
            for (int k = 0; k < 8; ++k) {
                if (k < n_tok) acc[k] = strata_ace_warp_sum_xor(partials[k * 32 + t]);
            }
        }
        if (t == 0) {
            for (int k = 0; k < 8; ++k) {
                if (k < n_tok) y[(long long)k * ldy + BID_X] = acc[k];
            }
        }
    }
)

ACE_KERNEL(ace_resident_plan,
    void ace_resident_plan(const int* ids, int n, int k, const int* res,
                           int n_expert, const unsigned char* cache_base,
                           const unsigned long long* slot_off, long long blob,
                           int* pl, long long capx, unsigned int* skip,
                           unsigned int ring, volatile unsigned int* plan_err) {
        ACE_SHARED(int, s_ids, 128);
        ACE_SHARED(int, s_excl, 128);
        ACE_SHARED(int, s_wsum, 4);
        ACE_SHARED(int, s_bad, 1);
        const int tid = LID_X;
        if (tid == 0) s_bad[0] = 0;
        BARRIER();
        int eid = -1;
        int slot = -1;
        if (tid < n) {
            eid = ids[tid];
            s_ids[tid] = eid;
            slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
            if (slot < 0) atomic_or(&s_bad[0], 1);
        }
        BARRIER();
        if (s_bad[0]) {
            if (tid == 0 && skip != nullptr) *skip = 0;
            if (tid == 0 && skip == nullptr) {
                pl[0] = 0; pl[1] = 0; pl[2] = 0;
                if (plan_err != nullptr) { *plan_err = 1; k_threadfence_system(); }
            }
            return;
        }
        int first_j = tid;
        int rank_in_group = 0;
        int count_same = 0;
        if (tid < n) {
            for (int j = 0; j < n; ++j) {
                if (s_ids[j] == eid) {
                    if (j < first_j) first_j = j;
                    if (j < tid) ++rank_in_group;
                    ++count_same;
                }
            }
        }
        const int is_first = (tid < n && first_j == tid && slot >= 0) ? 1 : 0;
        const int my_cnt = is_first ? count_same : 0;
        const int my_pack = (my_cnt << 16) | is_first;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        int pref = my_pack;
        for (int d = 1; d < 32; d <<= 1) {
            const int up = k_shuffle_up_w(pref, d, 32);
            if (lane >= d) pref += up;
        }
        s_excl[tid] = pref - my_pack;
        if (lane == 31) s_wsum[warp] = pref;
        BARRIER();
        int* counts = pl;
        int* start = pl + 4;
        int* dst = start + capx + 1;
        int* tok = dst + capx;
        const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        unsigned long long* ptr = (unsigned long long*)(pl + ptr_off);
        int* start2 = pl + ptr_off + 4 * capx;
        if (is_first) {
            int tot = s_excl[tid];
            for (int w = 0; w < 4; ++w) {
                if (w < warp) tot += s_wsum[w];
            }
            const int grp_idx = tot & 0xffff;
            const int ent_start = tot >> 16;
            ptr[grp_idx] = (unsigned long long)(cache_base +
                (slot_off ? (size_t)slot_off[slot] : (size_t)slot * (size_t)blob));
            start[grp_idx] = ent_start;
        }
        if (tid < n) {
            const int fj_warp = first_j >> 5;
            int fj_tot = s_excl[first_j];
            for (int w = 0; w < 4; ++w) {
                if (w < fj_warp) fj_tot += s_wsum[w];
            }
            const int out_idx = (fj_tot >> 16) + rank_in_group;
            dst[out_idx] = tid;
            tok[out_idx] = tid / k;
        }
        if (tid == 0) {
            int groups = 0;
            int entries = 0;
            for (int w = 0; w < 4; ++w) {
                groups += (s_wsum[w] & 0xffff);
                entries += (s_wsum[w] >> 16);
            }
            const int final_entries = n;
            start[groups] = final_entries;
            start2[0] = final_entries;
            counts[0] = groups;
            counts[1] = final_entries;
            counts[2] = 0;
            if (skip != nullptr) {
                k_threadfence();
                *skip = ring;
            }
        }
    }
)

ACE_KERNEL(ace_apply_rope,
    void ace_apply_rope(const float* x, float* out, int rows, int width, int n_rot,
                        float theta_scale, float freq_scale, float corr_low, float corr_high,
                        float ext_factor, float mscale, const int* positions,
                        const int* mtab, strata_ace_ropetab_t rt) {
        (void)rt;
        const int row = BID_Y;
        const int pair = BID_X * BSIZE_X + LID_X;
        if (row >= rows || pair >= width / 2) return;
        const long long start = (long long)row * width;
        if (pair >= n_rot / 2) {
            if (x != out) {
                out[start + 2 * pair] = x[start + 2 * pair];
                out[start + 2 * pair + 1] = x[start + 2 * pair + 1];
            }
            return;
        }
        int posv = positions[row];
        if (mtab != nullptr) posv = mtab[(long long)posv * 3 + (pair % 3)];
        const float theta_extrap = (float)posv * kpow(theta_scale, (float)pair);
        const float theta_interp = freq_scale * theta_extrap;
        float theta = theta_interp;
        float mag = mscale;
        if (ext_factor != 0.0f) {
            const float span = corr_high - corr_low;
            const float denom = span > 0.001f ? span : 0.001f;
            const float yy = ((float)pair - corr_low) / denom;
            const float cc = yy < 0.0f ? 0.0f : (yy > 1.0f ? 1.0f : yy);
            const float mix = (1.0f - cc) * ext_factor;
            theta = theta_interp * (1.0f - mix) + theta_extrap * mix;
            mag = mag * (1.0f + 0.1f * klog(1.0f / freq_scale));
        }
        const float cval = cosf(theta) * mag;
        const float sval = sinf(theta) * mag;
        const float a = x[start + pair];
        const float b = x[start + pair + n_rot / 2];
        out[start + pair] = a * cval - b * sval;
        out[start + pair + n_rot / 2] = a * sval + b * cval;
    }
)

ACE_KERNEL(ace_rms_rope_rows,
    void ace_rms_rope_rows(const float* in, long long in_ts, long long in_hs, float* out,
                           long long out_ts, const float* w, long long heads, long long dim,
                           float eps, long long pos0, float theta_scale, float freq_scale,
                           float corr_low, float corr_high, float ext_factor, float mscale,
                           const int* mtab, strata_ace_ropetab_t rt) {
        (void)rt;
        ACE_SHARED(float, sh, 32);
        ACE_SHARED(float, sv, 256);
        const long long row = BID_X;
        const long long t = row / heads;
        const long long h = row % heads;
        const int tid = LID_X;
        const float x = tid < dim ? in[t * in_ts + h * in_hs + tid] : 0.0f;
        float ss = x * x;
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
        asm volatile("" : "+v"(ss));
#elif defined(__CUDACC__)
        asm volatile("mov.f32 %0, %1;" : "=f"(ss) : "f"(ss));
#else
        ss = strata_ace_fmul_rn(x, x);
#endif
        const int lane = tid & 31;
        const int warp = tid >> 5;
        float red = strata_ace_warp_sum_xor(ss);
        BARRIER();
        if (lane == 0) sh[warp] = red;
        BARRIER();
        const int nw = (BSIZE_X + 31) >> 5;
        float tt = tid < nw ? sh[tid] : 0.0f;
        if (warp == 0) tt = strata_ace_warp_sum_xor(tt);
        if (tid == 0) sh[0] = tt;
        BARRIER();
        const float sum = sh[0];
        const float sc = krsqrt(sum / (float)dim + eps);
        if (tid < dim) sv[tid] = sc * x * w[tid];
        BARRIER();
        float* o = out + t * out_ts + h * dim;
        if (tid < 32) {
            const int pair = tid;
            int posv = (int)(pos0 + t);
            if (mtab != nullptr) posv = mtab[(long long)posv * 3 + (pair % 3)];
            const float theta_extrap = (float)posv * kpow(theta_scale, (float)pair);
            const float theta_interp = freq_scale * theta_extrap;
            float theta = theta_interp;
            float mag = mscale;
            if (ext_factor != 0.0f) {
                const float span = corr_high - corr_low;
                const float denom = span > 0.001f ? span : 0.001f;
                const float yy = ((float)pair - corr_low) / denom;
                const float cc = yy < 0.0f ? 0.0f : (yy > 1.0f ? 1.0f : yy);
                const float mix = (1.0f - cc) * ext_factor;
                theta = theta_interp * (1.0f - mix) + theta_extrap * mix;
                mag = mag * (1.0f + 0.1f * klog(1.0f / freq_scale));
            }
            const float cval = cosf(theta) * mag;
            const float sval = sinf(theta) * mag;
            const float a = sv[pair];
            const float b = sv[pair + 32];
            o[pair] = a * cval - b * sval;
            o[pair + 32] = a * sval + b * cval;
        } else if (tid >= 64 && tid < dim) {
            o[tid] = sv[tid];
        }
    }
)


ACE_KERNEL(ace_attn_part,
    void ace_attn_part(const float* q, const float* kring, const float* vring,
                       const float* kblk, const float* vblk, const int* anchor_pos,
                       int ring_slots, int window, int kv_heads, int groups_per_kv,
                       float* part, int variant, const long long* tag,
                       const int* epoch_ptr, int causal, int block_rows, int q_heads) {
        ACE_SHARED(float, Qs, 32 * 132);
        ACE_SHARED(float, Ks, 32 * 132);
        ACE_SHARED(float, Ps, 32 * 36);
        ACE_SHARED(float, Sc, 32 * 33);
        ACE_SHARED(float, m_s, 32);
        ACE_SHARED(float, l_s, 32);
        ACE_SHARED(float, corr_s, 32);
        ACE_SHARED(unsigned char, kvalid, 32);
        const int gs = BID_X;
        const int chunk = BID_Y;
        const int tid = LID_X;
        const int nsplit = block_rows >> 3;
        const int qgroup = gs / nsplit;
        const int row_base = (gs % nsplit) * 8;
        const int kvh = qgroup / groups_per_kv;
        const int s = *anchor_pos;
        const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
        const int nctx = s - lo;
        const int nkeys = nctx + block_rows;
        const int k_begin = chunk * 128;
        const long long ep = tag != nullptr ? ((long long)*epoch_ptr << 32) : 0;
        float* pbase = part + (((long long)chunk * GRID_X + gs) * 32) * 130;
        if (k_begin >= nkeys) return;
        const float neg_inf = -__builtin_inff();
        const float scale = krsqrt(128.0f);
        for (int i = tid; i < 1024; i += 128) {
            const int a = i / 32;
            const int d4 = i % 32;
            const int row = row_base + (a >> 2);
            const int g = a & 3;
            const long long qo = ((long long)row * q_heads + qgroup * 4 + g) * 128 + d4 * 4;
            Qs[a * 132 + d4 * 4] = q[qo] * scale;
            Qs[a * 132 + d4 * 4 + 1] = q[qo + 1] * scale;
            Qs[a * 132 + d4 * 4 + 2] = q[qo + 2] * scale;
            Qs[a * 132 + d4 * 4 + 3] = q[qo + 3] * scale;
        }
        if (tid < 32) { m_s[tid] = neg_inf; l_s[tid] = 0.0f; }
        float O[4][8];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 8; ++j) O[i][j] = 0.0f;
        const int qg_pv = tid >> 4;
        const int dg_pv = tid & 15;
        const int k_end = k_begin + 128 < nkeys ? k_begin + 128 : nkeys;
        float kreg[32];
        float vreg[32];
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128;
            const int t = i / 32;
            const int d4 = i % 32;
            const int k = k_begin + t;
            float v0 = 0.0f;
            float v1 = 0.0f;
            float v2 = 0.0f;
            float v3 = 0.0f;
            if (k < nctx) {
                const long long o = ((long long)kvh * ring_slots + (lo + k) % ring_slots) * 128 + d4 * 4;
                v0 = kring[o];
                v1 = kring[o + 1];
                v2 = kring[o + 2];
                v3 = kring[o + 3];
            } else if (k < nkeys) {
                const long long o = ((long long)(k - nctx) * kv_heads + kvh) * 128 + d4 * 4;
                v0 = kblk[o];
                v1 = kblk[o + 1];
                v2 = kblk[o + 2];
                v3 = kblk[o + 3];
            }
            kreg[u * 4] = v0;
            kreg[u * 4 + 1] = v1;
            kreg[u * 4 + 2] = v2;
            kreg[u * 4 + 3] = v3;
        }
        for (int k0 = k_begin; k0 < k_end; k0 += 32) {
            BARRIER();
            for (int u = 0; u < 8; ++u) {
                const int i = tid + u * 128;
                const int t = i / 32;
                const int d4 = i % 32;
                Ks[t * 132 + d4 * 4] = kreg[u * 4];
                Ks[t * 132 + d4 * 4 + 1] = kreg[u * 4 + 1];
                Ks[t * 132 + d4 * 4 + 2] = kreg[u * 4 + 2];
                Ks[t * 132 + d4 * 4 + 3] = kreg[u * 4 + 3];
            }
            if (tid < 32) {
                const int k = k0 + tid;
                unsigned char kv = 1;
                if (tag != nullptr && k < nctx && k < nkeys)
                    kv = (tag[(lo + k) % ring_slots] == (ep | (long long)(lo + k))) ? 1 : 0;
                kvalid[tid] = kv;
            }
            for (int u = 0; u < 8; ++u) {
                const int i = tid + u * 128;
                const int t = i / 32;
                const int d4 = i % 32;
                const int k = k0 + t;
                float v0 = 0.0f;
                float v1 = 0.0f;
                float v2 = 0.0f;
                float v3 = 0.0f;
                if (k < nctx) {
                    const long long o = ((long long)kvh * ring_slots + (lo + k) % ring_slots) * 128 + d4 * 4;
                    v0 = vring[o];
                    v1 = vring[o + 1];
                    v2 = vring[o + 2];
                    v3 = vring[o + 3];
                } else if (k < nkeys) {
                    const long long o = ((long long)(k - nctx) * kv_heads + kvh) * 128 + d4 * 4;
                    v0 = vblk[o];
                    v1 = vblk[o + 1];
                    v2 = vblk[o + 2];
                    v3 = vblk[o + 3];
                }
                vreg[u * 4] = v0;
                vreg[u * 4 + 1] = v1;
                vreg[u * 4 + 2] = v2;
                vreg[u * 4 + 3] = v3;
            }
            BARRIER();
            if (tid < 64) {
                const int qg = tid >> 3;
                const int kg = tid & 7;
                float acc[4][4];
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
                float qv[16];
                float kv[16];
                for (int d = 0; d < 128; d += 4) {
                    for (int i = 0; i < 4; ++i) {
                        qv[i * 4] = Qs[(qg * 4 + i) * 132 + d];
                        qv[i * 4 + 1] = Qs[(qg * 4 + i) * 132 + d + 1];
                        qv[i * 4 + 2] = Qs[(qg * 4 + i) * 132 + d + 2];
                        qv[i * 4 + 3] = Qs[(qg * 4 + i) * 132 + d + 3];
                    }
                    for (int j = 0; j < 4; ++j) {
                        kv[j * 4] = Ks[(kg * 4 + j) * 132 + d];
                        kv[j * 4 + 1] = Ks[(kg * 4 + j) * 132 + d + 1];
                        kv[j * 4 + 2] = Ks[(kg * 4 + j) * 132 + d + 2];
                        kv[j * 4 + 3] = Ks[(kg * 4 + j) * 132 + d + 3];
                    }
                    for (int i = 0; i < 4; ++i)
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] += qv[i * 4] * kv[j * 4] + qv[i * 4 + 1] * kv[j * 4 + 1] +
                                         qv[i * 4 + 2] * kv[j * 4 + 2] + qv[i * 4 + 3] * kv[j * 4 + 3];
                }
                for (int i = 0; i < 4; ++i) {
                    for (int j = 0; j < 4; ++j) {
                        const int qi = qg * 4 + i;
                        const int t = kg * 4 + j;
                        const int k = k0 + t;
                        const int row = row_base + (qi >> 2);
                        int ok = k < nkeys;
                        if (ok && k < nctx)
                            ok = (lo + k) > (s + row - window) && kvalid[t] != 0;
                        else if (ok)
                            ok = !causal || (k - nctx) <= row;
                        Sc[qi * 33 + t] = ok ? acc[i][j] : neg_inf;
                    }
                }
            }
            BARRIER();
            {
                const int qi = tid >> 2;
                const int sub = tid & 3;
                float vv[8];
                float tmax = neg_inf;
                for (int u = 0; u < 8; ++u) {
                    vv[u] = Sc[qi * 33 + sub * 8 + u];
                    tmax = kmax(tmax, vv[u]);
                }
                tmax = kmax(tmax, strata_ace_shfl_xor32(tmax, 1));
                tmax = kmax(tmax, strata_ace_shfl_xor32(tmax, 2));
                const float m_old = m_s[qi];
                const float mn = kmax(m_old, tmax);
                const float corr = (m_old == neg_inf) ? 0.0f : strata_ace_exp_fast(m_old - mn);
                float psum = 0.0f;
                for (int u = 0; u < 8; ++u) {
                    const float p = vv[u] == neg_inf ? 0.0f : strata_ace_exp_fast(vv[u] - mn);
                    Ps[(sub * 8 + u) * 36 + qi] = p;
                    psum += p;
                }
                psum += strata_ace_shfl_xor32(psum, 1);
                psum += strata_ace_shfl_xor32(psum, 2);
                if (sub == 0) {
                    l_s[qi] = l_s[qi] * corr + psum;
                    m_s[qi] = mn;
                    corr_s[qi] = corr;
                }
            }
            BARRIER();
            for (int u = 0; u < 8; ++u) {
                const int i = tid + u * 128;
                const int t = i / 32;
                const int d4 = i % 32;
                Ks[t * 132 + d4 * 4] = vreg[u * 4];
                Ks[t * 132 + d4 * 4 + 1] = vreg[u * 4 + 1];
                Ks[t * 132 + d4 * 4 + 2] = vreg[u * 4 + 2];
                Ks[t * 132 + d4 * 4 + 3] = vreg[u * 4 + 3];
            }
            if (k0 + 32 < k_end) {
                const int knext = k0 + 32;
                for (int u = 0; u < 8; ++u) {
                    const int i = tid + u * 128;
                    const int t = i / 32;
                    const int d4 = i % 32;
                    const int k = knext + t;
                    float v0 = 0.0f;
                    float v1 = 0.0f;
                    float v2 = 0.0f;
                    float v3 = 0.0f;
                    if (k < nctx) {
                        const long long o = ((long long)kvh * ring_slots + (lo + k) % ring_slots) * 128 + d4 * 4;
                        v0 = kring[o];
                        v1 = kring[o + 1];
                        v2 = kring[o + 2];
                        v3 = kring[o + 3];
                    } else if (k < nkeys) {
                        const long long o = ((long long)(k - nctx) * kv_heads + kvh) * 128 + d4 * 4;
                        v0 = kblk[o];
                        v1 = kblk[o + 1];
                        v2 = kblk[o + 2];
                        v3 = kblk[o + 3];
                    }
                    kreg[u * 4] = v0;
                    kreg[u * 4 + 1] = v1;
                    kreg[u * 4 + 2] = v2;
                    kreg[u * 4 + 3] = v3;
                }
            }
            BARRIER();
            {
                const float cr0 = corr_s[qg_pv * 4];
                const float cr1 = corr_s[qg_pv * 4 + 1];
                const float cr2 = corr_s[qg_pv * 4 + 2];
                const float cr3 = corr_s[qg_pv * 4 + 3];
                float cr[4];
                cr[0] = cr0;
                cr[1] = cr1;
                cr[2] = cr2;
                cr[3] = cr3;
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 8; ++j) O[i][j] *= cr[i];
                for (int t = 0; t < 32; ++t) {
                    float pv[4];
                    float vv[8];
                    for (int i = 0; i < 4; ++i) pv[i] = Ps[t * 36 + qg_pv * 4 + i];
                    for (int j = 0; j < 8; ++j) vv[j] = Ks[t * 132 + dg_pv * 8 + j];
                    for (int i = 0; i < 4; ++i)
                        for (int j = 0; j < 8; ++j) O[i][j] = k_fma(pv[i], vv[j], O[i][j]);
                }
            }
        }
        BARRIER();
        if (tid < 32) {
            pbase[tid * 130] = m_s[tid];
            pbase[tid * 130 + 1] = l_s[tid];
        }
        for (int i = 0; i < 4; ++i) {
            float* o = pbase + (long long)(qg_pv * 4 + i) * 130 + 2 + dg_pv * 8;
            o[0] = O[i][0];
            o[1] = O[i][1];
            o[2] = O[i][2];
            o[3] = O[i][3];
            o[4] = O[i][4];
            o[5] = O[i][5];
            o[6] = O[i][6];
            o[7] = O[i][7];
        }
    }
)

ace_kernel_t strata_ace_get_attn_part(void) { return _ace_get_ace_attn_part(); }
ace_kernel_t strata_ace_get_bf16_mmvf_multi256_nt8(void) { return _ace_get_ace_bf16_mmvf_multi256_nt8(); }
ace_kernel_t strata_ace_get_resident_plan(void) { return _ace_get_ace_resident_plan(); }
ace_kernel_t strata_ace_get_apply_rope(void) { return _ace_get_ace_apply_rope(); }
ace_kernel_t strata_ace_get_rms_rope_rows(void) { return _ace_get_ace_rms_rope_rows(); }
