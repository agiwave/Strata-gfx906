/* 由混合 ACE_KERNEL 编译单元按模块拆分：模块私有 ACE 内核与 getter。 */
#include "ace.h"
#include <math.h>
extern "C" int strata_ace_prefill_f16_active(void);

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

ACE_KERNEL(ace_native_gu_kq,
    void ace_native_gu_kq(strata_ace_gu_t m) {
        const int lane = LID & 31;
        const int warp = LID >> 5;
        const long long nff = m.L.n_ff;
        const int row = BID_X * 8 + warp;
        if (row >= 2 * nff) return;
        const bool is_up = row >= nff;
        const int r = is_up ? row - (int)nff : row;
        const size_t off = (size_t)(is_up ? m.L.up_off : 0ULL) + (size_t)r * (size_t)m.L.gu_row;
        const int nb = (int)(m.L.n_embd / 256);
        const size_t xstride = (size_t)(m.L.n_embd / 32) * 36;
        const int ng = *m.n_groups;
        for (int g = BID_Y; g < ng; g += GRID_Y) {
            const int e0 = m.grp_start[g];
            const int e1 = m.grp_start[g + 1];
            if (e0 >= e1) continue;
            const unsigned char* blob = (const unsigned char*)(size_t)m.grp_ptr[g];
            const unsigned char* wr = blob + off;
            for (int e = e0; e < e1; ++e) {
                const unsigned char* x = m.xq + (size_t)m.ent_tok[e] * xstride;
                float s = 0.0f;
                for (int k = lane; k < nb * 16; k += 32) {
                    const int kbx = k / 16;
                    const int iqs = 2 * (k % 16);
                    if (m.tg == 12) s += strata_ace_dot_q4k(wr, x, kbx, iqs);
                    else s += strata_ace_dot_q5k(wr, x, kbx, iqs);
                }
                s = strata_ace_warp_sum_xor(s);
                if (lane == 0) {
                    if (is_up) m.up[(size_t)e * nff + r] = s;
                    else m.gate[(size_t)e * nff + r] = s;
                }
            }
        }
    }
)

ACE_KERNEL(ace_native_down_kq,
    void ace_native_down_kq(strata_ace_dn_t m) {
        const int lane = LID & 31;
        const int warp = LID >> 5;
        const int r = BID_X * 8 + warp;
        if (r >= m.L.n_embd) return;
        const size_t off = (size_t)m.L.down_off + (size_t)r * (size_t)m.L.d_row;
        const int nb = (int)(m.L.n_ff / 256);
        const size_t hstride = (size_t)(m.L.n_ff / 32) * 36;
        const int ng = *m.n_groups;
        for (int g = BID_Y; g < ng; g += GRID_Y) {
            const int e0 = m.grp_start[g];
            const int e1 = m.grp_start[g + 1];
            if (e0 >= e1) continue;
            const unsigned char* blob = (const unsigned char*)(size_t)m.grp_ptr[g];
            const unsigned char* wr = blob + off;
            for (int e = e0; e < e1; ++e) {
                const unsigned char* x = m.hq + (size_t)e * hstride;
                float s = 0.0f;
                for (int k = lane; k < nb * 16; k += 32) {
                    const int kbx = k / 16;
                    const int iqs = 2 * (k % 16);
                    if (m.td == 13) s += strata_ace_dot_q5k(wr, x, kbx, iqs);
                    else s += strata_ace_dot_q4k(wr, x, kbx, iqs);
                }
                s = strata_ace_warp_sum_xor(s);
                if (lane == 0) m.out[(size_t)m.ent_dst[e] * (size_t)m.L.n_embd + r] = s;
            }
        }
    }
)

ACE_KERNEL(ace_native_down_multi_kq,
    void ace_native_down_multi_kq(strata_ace_dn_t m) {
        const int lane = LID & 31;
        const int warp = LID >> 5;
        const int r = BID_X * 8 + warp;
        const bool valid_r = r < m.L.n_embd;
        const size_t off = (size_t)m.L.down_off + (size_t)(valid_r ? r : 0) * (size_t)m.L.d_row;
        const int nb = (int)(m.L.n_ff / 256);
        const int ipb = (m.td == 14) ? 32 : 16;
        const int step = (m.td == 14) ? 1 : 2;
        const size_t hstride = (size_t)(m.L.n_ff / 32) * 36;
        const int ng = *m.n_groups;
        if (!valid_r) return;
        for (int g = BID_Y; g < ng; g += GRID_Y) {
            const int e0 = m.grp_start[g];
            const int e1 = m.grp_start[g + 1];
            if (e0 >= e1) continue;
            const unsigned char* blob = (const unsigned char*)(size_t)m.grp_ptr[g];
            const unsigned char* wr = blob + off;
            for (int e = e0; e < e1; e += 4) {
                const int n = (e1 - e < 4) ? (e1 - e) : 4;
                for (int c = 0; c < n; ++c) {
                    const unsigned char* x = m.hq + (size_t)(e + c) * hstride;
                    float s = 0.0f;
                    for (int k = lane; k < nb * ipb; k += 32) {
                        const int kbx = k / ipb;
                        const int iqs = step * (k % ipb);
                        if (m.td == 14) s += strata_ace_dot_q6k(wr, x, kbx, iqs);
                        else if (m.td == 13) s += strata_ace_dot_q5k(wr, x, kbx, iqs);
                        else s += strata_ace_dot_q4k(wr, x, kbx, iqs);
                    }
                    s = strata_ace_warp_sum_xor(s);
                    if (lane == 0)
                        m.out[(size_t)m.ent_dst[e + c] * (size_t)m.L.n_embd + r] = s;
                }
            }
        }
    }
)

ACE_KERNEL(ace_native_gu_iq4xs,
    void ace_native_gu_iq4xs(strata_ace_gu_iq_t m) {
        const int lane = LID & 31;
        const int warp = LID >> 5;
        const int nw = BSIZE >> 5;
        const long long nff = m.base.L.n_ff;
        const int nb = (int)(m.base.L.n_embd / 256);
        const size_t xstride = (size_t)(m.base.L.n_embd / 32) * 36;
        const int ng = *m.base.n_groups;
        const int rpb = m.rpb;
        for (int g = BID_Y; g < ng; g += GRID_Y) {
            const int e0 = m.base.grp_start[g];
            const int e1 = m.base.grp_start[g + 1];
            if (e0 >= e1) continue;
            const unsigned char* blob = (const unsigned char*)(size_t)m.base.grp_ptr[g];
            for (int rr = warp; rr < rpb; rr += nw) {
                const int row = (int)BID_X * rpb + rr;
                if (row >= 2 * nff) continue;
                const bool is_up = row >= nff;
                const int r = is_up ? row - (int)nff : row;
                const size_t off = (size_t)(is_up ? m.base.L.up_off : 0ULL) +
                                   (size_t)r * (size_t)m.base.L.gu_row;
                const unsigned char* wr = blob + off;
                for (int e = e0; e < e1; ++e) {
                    const unsigned char* x = m.base.xq + (size_t)m.base.ent_tok[e] * xstride;
                    float s = 0.0f;
                    for (int k = lane; k < nb * 8; k += 32) {
                        const int kbx = k / 8;
                        const int iqs = 4 * (k % 8);
                        s += strata_ace_dot_iq4xs(wr, x, kbx, iqs);
                    }
                    s = strata_ace_warp_sum_xor(s);
                    if (lane == 0) {
                        if (is_up) m.base.up[(size_t)e * nff + r] = s;
                        else m.base.gate[(size_t)e * nff + r] = s;
                    }
                }
            }
        }
    }
)

ACE_KERNEL(ace_native_down_lds_kq,
    void ace_native_down_lds_kq(strata_ace_dn_lds_t m) {
        const int lane = LID & 31;
        const int warp = LID >> 5;
        const int nw = BSIZE >> 5;
        const long long nembd = m.base.L.n_embd;
        const int nb = (int)(m.base.L.n_ff / 256);
        const int ipb = (m.base.td == 14) ? 32 : 16;
        const int step = (m.base.td == 14) ? 1 : 2;
        const int n_items = nb * ipb;
        const size_t hstride = (size_t)(m.base.L.n_ff / 32) * 36;
        const int ng = *m.base.n_groups;
        const int rpb = m.rpb;
        if (BID_Y >= ng) return;
        for (int ci = (int)BID_Y; ci < ng; ci += (int)GRID_Y) {
            const int e0 = m.base.grp_start[ci];
            const int e1 = m.base.grp_start[ci + 1];
            if (e0 >= e1) continue;
            const unsigned char* blob = (const unsigned char*)(size_t)m.base.grp_ptr[ci];
            for (int rr = warp; rr < rpb; rr += 2 * nw) {
                const int r0 = (int)BID_X * rpb + rr;
                if (r0 >= nembd) continue;
                const int rr1 = rr + nw;
                const int r1 = (int)BID_X * rpb + rr1;
                const bool two = rr1 < rpb && r1 < nembd;
                const unsigned char* wr0 = blob + (size_t)m.base.L.down_off +
                                           (size_t)r0 * (size_t)m.base.L.d_row;
                const unsigned char* wr1 = two
                    ? blob + (size_t)m.base.L.down_off + (size_t)r1 * (size_t)m.base.L.d_row
                    : wr0;
                for (int e = e0; e < e1; ++e) {
                    const unsigned char* x = m.base.hq + (size_t)e * hstride;
                    float s0 = 0.0f;
                    float s1 = 0.0f;
                    for (int k = lane; k < n_items; k += 32) {
                        const int kbx = k / ipb;
                        const int iqs = step * (k % ipb);
                        if (m.base.td == 14) {
                            s0 += strata_ace_dot_q6k(wr0, x, kbx, iqs);
                            s1 += strata_ace_dot_q6k(wr1, x, kbx, iqs);
                        } else if (m.base.td == 13) {
                            s0 += strata_ace_dot_q5k(wr0, x, kbx, iqs);
                            s1 += strata_ace_dot_q5k(wr1, x, kbx, iqs);
                        } else {
                            s0 += strata_ace_dot_q4k(wr0, x, kbx, iqs);
                            s1 += strata_ace_dot_q4k(wr1, x, kbx, iqs);
                        }
                    }
                    s0 = strata_ace_warp_sum_xor(s0);
                    s1 = strata_ace_warp_sum_xor(s1);
                    if (lane == 0) {
                        const size_t obase = (size_t)m.base.ent_dst[e] * (size_t)nembd;
                        m.base.out[obase + r0] = s0;
                        if (two) m.base.out[obase + r1] = s1;
                    }
                }
            }
        }
    }
)

ACE_KERNEL(ace_native_gu_q4k,
    void ace_native_gu_q4k(strata_ace_gu_t m) {
        const int lane = LID & 31;
        const int warp = LID >> 5;
        const long long nff = m.L.n_ff;
        const int row = BID_X * 8 + warp;
        if (row >= 2 * nff) return;
        const bool is_up = row >= nff;
        const int r = is_up ? row - (int)nff : row;
        const size_t off = (size_t)(is_up ? m.L.up_off : 0ULL) + (size_t)r * (size_t)m.L.gu_row;
        const int nb = (int)(m.L.n_embd / 256);
        const size_t xstride = (size_t)(m.L.n_embd / 32) * 36;
        const int ng = *m.n_groups;
        for (int g = BID_Y; g < ng; g += GRID_Y) {
            const int e0 = m.grp_start[g];
            const int e1 = m.grp_start[g + 1];
            if (e0 >= e1) continue;
            const unsigned char* blob = (const unsigned char*)(size_t)m.grp_ptr[g];
            const unsigned char* wr = blob + off;
            for (int e = e0; e < e1; ++e) {
                const unsigned char* x = m.xq + (size_t)m.ent_tok[e] * xstride;
                float s = 0.0f;
                for (int k = lane; k < nb * 16; k += 32) {
                    const int kbx = k / 16;
                    const int iqs = 2 * (k % 16);
                    s += strata_ace_dot_q4k(wr, x, kbx, iqs);
                }
                s = strata_ace_warp_sum_xor(s);
                if (lane == 0) {
                    if (is_up) m.up[(size_t)e * nff + r] = s;
                    else m.gate[(size_t)e * nff + r] = s;
                }
            }
        }
    }
)

ACE_KERNEL(ace_native_gu_q5k,
    void ace_native_gu_q5k(strata_ace_gu_t m) {
        const int lane = LID & 31;
        const int warp = LID >> 5;
        const long long nff = m.L.n_ff;
        const int row = BID_X * 8 + warp;
        if (row >= 2 * nff) return;
        const bool is_up = row >= nff;
        const int r = is_up ? row - (int)nff : row;
        const size_t off = (size_t)(is_up ? m.L.up_off : 0ULL) + (size_t)r * (size_t)m.L.gu_row;
        const int nb = (int)(m.L.n_embd / 256);
        const size_t xstride = (size_t)(m.L.n_embd / 32) * 36;
        const int ng = *m.n_groups;
        for (int g = BID_Y; g < ng; g += GRID_Y) {
            const int e0 = m.grp_start[g];
            const int e1 = m.grp_start[g + 1];
            if (e0 >= e1) continue;
            const unsigned char* blob = (const unsigned char*)(size_t)m.grp_ptr[g];
            const unsigned char* wr = blob + off;
            for (int e = e0; e < e1; ++e) {
                const unsigned char* x = m.xq + (size_t)m.ent_tok[e] * xstride;
                float s = 0.0f;
                for (int k = lane; k < nb * 16; k += 32) {
                    const int kbx = k / 16;
                    const int iqs = 2 * (k % 16);
                    s += strata_ace_dot_q5k(wr, x, kbx, iqs);
                }
                s = strata_ace_warp_sum_xor(s);
                if (lane == 0) {
                    if (is_up) m.up[(size_t)e * nff + r] = s;
                    else m.gate[(size_t)e * nff + r] = s;
                }
            }
        }
    }
)

ACE_KERNEL(ace_native_down_lds_q4k,
    void ace_native_down_lds_q4k(strata_ace_dn_lds_t m) {
        const int lane = LID & 31;
        const int warp = LID >> 5;
        const int nw = BSIZE >> 5;
        const long long nembd = m.base.L.n_embd;
        const int nb = (int)(m.base.L.n_ff / 256);
        const int n_items = nb * 16;
        const size_t hstride = (size_t)(m.base.L.n_ff / 32) * 36;
        const int ng = *m.base.n_groups;
        const int rpb = m.rpb;
        if (BID_Y >= ng) return;
        for (int ci = (int)BID_Y; ci < ng; ci += (int)GRID_Y) {
            const int e0 = m.base.grp_start[ci];
            const int e1 = m.base.grp_start[ci + 1];
            if (e0 >= e1) continue;
            const unsigned char* blob = (const unsigned char*)(size_t)m.base.grp_ptr[ci];
            for (int rr = warp; rr < rpb; rr += 2 * nw) {
                const int r0 = (int)BID_X * rpb + rr;
                if (r0 >= nembd) continue;
                const int rr1 = rr + nw;
                const int r1 = (int)BID_X * rpb + rr1;
                const bool two = rr1 < rpb && r1 < nembd;
                const unsigned char* wr0 = blob + (size_t)m.base.L.down_off +
                                           (size_t)r0 * (size_t)m.base.L.d_row;
                const unsigned char* wr1 = two
                    ? blob + (size_t)m.base.L.down_off + (size_t)r1 * (size_t)m.base.L.d_row
                    : wr0;
                for (int e = e0; e < e1; ++e) {
                    const unsigned char* x = m.base.hq + (size_t)e * hstride;
                    float s0 = 0.0f;
                    float s1 = 0.0f;
                    for (int k = lane; k < n_items; k += 32) {
                        const int kbx = k / 16;
                        const int iqs = 2 * (k % 16);
                        s0 += strata_ace_dot_q4k(wr0, x, kbx, iqs);
                        s1 += strata_ace_dot_q4k(wr1, x, kbx, iqs);
                    }
                    s0 = strata_ace_warp_sum_xor(s0);
                    s1 = strata_ace_warp_sum_xor(s1);
                    if (lane == 0) {
                        const size_t obase = (size_t)m.base.ent_dst[e] * (size_t)nembd;
                        m.base.out[obase + r0] = s0;
                        if (two) m.base.out[obase + r1] = s1;
                    }
                }
            }
        }
    }
)

ACE_KERNEL(ace_native_down_lds_q5k,
    void ace_native_down_lds_q5k(strata_ace_dn_lds_t m) {
        const int lane = LID & 31;
        const int warp = LID >> 5;
        const int nw = BSIZE >> 5;
        const long long nembd = m.base.L.n_embd;
        const int nb = (int)(m.base.L.n_ff / 256);
        const int n_items = nb * 16;
        const size_t hstride = (size_t)(m.base.L.n_ff / 32) * 36;
        const int ng = *m.base.n_groups;
        const int rpb = m.rpb;
        if (BID_Y >= ng) return;
        for (int ci = (int)BID_Y; ci < ng; ci += (int)GRID_Y) {
            const int e0 = m.base.grp_start[ci];
            const int e1 = m.base.grp_start[ci + 1];
            if (e0 >= e1) continue;
            const unsigned char* blob = (const unsigned char*)(size_t)m.base.grp_ptr[ci];
            for (int rr = warp; rr < rpb; rr += 2 * nw) {
                const int r0 = (int)BID_X * rpb + rr;
                if (r0 >= nembd) continue;
                const int rr1 = rr + nw;
                const int r1 = (int)BID_X * rpb + rr1;
                const bool two = rr1 < rpb && r1 < nembd;
                const unsigned char* wr0 = blob + (size_t)m.base.L.down_off +
                                           (size_t)r0 * (size_t)m.base.L.d_row;
                const unsigned char* wr1 = two
                    ? blob + (size_t)m.base.L.down_off + (size_t)r1 * (size_t)m.base.L.d_row
                    : wr0;
                for (int e = e0; e < e1; ++e) {
                    const unsigned char* x = m.base.hq + (size_t)e * hstride;
                    float s0 = 0.0f;
                    float s1 = 0.0f;
                    for (int k = lane; k < n_items; k += 32) {
                        const int kbx = k / 16;
                        const int iqs = 2 * (k % 16);
                        s0 += strata_ace_dot_q5k(wr0, x, kbx, iqs);
                        s1 += strata_ace_dot_q5k(wr1, x, kbx, iqs);
                    }
                    s0 = strata_ace_warp_sum_xor(s0);
                    s1 = strata_ace_warp_sum_xor(s1);
                    if (lane == 0) {
                        const size_t obase = (size_t)m.base.ent_dst[e] * (size_t)nembd;
                        m.base.out[obase + r0] = s0;
                        if (two) m.base.out[obase + r1] = s1;
                    }
                }
            }
        }
    }
)

ACE_KERNEL(ace_native_down_lds_q6k,
    void ace_native_down_lds_q6k(strata_ace_dn_lds_t m) {
        const int lane = LID & 31;
        const int warp = LID >> 5;
        const int nw = BSIZE >> 5;
        const long long nembd = m.base.L.n_embd;
        const int nb = (int)(m.base.L.n_ff / 256);
        const int n_items = nb * 32;
        const size_t hstride = (size_t)(m.base.L.n_ff / 32) * 36;
        const int ng = *m.base.n_groups;
        const int rpb = m.rpb;
        if (BID_Y >= ng) return;
        for (int ci = (int)BID_Y; ci < ng; ci += (int)GRID_Y) {
            const int e0 = m.base.grp_start[ci];
            const int e1 = m.base.grp_start[ci + 1];
            if (e0 >= e1) continue;
            const unsigned char* blob = (const unsigned char*)(size_t)m.base.grp_ptr[ci];
            for (int rr = warp; rr < rpb; rr += 2 * nw) {
                const int r0 = (int)BID_X * rpb + rr;
                if (r0 >= nembd) continue;
                const int rr1 = rr + nw;
                const int r1 = (int)BID_X * rpb + rr1;
                const bool two = rr1 < rpb && r1 < nembd;
                const unsigned char* wr0 = blob + (size_t)m.base.L.down_off +
                                           (size_t)r0 * (size_t)m.base.L.d_row;
                const unsigned char* wr1 = two
                    ? blob + (size_t)m.base.L.down_off + (size_t)r1 * (size_t)m.base.L.d_row
                    : wr0;
                for (int e = e0; e < e1; ++e) {
                    const unsigned char* x = m.base.hq + (size_t)e * hstride;
                    float s0 = 0.0f;
                    float s1 = 0.0f;
                    for (int k = lane; k < n_items; k += 32) {
                        const int kbx = k / 32;
                        const int iqs = k % 32;
                        s0 += strata_ace_dot_q6k(wr0, x, kbx, iqs);
                        s1 += strata_ace_dot_q6k(wr1, x, kbx, iqs);
                    }
                    s0 = strata_ace_warp_sum_xor(s0);
                    s1 = strata_ace_warp_sum_xor(s1);
                    if (lane == 0) {
                        const size_t obase = (size_t)m.base.ent_dst[e] * (size_t)nembd;
                        m.base.out[obase + r0] = s0;
                        if (two) m.base.out[obase + r1] = s1;
                    }
                }
            }
        }
    }
)

ACE_KERNEL(ace_moe_hist_advance,
    void ace_moe_hist_advance(float* history, const float* normalized) {
        const int channel = BID_X * BSIZE_X + LID_X;
        if (channel >= 8192) return;
        float* column = history + (long long)channel * 9;
        for (int row = 0; row + 1 < 9; ++row) column[row] = column[row + 1];
        column[8] = normalized[channel];
    }
)

ACE_KERNEL(ace_moe_gather_rows16,
    void ace_moe_gather_rows16(const unsigned short* x, const int* src,
                               unsigned short* dst, long long n, long long width) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        const long long per = width / 8;
        if (i >= n * per) return;
        const long long r = i / per;
        const long long j = i % per;
        const unsigned int* sx = (const unsigned int*)x;
        unsigned int* sd = (unsigned int*)dst;
        const long long srow = (long long)src[r] * per * 4;
        const long long scol = srow + j * 4;
        const long long drow = (r * per + j) * 4;
        sd[drow] = sx[scol];
        sd[drow + 1] = sx[scol + 1];
        sd[drow + 2] = sx[scol + 2];
        sd[drow + 3] = sx[scol + 3];
    }
)

ACE_KERNEL(ace_moe_gate_attn,
    void ace_moe_gate_attn(const float* a, const float* qf, unsigned short* o16,
                           long long n, long long ld16) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= n) return;
        const long long width = 16 * 256;
        const long long qo = (i / 256) * (2 * 256) + i % 256;
        const long long oo = (i / width) * ld16 + i % width;
        const float gate = qf[qo + 256];
        const float sig = 1.0f / (1.0f + strata_ace_exp_acc(-gate));
        o16[oo] = strata_ace_f32_mul_to_f16(a[i], sig);
    }
)

ACE_KERNEL(ace_moe_swiglu_pair4,
    void ace_moe_swiglu_pair4(const float* g, const float* u, unsigned int* h16,
                              long long n4) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= n4) return;
        const long long b = i * 4;
        const float g0 = g[b];
        const float g1 = g[b + 1];
        const float g2 = g[b + 2];
        const float g3 = g[b + 3];
        const float v0 = g0 / (1.0f + strata_ace_exp_fast(-g0)) * u[b];
        const float v1 = g1 / (1.0f + strata_ace_exp_fast(-g1)) * u[b + 1];
        const float v2 = g2 / (1.0f + strata_ace_exp_fast(-g2)) * u[b + 2];
        const float v3 = g3 / (1.0f + strata_ace_exp_fast(-g3)) * u[b + 3];
        const unsigned int lo = (unsigned int)strata_ace_hf_sat(v0) |
                                ((unsigned int)strata_ace_hf_sat(v1) << 16);
        const unsigned int hi = (unsigned int)strata_ace_hf_sat(v2) |
                                ((unsigned int)strata_ace_hf_sat(v3) << 16);
        h16[i * 2] = lo;
        h16[i * 2 + 1] = hi;
    }
)

ACE_KERNEL(ace_moe_combine_vec4,
    void ace_moe_combine_vec4(const float* parts, const float* weights,
                              const float* shared4, float* output,
                              long long n4, const float* sg) {
        (void)sg;
        const long long tk = BID_Y;
        parts += tk * 8 * n4 * 4;
        weights += tk * 8;
        output += tk * n4 * 4;
        const float* sh = shared4 ? shared4 + tk * n4 * 4 : nullptr;
        const long long c4 = (long long)BID_X * BSIZE_X + LID_X;
        if (c4 >= n4) return;
        const long long b = c4 * 4;
        const float w0 = weights[0];
        float sx = parts[b] * w0;
        float sy = parts[b + 1] * w0;
        float sz = parts[b + 2] * w0;
        float sw = parts[b + 3] * w0;
        for (int expert = 1; expert < 8; ++expert) {
            const float w = weights[expert];
            const long long pb = (long long)expert * n4 * 4 + b;
            sx = k_fma(parts[pb], w, sx);
            sy = k_fma(parts[pb + 1], w, sy);
            sz = k_fma(parts[pb + 2], w, sz);
            sw = k_fma(parts[pb + 3], w, sw);
        }
        if (sh) {
            sx += sh[b];
            sy += sh[b + 1];
            sz += sh[b + 2];
            sw += sh[b + 3];
        }
        output[b] = sx;
        output[b + 1] = sy;
        output[b + 2] = sz;
        output[b + 3] = sw;
    }
)

ACE_KERNEL(ace_moe_combine4,
    void ace_moe_combine4(const float* Dm, const int* slot, const float* w,
                          const float* shared, const float* sg, float* bo,
                          long long ntok, const float* row_sd) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        const long long nq = 2048 / 4;
        if (i >= ntok * nq) return;
        const long long t = i / nq;
        const long long d = (i % nq) * 4;
        float vx[32];
        float ww[8];
        for (int j = 0; j < 8; ++j) {
            ww[j] = w[t * 8 + j];
            const long long r = slot[t * 8 + j];
            const long long rb = r * 2048 + d;
            vx[4 * j] = Dm[rb];
            vx[4 * j + 1] = Dm[rb + 1];
            vx[4 * j + 2] = Dm[rb + 2];
            vx[4 * j + 3] = Dm[rb + 3];
            if (row_sd) {
                const float sd = row_sd[r];
                vx[4 * j] *= sd;
                vx[4 * j + 1] *= sd;
                vx[4 * j + 2] *= sd;
                vx[4 * j + 3] *= sd;
            }
        }
        float sx = 0.0f;
        float sy = 0.0f;
        float sz = 0.0f;
        float sw = 0.0f;
        for (int j = 0; j < 8; ++j) {
            sx = k_fma(ww[j], vx[4 * j], sx);
            sy = k_fma(ww[j], vx[4 * j + 1], sy);
            sz = k_fma(ww[j], vx[4 * j + 2], sz);
            sw = k_fma(ww[j], vx[4 * j + 3], sw);
        }
        const float g = strata_ace_sigmoid(sg[t]);
        const long long ob = i * 4;
        bo[ob] = sx + shared[ob] * g;
        bo[ob + 1] = sy + shared[ob + 1] * g;
        bo[ob + 2] = sz + shared[ob + 2] * g;
        bo[ob + 3] = sw + shared[ob + 3] * g;
    }
)

ACE_KERNEL(ace_route_top8,
    void ace_route_top8(const float* logits, int* ids, float* wout,
                        long long ntok, long long ld) {
        const long long t = (long long)BID_X * (BSIZE_X >> 5) + (LID_X >> 5);
        if (t >= ntok) return;
        const int lane = LID_X & 31;
        const float* lg = logits + t * ld;
        float v[8];
        for (int j = 0; j < 8; ++j) v[j] = lg[lane + j * 32];
        float mx = strata_ace_u32_as_f32(0xff800000u);   /* -INFINITY：ACE JIT 无 math.h 常量，位模式等价 */
        for (int j = 0; j < 8; ++j) mx = fmaxf(mx, v[j]);
        mx = strata_ace_warp_max_xor(mx);
        float sum = 0.0f;
        for (int j = 0; j < 8; ++j) { v[j] = strata_ace_exp_acc(v[j] - mx); sum += v[j]; }
        const float rcp = 1.0f / strata_ace_warp_sum_xor(sum);
        for (int j = 0; j < 8; ++j) { v[j] *= rcp; if (isnan(v[j])) v[j] = strata_ace_u32_as_f32(0xff7fffffu); }   /* -FLT_MAX */
        float selected = 0.0f;
        float selected_sum = 0.0f;
        int sel_id = 0;
        for (int rank = 0; rank < 8; ++rank) {
            float best = v[0];
            int ex = lane;
            for (int j = 1; j < 8; ++j) if (v[j] > best) { best = v[j]; ex = lane + j * 32; }
            for (int m = 16; m; m >>= 1) {
                const float ob = strata_ace_shfl_xor(best, m);
                const int oi = strata_ace_shfl_xor_i(ex, m);
                if (ob > best || (ob == best && oi < ex)) { best = ob; ex = oi; }
            }
            if ((ex & 31) == lane) {
                const int idx = ex >> 5;
                for (int j = 0; j < 8; ++j) if (j == idx) v[j] = strata_ace_u32_as_f32(0xff800000u);   /* -INFINITY */
                selected_sum += best;
            }
            if (rank == lane) { selected = best; sel_id = ex; }
        }
        selected_sum = fmaxf(strata_ace_warp_sum_xor(selected_sum), 6.103515625e-5f);
        if (lane < 8) {
            ids[t * 8 + lane] = sel_id;
            wout[t * 8 + lane] = selected / selected_sum;
        }
    }
)

ACE_KERNEL(ace_route_topk_w64,
    void ace_route_topk_w64(const float* logits, int* ids, float* weights,
                            int n_tok) {
        const int tk = BID_X * 4 + (int)LID_Y;   /* threadIdx.y（块内行），非 blockIdx.y */
        if (tk >= n_tok) return;
        logits += (long long)tk * 256;
        ids += (long long)tk * 8;
        weights += (long long)tk * 8;
        const int W = k_wave_size() >= 64 ? 64 : 32;   /* 64-lane 与 32-lane 均可：每 lane 持 256/W 个专家 */
        const int NL = 256 / W;
        const int lane = (int)LID_X;
        unsigned int rkey[8];
        for (int j = 0; j < NL; ++j) {
            float x = logits[lane + j * W];
            if (isnan(x)) x = strata_ace_u32_as_f32(0xff7fffffu);   /* -FLT_MAX（ACE JIT 无 math.h 常量） */
            rkey[j] = strata_ace_route_key(x);
        }
        float sel_logit = strata_ace_u32_as_f32(0xff7fffffu);   /* -FLT_MAX */
        float top0_logit = strata_ace_u32_as_f32(0xff7fffffu);  /* -FLT_MAX */
        for (int rank = 0; rank < 8; ++rank) {
            unsigned int best = rkey[0];
            int expert = lane;
            for (int j = 1; j < NL; ++j) {
                const int bb = rkey[j] > best;
                best = bb ? rkey[j] : best;
                expert = bb ? (lane + j * W) : expert;
            }
            for (int mask = W / 2; mask; mask >>= 1) {
                const unsigned int other = k_shuffle_xor_w(best, mask, W);
                const int other_id = k_shuffle_xor_w(expert, mask, W);
                const int bb = (other > best) || (other == best && other_id < expert);
                best = bb ? other : best;
                expert = bb ? other_id : expert;
            }
            const float bestf = strata_ace_route_unkey(best);
            if (rank == 0) top0_logit = bestf;
            const int win = (expert & (W - 1)) == lane;
            for (int j = 0; j < NL; ++j) {
                if (win && lane + j * W == expert) rkey[j] = 0u;
            }
            if (win) ids[rank] = expert;
            if (rank == (lane & 31)) sel_logit = bestf;
        }
        const float w_raw = (lane < 8) ? strata_ace_exp_acc(sel_logit - top0_logit) : 0.0f;
        float selected_sum = w_raw;
        for (int mask = 16; mask; mask >>= 1) selected_sum += k_shuffle_xor_w(selected_sum, mask, W);
        selected_sum = fmaxf(selected_sum, 6.103515625e-5f);
        if (lane < 8) weights[lane] = w_raw / selected_sum;
    }
)

ace_kernel_t strata_ace_get_resident_plan(void) { return _ace_get_ace_resident_plan(); }

ace_kernel_t strata_ace_get_native_gu_kq(void) { return _ace_get_ace_native_gu_kq(); }

ace_kernel_t strata_ace_get_native_down_kq(void) { return _ace_get_ace_native_down_kq(); }

ace_kernel_t strata_ace_get_native_down_multi_kq(void) { return _ace_get_ace_native_down_multi_kq(); }

ace_kernel_t strata_ace_get_native_gu_iq4xs(void) { return _ace_get_ace_native_gu_iq4xs(); }

ace_kernel_t strata_ace_get_native_down_lds_kq(void) { return _ace_get_ace_native_down_lds_kq(); }

ace_kernel_t strata_ace_get_native_gu_q4k(void) { return _ace_get_ace_native_gu_q4k(); }

ace_kernel_t strata_ace_get_native_gu_q5k(void) { return _ace_get_ace_native_gu_q5k(); }

ace_kernel_t strata_ace_get_native_down_lds_q4k(void) { return _ace_get_ace_native_down_lds_q4k(); }

ace_kernel_t strata_ace_get_native_down_lds_q5k(void) { return _ace_get_ace_native_down_lds_q5k(); }

ace_kernel_t strata_ace_get_native_down_lds_q6k(void) { return _ace_get_ace_native_down_lds_q6k(); }

ace_kernel_t strata_ace_get_moe_hist_advance(void) { return _ace_get_ace_moe_hist_advance(); }

ace_kernel_t strata_ace_get_moe_gather_rows16(void) { return _ace_get_ace_moe_gather_rows16(); }

ace_kernel_t strata_ace_get_moe_gate_attn(void) { return _ace_get_ace_moe_gate_attn(); }

ace_kernel_t strata_ace_get_moe_swiglu_pair4(void) { return _ace_get_ace_moe_swiglu_pair4(); }

ace_kernel_t strata_ace_get_moe_combine_vec4(void) { return _ace_get_ace_moe_combine_vec4(); }

ace_kernel_t strata_ace_get_moe_combine4(void) { return _ace_get_ace_moe_combine4(); }

ace_kernel_t strata_ace_get_route_top8(void) { return _ace_get_ace_route_top8(); }

ace_kernel_t strata_ace_get_route_topk_w64(void) { return _ace_get_ace_route_topk_w64(); }


ACE_KERNEL(ace_group_resident,
    void ace_group_resident(const int* ids, int n, int k_per_tok, const unsigned char* base,
                            long long blob, unsigned long long* grp_ptr, int* grp_start,
                            int* counts, int* ent_dst, int* ent_tok) {
        ACE_SHARED(int, e_s, 128);
        ACE_SHARED(int, first_s, 128);
        ACE_SHARED(int, size_s, 128);
        ACE_SHARED(int, gidx_s, 128);
        ACE_SHARED(int, gstart_s, 129);
        const int i = LID_X;
        const int e = i < n ? ids[i] : -1;
        e_s[i] = e;
        BARRIER();
        int first = i;
        int rank = 0;
        int size = 0;
        if (i < n) {
            for (int j = 0; j < i; ++j)
                if (e_s[j] == e) { if (first == i) first = j; ++rank; }
            if (first == i)
                for (int j = i; j < n; ++j) size += e_s[j] == e;
        }
        first_s[i] = first;
        size_s[i] = (i < n && first == i) ? size : 0;
        BARRIER();
        if (i == 0) {
            int gi = 0;
            int acc = 0;
            for (int j = 0; j < n; ++j)
                if (first_s[j] == j) {
                    gidx_s[j] = gi;
                    gstart_s[gi] = acc;
                    grp_ptr[gi] = (unsigned long long) (base + (size_t) e_s[j] * (size_t) blob);
                    grp_start[gi] = acc;
                    acc += size_s[j];
                    ++gi;
                }
            grp_start[gi] = acc;
            counts[0] = gi;
            counts[1] = acc;
        }
        BARRIER();
        if (i < n) {
            const int at = gstart_s[gidx_s[first]] + rank;
            ent_dst[at] = i;
            ent_tok[at] = i / k_per_tok;
        }
    }
)

ACE_KERNEL(ace_group_resident_wide,
    void ace_group_resident_wide(const int* ids, int n, int k_per_tok, const unsigned char* base,
                                 long long blob, unsigned long long* grp_ptr, int* grp_start,
                                 int* counts, int* ent_dst, int* ent_tok) {
        ACE_SHARED(int, e_s, 1024);
        ACE_SHARED(int, first_s, 1024);
        ACE_SHARED(int, rank_s, 1024);
        ACE_SHARED(int, size_s, 1024);
        ACE_SHARED(int, gidx_s, 1024);
        ACE_SHARED(int, gstart_s, 1025);
        for (int i = LID_X; i < n; i += 256) e_s[i] = ids[i];
        BARRIER();
        for (int i = LID_X; i < n; i += 256) {
            const int e = e_s[i];
            int first = i;
            int rank = 0;
            int size = 0;
            for (int j = 0; j < i; ++j)
                if (e_s[j] == e) { if (first == i) first = j; ++rank; }
            if (first == i)
                for (int j = i; j < n; ++j) size += (e_s[j] == e);
            first_s[i] = first;
            rank_s[i] = rank;
            size_s[i] = (first == i) ? size : 0;
        }
        BARRIER();
        if (LID_X == 0) {
            int gi = 0;
            int acc = 0;
            for (int j = 0; j < n; ++j)
                if (first_s[j] == j) {
                    gidx_s[j] = gi;
                    gstart_s[gi] = acc;
                    grp_ptr[gi] = (unsigned long long) (base + (size_t) e_s[j] * (size_t) blob);
                    grp_start[gi] = acc;
                    acc += size_s[j];
                    ++gi;
                }
            grp_start[gi] = acc;
            counts[0] = gi;
            counts[1] = acc;
        }
        BARRIER();
        for (int i = LID_X; i < n; i += 256) {
            const int at = gstart_s[gidx_s[first_s[i]]] + rank_s[i];
            ent_dst[at] = i;
            ent_tok[at] = i / k_per_tok;
        }
    }
)

ACE_KERNEL(ace_hit_select,
    void ace_hit_select(const int* ids, const int* res_row, int k, int n_expert,
                        int* slot, int* dst, int* count) {
        if (LID_X != 0) return;
        int c = 0;
        for (int i = 0; i < k; ++i) {
            const int e = ids[i];
            const int s = (e >= 0 && e < n_expert) ? res_row[e] : -1;
            if (s >= 0) {
                slot[c] = s;
                dst[c] = i;
                ++c;
            }
        }
        count[0] = c;
    }
)

ACE_KERNEL(ace_hit_select_multi,
    void ace_hit_select_multi(const int* ids, const int* res_row, int n, int n_expert,
                              int* slot, int* dst, int* count) {
        if (LID_X != 0) return;
        int c = 0;
        for (int i = 0; i < n; ++i) {
            const int e = ids[i];
            const int s = (e >= 0 && e < n_expert) ? res_row[e] : -1;
            if (s >= 0) {
                slot[c] = s;
                dst[c] = i;
                ++c;
            }
        }
        count[0] = c;
    }
)

ACE_KERNEL(ace_add_hits,
    void ace_add_hits(float* parts, const float* hit_out, const int* dst, const int* count,
                      int n_embd) {
        const int h = BID_Y;
        if (h >= count[0]) return;
        const unsigned long long row = (unsigned long long)dst[h] * (unsigned long long)n_embd;
        for (int i = BID_X * BSIZE_X + LID_X; i < n_embd; i += GRID_X * BSIZE_X)
            parts[row + (unsigned long long)i] += hit_out[row + (unsigned long long)i];
    }
)

ace_kernel_t strata_ace_get_hit_select(void) { return _ace_get_ace_hit_select(); }
ace_kernel_t strata_ace_get_hit_select_multi(void) { return _ace_get_ace_hit_select_multi(); }
ace_kernel_t strata_ace_get_add_hits(void) { return _ace_get_ace_add_hits(); }

ace_kernel_t strata_ace_get_group_resident(void) { return _ace_get_ace_group_resident(); }
ace_kernel_t strata_ace_get_group_resident_wide(void) { return _ace_get_ace_group_resident_wide(); }
