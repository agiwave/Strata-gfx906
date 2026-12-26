/* src/backends/ace/ace_kernels_moe.c - Strata 推理算子的 ACE_KERNEL 移植（按功能域拆分）。
 * 本文件只含 ACE_KERNEL 与 getter，公共设备库统一由 ace_kernels.c 注入，
 * 保证跨翻译单元的 helper 注册顺序与单一文件实现完全一致。 */
#include "ace.h"
#include <math.h>

/* ============================================================================
 * MoE 路由专家：gate/up 与 down（iq_kernels.cu 的 native_gu_kernel /
 * native_down_kernel / native_down_multi_kernel 通用分支）
 *
 * 原生按值接收 NativeExpertLayout（字段镜像为 strata_ace_nel_t，与宿主
 * AceNelArgs 布局一致），另外把 TG/TD 放到运行期参数 tg/td。
 * 每行由一个 32-lane 子组负责（block=256 → 每块 8 行），lane 内按 k = lane
 * 步长 32 累加，最后 32-lane XOR 归约（16,8,4,2,1）与原生 warp_sum 一致。
 * ============================================================================ */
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

/* native_down_multi_kernel<TD, SUB_DOWN, false, false> 的通用分支（SUB_DOWN=true 时覆盖
 * Q6_K 等非 kq_type 类型；SUB_DOWN=false 的 hb==16 分支在数值上等价于同一 row_dot_multi）。
 * 同一 entry 的逐 k 累加顺序与 row_dot_multi 一致，warp_sum 后各 lane 值相同，
 * 故 lane==0 写出等价于原生 lane==c 写出。 */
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

/* ============================================================================
 * MoE 路由专家 LDS 布局（gfx906 默认 STRATA_EXP_MODE=7）：
 * native_gu_lds_kernel<23,1,0/1> / native_gu_kernel<23> 与
 * native_down_lds_kernel<12/13/14,256,...>。
 * 原生把激活暂存到动态共享内存后按 (row, entry) 做 lane 步长 32 的逐 k 累加
 * 与 32-lane XOR 归约；暂存不改变浮点累加顺序，故 ACE 直接全局直读，
 * 并按行块 rpb（native_gu_kernel 为 8，native_gu_lds_kernel 为 64，
 * native_down_lds_kernel 为 64）做网格步进，逐位等价。
 * ============================================================================ */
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

ace_kernel_t strata_ace_get_native_gu_kq(void) { return _ace_get_ace_native_gu_kq(); }
ace_kernel_t strata_ace_get_native_down_kq(void) { return _ace_get_ace_native_down_kq(); }
ace_kernel_t strata_ace_get_native_down_multi_kq(void) { return _ace_get_ace_native_down_multi_kq(); }
ace_kernel_t strata_ace_get_native_gu_iq4xs(void) { return _ace_get_ace_native_gu_iq4xs(); }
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
ace_kernel_t strata_ace_get_native_gu_q4k(void) { return _ace_get_ace_native_gu_q4k(); }
ace_kernel_t strata_ace_get_native_gu_q5k(void) { return _ace_get_ace_native_gu_q5k(); }
ace_kernel_t strata_ace_get_native_down_lds_q4k(void) { return _ace_get_ace_native_down_lds_q4k(); }
ace_kernel_t strata_ace_get_native_down_lds_q5k(void) { return _ace_get_ace_native_down_lds_q5k(); }
ace_kernel_t strata_ace_get_native_down_lds_q6k(void) { return _ace_get_ace_native_down_lds_q6k(); }
ace_kernel_t strata_ace_get_native_down_lds_kq(void) { return _ace_get_ace_native_down_lds_kq(); }
/* ============================================================================
 * 9a 子批：MoE decode 族（Qwen4 实测启动清单，逐位镜像原生内核）
 * ==========================================================================*/

/* history_advance_kernel（ple.cu:47）：PLE history 列移位 + 末行写入。
 * 每线程一个通道；column[row] = column[row+1] 顺序移位后写 normalized。
 * 原生签名为 2 参（网关直通 ABI），编译期几何烘入：NG_HC_DIM = hc*n_embd
 * = 4*2048 = 8192、NG_HIST = 9（ngram.hpp；filter 校验宿主常量一致，
 * 几何变化即回退原生）。 */
ACE_KERNEL(ace_moe_hist_advance,
    void ace_moe_hist_advance(float* history, const float* normalized) {
        const int channel = BID_X * BSIZE_X + LID_X;
        if (channel >= 8192) return;
        float* column = history + (long long)channel * 9;
        for (int row = 0; row + 1 < 9; ++row) column[row] = column[row + 1];
        column[8] = normalized[channel];
    }
)

/* gather_rows16_kernel（prefill/kernels.cu:4031）：按 src 行号做 uint4（16B =
 * 8 个 bf16）整行拷贝。原生以 uint4 视图读写；ACE 侧分解为 4 个 u32 拷贝，
 * 纯搬运逐位一致（避免 CPU 路径的向量类型依赖）。 */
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

/* gate_attn_kernel（prefill/kernels.cu:4224）：QSA 注意力输出按 query 行尾 gate
 * 做 sigmoid 门控并写 f16（hf = __float2half_rn）。原生签名为 5 参（网关直通
 * ABI），CompiledQsaQueryRows 编译期几何烘入（q4_lite：n_head=16、head_dim=256，
 * width=16*256=4096；filter 仅校验启动覆盖）：query_offset(i) = (i/256)*512 + i%256
 * （只依赖 head_dim），gate 在该 2*head_dim 段末尾（+256）；output_offset(i, ld16)
 * = (i/4096)*ld16 + i%4096。expf 为精确版（strata_ace_exp_acc），尾乘 hf(a*sig)
 * 由 hipcc 融合为 gfx906 v_fma_mixlo_f16（float×float 精确积单次舍入到 f16），
 * ACE 侧以 strata_ace_f32_mul_to_f16 等价实现，避免双重舍入在半精度中点处
 * 产生 1-ULP 差异（T=7 逐位回归已覆盖）。
 * 注：n_head 必须取 q4_lite 的 16（非 flash_next 默认 24），否则 width 错误、
 * output_offset 在 i>=4096 处与原生发散。 */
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

/* swiglu_pair4_kernel<false>（prefill/kernels.cu:4014）：SwiGLU(g)*u → 饱和 f16。
 * 逐元素 gv/(1+__expf(-gv))*uv（除法/乘法均普通舍入，__expf 近似指数），
 * hf_sat 饱和转换。原生 float4/uint2 视图分解为标量读写（纯 reshape 逐位一致）。
 * OUT_BF16=false 实例（hf_sat 路径）；OUT_BF16=true 实例不在本批。 */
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
ace_kernel_t strata_ace_get_moe_hist_advance(void) { return _ace_get_ace_moe_hist_advance(); }
ace_kernel_t strata_ace_get_moe_gather_rows16(void) { return _ace_get_ace_moe_gather_rows16(); }
ace_kernel_t strata_ace_get_moe_gate_attn(void) { return _ace_get_ace_moe_gate_attn(); }
ace_kernel_t strata_ace_get_moe_swiglu_pair4(void) { return _ace_get_ace_moe_swiglu_pair4(); }

/* conv_residual_kernel（native_ple_postops.cu:75）：PLE 因果卷积（4 抽头，
 * history 列布局 [c][HISTORY]，第 3 抽头取 normalized）+ SiLU（精确 expf）
 * + 残差 result = hidden + (gated + activation)。全部显式舍入
 * （__fmul_rn/__fadd_rn → strata_ace_fmul_rn/fadd_rn），循环变量避开单字母。
 * D = n_embd*hc（生产 8192），HISTORY=9 由适配层传入。 */
ACE_KERNEL(ace_ple_conv_residual,
    void ace_ple_conv_residual(const float* history, const float* normalized,
                               const unsigned short* weights, const float* hidden,
                               const float* gated, float* conv, float* result) {
        const int c = BID_X * BSIZE_X + LID_X;
        if (c >= 8192) return;
        float sum = 0.0f;
        for (int idx = 0; idx < 4; ++idx) {
            const float x = idx == 3 ? normalized[c]
                                     : history[(long long)c * 9 + 3 * idx];
            const float w = k_f16_to_f32(weights[(long long)c * 4 + idx]);
            const float term = strata_ace_fmul_rn(x, w);
            sum = idx == 0 ? term : strata_ace_fadd_rn(sum, term);
        }
        const float activation = sum / (1.0f + strata_ace_exp_acc(-sum));
        conv[c] = activation;
        result[c] = strata_ace_fadd_rn(hidden[c], strata_ace_fadd_rn(gated[c], activation));
    }
)

/* gate_kernel（native_ple_postops.cu:44）：PLE 超连接 key/query 点积门控。
 * 512 线程 × 8 个部分lane（d = tid + j*512），乘积显式 __fmul_rn（注释明确
 * "materialized MUL rounding (never a dot FMA)"），部分和顺序累加后 32-lane
 * XOR 树归约 + shared 二级归约（lane < 16）。尾步 fma(scale,sum,0)、
 * sqrt(fmax(fabs,1e-6))、符号sigmoid（精确 expf）。N=n_embd 运行期参数。 */
ACE_KERNEL(ace_ple_gate,
    void ace_ple_gate(const float* key, const float* query, float* gate,
                      float scale) {
        float sums[8];
        for (int j = 0; j < 8; ++j) sums[j] = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const int d = LID_X + j * 512;
            const float p = d < 2048
                ? strata_ace_fmul_rn(key[(long long)BID_X * 2048 + d],
                                     query[(long long)BID_X * 2048 + d])
                : 0.0f;
            sums[j] += p;
        }
        float sum = 0.0f;
        for (int j = 0; j < 8; ++j) sum += sums[j];
        ACE_SHARED(float, partials, 32);
        sum = strata_ace_warp_sum_xor(sum);
        const int lane = LID_X % 32;
        if (!lane) partials[LID_X / 32] = sum;
        BARRIER();
        sum = lane < 16 ? partials[lane] : 0.0f;
        sum = strata_ace_warp_sum_xor(sum);
        if (LID_X == 0) {
            const float s = strata_ace_fmadd_rn(scale, sum, 0.0f);
            const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
            const float sign = (float)((s > 0.0f) - (s < 0.0f));
            gate[BID_X] = 1.0f / (1.0f + strata_ace_exp_acc(-strata_ace_fmul_rn(sign, mag)));
        }
    }
)

/* rms_rep_kernel（native_ple_postops.cu:100）：PLE 的 RMSNorm，gamma 行按
 * H 循环重复（row % H 取组）。原生签名为 (input, gamma, output) 3 参，N=2048、
 * H=4、NG_RMS_EPS=1e-6f、BlockSize=1024 全部烘入（网关直通 ABI，filter 校验
 * 宿主几何一致）。partial += value*value 依赖编译器 contract（原生与 ACE
 * 同为 clang -O2 contract=on，均融合为 fma，逐位一致）；输出链
 * scale*input*gamma 普通乘法；mean = partial / 2048（原生以编译期常量 N 除，
 * 无 fast-math 下同为真除法，见 native_ple_postops.cu:125 注释）。 */
ACE_KERNEL(ace_ple_rms_rep,
    void ace_ple_rms_rep(const float* input, const float* gamma, float* output) {
        const int tid = LID_X;
        const long long row_offset = (long long)BID_X * 2048;
        input += row_offset;
        output += row_offset;
        gamma += (long long)(BID_X % 4) * 2048;
        float partial = 0.0f;
        for (int col = tid; col < 2048; col += 1024) {
            const float value = input[col];
            partial += value * value;
        }
        ACE_SHARED(float, sums, 32);
        partial = strata_ace_warp_sum_xor(partial);
        const int lane = tid % 32;
        if (lane == 0) sums[tid / 32] = partial;
        BARRIER();
        partial = 0.0f;
        if (lane < 32) partial = sums[lane];
        partial = strata_ace_warp_sum_xor(partial);
        const float mean = partial / 2048;
        const float scale = krsqrt(mean + 1e-6f);
        for (int col = tid; col < 2048; col += 1024) output[col] = scale * input[col] * gamma[col];
    }
)

/* weighted_rms_norm<1024>（native_gr_norm.cu:46）：GR 每 token 路径的加权
 * RMSNorm。2D grid（n_rows, n_tok）：row = BID_Y*GRID_X + BID_X，gamma 组偏移
 * BID_X*n_cols（每 gamma 组一块行带）。与 rms_rep 同为 contract 依赖的平方和、
 * 运行期 n_cols 除法、krsqrt、普通乘输出链；BlockSize=1024（n_cols>=1024 分支）。 */
ACE_KERNEL(ace_gr_rms_norm_w1024,
    void ace_gr_rms_norm_w1024(const float* input, const float* gamma, float* output,
                               int n_cols, float eps) {
        const int tid = LID_X;
        const long long row = (long long)BID_Y * GRID_X + BID_X;
        const long long row_offset = row * n_cols;
        input += row_offset;
        gamma += (long long)BID_X * n_cols;
        output += row_offset;
        float partial = 0.0f;
        for (int col = tid; col < n_cols; col += 1024) {
            const float value = input[col];
            partial += value * value;
        }
        ACE_SHARED(float, sums, 32);
        partial = strata_ace_warp_sum_xor(partial);
        const int lane = tid % 32;
        if (lane == 0) sums[tid / 32] = partial;
        BARRIER();
        partial = 0.0f;
        if (lane < 32) partial = sums[lane];
        partial = strata_ace_warp_sum_xor(partial);
        const float mean = partial / n_cols;
        const float scale = krsqrt(mean + eps);
        for (int col = tid; col < n_cols; col += 1024) output[col] = scale * input[col] * gamma[col];
    }
)

/* norm<256>（native_qsa.cu:45）：QSA 路径 RMSNorm。1D grid（每块一行），
 * gamma 无组偏移，BlockSize=256（8 个 warp，二级归约 lane < 8 三目取数）。
 * 其余语义与 weighted_rms_norm 相同（contract 平方和、运行期除法、krsqrt）。 */
ACE_KERNEL(ace_qsa_norm256,
    void ace_qsa_norm256(const float* input, const float* gamma, float* output,
                         int n_cols, float eps) {
        const int tid = LID_X;
        const long long row_offset = (long long)BID_X * n_cols;
        input += row_offset;
        output += row_offset;
        float partial = 0.0f;
        for (int col = tid; col < n_cols; col += 256) {
            const float x = input[col];
            partial += x * x;
        }
        ACE_SHARED(float, sums, 32);
        partial = strata_ace_warp_sum_xor(partial);
        const int lane = tid % 32;
        if (lane == 0) sums[tid / 32] = partial;
        BARRIER();
        partial = lane < 8 ? sums[lane] : 0.0f;
        partial = strata_ace_warp_sum_xor(partial);
        const float mean = partial / n_cols;
        const float scale = krsqrt(mean + eps);
        for (int col = tid; col < n_cols; col += 256) output[col] = scale * input[col] * gamma[col];
    }
)
ACE_KERNEL(ace_ple_postops_fused,
    void ace_ple_postops_fused(const float* projected_key, const float* hidden, const float* value,
                               const float* history, const float* norm_key, const float* norm_query,
                               const float* norm_conv, const unsigned short* conv_w,
                               float* key_out, float* query_out, float* gate_out, float* gated_out,
                               float* norm_out, float* conv_out, float* result_out,
                               int n_cols, float eps, float scale) {
        const int tid = LID_X;
        const int head = BID_X;
        const int lane = tid % 32;
        ACE_SHARED(float, skey, 2048);
        ACE_SHARED(float, squery, 2048);
        ACE_SHARED(float, sgated, 2048);
        ACE_SHARED(float, snorm, 2048);
        ACE_SHARED(float, sums, 64);
        ACE_SHARED(float, partials, 32);
        ACE_SHARED(float, ggate, 1);
        const long long off = (long long)head * 2048;
        const float* kin = projected_key + off;
        const float* hin = hidden + off;
        float pk = 0.0f;
        float pq = 0.0f;
        for (int col = tid; col < 2048; col += 1024) {
            const float xk = kin[col];
            pk += xk * xk;
            const float xh = hin[col];
            pq += xh * xh;
        }
        pk = strata_ace_warp_sum_xor(pk);
        pq = strata_ace_warp_sum_xor(pq);
        if (lane == 0) {
            sums[tid / 32] = pk;
            sums[32 + tid / 32] = pq;
        }
        BARRIER();
        pk = 0.0f;
        pq = 0.0f;
        if (lane < 32) {
            pk = sums[lane];
            pq = sums[32 + lane];
        }
        pk = strata_ace_warp_sum_xor(pk);
        pq = strata_ace_warp_sum_xor(pq);
        {
            const float mean_k = pk / n_cols;
            const float scale_k = krsqrt(mean_k + eps);
            const float mean_q = pq / n_cols;
            const float scale_q = krsqrt(mean_q + eps);
            const float* kg = norm_key + off;
            const float* qg = norm_query + off;
            float* kout = key_out + off;
            float* qout = query_out + off;
            float* nout = norm_out + off;
            for (int col = tid; col < 2048; col += 1024) {
                const float yk = scale_k * kin[col] * kg[col];
                skey[col] = yk;
                kout[col] = yk;
                const float yq = scale_q * hin[col] * qg[col];
                squery[col] = yq;
                if (qout != nout) qout[col] = yq;
            }
        }
        BARRIER();
        if (tid < 512) {
            float s0 = 0.0f;
            float s1 = 0.0f;
            float s2 = 0.0f;
            float s3 = 0.0f;
            float s4 = 0.0f;
            float s5 = 0.0f;
            float s6 = 0.0f;
            float s7 = 0.0f;
            float g0 = 0.0f;
            float g1 = 0.0f;
            float g2 = 0.0f;
            float g3 = 0.0f;
            float g4 = 0.0f;
            float g5 = 0.0f;
            float g6 = 0.0f;
            float g7 = 0.0f;
            const int d0 = tid;
            const int d1 = tid + 512;
            const int d2 = tid + 1024;
            const int d3 = tid + 1536;
            const int d4 = tid + 2048;
            const int d5 = tid + 2560;
            const int d6 = tid + 3072;
            const int d7 = tid + 3584;
            g0 = d0 < 2048 ? strata_ace_fmul_rn(skey[d0], squery[d0]) : 0.0f;
            g1 = d1 < 2048 ? strata_ace_fmul_rn(skey[d1], squery[d1]) : 0.0f;
            g2 = d2 < 2048 ? strata_ace_fmul_rn(skey[d2], squery[d2]) : 0.0f;
            g3 = d3 < 2048 ? strata_ace_fmul_rn(skey[d3], squery[d3]) : 0.0f;
            g4 = d4 < 2048 ? strata_ace_fmul_rn(skey[d4], squery[d4]) : 0.0f;
            g5 = d5 < 2048 ? strata_ace_fmul_rn(skey[d5], squery[d5]) : 0.0f;
            g6 = d6 < 2048 ? strata_ace_fmul_rn(skey[d6], squery[d6]) : 0.0f;
            g7 = d7 < 2048 ? strata_ace_fmul_rn(skey[d7], squery[d7]) : 0.0f;
            s0 += g0;
            s1 += g1;
            s2 += g2;
            s3 += g3;
            s4 += g4;
            s5 += g5;
            s6 += g6;
            s7 += g7;
            float sum = 0.0f;
            sum += s0;
            sum += s1;
            sum += s2;
            sum += s3;
            sum += s4;
            sum += s5;
            sum += s6;
            sum += s7;
            sum = strata_ace_warp_sum_xor(sum);
            if (!lane) partials[tid / 32] = sum;
        }
        BARRIER();
        if (tid < 512) {
            float sum = lane < 16 ? partials[lane] : 0.0f;
            sum = strata_ace_warp_sum_xor(sum);
            if (tid == 0) {
                const float s = strata_ace_fmadd_rn(scale, sum, 0.0f);
                const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
                const float sign = (float)((s > 0.0f) - (s < 0.0f));
                const float gv = 1.0f / (1.0f + strata_ace_exp_acc(-strata_ace_fmul_rn(sign, mag)));
                gate_out[head] = gv;
                ggate[0] = gv;
            }
        }
        BARRIER();
        const float gv = ggate[0];
        float* gout = gated_out + off;
        for (int col = tid; col < 2048; col += 1024) {
            const float y = value[col] * gv;
            sgated[col] = y;
            gout[col] = y;
        }
        const float* cg = norm_conv + off;
        float* nout = norm_out + off;
        float partial = 0.0f;
        for (int col = tid; col < 2048; col += 1024) {
            const float x = sgated[col];
            partial += x * x;
        }
        partial = strata_ace_warp_sum_xor(partial);
        if (lane == 0) sums[tid / 32] = partial;
        BARRIER();
        partial = 0.0f;
        if (lane < 32) partial = sums[lane];
        partial = strata_ace_warp_sum_xor(partial);
        {
            const float mean = partial / n_cols;
            const float kscale = krsqrt(mean + eps);
            for (int col = tid; col < 2048; col += 1024) {
                const float y = kscale * sgated[col] * cg[col];
                snorm[col] = y;
                nout[col] = y;
            }
        }
        for (int col = tid; col < 2048; col += 1024) {
            const long long g = off + col;
            float csum = 0.0f;
            for (int idx = 0; idx < 4; ++idx) {
                const float x = idx == 3 ? snorm[col] : history[g * 9 + 3 * idx];
                const float w = k_f16_to_f32(conv_w[g * 4 + idx]);
                const float term = strata_ace_fmul_rn(x, w);
                csum = idx == 0 ? term : strata_ace_fadd_rn(csum, term);
            }
            const float activation = csum / (1.0f + strata_ace_exp_acc(-csum));
            conv_out[g] = activation;
            result_out[g] = strata_ace_fadd_rn(hidden[g], strata_ace_fadd_rn(sgated[col], activation));
        }
    }
)

ace_kernel_t strata_ace_get_ple_conv_residual(void) { return _ace_get_ace_ple_conv_residual(); }
ace_kernel_t strata_ace_get_ple_postops_fused(void) { return _ace_get_ace_ple_postops_fused(); }
ace_kernel_t strata_ace_get_ple_gate(void) { return _ace_get_ace_ple_gate(); }
ace_kernel_t strata_ace_get_ple_rms_rep(void) { return _ace_get_ace_ple_rms_rep(); }
ace_kernel_t strata_ace_get_gr_rms_norm_w1024(void) { return _ace_get_ace_gr_rms_norm_w1024(); }
ace_kernel_t strata_ace_get_qsa_norm256(void) { return _ace_get_ace_qsa_norm256(); }

/* combine_k_vec4<false,false>（native_moe.cu:90）：MoE 专家部分和组合。
 * 原生 6 参 ABI：(parts4, weights, shared4, output4, n4, sg)，ZADD=false/
 * GATED=false 实例不读取 shared4/sg。首专家乘积普通舍入（p0*w0，注释明确
 * "the first product rounded"），随后 KU-1=7 个专家按序 fmaf 链（逐位契约，
 * 见 native_moe.cu:126 注释），KU=8 烘入（q4_lite n_expert_used；生产
 * Qwen4-35B-A3B 即 q4_lite 形状，见 docs/QWEN4_35B.md）。grid ((n4+127)/128, n_tok)、
 * block 128；tk=BID_Y。原生 float4 视图分解为标量（4 float/组），
 * fmaf → k_fma（GPU fmaf，与原生 fmaf() 逐位一致）。 */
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

/* moe_combine4_kernel（prefill/kernels.cu:4058）：slot 间接寻址的专家行组合。
 * 原生 8 参 ABI：(Dm, slot, w, shared, sg, bo, T, row_sd)，N=2048、KU=8 烘入
 * （q4_lite n_expert_used）。每线程 4 列（float4），8 个专家的权重/行先全部
 * 载入（ww/vx 数组，行乘 row_sd 可选缩放），再按专家序 fmaf 链；尾步 shared
 * 门控 s + sh*g（contract 依赖，原生与 ACE 同融合）。sigm = 1/(1+__expf(-x))。
 * grid blocks_for(T*(N/4))、block 256。vx[32]/ww[8] 数组尺寸按 KU=8 烘入。 */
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

/* route_kernel<8>（prefill/kernels.cu:3881）：prefill 路由 top-K（REG=8，
 * 原生 5 参 ABI (logits, ids, wout, T, ld)，ld 为原生默认实参 REG*32=256，
 * KU=8 烘入（q4_lite n_expert_used））。32-lane warp，256 线程 = 8 warp，每 warp
 * 一个 token。softmax（精确 expf、1/warp_sum 普通除、NaN→-FLT_MAX）后 8 轮
 * warp 内 top-k：局部 8 寄存器扫描 + XOR 树（best 浮点 / expert 整型双 shuffle，
 * 最小 id 胜平局），胜者 lane 以常量索引展开置 -INFINITY（避免动态索引
 * 溢出到 local memory）。selected_sum 经 warp_sum 后 fmax 下限
 * 6.103515625e-5。ids/wout 前 8 lane 写出。
 * ACE JIT 无 math.h 的 INFINITY/FLT_MAX，以 strata_ace_u32_as_f32 位模式
 * （0xff800000=-INF、0xff7fffff=-FLT_MAX）等价替换，逐位一致。 */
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

/* route_topk_logits_w64<256,8>（native_router.cu:285，gfx906 生产路径）：
 * 64-lane wavefront 路由 top-K。每 wavefront 一个 token（block dim3(64,4)，
 * tk = BID_X*4 + LID_Y——LID_Y=threadIdx.y 是块内 token 行；误用 BID_Y=blockIdx.y
 * 会令 grid[1]=1 时块内 4 行全算同一 token、漏写其余 token），V = NE/64 = 4 个 key/lane。
 * route_key 保序整数键
 * （NaN→-FLT_MAX、-0 并入 +0），KU 轮 64-lane XOR 树（mask 32..1，浮点键 +
 * 整型索引双 shuffle，最小 id 胜平局），胜者 lane 置键 0。权重 = 选中 logit
 * 减 top0 的 expf（精确）再按 32-lane 子组和（XOR 距离 16..1、width 64，
 * 两个 32-lane 子组独立归约；lane>=32 的 w_raw 为 0 不影响）归一，
 * 下限 6.103515625e-5。 */
ACE_KERNEL(ace_route_topk_w64,
    void ace_route_topk_w64(const float* logits, int* ids, float* weights,
                            int n_tok) {
        const int tk = BID_X * 4 + (int)LID_Y;   /* threadIdx.y（块内行），非 blockIdx.y */
        if (tk >= n_tok) return;
        logits += (long long)tk * 256;
        ids += (long long)tk * 8;
        weights += (long long)tk * 8;
        const int lane = LID_X;
        unsigned int rkey[4];
        for (int j = 0; j < 4; ++j) {
            float x = logits[lane + j * 64];
            if (isnan(x)) x = strata_ace_u32_as_f32(0xff7fffffu);   /* -FLT_MAX（ACE JIT 无 math.h 常量） */
            rkey[j] = strata_ace_route_key(x);
        }
        float sel_logit = strata_ace_u32_as_f32(0xff7fffffu);   /* -FLT_MAX */
        float top0_logit = strata_ace_u32_as_f32(0xff7fffffu);  /* -FLT_MAX */
        for (int rank = 0; rank < 8; ++rank) {
            unsigned int best = rkey[0];
            int expert = lane;
            for (int j = 1; j < 4; ++j) {
                const int bb = rkey[j] > best;
                best = bb ? rkey[j] : best;
                expert = bb ? (lane + j * 64) : expert;
            }
            for (int mask = 32; mask; mask >>= 1) {
                const unsigned int other = strata_ace_shfl_xor64_u(best, mask);
                const int other_id = strata_ace_shfl_xor64_i(expert, mask);
                const int bb = (other > best) || (other == best && other_id < expert);
                best = bb ? other : best;
                expert = bb ? other_id : expert;
            }
            const float bestf = strata_ace_route_unkey(best);
            if (rank == 0) top0_logit = bestf;
            const int win = (expert & 63) == lane;
            for (int j = 0; j < 4; ++j) {
                if (win && lane + j * 64 == expert) rkey[j] = 0u;
            }
            if (win) ids[rank] = expert;
            if (rank == (lane & 31)) sel_logit = bestf;
        }
        const float w_raw = (lane < 8) ? strata_ace_exp_acc(sel_logit - top0_logit) : 0.0f;
        float selected_sum = w_raw;
        for (int mask = 16; mask; mask >>= 1) selected_sum += strata_ace_shfl_xor64(selected_sum, mask);
        selected_sum = fmaxf(selected_sum, 6.103515625e-5f);
        if (lane < 8) weights[lane] = w_raw / selected_sum;
    }
)

/* bf16_f32_mmvf_kernel<256>（native_bf16.cu:87）：bf16 权重 × f32 激活的单行
 * GEMV（每块一个输出）。原生 6 参 ABI 全匹配。build-ace 定义 STRATA_Q4_OPT
 * （strata_geometry.cmake 对 q4_lite+CUDA/HIP 恒定义）且 HIP 下 STRATA_MMVF_Q4W
 * 需 fast 位 2（mmvf_fast() 在 q4_opt_enabled() 时置位），故生产 Qwen4
 * n_in=2048 走 Q4 分支：4 遍展开（wv[4]/xv 先行载入，低/高半各一次有序 fma，
 * 与通用循环同序）。另有 fast!=0 且 n_in==2560 的 5 遍展开与通用步进循环。
 * CHK 诊断分支（fast==2）只写统计缓冲（g_mmvf_chk），不影响输出，省略。
 * 归约：32-lane XOR 树 → shared partials（8 warp）→ 32-lane XOR 树，t==0 写出。
 * grid = grid_pad(n_out, 256)（gfx906 上恒等；padded 块由 n_out 守卫）。 */
ACE_KERNEL(ace_bf16_mmvf256,
    void ace_bf16_mmvf256(const float* x, const unsigned short* w, float* y,
                          int n_in, int fast, int n_out) {
        if ((int)BID_X >= n_out) return;
        const int t = LID_X;
        const unsigned int* weights2 = (const unsigned int*)(w + (long long)BID_X * n_in);
        ACE_SHARED(float, partials, 32);
        if (t < 32) partials[t] = 0.0f;
        BARRIER();
        float acc = 0.0f;
        if ((fast & 4) != 0 && n_in == 2048) {
            unsigned int wv[4];
            float xv[8];
            for (int qq = 0; qq < 4; ++qq) {
                wv[qq] = weights2[t + qq * 256];
                xv[2 * qq] = x[(t + qq * 256) * 2];
                xv[2 * qq + 1] = x[(t + qq * 256) * 2 + 1];
            }
            for (int qq = 0; qq < 4; ++qq) {
                acc = k_fma(strata_ace_u32_as_f32((wv[qq] & 0xffffu) << 16), xv[2 * qq], acc);
                acc = k_fma(strata_ace_u32_as_f32(wv[qq] & 0xffff0000u), xv[2 * qq + 1], acc);
            }
        } else if (fast != 0 && n_in == 2560) {
            unsigned int wv[5];
            float xv[10];
            for (int qq = 0; qq < 5; ++qq) {
                wv[qq] = weights2[t + qq * 256];
                xv[2 * qq] = x[(t + qq * 256) * 2];
                xv[2 * qq + 1] = x[(t + qq * 256) * 2 + 1];
            }
            for (int qq = 0; qq < 5; ++qq) {
                acc = k_fma(strata_ace_u32_as_f32((wv[qq] & 0xffffu) << 16), xv[2 * qq], acc);
                acc = k_fma(strata_ace_u32_as_f32(wv[qq] & 0xffff0000u), xv[2 * qq + 1], acc);
            }
        } else {
            for (int pair = t; pair < n_in / 2; pair += 256) {
                const unsigned int weight = weights2[pair];
                acc = k_fma(strata_ace_u32_as_f32((weight & 0xffffu) << 16), x[pair * 2], acc);
                acc = k_fma(strata_ace_u32_as_f32(weight & 0xffff0000u), x[pair * 2 + 1], acc);
            }
        }
        acc = strata_ace_warp_sum_xor(acc);
        if ((t & 31) == 0) partials[t / 32] = acc;
        BARRIER();
        if (t < 32) acc = strata_ace_warp_sum_xor(partials[t]);
        if (t == 0) y[BID_X] = acc;
    }
)

ace_kernel_t strata_ace_get_moe_combine_vec4(void) { return _ace_get_ace_moe_combine_vec4(); }
ace_kernel_t strata_ace_get_moe_combine4(void) { return _ace_get_ace_moe_combine4(); }
ace_kernel_t strata_ace_get_route_top8(void) { return _ace_get_ace_route_top8(); }
ace_kernel_t strata_ace_get_route_topk_w64(void) { return _ace_get_ace_route_topk_w64(); }
ace_kernel_t strata_ace_get_bf16_mmvf256(void) { return _ace_get_ace_bf16_mmvf256(); }
ACE_KERNEL(ace_select_walk,
    void ace_select_walk(const float* pair_sc, const int* tok, int rows,
                         int* out_tok, float* out_prob) {
        if (LID_X != 0) return;
        int b = 0;
        for (int i = 0; i < rows; ++i) {
            const float* sc = pair_sc + b * 16;
            int bj = 0;
            float bv = sc[0];
            for (int j = 1; j < 16; ++j)
                if (sc[j] > bv) { bv = sc[j]; bj = j; }
            float z = 0.0f;
            for (int j = 0; j < 16; ++j) z += strata_ace_exp_fast(sc[j] - bv);
            out_tok[i] = tok[i * 16 + bj];
            out_prob[i] = 1.0f / z;
            b = 1 + i * 16 + bj;
        }
    }
)

ace_kernel_t strata_ace_get_select_walk(void) { return _ace_get_ace_select_walk(); }
ACE_KERNEL(ace_conv_residual_batch,
    void ace_conv_residual_batch(const float* history, const float* normalized,
                                 const unsigned short* weights, float* hidden,
                                 const float* gated, int ntok) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= (long long)ntok * 8192) return;
        const int t = (int)(i / 8192);
        const int c = (int)(i % 8192);
        float sum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            const int p = t - 9 + 3 * k;
            const float x = p >= 0 ? normalized[(long long)p * 8192 + c]
                                   : history[(long long)c * 9 + (9 + p)];
            const float wk = k_f16_to_f32(weights[(long long)c * 4 + k]);
            const float term = strata_ace_fmul_rn(x, wk);
            sum = k == 0 ? term : strata_ace_fadd_rn(sum, term);
        }
        const float activation = sum / (1.0f + strata_ace_exp_acc(-sum));
        hidden[i] = strata_ace_fadd_rn(hidden[i], strata_ace_fadd_rn(gated[i], activation));
    }
)

ace_kernel_t strata_ace_get_conv_residual_batch(void) { return _ace_get_ace_conv_residual_batch(); }
