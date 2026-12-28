    /* dflash2 gemm_rows_kernel 的按值 Df2Segs 镜像（sizeof=104，与宿主逐字段一致） */
    typedef struct {
        const signed char* q;
        const unsigned short* d;   /* __half 位模式 */
        float* y;
        int n_out;
        int row0;
    } strata_ace_df2seg_t;
    typedef struct {
        strata_ace_df2seg_t s[3];
        int n;
    } strata_ace_df2segs_t;
    /* vec_dot_q5_K_q8_1（block_q5_K 176B：dm@0, scales@4, qh@16, qs@48） */
    float strata_ace_dot_q5k(const unsigned char* row, const unsigned char* xq, int kbx, int iqs) {
        const unsigned char* b = row + (size_t)kbx * 176;
        const int bq8_offset = 2 * ((iqs / 2) / 4);
        const int j = (iqs / 2) % 4;
        const int qoff = 16 * bq8_offset + 4 * j;
        const int hoff = 4 * j;
        int vl[2];
        int vh[2];
        int u[4];
        unsigned char aux[4];
        float d8[2];
        vl[0] = (int)strata_ace_ld_u32(b + 48 + qoff);
        vl[1] = (int)strata_ace_ld_u32(b + 48 + qoff + 16);
        vh[0] = (int)(strata_ace_ld_u32(b + 16 + hoff) >> bq8_offset);
        vh[1] = (int)(strata_ace_ld_u32(b + 16 + hoff + 16) >> bq8_offset);
        strata_ace_k_scale_min(b + 4, bq8_offset, aux);
        ACE_LOOP_UNROLL
        for (int i = 0; i < 2; ++i) {
            const unsigned char* q8 = xq + (size_t)(kbx * 8 + bq8_offset + i) * 36;
            d8[i] = k_f16_to_f32(strata_ace_ld_u16(q8));
            u[2 * i + 0] = (int)strata_ace_ld_u32(q8 + 4 + 4 * j);
            u[2 * i + 1] = (int)strata_ace_ld_u32(q8 + 4 + 4 * (j + 4));
        }
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
        ACE_LOOP_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
            const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
            const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
            const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
            const int v0i = vl0i | vh0i;
            const int v1i = vl1i | vh1i;
            const int dot1 = strata_ace_dp4a(v0i, u[2 * i + 0], strata_ace_dp4a(v1i, u[2 * i + 1], 0));
            const int dot2 = strata_ace_bytesum2(u[2 * i + 0], u[2 * i + 1]);
            sumf_d += d8[i] * (dot1 * (int)aux[i]);
            sumf_m += d8[i] * (dot2 * (int)aux[2 + i]);
        }
        const float d = k_f16_to_f32(strata_ace_ld_u16(b));
        const float dmin = k_f16_to_f32(strata_ace_ld_u16(b + 2));
        return d * sumf_d - dmin * sumf_m;
    }
    /* Split<14>::apply（Q6_K，block_q6_K 210B：ql@0, qh@128, scales@192, d@208） */
    float strata_ace_dot_q6k(const unsigned char* row, const unsigned char* xq, int kbx, int iqs) {
        const unsigned char* b = row + (size_t)kbx * 210;
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);
        const int vl = (int)strata_ace_ld_u32(b + 4 * iqs);
        const int vh = (int)(strata_ace_ld_u32(b + 128 + 4 * (8 * (iqs / 16) + iqs % 8)) >> vh_shift);
        const unsigned char* scales = b + 192 + scale_offset;
        int vi[2];
        int sc[2];
        ACE_LOOP_UNROLL
        for (int i = 0; i < 2; ++i) {
            sc[i] = (int)(signed char)scales[4 * i];
            const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
            const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
            /* Q6_K 字节恒在 0..63，等价于 -32 的饱和减法，按原生 gfx906 的无借位写法 */
            vi[i] = (int)(((unsigned int)(vil | vih) + 0x60606060u) ^ 0x80808080u);
        }
        const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
        float sumf = 0.0f;
        ACE_LOOP_UNROLL
        for (int i = 0; i < 2; ++i) {
            const unsigned char* q8 = xq + (size_t)(kbx * 8 + bq8_offset + 2 * i) * 36;
            const int u = (int)strata_ace_ld_u32(q8 + 4 + 4 * (iqs % 8));
            const float d8 = k_f16_to_f32(strata_ace_ld_u16(q8));
            sumf += d8 * (strata_ace_dp4a(vi[i], u, 0) * sc[i]);
        }
        return k_f16_to_f32(strata_ace_ld_u16(b + 208)) * sumf;
    }
    /* IQ4_XS（block_iq4_xs 136B：d@0, scales_h@2, scales_l@4, qs@8；
     * 256 值为 8 个 32 值子块，每子块 16B qs + 6-bit scale）。
     * kvalues_iq4nl 与 get_int_from_table_16 的偶/奇半字节查表逐位一致。 */
    int strata_ace_iq4nl_val(int idx) {
        switch (idx) {
            case 0: return -127;
            case 1: return -104;
            case 2: return -83;
            case 3: return -65;
            case 4: return -49;
            case 5: return -35;
            case 6: return -22;
            case 7: return -10;
            case 8: return 1;
            case 9: return 13;
            case 10: return 25;
            case 11: return 38;
            case 12: return 53;
            case 13: return 69;
            case 14: return 89;
            default: return 113;
        }
    }
    /* 一次把 uint32 的 8 个半字节解成低/高两组 4 个 int8（与原生 i8_table16 一致）。
     * HIP/CUDA 用 __byte_perm 实现为单条 v_perm_b32，避免逐半字节分支查表。 */
    void strata_ace_iq4xs_pair(unsigned int a, unsigned int* lo_out, unsigned int* hi_out) {
        /* 16 项 codebook 以 64-bit 立即数保存，按 nibble 动态移位取值；无分支、无查表。
         * 低位字节表：idx 0..7，高位字节表：idx 8..15（有符号值取低 8 位）。 */
        const unsigned long long lo0 = 0xF6EADDCFBFAD9881ull; /* bytes: -127,-104,-83,-65,-49,-35,-22,-10 */
        const unsigned long long hi0 = 0x7159453526190D01ull; /* bytes: 1,13,25,38,53,69,89,113 */
        unsigned int lo = 0u;
        unsigned int hi = 0u;
        for (int k = 0; k < 4; ++k) {
            const unsigned int byte = (a >> (8 * k)) & 0xffu;
            const unsigned int n0 = byte & 15u;
            const unsigned int n1 = (byte >> 4) & 15u;
            const unsigned long long c_lo = (n0 & 8u) ? hi0 : lo0;
            const unsigned long long c_hi = (n1 & 8u) ? hi0 : lo0;
            const unsigned int v0 = (unsigned int)((c_lo >> ((n0 & 7u) * 8u)) & 0xffu);
            const unsigned int v1 = (unsigned int)((c_hi >> ((n1 & 7u) * 8u)) & 0xffu);
            lo |= v0 << (8 * k);
            hi |= v1 << (8 * k);
        }
        *lo_out = lo;
        *hi_out = hi;
    }
    int strata_ace_iq4xs_pack(unsigned int a, int odd) {
        unsigned int lo;
        unsigned int hi;
        strata_ace_iq4xs_pair(a, &lo, &hi);
        return (int)(odd ? hi : lo);
    }
    float strata_ace_dot_iq4xs(const unsigned char* row, const unsigned char* xq,
                               int kbx, int iqs) {
        const unsigned char* b = row + (size_t)kbx * 136;
        const unsigned char* q = b + 8 + 4 * iqs;
        const unsigned char* q8blk = xq + (size_t)(kbx * 8 + iqs / 4) * 36;
        int sumi = 0;
        for (int j = 0; j < 4; ++j) {
            const unsigned int a = strata_ace_ld_u32(q + 4 * j);
            unsigned int vx;
            unsigned int vy;
            strata_ace_iq4xs_pair(a, &vx, &vy);
            const int u0 = (int)strata_ace_ld_u32(q8blk + 4 + 4 * j);
            const int u1 = (int)strata_ace_ld_u32(q8blk + 4 + 4 * (j + 4));
            sumi = strata_ace_dp4a((int)vx, u0, sumi);
            sumi = strata_ace_dp4a((int)vy, u1, sumi);
        }
        const int scales_h = (int)strata_ace_ld_u16(b + 2);
        const int ls = (((int)b[4 + iqs / 8] >> (iqs & 4)) & 15) | (((scales_h >> (iqs / 2)) & 3) << 4);
        sumi *= ls - 32;
        const float d = k_f16_to_f32(strata_ace_ld_u16(b)) *
                        k_f16_to_f32(strata_ace_ld_u16(q8blk));
        return d * (float)sumi;
    }

    /* ---- 非 Q8_0 量化类型的 wave MMVQ 点积（对齐参考 native_mmvq.cu 逐字表达式）---- */

    /* K_BYTE_PERM：与 __byte_perm 同语义的可移植实现（参考 hip_compat/intrinsics.hpp：
     * 每个选择子 nibble 取模 7，0-3 取 x 的字节，4-7 取 y 的字节）。纯表达式宏，多端统一。
     * Q2_0 用它把 2-bit 码展开为带符号字节。 */
#define K_BYTE_PERM_NIB_(x, y, s, k) \
    ((((s) >> (4 * (k))) & 7u) < 4u \
        ? (((x) >> (8u * (((s) >> (4 * (k))) & 7u))) & 0xffu) \
        : (((y) >> (8u * ((((s) >> (4 * (k))) & 7u) - 4u))) & 0xffu))
#define K_BYTE_PERM(x, y, s) ((unsigned int)( \
        K_BYTE_PERM_NIB_(x, y, s, 0) | \
        (K_BYTE_PERM_NIB_(x, y, s, 1) << 8) | \
        (K_BYTE_PERM_NIB_(x, y, s, 2) << 16) | \
        (K_BYTE_PERM_NIB_(x, y, s, 3) << 24)))

    /* Q4_0（18B：d@0, qs@2；32 元素/块）：small_q8_dot(Q40Block)，iqs ∈ {0,2}。 */
    float strata_ace_dot_q40(const unsigned char* row, const unsigned char* xq, int kbx, int iqs) {
        const unsigned char* b = row + (size_t)kbx * 18;
        const unsigned char* q8 = xq + (size_t)kbx * 36;
        int sumi = 0;
        for (int i = 0; i < 2; ++i) {
            const int v = (int)strata_ace_ld_u32(b + 2 + 4 * (iqs + i));
            const int vi0 = (v >> 0) & 0x0f0f0f0f;
            const int vi1 = (v >> 4) & 0x0f0f0f0f;
            sumi = strata_ace_dp4a(vi0, (int)strata_ace_ld_u32(q8 + 4 + 4 * (iqs + i)), sumi);
            sumi = strata_ace_dp4a(vi1, (int)strata_ace_ld_u32(q8 + 4 + 4 * (iqs + i + 4)), sumi);
        }
        const float dsx = k_f16_to_f32(strata_ace_ld_u16(q8));
        const float dsy = k_f16_to_f32(strata_ace_ld_u16(q8 + 2));
        const float d = k_f16_to_f32(strata_ace_ld_u16(b));
        return d * (sumi * dsx - 4 * dsy);
    }

    /* Q5_0（22B：d@0, qh@2, qs@6）：small_q8_dot(Q50Block)，iqs ∈ {0,2}。 */
    float strata_ace_dot_q50(const unsigned char* row, const unsigned char* xq, int kbx, int iqs) {
        const unsigned char* b = row + (size_t)kbx * 22;
        const unsigned char* q8 = xq + (size_t)kbx * 36;
        const int vh_all = (int)strata_ace_ld_u32(b + 2);
        int sumi = 0;
        for (int i = 0; i < 2; ++i) {
            const int vl = (int)strata_ace_ld_u32(b + 6 + 4 * (iqs + i));
            const int vh = vh_all >> (4 * (iqs + i));
            int vi0 = (vl >> 0) & 0x0f0f0f0f;
            vi0 |= (vh << 4) & 0x00000010;
            vi0 |= (vh << 11) & 0x00001000;
            vi0 |= (vh << 18) & 0x00100000;
            vi0 |= (vh << 25) & 0x10000000;
            sumi = strata_ace_dp4a(vi0, (int)strata_ace_ld_u32(q8 + 4 + 4 * (iqs + i)), sumi);
            int vi1 = (vl >> 4) & 0x0f0f0f0f;
            vi1 |= (vh >> 12) & 0x00000010;
            vi1 |= (vh >> 5) & 0x00001000;
            vi1 |= (vh << 2) & 0x00100000;
            vi1 |= (vh << 9) & 0x10000000;
            sumi = strata_ace_dp4a(vi1, (int)strata_ace_ld_u32(q8 + 4 + 4 * (iqs + i + 4)), sumi);
        }
        const float dsx = k_f16_to_f32(strata_ace_ld_u16(q8));
        const float dsy = k_f16_to_f32(strata_ace_ld_u16(q8 + 2));
        const float d = k_f16_to_f32(strata_ace_ld_u16(b));
        return d * (sumi * dsx - 8 * dsy);
    }

    /* IQ4_NL（18B：d@0, qs@2）：small_q8_dot(IQ4NLBlock)；码本查表复用 iq4xs 的
     * 64-bit 表常量（v.x=低 nibble 字节 ↔ 激活字 iqs+i，v.y=高 nibble ↔ iqs+i+4）。 */
    float strata_ace_dot_iq4nl(const unsigned char* row, const unsigned char* xq, int kbx, int iqs) {
        const unsigned char* b = row + (size_t)kbx * 18;
        const unsigned char* q8 = xq + (size_t)kbx * 36;
        int sumi = 0;
        for (int i = 0; i < 2; ++i) {
            unsigned int lo, hi;
            strata_ace_iq4xs_pair(strata_ace_ld_u32(b + 2 + 4 * (iqs + i)), &lo, &hi);
            sumi = strata_ace_dp4a((int)lo, (int)strata_ace_ld_u32(q8 + 4 + 4 * (iqs + i)), sumi);
            sumi = strata_ace_dp4a((int)hi, (int)strata_ace_ld_u32(q8 + 4 + 4 * (iqs + i + 4)), sumi);
        }
        const float d = k_f16_to_f32(strata_ace_ld_u16(b)) * k_f16_to_f32(strata_ace_ld_u16(q8));
        return d * (float)sumi;
    }

    /* Q2_0（18B：d@0, qs@2；64 元素/块 = 2 个 Q8_1 块）：q2_q8_dot，iqs ∈ {0,1}。
     * 2-bit 码经 K_BYTE_PERM 展开为 (c-1) 带符号字节（gfx906 实证与 CPU 反量化逐元素一致）。 */
    float strata_ace_dot_q20(const unsigned char* row, const unsigned char* xq, int kbx, int iqs) {
        const unsigned char* b = row + (size_t)kbx * 18;
        const unsigned char* q8 = xq + (size_t)(kbx * 2 + iqs) * 36;
        int sumi = 0;
        for (int j = 0; j < 4; ++j) {
            int q = (int)strata_ace_ld_u16(b + 2 + 8 * iqs + 2 * j);
            if (q >= 0x8000) q -= 0x10000;   /* int16 符号扩展 */
            const int u = (int)strata_ace_ld_u32(q8 + 4 + 8 * j);
            const int v = (int)strata_ace_ld_u32(q8 + 4 + 8 * j + 4);
            const unsigned int qe = K_BYTE_PERM(0x020100ffu, 0x020100ffu, (unsigned int)q >> 0);
            const unsigned int qo = K_BYTE_PERM(0x020100ffu, 0x020100ffu, (unsigned int)q >> 2);
            const unsigned int qx = K_BYTE_PERM(qe, qo, 0x5140u);
            const unsigned int qy = K_BYTE_PERM(qe, qo, 0x7362u);
            sumi = strata_ace_dp4a(u, (int)qx, sumi);
            sumi = strata_ace_dp4a(v, (int)qy, sumi);
        }
        const float d2 = k_f16_to_f32(strata_ace_ld_u16(b));
        const float d8 = k_f16_to_f32(strata_ace_ld_u16(q8));
        return d2 * d8 * (float)sumi;
    }

    /* Q3_K（110B：hmask@0, qs@32, scales@96, d@108；256 元素/块）：q3_q8_dot，iqs ∈ 0..15。
     * vil/vih 字节域 [-4,3]，vsubss4 不触发饱和，与参考 __vsubss4 逐位一致。 */
    float strata_ace_dot_q3k(const unsigned char* row, const unsigned char* xq, int kbx, int iqs) {
        const unsigned char* b = row + (size_t)kbx * 110;
        const int bq8_offset = 4 * (iqs / 8);
        const int scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
        const int vl = (int)strata_ace_ld_u32(b + 32 + 4 * iqs);
        const int vh = ~((int)strata_ace_ld_u32(b + 4 * (iqs % 8))) >> bq8_offset;
        float sumf = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const int isc = scale_offset + 2 * i;
            const int sc_low = ((int)b[96 + isc % 8] >> (4 * (isc / 8))) & 0xf;
            const int sc_high = (((int)b[96 + 8 + isc % 4] >> (2 * (isc / 4))) & 3) << 4;
            const int sc = (sc_low | sc_high) - 32;
            const int vil = (vl >> (2 * i)) & 0x03030303;
            const int vih = ((vh >> i) << 2) & 0x04040404;
            const int vi = strata_ace_vsubss4(vil, vih);
            const unsigned char* q8blk = xq + (size_t)(kbx * 8 + bq8_offset + i) * 36;
            const int u = (int)strata_ace_ld_u32(q8blk + 4 + 4 * (iqs % 8));
            const float d8 = k_f16_to_f32(strata_ace_ld_u16(q8blk));
            sumf += d8 * (strata_ace_dp4a(vi, u, 0) * sc);
        }
        return k_f16_to_f32(strata_ace_ld_u16(b + 108)) * sumf;
    }
    /* ---- 9a（MoE decode 族）helper ---- */
    /* 精确 expf：gate_attn / gate_kernel / route / route_w64 / conv_residual 的原生
     * expf 语义（区别于 strata_ace_exp_fast 的 __expf 近似）。GPU 侧为 HIP 设备
     * expf，宿主侧为 math.h expf。原生构建无 fast-math，ACE 默认编译配置同样
     * 无 fast-math（fast_math=0），两侧逐位一致。 */
    float strata_ace_exp_acc(float x) {
        return expf(x);
    }
    /* hf_sat 等价（prefill/kernels.cu:85）：clamp ±65504 + NaN 直通 + RNE f32→f16。
     * q8_1_finite 的三目 clamp 对有限值与 inf 与 hf_sat 的 fminf/fmaxf 逐位等价，
     * NaN 在两者中都直通；k_f32_to_f16 为 RNE 软件转换（此前批次已逐位验证）。 */
    unsigned short strata_ace_hf_sat(float f) {
        return k_f32_to_f16(strata_ace_q8_1_finite(f));
    }
    /* float→uint 位reinterpret（strata_ace_u32_as_f32 的逆；route_key 用） */
    unsigned int strata_ace_f32_as_u32(float f) {
        union { unsigned int u; float f; } v;
        v.f = f;
        return v.u;
    }
    /* 保序 float→uint key 及逆变换（native_router.cu:215/220 逐位移植；
     * x==0 规范化把 -0 并入 +0，保证 key 比较中 -0.0 == +0.0） */
    unsigned int strata_ace_route_key(float x) {
        if (x == 0.0f) x = 0.0f;
        const unsigned int b = strata_ace_f32_as_u32(x);
        return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    }
    float strata_ace_route_unkey(unsigned int kk) {
        return strata_ace_u32_as_f32((kk & 0x80000000u) ? (kk ^ 0x80000000u) : ~kk);
    }
    /* 软件 RNE f32→f16 位转换与精确 f16→f32（f16_bits.hpp 逐位移植）：
     * fp32 inf/NaN 保留 NaN 载荷，有限溢出饱和到 inf；次正规 f16 精确还原。 */
    unsigned short strata_ace_f16_from_f32(float f) {
        union { unsigned int u; float f; } cvt;
        cvt.f = f;
        const unsigned int x = cvt.u;
        const unsigned int sign = (x >> 16) & 0x8000u;
        const unsigned int rawexp = (x >> 23) & 0xFFu;
        int exp = (int)rawexp - 127 + 15;
        unsigned int man = x & 0x7FFFFFu;
        if (rawexp == 0xFFu) return (unsigned short)(sign | 0x7C00u | (man ? 0x200u : 0u));
        if (exp >= 31) return (unsigned short)(sign | 0x7C00u);
        if (exp <= 0) {
            if (exp < -10) return (unsigned short)sign;
            man |= 0x800000u;
            const unsigned int sh = (unsigned int)(14 - exp);
            unsigned int h = (man >> sh) & 0x3FFu;
            const unsigned int rem = man & ((1u << sh) - 1u);
            if (rem > (1u << (sh - 1)) || (rem == (1u << (sh - 1)) && (h & 1u))) ++h;
            return (unsigned short)(sign | h);
        }
        unsigned short h = (unsigned short)(sign | ((unsigned int)exp << 10) | (man >> 13));
        const unsigned int rem = man & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
        return h;
    }
    float strata_ace_f32_from_f16(unsigned short bits) {
        const unsigned int sign = (unsigned int)(bits & 0x8000u) << 16;
        const unsigned int ex = (bits >> 10) & 0x1Fu;
        const unsigned int man = bits & 0x3FFu;
        unsigned int out = 0u;
        if (ex == 0) {
            if (man == 0) out = sign;
            else {
                unsigned int m = man;
                int s = 0;
                while ((m & 0x400u) == 0) { m <<= 1; ++s; }
                out = sign | ((unsigned int)(113 - s) << 23) | ((m & 0x3FFu) << 13);
            }
        } else if (ex == 31) {
            out = sign | 0x7F800000u | (man << 13);
        } else {
            out = sign | (((ex - 15 + 127) & 0xFFu) << 23) | (man << 13);
        }
        union { unsigned int u; float f; } cvt;
        cvt.u = out;
        return cvt.f;
    }
    /* 32-lane int XOR shuffle（route_kernel 的专家索引归约；浮版为 strata_ace_shfl_xor） */
    int strata_ace_shfl_xor_i(int v, int m) {
        return k_shuffle_xor_w(v, m, 32);
    }
    /* 64-lane XOR shuffle（route_topk_logits_w64 的 wave64 路径；HIP 下即
     * __shfl_xor(v, m, 64)。width 大于 wave 大小时 k_shuffle_xor_w 退化为恒等，
     * 该内核仅用于 wave64 生产路径，适配层负责设备校验）。 */
    float strata_ace_shfl_xor64(float v, int m) {
        return k_shuffle_xor_w(v, m, 64);
    }
    int strata_ace_shfl_xor64_i(int v, int m) {
        return k_shuffle_xor_w(v, m, 64);
    }
    unsigned int strata_ace_shfl_xor64_u(unsigned int v, int m) {
        return k_shuffle_xor_w(v, m, 64);
    }
    /* dflash2 gemm_rows_kernel<WARPS=4, R, UNR> 公共体。
     * s26ts::tsum<R> 与 R 路独立 XOR butterfly 逐位等价；R=1 由 lane 0 写，
     * R=4 由 lane=((r_out>>1)&1)*16+(r_out&1)*8 写（与 tsum_lane<4> 一致）。
     * gfx906 无 PDL，省略 pdl_wait/pdl_trigger。 */
    typedef struct { int x; int y; int z; int w; } strata_ace_i4_t;
    void strata_ace_df2_gemm_rows_body(strata_ace_df2segs_t segs,
                                       const signed char* xq, const float* xd,
                                       int n_in, int ncols, int R) {
        const int lane = LID & 31;
        const int warp = LID >> 5;
        const int SUBS = 8 / R;
        const int wi = BID_X * 4 + warp;
        const int row_g = (wi / SUBS) * 8;
        const int sub = wi % SUBS;
        strata_ace_df2seg_t sg = segs.s[0];
        if (segs.n > 1 && row_g >= segs.s[1].row0) sg = segs.s[1];
        if (segs.n > 2 && row_g >= segs.s[2].row0) sg = segs.s[2];
        const int row0 = row_g - sg.row0;
        const int nb = n_in / 32;
        const int steps = nb / 16;
        const strata_ace_i4_t* wq = (const strata_ace_i4_t*)(sg.q + (size_t)row0 * n_in)
                                     + lane + sub * R * 32;
        const unsigned short* wd = sg.d + (size_t)row0 * nb + (lane >> 1) + sub * R * 16;
        const strata_ace_i4_t* xv = (const strata_ace_i4_t*)xq + lane;
        float acc[4][8];
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;
        for (int st = 0; st < steps; ++st) {
            strata_ace_i4_t w[4];
            float dw[4];
            for (int r = 0; r < R; ++r) {
                const strata_ace_i4_t* wp = wq + (size_t)st * 256 + r * 32;
                w[r] = *wp;
                dw[r] = strata_ace_f32_from_f16(wd[(size_t)st * 128 + r * 16]);
            }
            float xs[8];
            for (int c = 0; c < 8; ++c)
                xs[c] = xd[(size_t)c * nb + st * 16 + (lane >> 1)];
            for (int c = 0; c < 8; ++c) {
                const strata_ace_i4_t* xp = xv + (size_t)c * (n_in / 16) + st * 32;
                const strata_ace_i4_t x = *xp;
                for (int r = 0; r < R; ++r) {
                    int isum = strata_ace_dp4a(w[r].x, x.x, 0);
                    isum = strata_ace_dp4a(w[r].y, x.y, isum);
                    isum = strata_ace_dp4a(w[r].z, x.z, isum);
                    isum = strata_ace_dp4a(w[r].w, x.w, isum);
                    acc[r][c] = k_fma(dw[r] * xs[c], (float)isum, acc[r][c]);
                }
            }
        }
        for (int c = 0; c < 8; ++c) {
            if (c >= ncols) break;
            if (R == 1) {
                const float sum = strata_ace_warp_sum_xor(acc[0][c]);
                if (lane == 0) sg.y[(size_t)c * sg.n_out + row0 + sub] = sum;
            } else {
                /* s26ts::tsum<4> 的 4 路在全部 lane 上无分支执行；shuffle 归约
                 * 不能在 lane 分支内做，否则发散导致 XOR butterfly 读错 partner。 */
                float sums[4];
                sums[0] = strata_ace_warp_sum_xor(acc[0][c]);
                sums[1] = strata_ace_warp_sum_xor(acc[1][c]);
                sums[2] = strata_ace_warp_sum_xor(acc[2][c]);
                sums[3] = strata_ace_warp_sum_xor(acc[3][c]);
                for (int r_out = 0; r_out < 4; ++r_out) {
                    const int write_lane = ((r_out >> 1) & 1) * 16 + (r_out & 1) * 8;
                    if (lane == write_lane)
                        sg.y[(size_t)c * sg.n_out + row0 + sub * R + r_out] = sums[r_out];
                }
            }
        }
    }
    /* dflash2 quant_block：每 32 元素一个 block，warp 内 amax=df2_wave_max(fabsf(v))，
     * d=amax/127，inv=amax>0?127/amax:0，q=__float2int_rn(v*inv) 写入 int8 平面布局。
     * df2_wave_max 为 5 步 fmaxf+fmaxf(x, XOR-shuffle) 与 strata_ace_warp_max_xor 逐位等价；
     * __float2int_rn 为 IEEE round-to-nearest-even，宿主侧以 nearbyintf 等价实现。 */
    void strata_ace_df2_quant_block(float v, int blk, int col, int K,
                                    signed char* xq, float* xd) {
        const int lane = LID & 31;
        const float amax = strata_ace_warp_max_xor(kabs(v));
        const float d = amax / 127.0f;
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
#if defined(__CUDACC__) || defined(__HIPCC__)
        const int q = __float2int_rn(v * inv);
#else
        const int q = (int)nearbyintf(v * inv);
#endif
        xq[(size_t) col * K + blk * 32 + lane] = (signed char) q;
        if (lane == 0) xd[(size_t) col * (K / 32) + blk] = d;
    }
