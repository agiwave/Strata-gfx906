    void strata_ace_dq_scale_min(int j, const unsigned char* q, int* pd, int* pm) {
        if (j < 4) {
            *pd = q[j] & 63;
            *pm = q[j + 4] & 63;
        } else {
            *pd = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
            *pm = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        }
    }
    /* ty=12 Q4_K: block 144B（dm@0, scales@4, qs@16） */
    void strata_ace_dq_q4_k(const unsigned char* vx, long long ibs, unsigned short* yy, int tid) {
        const unsigned char* b = vx + (size_t)ibs * 144;
        const int il = tid / 8;
        const int ir = tid % 8;
        const int is = 2 * il;
        const float dall = k_f16_to_f32(strata_ace_ld_u16(b));
        const float dmin = k_f16_to_f32(strata_ace_ld_u16(b + 2));
        const unsigned char* q = b + 16 + 32 * il + 4 * ir;
        int sc; int m;
        strata_ace_dq_scale_min(is + 0, b + 4, &sc, &m);
        const float d1 = dall * (float)sc;
        const float m1 = dmin * (float)m;
        strata_ace_dq_scale_min(is + 1, b + 4, &sc, &m);
        const float d2 = dall * (float)sc;
        const float m2 = dmin * (float)m;
        unsigned short* y = yy + 64 * il + 4 * ir;
        for (int l = 0; l < 4; ++l) {
            y[l + 0] = (unsigned short)k_f32_to_f16(d1 * (float)(q[l] & 0x0F) - m1);
            y[l + 32] = (unsigned short)k_f32_to_f16(d2 * (float)(q[l] >> 4) - m2);
        }
    }
    /* ty=13 Q5_K: block 176B（dm@0, scales@4, qh@16, qs@48） */
    void strata_ace_dq_q5_k(const unsigned char* vx, long long ibs, unsigned short* yy, int tid) {
        const unsigned char* b = vx + (size_t)ibs * 176;
        const float dall = k_f16_to_f32(strata_ace_ld_u16(b));
        const float dmin = k_f16_to_f32(strata_ace_ld_u16(b + 2));
        for (int tt = tid; tt < 64; tt += 32) {
            const int il = tt / 16;
            const int ir = tt % 16;
            const int is = 2 * il;
            unsigned short* y = yy + 64 * il + 2 * ir;
            const unsigned char* ql = b + 48 + 32 * il + 2 * ir;
            const unsigned char* qh = b + 16 + 2 * ir;
            int sc; int m;
            strata_ace_dq_scale_min(is + 0, b + 4, &sc, &m);
            const float d1 = dall * (float)sc;
            const float m1 = dmin * (float)m;
            strata_ace_dq_scale_min(is + 1, b + 4, &sc, &m);
            const float d2 = dall * (float)sc;
            const float m2 = dmin * (float)m;
            int hm = 1 << (2 * il);
            y[0] = (unsigned short)k_f32_to_f16(d1 * (float)((ql[0] & 0x0F) + ((qh[0] & hm) ? 16 : 0)) - m1);
            y[1] = (unsigned short)k_f32_to_f16(d1 * (float)((ql[1] & 0x0F) + ((qh[1] & hm) ? 16 : 0)) - m1);
            hm <<= 1;
            y[32] = (unsigned short)k_f32_to_f16(d2 * (float)((ql[0] >> 4) + ((qh[0] & hm) ? 16 : 0)) - m2);
            y[33] = (unsigned short)k_f32_to_f16(d2 * (float)((ql[1] >> 4) + ((qh[1] & hm) ? 16 : 0)) - m2);
        }
    }
    /* ty=14 Q6_K: block 210B（ql@0, qh@128, scales@192, d@208） */
    void strata_ace_dq_q6_k(const unsigned char* vx, long long ibs, unsigned short* yy, int tid) {
        const unsigned char* b = vx + (size_t)ibs * 210;
        const float d = k_f16_to_f32(strata_ace_ld_u16(b + 208));
        for (int tt = tid; tt < 64; tt += 32) {
            const int ip = tt / 32;
            const int il = tt - 32 * ip;
            const int is = 8 * ip + il / 16;
            unsigned short* y = yy + 128 * ip + il;
            const unsigned char* ql = b + 64 * ip + il;
            const unsigned char qh = b[128 + 32 * ip + il];
            const signed char* sc = (const signed char*)(b + 192 + is);
            y[0]  = (unsigned short)k_f32_to_f16(d * (float)sc[0] * (float)((int)((ql[0]  & 0x0F) | (((qh >> 0) & 3) << 4)) - 32));
            y[32] = (unsigned short)k_f32_to_f16(d * (float)sc[2] * (float)((int)((ql[32] & 0x0F) | (((qh >> 2) & 3) << 4)) - 32));
            y[64] = (unsigned short)k_f32_to_f16(d * (float)sc[4] * (float)((int)((ql[0]  >> 4) | (((qh >> 4) & 3) << 4)) - 32));
            y[96] = (unsigned short)k_f32_to_f16(d * (float)sc[6] * (float)((int)((ql[32] >> 4) | (((qh >> 6) & 3) << 4)) - 32));
        }
    }
    /* ty=23 IQ4_XS: block 136B（d@0, scales_h@2, scales_l@4, qs@8） */
    void strata_ace_dq_iq4_xs(const unsigned char* vx, long long ibs, unsigned short* yy, int tid) {
        const unsigned char* b = vx + (size_t)ibs * 136;
        const int il = tid / 8;
        const int ib = tid % 8;
        unsigned short* y = yy + 32 * ib + 4 * il;
        const unsigned char* q4 = b + 8 + 16 * ib + 4 * il;
        const unsigned int sh = (unsigned int)strata_ace_ld_u16(b + 2);
        const int sc = (int)(((b[4 + ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((sh >> (2 * ib)) & 3) << 4));
        const float d = k_f16_to_f32(strata_ace_ld_u16(b)) * (float)(sc - 32);
        for (int j = 0; j < 4; ++j) {
            y[j + 0] = (unsigned short)k_f32_to_f16(d * (float)strata_ace_iq4nl_val(q4[j] & 0x0F));
            y[j + 16] = (unsigned short)k_f32_to_f16(d * (float)strata_ace_iq4nl_val(q4[j] >> 4));
        }
    }
    /* ty=8 Q8_0：8 个 32 元块合并为 256 元组，块 34B（d@0 f16, qs@2 int8） */
    void strata_ace_dq_q8_0(const unsigned char* vx, long long ibs, unsigned short* yy, int tid) {
        const int blk = tid >> 2;
        const int off = (tid & 3) * 8;
        const unsigned char* b = vx + (size_t) ibs * 272 + (size_t) blk * 34;
        const float d = k_f16_to_f32(strata_ace_ld_u16(b));
        const signed char* q = (const signed char*)(b + 2 + off);
        unsigned short* y = yy + tid * 8;
        for (int j = 0; j < 8; ++j) y[j] = (unsigned short) k_f32_to_f16(d * (float) q[j]);
    }
    void strata_ace_dequant_f16(int ty, const unsigned char* vx, long long ibs, unsigned short* yy, int tid) {
        if (ty == 8) strata_ace_dq_q8_0(vx, ibs, yy, tid);
        else if (ty == 12) strata_ace_dq_q4_k(vx, ibs, yy, tid);
        else if (ty == 13) strata_ace_dq_q5_k(vx, ibs, yy, tid);
        else if (ty == 14) strata_ace_dq_q6_k(vx, ibs, yy, tid);
        else if (ty == 23) strata_ace_dq_iq4_xs(vx, ibs, yy, tid);
    }
    /* 9q：embed_rows_kernel 的 dq_dispatch<float> 路径（输出 fp32，不经 fp16 舍入）。
     * 与上面 half 版同一解码公式，仅去掉 k_f32_to_f16；float 乘减由 JIT 的 hipcc
     * 按原生相同收缩规则编译，逐位一致性由 embed_rows 逐位测试验证。 */
    void strata_ace_dq_f32_q4_k(const unsigned char* vx, long long ibs, float* yy, int tid) {
        const unsigned char* b = vx + (size_t)ibs * 144;
        const int il = tid / 8;
        const int ir = tid % 8;
        const int is = 2 * il;
        const float dall = k_f16_to_f32(strata_ace_ld_u16(b));
        const float dmin = k_f16_to_f32(strata_ace_ld_u16(b + 2));
        const unsigned char* q = b + 16 + 32 * il + 4 * ir;
        int sc; int m;
        strata_ace_dq_scale_min(is + 0, b + 4, &sc, &m);
        const float d1 = dall * (float)sc;
        const float m1 = dmin * (float)m;
        strata_ace_dq_scale_min(is + 1, b + 4, &sc, &m);
        const float d2 = dall * (float)sc;
        const float m2 = dmin * (float)m;
        float* y = yy + 64 * il + 4 * ir;
        for (int l = 0; l < 4; ++l) {
            y[l + 0] = d1 * (float)(q[l] & 0x0F) - m1;
            y[l + 32] = d2 * (float)(q[l] >> 4) - m2;
        }
    }
    void strata_ace_dq_f32_q5_k(const unsigned char* vx, long long ibs, float* yy, int tid) {
        const unsigned char* b = vx + (size_t)ibs * 176;
        const float dall = k_f16_to_f32(strata_ace_ld_u16(b));
        const float dmin = k_f16_to_f32(strata_ace_ld_u16(b + 2));
        for (int tt = tid; tt < 64; tt += 32) {
            const int il = tt / 16;
            const int ir = tt % 16;
            const int is = 2 * il;
            float* y = yy + 64 * il + 2 * ir;
            const unsigned char* ql = b + 48 + 32 * il + 2 * ir;
            const unsigned char* qh = b + 16 + 2 * ir;
            int sc; int m;
            strata_ace_dq_scale_min(is + 0, b + 4, &sc, &m);
            const float d1 = dall * (float)sc;
            const float m1 = dmin * (float)m;
            strata_ace_dq_scale_min(is + 1, b + 4, &sc, &m);
            const float d2 = dall * (float)sc;
            const float m2 = dmin * (float)m;
            int hm = 1 << (2 * il);
            y[0] = d1 * (float)((ql[0] & 0x0F) + ((qh[0] & hm) ? 16 : 0)) - m1;
            y[1] = d1 * (float)((ql[1] & 0x0F) + ((qh[1] & hm) ? 16 : 0)) - m1;
            hm <<= 1;
            y[32] = d2 * (float)((ql[0] >> 4) + ((qh[0] & hm) ? 16 : 0)) - m2;
            y[33] = d2 * (float)((ql[1] >> 4) + ((qh[1] & hm) ? 16 : 0)) - m2;
        }
    }
    void strata_ace_dq_f32_q6_k(const unsigned char* vx, long long ibs, float* yy, int tid) {
        const unsigned char* b = vx + (size_t)ibs * 210;
        const float d = k_f16_to_f32(strata_ace_ld_u16(b + 208));
        for (int tt = tid; tt < 64; tt += 32) {
            const int ip = tt / 32;
            const int il = tt - 32 * ip;
            const int is = 8 * ip + il / 16;
            float* y = yy + 128 * ip + il;
            const unsigned char* ql = b + 64 * ip + il;
            const unsigned char qh = b[128 + 32 * ip + il];
            const signed char* sc = (const signed char*)(b + 192 + is);
            y[0]  = d * (float)sc[0] * (float)((int)((ql[0]  & 0x0F) | (((qh >> 0) & 3) << 4)) - 32);
            y[32] = d * (float)sc[2] * (float)((int)((ql[32] & 0x0F) | (((qh >> 2) & 3) << 4)) - 32);
            y[64] = d * (float)sc[4] * (float)((int)((ql[0]  >> 4) | (((qh >> 4) & 3) << 4)) - 32);
            y[96] = d * (float)sc[6] * (float)((int)((ql[32] >> 4) | (((qh >> 6) & 3) << 4)) - 32);
        }
    }
    void strata_ace_dq_f32_iq4_xs(const unsigned char* vx, long long ibs, float* yy, int tid) {
        const unsigned char* b = vx + (size_t)ibs * 136;
        const int il = tid / 8;
        const int ib = tid % 8;
        float* y = yy + 32 * ib + 4 * il;
        const unsigned char* q4 = b + 8 + 16 * ib + 4 * il;
        const unsigned int sh = (unsigned int)strata_ace_ld_u16(b + 2);
        const int sc = (int)(((b[4 + ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((sh >> (2 * ib)) & 3) << 4));
        const float d = k_f16_to_f32(strata_ace_ld_u16(b)) * (float)(sc - 32);
        for (int j = 0; j < 4; ++j) {
            y[j + 0] = d * (float)strata_ace_iq4nl_val(q4[j] & 0x0F);
            y[j + 16] = d * (float)strata_ace_iq4nl_val(q4[j] >> 4);
        }
    }
    void strata_ace_embed_f32(int ty, const unsigned char* vx, long long ibs, float* yy, int tid) {
        if (ty == 12) strata_ace_dq_f32_q4_k(vx, ibs, yy, tid);
        else if (ty == 13) strata_ace_dq_f32_q5_k(vx, ibs, yy, tid);
        else if (ty == 14) strata_ace_dq_f32_q6_k(vx, ibs, yy, tid);
        else if (ty == 23) strata_ace_dq_f32_iq4_xs(vx, ibs, yy, tid);
    }
