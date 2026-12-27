/* 由混合 ACE_KERNEL 编译单元按模块拆分：模块私有 ACE 内核与 getter。 */
#include "ace.h"
#include <math.h>
extern "C" int strata_ace_prefill_f16_active(void);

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

/* PLE 设备表（IQ4_NL，90B/行）：按行索引从设备常驻表拷贝原始行；越界行写入
 * scale=0、code=8 的零值块，反量化得到 +0.0f，与宿主 gather_raw_iq4nl 的语义一致。 */
ACE_KERNEL(ace_ple_gather_iq4nl_raw,
    void ace_ple_gather_iq4nl_raw(const unsigned char* table, const unsigned int* rows,
                                  long long n_rows, unsigned long long table_rows,
                                  int row_bytes, unsigned char* out) {
        const long long total = n_rows * (long long) row_bytes;
        const long long idx = (long long) BID_X * BSIZE_X + LID_X;
        if (idx >= total) return;
        const long long row = idx / (long long) row_bytes;
        const int off = (int) (idx - row * (long long) row_bytes);
        const unsigned int r = rows[row];
        if ((unsigned long long) r >= table_rows) {
            const int p = off % 18;
            out[idx] = p < 2 ? (unsigned char) 0 : (unsigned char) 0x88;
        } else {
            const unsigned long long at =
                (unsigned long long) r * (unsigned long long) row_bytes + (unsigned long long) off;
            out[idx] = table[at];
        }
    }
)

/* IQ4_NL 原始行反量化为 float（与宿主 iq4nl_dequant_row 逐位一致）：每个值一个线程。 */
ACE_KERNEL(ace_ple_iq4nl_dequant,
    void ace_ple_iq4nl_dequant(const unsigned char* raw, long long n_values, float* out) {
        const long long i = (long long) BID_X * BSIZE_X + LID_X;
        if (i >= n_values) return;
        const long long row = i / 160;
        const int col = (int) (i - row * 160);
        const int blk = col / 32;
        const int j = col - blk * 32;
        const unsigned char* b = raw + row * 90 + (long long) blk * 18;
        const float d = k_f16_to_f32((unsigned short) ((unsigned int) b[0] | ((unsigned int) b[1] << 8)));
        const int q = (int) b[2 + (j & 15)];
        const int code = j < 16 ? (q & 0x0F) : (q >> 4);
        out[i] = d * (float) strata_ace_iq4nl_val(code);
    }
)

ace_kernel_t strata_ace_get_ple_conv_residual(void) { return _ace_get_ace_ple_conv_residual(); }

ace_kernel_t strata_ace_get_ple_gate(void) { return _ace_get_ace_ple_gate(); }

ace_kernel_t strata_ace_get_ple_rms_rep(void) { return _ace_get_ace_ple_rms_rep(); }

ace_kernel_t strata_ace_get_ple_postops_fused(void) { return _ace_get_ace_ple_postops_fused(); }

ace_kernel_t strata_ace_get_ple_gather_iq4nl_raw(void) { return _ace_get_ace_ple_gather_iq4nl_raw(); }

ace_kernel_t strata_ace_get_ple_iq4nl_dequant(void) { return _ace_get_ace_ple_iq4nl_dequant(); }

