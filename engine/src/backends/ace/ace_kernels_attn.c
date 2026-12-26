/* src/backends/ace/ace_kernels_attn.c - Strata 推理算子的 ACE_KERNEL 移植（按功能域拆分）。
 * 本文件只含 ACE_KERNEL 与 getter，公共设备库统一由 ace_kernels.c 注入，
 * 保证跨翻译单元的 helper 注册顺序与单一文件实现完全一致。 */
#include "ace.h"
#include <math.h>

ACE_KERNEL(ace_kv_append_q8,
    typedef struct {
        signed char* k_q;
        signed char* v_q;
        unsigned short* k_scale;
        unsigned short* v_scale;
        const int* table;
        const int* step;
        const float* kcur;
        const float* vcur;
        int kv_heads;
        int head_dim;
        int page_size;
        const void* host[8];
        int step_stride;
        int cur_stride;
    } strata_ace_kv_append_q8_t;
    void ace_kv_append_q8(strata_ace_kv_append_q8_t a) {
        ACE_SHARED(float, warp_max, 2);
        const int j = BID_Z >> 1;
        const int* step = a.step + (size_t)j * a.step_stride;
        const float* kcur = a.kcur + (size_t)j * a.cur_stride;
        const float* vcur = a.vcur + (size_t)j * a.cur_stride;
        const long long pos = (long long)step[0];
        const int h = BID_X;
        const int g = BID_Y;
        const int t = LID_X;
        const int is_v = (BID_Z & 1) != 0;
        const int groups = a.head_dim / 64;
        const float x = (is_v ? vcur : kcur)[(size_t)h * a.head_dim + (size_t)g * 64 + t];
        float amax_w = fabsf(x);
        for (int o = 16; o > 0; o >>= 1) amax_w = fmaxf(amax_w, k_shuffle_xor_w(amax_w, o, 32));
        if ((t & 31) == 0) warp_max[t >> 5] = amax_w;
        BARRIER();
        const float amax = fmaxf(warp_max[0], warp_max[1]);
        const unsigned short sbits = strata_ace_f16_from_f32(amax / 127.0f);
        const float sf = strata_ace_f32_from_f16(sbits);
        int q = 0;
        if (sf > 0.0f) {
            q = (int)rintf(x / sf);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
        }
        const long long page = (long long)a.table[pos / a.page_size];
        if (page >= 0) {
            const long long row = (page * a.kv_heads + h) * a.page_size + (pos % a.page_size);
            (is_v ? a.v_q : a.k_q)[(size_t)row * a.head_dim + (size_t)g * 64 + t] = (signed char)q;
            if (t == 0) (is_v ? a.v_scale : a.k_scale)[(size_t)row * groups + g] = sbits;
        }
        signed char* hk_q = (signed char*)a.host[2];
        if (hk_q != 0) {
            const long long row = ((pos / a.page_size) * a.kv_heads + h) * a.page_size + (pos % a.page_size);
            (is_v ? (signed char*)a.host[3] : hk_q)[(size_t)row * a.head_dim + (size_t)g * 64 + t] = (signed char)q;
            if (t == 0)
                (is_v ? (unsigned short*)a.host[5] : (unsigned short*)a.host[4])[(size_t)row * groups + g] = sbits;
        }
    }
)

/* kv_gather_q8_kernel（kv_q8.cu:198）：--kv int8 的 attention gather 反量化。
 * 一线程 4 个连续元素，读 ids[id] 对应的 KV cell 与 64 值组的 fp16 scale，
 * (float)code * scale → 软件 RNE f16 写入 k_scratch / v_scratch。
 * grid=(ceil(total/256),1,1), block=256, shared_mem=0；fp8 分支由 filter 排除。 */
ACE_KERNEL(ace_kv_gather_q8,
    void ace_kv_gather_q8(const signed char* k_q, const signed char* v_q,
                          const unsigned short* k_scale, const unsigned short* v_scale,
                          const int* table, const int* ids, const int* step,
                          int kv_heads, int head_dim, int page_size,
                          unsigned short* k_scratch, unsigned short* v_scratch) {
        const long long n_ids = (long long)step[3];  /* kStepWidth */
        const int per = head_dim / 4;
        const long long total = n_ids * kv_heads * (long long)per;
        const long long i = (long long)BID_X * 256 + LID_X;
        if (i >= total) return;
        const long long id = i / (kv_heads * (long long)per);
        const int rem = (int)(i % (kv_heads * (long long)per));
        const int h = rem / per;
        const int q4 = rem - h * per;
        const int cell = ids[id];
        const long long page = (long long)table[cell / page_size];
        const long long row = (page * kv_heads + h) * page_size + (cell % page_size);
        const int d = q4 * 4;
        const int groups = head_dim / 64;
        const float ks = strata_ace_f32_from_f16(k_scale[(size_t)row * groups + d / 64]);
        const float vs = strata_ace_f32_from_f16(v_scale[(size_t)row * groups + d / 64]);
        const signed char* kc = k_q + (size_t)row * head_dim + d;
        const signed char* vc = v_q + (size_t)row * head_dim + d;
        const long long dst = (id * kv_heads + h) * (long long)per + q4;
        unsigned short* ko = k_scratch + dst * 4;
        unsigned short* vo = v_scratch + dst * 4;
        ko[0] = strata_ace_f16_from_f32((float)kc[0] * ks);
        ko[1] = strata_ace_f16_from_f32((float)kc[1] * ks);
        ko[2] = strata_ace_f16_from_f32((float)kc[2] * ks);
        ko[3] = strata_ace_f16_from_f32((float)kc[3] * ks);
        vo[0] = strata_ace_f16_from_f32((float)vc[0] * vs);
        vo[1] = strata_ace_f16_from_f32((float)vc[1] * vs);
        vo[2] = strata_ace_f16_from_f32((float)vc[2] * vs);
        vo[3] = strata_ace_f16_from_f32((float)vc[3] * vs);
    }
)

/* indexer_key_append_kernel（qsa.cu:187）：QSA 索引器键追加 + 块完成时的 pooling/RoPE。
 * 每块 128 线程（idx_dim=128）、grid=(1,1,1)、shared=idx_dim*8B；
 * 位置从 pos_dev 设备读取（图捕获安全），pos==0 写 dead/pooled[0] 备用键，
 * slot==r-1 时以 double 精度求块均值与 inv-rms，写出 pooled[b]、备用行 pooled[b+1]，
 * 并对完成行做 NEOX RoPE 旋转。filter 限定生产几何 idx_dim=128、r=4、n_rot=64。 */
ACE_KERNEL(ace_indexer_key_append,
    void ace_indexer_key_append(const float* raw, const int* pos_dev, int pos_base,
                                const float* w_k_norm, float eps, float* tail, float* dead,
                                float* pooled, int* block_pos, int idx_dim, int r, int n_rot,
                                const float* cos_tab, const float* sin_tab, const int* mtab) {
        ACE_SHARED(double, s_mean, 128);
        const int d = LID_X;
        const int pos = pos_dev[0];
        const int slot = pos % r;
        if (slot < r - 1) tail[(size_t)slot * idx_dim + d] = raw[d];
        if (pos == 0) {
            double p = (double)raw[d];
            double ss = 0.0;
            for (int i = 0; i < idx_dim; ++i) {
                const double v = (double)raw[i];
                ss += v * v;
            }
            const double inv = 1.0 / sqrt(ss / (double)idx_dim + (double)eps);
            float y = (float)(p * inv * (double)w_k_norm[d]);
            if (d < n_rot) y *= cos_tab[d % (n_rot / 2)];
            dead[d] = y;
            pooled[d] = y;
        }
        if (slot != r - 1) return;
        BARRIER();
        double m = 0.0;
        for (int j = 0; j < r - 1; ++j) m += (double)tail[(size_t)j * idx_dim + d];
        m += (double)raw[d];
        m = m / (double)r;
        s_mean[d] = m;
        BARRIER();
        double ss = 0.0;
        for (int i = 0; i < idx_dim; ++i) ss += s_mean[i] * s_mean[i];
        const double inv = 1.0 / sqrt(ss / (double)idx_dim + (double)eps);
        const int b = pos / r;
        pooled[(size_t)b * idx_dim + d] = (float)(m * inv * (double)w_k_norm[d]);
        pooled[(size_t)(b + 1) * idx_dim + d] = dead[d];
        if (d == 0) *block_pos = pos_base + b * r;
        BARRIER();
        const int half = n_rot / 2;
        if (d < half) {
            float* row = pooled + (size_t)b * idx_dim;
            const int rp = pos_base + b * r;
            const int mp = mtab ? mtab[(size_t)rp * 3 + (d % 3)] : rp;
            const size_t toff = (size_t)mp * half;
            const float a = row[d];
            const float bb = row[half + d];
            const float c = cos_tab[toff + d];
            const float s = sin_tab[toff + d];
            row[d] = a * c - bb * s;
            row[half + d] = a * s + bb * c;
        }
    }
)

/* dflash2 gemm_rows_kernel<4,1,8> / <4,4,4>：按值 Df2Segs 直通 ABI，块 128 */
ACE_KERNEL(ace_df2_gemm_rows_r1,
    void ace_df2_gemm_rows_r1(strata_ace_df2segs_t segs, const signed char* xq,
                              const float* xd, int n_in, int ncols) {
        strata_ace_df2_gemm_rows_body(segs, xq, xd, n_in, ncols, 1);
    }
)
ACE_KERNEL(ace_df2_gemm_rows_r4,
    void ace_df2_gemm_rows_r4(strata_ace_df2segs_t segs, const signed char* xq,
                              const float* xd, int n_in, int ncols) {
        strata_ace_df2_gemm_rows_body(segs, xq, xd, n_in, ncols, 4);
    }
)

/* dflash2 conv_quant_kernel：conv（无残差）后直接 planar 量化，块 256（8 warp，每 warp 一 32-block） */
ACE_KERNEL(ace_conv_quant,
    void ace_conv_quant(const float* x, const float* dyn, int dyn_stride,
                        const float* base, int H, int group,
                        signed char* xq, float* xd, int block_len) {
        const int blk = BID_X * 8 + (LID >> 5);
        const int b = BID_Y;
        const int lane = LID & 31;
        if (blk * 32 >= H) return;
        const int local_b = (block_len > 0) ? (b % block_len) : b;
        const int c = blk * 32 + lane;
        const int groups = H / group;
        const float b0 = base[c];
        const float b1 = (local_b > 0) ? base[H + c] : 0.0f;
        float acc = (b0 + dyn[(size_t) b * dyn_stride + c / group]) * x[(size_t) b * H + c];
        if (local_b > 0) {
            const float k1 = b1 + dyn[(size_t) b * dyn_stride + groups + c / group];
            acc = k_fma(k1, x[(size_t) (b - 1) * H + c], acc);
        }
        strata_ace_df2_quant_block(acc, blk, b, H, xq, xd);
    }
)

/* dflash2 conv_rms_quant_kernel：h += conv(x)，再对 h 做 RMS norm -> xn（可选）与 planar 量化，
 * 块 1024（32 warp，连续 warp id = warp + j*32，j=0..6，DF2_CONV_TILES=7）。 */
ACE_KERNEL(ace_conv_rms_quant,
    void ace_conv_rms_quant(const float* x, const float* dyn, int dyn_stride,
                            const float* base, float* h, const float* gamma,
                            float* xn, int H, int group, float eps,
                            signed char* xq, float* xd, int block_len) {
        const int b = BID_X;
        const int warp = LID >> 5;
        const int lane = LID & 31;
        const int local_b = (block_len > 0) ? (b % block_len) : b;
        const int groups = H / group;
        const int nb = H / 32;
        ACE_SHARED(float, red, 32);
        float v[7];
        float ss = 0.0f;
        for (int j = 0; j < 7; ++j) {
            const int blk = warp + j * 32;
            v[j] = 0.0f;
            if (blk < nb) {
                const int c = blk * 32 + lane;
                float acc = 0.0f;
                for (int o = 0; o < 2; ++o) {
                    if (local_b - o < 0) continue;
                    const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
                    acc = k_fma(k, x[(size_t) (b - o) * H + c], acc);
                }
                v[j] = h[(size_t) b * H + c] + acc;
                h[(size_t) b * H + c] = v[j];
                ss += v[j] * v[j];
            }
        }
        ss = strata_ace_warp_sum_xor(ss);
        if (lane == 0) red[warp] = ss;
        BARRIER();
        float tot = 0.0f;
        for (int w = 0; w < 32; ++w) tot += red[w];
        const float scale = krsqrt(tot / (float) H + eps);
        for (int j = 0; j < 7; ++j) {
            const int blk = warp + j * 32;
            if (blk < nb) {
                const int c = blk * 32 + lane;
                const float y = v[j] * scale * gamma[c];
                if (xn) xn[(size_t) b * H + c] = y;
                strata_ace_df2_quant_block(y, blk, b, H, xq, xd);
            }
        }
    }
)

/* ============================================================================
 * 9g：dflash2 q8_tile / swiglu_quant / quant_rows / rms_quant（DF2 平面量化族）
 * ========================================================================== */
ACE_KERNEL(ace_q8_tile,
    void ace_q8_tile(const unsigned char* blocks, signed char* qs, unsigned short* dpl,
                     int n_in, long long count) {
        const long long b = (long long)BID_X * BSIZE_X + LID_X;
        if (b >= count) return;
        const int nb = n_in / 32;
        const long long row = b / nb;
        const int blk = (int)(b % nb);
        const long long g = row / 8;
        const int r = (int)(row % 8);
        const int st = blk / 16;
        const int bi = blk % 16;
        const unsigned char* src = blocks + b * 34;
        const unsigned short dh = (unsigned short)src[0] | ((unsigned short)src[1] << 8);
        dpl[(g * 8 * nb) + (long long)st * 128 + r * 16 + bi] = dh;
        signed char* o = qs + g * 8 * n_in + (long long)st * 4096 + r * 512 + bi * 32;
        for (int i = 0; i < 32; ++i) o[i] = (signed char)src[2 + i];
    }
)

ACE_KERNEL(ace_df2_swiglu_quant,
    void ace_df2_swiglu_quant(const float* gate, const float* up, int I,
                              signed char* xq, float* xd) {
        const int blk = BID_X * 8 + (LID_X >> 5);
        const int b = BID_Y;
        const int lane = LID_X & 31;
        if (blk * 32 >= I) return;
        const long long i = (long long)b * I + blk * 32 + lane;
        const float g = gate[i];
        const float v = g / (1.0f + strata_ace_exp_fast(-g)) * up[i];
        strata_ace_df2_quant_block(v, blk, b, I, xq, xd);
    }
)

ACE_KERNEL(ace_df2_quant_rows,
    void ace_df2_quant_rows(const float* x, int K, signed char* xq, float* xd) {
        const int blk = BID_X * 8 + (LID_X >> 5);
        const int col = BID_Y;
        const int lane = LID_X & 31;
        if (blk * 32 >= K) return;
        const float v = x[(long long)col * K + blk * 32 + lane];
        strata_ace_df2_quant_block(v, blk, col, K, xq, xd);
    }
)

ACE_KERNEL(ace_df2_rms_quant,
    void ace_df2_rms_quant(const float* h, const float* gamma, float* xn,
                           int N, float eps, signed char* xq, float* xd) {
        ACE_SHARED(float, red, 8);
        const int col = BID_X;
        const int tid = LID_X;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        float ss = 0.0f;
        for (int i = tid; i < N; i += 256) {
            const float v = h[(long long)col * N + i];
            ss += v * v;
        }
        ss = strata_ace_warp_sum_xor(ss);
        if (lane == 0) red[warp] = ss;
        BARRIER();
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += red[w];
        const float scale = krsqrt(tot / (float)N + eps);
        for (int blk = warp; blk * 32 < N; blk += 8) {
            const int i = blk * 32 + lane;
            const float v = h[(long long)col * N + i] * scale * gamma[i];
            if (xn) xn[(long long)col * N + i] = v;
            strata_ace_df2_quant_block(v, blk, col, N, xq, xd);
        }
    }
)

/* ============================================================================
 * 9h：dflash2 KV/attention 主链（norm_rope_qk / kv_ring / attn_part / attn_merge<false>）
 *
 * norm_rope_qk_kernel: block 128 (HD)，grid (rows, q_heads+k_heads)；RMSNorm(32-lane
 *   XOR 归约) + rope 表旋转。kv_ring_kernel: 同上 K norm+rope 写入环形槽，V 直写。
 * attn_part_kernel: grid (groups*nsplit, 17)、block 128，每 chunk 128 keys、内部 32-key
 *   tile；S=QK^T 4x4 寄存器块、online softmax（4-lane 组）、O+=PV 4x8，写 part 的 130-float
 *   行 [m, l, O128]。attn_merge_kernel<false>: block 128，按 chunk 合并 part、归一化并
 *   quant_block 写 q8/q8_1 平面。仅 variant==0（默认）路径。
 * ========================================================================== */
ACE_KERNEL(ace_norm_rope_qk,
    void ace_norm_rope_qk(const float* q_, const float* k_, const float* gq, const float* gk,
                          const float* table, float* qo, float* ko, int q_heads, int k_heads, float eps) {
        ACE_SHARED(float, red, 4);
        ACE_SHARED(float, y, 128);
        const int r = BID_X;
        const int hh = BID_Y;
        const int d = LID_X;
        const int isq = hh < q_heads;
        const int h = isq ? hh : hh - q_heads;
        const int heads = isq ? q_heads : k_heads;
        const float* in = isq ? q_ : k_;
        const float* gamma = isq ? gq : gk;
        float* out = isq ? qo : ko;
        const float gval = gamma[d];
        const long long idx = ((long long)r * heads + h) * 128 + d;
        const float x = in[idx];
        float ss = x * x;
        ss = strata_ace_warp_sum_xor(ss);
        if ((d & 31) == 0) red[d >> 5] = ss;
        BARRIER();
        const float v = x * krsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + eps) * gval;
        y[d] = v;
        BARRIER();
        const int i = d & 63;
        const float c = table[(r * 2 + 0) * 64 + i];
        const float sn = table[(r * 2 + 1) * 64 + i];
        out[idx] = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
    }
)

ACE_KERNEL(ace_kv_ring,
    void ace_kv_ring(const float* kin_, const float* vin_, const float* gk, const int* pos_,
                     const float* table_, float* kring_, float* vring_, int slots, int heads, float eps,
                     long long* tag_, const int* epoch_ptr_) {
        ACE_SHARED(float, red, 4);
        ACE_SHARED(float, y, 128);
        const int r = BID_X;
        const int h = BID_Y;
        const int d = LID_X;
        const float gval = gk[d];
        const long long base = ((long long)r * heads + h) * 128 + d;
        const float x = kin_[base];
        float ss = x * x;
        ss = strata_ace_warp_sum_xor(ss);
        if ((d & 31) == 0) red[d >> 5] = ss;
        BARRIER();
        const float v = x * krsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + eps) * gval;
        y[d] = v;
        BARRIER();
        const int i = d & 63;
        const float c = table_[(r * 2 + 0) * 64 + i];
        const float sn = table_[(r * 2 + 1) * 64 + i];
        const int slot = pos_[r] % slots;
        const long long at = ((long long)h * slots + slot) * 128 + d;
        kring_[at] = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
        vring_[at] = vin_[base];
        if (tag_ != nullptr && h == 0 && d == 0)
            tag_[slot] = ((long long)*epoch_ptr_ << 32) | (long long)pos_[r];
    }
)

ACE_KERNEL(ace_attn_merge,
    void ace_attn_merge(const float* part, const int* anchor_pos, int window,
                        signed char* xq, float* xd, int block_rows) {
        const int a = BID_X;
        const int per_group = block_rows * 4;
        const int qgroup = a / per_group;
        const int qi_g = a % per_group;
        const int row = qi_g >> 2;
        const int g = qi_g & 3;
        const int d = LID_X;
        const int nsplit = block_rows >> 3;
        const int pidx = (qgroup * nsplit + (row >> 3)) * 32 + ((row & 7) * 4 + g);
        const int s = *anchor_pos;
        const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
        const int nkeys = (s - lo) + block_rows;
        int nchunks = (nkeys + 127) / 128;
        if (nchunks > 17) nchunks = 17;
        float M = -__builtin_inff();
        for (int c = 0; c < nchunks; ++c) {
            const float mc = part[((long long)c * GRID_X + pidx) * 130];
            M = kmax(M, mc);
        }
        float L = 0.0f;
        float o = 0.0f;
        for (int c = 0; c < nchunks; ++c) {
            const float* p = part + ((long long)c * GRID_X + pidx) * 130;
            const float mc = p[0];
            const float w = (mc == -__builtin_inff()) ? 0.0f : strata_ace_exp_fast(mc - M);
            L = k_fma(p[1], w, L);
            o = k_fma(p[2 + d], w, o);
        }
        const int q_heads = GRID_X / block_rows;
        strata_ace_df2_quant_block(L > 0.0f ? o / L : 0.0f,
                                   (qgroup * 4 + g) * 4 + (d >> 5), row, q_heads * 128, xq, xd);
    }
)

ace_kernel_t strata_ace_get_q8_tile(void) { return _ace_get_ace_q8_tile(); }
ace_kernel_t strata_ace_get_df2_swiglu_quant(void) { return _ace_get_ace_df2_swiglu_quant(); }
ace_kernel_t strata_ace_get_df2_quant_rows(void) { return _ace_get_ace_df2_quant_rows(); }
ace_kernel_t strata_ace_get_df2_rms_quant(void) { return _ace_get_ace_df2_rms_quant(); }
ace_kernel_t strata_ace_get_df2_gemm_rows_r1(void) { return _ace_get_ace_df2_gemm_rows_r1(); }
ace_kernel_t strata_ace_get_df2_gemm_rows_r4(void) { return _ace_get_ace_df2_gemm_rows_r4(); }
ace_kernel_t strata_ace_get_conv_quant(void) { return _ace_get_ace_conv_quant(); }
ace_kernel_t strata_ace_get_conv_rms_quant(void) { return _ace_get_ace_conv_rms_quant(); }
ace_kernel_t strata_ace_get_kv_append_q8(void) { return _ace_get_ace_kv_append_q8(); }
ace_kernel_t strata_ace_get_kv_gather_q8(void) { return _ace_get_ace_kv_gather_q8(); }
ace_kernel_t strata_ace_get_indexer_key_append(void) { return _ace_get_ace_indexer_key_append(); }
/* ==========================================================================
 * 9j：mapped 拷贝 / rope 表 / dflash2 行工具 / logits 非有限 / iota / PLE 批
 *
 * 以下内核逐位复刻原生实现（纯搬运、整数索引或固定几何常量）：
 *   - copy_from_mapped / copy_i32_from_mapped：宿主映射内存到设备拷贝（float4/int32）；
 *   - rope_inv / rope_table_inv：dflash2 逆频率与旋转表（HD=128，64 线程/行）；
 *   - tap_rows / copy_rows_strided / copy_indexed / gather_rows<uint4>：行拷贝/汇聚；
 *   - wait_flag_ge：自旋等待旗标（仅 1 线程）；
 *   - logits_nonfinite：按 16 块检查每行 logits 指数全 1（NaN/Inf）；
 *   - iota：下标填充；
 *   - broadcast_streams / broadcast_batch / history_batch：PLE 批流广播与历史行更新
 *     （broadcast_batch / history_batch 烘入 q4_lite 几何 N=2048, H=4, D=8192, HISTORY=9，
 *     网关 filter 校验宿主 kCompiledGeometry 一致）。
 * ========================================================================== */
ACE_KERNEL(ace_copy_from_mapped,
    void ace_copy_from_mapped(float* dst, const volatile float* src, long long n4) {
        float* d = (float*)dst;
        const volatile float* s = (const volatile float*)src;
        for (long long i = (long long)BID_X * BSIZE_X + LID_X; i < n4;
             i += (long long)GRID_X * BSIZE_X) {
            const long long o = i * 4;
            const float v0 = s[o];
            const float v1 = s[o + 1];
            const float v2 = s[o + 2];
            const float v3 = s[o + 3];
            d[o] = v0; d[o + 1] = v1; d[o + 2] = v2; d[o + 3] = v3;
        }
    }
)

ACE_KERNEL(ace_copy_i32_from_mapped,
    void ace_copy_i32_from_mapped(int* dst, const volatile int* src, long long n) {
        int* d = (int*)dst;
        const volatile int* s = (const volatile int*)src;
        for (long long i = (long long)BID_X * BSIZE_X + LID_X; i < n;
             i += (long long)GRID_X * BSIZE_X)
            d[i] = s[i];
    }
)

ACE_KERNEL(ace_rope_inv,
    void ace_rope_inv(float theta, double* inv) {
        const int i = LID_X;
        inv[i] = pow((double)theta, -(double)(2 * i) / 128.0);
    }
)

ACE_KERNEL(ace_rope_table_inv,
    void ace_rope_table_inv(const int* pos, int rows, const double* inv_tab, float* table) {
        const int r = BID_X;
        const int i = LID_X;
        if (r >= rows) return;
        const double inv = inv_tab[i];
        double ang = (double)pos[r] * inv;
        const double two_pi = 6.283185307179586476925286766559;
        ang -= two_pi * rint(ang / two_pi);
        const float s = sinf((float)ang);
        const float c = cosf((float)ang);
        table[(r * 2 + 0) * 64 + i] = c;
        table[(r * 2 + 1) * 64 + i] = s;
    }
)

ACE_KERNEL(ace_tap_rows,
    void ace_tap_rows(const float* R, float* out, long long out_stride, long long n, int hc) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        const int r = BID_Y;
        if (i >= n) return;
        float s = 0.0f;
        for (int c = 0; c < hc; ++c) s += R[((unsigned long long)r * (unsigned long long)hc + (unsigned long long)c) * (unsigned long long)n + (unsigned long long)i];
        out[(unsigned long long)r * (unsigned long long)out_stride + (unsigned long long)i] = s / (float)hc;
    }
)

ACE_KERNEL(ace_copy_rows_strided,
    void ace_copy_rows_strided(float* dst, const float* src, long long rows, int w4, int src_w4) {
        float* d = (float*)dst;
        const float* s = (const float*)src;
        const long long total = rows * (long long)w4;
        for (long long i = (long long)BID_X * BSIZE_X + LID_X; i < total;
             i += (long long)GRID_X * BSIZE_X) {
            const long long r = i / (long long)w4;
            const long long c = i - r * (long long)w4;
            const long long so = (r * (long long)src_w4 + c) * 4;
            const long long doff = i * 4;
            d[doff] = s[so]; d[doff + 1] = s[so + 1];
            d[doff + 2] = s[so + 2]; d[doff + 3] = s[so + 3];
        }
    }
)

ACE_KERNEL(ace_copy_indexed,
    void ace_copy_indexed(float* dst, const float* src, long long stride, const int* index, long long n) {
        const int idx = *index;
        if (idx < 0) return;
        for (long long i = (long long)BID_X * BSIZE_X + LID_X; i < n;
             i += (long long)GRID_X * BSIZE_X)
            dst[i] = src[(unsigned long long)idx * (unsigned long long)stride + (unsigned long long)i];
    }
)

ACE_KERNEL(ace_gather_rows_u4,
    void ace_gather_rows_u4(const unsigned int* src, long long row_e, const int* ids,
                            long long n, unsigned int* dst) {
        const long long total = n * row_e;
        for (long long i = (long long)BID_X * BSIZE_X + LID_X; i < total;
             i += (long long)GRID_X * BSIZE_X) {
            const long long r = i / row_e;
            const long long o = i - r * row_e;
            const long long si = (long long)ids[r] * row_e + o;
            dst[i * 4] = src[si * 4];
            dst[i * 4 + 1] = src[si * 4 + 1];
            dst[i * 4 + 2] = src[si * 4 + 2];
            dst[i * 4 + 3] = src[si * 4 + 3];
        }
    }
)

ACE_KERNEL(ace_wait_flag_ge,
    void ace_wait_flag_ge(const volatile unsigned int* flag, unsigned int value) {
        while (*flag < value) {
        }
        k_threadfence_system();
    }
)

ACE_KERNEL(ace_logits_nonfinite,
    void ace_logits_nonfinite(const float* logits, int n, int per_block, unsigned int* flags) {
        ACE_SHARED(int, s_or, 1);
        const int row = BID_Y;
        const int b = BID_X;
        const float* l = logits + (unsigned long long)row * (unsigned long long)n;
        const int lo = b * per_block;
        const int hi_raw = lo + per_block;
        const int hi = hi_raw < n ? hi_raw : n;
        int bad = 0;
        for (int v = lo + LID_X; v < hi; v += BSIZE_X)
            bad |= ((strata_ace_f32_as_u32(l[v]) & 0x7f800000u) == 0x7f800000u) ? 1 : 0;
        if (LID_X == 0) s_or[0] = 0;
        BARRIER();
        if (bad) atomic_or(&s_or[0], 1);
        BARRIER();
        bad = s_or[0] != 0;
        if (LID_X == 0) flags[row * 16 + b] = bad ? 1u : 0u;
    }
)

ACE_KERNEL(ace_iota,
    void ace_iota(int* dst, long long n) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i < n) dst[i] = (int)i;
    }
)

ACE_KERNEL(ace_broadcast_streams,
    void ace_broadcast_streams(const float* x, float* R, long long n, int hc) {
        const int t = BID_Y;
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= n * hc) return;
        R[(unsigned long long)t * (unsigned long long)n * (unsigned long long)hc + (unsigned long long)i] =
            x[(unsigned long long)t * (unsigned long long)n + (unsigned long long)(i % n)];
    }
)

ACE_KERNEL(ace_broadcast_batch,
    void ace_broadcast_batch(const float* value, const float* gate, float* gated, int Tlen) {
        const unsigned long long i = (unsigned long long)BID_X * (unsigned long long)BSIZE_X + (unsigned long long)LID_X;
        if (i >= (unsigned long long)Tlen * 8192ull) return;
        const unsigned long long t = i / 8192ull;
        const unsigned long long d = i % 8192ull;
        gated[i] = strata_ace_fmul_rn(value[t * 2048ull + d % 2048ull], gate[t * 4ull + d / 2048ull]);
    }
)

ACE_KERNEL(ace_history_batch,
    void ace_history_batch(float* history, const float* normalized, int Tlen) {
        const int c = BID_X * BSIZE_X + LID_X;
        if (c >= 8192) return;
        float h[9];
        for (int r = 0; r < 9; ++r) {
            const int p = Tlen - 9 + r;
            h[r] = p >= 0 ? normalized[(unsigned long long)p * 8192ull + (unsigned long long)c]
                          : history[(unsigned long long)c * 9ull + (unsigned long long)(Tlen + r)];
        }
        for (int r = 0; r < 9; ++r)
            history[(unsigned long long)c * 9ull + (unsigned long long)r] = h[r];
    }
)

ACE_KERNEL(ace_append_tail,
    void ace_append_tail(const float* raw, long long n, long long p0, float* tail) {
        const int s = BID_X;
        const int d = LID_X;
        if (d >= 128) return;
        const long long last = p0 + n - 1;
        const long long cell = last - ((last % 4) - s + 4) % 4;
        if (cell < p0) return;
        tail[s * 128 + d] = k_f16_to_f32(k_f32_to_f16(raw[(cell - p0) * 128 + d]));
    }
)

ace_kernel_t strata_ace_get_norm_rope_qk(void) { return _ace_get_ace_norm_rope_qk(); }
ace_kernel_t strata_ace_get_kv_ring(void) { return _ace_get_ace_kv_ring(); }
ace_kernel_t strata_ace_get_attn_merge(void) { return _ace_get_ace_attn_merge(); }
ace_kernel_t strata_ace_get_copy_from_mapped(void) { return _ace_get_ace_copy_from_mapped(); }
ace_kernel_t strata_ace_get_copy_i32_from_mapped(void) { return _ace_get_ace_copy_i32_from_mapped(); }
ace_kernel_t strata_ace_get_rope_inv(void) { return _ace_get_ace_rope_inv(); }
ace_kernel_t strata_ace_get_rope_table_inv(void) { return _ace_get_ace_rope_table_inv(); }
ace_kernel_t strata_ace_get_tap_rows(void) { return _ace_get_ace_tap_rows(); }
ace_kernel_t strata_ace_get_copy_rows_strided(void) { return _ace_get_ace_copy_rows_strided(); }
ace_kernel_t strata_ace_get_copy_indexed(void) { return _ace_get_ace_copy_indexed(); }
ace_kernel_t strata_ace_get_gather_rows_u4(void) { return _ace_get_ace_gather_rows_u4(); }
ace_kernel_t strata_ace_get_wait_flag_ge(void) { return _ace_get_ace_wait_flag_ge(); }
ace_kernel_t strata_ace_get_logits_nonfinite(void) { return _ace_get_ace_logits_nonfinite(); }
ace_kernel_t strata_ace_get_iota(void) { return _ace_get_ace_iota(); }
ace_kernel_t strata_ace_get_broadcast_streams(void) { return _ace_get_ace_broadcast_streams(); }
ace_kernel_t strata_ace_get_broadcast_batch(void) { return _ace_get_ace_broadcast_batch(); }
ace_kernel_t strata_ace_get_history_batch(void) { return _ace_get_ace_history_batch(); }
ace_kernel_t strata_ace_get_append_tail(void) { return _ace_get_ace_append_tail(); }
ACE_KERNEL(ace_df2_topk_part,
    void ace_df2_topk_part(const float* logits, int n, float* cval, int* cidx) {
        ACE_SHARED(float, vals, 4096);
        ACE_SHARED(float, wv, 8);
        ACE_SHARED(int, wi, 8);
        ACE_SHARED(int, win, 1);
        const int row = BID_X;
        const int blk = BID_Y;
        const int tid = LID_X;
        const int cs = (n + 63) / 64;
        const int c0 = blk * cs;
        const int c1 = c0 + cs < n ? c0 + cs : n;
        const float neg_inf = strata_ace_u32_as_f32(0xff800000u);   /* -INFINITY：ACE JIT 无 math.h 宏 */
        float my_v = neg_inf;
        int my_i = 0x7fffffff;
        for (int i = tid; i < cs; i += 256) {
            const float lv = (c0 + i < c1) ? logits[(size_t)row * n + c0 + i] : neg_inf;
            vals[i] = lv;
            if (lv > my_v || (lv == my_v && i < my_i)) { my_v = lv; my_i = i; }
        }
        BARRIER();
        for (int k = 0; k < 16; ++k) {
            if (k > 0 && win[0] >= 0 && (win[0] & 255) == tid) {
                my_v = neg_inf;
                my_i = 0x7fffffff;
                for (int i = tid; i < cs; i += 256)
                    if (vals[i] > my_v || (vals[i] == my_v && i < my_i)) { my_v = vals[i]; my_i = i; }
            }
            float bv = my_v;
            int bi = my_i;
            for (int o = 16; o >= 1; o >>= 1) {
                const float ov = k_shuffle_xor_w(bv, o, 32);
                const int oi = (int)k_shuffle_xor_w(bi, o, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; }
            BARRIER();
            if (tid == 0) {
                float v = wv[0];
                int ix = wi[0];
                for (int w = 1; w < 8; ++w)
                    if (wv[w] > v || (wv[w] == v && wi[w] < ix)) { v = wv[w]; ix = wi[w]; }
                const size_t o = ((size_t)row * 64 + blk) * 16 + k;
                cval[o] = v;
                cidx[o] = v == neg_inf ? -1 : c0 + ix;
                win[0] = (v != neg_inf) ? ix : -1;
                if (v != neg_inf) vals[ix] = neg_inf;
            }
            BARRIER();
        }
    }
)

ACE_KERNEL(ace_df2_topk_merge,
    void ace_df2_topk_merge(const float* cval, const int* cidx, const int* idx_map,
                            float* val, int* tok) {
        ACE_SHARED(float, sv, 1024);
        ACE_SHARED(int, si, 1024);
        ACE_SHARED(float, wv, 8);
        ACE_SHARED(int, wi, 8);
        ACE_SHARED(int, wp, 8);
        ACE_SHARED(int, win_p, 1);
        const int row = BID_X;
        const int tid = LID_X;
        const float neg_inf = strata_ace_u32_as_f32(0xff800000u);   /* -INFINITY：ACE JIT 无 math.h 宏 */
        float my_v = neg_inf;
        int my_i = 0x7fffffff;
        int my_p = -1;
        for (int i = tid; i < 1024; i += 256) {
            const float lv = cval[(size_t)row * 1024 + i];
            const int li = cidx[(size_t)row * 1024 + i];
            sv[i] = lv;
            si[i] = li;
            if (li >= 0 && (lv > my_v || (lv == my_v && li < my_i))) {
                my_v = lv; my_i = li; my_p = i;
            }
        }
        BARRIER();
        for (int k = 0; k < 16; ++k) {
            if (k > 0 && win_p[0] >= 0 && (win_p[0] & 255) == tid) {
                my_v = neg_inf; my_i = 0x7fffffff; my_p = -1;
                for (int i = tid; i < 1024; i += 256)
                    if (si[i] >= 0 && (sv[i] > my_v || (sv[i] == my_v && si[i] < my_i))) {
                        my_v = sv[i]; my_i = si[i]; my_p = i;
                    }
            }
            float bv = my_v;
            int bi = my_i;
            int bp = my_p;
            for (int o = 16; o >= 1; o >>= 1) {
                const float ov = k_shuffle_xor_w(bv, o, 32);
                const int oi = (int)k_shuffle_xor_w(bi, o, 32);
                const int op = (int)k_shuffle_xor_w(bp, o, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
            }
            if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; wp[tid >> 5] = bp; }
            BARRIER();
            if (tid == 0) {
                float v = wv[0];
                int ix = wi[0];
                int p = wp[0];
                for (int w = 1; w < 8; ++w)
                    if (wv[w] > v || (wv[w] == v && wi[w] < ix)) { v = wv[w]; ix = wi[w]; p = wp[w]; }
                val[(size_t)row * 16 + k] = v;
                tok[(size_t)row * 16 + k] = p >= 0 ? (idx_map ? idx_map[ix] : ix) : 0;
                win_p[0] = p;
                if (p >= 0) si[p] = -1;
            }
            BARRIER();
        }
    }
)

ACE_KERNEL(ace_df2_select_pair_q4,
    void ace_df2_select_pair_q4(const float* hp, const float* unary, const int* tok,
                                const unsigned short* pred_cb, const unsigned short* succ_cb,
                                int rank, const int* anchor_tok, float* pair_sc) {
        ACE_SHARED(float, vp, 256);
        const int b = BID_X;
        const int tid = LID_X;
        const int w = tid >> 5;
        const int lane = tid & 31;
        const int i = (b == 0) ? 0 : (1 + (b - 1) / 16);
        const int prev = (b == 0) ? *anchor_tok : tok[(i - 1) * 16 + ((b - 1) % 16)];
        const int rb = (rank / 32) * 18;
        const unsigned char* prow = (const unsigned char*)pred_cb + (size_t)prev * rb;
        const unsigned char* pblk = prow + (size_t)(tid >> 5) * 18;
        const float pd = k_f16_to_f32(strata_ace_ld_u16(pblk));
        const int pj = tid & 31;
        const int pbyte = pblk[2 + (pj & 15)];
        vp[tid] = (float)((pj < 16 ? (pbyte & 15) : (pbyte >> 4)) - 8) * pd * hp[(size_t)i * rank + tid];
        BARRIER();
        float out_s[2];
        for (int jj = 0; jj < 2; ++jj) {
            const int j = w * 2 + jj;
            const int t = tok[i * 16 + j];
            const unsigned char* srow = (const unsigned char*)succ_cb + (size_t)t * rb;
            float acc = 0.0f;
            for (int e = 0; e < 8; ++e) {
                const int idx = lane * 8 + e;
                const unsigned char* blk = srow + (size_t)(idx >> 5) * 18;
                const float d = k_f16_to_f32(strata_ace_ld_u16(blk));
                const int j0 = idx & 31;
                const int byte = blk[2 + (j0 & 15)];
                const float sv = (float)((j0 < 16 ? (byte & 15) : (byte >> 4)) - 8) * d;
                acc = k_fma(sv, vp[idx], acc);
            }
            acc = strata_ace_warp_sum_xor(acc);
            out_s[jj] = unary[i * 16 + j] + acc;
        }
        if (lane == 0) {
            pair_sc[(size_t)b * 16 + w * 2] = out_s[0];
            pair_sc[(size_t)b * 16 + w * 2 + 1] = out_s[1];
        }
    }
)

ace_kernel_t strata_ace_get_df2_topk_part(void) { return _ace_get_ace_df2_topk_part(); }
ace_kernel_t strata_ace_get_df2_topk_merge(void) { return _ace_get_ace_df2_topk_merge(); }
ace_kernel_t strata_ace_get_df2_select_pair_q4(void) { return _ace_get_ace_df2_select_pair_q4(); }

/* ============================================================================
 * 9t：QSA kv_append 16-bit（单 token / 多 token）与 decode attention
 *     attn_chunk_kernel<0,false,false,false> / attn_merge_kernel。
 * ============================================================================ */
ACE_KERNEL(ace_qsa_kv_append16,
    typedef struct {
        unsigned short* k_pool;
        unsigned short* v_pool;
        const int* table;
        const int* step;
        const int* steps;
        const float* kcur;
        const float* vcur;
        int kv_heads;
        int head_dim;
        int page_size;
        const unsigned short* host_k_pool;
        const unsigned short* host_v_pool;
        int step_stride;
        int cur_stride;
        int storage;
    } strata_ace_kv_append16_t;
    unsigned short ace_kv_store16(float v, int storage) {
        if (storage == 2) {
            union { float f; unsigned int u; } c;
            c.f = v;
            return (unsigned short)((c.u + 0x7fffu + ((c.u >> 16) & 1u)) >> 16);
        }
        return (unsigned short)k_f32_to_f16(v);
    }
    void ace_qsa_kv_append16(strata_ace_kv_append16_t a) {
        const long long pos = (long long)a.step[0];
        const int i = BID_X * BSIZE_X + LID_X;
        if (i >= a.kv_heads * a.head_dim) return;
        const int h = i / a.head_dim;
        const int d = i - h * a.head_dim;
        const long long page = (long long)a.table[pos / a.page_size];
        if (page >= 0) {
            const long long row = (page * a.kv_heads + h) * a.page_size + (pos % a.page_size);
            a.k_pool[row * a.head_dim + d] = ace_kv_store16(a.kcur[i], a.storage);
            a.v_pool[row * a.head_dim + d] = ace_kv_store16(a.vcur[i], a.storage);
        }
        if (a.host_k_pool != 0) {
            const long long row = ((pos / a.page_size) * a.kv_heads + h) * a.page_size + (pos % a.page_size);
            ((unsigned short*)a.host_k_pool)[row * a.head_dim + d] = ace_kv_store16(a.kcur[i], a.storage);
            ((unsigned short*)a.host_v_pool)[row * a.head_dim + d] = ace_kv_store16(a.vcur[i], a.storage);
        }
    }
)

ACE_KERNEL(ace_qsa_kv_append_steps16,
    typedef struct {
        unsigned short* k_pool;
        unsigned short* v_pool;
        const int* table;
        const int* step;
        const int* steps;
        const float* kcur;
        const float* vcur;
        int kv_heads;
        int head_dim;
        int page_size;
        const unsigned short* host_k_pool;
        const unsigned short* host_v_pool;
        int step_stride;
        int cur_stride;
        int storage;
    } strata_ace_kv_append_steps16_t;
    unsigned short ace_kv_store16s(float v, int storage) {
        if (storage == 2) {
            union { float f; unsigned int u; } c;
            c.f = v;
            return (unsigned short)((c.u + 0x7fffu + ((c.u >> 16) & 1u)) >> 16);
        }
        return (unsigned short)k_f32_to_f16(v);
    }
    void ace_qsa_kv_append_steps16(strata_ace_kv_append_steps16_t a) {
        const int tok = BID_Y;
        const long long pos = (long long)a.steps[(size_t)tok * a.step_stride];
        const int i = BID_X * BSIZE_X + LID_X;
        if (i >= a.kv_heads * a.head_dim) return;
        const long long page = (long long)a.table[pos / a.page_size];
        if (page < 0 && a.host_k_pool == 0) return;
        const int h = i / a.head_dim;
        const int d = i - h * a.head_dim;
        const int ci = tok * a.cur_stride + i;
        const unsigned short kh = ace_kv_store16s(a.kcur[ci], a.storage);
        const unsigned short vh = ace_kv_store16s(a.vcur[ci], a.storage);
        if (page >= 0) {
            const long long row = (page * a.kv_heads + h) * a.page_size + (pos % a.page_size);
            a.k_pool[row * a.head_dim + d] = kh;
            a.v_pool[row * a.head_dim + d] = vh;
        }
        if (a.host_k_pool != 0) {
            const long long row = ((pos / a.page_size) * a.kv_heads + h) * a.page_size + (pos % a.page_size);
            ((unsigned short*)a.host_k_pool)[row * a.head_dim + d] = kh;
            ((unsigned short*)a.host_v_pool)[row * a.head_dim + d] = vh;
        }
    }
)

ACE_KERNEL(ace_qsa_attn_chunk_f16,
    typedef struct {
        const float* q;
        const unsigned short* k_pool;
        const unsigned short* v_pool;
        const int* page_table;
        const int* ids;
        const int* step;
        int n_kv_heads;
        int page_size;
        float scale;
        float* part_acc;
        float* part_m;
        float* part_l;
        int n_chunks;
        int cap;
        long long scratch_stride;
        int storage;
    } strata_ace_qsa_attn_chunk_t;
    void ace_qsa_attn_chunk_f16(strata_ace_qsa_attn_chunk_t a) {
        float* q = (float*)a.q;
        const int* ids = a.ids;
        const int* step = a.step;
        float* part_acc = a.part_acc;
        float* part_m = a.part_m;
        float* part_l = a.part_l;
        q += (size_t)BID_Z * (size_t)(a.n_kv_heads * 8) * 256;
        ids += (size_t)BID_Z * (size_t)a.cap;
        step += (size_t)BID_Z * 4;
        part_acc += (size_t)BID_Z * (size_t)a.scratch_stride;
        part_m += (size_t)BID_Z * (size_t)a.scratch_stride;
        part_l += (size_t)BID_Z * (size_t)a.scratch_stride;
        ACE_SHARED(float, sq, 8 * 256);
        ACE_SHARED(float, sp, 8 * 64);
        ACE_SHARED(long long, srow, 64);
        const int n_ids = step[3];
        const int chunk = BID_X;
        const int kvh = BID_Y;
        const int t = LID_X;
        const int lane = t & 31;
        const int warp = t >> 5;
        const int c0 = chunk * 64;
        const int n_here = (64 < n_ids - c0) ? 64 : (n_ids - c0);
        const int slot = kvh * a.n_chunks + chunk;
        if (n_here <= 0) {
            if (t < 8) {
                part_m[slot * 8 + t] = strata_ace_u32_as_f32(0xff7fffffu);
                part_l[slot * 8 + t] = 0.0f;
            }
            return;
        }
        for (int i = t; i < 8 * 256; i += 256) {
            const int d = i % 256;
            sq[(i / 256) * 256 + d] = q[(size_t)(kvh * 8) * 256 + i];
        }
        if (t < 64) {
            long long r = -1;
            if (t < n_here) {
                const int cell = ids[c0 + t];
                const long long page = (long long)a.page_table[cell / a.page_size];
                if (page >= 0)
                    r = (page * a.n_kv_heads + kvh) * a.page_size + (cell % a.page_size);
            }
            srow[t] = r;
        }
        BARRIER();
        for (int c = warp; c < 64; c += 8) {
            if (c >= n_here || srow[c] < 0) {
                if (lane < 8) sp[lane * 64 + c] = strata_ace_u32_as_f32(0xff7fffffu);
                continue;
            }
            float k8[8];
            const unsigned short* base = a.k_pool + srow[c] * 256 + lane * 8;
            for (int j = 0; j < 8; ++j) {
                const unsigned short b = base[j];
                if (a.storage == 2)
                    k8[j] = strata_ace_u32_as_f32((unsigned int)b << 16);
                else
                    k8[j] = k_f16_to_f32(b);
            }
            for (int h = 0; h < 8; ++h) {
                const float* qp = &sq[h * 256 + lane * 8];
                float s = k8[0] * qp[0] + k8[1] * qp[1] + k8[2] * qp[2] + k8[3] * qp[3] +
                          k8[4] * qp[4] + k8[5] * qp[5] + k8[6] * qp[6] + k8[7] * qp[7];
                s = strata_ace_warp_sum_xor(s);
                if (lane == 0) sp[h * 64 + c] = s * a.scale;
            }
        }
        BARRIER();
        for (int h = warp; h < 8; h += 8) {
            const float va = sp[h * 64 + lane];
            const float vb = sp[h * 64 + lane + 32];
            float vmax = fmaxf(va, vb);
            for (int o = 16; o > 0; o >>= 1)
                vmax = fmaxf(vmax, strata_ace_shfl_xor(vmax, o));
            const float ea = (lane < n_here && srow[lane] >= 0) ? strata_ace_exp_fast(va - vmax) : 0.0f;
            const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? strata_ace_exp_fast(vb - vmax) : 0.0f;
            sp[h * 64 + lane] = ea;
            sp[h * 64 + lane + 32] = eb;
            const float l = strata_ace_warp_sum_xor(ea + eb);
            if (lane == 0) {
                part_m[slot * 8 + h] = vmax;
                part_l[slot * 8 + h] = l;
            }
        }
        BARRIER();
        float acc[12];
        for (int h = 0; h < 8; ++h) acc[h] = 0.0f;
        for (int c = 0; c < n_here; ++c) {
            if (srow[c] < 0) continue;
            const unsigned short b = a.v_pool[srow[c] * 256 + t];
            float v;
            if (a.storage == 2)
                v = strata_ace_u32_as_f32((unsigned int)b << 16);
            else
                v = k_f16_to_f32(b);
            for (int h = 0; h < 8; ++h)
                acc[h] = k_fma(sp[h * 64 + c], v, acc[h]);
        }
        for (int h = 0; h < 8; ++h)
            part_acc[((size_t)slot * 8 + h) * 256 + t] = acc[h];
    }
)

/* attn_chunk_kernel<1,false,true,true>：INT8 KV + QUERY_SWIZZLE + REDUCE12（gfx906）。
 * 逐行镜像原生 attn_chunk_body<1,false,true,true>（G=8、HD=256、CHUNK=64）。 */
ACE_KERNEL(ace_qsa_attn_chunk_q8,
    typedef struct {
        const float* q;
        const int* page_table;
        const signed char* k_q;
        const signed char* v_q;
        const unsigned short* k_scale;
        const unsigned short* v_scale;
        const int* ids;
        const int* step;
        int n_kv_heads;
        int page_size;
        float scale;
        float* part_acc;
        float* part_m;
        float* part_l;
        int n_chunks;
        int cap;
        long long scratch_stride;
    } strata_ace_qsa_attn_chunk_q8_t;
    float strata_ace_reduce12(const float* part, int lane) {
        float r8[8];
        _Pragma("unroll")
        for (int i = 0; i < 8; ++i) {
            const int hi = (lane & 16) != 0;
            r8[i] = (hi ? part[i + 8] : part[i]) + strata_ace_shfl_xor(hi ? part[i] : part[i + 8], 16);
        }
        float r4[4];
        _Pragma("unroll")
        for (int i = 0; i < 4; ++i) {
            const int hi = (lane & 8) != 0;
            r4[i] = (hi ? r8[i + 4] : r8[i]) + strata_ace_shfl_xor(hi ? r8[i] : r8[i + 4], 8);
        }
        float r2[2];
        _Pragma("unroll")
        for (int i = 0; i < 2; ++i) {
            const int hi = (lane & 4) != 0;
            r2[i] = (hi ? r4[i + 2] : r4[i]) + strata_ace_shfl_xor(hi ? r4[i] : r4[i + 2], 4);
        }
        const int hi2 = (lane & 2) != 0;
        const float r1 = (hi2 ? r2[1] : r2[0]) + strata_ace_shfl_xor(hi2 ? r2[0] : r2[1], 2);
        return r1 + strata_ace_shfl_xor(r1, 1);
    }
    void ace_qsa_attn_chunk_q8(strata_ace_qsa_attn_chunk_q8_t a) {
        const float* q = a.q;
        const int* ids = a.ids;
        const int* step = a.step;
        float* part_acc = a.part_acc;
        float* part_m = a.part_m;
        float* part_l = a.part_l;
        q += (size_t)BID_Z * (size_t)(a.n_kv_heads * 8) * 256;
        ids += (size_t)BID_Z * (size_t)a.cap;
        step += (size_t)BID_Z * 4;
        part_acc += (size_t)BID_Z * (size_t)a.scratch_stride;
        part_m += (size_t)BID_Z * (size_t)a.scratch_stride;
        part_l += (size_t)BID_Z * (size_t)a.scratch_stride;
        ACE_SHARED(float, sq, 8 * 256);
        ACE_SHARED(float, sp, 8 * 64);
        ACE_SHARED(long long, srow, 64);
        const int n_ids = step[3];
        const int chunk = BID_X;
        const int kvh = BID_Y;
        const int t = LID_X;
        const int lane = t & 31;
        const int warp = t >> 5;
        const int c0 = chunk * 64;
        const int n_here = (64 < n_ids - c0) ? 64 : (n_ids - c0);
        const int slot = kvh * a.n_chunks + chunk;
        if (n_here <= 0) {
            if (t < 8) {
                part_m[slot * 8 + t] = strata_ace_u32_as_f32(0xff7fffffu);
                part_l[slot * 8 + t] = 0.0f;
            }
            return;
        }
        _Pragma("unroll")
        for (int i = t; i < 8 * 256; i += 256) {
            const int d = i % 256;
            const int sd = d ^ ((d >> 3) & 4);
            sq[(i / 256) * 256 + sd] = q[(size_t)(kvh * 8) * 256 + i];
        }
        if (t < 64) {
            long long r = -1;
            if (t < n_here) {
                const int cell = ids[c0 + t];
                const long long page = (long long)a.page_table[cell / a.page_size];
                if (page >= 0)
                    r = (page * a.n_kv_heads + kvh) * a.page_size + (cell % a.page_size);
            }
            srow[t] = r;
        }
        BARRIER();
        for (int c = warp; c < 64; c += 8) {
            if (c >= n_here || srow[c] < 0) {
                if (lane < 8) sp[lane * 64 + c] = strata_ace_u32_as_f32(0xff7fffffu);
                continue;
            }
            float k8[8];
            {
                const unsigned char* codes = (const unsigned char*)(a.k_q + srow[c] * 256 + lane * 8);
                const unsigned int raw0 = strata_ace_ld_u32(codes);
                const unsigned int raw1 = strata_ace_ld_u32(codes + 4);
                const unsigned short sbits = a.k_scale[srow[c] * 4 + (lane * 8) / 64];
                const float sc = k_f16_to_f32(sbits);
                _Pragma("unroll")
                for (int j = 0; j < 8; ++j) {
                    const unsigned int raw = (j < 4) ? raw0 : raw1;
                    const int code = (int)((raw >> (8 * (j & 3))) & 0xffu);
                    k8[j] = (float)(code >= 128 ? code - 256 : code) * sc;
                }
            }
            float part[16];
            const int qflip = lane & 4;
            _Pragma("unroll")
            for (int h = 0; h < 8; ++h) {
                const float* qp = &sq[h * 256 + lane * 8];
                float q0;
                float q1;
                float q2;
                float q3;
                float q4;
                float q5;
                float q6;
                float q7;
                k_vload4f_a(qp, qflip >> 2, q0, q1, q2, q3);
                k_vload4f_a(qp, (qflip ^ 4) >> 2, q4, q5, q6, q7);
                part[h] = k8[0] * q0 + k8[1] * q1 + k8[2] * q2 + k8[3] * q3 +
                          k8[4] * q4 + k8[5] * q5 + k8[6] * q6 + k8[7] * q7;
            }
            _Pragma("unroll")
            for (int h = 8; h < 16; ++h) part[h] = 0.0f;
            const float score = strata_ace_reduce12(part, lane);
            const int head = ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
            if ((lane & 1) == 0 && head < 8) sp[head * 64 + c] = score * a.scale;
        }
        BARRIER();
        for (int h = warp; h < 8; h += 8) {
            const float va = sp[h * 64 + lane];
            const float vb = sp[h * 64 + lane + 32];
            float vmax = fmaxf(va, vb);
            for (int o = 16; o > 0; o >>= 1)
                vmax = fmaxf(vmax, strata_ace_shfl_xor(vmax, o));
            const float ea = (lane < n_here && srow[lane] >= 0) ? strata_ace_exp_fast(va - vmax) : 0.0f;
            const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? strata_ace_exp_fast(vb - vmax) : 0.0f;
            sp[h * 64 + lane] = ea;
            sp[h * 64 + lane + 32] = eb;
            const float l = strata_ace_warp_sum_xor(ea + eb);
            if (lane == 0) {
                part_m[slot * 8 + h] = vmax;
                part_l[slot * 8 + h] = l;
            }
        }
        BARRIER();
        float acc[8];
        _Pragma("unroll")
        for (int h = 0; h < 8; ++h) acc[h] = 0.0f;
        for (int c = 0; c < n_here; ++c) {
            if (srow[c] < 0) continue;
            const float sc = k_f16_to_f32(a.v_scale[srow[c] * 4 + t / 64]);
            const float v = (float)((int)a.v_q[srow[c] * 256 + t]) * sc;
            _Pragma("unroll")
            for (int h = 0; h < 8; ++h)
                acc[h] = k_fma(sp[h * 64 + c], v, acc[h]);
        }
        _Pragma("unroll")
        for (int h = 0; h < 8; ++h)
            part_acc[((size_t)slot * 8 + h) * 256 + t] = acc[h];
    }
)

ACE_KERNEL(ace_qsa_attn_merge,
    void ace_qsa_attn_merge(const float* part_acc_, const float* part_m_, const float* part_l_,
                            int n_chunks, float* attn_, long long scratch_stride) {
        const float* part_acc = part_acc_;
        const float* part_m = part_m_;
        const float* part_l = part_l_;
        float* attn = attn_;
        part_acc += (size_t)BID_Y * (size_t)scratch_stride;
        part_m += (size_t)BID_Y * (size_t)scratch_stride;
        part_l += (size_t)BID_Y * (size_t)scratch_stride;
        attn += (size_t)BID_Y * (size_t)GRID_X * 256;
        const int h = BID_X;
        const int kvh = h / 8;
        const int hl = h - kvh * 8;
        const int d = LID_X;
        float M = strata_ace_u32_as_f32(0xff7fffffu);
        for (int c = 0; c < n_chunks; ++c) {
            const float mv = part_m[(kvh * n_chunks + c) * 8 + hl];
            M = fmaxf(M, mv);
        }
        float L = 0.0f;
        float acc = 0.0f;
        for (int c = 0; c < n_chunks; ++c) {
            const int slot = kvh * n_chunks + c;
            const float mv = part_m[slot * 8 + hl];
            if (mv == strata_ace_u32_as_f32(0xff7fffffu)) continue;
            const float w = strata_ace_exp_fast(mv - M);
            L = k_fma(part_l[slot * 8 + hl], w, L);
            acc = k_fma(part_acc[((size_t)slot * 8 + hl) * 256 + d], w, acc);
        }
        attn[(size_t)h * 256 + d] = L > 0.0f ? acc / L : 0.0f;
    }
)

/* KvStreamMap resolve/copy/reset（kv_stream.cu:92-260）：KV 流式驻留页表管理。
 * resolve 1024 线程单块；copy grid=96/block=128；reset grid=128/block=256。 */
ACE_KERNEL(ace_kv_resolve,
    typedef struct {
        int* page_table;
        int* slot_block;
        int* slot_stamp;
        int* slot_ref;
        int* ctl;
        int* miss_block;
        int* miss_slot;
        long long n_blocks;
        long long n_slots;
        const int* ids;
        const int* steps;
        int n_q;
        int cap;
        int page_size;
    } strata_ace_kv_resolve_t;
    int strata_ace_kv_block_scan(int v, int* warp_sums, int* total) {
        const int lane = LID_X & 31;
        const int w = LID_X >> 5;
        int x = v;
        for (int o = 1; o < 32; o <<= 1) {
            const int y = (int)k_shuffle_up_w(x, o, 32);
            if (lane >= o) x += y;
        }
        if (lane == 31) warp_sums[w] = x;
        BARRIER();
        if (w == 0) {
            int t = warp_sums[lane];
            for (int o = 1; o < 32; o <<= 1) {
                const int y = (int)k_shuffle_up_w(t, o, 32);
                if (lane >= o) t += y;
            }
            warp_sums[lane] = t;
        }
        BARRIER();
        *total = warp_sums[31];
        const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
        BARRIER();
        return excl;
    }
    void ace_kv_resolve(strata_ace_kv_resolve_t m) {
        ACE_SHARED(int, s_nmiss, 1);
        ACE_SHARED(int, s_lookups, 1);
        ACE_SHARED(int, s_cut, 1);
        ACE_SHARED(int, warp_sums, 32);
        const int epoch = m.ctl[0] + 1;
        if (LID_X == 0) { s_nmiss[0] = 0; s_lookups[0] = 0; }
        BARRIER();
        int lookups = 0;
        for (int q = 0; q < m.n_q; ++q) {
            const int width = m.steps[q * 4 + 3];
            const int* qi = m.ids + (long long)q * m.cap;
            for (int i = LID_X; i < width; i += 1024) {
                const int b = qi[i] / m.page_size;
                if (b < 0 || b >= (int)m.n_blocks) continue;
                if (i > 0 && qi[i - 1] / m.page_size == b) continue;
                ++lookups;
                const int sl = m.page_table[b];
                if (sl >= 0) {
                    m.slot_stamp[sl] = epoch;
                    m.slot_ref[sl] = 1;
                } else if (sl == -1 && atomic_cas(&m.page_table[b], -1, -2) == -1) {
                    const int idx = atomic_add(&s_nmiss[0], 1);
                    if (idx < (int)m.n_slots) m.miss_block[idx] = b;
                    else m.page_table[b] = -1;
                }
            }
        }
        if (lookups > 0) atomic_add(&s_lookups[0], lookups);
        BARRIER();
        const int need = s_nmiss[0];
        const int n = (int)m.n_slots;
        const int cap_need = need < n ? need : n;
        int hand = m.ctl[1];
        int got = 0;
        for (int scanned = 0; got < cap_need && scanned < 3 * n; scanned += 1024) {
            const int j = (int)(((long long)hand + LID_X) % n);
            const int mine = m.slot_stamp[j] == epoch;
            const int cand = !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
            int total = 0;
            const int rank = strata_ace_kv_block_scan(cand ? 1 : 0, warp_sums, &total);
            const int want = cap_need - got;
            if (LID_X == 0) s_cut[0] = 1024;
            BARRIER();
            if (cand && rank == want - 1) s_cut[0] = LID_X + 1;
            BARRIER();
            const int cut = s_cut[0];
            if (cand && rank < want) {
                m.miss_slot[got + rank] = j;
                m.slot_stamp[j] = epoch;
            } else if (LID_X < cut && !mine) {
                m.slot_ref[j] = 0;
            }
            got += total < want ? total : want;
            hand = (int)(((long long)hand + cut) % n);
            BARRIER();
        }
        const int placed = got < cap_need ? got : cap_need;
        for (int k = LID_X; k < cap_need; k += 1024) {
            const int b = m.miss_block[k];
            if (k >= placed) { m.page_table[b] = -1; continue; }
            const int sl = m.miss_slot[k];
            const int old = m.slot_block[sl];
            if (old >= 0) m.page_table[old] = -1;
            m.slot_block[sl] = b;
            m.slot_stamp[sl] = epoch;
            m.slot_ref[sl] = 1;
            m.page_table[b] = sl;
        }
        if (LID_X == 0) {
            m.ctl[0] = epoch;
            m.ctl[1] = hand;
            m.ctl[2] = placed;
            if (placed < need) m.ctl[3] += 1;
            unsigned long long* c = (unsigned long long*)(m.ctl + 4);
            c[0] += (unsigned long long)placed;
            c[1] += (unsigned long long)s_lookups[0];
            c[2] += 1ull;
        }
    }
)

ACE_KERNEL(ace_kv_copy,
    typedef struct {
        int* ctl;
        int* miss_block;
        int* miss_slot;
        const unsigned char* src[4];
        unsigned char* dst[4];
        int len[4];
        int n;
    } strata_ace_kv_copy_t;
    void ace_kv_copy(strata_ace_kv_copy_t a) {
        const int need = a.ctl[2];
        for (int k = BID_X; k < need; k += 96) {
            const long long b = a.miss_block[k];
            const long long sl = a.miss_slot[k];
            for (int r = 0; r < a.n; ++r) {
                const unsigned long long* src = (const unsigned long long*)(a.src[r] + b * a.len[r]);
                unsigned long long* dst = (unsigned long long*)(a.dst[r] + sl * a.len[r]);
                const int cnt = (a.len[r] / 16) * 2;
                for (int i = LID_X; i < cnt; i += 128) dst[i] = src[i];
            }
        }
    }
)

ACE_KERNEL(ace_kv_reset,
    typedef struct {
        int* page_table;
        int* slot_block;
        int* slot_stamp;
        int* slot_ref;
        int* ctl;
        long long n_blocks;
        long long n_slots;
    } strata_ace_kv_reset_t;
    void ace_kv_reset(strata_ace_kv_reset_t a) {
        const long long i0 = (long long)BID_X * 256 + LID_X;
        const long long st = (long long)128 * 256;
        for (long long i = i0; i < a.n_blocks; i += st) a.page_table[i] = -1;
        for (long long i = i0; i < a.n_slots; i += st) {
            a.slot_block[i] = -1;
            a.slot_stamp[i] = -1;
            a.slot_ref[i] = 0;
        }
        if (i0 < 16) a.ctl[i0] = 0;
    }
)

/* prefill GDN conv 两内核（prefill/kernels.cu:1421/1616）与 dflash2 iota_pos。 */
ACE_KERNEL(ace_prefill_gdn_conv_hist,
    typedef struct {
        float* hist;
        const float* qkv;
        long long nT;
        long long qkv_ld;
        int C;
    } strata_ace_pconv_hist_t;
    void ace_prefill_gdn_conv_hist(strata_ace_pconv_hist_t a) {
        const int c = BID_X * 128 + LID_X;
        if (c >= a.C) return;
        long long t0 = a.nT - 3;
        long long t1 = a.nT - 2;
        long long t2 = a.nT - 1;
        const float v0 = t0 >= 0 ? a.qkv[t0 * a.qkv_ld + c] : a.hist[c * 3 + (int)(t0 + 3)];
        const float v1 = t1 >= 0 ? a.qkv[t1 * a.qkv_ld + c] : a.hist[c * 3 + (int)(t1 + 3)];
        const float v2 = t2 >= 0 ? a.qkv[t2 * a.qkv_ld + c] : a.hist[c * 3 + (int)(t2 + 3)];
        a.hist[c * 3] = v0;
        a.hist[c * 3 + 1] = v1;
        a.hist[c * 3 + 2] = v2;
    }
)

ACE_KERNEL(ace_prefill_gdn_conv_l2,
    typedef struct {
        const float* hist;
        const float* qkv;
        const float* w;
        float* h;
        long long nT;
        float eps;
        int C;
        int HK;
    } strata_ace_pconv_l2_t;
    void ace_prefill_gdn_conv_l2(strata_ace_pconv_l2_t a) {
        ACE_SHARED(float, part, 16 * 4);
        const int c = BID_X * 128 + LID_X;
        if (c >= a.C) return;
        const long long t0 = (long long)BID_Y * 64;
        if (t0 >= a.nT) return;
        const long long t1 = (t0 + 64 < a.nT) ? t0 + 64 : a.nT;
        const float w0 = a.w[c * 4];
        const float w1 = a.w[c * 4 + 1];
        const float w2 = a.w[c * 4 + 2];
        const float w3 = a.w[c * 4 + 3];
        float v0 = (t0 - 3 >= 0) ? a.qkv[(t0 - 3) * a.C + c] : a.hist[c * 3 + (int)(t0)];
        float v1 = (t0 - 2 >= 0) ? a.qkv[(t0 - 2) * a.C + c] : a.hist[c * 3 + (int)(t0 + 1)];
        float v2 = (t0 - 1 >= 0) ? a.qkv[(t0 - 1) * a.C + c] : a.hist[c * 3 + (int)(t0 + 2)];
        for (long long t = t0; t < t1; ++t) {
            const float x = a.qkv[t * a.C + c];
            const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
            a.h[t * a.C + c] = s / (1.0f + strata_ace_exp_fast(-s));
            v0 = v1;
            v1 = v2;
            v2 = x;
        }
        if (BID_X >= 2 * a.HK) return;
        const int lane = LID_X & 31;
        const int warp = LID_X >> 5;
        for (long long tb = t0; tb < t1; tb += 16) {
            const int n = (int)((t1 - tb < 16) ? (t1 - tb) : 16);
            for (int j = 0; j < n; ++j) {
                const float v = a.h[(tb + j) * a.C + c];
                const float vv = strata_ace_fmul_rn(v, v);
                const float vp = strata_ace_shfl_xor(vv, 16);
                float sq = strata_ace_fmadd_rn(v, v, vp);
                for (int o = 8; o > 0; o >>= 1)
                    sq = strata_ace_fadd_rn(sq, strata_ace_shfl_xor(sq, o));
                if (lane == 0) part[j * 4 + warp] = sq;
            }
            BARRIER();
            for (int j = 0; j < n; ++j) {
                const float ss = part[j * 4] + part[j * 4 + 1] + part[j * 4 + 2] + part[j * 4 + 3];
                a.h[(tb + j) * a.C + c] = a.h[(tb + j) * a.C + c] * krsqrt(ss + a.eps);
            }
            BARRIER();
        }
    }
)

ACE_KERNEL(ace_iota_pos,
    void ace_iota_pos(int* pos, int pos0, int rows) {
        const int i = BID_X * 256 + LID_X;
        if (i < rows) pos[i] = pos0 + i;
    }
)

ace_kernel_t strata_ace_get_qsa_kv_append16(void) { return _ace_get_ace_qsa_kv_append16(); }
ace_kernel_t strata_ace_get_qsa_kv_append_steps16(void) { return _ace_get_ace_qsa_kv_append_steps16(); }
ace_kernel_t strata_ace_get_qsa_attn_chunk_f16(void) { return _ace_get_ace_qsa_attn_chunk_f16(); }
ace_kernel_t strata_ace_get_qsa_attn_chunk_q8(void) { return _ace_get_ace_qsa_attn_chunk_q8(); }
ace_kernel_t strata_ace_get_qsa_attn_merge(void) { return _ace_get_ace_qsa_attn_merge(); }
ace_kernel_t strata_ace_get_kv_resolve(void) { return _ace_get_ace_kv_resolve(); }
ace_kernel_t strata_ace_get_kv_copy(void) { return _ace_get_ace_kv_copy(); }
ace_kernel_t strata_ace_get_kv_reset(void) { return _ace_get_ace_kv_reset(); }
ace_kernel_t strata_ace_get_prefill_gdn_conv_hist(void) { return _ace_get_ace_prefill_gdn_conv_hist(); }
ace_kernel_t strata_ace_get_prefill_gdn_conv_l2(void) { return _ace_get_ace_prefill_gdn_conv_l2(); }
ace_kernel_t strata_ace_get_iota_pos(void) { return _ace_get_ace_iota_pos(); }

/* append (native_qsa_indexer.cu) 默认 TAB=false 路径：单 block 256 线程 */
ACE_KERNEL(ace_append,
    void ace_append(const float* raw, const int* pos_dev, int pos_stride, int n_steps,
                    int pos_base, const float* gamma, float epsilon, float* tail, float* dead,
                    float* pooled, int* block_pos, int max_cells, float theta_scale,
                    float freq_scale, float corr_low, float corr_high, float ext_factor,
                    float mscale, const int* mtab, strata_ace_ropetab_t rt) {
        (void)rt;
        const int D = 128;
        const int R = 4;
        const int ROT = 64;
        const int THREADS = 256;
        ACE_SHARED(float, values, 128);
        ACE_SHARED(float, partials, 32);
        const int d = LID_X;
        for (int step_idx = 0; step_idx < n_steps; ++step_idx) {
            const int pos = pos_dev[(size_t)step_idx * (size_t)pos_stride];
            if (pos >= 0 && pos < max_cells) {
                const float* raw_step = raw + (size_t)step_idx * D;
                const int slot = pos % R;
                float incoming = 0.0f;
                if (d < D) {
                    incoming = strata_ace_f32_from_f16(strata_ace_f16_from_f32(raw_step[d]));
                    if (slot < R - 1) tail[(size_t)slot * D + d] = incoming;
                }
                if (pos == 0 || slot == R - 1) {
                    float mean = 0.0f;
                    if (d < D) {
                        float sum = (pos == 0) ? incoming : tail[d];
                        for (int j = 1; j < R; ++j)
                            sum = sum + ((pos == 0 || j == R - 1) ? incoming : tail[(size_t)j * D + d]);
                        mean = 0.25f * sum;
                    }
                    float square_sum = (d < D) ? (mean * mean) : 0.0f;
                    square_sum = strata_ace_warp_sum_xor(square_sum);
                    const int lane = d % 32;
                    if (lane == 0) partials[d / 32] = square_sum;
                    BARRIER();
                    square_sum = (lane < (THREADS / 32)) ? partials[lane] : 0.0f;
                    square_sum = strata_ace_warp_sum_xor(square_sum);
                    const float scale = krsqrt(square_sum / (float)D + epsilon);
                    if (d < D) values[d] = scale * mean * gamma[d];
                    BARRIER();
                    float y_out = 0.0f;
                    if (d < D) {
                        const int b = pos / R;
                        const int rope_pos = (pos == 0) ? 0 : (pos_base + R * b);
                        float y = values[d];
                        if (d < ROT) {
                            const int pair = d % (ROT / 2);
                            int mp = (pos == 0) ? 0 : (mtab ? mtab[(size_t)rope_pos * 3 + (pair % 3)] : rope_pos);
                            (void)mp;
                            float theta_extrap = (pos == 0) ? 0.0f : ((float)(mtab ? mtab[(size_t)rope_pos * 3 + (pair % 3)] : rope_pos) * powf(theta_scale, (float)pair));
                            const float theta_interp = freq_scale * theta_extrap;
                            float theta = theta_interp;
                            float mag = mscale;
                            if (ext_factor != 0.0f) {
                                const float span = corr_high - corr_low;
                                const float denom = (span > 0.001f) ? span : 0.001f;
                                float yy = ((float)pair - corr_low) / denom;
                                if (yy < 0.0f) yy = 0.0f; else if (yy > 1.0f) yy = 1.0f;
                                const float mix = (1.0f - yy) * ext_factor;
                                theta = theta_interp * (1.0f - mix) + theta_extrap * mix;
                                mag = mag * (1.0f + 0.1f * klog(1.0f / freq_scale));
                            }
                            const float cval = cosf(theta) * mag;
                            const float sval = sinf(theta) * mag;
                            const float a = values[pair];
                            const float z = values[pair + ROT / 2];
                            y = (d < ROT / 2) ? (a * cval - z * sval) : (a * sval + z * cval);
                        }
                        y_out = y;
                        pooled[(size_t)b * D + d] = y;
                        if (pos == 0) dead[d] = y;
                        else {
                            const float dv = dead[d];
                            pooled[(size_t)(b + 1) * D + d] = dv;
                            (void)dv;
                        }
                        if (d == 0 && pos != 0) *block_pos = rope_pos;
                    }
                    (void)y_out;
                }
            }
            if (n_steps > 1) BARRIER();
        }
    }
)

ACE_KERNEL(ace_append_first,
    void ace_append_first(const float* raw, const float* gamma, float epsilon, float* dead,
                          float* pooled, float theta_scale, float freq_scale, float corr_low,
                          float corr_high, float ext_factor, float mscale, const int* mtab,
                          strata_ace_ropetab_t rt, signed char* pooled_q8, uint* pooled_q8_meta,
                          const int* page_table) {
        (void)rt; (void)pooled_q8; (void)pooled_q8_meta; (void)page_table;
        const int D = 128;
        const int R = 4;
        const int ROT = 64;
        const int THREADS = 256;
        ACE_SHARED(float, values, 128);
        ACE_SHARED(float, partials, 32);
        const int d = LID_X;
        float mean = 0.0f;
        if (d < D) {
            const float incoming = strata_ace_f32_from_f16(strata_ace_f16_from_f32(raw[d]));
            float sum = incoming;
            for (int j = 1; j < R; ++j) sum = sum + incoming;
            mean = 0.25f * sum;
        }
        float square_sum = (d < D) ? (mean * mean) : 0.0f;
        square_sum = strata_ace_warp_sum_xor(square_sum);
        const int lane = d % 32;
        if (lane == 0) partials[d / 32] = square_sum;
        BARRIER();
        square_sum = (lane < (THREADS / 32)) ? partials[lane] : 0.0f;
        square_sum = strata_ace_warp_sum_xor(square_sum);
        const float scale = krsqrt(square_sum / (float)D + epsilon);
        if (d < D) values[d] = scale * mean * gamma[d];
        BARRIER();
        float y_out = 0.0f;
        if (d < D) {
            float y = values[d];
            if (d < ROT) {
                const int pair = d % (ROT / 2);
                const int rp = 0;
                float theta_extrap = 0.0f * powf(theta_scale, (float)pair);
                (void)rp;
                const float theta_interp = freq_scale * theta_extrap;
                float theta = theta_interp;
                float mag = mscale;
                if (ext_factor != 0.0f) {
                    const float span = corr_high - corr_low;
                    const float denom = (span > 0.001f) ? span : 0.001f;
                    float yy = ((float)pair - corr_low) / denom;
                    if (yy < 0.0f) yy = 0.0f; else if (yy > 1.0f) yy = 1.0f;
                    const float mix = (1.0f - yy) * ext_factor;
                    theta = theta_interp * (1.0f - mix) + theta_extrap * mix;
                    mag = mag * (1.0f + 0.1f * klog(1.0f / freq_scale));
                }
                const float cval = cosf(theta) * mag;
                const float sval = sinf(theta) * mag;
                const float a = values[pair];
                const float z = values[pair + ROT / 2];
                y = (d < ROT / 2) ? (a * cval - z * sval) : (a * sval + z * cval);
            }
            y_out = y;
            pooled[d] = y;
            dead[d] = y;
        }
        (void)y_out;
    }
)

ACE_KERNEL(ace_append_blocks,
    void ace_append_blocks(const float* raw, long long n, long long p0, int pos_base,
                           const float* gamma, float epsilon, const float* tail, const float* dead_in,
                           float* pooled, int* block_pos, long long first_block, long long last_block,
                           float theta_scale, float freq_scale, float corr_low, float corr_high,
                           float ext_factor, float mscale, const int* mtab, strata_ace_ropetab_t rt,
                           signed char* pooled_q8, uint* pooled_q8_meta, const int* page_table) {
        (void)rt; (void)pooled_q8; (void)pooled_q8_meta; (void)page_table; (void)dead_in;
        const int D = 128;
        const int R = 4;
        const int ROT = 64;
        const int THREADS = 256;
        ACE_SHARED(float, values, 128);
        ACE_SHARED(float, partials, 32);
        const long long b = first_block + BID_X;
        if (b > last_block) return;
        const int d = LID_X;
        float mean = 0.0f;
        if (d < D) {
            auto key = [&](int j) -> float {
                const long long cell = b * R + j;
                if (cell >= p0) {
                    const long long idx = (cell - p0) * D + d;
                    return strata_ace_f32_from_f16(strata_ace_f16_from_f32(raw[idx]));
                }
                return tail[(size_t)j * D + d];
            };
            float sum = key(0);
            for (int j = 1; j < R; ++j) sum = sum + key(j);
            mean = 0.25f * sum;
        }
        float square_sum = (d < D) ? (mean * mean) : 0.0f;
        square_sum = strata_ace_warp_sum_xor(square_sum);
        const int lane = d % 32;
        if (lane == 0) partials[d / 32] = square_sum;
        BARRIER();
        square_sum = (lane < (THREADS / 32)) ? partials[lane] : 0.0f;
        square_sum = strata_ace_warp_sum_xor(square_sum);
        const float scale = krsqrt(square_sum / (float)D + epsilon);
        if (d < D) values[d] = scale * mean * gamma[d];
        BARRIER();
        float y_out = 0.0f;
        float dead_val = 0.0f;
        if (d < D) {
            const int rope_pos = pos_base + R * (int)b;
            float y = values[d];
            if (d < ROT) {
                const int pair = d % (ROT / 2);
                float theta_extrap = (float)(mtab ? mtab[(size_t)rope_pos * 3 + (pair % 3)] : rope_pos) * powf(theta_scale, (float)pair);
                const float theta_interp = freq_scale * theta_extrap;
                float theta = theta_interp;
                float mag = mscale;
                if (ext_factor != 0.0f) {
                    const float span = corr_high - corr_low;
                    const float denom = (span > 0.001f) ? span : 0.001f;
                    float yy = ((float)pair - corr_low) / denom;
                    if (yy < 0.0f) yy = 0.0f; else if (yy > 1.0f) yy = 1.0f;
                    const float mix = (1.0f - yy) * ext_factor;
                    theta = theta_interp * (1.0f - mix) + theta_extrap * mix;
                    mag = mag * (1.0f + 0.1f * klog(1.0f / freq_scale));
                }
                const float cval = cosf(theta) * mag;
                const float sval = sinf(theta) * mag;
                const float a = values[pair];
                const float z = values[pair + ROT / 2];
                y = (d < ROT / 2) ? (a * cval - z * sval) : (a * sval + z * cval);
            }
            y_out = y;
            pooled[(size_t)b * D + d] = y;
            if (b == last_block) {
                dead_val = dead_in[d];
                pooled[(size_t)(b + 1) * D + d] = dead_val;
                if (d == 0) *block_pos = rope_pos;
            }
        }
        (void)y_out; (void)dead_val;
    }
)

ACE_KERNEL(ace_append_layers,
    void ace_append_layers(strata_ace_append_layers_args_t a) {
        const float* raw0 = a.raw0;
        long long raw_stride = a.raw_stride;
        const int* pos_dev = a.pos_dev;
        int pos_stride = a.pos_stride;
        int n_steps = a.n_steps;
        int pos_base = a.pos_base;
        float epsilon = a.epsilon;
        int max_cells = a.max_cells;
        float theta_scale = a.theta_scale;
        float freq_scale = a.freq_scale;
        float corr_low = a.corr_low;
        float corr_high = a.corr_high;
        float ext_factor = a.ext_factor;
        float mscale = a.mscale;
        const int* mtab = a.mtab;
        (void)a.rt;
        const int D = 128;
        const int R = 4;
        const int ROT = 64;
        const int THREADS = 256;
        ACE_SHARED(float, values, 128);
        ACE_SHARED(float, partials, 32);
        const int i = BID_X;
        if (i >= 16) return;
        if (a.gamma[i] == 0) return;
        float* tail = a.tail[i];
        if (a.tail_src[i] != 0) {
            for (int j = LID_X; j < (R - 1) * D; j += (int)BSIZE_X * (int)BSIZE_Y * (int)BSIZE_Z)
                tail[j] = a.tail_src[i][j];
            BARRIER();
        }
        const float* raw = raw0 + (long long)i * raw_stride;
        const float* gamma = a.gamma[i];
        float* dead = a.dead[i];
        float* pooled = a.pooled[i];
        int* block_pos = a.block_pos[i];
        const int d = LID_X;
        for (int step_idx = 0; step_idx < n_steps; ++step_idx) {
            const int pos = pos_dev[(size_t)step_idx * (size_t)pos_stride];
            if (pos >= 0 && pos < max_cells) {
                const float* raw_step = raw + (size_t)step_idx * D;
                const int slot = pos % R;
                float incoming = 0.0f;
                if (d < D) {
                    incoming = strata_ace_f32_from_f16(strata_ace_f16_from_f32(raw_step[d]));
                    if (slot < R - 1) tail[(size_t)slot * D + d] = incoming;
                }
                if (pos == 0 || slot == R - 1) {
                    float mean = 0.0f;
                    if (d < D) {
                        float sum = (pos == 0) ? incoming : tail[d];
                        for (int j = 1; j < R; ++j)
                            sum = sum + ((pos == 0 || j == R - 1) ? incoming : tail[(size_t)j * D + d]);
                        mean = 0.25f * sum;
                    }
                    float square_sum = (d < D) ? (mean * mean) : 0.0f;
                    square_sum = strata_ace_warp_sum_xor(square_sum);
                    const int lane = d % 32;
                    if (lane == 0) partials[d / 32] = square_sum;
                    BARRIER();
                    square_sum = (lane < (THREADS / 32)) ? partials[lane] : 0.0f;
                    square_sum = strata_ace_warp_sum_xor(square_sum);
                    const float scale = krsqrt(square_sum / (float)D + epsilon);
                    if (d < D) values[d] = scale * mean * gamma[d];
                    BARRIER();
                    if (d < D) {
                        const int b = pos / R;
                        const int rope_pos = (pos == 0) ? 0 : (pos_base + R * b);
                        float y = values[d];
                        if (d < ROT) {
                            const int pair = d % (ROT / 2);
                            float theta_extrap = (pos == 0) ? 0.0f : ((float)(mtab ? mtab[(size_t)rope_pos * 3 + (pair % 3)] : rope_pos) * powf(theta_scale, (float)pair));
                            const float theta_interp = freq_scale * theta_extrap;
                            float theta = theta_interp;
                            float mag = mscale;
                            if (ext_factor != 0.0f) {
                                const float span = corr_high - corr_low;
                                const float denom = (span > 0.001f) ? span : 0.001f;
                                float yy = ((float)pair - corr_low) / denom;
                                if (yy < 0.0f) yy = 0.0f; else if (yy > 1.0f) yy = 1.0f;
                                const float mix = (1.0f - yy) * ext_factor;
                                theta = theta_interp * (1.0f - mix) + theta_extrap * mix;
                                mag = mag * (1.0f + 0.1f * klog(1.0f / freq_scale));
                            }
                            const float cval = cosf(theta) * mag;
                            const float sval = sinf(theta) * mag;
                            const float a = values[pair];
                            const float z = values[pair + ROT / 2];
                            y = (d < ROT / 2) ? (a * cval - z * sval) : (a * sval + z * cval);
                        }
                        pooled[(size_t)b * D + d] = y;
                        if (pos == 0) dead[d] = y;
                        else {
                            const float dv = dead[d];
                            pooled[(size_t)(b + 1) * D + d] = dv;
                            (void)dv;
                        }
                        if (d == 0 && pos != 0) *block_pos = rope_pos;
                    }
                }
            }
            if (n_steps > 1) BARRIER();
        }
    }
)

ace_kernel_t strata_ace_get_append(void) { return _ace_get_ace_append(); }
ace_kernel_t strata_ace_get_append_first(void) { return _ace_get_ace_append_first(); }
ace_kernel_t strata_ace_get_append_blocks(void) { return _ace_get_ace_append_blocks(); }
ace_kernel_t strata_ace_get_append_layers(void) { return _ace_get_ace_append_layers(); }


ACE_KERNEL(ace_prefill_kv_append,
    void ace_prefill_kv_append(strata_ace_prefill_kv_append_args_t a) {
        const float* K = a.K;
        const float* V = a.V;
        long long pos0 = a.pos0;
        const int* table = a.table;
        long long page_size = a.page_size;
        unsigned short* k_pool = a.k_pool;
        unsigned short* v_pool = a.v_pool;
        signed char* k_q = a.k_q;
        signed char* v_q = a.v_q;
        unsigned short* k_scale = a.k_scale;
        unsigned short* v_scale = a.v_scale;
        unsigned short* host_k_pool = a.host_k_pool;
        unsigned short* host_v_pool = a.host_v_pool;
        signed char* host_k_q = a.host_k_q;
        signed char* host_v_q = a.host_v_q;
        unsigned short* host_k_scale = a.host_k_scale;
        unsigned short* host_v_scale = a.host_v_scale;
        unsigned short* stage_k_pool = a.stage_k_pool;
        unsigned short* stage_v_pool = a.stage_v_pool;
        signed char* stage_k_q = a.stage_k_q;
        signed char* stage_v_q = a.stage_v_q;
        unsigned short* stage_k_scale = a.stage_k_scale;
        unsigned short* stage_v_scale = a.stage_v_scale;
        long long ld_kv = a.ld_kv;
        int storage = a.storage;
        const long long t = BID_X;
        const int kvh = BID_Y;
        const int g = BID_Z >> 1;
        const int is_v = BID_Z & 1;
        const int d = g * 64 + LID_X;
        const float x = (is_v ? V : K)[t * ld_kv + (long long)kvh * 256 + d];
        const long long pos = pos0 + t;
        const long long page = table[pos / page_size];
        const long long row = (page * 2 + kvh) * page_size + (pos % page_size);
        const long long row_id = ((pos / page_size) * 2 + kvh) * page_size + (pos % page_size);
        if (k_pool != 0) {
            unsigned short h;
            if (storage == 2) {
                const unsigned int u = (unsigned int)__float_as_uint(x);
                h = (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
            } else {
                h = __half_as_ushort(__float2half_rn(x));
            }
            if (page >= 0) (is_v ? v_pool : k_pool)[row * 256 + d] = h;
            if (host_k_pool != 0) (is_v ? host_v_pool : host_k_pool)[row_id * 256 + d] = h;
            if (stage_k_pool != 0) (is_v ? stage_v_pool : stage_k_pool)[row_id * 256 + d] = h;
            return;
        }
        float amax = fabsf(x);
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o));
        ACE_SHARED(float, wm, 2);
        if ((LID_X & 31) == 0) wm[LID_X >> 5] = amax;
        BARRIER();
        amax = fmaxf(wm[0], wm[1]);
        const float denom = 127.0f;
        const unsigned short sb = __half_as_ushort(__float2half_rn(amax / denom));
        const float sf = __half2float(__ushort_as_half(sb));
        int q = 0;
        if (sf > 0.0f) { q = (int)__float2int_rn(x / sf); q = q < -127 ? -127 : (q > 127 ? 127 : q); }
        if (page >= 0) {
            (is_v ? v_q : k_q)[row * 256 + d] = (signed char)q;
            if (LID_X == 0) (is_v ? v_scale : k_scale)[row * 4 + g] = sb;
        }
        if (host_k_q != 0) {
            (is_v ? host_v_q : host_k_q)[row_id * 256 + d] = (signed char)q;
            if (LID_X == 0) (is_v ? host_v_scale : host_k_scale)[row_id * 4 + g] = sb;
        }
        if (stage_k_q != 0) {
            (is_v ? stage_v_q : stage_k_q)[row_id * 256 + d] = (signed char)q;
            if (LID_X == 0) (is_v ? stage_v_scale : stage_k_scale)[row_id * 4 + g] = sb;
        }
    }
)

ace_kernel_t strata_ace_get_prefill_kv_append(void) { return _ace_get_ace_prefill_kv_append(); }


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
                    atomicOr(&penal_bits[hrow[i] >> 5], 1u << (hrow[i] & 31));
            BARRIER();
        }
        float bv = __int_as_float(0xff800000);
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
            float ov = __shfl_down(bv, off);
            int oi = __shfl_down(best, off);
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
            float wv = lane < nw ? sv[lane] : __int_as_float(0xff800000);
            int wi = lane < nw ? si[lane] : a.n_vocab;
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down(wv, off);
                int oi = __shfl_down(wi, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) a.out[t] = (wi < a.n_vocab) ? wi : 0;
        }
    }
)

ace_kernel_t strata_ace_get_sampler_greedy(void) { return _ace_get_ace_sampler_greedy(); }
