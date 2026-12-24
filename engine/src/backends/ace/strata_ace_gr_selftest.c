/* strata_ace_gr_selftest.c - gr_* ACE_KERNEL 与宿主参考实现的一致性验证（CUDA/OpenCL）。
 * 覆盖 q4_lite 几何（N=2048, HC=4, LR=256, TM=0）与 flash_next 几何
 * （N=2560, HC=4, LR=320, TM=1），fuse=0/1、apply=0/1、T=1..2。
 * 宿主参考按原生内核的运算与归约顺序逐项复刻（exp/rsqrt 用宿主库函数，
 * 与 GPU __expf/rsqrtf 可能差 1-2 ULP，故按相对误差 1e-4 判定）。 */
#include "ace.h"
#include "ace_runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

extern ace_kernel_t strata_ace_get_gr_norm_split_fast(void);
extern ace_kernel_t strata_ace_get_gr_up_fast(void);
extern ace_kernel_t strata_ace_get_gr_down_split(void);
extern ace_kernel_t strata_ace_get_gr_down_finish(void);

typedef struct {
    const float* R[8];
    float* R_out[8];
    const float* bo_prev[8];
    const float* inj_prev[8];
    const float* w_norm[8];
    float* lo[8];
    float* rs[8];
    float* inject_out[8];
    float* mixed[8];
    unsigned char* q8_mixed[8];
    unsigned int* q8_cnt[8];
    int apply[8];
    float eps;
    const unsigned short* w_down;
    const unsigned short* w_up;
    const unsigned short* w_inject;
    const float* xn;
    int ntok;
    int fuse;
    int N;
    int HC;
    int LR;
    float* part;
} gr_t;

static float bf2f(unsigned short h) {
    unsigned int u = ((unsigned int)h) << 16;
    float f; memcpy(&f, &u, 4); return f;
}
static unsigned short f2bf(float f) {
    unsigned int u; memcpy(&u, &f, 4);
    return (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static float sig_(float x) { return 1.0f / (1.0f + expf(-x)); }

static float dot8_ref(const unsigned short* w, const float* x) {
    float acc = 0.0f;
    for (int i = 0; i < 8; ++i) acc = fmaf(bf2f(w[i]), x[i], acc);
    return acc;
}

/* 参考 gr_down_split：按原生 (sl, lane, q) 顺序计算 part[sl][k][row] */
static void ref_down_part(const gr_t* m, float* part, const float* xn) {
    const int N = m->N, HC = m->HC, LR = m->LR, D = N * HC;
    const int GS_S = D / 2048, GS_ROWS = LR + HC;
    for (int sl = 0; sl < GS_S; ++sl) {
        for (int k = 0; k < m->ntok; ++k) {
            for (int row = 0; row < GS_ROWS; ++row) {
                int inject = row >= LR;
                if (inject && !m->w_inject) continue;
                const unsigned short* wrow = inject ? (m->w_inject + (size_t)(row - LR) * D)
                                                    : (m->w_down + (size_t)row * D);
                float lane_s[64];
                for (int lane = 0; lane < 64; ++lane) {
                    float acc = 0.0f;
                    for (int q = 0; q < 4; ++q) {
                        const unsigned short* w = wrow + (size_t)sl * 2048 + (size_t)(lane + 64 * q) * 8;
                        const float* x = xn + (size_t)k * D + (size_t)sl * 2048 + (size_t)(lane + 64 * q) * 8;
                        acc += dot8_ref(w, x);
                    }
                    lane_s[lane] = acc;
                }
                /* 64-lane XOR 树：32,16,8,4,2,1（结果在 lane 0） */
                float a[64];
                memcpy(a, lane_s, sizeof(a));
                for (int off = 32; off > 0; off >>= 1)
                    for (int i = 0; i < off; ++i) a[i] = a[i] + a[i + off];
                part[((size_t)sl * 8 + k) * GS_ROWS + row] = a[0];
            }
        }
    }
}

/* 参考 gr_norm_split_fast：输出 rs[tok][c] 与 xn */
static void ref_norm(const gr_t* m, float* rs_out, float* xn) {
    const int N = m->N, HC = m->HC, D = N * HC;
    for (int tok = 0; tok < m->ntok; ++tok) {
        for (int c = 0; c < HC; ++c) {
            float gw = m->apply[tok] ? 2.0f * sig_(m->inj_prev[tok][c] / (float)HC) : 0.0f;
            double ss = 0.0;
            for (int d = 0; d < N; ++d) {
                int i = c * N + d;
                float r = m->R[tok][i];
                if (m->apply[tok]) r = fmaf(m->bo_prev[tok][d], gw, r);
                ss += (double)r * (double)r;
            }
            float rsc = (float)(1.0 / sqrt(ss / (double)N + (double)m->eps));
            rs_out[tok * HC + c] = rsc;
            for (int d = 0; d < N; ++d) {
                int i = c * N + d;
                float r = m->R[tok][i];
                if (m->apply[tok]) r = fmaf(m->bo_prev[tok][d], gw, r);
                xn[(size_t)tok * D + i] = (r * m->w_norm[tok][i]) * rsc;
            }
        }
    }
}

/* 参考 up 的 clean 版本：显式保存 g[k][c][d] 后按 c 升序求和 */
static void ref_up_clean(gr_t* m, const float* part, const float* lo_in, const float* rs_in) {
    const int N = m->N, HC = m->HC, LR = m->LR, D = N * HC;
    const int GS_S = D / 2048, GS_ROWS = LR + HC;
    const int TM = (LR / 8 - 32) / 8;
    float* lo = (float*)calloc((size_t)m->ntok * LR, 4);
    if (m->fuse) {
        for (int k = 0; k < m->ntok; ++k) {
            for (int r = 0; r < LR; ++r) {
                float s = 0.0f;
                for (int sl = 0; sl < GS_S; ++sl)
                    s += part[((size_t)sl * 8 + k) * GS_ROWS + r];
                float x = s / (float)HC;
                lo[k * LR + r] = x / (1.0f + expf(-x));
                m->lo[k][r] = lo[k * LR + r];
            }
            if (m->w_inject)
                for (int r = 0; r < HC; ++r) {
                    float s = 0.0f;
                    for (int sl = 0; sl < GS_S; ++sl)
                        s += part[((size_t)sl * 8 + k) * GS_ROWS + LR + r];
                    m->inject_out[k][r] = s;
                }
        }
    } else {
        memcpy(lo, lo_in, (size_t)m->ntok * LR * 4);
    }
    float* gbuf = (float*)calloc((size_t)m->ntok * HC * N, 4);
    for (int k = 0; k < m->ntok; ++k) {
        for (int c = 0; c < HC; ++c) {
            for (int d = 0; d < N; ++d) {
                int i = c * N + d;
                const unsigned short* wrow = m->w_up + (size_t)i * LR;
                float s_lane[8];
                for (int j = 0; j < 8; ++j) {
                    float qv[4];
                    for (int mm = 0; mm < 4; ++mm) {
                        int chunk = j + 8 * mm;
                        float a = 0.0f;
                        for (int e = 0; e < 8; ++e)
                            a = fmaf(bf2f(wrow[chunk * 8 + e]), lo[k * LR + chunk * 8 + e], a);
                        if (mm < TM) {
                            int tc = 32 + j + 8 * mm;
                            float b = 0.0f;
                            for (int e = 0; e < 8; ++e)
                                b = fmaf(bf2f(wrow[tc * 8 + e]), lo[k * LR + tc * 8 + e], b);
                            a += b;
                        }
                        qv[mm] = a;
                    }
                    s_lane[j] = (qv[0] + qv[2]) + (qv[1] + qv[3]);
                }
                float t1[8], t2[8], t3[8];
                for (int j = 0; j < 8; ++j) t1[j] = s_lane[j] + s_lane[j ^ 4];
                for (int j = 0; j < 8; ++j) t2[j] = t1[j] + t1[j ^ 2];
                for (int j = 0; j < 8; ++j) t3[j] = t2[j] + t2[j ^ 1];
                float mine = t3[0];
                float x0 = m->R[k][i];
                if (m->apply[k]) {
                    x0 = fmaf(m->bo_prev[k][d], 2.0f * sig_(m->inj_prev[k][c] / (float)HC), x0);
                    m->R_out[k][i] = x0;
                }
                float x = x0 * m->w_norm[k][i] * rs_in[k * HC + c];
                gbuf[(size_t)(k * HC + c) * N + d] = x * sig_(mine);
            }
        }
    }
    for (int k = 0; k < m->ntok; ++k)
        for (int d = 0; d < N; ++d) {
            float s = 0.0f;
            for (int c = 0; c < HC; ++c) s += gbuf[(size_t)(k * HC + c) * N + d];
            m->mixed[k][d] = s / (float)HC;
        }
    free(gbuf);
    free(lo);
}

static int close_enough(float a, float b, float* worst) {
    float d = fabsf(a - b);
    float r = d / (fabsf(b) + 1e-6f);
    if (r > *worst) *worst = r;
    return d <= 2e-5f + 2e-4f * fabsf(b);
}

static int run_geom(ace_device_t dev, int N, int HC, int LR, int T, int fuse, int apply,
                    int waves, int w_inj) {
    const int D = N * HC;
    const int GS_S = D / 2048, GS_ROWS = LR + HC;
    const int W9B = (GS_ROWS + waves - 1) / waves;
    const int UPM_BLOCKS = N / 16;
    const size_t wup_bytes = (size_t)D * LR * 2;
    const size_t wdn_bytes = (size_t)GS_ROWS * D * 2;

    float* R = (float*)calloc((size_t)T * D, 4);
    float* bo = (float*)calloc((size_t)T * N, 4);
    float* inj = (float*)calloc((size_t)T * HC, 4);
    float* wnorm = (float*)calloc((size_t)T * D, 4);
    unsigned short* wup = (unsigned short*)calloc(wup_bytes / 2, 2);
    unsigned short* wdn = (unsigned short*)calloc(wdn_bytes / 2, 2);
    unsigned short* winj = (unsigned short*)calloc((size_t)HC * D, 2);
    for (size_t i = 0; i < (size_t)T * D; ++i) R[i] = (float)((int)(i % 23) - 11) * 0.031f;
    for (size_t i = 0; i < (size_t)T * N; ++i) bo[i] = (float)((int)(i % 13) - 6) * 0.017f;
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < HC; ++c) inj[t * HC + c] = 0.1f * (float)(c + 1) - 0.05f * (float)t;
    for (size_t i = 0; i < (size_t)T * D; ++i) wnorm[i] = 0.75f + 0.01f * (float)(i % 17);
    for (size_t i = 0; i < wup_bytes / 2; ++i) wup[i] = f2bf((float)((int)(i % 29) - 14) * 0.003f);
    for (size_t i = 0; i < wdn_bytes / 2; ++i) wdn[i] = f2bf((float)((int)(i % 31) - 15) * 0.002f);
    for (size_t i = 0; i < (size_t)HC * D; ++i) winj[i] = f2bf((float)((int)(i % 19) - 9) * 0.004f);

    float* lo = (float*)calloc((size_t)T * LR, 4);
    float* rs = (float*)calloc((size_t)T * HC, 4);
    float* inje = (float*)calloc((size_t)T * HC, 4);
    float* mixed = (float*)calloc((size_t)T * N, 4);
    float* xn = (float*)calloc((size_t)T * D, 4);
    float* Rout = (float*)calloc((size_t)T * D, 4);
    float* part = (float*)calloc((size_t)GS_S * 8 * GS_ROWS, 4);

    ace_buffer_t bR, bRout, bbo, binj, bwn, bwdn, bwup, bwinj, blo, brs, binje, bmixed, bxn, bpart;
    ace_buffer_alloc(dev, (size_t)T * D * 4, &bR);
    ace_buffer_alloc(dev, (size_t)T * D * 4, &bRout);
    ace_buffer_alloc(dev, (size_t)T * N * 4, &bbo);
    ace_buffer_alloc(dev, (size_t)T * HC * 4, &binj);
    ace_buffer_alloc(dev, (size_t)T * D * 4, &bwn);
    ace_buffer_alloc(dev, wdn_bytes, &bwdn);
    ace_buffer_alloc(dev, wup_bytes, &bwup);
    ace_buffer_alloc(dev, (size_t)HC * D * 2, &bwinj);
    ace_buffer_alloc(dev, (size_t)T * LR * 4, &blo);
    ace_buffer_alloc(dev, (size_t)T * HC * 4, &brs);
    ace_buffer_alloc(dev, (size_t)T * HC * 4, &binje);
    ace_buffer_alloc(dev, (size_t)T * N * 4, &bmixed);
    ace_buffer_alloc(dev, (size_t)T * D * 4, &bxn);
    ace_buffer_alloc(dev, (size_t)GS_S * 8 * GS_ROWS * 4, &bpart);
    ace_buffer_write(bR, R, (size_t)T * D * 4);
    ace_buffer_write(bbo, bo, (size_t)T * N * 4);
    ace_buffer_write(binj, inj, (size_t)T * HC * 4);
    ace_buffer_write(bwn, wnorm, (size_t)T * D * 4);
    ace_buffer_write(bwdn, wdn, wdn_bytes);
    ace_buffer_write(bwup, wup, wup_bytes);
    ace_buffer_write(bwinj, winj, (size_t)HC * D * 2);
    ace_buffer_write(blo, lo, (size_t)T * LR * 4);
    ace_buffer_write(brs, rs, (size_t)T * HC * 4);
    ace_buffer_write(binje, inje, (size_t)T * HC * 4);
    ace_buffer_write(bmixed, mixed, (size_t)T * N * 4);
    ace_buffer_write(bxn, xn, (size_t)T * D * 4);

    void *dR, *dRout, *dbo, *dinj, *dwn, *dwdn, *dwup, *dwinj, *dlo, *drs, *dinje, *dmixed, *dxn, *dpart;
    ace_buffer_native_ptr(bR, &dR); ace_buffer_native_ptr(bRout, &dRout);
    ace_buffer_native_ptr(bbo, &dbo); ace_buffer_native_ptr(binj, &dinj);
    ace_buffer_native_ptr(bwn, &dwn); ace_buffer_native_ptr(bwdn, &dwdn);
    ace_buffer_native_ptr(bwup, &dwup); ace_buffer_native_ptr(bwinj, &dwinj);
    ace_buffer_native_ptr(blo, &dlo); ace_buffer_native_ptr(brs, &drs);
    ace_buffer_native_ptr(binje, &dinje); ace_buffer_native_ptr(bmixed, &dmixed);
    ace_buffer_native_ptr(bxn, &dxn); ace_buffer_native_ptr(bpart, &dpart);
    gr_t m;
    memset(&m, 0, sizeof(m));
    for (int t = 0; t < T; ++t) {
        m.R[t] = (const float*)dR + (size_t)t * D; m.R_out[t] = (float*)dRout + (size_t)t * D;
        m.bo_prev[t] = (const float*)dbo + (size_t)t * N; m.inj_prev[t] = (const float*)dinj + (size_t)t * HC;
        m.w_norm[t] = (const float*)dwn + (size_t)t * D;
        m.lo[t] = (float*)dlo + (size_t)t * LR; m.rs[t] = (float*)drs + (size_t)t * HC;
        m.inject_out[t] = (float*)dinje + (size_t)t * HC;
        m.mixed[t] = (float*)dmixed + (size_t)t * N; m.q8_mixed[t] = NULL; m.q8_cnt[t] = NULL; m.apply[t] = apply;
    }
    m.eps = 1e-6f; m.w_down = (const unsigned short*)dwdn; m.w_up = (const unsigned short*)dwup;
    m.w_inject = w_inj ? (const unsigned short*)dwinj : NULL;
    m.xn = (float*)dxn; m.ntok = T; m.fuse = fuse; m.N = N; m.HC = HC; m.LR = LR; m.part = (float*)dpart;

    ace_error_t e;
    /* 1) norm_split_fast: grid=(T, HC), block=256 */
    {
        ace_launch_config_t cfg = {0};
        cfg.grid[0] = (size_t)T; cfg.grid[1] = (size_t)HC; cfg.grid[2] = 1;
        cfg.block[0] = 256; cfg.block[1] = 1; cfg.block[2] = 1; cfg.dtype2 = ACE_DTYPE_AUTO;
        void* args[] = {&m}; int sizes[] = {(int)sizeof(m)};
        e = ace_kernel_launch(dev, strata_ace_get_gr_norm_split_fast(), ACE_DTYPE_FLOAT32, &cfg, args, sizes, 1);
        if (e != ACE_OK) { printf("gr_norm_split_fast launch err %s\n", ace_error_string(e)); return 1; }
    }
    ace_buffer_read(brs, rs, (size_t)T * HC * 4);
    ace_buffer_read(bxn, xn, (size_t)T * D * 4);

    float* rs_ref = (float*)calloc((size_t)T * HC, 4);
    float* xn_ref = (float*)calloc((size_t)T * D, 4);
    /* 宿主参考用的结构体：字段指向宿主数组（m 中为设备指针） */
    gr_t mh;
    memset(&mh, 0, sizeof(mh));
    for (int t = 0; t < T; ++t) {
        mh.R[t] = R + (size_t)t * D; mh.R_out[t] = Rout + (size_t)t * D;
        mh.bo_prev[t] = bo + (size_t)t * N; mh.inj_prev[t] = inj + (size_t)t * HC;
        mh.w_norm[t] = wnorm + (size_t)t * D; mh.lo[t] = lo + (size_t)t * LR;
        mh.rs[t] = rs + (size_t)t * HC; mh.inject_out[t] = inje + (size_t)t * HC;
        mh.mixed[t] = mixed + (size_t)t * N; mh.apply[t] = apply;
    }
    mh.eps = 1e-6f; mh.w_down = wdn; mh.w_up = wup; mh.w_inject = w_inj ? winj : NULL;
    mh.xn = xn; mh.ntok = T; mh.fuse = fuse; mh.N = N; mh.HC = HC; mh.LR = LR; mh.part = part;
    ref_norm(&mh, rs_ref, xn_ref);
    float worst = 0.0f; int bad = 0;
    for (int i = 0; i < T * HC; ++i)
        if (!close_enough(rs[i], rs_ref[i], &worst)) { if (bad < 3) printf("rs[%d] got %g want %g\n", i, rs[i], rs_ref[i]); bad++; }
    for (int i = 0; i < T * D; ++i)
        if (!close_enough(xn[i], xn_ref[i], &worst)) { if (bad < 3) printf("xn[%d] got %g want %g\n", i, xn[i], xn_ref[i]); bad++; }

    /* 2) down_split: grid=(ceil(GS_ROWS/waves), GS_S), block=waves*64。
     * ACE 内核直接从 xn 全局读取、不用动态共享内存（与网关 drop_shared 一致传 0）。 */
    {
        ace_launch_config_t cfg = {0};
        cfg.grid[0] = (size_t)W9B; cfg.grid[1] = (size_t)GS_S; cfg.grid[2] = 1;
        cfg.block[0] = (size_t)(waves * 64); cfg.block[1] = 1; cfg.block[2] = 1;
        cfg.shared_mem = 0; cfg.dtype2 = ACE_DTYPE_AUTO;
        void* args[] = {&m}; int sizes[] = {(int)sizeof(m)};
        e = ace_kernel_launch(dev, strata_ace_get_gr_down_split(), ACE_DTYPE_FLOAT32, &cfg, args, sizes, 1);
        if (e != ACE_OK) { printf("gr_down_split launch err %s\n", ace_error_string(e)); return 1; }
    }
    if (!fuse) {
        ace_launch_config_t cfg = {0};
        cfg.grid[0] = (size_t)((T * GS_ROWS + 255) / 256); cfg.grid[1] = 1; cfg.grid[2] = 1;
        cfg.block[0] = 256; cfg.block[1] = 1; cfg.block[2] = 1; cfg.dtype2 = ACE_DTYPE_AUTO;
        void* args[] = {&m}; int sizes[] = {(int)sizeof(m)};
        e = ace_kernel_launch(dev, strata_ace_get_gr_down_finish(), ACE_DTYPE_FLOAT32, &cfg, args, sizes, 1);
        if (e != ACE_OK) { printf("gr_down_finish launch err %s\n", ace_error_string(e)); return 1; }
    }
    /* 3) up_fast: grid=(UPM_BLOCKS), block=256 */
    {
        ace_launch_config_t cfg = {0};
        cfg.grid[0] = (size_t)UPM_BLOCKS; cfg.grid[1] = 1; cfg.grid[2] = 1;
        cfg.block[0] = 256; cfg.block[1] = 1; cfg.block[2] = 1; cfg.dtype2 = ACE_DTYPE_AUTO;
        void* args[] = {&m}; int sizes[] = {(int)sizeof(m)};
        e = ace_kernel_launch(dev, strata_ace_get_gr_up_fast(), ACE_DTYPE_FLOAT32, &cfg, args, sizes, 1);
        if (e != ACE_OK) { printf("gr_up_fast launch err %s\n", ace_error_string(e)); return 1; }
    }
    ace_buffer_read(bRout, Rout, (size_t)T * D * 4);
    ace_buffer_read(blo, lo, (size_t)T * LR * 4);
    ace_buffer_read(binje, inje, (size_t)T * HC * 4);
    ace_buffer_read(bmixed, mixed, (size_t)T * N * 4);

    /* 参考：由 GPU 的 xn 计算 down part，再算 up */
    float* part_ref = (float*)calloc((size_t)GS_S * 8 * GS_ROWS, 4);
    ref_down_part(&mh, part_ref, xn);
    float* lo_ref = (float*)calloc((size_t)T * LR, 4);
    float* inje_ref = (float*)calloc((size_t)T * HC, 4);
    float* mixed_ref = (float*)calloc((size_t)T * N, 4);
    float* rout_ref = (float*)calloc((size_t)T * D, 4);
    gr_t mref2 = mh;
    for (int t = 0; t < T; ++t) {
        mref2.lo[t] = lo_ref + (size_t)t * LR; mref2.inject_out[t] = inje_ref + (size_t)t * HC;
        mref2.mixed[t] = mixed_ref + (size_t)t * N; mref2.R_out[t] = rout_ref + (size_t)t * D;
    }
    ref_up_clean(&mref2, part_ref, lo, rs);

    if (fuse) {
        for (int i = 0; i < T * LR; ++i)
            if (!close_enough(lo[i], lo_ref[i], &worst)) { if (bad < 3) printf("lo[%d] got %g want %g\n", i, lo[i], lo_ref[i]); bad++; }
        for (int i = 0; i < T * HC; ++i)
            if (!close_enough(inje[i], inje_ref[i], &worst)) { if (bad < 3) printf("inject[%d] got %g want %g\n", i, inje[i], inje_ref[i]); bad++; }
    }
    if (apply)
        for (int i = 0; i < T * D; ++i)
            if (!close_enough(Rout[i], rout_ref[i], &worst)) { if (bad < 3) printf("R_out[%d] got %g want %g\n", i, Rout[i], rout_ref[i]); bad++; }
    for (int i = 0; i < T * N; ++i)
        if (!close_enough(mixed[i], mixed_ref[i], &worst)) { if (bad < 3) printf("mixed[%d] got %g want %g\n", i, mixed[i], mixed_ref[i]); bad++; }

    printf("gr N=%d HC=%d LR=%d T=%d fuse=%d apply=%d waves=%d winj=%d: %s (worst rel %.2e)\n",
           N, HC, LR, T, fuse, apply, waves, w_inj, bad ? "FAIL" : "PASS", worst);

    ace_buffer_free(bR); ace_buffer_free(bRout); ace_buffer_free(bbo); ace_buffer_free(binj);
    ace_buffer_free(bwn); ace_buffer_free(bwdn); ace_buffer_free(bwup); ace_buffer_free(bwinj);
    ace_buffer_free(blo); ace_buffer_free(brs); ace_buffer_free(binje); ace_buffer_free(bmixed);
    ace_buffer_free(bxn); ace_buffer_free(bpart);
    free(R); free(bo); free(inj); free(wnorm); free(wup); free(wdn); free(winj);
    free(lo); free(rs); free(inje); free(mixed); free(xn); free(Rout); free(part);
    free(rs_ref); free(xn_ref); free(part_ref); free(lo_ref); free(inje_ref); free(mixed_ref); free(rout_ref);
    return bad != 0;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    ace_device_t dev = NULL;
    /* 设备选择：STRATA_ACE_SELFTEST_DEVICE=h* 强制 HIP（gfx906 迁移目标）；
     * 默认 CUDA 优先、失败回退 HIP（远端 CUDA 机器行为不变） */
    const char* sd = getenv("STRATA_ACE_SELFTEST_DEVICE");
    const int force_hip = sd && sd[0] == 'h';
    ace_error_t e = ace_device_get(force_hip ? ACE_DEVICE_HIP : ACE_DEVICE_CUDA, 0, &dev);
    if (e != ACE_OK) e = ace_device_get(force_hip ? ACE_DEVICE_CUDA : ACE_DEVICE_HIP, 0, &dev);
    if (e != ACE_OK) { printf("no device: %s\n", ace_error_string(e)); return 2; }
    int bad = 0;
    /* q4_lite: N=2048, HC=4, LR=256 (TM=0) */
    bad |= run_geom(dev, 2048, 4, 256, 1, 1, 0, 9, 1);
    bad |= run_geom(dev, 2048, 4, 256, 2, 1, 1, 9, 1);
    bad |= run_geom(dev, 2048, 4, 256, 2, 0, 0, 9, 1);
    /* flash_next: N=2560, HC=4, LR=320 (TM=1) */
    bad |= run_geom(dev, 2560, 4, 320, 2, 1, 1, 9, 1);
    /* 窗口上界 T=8、WAVES=8、无 inject 行（最终 mixer）、LR=384/512 尾块 */
    bad |= run_geom(dev, 2048, 4, 256, 8, 1, 1, 9, 1);
    bad |= run_geom(dev, 2048, 4, 256, 4, 1, 1, 8, 0);
    bad |= run_geom(dev, 2560, 4, 384, 3, 1, 1, 9, 1);
    bad |= run_geom(dev, 2560, 4, 512, 2, 0, 1, 8, 0);
    return bad;
}
