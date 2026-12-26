/* strata_ace_moe_selftest.c - MoE K-quant ACE_KERNEL 与宿主精确参考的一致性验证（CUDA）。
 *
 * 覆盖：
 *   ace_native_gu_kq        native_gu_kernel<12/13>（Q4_K / Q5_K gate/up）
 *   ace_native_down_kq      native_down_kernel<13/12>（row_dot 路径）
 *   ace_native_down_multi_kq native_down_multi_kernel<14/13,...> 通用分支（Q6_K 等）
 *   ace_native_gu_iq4xs     native_gu_kernel<23> / native_gu_lds_kernel<23,1,*>（IQ4_XS）
 *   ace_native_down_lds_kq  native_down_lds_kernel<12/13/14>（gfx906 默认 LDS 布局）
 * 宿主参考严格按原生的点积表达式、lane 分块（k = lane; k += 32）与 32-lane XOR
 * 树归约顺序计算，并使用 fmaf 对应 NVRTC 默认的 FMA 收缩。判定按相对误差 <= 1e-6
 * 且最大 ULP 差 <= 4。另用多余哨兵行检查内核不越界写输出。 */
#include "ace.h"
#include "ace_runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

extern ace_kernel_t strata_ace_get_native_gu_kq(void);
extern ace_kernel_t strata_ace_get_native_down_kq(void);
extern ace_kernel_t strata_ace_get_native_down_multi_kq(void);
extern ace_kernel_t strata_ace_get_native_gu_iq4xs(void);
extern ace_kernel_t strata_ace_get_native_down_lds_kq(void);

typedef struct {
    int gu_type, d_type;
    long long n_embd, n_ff;
    unsigned long long gu_row, d_row, up_off, down_off, bytes, tail_off;
    int had_block, gu_nib;
    const float* d_signs;
} nel_t;

/* 镜像内核 strata_ace_gu_iq_t / strata_ace_dn_lds_t 的嵌套布局：
 * 内层 base 与 strata_ace_gu_t / strata_ace_dn_t 同构（尾部 int 后有 4B 对齐空隙），
 * rpb 必须落在内层 base 的 sizeof 处，而非扁平结构里 tg/td 后的 4B 空隙。 */
typedef struct {
    const unsigned long long* grp_ptr;
    const int* grp_start;
    const int* n_groups;
    const int* ent_tok;
    const unsigned char* xq;
    float* gate;
    float* up;
    nel_t L;
    int tg;
} gu_base_t;
typedef struct { gu_base_t base; int rpb; } gu_args_t;
_Static_assert(sizeof(gu_base_t) == 152 && sizeof(gu_args_t) == 160,
               "gu_args_t must mirror strata_ace_gu_iq_t ABI");

typedef struct {
    const unsigned long long* grp_ptr;
    const int* grp_start;
    const int* n_groups;
    const int* ent_dst;
    const unsigned char* hq;
    float* out;
    nel_t L;
    int td;
} dn_base_t;
typedef struct { dn_base_t base; int rpb; } dn_args_t;
_Static_assert(sizeof(dn_base_t) == 144 && sizeof(dn_args_t) == 152,
               "dn_args_t must mirror strata_ace_dn_lds_t ABI");

static unsigned int lcg_state = 12345u;
static unsigned int rnd_u32(void) {
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return lcg_state;
}

/* 精确 half -> float */
static float half_to_f32(unsigned short h) {
    unsigned int sign = (unsigned int)(h & 0x8000u) << 16;
    unsigned int exp = (h >> 10) & 0x1fu;
    unsigned int mant = h & 0x3ffu;
    unsigned int u;
    if (exp == 0) {
        if (mant == 0) { float r; memcpy(&r, &sign, 4); return r; }
        /* 次正规数：归一化 */
        int e = -14;
        while (!(mant & 0x400u)) { mant <<= 1; e--; }
        mant &= 0x3ffu;
        u = sign | (unsigned int)(e + 127) << 23 | (mant << 13);
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp - 15 + 127) & 0xffu) << 23 | (mant << 13);
    }
    float r; memcpy(&r, &u, 4); return r;
}

static unsigned short f32_to_half(float f) {
    unsigned int u; memcpy(&u, &f, 4);
    unsigned int sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xffu) - 127 + 15;
    unsigned int mant = u & 0x7fffffu;
    if (exp <= 0) return (unsigned short)sign;
    if (exp >= 31) return (unsigned short)(sign | 0x7c00u);
    return (unsigned short)(sign | ((unsigned int)exp << 10) | (mant >> 13));
}

static unsigned int ld_u32(const unsigned char* p) {
    return (unsigned int)p[0] | ((unsigned int)p[1] << 8) |
           ((unsigned int)p[2] << 16) | ((unsigned int)p[3] << 24);
}
static unsigned short ld_u16(const unsigned char* p) {
    return (unsigned short)((unsigned int)p[0] | ((unsigned int)p[1] << 8));
}

static int ref_dp4a(int a, int b, int acc) {
    int r = acc;
    for (int i = 0; i < 4; ++i) {
        int va = (a >> (8 * i)) & 0xff, vb = (b >> (8 * i)) & 0xff;
        if (va >= 128) va -= 256;
        if (vb >= 128) vb -= 256;
        r += va * vb;
    }
    return r;
}
static int ref_bytesum2(int a, int b) {
    return ref_dp4a(0x01010101, a, ref_dp4a(0x01010101, b, 0));
}
static int ref_vsubss4(int a, int b) {
    unsigned int r = 0;
    for (int i = 0; i < 4; ++i) {
        int d = ((a >> (8 * i)) & 0xff) - ((b >> (8 * i)) & 0xff);
        if (d > 127) d = 127;
        if (d < -128) d = -128;
        r |= ((unsigned int)d & 0xffu) << (8 * i);
    }
    return (int)r;
}
static void ref_k_scale_min(const unsigned char* s8, int bq8_offset, unsigned char* aux) {
    unsigned int j = (unsigned int)(bq8_offset / 2), jm = j & 1u;
    unsigned int s0 = ld_u16(s8 + 2 * jm), s2 = ld_u16(s8 + 2 * (jm + 2)), s4 = ld_u16(s8 + 2 * (jm + 4));
    unsigned int hi = (j >= 2u) ? 0xffffffffu : 0u;
    unsigned int a0 = ((s0 & 0x3f3fu) & ~hi) | (((s4 & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi);
    unsigned int a1 = ((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi);
    aux[0] = (unsigned char)(a0 & 0xffu); aux[1] = (unsigned char)((a0 >> 8) & 0xffu);
    aux[2] = (unsigned char)(a1 & 0xffu); aux[3] = (unsigned char)((a1 >> 8) & 0xffu);
}

static float ref_dot_q4k(const unsigned char* row, const unsigned char* xq, int kbx, int iqs) {
    const unsigned char* b = row + (size_t)kbx * 144;
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int qoff = 16 * bq8_offset + 4 * ((iqs / 2) % 4);
    const int j = (iqs / 2) % 4;
    int v[2], u[4];
    unsigned char aux[4];
    float d8[2];
    v[0] = (int)ld_u32(b + 16 + qoff);
    v[1] = (int)ld_u32(b + 16 + qoff + 16);
    ref_k_scale_min(b + 4, bq8_offset, aux);
    for (int i = 0; i < 2; ++i) {
        const unsigned char* q8 = xq + (size_t)(kbx * 8 + bq8_offset + i) * 36;
        d8[i] = half_to_f32(ld_u16(q8));
        u[2 * i + 0] = (int)ld_u32(q8 + 4 + 4 * j);
        u[2 * i + 1] = (int)ld_u32(q8 + 4 + 4 * (j + 4));
    }
    float sumf_d = 0.0f, sumf_m = 0.0f;
    for (int i = 0; i < 2; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;
        const int dot1 = ref_dp4a(v1i, u[2 * i + 1], ref_dp4a(v0i, u[2 * i + 0], 0));
        const int dot2 = ref_bytesum2(u[2 * i + 1], u[2 * i + 0]);
        sumf_d = fmaf(d8[i], (float)(dot1 * (int)aux[i]), sumf_d);
        sumf_m = fmaf(d8[i], (float)(dot2 * (int)aux[2 + i]), sumf_m);
    }
    const float d = half_to_f32(ld_u16(b)), dmin = half_to_f32(ld_u16(b + 2));
    return fmaf(d, sumf_d, -(dmin * sumf_m));
}

static float ref_dot_q5k(const unsigned char* row, const unsigned char* xq, int kbx, int iqs) {
    const unsigned char* b = row + (size_t)kbx * 176;
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int j = (iqs / 2) % 4;
    const int qoff = 16 * bq8_offset + 4 * j, hoff = 4 * j;
    int vl[2], vh[2], u[4];
    unsigned char aux[4];
    float d8[2];
    vl[0] = (int)ld_u32(b + 48 + qoff);
    vl[1] = (int)ld_u32(b + 48 + qoff + 16);
    vh[0] = (int)(ld_u32(b + 16 + hoff) >> bq8_offset);
    vh[1] = (int)(ld_u32(b + 16 + hoff + 16) >> bq8_offset);
    ref_k_scale_min(b + 4, bq8_offset, aux);
    for (int i = 0; i < 2; ++i) {
        const unsigned char* q8 = xq + (size_t)(kbx * 8 + bq8_offset + i) * 36;
        d8[i] = half_to_f32(ld_u16(q8));
        u[2 * i + 0] = (int)ld_u32(q8 + 4 + 4 * j);
        u[2 * i + 1] = (int)ld_u32(q8 + 4 + 4 * (j + 4));
    }
    float sumf_d = 0.0f, sumf_m = 0.0f;
    for (int i = 0; i < 2; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i, v1i = vl1i | vh1i;
        const int dot1 = ref_dp4a(v0i, u[2 * i + 0], ref_dp4a(v1i, u[2 * i + 1], 0));
        const int dot2 = ref_bytesum2(u[2 * i + 0], u[2 * i + 1]);
        sumf_d = fmaf(d8[i], (float)(dot1 * (int)aux[i]), sumf_d);
        sumf_m = fmaf(d8[i], (float)(dot2 * (int)aux[2 + i]), sumf_m);
    }
    const float d = half_to_f32(ld_u16(b)), dmin = half_to_f32(ld_u16(b + 2));
    return fmaf(d, sumf_d, -(dmin * sumf_m));
}

static float ref_dot_q6k(const unsigned char* row, const unsigned char* xq, int kbx, int iqs) {
    const unsigned char* b = row + (size_t)kbx * 210;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int vl = (int)ld_u32(b + 4 * iqs);
    const int vh = (int)(ld_u32(b + 128 + 4 * (8 * (iqs / 16) + iqs % 8)) >> vh_shift);
    const unsigned char* scales = b + 192 + scale_offset;
    int vi[2], sc[2];
    for (int i = 0; i < 2; ++i) {
        sc[i] = (int)(signed char)scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        vi[i] = ref_vsubss4(vil | vih, 0x20202020);
    }
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    float sumf = 0.0f;
    for (int i = 0; i < 2; ++i) {
        const unsigned char* q8 = xq + (size_t)(kbx * 8 + bq8_offset + 2 * i) * 36;
        const int u = (int)ld_u32(q8 + 4 + 4 * (iqs % 8));
        const float d8 = half_to_f32(ld_u16(q8));
        sumf = fmaf(d8, (float)(ref_dp4a(vi[i], u, 0) * sc[i]), sumf);
    }
    return half_to_f32(ld_u16(b + 208)) * sumf;
}

/* 32-lane XOR 树归约：模拟每 lane 部分和经 16,8,4,2,1 折叠后的结果 */
static float ref_warp_sum32(float partial[32]) {
    float a[32], b[32];
    for (int i = 0; i < 32; ++i) a[i] = partial[i];
    for (int off = 16; off > 0; off >>= 1) {
        for (int i = 0; i < 32; ++i) b[i] = a[i] + a[i ^ off];
        memcpy(a, b, sizeof(a));
    }
    return a[0];
}

static float ref_row_dot(const unsigned char* row, const unsigned char* x, int nb, int ty) {
    const int ipb = (ty == 14) ? 32 : 16, step = (ty == 14) ? 1 : 2;
    float a[32];
    for (int lane = 0; lane < 32; ++lane) {
        float s = 0.0f;
        for (int k = lane; k < nb * ipb; k += 32) {
            const int kbx = k / ipb, iqs = step * (k % ipb);
            if (ty == 12) s += ref_dot_q4k(row, x, kbx, iqs);
            else if (ty == 13) s += ref_dot_q5k(row, x, kbx, iqs);
            else s += ref_dot_q6k(row, x, kbx, iqs);
        }
        a[lane] = s;
    }
    return ref_warp_sum32(a);
}

/* IQ4_XS：block_iq4_xs 136B（d@0, scales_h@2, scales_l@4, qs@8）独立 CPU 参考，
 * 依 strata/artifact/dequant.hpp 的布局与 kvalues_iq4nl 查表，逐位对应
 * vec_dot_iq4_xs_q8_1 的 dp4a 顺序。 */
static const int ref_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                  1, 13, 25, 38, 53, 69, 89, 113};
static int ref_pack_iq4xs(unsigned int a, int odd) {
    int r = 0;
    for (int k = 0; k < 4; ++k) {
        int byte = (int)((a >> (8 * k)) & 0xffu);
        int idx = odd ? ((byte >> 4) & 15) : (byte & 15);
        r |= (ref_iq4nl[idx] & 0xff) << (8 * k);
    }
    return r;
}
/* 依原生 vec_dot_iq4_xs_q8_1 + nvcc 默认 --fmad=true：外层 s += d * (float)sumi
 * 会被融合为 fmaf(d, (float)sumi, s)，故参考以 fmaf 累加器形式逐项模拟。 */
static void ref_dot_iq4xs(const unsigned char* row, const unsigned char* xq,
                          int kbx, int iqs, float* acc) {
    const unsigned char* b = row + (size_t)kbx * 136;
    const unsigned char* q = b + 8 + 4 * iqs;
    const unsigned char* q8blk = xq + (size_t)(kbx * 8 + iqs / 4) * 36;
    int sumi = 0;
    for (int j = 0; j < 4; ++j) {
        unsigned int a = (unsigned int)ld_u32(q + 4 * j);
        int vx = ref_pack_iq4xs(a, 0);
        int vy = ref_pack_iq4xs(a, 1);
        int u0 = (int)ld_u32(q8blk + 4 + 4 * j);
        int u1 = (int)ld_u32(q8blk + 4 + 4 * (j + 4));
        sumi = ref_dp4a(vx, u0, sumi);
        sumi = ref_dp4a(vy, u1, sumi);
    }
    int scales_h = (int)ld_u16(b + 2);
    int ls = (((int)b[4 + iqs / 8] >> (iqs & 4)) & 15) | (((scales_h >> (iqs / 2)) & 3) << 4);
    sumi *= ls - 32;
    float d = half_to_f32((unsigned short)ld_u16(b)) * half_to_f32((unsigned short)ld_u16(q8blk));
    *acc = fmaf(d, (float)sumi, *acc);
}

static float ref_row_dot_iq4xs(const unsigned char* row, const unsigned char* x, int nb) {
    float a[32];
    for (int lane = 0; lane < 32; ++lane) {
        float s = 0.0f;
        for (int k = lane; k < nb * 8; k += 32) {
            const int kbx = k / 8, iqs = 4 * (k % 8);
            ref_dot_iq4xs(row, x, kbx, iqs, &s);
        }
        a[lane] = s;
    }
    return ref_warp_sum32(a);
}

static void fill_weights(unsigned char* p, size_t bytes, int block_bytes, int ty) {
    for (size_t i = 0; i < bytes; ++i) p[i] = (unsigned char)(rnd_u32() & 0xffu);
    size_t nb = bytes / (size_t)block_bytes;
    for (size_t b = 0; b < nb; ++b) {
        unsigned char* q = p + b * (size_t)block_bytes;
        if (ty == 12 || ty == 13) {
            unsigned short d = f32_to_half(0.004f + 0.00001f * (float)(rnd_u32() % 200u));
            unsigned short dm = f32_to_half(0.002f + 0.00001f * (float)(rnd_u32() % 150u));
            memcpy(q, &d, 2); memcpy(q + 2, &dm, 2);
        } else if (ty == 14) {
            unsigned short d = f32_to_half(0.005f + 0.00001f * (float)(rnd_u32() % 200u));
            memcpy(q + 208, &d, 2);
        } else if (ty == 23) {
            unsigned short d = f32_to_half(0.004f + 0.00001f * (float)(rnd_u32() % 200u));
            unsigned short sh = (unsigned short)(rnd_u32() % 4096u);
            memcpy(q, &d, 2); memcpy(q + 2, &sh, 2);
            for (int i = 0; i < 4; ++i) q[4 + i] = (unsigned char)(rnd_u32() % 64u);
        }
    }
}

static void fill_q81(unsigned char* p, size_t blocks) {
    for (size_t b = 0; b < blocks; ++b) {
        unsigned char* q = p + b * 36;
        for (int i = 4; i < 36; ++i) { int v = (int)(rnd_u32() % 255u) - 127; q[i] = (unsigned char)(signed char)v; }
        unsigned short d = f32_to_half(0.01f + 0.0001f * (float)(rnd_u32() % 100u));
        unsigned short s = 0;
        memcpy(q, &d, 2); memcpy(q + 2, &s, 2);
    }
}

typedef struct { ace_buffer_t buf; void* dev; } devbuf_t;

static devbuf_t db_alloc(ace_device_t dev, const void* host, size_t bytes) {
    devbuf_t r; r.buf = NULL; r.dev = NULL;
    if (ace_buffer_alloc(dev, bytes, &r.buf) != ACE_OK) return r;
    if (host) ace_buffer_write(r.buf, host, bytes);
    ace_buffer_native_ptr(r.buf, &r.dev);
    return r;
}
static void db_free(devbuf_t* b) { if (b->buf) ace_buffer_free(b->buf); b->buf = NULL; }

static int ulp_dist(float a, float b) {
    int32_t ia, ib;
    memcpy(&ia, &a, 4); memcpy(&ib, &b, 4);
    long long ka = (ia < 0) ? -(long long)(ia & 0x7fffffff) : (long long)ia;
    long long kb = (ib < 0) ? -(long long)(ib & 0x7fffffff) : (long long)ib;
    long long d = ka - kb;
    return (int)(d < 0 ? -d : d);
}
static int cmp_vals(const float* got, const float* ref, size_t n, float tol, float* max_rel, int* max_ulp, size_t* n_diff) {
    int bad = 0, worst_ulp = 0; float worst = 0.0f; size_t nd = 0;
    for (size_t i = 0; i < n; ++i) {
        if (got[i] != ref[i]) {
            if (nd < 3) {
                unsigned int ga, rb;
                memcpy(&ga, &got[i], 4); memcpy(&rb, &ref[i], 4);
                printf("    mismatch[%zu]: got=%g (0x%08x) ref=%g (0x%08x)\n", i, (double)got[i], ga, (double)ref[i], rb);
            }
            int u = ulp_dist(got[i], ref[i]);
            if (u > 0) nd++;
            if (u > worst_ulp) worst_ulp = u;
            float d = fabsf(got[i] - ref[i]);
            float rel = d / (fabsf(ref[i]) > 1e-30f ? fabsf(ref[i]) : 1e-30f);
            if (!(rel <= tol)) bad++;
            if (rel > worst) worst = rel;
        }
    }
    *max_rel = worst; *max_ulp = worst_ulp; *n_diff = nd;
    return bad;
}

/* mode: 0 = native_gu_kernel, 1 = native_down_kernel, 2 = native_down_multi_kernel,
 *       3 = native_gu_iq4xs (rpb=64), 4 = native_down_lds_kq (rpb=64) */
static int run_case(ace_device_t dev, int mode, int ty, long long N, long long nff, int gy, float tol, float* worst_rel) {
    const int ng = 7;
    const int counts[7] = {1, 3, 7, 2, 5, 4, 6};
    const int extra_rows = 3;
    int grp_start[8];
    int total_e = 0;
    for (int g = 0; g < ng; ++g) { grp_start[g] = total_e; total_e += counts[g]; }
    grp_start[ng] = total_e;
    const int cap_entries = total_e + extra_rows;

    int ent_tok[64], ent_dst[64];
    for (int e = 0; e < cap_entries; ++e) { ent_tok[e] = e; ent_dst[e] = e; }
    for (int e = cap_entries - 1; e > 0; --e) {
        int j = (int)(rnd_u32() % (unsigned)(e + 1));
        int t = ent_tok[e]; ent_tok[e] = ent_tok[j]; ent_tok[j] = t;
    }
    for (int e = cap_entries - 1; e > 0; --e) {
        int j = (int)(rnd_u32() % (unsigned)(e + 1));
        int t = ent_dst[e]; ent_dst[e] = ent_dst[j]; ent_dst[j] = t;
    }

    const int gu_wblk = (ty == 23) ? 136 : (ty == 12 ? 144 : 176);
    const int gu_block = (int)((N / 256) * gu_wblk);
    const size_t gu_row = (size_t)gu_block;
    const size_t d_row = (size_t)(nff / 256) * (size_t)(ty == 14 ? 210 : (ty == 13 ? 176 : 144));
    const size_t up_off = (size_t)nff * gu_row;
    const size_t down_off = up_off + (size_t)nff * gu_row;
    const bool gu_mode = (mode == 0 || mode == 3);
    const size_t blob_bytes = gu_mode ? (up_off + (size_t)nff * gu_row) : (down_off + (size_t)N * d_row);

    unsigned char* blob_h[7];
    devbuf_t blobs[7];
    unsigned long long blob_ptrs[7];
    for (int g = 0; g < ng; ++g) {
        blob_h[g] = (unsigned char*)calloc(1, blob_bytes);
        if (gu_mode) {
            fill_weights(blob_h[g], (size_t)nff * gu_row, gu_wblk, ty);
            fill_weights(blob_h[g] + up_off, (size_t)nff * gu_row, gu_wblk, ty);
        } else {
            const int wblk = (ty == 14) ? 210 : (ty == 13 ? 176 : 144);
            fill_weights(blob_h[g] + down_off, (size_t)N * d_row, wblk, ty);
        }
        blobs[g] = db_alloc(dev, blob_h[g], blob_bytes);
        blob_ptrs[g] = (unsigned long long)(size_t)blobs[g].dev;
    }

    const size_t x_blocks = (size_t)(gu_mode ? (N / 32) : (nff / 32));
    const size_t xrow_bytes = x_blocks * 36;
    unsigned char* x_h = (unsigned char*)malloc(xrow_bytes * (size_t)cap_entries);
    fill_q81(x_h, x_blocks * (size_t)cap_entries);
    devbuf_t x_d = db_alloc(dev, x_h, xrow_bytes * (size_t)cap_entries);
    devbuf_t ptr_d = db_alloc(dev, blob_ptrs, sizeof(blob_ptrs));
    devbuf_t gs_d = db_alloc(dev, grp_start, sizeof(grp_start));
    int ng_v = ng;
    devbuf_t ng_d = db_alloc(dev, &ng_v, sizeof(int));
    devbuf_t tok_d = db_alloc(dev, gu_mode ? ent_tok : ent_dst, sizeof(int) * (size_t)cap_entries);

    nel_t L; memset(&L, 0, sizeof(L));
    L.gu_type = gu_mode ? ty : 12;
    L.d_type = gu_mode ? 13 : ty;
    L.n_embd = N; L.n_ff = nff;
    L.gu_row = gu_row; L.d_row = d_row;
    L.up_off = up_off; L.down_off = down_off; L.bytes = blob_bytes;

    const float sentinel = -777.0f;
    ace_error_t e = ACE_OK;
    int bad = 0, extra_written = 0, unwritten = 0, max_ulp = 0; float max_rel = 0.0f;

    if (gu_mode) {
        const size_t n = (size_t)cap_entries * (size_t)nff;
        float* h0 = (float*)malloc(n * 4);
        for (size_t i = 0; i < n; ++i) h0[i] = sentinel;
        devbuf_t gate_d = db_alloc(dev, h0, n * 4), up_d = db_alloc(dev, h0, n * 4);
        gu_args_t m; memset(&m, 0, sizeof(m));
        m.base.grp_ptr = (const unsigned long long*)ptr_d.dev; m.base.grp_start = (const int*)gs_d.dev;
        m.base.n_groups = (const int*)ng_d.dev; m.base.ent_tok = (const int*)tok_d.dev;
        m.base.xq = (const unsigned char*)x_d.dev; m.base.gate = (float*)gate_d.dev; m.base.up = (float*)up_d.dev;
        m.base.L = L; m.base.tg = ty; m.rpb = (mode == 3) ? 64 : 8;
        ace_launch_config_t cfg = {0};
        cfg.grid[0] = (size_t)((2 * nff + m.rpb - 1) / m.rpb); cfg.grid[1] = (size_t)gy; cfg.grid[2] = 1;
        cfg.block[0] = 256; cfg.block[1] = 1; cfg.block[2] = 1; cfg.dtype2 = ACE_DTYPE_AUTO;
        void* args[] = {&m}; int sizes[] = {(int)sizeof(m)};
        ace_kernel_t k = (mode == 3) ? strata_ace_get_native_gu_iq4xs() : strata_ace_get_native_gu_kq();
        e = ace_kernel_launch(dev, k, ACE_DTYPE_FLOAT32, &cfg, args, sizes, 1);
        if (e != ACE_OK) { printf("gu launch err: %s\n", ace_error_string(e)); bad = 1; }
        float *gate = (float*)malloc(n * 4), *up = (float*)malloc(n * 4);
        float *gate_ref = (float*)malloc(n * 4), *up_ref = (float*)malloc(n * 4);
        for (size_t i = 0; i < n; ++i) { gate_ref[i] = sentinel; up_ref[i] = sentinel; }
        ace_buffer_read(gate_d.buf, gate, n * 4);
        ace_buffer_read(up_d.buf, up, n * 4);
        const size_t nb = (size_t)(N / 256);
        const size_t xstride_b = (size_t)(N / 32) * 36;
        const int ipb = (ty == 23) ? 8 : 16, step = (ty == 23) ? 4 : 2;
        for (int g = 0; g < ng; ++g)
            for (int ei = grp_start[g]; ei < grp_start[g + 1]; ++ei) {
                const unsigned char* x = x_h + (size_t)ent_tok[ei] * xstride_b;
                for (int r = 0; r < nff; ++r) {
                    const unsigned char* wrg = blob_h[g] + (size_t)r * gu_row;
                    const unsigned char* wru = blob_h[g] + up_off + (size_t)r * gu_row;
                    float pg[32], pu[32];
                    for (int lane = 0; lane < 32; ++lane) {
                        float sg = 0.0f, su = 0.0f;
                        for (int k = lane; k < (int)(nb * ipb); k += 32) {
                            const int kbx = k / ipb, iqs = step * (k % ipb);
                            if (ty == 23) {
                                ref_dot_iq4xs(wrg, x, kbx, iqs, &sg);
                                ref_dot_iq4xs(wru, x, kbx, iqs, &su);
                            } else if (ty == 12) {
                                sg += ref_dot_q4k(wrg, x, kbx, iqs);
                                su += ref_dot_q4k(wru, x, kbx, iqs);
                            } else {
                                sg += ref_dot_q5k(wrg, x, kbx, iqs);
                                su += ref_dot_q5k(wru, x, kbx, iqs);
                            }
                        }
                        pg[lane] = sg; pu[lane] = su;
                    }
                    gate_ref[(size_t)ei * nff + r] = ref_warp_sum32(pg);
                    up_ref[(size_t)ei * nff + r] = ref_warp_sum32(pu);
                }
            }
        float *g_sel = (float*)malloc(n * 4), *u_sel = (float*)malloc(n * 4);
        float *gr_sel = (float*)malloc(n * 4), *ur_sel = (float*)malloc(n * 4);
        size_t nv = 0;
        for (int g = 0; g < ng; ++g)
            for (int ei = grp_start[g]; ei < grp_start[g + 1]; ++ei)
                for (int r = 0; r < nff; ++r) {
                    size_t i = (size_t)ei * nff + r;
                    if (gate[i] == sentinel || up[i] == sentinel) unwritten++;
                    g_sel[nv] = gate[i]; u_sel[nv] = up[i];
                    gr_sel[nv] = gate_ref[i]; ur_sel[nv] = up_ref[i]; nv++;
                }
        size_t nd_g, nd_u; float re_g, re_u; int ug, uu;
        bad += cmp_vals(g_sel, gr_sel, nv, tol, &re_g, &ug, &nd_g);
        bad += cmp_vals(u_sel, ur_sel, nv, tol, &re_u, &uu, &nd_u);
        max_rel = re_g > re_u ? re_g : re_u; max_ulp = ug > uu ? ug : uu;
        for (int ei = total_e; ei < cap_entries; ++ei)
            for (int r = 0; r < nff; ++r)
                if (gate[(size_t)ei * nff + r] != sentinel || up[(size_t)ei * nff + r] != sentinel) extra_written++;
        printf("moe_gu    ty=%d N=%lld nff=%lld gy=%d: %s max_rel=%.3e max_ulp=%d nonbit=%zu/%zu unwritten=%d extra=%d\n",
               ty, N, nff, gy, (bad || extra_written || unwritten) ? "FAIL" : "PASS",
               (double)max_rel, max_ulp, nd_g + nd_u, 2 * nv, unwritten, extra_written);
        free(h0); free(gate); free(up); free(gate_ref); free(up_ref);
        free(g_sel); free(u_sel); free(gr_sel); free(ur_sel);
        db_free(&gate_d); db_free(&up_d);
    } else {
        const size_t n = (size_t)cap_entries * (size_t)N;
        float* h0 = (float*)malloc(n * 4);
        for (size_t i = 0; i < n; ++i) h0[i] = sentinel;
        devbuf_t out_d = db_alloc(dev, h0, n * 4);
        dn_args_t m; memset(&m, 0, sizeof(m));
        m.base.grp_ptr = (const unsigned long long*)ptr_d.dev; m.base.grp_start = (const int*)gs_d.dev;
        m.base.n_groups = (const int*)ng_d.dev; m.base.ent_dst = (const int*)tok_d.dev;
        m.base.hq = (const unsigned char*)x_d.dev; m.base.out = (float*)out_d.dev;
        m.base.L = L; m.base.td = ty; m.rpb = (mode == 4) ? 64 : 8;
        ace_launch_config_t cfg = {0};
        cfg.grid[0] = (size_t)((N + m.rpb - 1) / m.rpb); cfg.grid[1] = (size_t)gy; cfg.grid[2] = 1;
        cfg.block[0] = 256; cfg.block[1] = 1; cfg.block[2] = 1; cfg.dtype2 = ACE_DTYPE_AUTO;
        void* args[] = {&m}; int sizes[] = {(int)sizeof(m)};
        ace_kernel_t k = (mode == 4) ? strata_ace_get_native_down_lds_kq()
                       : ((mode == 1) ? strata_ace_get_native_down_kq() : strata_ace_get_native_down_multi_kq());
        e = ace_kernel_launch(dev, k, ACE_DTYPE_FLOAT32, &cfg, args, sizes, 1);
        if (e != ACE_OK) { printf("down launch err: %s\n", ace_error_string(e)); bad = 1; }
        float* out = (float*)malloc(n * 4);
        float* ref = (float*)malloc(n * 4);
        for (size_t i = 0; i < n; ++i) ref[i] = sentinel;
        ace_buffer_read(out_d.buf, out, n * 4);
        unsigned char mapped[64]; memset(mapped, 0, sizeof(mapped));
        for (int g = 0; g < ng; ++g)
            for (int ei = grp_start[g]; ei < grp_start[g + 1]; ++ei) mapped[ent_dst[ei]] = 1;
        const size_t hstride_b = (size_t)(nff / 32) * 36;
        for (int g = 0; g < ng; ++g)
            for (int ei = grp_start[g]; ei < grp_start[g + 1]; ++ei) {
                const unsigned char* x = x_h + (size_t)ei * hstride_b;
                for (int r = 0; r < N; ++r) {
                    const unsigned char* wr = blob_h[g] + down_off + (size_t)r * d_row;
                    ref[(size_t)ent_dst[ei] * (size_t)N + r] = ref_row_dot(wr, x, (int)(nff / 256), ty);
                }
            }
        size_t nv = 0, nd;
        float* s_out = (float*)malloc(n * 4); float* s_ref = (float*)malloc(n * 4);
        for (int t = 0; t < cap_entries; ++t)
            for (int r = 0; r < N; ++r) {
                size_t i = (size_t)t * N + r;
                if (!mapped[t]) { if (out[i] != sentinel) extra_written++; }
                else {
                    if (out[i] == sentinel) unwritten++;
                    s_out[nv] = out[i]; s_ref[nv] = ref[i]; nv++;
                }
            }
        int mu; bad += cmp_vals(s_out, s_ref, nv, tol, &max_rel, &mu, &nd); max_ulp = mu;
        printf("moe_down%s ty=%d N=%lld nff=%lld gy=%d: %s max_rel=%.3e max_ulp=%d nonbit=%zu/%zu unwritten=%d extra=%d\n",
               mode == 1 ? "   " : (mode == 4 ? "_lds" : "_m"), ty, N, nff, gy, (bad || extra_written || unwritten) ? "FAIL" : "PASS",
               (double)max_rel, max_ulp, nd, nv, unwritten, extra_written);
        free(s_out); free(s_ref); free(h0); free(out); free(ref);
        db_free(&out_d);
    }
    bad += extra_written + unwritten;
    for (int g = 0; g < ng; ++g) { db_free(&blobs[g]); free(blob_h[g]); }
    db_free(&x_d); db_free(&ptr_d); db_free(&gs_d); db_free(&ng_d); db_free(&tok_d);
    free(x_h);
    if (max_rel > *worst_rel) *worst_rel = max_rel;
    if (max_ulp > 4) bad++;
    return bad != 0;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    ace_device_t dev = NULL;
    /* 设备选择：STRATA_ACE_SELFTEST_DEVICE=h* 强制 HIP（gfx906 迁移目标）；
     * 默认 CUDA 优先、失败回退 HIP（远端 CUDA 机器行为不变） */
    const char* sd = getenv("STRATA_ACE_SELFTEST_DEVICE");
    const int force_hip = sd && sd[0] == 'h';
    if (ace_device_get(force_hip ? ACE_DEVICE_HIP : ACE_DEVICE_CUDA, 0, &dev) != ACE_OK) {
        if (ace_device_get(force_hip ? ACE_DEVICE_CUDA : ACE_DEVICE_HIP, 0, &dev) != ACE_OK) {
            printf("no device\n"); return 2;
        }
    }
    const float tol = 1e-6f;
    int bad = 0; float worst_rel = 0.0f;
    bad |= run_case(dev, 0, 12, 2048, 512, 7, tol, &worst_rel);
    bad |= run_case(dev, 0, 12, 2048, 512, 2, tol, &worst_rel);
    bad |= run_case(dev, 0, 13, 2048, 512, 7, tol, &worst_rel);
    bad |= run_case(dev, 0, 12, 2560, 640, 3, tol, &worst_rel);
    bad |= run_case(dev, 1, 13, 2048, 512, 7, tol, &worst_rel);
    bad |= run_case(dev, 1, 13, 2048, 512, 2, tol, &worst_rel);
    bad |= run_case(dev, 1, 12, 2048, 512, 4, tol, &worst_rel);
    bad |= run_case(dev, 2, 14, 2048, 512, 7, tol, &worst_rel);
    bad |= run_case(dev, 2, 14, 2048, 512, 3, tol, &worst_rel);
    bad |= run_case(dev, 2, 13, 2048, 512, 7, tol, &worst_rel);
    bad |= run_case(dev, 3, 23, 2048, 512, 7, tol, &worst_rel);
    bad |= run_case(dev, 3, 23, 2048, 512, 2, tol, &worst_rel);
    bad |= run_case(dev, 4, 12, 2048, 512, 7, tol, &worst_rel);
    bad |= run_case(dev, 4, 13, 2048, 512, 3, tol, &worst_rel);
    bad |= run_case(dev, 4, 14, 2048, 512, 7, tol, &worst_rel);
    printf("worst rel diff over all cases: %.3e -> %s\n", (double)worst_rel, (bad || worst_rel > 1e-6f) ? "FAIL" : "PASS");
    return (bad || worst_rel > 1e-6f) ? 1 : 0;
}
