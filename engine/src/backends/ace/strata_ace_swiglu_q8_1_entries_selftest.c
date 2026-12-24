/* strata_ace_swiglu_q8_1_entries_selftest.c - swiglu_q8_1_entries_kernel 的 ACE 内核
 * 一致性验证（CUDA）。
 *
 * swiglu_q8_1_entries_kernel 的 SwiGLU 乘积独立舍入 + q8_1_store 主体与已启用迁移的
 * native_swiglu_quantize_q8_1_kernel 完全相同，仅索引范围 [grp_start[0],
 * grp_start[*n_groups]) 与 stride 循环不同。本测试以 ace_native_swiglu_quantize_q8_1
 * 作为位级参考（二者共享 strata_ace_swiglu_q8_1 与 q8_1 量化 helper，在 CUDA 上
 * 经 kexp / 快除得到相同的 1-ULP 结果），验证非零 lo 偏移、stride 跨步（grid>1）、
 * 32 元素块边界与非覆盖区间不被改写；另用 CPU 容差参考校验数值合理性。 */
#include "ace.h"
#include "ace_runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

extern ace_kernel_t strata_ace_get_swiglu_q8_1_entries(void);
extern ace_kernel_t strata_ace_get_native_swiglu_quantize_q8_1(void);

static unsigned int lcg = 987654321u;
static unsigned int rnd(void) { lcg = lcg * 1664525u + 1013904223u; return lcg; }

static float h2f(unsigned short h) {
    unsigned int s = (unsigned int)(h & 0x8000u) << 16;
    unsigned int e = (h >> 10) & 0x1fu, m = h & 0x3ffu, u;
    if (e == 0) {
        if (m == 0) { memcpy(&u, &s, 4); float r; memcpy(&r, &u, 4); return r; }
        int ex = -14;
        while (!(m & 0x400u)) { m <<= 1; ex--; }
        m &= 0x3ffu;
        u = s | (unsigned int)(ex + 127) << 23 | (m << 13);
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e - 15 + 127) & 0xffu) << 23 | (m << 13);
    }
    float r; memcpy(&r, &u, 4); return r;
}

typedef struct { ace_buffer_t buf; void* dev; } devbuf_t;
static devbuf_t db_alloc(ace_device_t dev, const void* host, size_t bytes) {
    devbuf_t r = {NULL, NULL};
    if (ace_buffer_alloc(dev, bytes, &r.buf) != ACE_OK) return r;
    if (host) ace_buffer_write(r.buf, host, bytes);
    ace_buffer_native_ptr(r.buf, &r.dev);
    return r;
}
static void db_free(devbuf_t* b) { if (b->buf) ace_buffer_free(b->buf); b->buf = NULL; }

static int run_case(ace_device_t dev, int cap_entries, int ng, int n_ff, int grid) {
    const int lo_e = 2;                       /* 非零 grp_start[0] 偏移 */
    const int active = ng * 3;
    int grp_start[16];
    for (int g = 0; g < ng; ++g) grp_start[g] = lo_e + g * 3;
    grp_start[ng] = lo_e + active;
    const int n = cap_entries * n_ff;
    const int nblocks = n / 32;
    const long long lo = (long long)grp_start[0] * n_ff;
    const long long hi = (long long)grp_start[ng] * n_ff;
    if (hi > n || n_ff % 32 != 0) return 1;

    float* gate = (float*)malloc((size_t)n * 4);
    float* up = (float*)malloc((size_t)n * 4);
    for (int i = 0; i < n; ++i) {
        gate[i] = ((int)(rnd() % 20001) - 10000) * 0.0005f;
        up[i] = ((int)(rnd() % 20001) - 10000) * 0.0003f;
    }
    const unsigned char fill = 0xA5;
    unsigned char* sentinel = (unsigned char*)malloc((size_t)nblocks * 36);
    memset(sentinel, fill, (size_t)nblocks * 36);
    unsigned char* out = (unsigned char*)malloc((size_t)nblocks * 36);
    unsigned char* ref = (unsigned char*)malloc((size_t)nblocks * 36);
    ace_buffer_t bg, bu, bo, br;
    ace_buffer_alloc(dev, (size_t)n * 4, &bg);
    ace_buffer_alloc(dev, (size_t)n * 4, &bu);
    ace_buffer_alloc(dev, (size_t)nblocks * 36, &bo);
    ace_buffer_alloc(dev, (size_t)nblocks * 36, &br);
    ace_buffer_write(bg, gate, (size_t)n * 4);
    ace_buffer_write(bu, up, (size_t)n * 4);
    ace_buffer_write(bo, sentinel, (size_t)nblocks * 36);
    ace_buffer_write(br, sentinel, (size_t)nblocks * 36);

    /* 参考内核 ace_native_swiglu_quantize_q8_1 在连续 (gate+lo, up+lo) 上跑 hi-lo 个值 */
    devbuf_t gs = db_alloc(dev, grp_start, sizeof(grp_start));
    int ng_v = ng;
    devbuf_t ngd = db_alloc(dev, &ng_v, sizeof(int));
    int n_ff_v = n_ff;
    int n_active = (int)(hi - lo);
    devbuf_t bg_ref = db_alloc(dev, gate + lo, (size_t)n_active * 4);
    devbuf_t bu_ref = db_alloc(dev, up + lo, (size_t)n_active * 4);

    void* args[] = {bg, bu, gs.buf, ngd.buf, &n_ff_v, bo};
    int sizes[] = {0, 0, 0, 0, (int)sizeof(int), 0};
    ace_launch_config_t cfg = {0};
    cfg.grid[0] = (size_t)grid; cfg.grid[1] = cfg.grid[2] = 1;
    cfg.block[0] = 256; cfg.block[1] = cfg.block[2] = 1; cfg.dtype2 = ACE_DTYPE_AUTO;
    ace_error_t e = ace_kernel_launch(dev, strata_ace_get_swiglu_q8_1_entries(),
                                      ACE_DTYPE_FLOAT32, &cfg, args, sizes, 6);
    if (e != ACE_OK) { printf("swiglu_q8_1_entries launch err %s\n", ace_error_string(e)); return 1; }

    void* rargs[] = {bg_ref.buf, bu_ref.buf, br, &n_active};
    int rsizes[] = {0, 0, 0, (int)sizeof(int)};
    ace_launch_config_t rcfg = {0};
    rcfg.grid[0] = (size_t)((n_active + 255) / 256); rcfg.grid[1] = rcfg.grid[2] = 1;
    rcfg.block[0] = 256; rcfg.block[1] = rcfg.block[2] = 1; rcfg.dtype2 = ACE_DTYPE_AUTO;
    e = ace_kernel_launch(dev, strata_ace_get_native_swiglu_quantize_q8_1(),
                          ACE_DTYPE_FLOAT32, &rcfg, rargs, rsizes, 4);
    if (e != ACE_OK) { printf("ref launch err %s\n", ace_error_string(e)); return 1; }

    ace_buffer_read(bo, out, (size_t)nblocks * 36);
    ace_buffer_read(br, ref, (size_t)nblocks * 36);

    /* 逐字节位级比对：覆盖区间 [lo/32, hi/32) 应与参考相同，其余保持 sentinel。
     * 参考内核在连续 (gate+lo, up+lo) 上写紧凑 [0, hi-lo)，其块 ib 对应目标块 lo/32 + ib；
     * 目标内核 stride = grid*256，每个 grid block 的 256 线程覆盖 8 个 32 元素块，
     * 多 grid block 联合覆盖整个 stride 段，故 [lo/32, hi/32) 内的块全部被覆盖。 */
    size_t diff = 0, diff_outside = 0, shown = 0;
    for (long long b = 0; b < nblocks; ++b) {
        const int covered = (b >= lo / 32 && b < hi / 32);
        for (int j = 0; j < 36; ++j) {
            size_t idx = (size_t)b * 36 + j;
            unsigned char want = covered ? ref[(size_t)(b - lo / 32) * 36 + j] : fill;
            if (out[idx] != want) {
                diff++;
                if (!covered) diff_outside++;
                if (shown < 5) { printf("  byte[%zu] got=%02x want=%02x covered=%d\n", idx, out[idx], want, covered); shown++; }
            }
        }
    }
    /* CPU 容差数值校验（确认并非全零/全同的平凡结果） */
    float d_min = 1e30f, s_max = 0.0f;
    for (long long b = lo / 32; b < hi / 32; ++b) {
        unsigned short dh, sh;
        memcpy(&dh, out + b * 36, 2); memcpy(&sh, out + b * 36 + 2, 2);
        float d = h2f(dh), s = h2f(sh);
        if (d < d_min) d_min = d;
        if (fabsf(s) > s_max) s_max = fabsf(s);
    }
    int bad = diff != 0 || d_min > 0.5f || s_max < 1.0f;
    printf("swiglu_q8_1_entries cap=%d ng=%d n_ff=%d grid=%d: %s diff=%zu outside=%zu d_min=%.4g s_max=%.4g\n",
           cap_entries, ng, n_ff, grid, bad ? "FAIL" : "PASS", diff, diff_outside, d_min, s_max);
    ace_buffer_free(bg); ace_buffer_free(bu); ace_buffer_free(bo); ace_buffer_free(br);
    db_free(&gs); db_free(&ngd); db_free(&bg_ref); db_free(&bu_ref);
    free(gate); free(up); free(out); free(ref); free(sentinel);
    return bad;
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
    int bad = 0;
    bad |= run_case(dev, 16, 4, 512, 1);
    bad |= run_case(dev, 16, 4, 512, 3);
    bad |= run_case(dev, 32, 7, 512, 4);
    bad |= run_case(dev, 16, 4, 1024, 2);
    bad |= run_case(dev, 24, 5, 256, 3);
    printf("swiglu_q8_1_entries overall: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
