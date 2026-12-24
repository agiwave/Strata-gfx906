#include "ace.h"
#include "ace_runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

extern ace_kernel_t strata_ace_get_dequant_q8_0_packed_h16(void);
extern ace_kernel_t strata_ace_get_native_swiglu_quantize_q8_1(void);
extern ace_kernel_t strata_ace_get_ace_q8p_wave_nc1_l4(void);

static float h2f(unsigned short h) {
    unsigned int s = (unsigned int)(h & 0x8000u) << 16;
    unsigned int e = (h >> 10) & 0x1fu, f = h & 0x3ffu, u;
    if (e == 0) {
        if (!f) { memcpy(&u, &s, 4); float o; memcpy(&o, &u, 4); return o; }
        float v = (float)f * 5.9604644775390625e-8f;
        return (h & 0x8000u) ? -v : v;
    }
    if (e == 31) u = s | 0x7f800000u | (f << 13);
    else u = s | ((e + 112) << 23) | (f << 13);
    float o; memcpy(&o, &u, 4); return o;
}
static unsigned short f2h(float v) {
    unsigned int u; memcpy(&u, &v, 4);
    unsigned int s = (u >> 16) & 0x8000u;
    int e = (int)((u >> 23) & 0xffu) - 112;
    unsigned int f = (u >> 13) & 0x3ffu;
    unsigned int rem = u & 0x1fffu;
    if (e <= 0) return (unsigned short)s;
    if (e >= 31) return (unsigned short)(s | 0x7c00u);
    if (rem > 0x1000u || (rem == 0x1000u && (f & 1u))) {
        f++;
        if (f == 0x400u) { f = 0; e++; if (e >= 31) return (unsigned short)(s | 0x7c00u); }
    }
    return (unsigned short)(s | ((unsigned int)e << 10) | f);
}

static int test_dequant(ace_device_t dev) {
    const long long row0 = 0, rows = 3, cols = 64, gpr = 2, ld = 72;
    const long long nq = rows * cols;
    signed char* qs = (signed char*)calloc((size_t)nq, 1);
    unsigned short* dpl = (unsigned short*)calloc((size_t)(rows * gpr), 2);
    unsigned short* out = (unsigned short*)calloc((size_t)(rows * ld), 2);
    for (long long i = 0; i < nq; ++i) qs[i] = (signed char)(((i * 37) % 255) - 127);
    for (long long i = 0; i < rows * gpr; ++i) dpl[i] = f2h(0.01f * (float)((i % 7) + 1));
    ace_buffer_t bqs, bd, bo;
    if (ace_buffer_alloc(dev, (size_t)nq, &bqs) != ACE_OK) return 1;
    if (ace_buffer_alloc(dev, (size_t)(rows * gpr * 2), &bd) != ACE_OK) return 1;
    if (ace_buffer_alloc(dev, (size_t)(rows * ld * 2), &bo) != ACE_OK) return 1;
    ace_buffer_write(bqs, qs, (size_t)nq);
    ace_buffer_write(bd, dpl, (size_t)(rows * gpr * 2));
    long long a_row0 = row0, a_rows = rows, a_cols = cols, a_gpr = gpr, a_ld = ld;
    void* args[] = {bqs, bd, &a_row0, &a_rows, &a_cols, &a_gpr, &a_ld, bo};
    int sizes[] = {0, 0, 8, 8, 8, 8, 8, 0};
    ace_launch_config_t cfg = {0};
    long long total = rows * gpr * 4;
    cfg.grid[0] = (size_t)((total + 255) / 256); cfg.grid[1] = cfg.grid[2] = 1; cfg.block[0] = 256; cfg.block[1] = cfg.block[2] = 1;
    cfg.dtype2 = ACE_DTYPE_AUTO;
    ace_error_t e = ace_kernel_launch(dev, strata_ace_get_dequant_q8_0_packed_h16(),
                                      ACE_DTYPE_FLOAT32, &cfg, args, sizes, 8);
    if (e != ACE_OK) { printf("dequant launch err %s\n", ace_error_string(e)); return 1; }
    ace_buffer_read(bo, out, (size_t)(rows * ld * 2));
    int bad = 0;
    for (long long r = 0; r < rows; ++r) {
        for (long long gi = 0; gi < gpr; ++gi) {
            float d = h2f(dpl[r * gpr + gi]);
            for (int p = 0; p < 4; ++p) {
                for (int k = 0; k < 8; ++k) {
                    long long col = gi * 32 + p * 8 + k;
                    float ref = (float)qs[r * cols + col] * d;
                    unsigned short got = out[r * ld + col];
                    if (got != f2h(ref)) {
                        if (bad < 5) printf("dequant mismatch r=%lld col=%lld got=%04x want=%04x\n",
                                            r, col, got, f2h(ref));
                        bad++;
                    }
                }
            }
        }
    }
    ace_buffer_free(bqs); ace_buffer_free(bd); ace_buffer_free(bo);
    free(qs); free(dpl); free(out);
    printf("dequant_q8_0_packed_h16: %s\n", bad ? "FAIL" : "PASS");
    return bad != 0;
}

static int test_swiglu_q8(ace_device_t dev) {
    const int n = 256;
    float* gate = (float*)calloc(n, 4);
    float* up = (float*)calloc(n, 4);
    for (int i = 0; i < n; ++i) {
        gate[i] = -4.0f + 8.0f * (float)i / (float)(n - 1);
        up[i] = 0.5f + 0.01f * (float)(i % 17);
    }
    unsigned char* out = (unsigned char*)calloc((size_t)n / 32 * 36, 1);
    ace_buffer_t bg, bu, bo;
    ace_buffer_alloc(dev, (size_t)n * 4, &bg);
    ace_buffer_alloc(dev, (size_t)n * 4, &bu);
    ace_buffer_alloc(dev, (size_t)n / 32 * 36, &bo);
    ace_buffer_write(bg, gate, (size_t)n * 4);
    ace_buffer_write(bu, up, (size_t)n * 4);
    int a_n = n;
    void* args[] = {bg, bu, bo, &a_n};
    int sizes[] = {0, 0, 0, 4};
    ace_launch_config_t cfg = {0};
    cfg.grid[0] = (size_t)((n + 255) / 256); cfg.grid[1] = cfg.grid[2] = 1; cfg.block[0] = 256; cfg.block[1] = cfg.block[2] = 1; cfg.dtype2 = ACE_DTYPE_AUTO;
    ace_error_t e = ace_kernel_launch(dev, strata_ace_get_native_swiglu_quantize_q8_1(),
                                      ACE_DTYPE_FLOAT32, &cfg, args, sizes, 4);
    if (e != ACE_OK) { printf("swiglu launch err %s\n", ace_error_string(e)); return 1; }
    ace_buffer_read(bo, out, (size_t)n / 32 * 36);
    int bad = 0;
    for (int b = 0; b < n / 32; ++b) {
        float x[32], amax = 0.0f, sum = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float g = gate[b * 32 + j], u = up[b * 32 + j];
            x[j] = (g / (1.0f + expf(-g))) * u;
            if (fabsf(x[j]) > amax) amax = fabsf(x[j]);
            sum += x[j];
        }
        float d = amax / 127.0f;
        if (d > 65504.0f) d = 65504.0f;
        if (sum > 65504.0f) sum = 65504.0f;
        if (sum < -65504.0f) sum = -65504.0f;
        unsigned short dh, sh;
        memcpy(&dh, out + b * 36, 2);
        memcpy(&sh, out + b * 36 + 2, 2);
        if (fabsf(h2f(dh) - d) > 1e-3f * (1.0f + d) || fabsf(h2f(sh) - sum) > 2e-2f * (1.0f + fabsf(sum))) {
            if (bad < 5) printf("swiglu block %d ds mismatch got=(%g,%g) want=(%g,%g)\n",
                                b, h2f(dh), h2f(sh), d, sum);
            bad++;
        }
        for (int j = 0; j < 32; ++j) {
            float qf = roundf(x[j] / d);
            if (qf > 127.0f) qf = 127.0f;
            if (qf < -127.0f) qf = -127.0f;
            int q = (int)qf;
            int got = (int)(signed char)out[b * 36 + 4 + j];
            if (abs(got - q) > 1) {
                if (bad < 5) printf("swiglu block %d j %d q mismatch got=%d want=%d x=%g\n",
                                    b, j, got, q, x[j]);
                bad++;
            }
        }
    }
    ace_buffer_free(bg); ace_buffer_free(bu); ace_buffer_free(bo);
    free(gate); free(up); free(out);
    printf("native_swiglu_quantize_q8_1: %s\n", bad ? "FAIL" : "PASS");
    return bad != 0;
}

static int test_q8p_launch(ace_device_t dev) {
    const int n_in = 512, n_out = 8, nb = n_in / 32, grid_blocks = 2;
    signed char* qs = (signed char*)calloc((size_t)n_out * n_in, 1);
    unsigned short* dpl = (unsigned short*)calloc((size_t)n_out * nb, 2);
    unsigned char* x = (unsigned char*)calloc((size_t)nb * 36, 1);
    float* y = (float*)calloc((size_t)n_out, 4);
    for (int i = 0; i < n_out * n_in; ++i) qs[i] = (signed char)((i * 13) % 21 - 10);
    for (int i = 0; i < n_out * nb; ++i) dpl[i] = f2h(0.02f);
    for (int i = 0; i < nb * 36; ++i) x[i] = (unsigned char)((i * 7) & 0x7f);
    ace_buffer_t bq, bd, bx, by;
    ace_buffer_alloc(dev, (size_t)n_out * n_in, &bq);
    ace_buffer_alloc(dev, (size_t)n_out * nb * 2, &bd);
    ace_buffer_alloc(dev, (size_t)nb * 36, &bx);
    ace_buffer_alloc(dev, (size_t)n_out * 4, &by);
    ace_buffer_write(bq, qs, (size_t)n_out * n_in);
    ace_buffer_write(bd, dpl, (size_t)n_out * nb * 2);
    ace_buffer_write(bx, x, (size_t)nb * 36);
    int a_in = n_in, a_out = n_out, a_rs = n_in, a_gb = grid_blocks;
    void* args[] = {bq, bd, bx, by, &a_in, &a_out, &a_rs, &a_gb};
    int sizes[] = {0, 0, 0, 0, 4, 4, 4, 4};
    ace_launch_config_t cfg = {0};
    cfg.grid[0] = (size_t)grid_blocks; cfg.grid[1] = cfg.grid[2] = 1;
    cfg.block[0] = 256; cfg.block[1] = cfg.block[2] = 1; cfg.dtype2 = ACE_DTYPE_AUTO;
    ace_error_t e = ace_kernel_launch(dev, strata_ace_get_ace_q8p_wave_nc1_l4(),
                                      ACE_DTYPE_FLOAT32, &cfg, args, sizes, 8);
    if (e != ACE_OK) { printf("q8p launch err %s\n", ace_error_string(e)); return 1; }
    ace_buffer_read(by, y, (size_t)n_out * 4);
    printf("q8p_wave_nc1_l4 launch: PASS\n");
    ace_buffer_free(bq); ace_buffer_free(bd); ace_buffer_free(bx); ace_buffer_free(by);
    free(qs); free(dpl); free(x); free(y);
    return 0;
}

int main(void) {
    ace_device_t dev = NULL;
    /* 设备选择：STRATA_ACE_SELFTEST_DEVICE=h* 强制 HIP（gfx906 迁移目标）；
     * 默认 CUDA 优先、失败回退 HIP（远端 CUDA 机器行为不变） */
    const char* sd = getenv("STRATA_ACE_SELFTEST_DEVICE");
    const int force_hip = sd && sd[0] == 'h';
    ace_error_t e = ace_device_get(force_hip ? ACE_DEVICE_HIP : ACE_DEVICE_CUDA, 0, &dev);
    if (e != ACE_OK) e = ace_device_get(force_hip ? ACE_DEVICE_CUDA : ACE_DEVICE_HIP, 0, &dev);
    if (e != ACE_OK) { printf("no device: %s\n", ace_error_string(e)); return 2; }
    int bad = 0;
    bad |= test_dequant(dev);
    bad |= test_swiglu_q8(dev);
    bad |= test_q8p_launch(dev);
    return bad;
}
