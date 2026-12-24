// tests/backends/ace_backend_parity_test.cpp - ACE 后端算子数值一致性测试。
//
// 同一批缓冲、同一条流上分别跑 Strata 原生内核与 ACE 后端内核，并与主机参考比对。
// 仅在 STRATA_ENABLE_ACE=ON 时构建；运行需 HIP/CUDA 设备。
#include "strata/ace/ace_backend.hpp"
#include "ace_runtime.h"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"

#if defined(STRATA_HIP_GFX906) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define ACE_TEST_MALLOC hipMalloc
#define ACE_TEST_FREE hipFree
#define ACE_TEST_MEMCPY hipMemcpy
#define ACE_TEST_H2D hipMemcpyHostToDevice
#define ACE_TEST_D2H hipMemcpyDeviceToHost
#define ACE_TEST_STREAM hipStream_t
#define ACE_TEST_STREAM_CREATE hipStreamCreate
#define ACE_TEST_STREAM_DESTROY hipStreamDestroy
#define ACE_TEST_STREAM_SYNC hipStreamSynchronize
#else
#include <cuda_runtime.h>
#define ACE_TEST_MALLOC cudaMalloc
#define ACE_TEST_FREE cudaFree
#define ACE_TEST_MEMCPY cudaMemcpy
#define ACE_TEST_H2D cudaMemcpyHostToDevice
#define ACE_TEST_D2H cudaMemcpyDeviceToHost
#define ACE_TEST_STREAM cudaStream_t
#define ACE_TEST_STREAM_CREATE cudaStreamCreate
#define ACE_TEST_STREAM_DESTROY cudaStreamDestroy
#define ACE_TEST_STREAM_SYNC cudaStreamSynchronize
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "ace_backend_parity: FAILED at %s\n", what); std::exit(1); }
}

// GGUF Q8_0: half d + int8_t qs[32] = 34 B/32 值
// Q8_1:      half2 ds (d, sum) + int8_t qs[32] = 36 B/32 值
float half_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu, f = h & 0x3ffu;
    uint32_t u;
    if (e == 0) {
        if (f == 0) u = s;
        else {
            float v = (float)f * (1.0f / 1024.0f) * (1.0f / 16384.0f);
            std::memcpy(&u, &v, 4); u |= s;
            float out; std::memcpy(&out, &u, 4); return out;
        }
        float out; std::memcpy(&out, &u, 4); return out;
    }
    if (e == 31) u = s | 0x7f800000u | (f << 13);
    else u = s | ((e + 112) << 23) | (f << 13);
    float out; std::memcpy(&out, &u, 4); return out;
}
uint16_t f32_to_half(float v) {
    uint32_t u; std::memcpy(&u, &v, 4);
    uint32_t s = (u >> 16) & 0x8000u;
    int e = (int)((u >> 23) & 0xffu) - 112;
    uint32_t f = (u >> 13) & 0x3ffu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7c00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | f);
}

void test_q8_0_gemv() {
    constexpr int N_IN = 2048, N_OUT = 512, NB = N_IN / 32;
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(N_IN), y_strata(N_OUT), y_ace(N_OUT), y_ref(N_OUT, 0.f);
    for (float& v : x) v = 0.1f * nd(rng);
    std::vector<uint8_t> w((size_t)N_OUT * NB * 34);
    for (int r = 0; r < N_OUT; ++r) {
        for (int b = 0; b < NB; ++b) {
            float amax = 0.f;
            uint8_t* p = &w[((size_t)r * NB + b) * 34];
            for (int j = 0; j < 32; ++j) {
                int8_t q = (int8_t)std::max(-127, std::min(127, (int)std::lround(nd(rng) * 40.f)));
                p[2 + j] = (uint8_t)q;
                amax = std::max(amax, std::fabs((float)q));
            }
            float d = amax / 127.f;
            uint16_t dh = f32_to_half(d);
            p[0] = (uint8_t)(dh & 0xff); p[1] = (uint8_t)(dh >> 8);
        }
    }
    std::vector<uint8_t> xq((size_t)NB * 36);
    for (int b = 0; b < NB; ++b) {
        float amax = 0.f, sum = 0.f;
        for (int j = 0; j < 32; ++j) { amax = std::max(amax, std::fabs(x[b * 32 + j])); sum += x[b * 32 + j]; }
        float d = amax / 127.f;
        uint16_t dh = f32_to_half(d), sh = f32_to_half(sum);
        xq[b * 36 + 0] = (uint8_t)(dh & 0xff); xq[b * 36 + 1] = (uint8_t)(dh >> 8);
        xq[b * 36 + 2] = (uint8_t)(sh & 0xff); xq[b * 36 + 3] = (uint8_t)(sh >> 8);
        for (int j = 0; j < 32; ++j)
            xq[b * 36 + 4 + j] = (uint8_t)(int8_t)std::max(-127, std::min(127, (int)std::lround(x[b * 32 + j] / d)));
    }
    for (int r = 0; r < N_OUT; ++r)
        for (int b = 0; b < NB; ++b) {
            const uint8_t* p = &w[((size_t)r * NB + b) * 34];
            float dw = half_to_f32((uint16_t)(p[0] | (p[1] << 8)));
            float dx = half_to_f32((uint16_t)(xq[b * 36] | (xq[b * 36 + 1] << 8)));
            int s = 0;
            for (int j = 0; j < 32; ++j) s += (int8_t)p[2 + j] * (int8_t)xq[b * 36 + 4 + j];
            y_ref[r] += dw * dx * (float)s;
        }

    void *dw = nullptr, *dx = nullptr, *dys = nullptr, *dya = nullptr;
    ACE_TEST_STREAM st = nullptr;
    check(ACE_TEST_MALLOC(&dw, w.size()) == 0, "malloc w");
    check(ACE_TEST_MALLOC(&dx, xq.size()) == 0, "malloc xq");
    check(ACE_TEST_MALLOC(&dys, N_OUT * 4) == 0, "malloc y_strata");
    check(ACE_TEST_MALLOC(&dya, N_OUT * 4) == 0, "malloc y_ace");
    check(ACE_TEST_STREAM_CREATE(&st) == 0, "stream");
    ACE_TEST_MEMCPY(dw, w.data(), w.size(), ACE_TEST_H2D);
    ACE_TEST_MEMCPY(dx, xq.data(), xq.size(), ACE_TEST_H2D);

    check(strata::ace::init(), "ace init");
    setenv("STRATA_ACE", "1", 1);
    setenv("STRATA_ACE_OPS", "gemv", 1);
    check(strata::ace::native_mmvq(8, dw, dx, (float*)dya, N_IN, N_OUT, 1, st), "ace mmvq");
    ACE_TEST_STREAM_SYNC(st);
    setenv("STRATA_ACE", "0", 1);
    strata::kernels::native_mmvq(8, dw, dx, (float*)dys, N_IN, N_OUT, 1, st);
    ACE_TEST_STREAM_SYNC(st);

    ACE_TEST_MEMCPY(y_ace.data(), dya, N_OUT * 4, ACE_TEST_D2H);
    ACE_TEST_MEMCPY(y_strata.data(), dys, N_OUT * 4, ACE_TEST_D2H);
    double max_ace = 0, max_strata = 0, max_ref = 0;
    for (int r = 0; r < N_OUT; ++r) {
        max_ace = std::max(max_ace, std::fabs((double)y_ace[r] - y_ref[r]));
        max_strata = std::max(max_strata, std::fabs((double)y_strata[r] - y_ref[r]));
        max_ref = std::max(max_ref, std::fabs((double)y_ref[r]));
    }
    std::printf("Q8_0 GEMV parity: max_ref %.3f, ACE err %.3e, Strata err %.3e, rel %.3e\n",
                max_ref, max_ace, max_strata, max_ace / max_ref);
    check(max_ace / max_ref < 5e-4, "ACE GEMV vs host reference");

    ACE_TEST_FREE(dw); ACE_TEST_FREE(dx); ACE_TEST_FREE(dys); ACE_TEST_FREE(dya);
    ACE_TEST_STREAM_DESTROY(st);
}

void test_gdn() {
    constexpr int S = 128, HK = 16, HV = 32, QK = S * HK, VD = S * HV, C = 2 * QK + VD, T = 4;
    std::mt19937 rng(98765);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> s0((size_t)S * HV * S), h((size_t)T * C), gate((size_t)T * HV),
        beta((size_t)T * HV), z((size_t)T * VD), gamma(S), y_ace((size_t)T * VD), y_ref((size_t)T * VD);
    for (float& v : s0) v = 0.02f * nd(rng);
    for (float& v : h) v = 0.05f * nd(rng);
    for (int t = 0; t < T; ++t)
        for (int hv = 0; hv < HV; ++hv) {
            gate[t * HV + hv] = -0.4f - 0.3f * (float)(rng() % 100) / 100.f;
            beta[t * HV + hv] = (float)(rng() % 100) / 100.f;
        }
    for (float& v : z) v = 0.5f * nd(rng);
    for (int c = 0; c < S; ++c) gamma[c] = 0.5f + 0.5f * (float)(rng() % 100) / 100.f;

    // 主机参考（与 Strata gdn_step_norm_multi 同序）
    {
        std::vector<float> st = s0;
        for (int t = 0; t < T; ++t)
            for (int hv = 0; hv < HV; ++hv) {
                const int qh = hv % HK;
                const float g = std::exp(gate[t * HV + hv]);
                const float* ht = h.data() + (size_t)t * C;
                const float b = beta[t * HV + hv];
                float oc[128];
                float ss = 0.f;
                for (int col = 0; col < S; ++col) {
                    float kv = 0.f;
                    for (int r = 0; r < S; ++r) kv += st[(size_t)r * VD + hv * S + col] * ht[QK + qh * S + r];
                    float delta = (ht[2 * QK + hv * S + col] - g * kv) * b;
                    float o = 0.f;
                    for (int r = 0; r < S; ++r) {
                        float sr = g * st[(size_t)r * VD + hv * S + col] + ht[QK + qh * S + r] * delta;
                        st[(size_t)r * VD + hv * S + col] = sr;
                        o += sr * ht[qh * S + r];
                    }
                    oc[col] = o * (1.f / std::sqrt((float)S));
                    ss += oc[col] * oc[col];
                }
                const float scale = 1.f / std::sqrt(ss / (float)S + 1e-6f);
                for (int col = 0; col < S; ++col)
                    y_ref[(size_t)t * VD + hv * S + col] =
                        oc[col] * scale * gamma[col] / (1.f + std::exp(-z[(size_t)t * VD + hv * S + col]));
            }
    }

    void *ds = nullptr, *dh = nullptr, *dg = nullptr, *db = nullptr, *dz = nullptr, *dga = nullptr, *dy = nullptr;
    ACE_TEST_STREAM stm = nullptr;
    check(ACE_TEST_MALLOC(&ds, s0.size() * 4) == 0, "malloc state");
    check(ACE_TEST_MALLOC(&dh, h.size() * 4) == 0, "malloc h");
    check(ACE_TEST_MALLOC(&dg, gate.size() * 4) == 0, "malloc gate");
    check(ACE_TEST_MALLOC(&db, beta.size() * 4) == 0, "malloc beta");
    check(ACE_TEST_MALLOC(&dz, z.size() * 4) == 0, "malloc z");
    check(ACE_TEST_MALLOC(&dga, gamma.size() * 4) == 0, "malloc gamma");
    check(ACE_TEST_MALLOC(&dy, y_ace.size() * 4) == 0, "malloc y");
    check(ACE_TEST_STREAM_CREATE(&stm) == 0, "stream");
    ACE_TEST_MEMCPY(ds, s0.data(), s0.size() * 4, ACE_TEST_H2D);
    ACE_TEST_MEMCPY(dh, h.data(), h.size() * 4, ACE_TEST_H2D);
    ACE_TEST_MEMCPY(dg, gate.data(), gate.size() * 4, ACE_TEST_H2D);
    ACE_TEST_MEMCPY(db, beta.data(), beta.size() * 4, ACE_TEST_H2D);
    ACE_TEST_MEMCPY(dz, z.data(), z.size() * 4, ACE_TEST_H2D);
    ACE_TEST_MEMCPY(dga, gamma.data(), gamma.size() * 4, ACE_TEST_H2D);

    check(strata::ace::init(), "ace init");
    setenv("STRATA_ACE", "1", 1);
    setenv("STRATA_ACE_OPS", "gdn", 1);
    check(strata::ace::gdn_step_norm_multi((float*)ds, (const float*)dh, C, (const float*)dg,
                                           (const float*)db, (const float*)dz, (const float*)dga,
                                           1e-6f, (float*)dy, HK, HV, T, nullptr, stm, 0, nullptr),
          "ace gdn");
    ACE_TEST_STREAM_SYNC(stm);
    ACE_TEST_MEMCPY(y_ace.data(), dy, y_ace.size() * 4, ACE_TEST_D2H);

    double max_err = 0, max_ref = 0;
    for (size_t i = 0; i < y_ace.size(); ++i) {
        max_err = std::max(max_err, std::fabs((double)y_ace[i] - y_ref[i]));
        max_ref = std::max(max_ref, std::fabs((double)y_ref[i]));
    }
    std::printf("GDN parity: max_ref %.3f, ACE err %.3e, rel %.3e\n", max_ref, max_err, max_err / max_ref);
    check(max_err / max_ref < 2e-5, "ACE GDN vs host reference");

    ACE_TEST_FREE(ds); ACE_TEST_FREE(dh); ACE_TEST_FREE(dg); ACE_TEST_FREE(db);
    ACE_TEST_FREE(dz); ACE_TEST_FREE(dga); ACE_TEST_FREE(dy);
    ACE_TEST_STREAM_DESTROY(stm);
}

// 直接复用 agierCompute 已通过 Qwen4_Kernel_Test 的 q4_swiglu（零重写）：
// 通过 strata::ace::qwen4_kernel() 取内核句柄，在 ACE 设备上按公共头 ABI 执行。
void test_qwen4_direct_reuse() {
    ace_kernel_t k = (ace_kernel_t)strata::ace::qwen4_kernel("q4_swiglu");
    check(k != nullptr, "qwen4_kernel(q4_swiglu)");
    ace_device_t dev = ace_gateway_device();
    check(dev != nullptr, "qwen4 reuse device");

    constexpr int N = 2048;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hg(N), hu(N), ho(N, 0.f), href(N);
    for (int i = 0; i < N; ++i) {
        hg[i] = nd(rng); hu[i] = nd(rng);
        float g = hg[i], u = hu[i];
        href[i] = (g / (1.0f + std::exp(-g))) * u;
    }
    ace_buffer_t bg = nullptr, bu = nullptr, bo = nullptr;
    check(ace_buffer_alloc(dev, N * sizeof(float), &bg) == ACE_OK, "q4 reuse alloc g");
    check(ace_buffer_alloc(dev, N * sizeof(float), &bu) == ACE_OK, "q4 reuse alloc u");
    check(ace_buffer_alloc(dev, N * sizeof(float), &bo) == ACE_OK, "q4 reuse alloc o");
    check(ace_buffer_write(bg, hg.data(), N * sizeof(float)) == ACE_OK, "q4 reuse write g");
    check(ace_buffer_write(bu, hu.data(), N * sizeof(float)) == ACE_OK, "q4 reuse write u");

    int n = N;
    void* args[] = {&n, bg, bu, bo};
    int sizes[] = {sizeof(n), 0, 0, 0};
    ace_launch_config_t cfg{};
    cfg.grid[0] = (N + 255) / 256; cfg.grid[1] = 1; cfg.grid[2] = 1;
    cfg.block[0] = 256; cfg.block[1] = 1; cfg.block[2] = 1;
    cfg.dtype2 = ACE_DTYPE_AUTO;
    check(ace_kernel_launch(dev, k, ACE_DTYPE_FLOAT32, &cfg, args, sizes, 4) == ACE_OK,
          "q4_swiglu launch");
    check(ace_buffer_read(bo, ho.data(), N * sizeof(float)) == ACE_OK, "q4 reuse read o");

    double max_err = 0.0, max_ref = 0.0;
    for (int i = 0; i < N; ++i) {
        max_err = std::max(max_err, std::fabs((double)ho[i] - href[i]));
        max_ref = std::max(max_ref, std::fabs((double)href[i]));
    }
    std::printf("q4_swiglu direct reuse: max_ref %.3f, err %.3e, rel %.3e\n",
                max_ref, max_err, max_err / max_ref);
    check(max_err / max_ref < 2e-5, "q4_swiglu reused kernel vs host reference");

    ace_buffer_free(bg); ace_buffer_free(bu); ace_buffer_free(bo);
}

} // namespace

int main() {
    setenv("STRATA_ACE", "1", 1);
    setenv("STRATA_ACE_OPS", "all", 1);
    if (!strata::ace::enabled()) {
        std::fprintf(stderr, "ace_backend_parity: ACE backend not enabled (%s)\n", strata::ace::last_error());
        return 1;
    }
    std::printf("ACE runtime: %s\n", strata::ace::last_error());
    test_q8_0_gemv();
    test_gdn();
    test_qwen4_direct_reuse();
    unsigned long long launches = 0, ace_kernels = 0, native_kernels = 0;
    strata::ace::gateway_stats(&launches, &ace_kernels, &native_kernels);
    std::printf("ACE gateway stats: launches=%llu, ace_kernels=%llu, native_kernels=%llu\n",
                launches, ace_kernels, native_kernels);
    if (launches == 0 || launches != ace_kernels + native_kernels) {
        std::fprintf(stderr, "ace_backend_parity: gateway did not intercept launches\n");
        return 1;
    }
    std::printf("ace_backend_parity: PASS\n");
    return 0;
}
