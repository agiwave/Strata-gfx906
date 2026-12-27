// src/core/qwen4_blocks.cpp - Qwen4 大计算块的位级测试与性能基线（只在调优前建立基准，不改生产内核）。
//
// 每个“块”由一组子例组成，直接调用生产宿主 op（verify/serve 路径实际使用的那些），输入用固定种子的
// 确定性 RNG 生成，输出逐字节计算 128-bit 哈希（两个 64-bit 独立哈希拼接），与 golden 文件比对。
// bench 模式对同一块做 warmup + 多轮 steady_clock（每次 stream_sync）取中位数。

#include "qwen4_blocks.hpp"

#include "strata/core/arch_defaults.hpp"
#include "strata/core/geometry.hpp"
#include "strata/memory/kv_format.hpp"
#include "strata/platform/runtime.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace strata::core {
namespace {

using namespace strata::kernels;

strata::rt::Stream g_stream = nullptr;

const ModelGeometry& geom() { return kCompiledGeometry; }

[[noreturn]] void die(const char* what, const char* detail = "") {
    std::fprintf(stderr, "qwen4_blocks: %s%s%s\n", what, detail[0] ? ": " : "", detail);
    std::exit(1);
}

void check_rt(const char* what) {
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) die(what, strata::rt::error_string(e));
}

// ---- 确定性 RNG 与数据生成 ----

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    float f(float amp = 1.0f) {
        const int32_t v = static_cast<int32_t>(next() >> 32);
        return static_cast<float>(v) * (1.0f / 2147483648.0f) * amp;
    }
    int32_t i(int32_t n) { return static_cast<int32_t>(next() % static_cast<uint64_t>(n)); }
};

uint16_t f2h(float x) {
    uint32_t b;
    std::memcpy(&b, &x, 4);
    const uint32_t sign = (b >> 16) & 0x8000u;
    int exp = static_cast<int>((b >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = b & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const uint32_t sh = static_cast<uint32_t>(14 - exp);
        return static_cast<uint16_t>(sign | (mant >> sh));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
}

uint16_t f2bf16(float x) {
    uint32_t b;
    std::memcpy(&b, &x, 4);
    b += 0x7fffu + ((b >> 16) & 1u);
    return static_cast<uint16_t>(b >> 16);
}

void fill_f(std::vector<float>& v, Rng& r, float amp) {
    for (auto& x : v) x = r.f(amp);
}
void fill_f_add(std::vector<float>& v, float base, Rng& r, float amp) {
    for (auto& x : v) x = base + r.f(amp);
}
void fill_bf16(std::vector<uint16_t>& v, Rng& r, float amp) {
    for (auto& x : v) x = f2bf16(r.f(amp));
}
void fill_h(std::vector<uint16_t>& v, Rng& r, float amp) {
    for (auto& x : v) x = f2h(r.f(amp));
}
void fill_bits(std::vector<uint8_t>& v, Rng& r) {
    const size_t n = v.size();
    uint64_t w = 0;
    for (size_t i = 0; i < n; ++i) {
        if ((i & 7u) == 0) w = r.next();
        v[i] = static_cast<uint8_t>(w >> ((i & 7u) * 8u));
    }
}
void fill_i8(std::vector<int8_t>& v, Rng& r, int amp) {
    for (auto& x : v) x = static_cast<int8_t>(r.i(2 * amp + 1) - amp);
}

// ---- 设备内存与位级哈希 ----

struct Arena {
    std::vector<void*> ptrs;
    ~Arena() {
        for (void* p : ptrs) strata::rt::free(p);
        strata::rt::last_error();
    }
    void* alloc(size_t bytes, bool zero = false) {
        if (bytes == 0) bytes = 1;
        void* p = nullptr;
        const auto e = strata::rt::malloc(&p, bytes);
        if (e != strata::rt::Ok) die("rt::malloc", strata::rt::error_string(e));
        if (zero) {
            const auto z = strata::rt::memcpy(p, std::vector<uint8_t>(bytes, 0).data(), bytes,
                                              strata::rt::CopyHostToDevice);
            if (z != strata::rt::Ok) die("rt::memset", strata::rt::error_string(z));
        }
        ptrs.push_back(p);
        return p;
    }
    template <class T>
    T* arr(size_t n, bool zero = false) {
        return static_cast<T*>(alloc(n * sizeof(T), zero));
    }
    void copy_to(void* dst, const void* src, size_t bytes) {
        if (!bytes) return;
        const auto e = strata::rt::memcpy(dst, src, bytes, strata::rt::CopyHostToDevice);
        if (e != strata::rt::Ok) die("rt::memcpy H2D", strata::rt::error_string(e));
    }
    template <class T>
    T* upload(const std::vector<T>& v) {
        T* d = arr<T>(v.size());
        copy_to(d, v.data(), v.size() * sizeof(T));
        return d;
    }
    template <class T>
    T* upload_zero(std::vector<T>& v) {
        T* d = arr<T>(v.size(), true);
        if (!v.empty()) copy_to(d, v.data(), v.size() * sizeof(T));
        return d;
    }
    void* upload_bytes(const std::vector<uint8_t>& v) {
        void* d = alloc(v.size());
        copy_to(d, v.data(), v.size());
        return d;
    }
};

// 让测试用例的装置内存在本轮 run/hash 期间存活（lambda 只捕获裸指针，不捕获 shared_ptr）。
std::vector<std::shared_ptr<Arena>> g_arenas;
std::shared_ptr<Arena> make_arena() {
    auto a = std::make_shared<Arena>();
    g_arenas.push_back(a);
    return a;
}

void copy_out(void* host, const void* dev, size_t bytes) {
    if (!bytes) return;
    const auto e = strata::rt::memcpy(host, dev, bytes, strata::rt::CopyDeviceToHost);
    if (e != strata::rt::Ok) die("rt::memcpy D2H", strata::rt::error_string(e));
}

inline uint64_t rotl64(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }

void hash_update(uint64_t& h1, uint64_t& h2, const uint8_t* p, size_t n) {
    uint64_t len = n;
    for (int i = 0; i < 8; ++i) {
        h1 = (h1 ^ static_cast<uint8_t>(len >> (i * 8))) * 1099511628211ull;
        h2 = rotl64(h2, 7) ^ static_cast<uint8_t>(len >> (i * 8));
        h2 *= 0xbf58476d1ce4e5b9ull;
    }
    for (size_t i = 0; i < n; ++i) {
        h1 = (h1 ^ p[i]) * 1099511628211ull;
        h2 = rotl64(h2, 5) ^ p[i];
        h2 *= 0xbf58476d1ce4e5b9ull;
    }
}

struct Region {
    const void* dev;
    size_t bytes;
};

std::string hash_regions(const std::vector<Region>& regs) {
    uint64_t h1 = 1469598103934665603ull;
    uint64_t h2 = 0x9e3779b97f4a7c15ull;
    std::vector<uint8_t> tmp;
    for (const auto& r : regs) {
        if (!r.bytes) continue;
        tmp.resize(r.bytes);
        copy_out(tmp.data(), r.dev, r.bytes);
        hash_update(h1, h2, tmp.data(), tmp.size());
    }
    h2 ^= h2 >> 33;
    h2 *= 0xff51afd7ed558ccdull;
    h2 ^= h2 >> 33;
    h1 ^= h1 >> 33;
    h1 *= 0xc4ceb9fe1a85ec53ull;
    h1 ^= h1 >> 33;
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%016llx%016llx", static_cast<unsigned long long>(h1),
                  static_cast<unsigned long long>(h2));
    return std::string(buf);
}

// ---- 测试用例封装 ----

struct TestCase {
    std::string name;
    std::string block;
    std::function<void()> run;
    std::function<std::string()> hash;
};

struct CaseSpec {
    std::string name;
    std::string block;
    std::function<TestCase()> make;
};

std::vector<CaseSpec>& specs() {
    static std::vector<CaseSpec> v;
    return v;
}

void add_case(std::string name, std::string block, std::function<TestCase()> make) {
    specs().push_back({std::move(name), std::move(block), std::move(make)});
}

// ---- 1. GR（Hyper-connection read / write） ----

void register_gr_cases() {
    const int N = static_cast<int>(geom().n_embd);
    const int HC = static_cast<int>(geom().hc);
    const int LR = static_cast<int>(geom().hc_lr);
    const int HD = HC * N;

    for (int apply = 0; apply <= 1; ++apply) {
        for (int T : {1, 3}) {
            if (!apply && T != 1) continue;
            const std::string name = apply ? ("gr/read_apply_t" + std::to_string(T))
                                           : "gr/read_t1_noapply";
            add_case(name, "gr", [=]() -> TestCase {
                auto arena = make_arena();
                Rng r(0x1000u + static_cast<uint64_t>(apply * 10 + T));
                // 权重：R 的 down/up/inject 用 BF16 小权重，w_norm 接近 1。
                std::vector<uint16_t> wdown(static_cast<size_t>(LR) * HD);
                std::vector<uint16_t> wup(static_cast<size_t>(HD) * LR);
                std::vector<uint16_t> winj(static_cast<size_t>(HC) * HD);
                fill_bf16(wdown, r, 0.0015f);
                fill_bf16(wup, r, 0.0015f);
                fill_bf16(winj, r, 0.0015f);
                std::vector<float> wnorm(HD);
                fill_f_add(wnorm, 1.0f, r, 0.05f);
                const uint16_t* d_wdown = arena->upload(wdown);
                const uint16_t* d_wup = arena->upload(wup);
                const uint16_t* d_winj = arena->upload(winj);
                const float* d_wnorm = arena->upload(wnorm);

                std::vector<float> hR(static_cast<size_t>(T) * HD);
                std::vector<float> hbo(static_cast<size_t>(T) * N);
                std::vector<float> hinj(static_cast<size_t>(T) * HC);
                fill_f(hR, r, 0.1f);
                fill_f(hbo, r, 0.02f);
                fill_f(hinj, r, 0.05f);
                float* dR = arena->upload(hR);
                const float* dbo = arena->upload(hbo);
                const float* dinj = arena->upload(hinj);
                float* dlo = arena->arr<float>(static_cast<size_t>(T) * LR, true);
                float* drs = arena->arr<float>(static_cast<size_t>(T) * HC, true);
                float* dinj_out = arena->arr<float>(static_cast<size_t>(T) * HC, true);
                float* dmixed = arena->arr<float>(static_cast<size_t>(T) * N, true);
                float* dxn = arena->arr<float>(static_cast<size_t>(T) * HD, true);

                std::vector<FusedGrArgs> args(static_cast<size_t>(T));
                for (int t = 0; t < T; ++t) {
                    auto& a = args[t];
                    a.R = dR + static_cast<size_t>(t) * HD;
                    a.R_out = dR + static_cast<size_t>(t) * HD;
                    a.apply = apply != 0;
                    a.bo_prev = dbo + static_cast<size_t>(t) * N;
                    a.inj_prev = dinj + static_cast<size_t>(t) * HC;
                    a.w_norm = d_wnorm;
                    a.w_down = d_wdown;
                    a.w_up = d_wup;
                    a.w_inject = d_winj;
                    a.eps = 1e-6f;
                    a.lo = dlo + static_cast<size_t>(t) * LR;
                    a.rs = drs + static_cast<size_t>(t) * HC;
                    a.inject_out = dinj_out + static_cast<size_t>(t) * HC;
                    a.mixed = dmixed + static_cast<size_t>(t) * N;
                }
                TestCase c;
                c.name = name;
                c.block = "gr";
                c.run = [=]() {
                    fused_gr_read_multi(args.data(), T, dxn, g_stream);
                };
                c.hash = [=]() {
                    std::vector<Region> regs;
                    for (int t = 0; t < T; ++t) {
                        regs.push_back({dR + static_cast<size_t>(t) * HD, static_cast<size_t>(HD) * 4});
                        regs.push_back({dmixed + static_cast<size_t>(t) * N, static_cast<size_t>(N) * 4});
                        regs.push_back({dinj_out + static_cast<size_t>(t) * HC, static_cast<size_t>(HC) * 4});
                    }
                    return hash_regions(regs);
                };
                return c;
            });
        }
    }

    add_case("gr/write_multi_t3", "gr", [=]() -> TestCase {
        auto arena = make_arena();
        Rng r(0x1010u);
        const int T = 3;
        std::vector<float> hR(static_cast<size_t>(T) * HD), hbo(static_cast<size_t>(T) * N),
            hinj(static_cast<size_t>(T) * HC);
        fill_f(hR, r, 0.2f);
        fill_f(hbo, r, 0.1f);
        fill_f(hinj, r, 0.05f);
        const float* dR = arena->upload(hR);
        const float* dbo = arena->upload(hbo);
        const float* dinj = arena->upload(hinj);
        float* dout = arena->arr<float>(static_cast<size_t>(T) * HD, true);
        const GrShapes s{N, HC, LR};
        TestCase c;
        c.name = "gr/write_multi_t3";
        c.block = "gr";
        c.run = [=]() { gr_write_multi(dR, dbo, dinj, s, dout, T, g_stream); };
        c.hash = [=]() {
            return hash_regions({{dout, static_cast<size_t>(T) * HD * 4}});
        };
        return c;
    });
}

// ---- 2. GDN（verify / commit 路径：conv_l2 + ab + step_norm） ----

void register_gdn_cases() {
    const int N = static_cast<int>(geom().n_embd);
    const int HK = static_cast<int>(geom().ssm_k_heads);
    const int HV = static_cast<int>(geom().ssm_v_heads);
    const int S = static_cast<int>(geom().ssm_state_size);
    const int C = static_cast<int>(geom().ssm_conv_channels);
    const int D = static_cast<int>(geom().ssm_d_conv);
    const int ZN = HV * S;
    if (C != 2 * HK * S + HV * S || D != 4) {
        // 当前 q4_lite 编译几何应满足；若几何被修改，则显式失败而不是静默错测。
        die("gdn geometry mismatch");
    }

    for (int mode = 0; mode < 3; ++mode) {  // 0: verify T=1, 1: verify T=3, 2: commit T=1
        const bool commit = mode == 2;
        const int T = mode == 1 ? 3 : 1;
        const std::string name = mode == 0 ? "gdn/verify_t1"
                                : mode == 1 ? "gdn/verify_t3"
                                            : "gdn/commit_t1";
        add_case(name, "gdn", [=]() -> TestCase {
            auto arena = make_arena();
            Rng r(0x2000u + static_cast<uint64_t>(mode));

            std::vector<float> hist(static_cast<size_t>(C) * 3);
            std::vector<float> convw(static_cast<size_t>(C) * 4);
            std::vector<float> qkv(static_cast<size_t>(T) * C);
            fill_f(hist, r, 0.2f);
            fill_f(convw, r, 0.05f);
            fill_f(qkv, r, 0.4f);
            float* dhist = arena->upload(hist);
            const float* dconvw = arena->upload(convw);
            const float* dqkv = arena->upload(qkv);
            float* dh = arena->arr<float>(static_cast<size_t>(T) * C, true);

            std::vector<uint16_t> wa(static_cast<size_t>(HV) * N), wb(static_cast<size_t>(HV) * N);
            fill_bf16(wa, r, 0.002f);
            fill_bf16(wb, r, 0.002f);
            const uint16_t* dwa = arena->upload(wa);
            const uint16_t* dwb = arena->upload(wb);
            std::vector<float> dt(HV), ssm_a(HV);
            fill_f_add(dt, 0.5f, r, 0.1f);
            for (int i = 0; i < HV; ++i) ssm_a[i] = -0.05f - 0.1f * (r.next() & 1023u) / 1024.0f;
            const float* ddt = arena->upload(dt);
            const float* dssma = arena->upload(ssm_a);
            std::vector<float> hx(static_cast<size_t>(T) * N);
            fill_f(hx, r, 0.4f);
            const float* dx = arena->upload(hx);
            float* dgate = arena->arr<float>(static_cast<size_t>(T) * HV, true);
            float* dbeta = arena->arr<float>(static_cast<size_t>(T) * HV, true);

            std::vector<float> state(static_cast<size_t>(S) * HV * S);
            fill_f(state, r, 0.03f);
            float* dstate = arena->upload(state);
            std::vector<float> hz(static_cast<size_t>(T) * ZN);
            fill_f(hz, r, 0.3f);
            const float* dz = arena->upload(hz);
            std::vector<float> gamma(S);
            fill_f_add(gamma, 1.0f, r, 0.05f);
            const float* dgamma = arena->upload(gamma);
            float* dy = arena->arr<float>(static_cast<size_t>(T) * ZN, true);
            const int32_t* dkeep = nullptr;
            if (commit) {
                std::vector<int32_t> keep{1};
                dkeep = arena->upload(keep);
            }

            TestCase c;
            c.name = name;
            c.block = "gdn";
            c.run = [=]() {
                gdn_conv_l2_multi(dhist, dqkv, dconvw, dh, C, 2 * HK, 1e-6f, T, g_stream, 0, commit);
                gdn_ab_multi(dx, dwa, dwb, ddt, dssma, dgate, dbeta, N, HV, T, g_stream);
                if (!commit) {
                    gdn_step_norm_multi(dstate, dh, C, dgate, dbeta, dz, dgamma, 1e-6f, dy, HK, HV, T,
                                        nullptr, g_stream, 0, nullptr);
                } else {
                    GdnGroups gg{};
                    gg.state[0] = dstate;
                    gg.keep[0] = dkeep;
                    gg.first[0] = 0;
                    gg.ntok[0] = 1;
                    gg.n = 1;
                    gdn_step_norm_groups(gg, dh, C, dgate, dbeta, dz, dgamma, 1e-6f, dy, HK, HV, true, g_stream,
                                         false);
                }
            };
            c.hash = [=]() {
                std::vector<Region> regs;
                regs.push_back({dh, static_cast<size_t>(T) * C * 4});
                regs.push_back({dgate, static_cast<size_t>(T) * HV * 4});
                regs.push_back({dbeta, static_cast<size_t>(T) * HV * 4});
                regs.push_back({dy, static_cast<size_t>(T) * ZN * 4});
                if (commit) {
                    regs.push_back({dhist, static_cast<size_t>(C) * 3 * 4});
                    regs.push_back({dstate, static_cast<size_t>(S) * HV * S * 4});
                }
                return hash_regions(regs);
            };
            return c;
        });
    }
}

// ---- 3. QSA（indexer 选择 + decode attention） ----

struct QsaFixture {
    QsaShapes s;
    int64_t max_blocks = 1026;
    int64_t cap = 2051;
    std::shared_ptr<Arena> arena;
    const float* pooled = nullptr;
    const float* dead = nullptr;
    const float* q_idx = nullptr;
    const int32_t* steps = nullptr;
    float* scores = nullptr;
    int32_t* ids = nullptr;
    int nq = 1;

    void build_index(const std::vector<int64_t>& positions, uint64_t seed) {
        arena = make_arena();
        s = qsa_real_shapes();
        nq = static_cast<int>(positions.size());
        Rng r(seed);
        std::vector<float> hpooled(static_cast<size_t>(max_blocks) * s.idx_dim);
        std::vector<float> hdead(static_cast<size_t>(s.idx_dim));
        std::vector<float> hq(static_cast<size_t>(nq) * s.idx_n_head * s.idx_dim);
        fill_f(hpooled, r, 0.5f);
        fill_f(hdead, r, 0.5f);
        fill_f(hq, r, 0.5f);
        pooled = arena->upload(hpooled);
        dead = arena->upload(hdead);
        q_idx = arena->upload(hq);
        std::vector<int32_t> hsteps(static_cast<size_t>(nq) * kStepCount, 0);
        for (int q = 0; q < nq; ++q) qsa_step_fill(hsteps.data() + static_cast<size_t>(q) * kStepCount, positions[q], s);
        steps = arena->upload(hsteps);
        scores = arena->arr<float>(static_cast<size_t>(nq) * max_blocks, true);
        std::vector<int32_t> hids(static_cast<size_t>(nq) * cap, -1);
        ids = arena->upload(hids);
        // 先把选择跑出来，后续 attention 直接使用这批合法 ids。
        qsa_block_scores(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, g_stream, -1);
        qsa_block_topk(scores, steps, nq, max_blocks, cap, s, ids, g_stream, -1);
        if (strata::rt::stream_sync(g_stream) != strata::rt::Ok) check_rt("qsa index setup");
    }
};

void register_qsa_cases() {
    // Indexer：T=1 与 T=3（不同 pos）。
    add_case("qsa/index_t1_pos4095", "qsa", [=]() -> TestCase {
        auto fx = std::make_shared<QsaFixture>();
        fx->build_index({4095}, 0x3001u);
        TestCase c;
        c.name = "qsa/index_t1_pos4095";
        c.block = "qsa";
        c.run = [=]() {
            qsa_block_scores(fx->pooled, fx->dead, fx->q_idx, fx->steps, fx->nq, fx->max_blocks, fx->s, fx->scores,
                             g_stream, -1);
            qsa_block_topk(fx->scores, fx->steps, fx->nq, fx->max_blocks, fx->cap, fx->s, fx->ids, g_stream, -1);
        };
        c.hash = [=]() {
            return hash_regions({
                {fx->scores, static_cast<size_t>(fx->nq) * fx->max_blocks * 4},
                {fx->ids, static_cast<size_t>(fx->nq) * fx->cap * 4},
            });
        };
        return c;
    });

    add_case("qsa/index_t3_pos1023_2047_4095", "qsa", [=]() -> TestCase {
        auto fx = std::make_shared<QsaFixture>();
        fx->build_index({1023, 2047, 4095}, 0x3002u);
        TestCase c;
        c.name = "qsa/index_t3_pos1023_2047_4095";
        c.block = "qsa";
        c.run = [=]() {
            qsa_block_scores(fx->pooled, fx->dead, fx->q_idx, fx->steps, fx->nq, fx->max_blocks, fx->s, fx->scores,
                             g_stream, -1);
            qsa_block_topk(fx->scores, fx->steps, fx->nq, fx->max_blocks, fx->cap, fx->s, fx->ids, g_stream, -1);
        };
        c.hash = [=]() {
            return hash_regions({
                {fx->scores, static_cast<size_t>(fx->nq) * fx->max_blocks * 4},
                {fx->ids, static_cast<size_t>(fx->nq) * fx->cap * 4},
            });
        };
        return c;
    });

    struct AttnCase {
        std::string name;
        bool int8;
        int n_kv;
        std::vector<int64_t> positions;
    };
    const std::vector<AttnCase> attn_cases = {
        {"qsa/attn_fp16_nkv512_pos511", false, 512, {511}},
        {"qsa/attn_fp16_nkv4096_pos4095", false, 4096, {4095}},
        {"qsa/attn_int8_nkv4096_pos4095", true, 4096, {4095}},
        {"qsa/attn_fp16_batch3_nkv4096", false, 4096, {1023, 2047, 4095}},
    };
    for (const auto& ac : attn_cases) {
        add_case(ac.name, "qsa", [=]() -> TestCase {
            auto fx = std::make_shared<QsaFixture>();
            fx->build_index(ac.positions, 0x3010u + static_cast<uint64_t>(ac.n_kv) + (ac.int8 ? 1 : 0));
            const QsaShapes& s = fx->s;
            const int nq = static_cast<int>(ac.positions.size());
            const int64_t page_size = s.page_size;
            const int64_t pages = ac.n_kv / page_size;
            const int64_t cells = pages * page_size;
            const int64_t heads = s.n_head;
            const int64_t kv = s.n_head_kv;
            const int64_t hd = s.head_dim;
            Rng r(0x3100u + static_cast<uint64_t>(ac.n_kv) + (ac.int8 ? 5 : 0));
            std::vector<uint16_t> hk, hv;
            std::vector<int8_t> hkq, hvq;
            std::vector<uint16_t> hks, hvs;
            if (!ac.int8) {
                hk.resize(static_cast<size_t>(cells) * kv * hd);
                hv.resize(static_cast<size_t>(cells) * kv * hd);
                fill_h(hk, r, 0.2f);
                fill_h(hv, r, 0.2f);
            } else {
                hkq.resize(static_cast<size_t>(cells) * kv * hd);
                hvq.resize(static_cast<size_t>(cells) * kv * hd);
                fill_i8(hkq, r, 100);
                fill_i8(hvq, r, 100);
                const int64_t sb = hd / 64;
                hks.resize(static_cast<size_t>(cells) * kv * sb, f2h(0.01f));
                hvs.resize(static_cast<size_t>(cells) * kv * sb, f2h(0.01f));
            }
            std::vector<int32_t> hpt(pages);
            for (int64_t i = 0; i < pages; ++i) hpt[i] = static_cast<int32_t>((i * 7 + 3) % pages);
            std::vector<float> hq(static_cast<size_t>(nq) * heads * hd);
            fill_f(hq, r, 0.4f);

            QsaAttnPools pools;
            if (!ac.int8) {
                pools.k_pool = fx->arena->upload(hk);
                pools.v_pool = fx->arena->upload(hv);
                pools.storage = strata::memory::KvFormat::Fp16;
            } else {
                pools.k_q = fx->arena->upload(hkq);
                pools.v_q = fx->arena->upload(hvq);
                pools.k_scale = fx->arena->upload(hks);
                pools.v_scale = fx->arena->upload(hvs);
                pools.storage = strata::memory::KvFormat::Int8;
            }
            pools.fp8 = false;
            pools.page_table = fx->arena->upload(hpt);
            const float* dq = fx->arena->upload(hq);
            const uint64_t nsc = qsa_decode_attn_scratch_floats(fx->cap, s) * static_cast<uint64_t>(nq);
            float* dscratch = fx->arena->arr<float>(static_cast<size_t>(nsc), true);
            float* dattn = fx->arena->arr<float>(static_cast<size_t>(nq) * heads * hd, true);

            TestCase c;
            c.name = ac.name;
            c.block = "qsa";
            c.run = [=]() {
                // 生产 ACE 路径用 batch 统一 nq=1/3（step 尾部传 cap=0，会被 ACE filter 拒绝）。
                qsa_decode_attn_batch(dq, pools, fx->ids, fx->steps, fx->cap, s, dscratch, dattn, nq, g_stream);
            };
            c.hash = [=]() {
                return hash_regions({{dattn, static_cast<size_t>(nq) * heads * hd * 4}});
            };
            return c;
        });
    }
}

// ---- 4. 路由（router_top10 & native_router_topk_logits） ----

void register_router_cases() {
    const int NE = static_cast<int>(geom().n_expert);
    const int K = static_cast<int>(geom().n_expert_used);
    for (bool native : {false, true}) {
        for (int T : {1, 3}) {
            const std::string name = std::string("moe_router/") + (native ? "native_topk_t" : "top10_t") +
                                     std::to_string(T);
            add_case(name, "moe_router", [=]() -> TestCase {
                auto arena = make_arena();
                Rng r(0x4000u + static_cast<uint64_t>(T) + (native ? 100 : 0));
                std::vector<float> logits(static_cast<size_t>(T) * NE);
                fill_f(logits, r, 1.0f);
                const float* dlogits = arena->upload(logits);
                int32_t* dids = arena->arr<int32_t>(static_cast<size_t>(T) * K, true);
                float* dw = arena->arr<float>(static_cast<size_t>(T) * K, true);
                TestCase c;
                c.name = name;
                c.block = "moe_router";
                c.run = [=]() {
                    if (native) {
                        native_router_topk_logits(dlogits, dids, dw, T, g_stream);
                    } else {
                        router_top10(dlogits, T, NE, K, dids, dw, g_stream);
                    }
                };
                c.hash = [=]() {
                    return hash_regions({
                        {dids, static_cast<size_t>(T) * K * 4},
                        {dw, static_cast<size_t>(T) * K * 4},
                    });
                };
                return c;
            });
        }
    }
}

// ---- 5. MoE 专家（native_expert_grouped + native_moe_combine_multi） ----

uint32_t block_bytes_for(int type) {
    switch (type) {
        case 8: return 34;   // Q8_0
        case 12: return 144; // Q4_K
        case 13: return 176; // Q5_K
        case 14: return 210; // Q6_K
        case 23: return 136; // IQ4_XS
        default: die("unsupported ggml type");
    }
}
uint32_t block_values_for(int type) { return type == 8 ? 32 : 256; }

// Q4_0 选择器谓词表：每行 rank/32 个 18 字节块（fp16 d + 16 字节 nibble），d 在每块偏移 0。
void patch_q4_0_rows(uint8_t* base, size_t row_bytes, int rows, float dscale = 0.002f) {
    const uint16_t dhalf = f2h(dscale);
    const size_t blocks_per_row = row_bytes / 18;
    for (int row = 0; row < rows; ++row) {
        uint8_t* p = base + static_cast<size_t>(row) * row_bytes;
        for (size_t b = 0; b < blocks_per_row; ++b) {
            p[b * 18] = static_cast<uint8_t>(dhalf & 0xff);
            p[b * 18 + 1] = static_cast<uint8_t>(dhalf >> 8);
        }
    }
}
uint32_t scale_patch_off(int type) {
    switch (type) {
        case 8: return 0;
        case 12: return 0;
        case 13: return 0;
        case 14: return 208;
        case 23: return 0;
        default: die("unsupported ggml type");
    }
}
uint32_t dmin_patch_off(int type) { return (type == 12 || type == 13) ? 2 : 0; }
bool has_dmin(int type) { return type == 12 || type == 13; }

void patch_matrix_rows(uint8_t* base, size_t row_bytes, int rows, int type, float dscale = 0.002f) {
    const uint32_t bs = block_bytes_for(type);
    const uint32_t doff = scale_patch_off(type);
    const uint16_t dhalf = f2h(dscale);
    const uint16_t dmhalf = f2h(dscale * 0.5f);
    const size_t blocks_per_row = row_bytes / bs;
    for (int row = 0; row < rows; ++row) {
        uint8_t* p = base + static_cast<size_t>(row) * row_bytes;
        for (size_t b = 0; b < blocks_per_row; ++b) {
            uint8_t* blk = p + b * bs;
            blk[doff] = static_cast<uint8_t>(dhalf & 0xff);
            blk[doff + 1] = static_cast<uint8_t>(dhalf >> 8);
            if (has_dmin(type)) {
                const uint32_t off = dmin_patch_off(type);
                blk[off] = static_cast<uint8_t>(dmhalf & 0xff);
                blk[off + 1] = static_cast<uint8_t>(dmhalf >> 8);
            }
        }
    }
}

void register_moe_expert_cases() {
    const int N = static_cast<int>(geom().n_embd);
    const int FF = static_cast<int>(geom().n_ff);
    const int K = static_cast<int>(geom().n_expert_used);
    struct Fmt { int gu, d; };
    const std::vector<Fmt> fmts = {{23, 13}, {12, 13}, {12, 14}, {13, 13}, {13, 14}};

    auto make_case = [=](const std::string& name, int gu, int d, int T) -> TestCase {
        auto arena = make_arena();
        Rng r(0x5000u + static_cast<uint64_t>(gu * 100 + d) * 10 + static_cast<uint64_t>(T));
        if (!native_expert_supported(gu, d, N, FF)) {
            die("native_expert_supported false", name.c_str());
        }
        const NativeExpertLayout L = native_expert_layout(gu, d, N, FF);
        const int n_groups = K;
        std::vector<unsigned long long> addrs(n_groups, 0);
        for (int g = 0; g < n_groups; ++g) {
            std::vector<uint8_t> blob(L.bytes);
            fill_bits(blob, r);
            // gate/up 用 gu 类型，down 用 d 类型
            patch_matrix_rows(blob.data(), L.gu_row, FF, gu);
            patch_matrix_rows(blob.data() + L.up_off, L.gu_row, FF, gu);
            patch_matrix_rows(blob.data() + L.down_off, L.d_row, N, d);
            uint8_t* db = static_cast<uint8_t*>(arena->upload_bytes(blob));
            addrs[static_cast<size_t>(g)] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(db));
        }
        const unsigned long long* dgrp_ptr = arena->upload(addrs);

        int n_entries;
        std::vector<int32_t> hstart(n_groups + 1, 0);
        std::vector<int32_t> hent_tok, hent_dst;
        if (T == 1) {
            n_entries = K;
            for (int g = 0; g < K; ++g) {
                hstart[g] = g;
                hent_tok.push_back(0);
                hent_dst.push_back(g);
            }
            hstart[K] = K;
        } else {
            // 3 token × 8 专家：每个 token 选择全部 8 组；按组连续排列 entries，ent_dst = token*K + slot。
            n_entries = T * K;
            hent_tok.resize(static_cast<size_t>(n_entries));
            hent_dst.resize(static_cast<size_t>(n_entries));
            for (int g = 0; g < n_groups; ++g) {
                hstart[g] = g * T;
                for (int t = 0; t < T; ++t) {
                    const int e = g * T + t;
                    const int k = ((g - t) % K + K) % K;
                    hent_tok[static_cast<size_t>(e)] = t;
                    hent_dst[static_cast<size_t>(e)] = t * K + k;
                }
            }
            hstart[n_groups] = n_entries;
        }
        const int32_t* dstart = arena->upload(hstart);
        const int32_t* dent_tok = arena->upload(hent_tok);
        const int32_t* dent_dst = arena->upload(hent_dst);
        const std::vector<int32_t> hng{static_cast<int32_t>(n_groups)};
        const int32_t* dng = arena->upload(hng);

        std::vector<float> hx(static_cast<size_t>(T) * N);
        fill_f(hx, r, 0.5f);
        const float* dx = arena->upload(hx);
        const size_t xq_bytes = static_cast<size_t>(T) * (N / 32) * 36;
        uint8_t* dxq = arena->arr<uint8_t>(xq_bytes, true);
        native_quantize_q8_1(dx, dxq, N, T, g_stream);
        if (strata::rt::stream_sync(g_stream) != strata::rt::Ok) check_rt("moe quantize setup");

        const size_t scratch_bytes = native_expert_scratch_bytes(n_entries, FF);
        void* dscratch = arena->alloc(scratch_bytes, true);
        float* dparts = arena->arr<float>(static_cast<size_t>(n_entries) * N, true);
        std::vector<float> hw(static_cast<size_t>(T) * K);
        for (auto& v : hw) v = 0.05f + 0.2f * (0.5f + r.f(1.0f));
        const float* dw = arena->upload(hw);
        std::vector<float> hshared(static_cast<size_t>(T) * N);
        fill_f(hshared, r, 0.1f);
        const float* dshared = arena->upload(hshared);
        float* dout = arena->arr<float>(static_cast<size_t>(T) * N, true);

        TestCase c;
        c.name = name;
        c.block = "moe_experts";
        c.run = [=]() {
            native_expert_grouped(L, dgrp_ptr, dstart, dng, dent_dst, dent_tok, n_groups, n_entries, dxq, dscratch,
                                  dparts, g_stream);
            native_moe_combine_multi(dparts, dw, dshared, dout, N, K, T, g_stream);
        };
        c.hash = [=]() {
            return hash_regions({
                {dparts, static_cast<size_t>(n_entries) * N * 4},
                {dout, static_cast<size_t>(T) * N * 4},
            });
        };
        return c;
    };

    for (const auto& f : fmts) {
        const std::string nm = "moe_experts/fmt_" + std::to_string(f.gu) + "_" + std::to_string(f.d) + "_t1";
        add_case(nm, "moe_experts", [=]() -> TestCase { return make_case(nm, f.gu, f.d, 1); });
    }
    add_case("moe_experts/fmt_23_13_t3", "moe_experts",
             [=]() -> TestCase { return make_case("moe_experts/fmt_23_13_t3", 23, 13, 3); });
}

// ---- 6. Dense 投影（native_mmvq / native_q8_0_mmvq） ----

void register_dense_cases() {
    struct DenseCfg {
        std::string name;
        int type;
        int n_in;
        int n_out;
        int ncols;
        bool direct_q80;
    };
    const std::vector<DenseCfg> cfgs = {
        {"dense/q8_0_2048x2048_c1", 8, 2048, 2048, 1, false},
        {"dense/q8_0_2048x2048_c3", 8, 2048, 2048, 3, false},
        // Q4_K/Q5_K/Q6_K/IQ4_XS 的单列 wave 内核目前没有 ACE 映射；专家里的这些格式已由 moe_experts 覆盖。
        {"dense/q8_0_2048x512_c1", 8, 2048, 512, 1, false},
        {"dense/q8_0_native_direct_2048x2048_c1", 8, 2048, 2048, 1, true},
    };
    for (const auto& dc : cfgs) {
        add_case(dc.name, "dense", [=]() -> TestCase {
            auto arena = make_arena();
            Rng r(0x6000u + static_cast<uint64_t>(dc.type) * 1000 + dc.n_out + dc.ncols * 7 +
                  (dc.direct_q80 ? 3 : 0));
            const uint32_t bs = block_bytes_for(dc.type);
            const size_t blocks_per_row = static_cast<size_t>(dc.n_in) / block_values_for(dc.type);
            const size_t row_bytes = blocks_per_row * bs;
            std::vector<uint8_t> hw(static_cast<size_t>(dc.n_out) * row_bytes);
            fill_bits(hw, r);
            patch_matrix_rows(hw.data(), row_bytes, dc.n_out, dc.type);
            const void* dw = arena->upload_bytes(hw);

            std::vector<float> hx(static_cast<size_t>(dc.ncols) * dc.n_in);
            fill_f(hx, r, 0.4f);
            const float* dx = arena->upload(hx);
            uint8_t* dxq = arena->arr<uint8_t>(static_cast<size_t>(dc.ncols) * (dc.n_in / 32) * 36, true);
            native_quantize_q8_1(dx, dxq, dc.n_in, dc.ncols, g_stream);
            if (strata::rt::stream_sync(g_stream) != strata::rt::Ok) check_rt("dense quantize setup");
            float* dy = arena->arr<float>(static_cast<size_t>(dc.ncols) * dc.n_out, true);

            TestCase c;
            c.name = dc.name;
            c.block = "dense";
            c.run = [=]() {
                if (dc.direct_q80) {
                    native_q8_0_mmvq(dw, dxq, dy, dc.n_in, dc.n_out, dc.ncols, g_stream);
                } else {
                    native_mmvq(dc.type, dw, dxq, dy, dc.n_in, dc.n_out, dc.ncols, g_stream);
                }
            };
            c.hash = [=]() {
                return hash_regions({{dy, static_cast<size_t>(dc.ncols) * dc.n_out * 4}});
            };
            return c;
        });
    }
}

// ---- 7. PLE ----

void register_ple_cases() {
    add_case("ple/block_t1", "ple", [=]() -> TestCase {
        auto arena = make_arena();
        Rng r(0x7001u);
        const int N = NG_N_EMBD;
        const int HCD = NG_HC_DIM;
        PleWeights w{};
        // 2560/10240 只适用于完整 Qwen4；当前编译几何 (q4_lite) 用 ngram.hpp 的常量。
        w.key_bf16 = nullptr;
        w.value_bf16 = nullptr;
        std::vector<uint16_t> keyb(static_cast<size_t>(HCD) * N);
        std::vector<uint16_t> valb(static_cast<size_t>(N) * N);
        for (auto& v : keyb) {
            const uint16_t bits = static_cast<uint16_t>(0x3a00u | (r.next() & 0x7fu));
            v = static_cast<uint16_t>(bits | ((r.next() & 1u) ? 0x8000u : 0u));
        }
        for (auto& v : valb) {
            const uint16_t bits = static_cast<uint16_t>(0x3a00u | (r.next() & 0x7fu));
            v = static_cast<uint16_t>(bits | ((r.next() & 1u) ? 0x8000u : 0u));
        }
        w.key_bf16 = arena->upload(keyb);
        w.value_bf16 = arena->upload(valb);
        std::vector<float> nk(HCD), nq(HCD), nc(HCD);
        fill_f_add(nk, 1.0f, r, 0.08f);
        fill_f_add(nq, 1.0f, r, 0.08f);
        fill_f_add(nc, 1.0f, r, 0.08f);
        w.norm_key = arena->upload(nk);
        w.norm_query = arena->upload(nq);
        w.norm_conv = arena->upload(nc);
        std::vector<uint16_t> c1(static_cast<size_t>(4) * HCD);
        fill_h(c1, r, 0.02f);
        w.conv1d_f16 = arena->upload(c1);

        std::vector<float> emb(N), hidden(HCD), hist(static_cast<size_t>(NG_HIST) * HCD);
        fill_f(emb, r, 0.5f);
        fill_f(hidden, r, 0.5f);
        fill_f(hist, r, 0.2f);
        const float* demb = arena->upload(emb);
        const float* dhidden = arena->upload(hidden);
        float* dhist = arena->upload(hist);
        void* scratch = arena->alloc(static_cast<size_t>(ple_block_scratch_bytes()), true);

        PleOut out{};
        out.key = arena->arr<float>(HCD, true);
        out.value = arena->arr<float>(N, true);
        out.gate = arena->arr<float>(NG_HC, true);
        out.gated = arena->arr<float>(HCD, true);
        out.normalized = arena->arr<float>(HCD, true);
        out.conv = arena->arr<float>(HCD, true);
        out.result = arena->arr<float>(HCD, true);

        TestCase c;
        c.name = "ple/block_t1";
        c.block = "ple";
        c.run = [=]() mutable {
            ple_block(demb, dhidden, dhist, w, out, scratch, g_stream);
            ple_history_advance(dhist, out.normalized, g_stream);
        };
        c.hash = [=]() {
            return hash_regions({
                {out.key, static_cast<size_t>(HCD) * 4},
                {out.value, static_cast<size_t>(N) * 4},
                {out.gate, static_cast<size_t>(NG_HC) * 4},
                {out.gated, static_cast<size_t>(HCD) * 4},
                {out.normalized, static_cast<size_t>(HCD) * 4},
                {out.conv, static_cast<size_t>(HCD) * 4},
                {out.result, static_cast<size_t>(HCD) * 4},
                {dhist, static_cast<size_t>(NG_HIST) * HCD * 4},
            });
        };
        return c;
    });
}

// ---- 8. Head + Sampler ----

void register_head_sampler_cases() {
    add_case("head/gemv_q8_vocab_c1", "head_sampler", [=]() -> TestCase {
        auto arena = make_arena();
        Rng r(0x8001u);
        const int N = static_cast<int>(geom().n_embd);
        const int V = static_cast<int>(geom().n_vocab);
        const size_t row_bytes = static_cast<size_t>(N) / 32 * 34;
        std::vector<uint8_t> hw(static_cast<size_t>(V) * row_bytes);
        fill_bits(hw, r);
        patch_matrix_rows(hw.data(), row_bytes, V, 8);
        const void* dw = arena->upload_bytes(hw);
        std::vector<float> hx(N);
        fill_f(hx, r, 0.4f);
        const float* dx = arena->upload(hx);
        uint8_t* dxq = arena->arr<uint8_t>(static_cast<size_t>(N / 32) * 36, true);
        native_quantize_q8_1(dx, dxq, N, 1, g_stream);
        if (strata::rt::stream_sync(g_stream) != strata::rt::Ok) check_rt("head quantize setup");
        float* dy = arena->arr<float>(V, true);
        TestCase c;
        c.name = "head/gemv_q8_vocab_c1";
        c.block = "head_sampler";
        c.run = [=]() { native_q8_0_mmvq(dw, dxq, dy, N, V, 1, g_stream); };
        c.hash = [=]() { return hash_regions({{dy, static_cast<size_t>(V) * 4}}); };
        return c;
    });

    auto make_sampler = [=](const std::string& name, int T, bool greedy, bool penalties) -> TestCase {
        auto arena = make_arena();
        Rng r(0x8100u + static_cast<uint64_t>(T) + (greedy ? 10 : 0) + (penalties ? 100 : 0));
        const int V = static_cast<int>(geom().n_vocab);
        std::vector<float> logits(static_cast<size_t>(T) * V);
        // 适度范围的 logits，保证 softmax 不溢出且 greedy 有明确最大值。
        for (auto& v : logits) v = r.f(3.0f);
        const float* dlogits = arena->upload(logits);
        int32_t* dout = arena->arr<int32_t>(static_cast<size_t>(T), true);
        int32_t* dhist = nullptr;
        int hist_len = 0;
        if (penalties) {
            hist_len = 64;
            std::vector<int32_t> hhist(static_cast<size_t>(T) * hist_len);
            for (auto& v : hhist) v = (r.next() & 3u) ? r.i(V) : -1;
            dhist = arena->upload(hhist);
        }
        SamplerParams p{};
        p.top_k = greedy ? 1 : 40;
        p.top_p = 0.95f;
        p.min_p = 0.02f;
        p.temperature = greedy ? 0.0f : 0.8f;
        p.min_keep = 1;
        p.penalty_last_n = penalties ? 32 : 0;
        p.penalty_repeat = penalties ? 1.1f : 1.0f;
        p.penalty_freq = penalties ? 0.15f : 0.0f;
        p.penalty_present = penalties ? 0.2f : 0.0f;
        p.seed = 1234567;
        p.counter = 0;
        p.greedy = greedy;
        p.logit_bias = nullptr;
        p.gumbel = false;
        TestCase c;
        c.name = name;
        c.block = "head_sampler";
        c.run = [=]() {
            sample_tokens(dlogits, T, V, dhist, hist_len, p, dout, g_stream);
        };
        c.hash = [=]() { return hash_regions({{dout, static_cast<size_t>(T) * 4}}); };
        return c;
    };
    add_case("sampler/greedy_t3", "head_sampler", [=]() { return make_sampler("sampler/greedy_t3", 3, true, false); });
    add_case("sampler/greedy_penalties_t1", "head_sampler",
             [=]() { return make_sampler("sampler/greedy_penalties_t1", 1, true, true); });
    add_case("sampler/stochastic_penalties_t2", "head_sampler",
             [=]() { return make_sampler("sampler/stochastic_penalties_t2", 2, false, true); });
}

// ---- 9. DFlash2 草稿块 ----

void register_df2_cases() {
    constexpr int H = 2048;
    constexpr int NH = 16;
    constexpr int NKV = 2;
    constexpr int HD = 128;
    constexpr int I = 6144;
    constexpr int B = 8;
    constexpr int RANK = 256;
    constexpr int KRING = 2064; // core/dflash2.hpp kRing

    // 生成 tiled Q8_0 权重（qs 平面 + d 平面）：先造 GGUF Q8_0 blocks，再调生产 df2_q8_tile。
    struct TiledW {
        uint8_t* dev = nullptr;
        size_t bytes = 0;
    };
    auto make_tiled = [&](Arena& arena, Rng& r, int n_out, int n_in) -> TiledW {
        const size_t blocks = static_cast<size_t>(n_out) * (n_in / 32);
        std::vector<uint8_t> hb(blocks * 34);
        fill_bits(hb, r);
        patch_matrix_rows(hb.data(), static_cast<size_t>(n_in / 32) * 34, n_out, 8);
        const uint8_t* db = static_cast<const uint8_t*>(arena.upload_bytes(hb));
        const size_t qs_bytes = static_cast<size_t>(n_out) * n_in;
        const size_t d_bytes = blocks * 2;
        uint8_t* dw = arena.arr<uint8_t>(qs_bytes + d_bytes, true);
        df2_q8_tile(db, dw, reinterpret_cast<uint16_t*>(dw + qs_bytes), n_in, static_cast<int>(blocks), g_stream);
        if (strata::rt::stream_sync(g_stream) != strata::rt::Ok) check_rt("df2_q8_tile setup");
        return {dw, qs_bytes + d_bytes};
    };

    // 9.1 QKV 投影（ncols=1 与 ncols=6）
    for (int ncols : {1, 6}) {
        const std::string name = "df2/gemm_qkv_c" + std::to_string(ncols);
        add_case(name, "df2_draft", [=]() -> TestCase {
            auto arena = make_arena();
            Rng r(0x9000u + static_cast<uint64_t>(ncols));
            TiledW wq = make_tiled(*arena, r, NH * HD, H);
            TiledW wk = make_tiled(*arena, r, NKV * HD, H);
            TiledW wv = make_tiled(*arena, r, NKV * HD, H);
            std::vector<float> hx(static_cast<size_t>(ncols) * H);
            fill_f(hx, r, 0.5f);
            const float* dx = arena->upload(hx);
            int8_t* dxq = arena->arr<int8_t>(static_cast<size_t>(ncols) * H, true);
            float* dxd = arena->arr<float>(static_cast<size_t>(ncols) * (H / 32), true);
            float* dyq = arena->arr<float>(static_cast<size_t>(ncols) * (NH * HD), true);
            float* dyk = arena->arr<float>(static_cast<size_t>(ncols) * (NKV * HD), true);
            float* dyv = arena->arr<float>(static_cast<size_t>(ncols) * (NKV * HD), true);
            TestCase c;
            c.name = name;
            c.block = "df2_draft";
            c.run = [=]() {
                df2_quant_rows(dx, H, ncols, dxq, dxd, g_stream);
                Df2Mat mats[3] = {{wq.dev, dyq, NH * HD, false},
                                  {wk.dev, dyk, NKV * HD, false},
                                  {wv.dev, dyv, NKV * HD, false}};
                df2_gemm(mats, 3, dxq, dxd, H, ncols, g_stream);
            };
            c.hash = [=]() {
                return hash_regions({
                    {dyq, static_cast<size_t>(ncols) * (NH * HD) * 4},
                    {dyk, static_cast<size_t>(ncols) * (NKV * HD) * 4},
                    {dyv, static_cast<size_t>(ncols) * (NKV * HD) * 4},
                });
            };
            return c;
        });
    }

    // 9.2 MLP gate/up + swiglu_quant + down（ncols=6）
    add_case("df2/gemm_mlp_c6", "df2_draft", [=]() -> TestCase {
        const int ncols = 6;
        auto arena = make_arena();
        Rng r(0x9010u);
        TiledW wg = make_tiled(*arena, r, I, H);
        TiledW wu = make_tiled(*arena, r, I, H);
        TiledW wd = make_tiled(*arena, r, H, I);
        std::vector<float> hx(static_cast<size_t>(ncols) * H);
        fill_f(hx, r, 0.5f);
        const float* dx = arena->upload(hx);
        int8_t* dxq1 = arena->arr<int8_t>(static_cast<size_t>(ncols) * H, true);
        float* dxd1 = arena->arr<float>(static_cast<size_t>(ncols) * (H / 32), true);
        float* dg = arena->arr<float>(static_cast<size_t>(ncols) * I, true);
        float* du = arena->arr<float>(static_cast<size_t>(ncols) * I, true);
        int8_t* dxq2 = arena->arr<int8_t>(static_cast<size_t>(ncols) * I, true);
        float* dxd2 = arena->arr<float>(static_cast<size_t>(ncols) * (I / 32), true);
        float* ddown = arena->arr<float>(static_cast<size_t>(ncols) * H, true);
        TestCase c;
        c.name = "df2/gemm_mlp_c6";
        c.block = "df2_draft";
        c.run = [=]() {
            df2_quant_rows(dx, H, ncols, dxq1, dxd1, g_stream);
            Df2Mat gu[2] = {{wg.dev, dg, I, false}, {wu.dev, du, I, false}};
            df2_gemm(gu, 2, dxq1, dxd1, H, ncols, g_stream);
            df2_swiglu_quant(dg, du, ncols, I, dxq2, dxd2, g_stream);
            Df2Mat dm[1] = {{wd.dev, ddown, H, false}};
            df2_gemm(dm, 1, dxq2, dxd2, I, ncols, g_stream);
        };
        c.hash = [=]() {
            return hash_regions({
                {dg, static_cast<size_t>(ncols) * I * 4},
                {du, static_cast<size_t>(ncols) * I * 4},
                {ddown, static_cast<size_t>(ncols) * H * 4},
                {dxq2, static_cast<size_t>(ncols) * I},
                {dxd2, static_cast<size_t>(ncols) * (I / 32) * 4},
            });
        };
        return c;
    });

    // 9.3 conv_quant / conv_rms_quant
    add_case("df2/conv_quant_c8", "df2_draft", [=]() -> TestCase {
        auto arena = make_arena();
        Rng r(0x9020u);
        const int group = 16;
        const int dyn_stride = 4 * (H / group);
        std::vector<float> hx(static_cast<size_t>(B) * H), hdyn(static_cast<size_t>(B) * dyn_stride),
            hbase(static_cast<size_t>(2) * H);
        fill_f(hx, r, 0.5f);
        fill_f(hdyn, r, 0.3f);
        fill_f(hbase, r, 0.3f);
        const float* dx = arena->upload(hx);
        const float* ddyn = arena->upload(hdyn);
        const float* dbase = arena->upload(hbase);
        int8_t* dxq = arena->arr<int8_t>(static_cast<size_t>(B) * H, true);
        float* dxd = arena->arr<float>(static_cast<size_t>(B) * (H / 32), true);
        TestCase c;
        c.name = "df2/conv_quant_c8";
        c.block = "df2_draft";
        c.run = [=]() {
            df2_conv_quant(dx, ddyn, dyn_stride, dbase, B, H, group, dxq, dxd, g_stream);
        };
        c.hash = [=]() {
            return hash_regions({
                {dxq, static_cast<size_t>(B) * H},
                {dxd, static_cast<size_t>(B) * (H / 32) * 4},
            });
        };
        return c;
    });

    add_case("df2/conv_rms_quant_c8", "df2_draft", [=]() -> TestCase {
        auto arena = make_arena();
        Rng r(0x9021u);
        const int group = 16;
        const int dyn_stride = 4 * (H / group);
        std::vector<float> hx(static_cast<size_t>(B) * H), hdyn(static_cast<size_t>(B) * dyn_stride),
            hbase(static_cast<size_t>(2) * H), hh(static_cast<size_t>(B) * H), gamma(H);
        fill_f(hx, r, 0.5f);
        fill_f(hdyn, r, 0.3f);
        fill_f(hbase, r, 0.3f);
        fill_f(hh, r, 0.3f);
        fill_f_add(gamma, 1.0f, r, 0.05f);
        const float* dx = arena->upload(hx);
        const float* ddyn = arena->upload(hdyn);
        const float* dbase = arena->upload(hbase);
        const float* dgamma = arena->upload(gamma);
        float* dh = arena->upload(hh);
        float* dxn = arena->arr<float>(static_cast<size_t>(B) * H, true);
        int8_t* dxq = arena->arr<int8_t>(static_cast<size_t>(B) * H, true);
        float* dxd = arena->arr<float>(static_cast<size_t>(B) * (H / 32), true);
        TestCase c;
        c.name = "df2/conv_rms_quant_c8";
        c.block = "df2_draft";
        c.run = [=]() {
            df2_conv_rms_quant(dx, ddyn, dyn_stride, dbase, dh, dgamma, dxn, B, H, group, 1e-6f, dxq, dxd, g_stream);
        };
        c.hash = [=]() {
            return hash_regions({
                {dh, static_cast<size_t>(B) * H * 4},
                {dxn, static_cast<size_t>(B) * H * 4},
                {dxq, static_cast<size_t>(B) * H},
                {dxd, static_cast<size_t>(B) * (H / 32) * 4},
            });
        };
        return c;
    });

    // 9.4 norm + rope + kv ring
    add_case("df2/rope_kv_ring_c8", "df2_draft", [=]() -> TestCase {
        auto arena = make_arena();
        Rng r(0x9030u);
        const int rows = B;
        double* dinv = arena->arr<double>(HD / 2, true);
        std::vector<int32_t> hpos(rows);
        for (int i = 0; i < rows; ++i) hpos[i] = 2000 + i;
        const int32_t* dpos = arena->upload(hpos);
        float* dtable = arena->arr<float>(static_cast<size_t>(rows) * 2 * (HD / 2), true);
        std::vector<float> hq(static_cast<size_t>(rows) * NH * HD), hk(static_cast<size_t>(rows) * NKV * HD),
            hv(static_cast<size_t>(rows) * NKV * HD), hgq(HD), hgk(HD);
        fill_f(hq, r, 0.5f);
        fill_f(hk, r, 0.5f);
        fill_f(hv, r, 0.5f);
        fill_f_add(hgq, 1.0f, r, 0.05f);
        fill_f_add(hgk, 1.0f, r, 0.05f);
        const float* dq = arena->upload(hq);
        const float* dk = arena->upload(hk);
        const float* dv = arena->upload(hv);
        const float* dgq = arena->upload(hgq);
        const float* dgk = arena->upload(hgk);
        float* dqo = arena->arr<float>(static_cast<size_t>(rows) * NH * HD, true);
        float* dko = arena->arr<float>(static_cast<size_t>(rows) * NKV * HD, true);
        std::vector<float> hringk(static_cast<size_t>(NKV) * KRING * HD);
        std::vector<float> hringv(static_cast<size_t>(NKV) * KRING * HD);
        fill_f(hringk, r, 0.1f);
        fill_f(hringv, r, 0.1f);
        float* dkring = arena->upload(hringk);
        float* dvring = arena->upload(hringv);
        std::vector<int64_t> htag(KRING, -1);
        int64_t* dtag = arena->upload(htag);
        std::vector<int32_t> hepoch{1};
        const int32_t* depoch = arena->upload(hepoch);
        TestCase c;
        c.name = "df2/rope_kv_ring_c8";
        c.block = "df2_draft";
        c.run = [=]() {
            df2_rope_inv(1000000.0f, dinv, g_stream);
            df2_rope_table_inv(dpos, rows, dinv, dtable, g_stream);
            df2_norm_rope_qk(dq, dk, dgq, dgk, dtable, dqo, dko, rows, NH, NKV, 1e-6f, g_stream);
            df2_kv_ring(dk, dv, dgk, dpos, dtable, dkring, dvring, KRING, rows, NKV, 1e-6f, g_stream, dtag, depoch);
        };
        c.hash = [=]() {
            return hash_regions({
                {dqo, static_cast<size_t>(rows) * NH * HD * 4},
                {dko, static_cast<size_t>(rows) * NKV * HD * 4},
                {dkring, static_cast<size_t>(NKV) * KRING * HD * 4},
                {dvring, static_cast<size_t>(NKV) * KRING * HD * 4},
                {dtag, static_cast<size_t>(KRING) * 8},
            });
        };
        return c;
    });

    // 9.5 attention（ring context 2008 行 + 当前 8 行 block）
    add_case("df2/attention_c8", "df2_draft", [=]() -> TestCase {
        auto arena = make_arena();
        Rng r(0x9040u);
        const int ctx = 64;
        double* dinv = arena->arr<double>(HD / 2, true);
        std::vector<int32_t> hpos(ctx);
        for (int i = 0; i < ctx; ++i) hpos[i] = 1944 + i;
        const int32_t* dpos = arena->upload(hpos);
        float* dtable = arena->arr<float>(static_cast<size_t>(ctx) * 2 * (HD / 2), true);
        std::vector<float> hk(static_cast<size_t>(ctx) * NKV * HD), hv(static_cast<size_t>(ctx) * NKV * HD), hgk(HD);
        fill_f(hk, r, 0.5f);
        fill_f(hv, r, 0.5f);
        fill_f_add(hgk, 1.0f, r, 0.05f);
        const float* dk = arena->upload(hk);
        const float* dv = arena->upload(hv);
        const float* dgk = arena->upload(hgk);
        std::vector<float> hringk(static_cast<size_t>(NKV) * KRING * HD, 0.0f);
        std::vector<float> hringv(static_cast<size_t>(NKV) * KRING * HD, 0.0f);
        float* dkring = arena->upload(hringk);
        float* dvring = arena->upload(hringv);
        std::vector<int64_t> htag(KRING, -1);
        int64_t* dtag = arena->upload(htag);
        std::vector<int32_t> hepoch(ctx, 1);
        const int32_t* depoch = arena->upload(hepoch);
        // setup: 先把 ring 填成合法上下文
        df2_rope_inv(1000000.0f, dinv, g_stream);
        df2_rope_table_inv(dpos, ctx, dinv, dtable, g_stream);
        df2_kv_ring(dk, dv, dgk, dpos, dtable, dkring, dvring, KRING, ctx, NKV, 1e-6f, g_stream, dtag, depoch);
        if (strata::rt::stream_sync(g_stream) != strata::rt::Ok) check_rt("df2 attn ring setup");

        std::vector<float> hq(static_cast<size_t>(B) * NH * HD), hkb(static_cast<size_t>(B) * NKV * HD),
            hvb(static_cast<size_t>(B) * NKV * HD);
        fill_f(hq, r, 0.5f);
        fill_f(hkb, r, 0.4f);
        fill_f(hvb, r, 0.4f);
        const float* dq = arena->upload(hq);
        const float* dkb = arena->upload(hkb);
        const float* dvb = arena->upload(hvb);
        std::vector<int32_t> hanchor(B, 2008);
        const int32_t* danchor = arena->upload(hanchor);
        const int chunks = df2_attn_part_chunks(NKV);
        const size_t part_floats = static_cast<size_t>(chunks) * (NH / 4) * (B / 8) * 32 * 130;
        float* dpart = arena->arr<float>(part_floats, true);
        int8_t* dxq = arena->arr<int8_t>(static_cast<size_t>(B) * NH * HD, true);
        float* dxd = arena->arr<float>(static_cast<size_t>(B) * (NH * HD / 32), true);
        TestCase c;
        c.name = "df2/attention_c8";
        c.block = "df2_draft";
        c.run = [=]() {
            df2_attention(dq, dkring, dvring, dkb, dvb, danchor, KRING, 2048, NH, NKV, dpart, dxq, dxd, g_stream, dtag,
                          depoch, false);
        };
        c.hash = [=]() {
            return hash_regions({
                {dxd, static_cast<size_t>(B) * (NH * HD / 32) * 4},
                {dxq, static_cast<size_t>(B) * NH * HD},
                {dpart, part_floats * 4},
            });
        };
        return c;
    });

    // 9.6 topk
    add_case("df2/topk_vocab_c8", "df2_draft", [=]() -> TestCase {
        auto arena = make_arena();
        Rng r(0x9050u);
        const int V = static_cast<int>(geom().n_vocab);
        std::vector<float> hlog(static_cast<size_t>(B) * V);
        fill_f(hlog, r, 1.0f);
        const float* dlog = arena->upload(hlog);
        std::vector<int32_t> hidx(V);
        for (int i = 0; i < V; ++i) hidx[i] = i;
        const int32_t* didx = arena->upload(hidx);
        const size_t scratch_u32 = static_cast<size_t>(B) * kDf2TopBlocks * kDf2TopK * 2;
        uint32_t* dscratch = arena->arr<uint32_t>(scratch_u32, true);
        float* dval = arena->arr<float>(static_cast<size_t>(B) * kDf2TopK, true);
        int32_t* dtok = arena->arr<int32_t>(static_cast<size_t>(B) * kDf2TopK, true);
        TestCase c;
        c.name = "df2/topk_vocab_c8";
        c.block = "df2_draft";
        c.run = [=]() { df2_topk(dlog, V, didx, B, dscratch, dval, dtok, g_stream); };
        c.hash = [=]() {
            return hash_regions({
                {dval, static_cast<size_t>(B) * kDf2TopK * 4},
                {dtok, static_cast<size_t>(B) * kDf2TopK * 4},
            });
        };
        return c;
    });

    // 9.7 selector（q4_0 谓词表）
    add_case("df2/select_q4_c8", "df2_draft", [=]() -> TestCase {
        auto arena = make_arena();
        Rng r(0x9060u);
        const int V = static_cast<int>(geom().n_vocab);
        const size_t blocks_per_row = RANK / 32;
        const size_t row_bytes = blocks_per_row * 18;
        const size_t cb_bytes = static_cast<size_t>(V) * row_bytes;
        std::vector<uint8_t> hpred(cb_bytes), hsucc(cb_bytes);
        fill_bits(hpred, r);
        fill_bits(hsucc, r);
        patch_q4_0_rows(hpred.data(), row_bytes, V);
        patch_q4_0_rows(hsucc.data(), row_bytes, V);
        const uint16_t* dpred = static_cast<const uint16_t*>(arena->upload_bytes(hpred));
        const uint16_t* dsucc = static_cast<const uint16_t*>(arena->upload_bytes(hsucc));
        std::vector<float> hhp(static_cast<size_t>(B) * RANK), hun(static_cast<size_t>(B) * kDf2TopK);
        fill_f(hhp, r, 0.5f);
        fill_f(hun, r, 1.0f);
        const float* dhp = arena->upload(hhp);
        const float* dun = arena->upload(hun);
        std::vector<int32_t> htok(static_cast<size_t>(B) * kDf2TopK);
        for (auto& t : htok) t = r.i(V);
        const int32_t* dtok = arena->upload(htok);
        const int32_t anchor = htok[0];
        const int32_t* danchor = arena->upload(std::vector<int32_t>{anchor});
        int32_t* dout_tok = arena->arr<int32_t>(B, true);
        float* dout_prob = arena->arr<float>(B, true);
        const size_t pair_floats = static_cast<size_t>(1 + (B - 1) * kDf2TopK) * kDf2TopK;
        float* dpair = arena->arr<float>(pair_floats, true);
        TestCase c;
        c.name = "df2/select_q4_c8";
        c.block = "df2_draft";
        c.run = [=]() {
            df2_select(dhp, dun, dtok, dpred, dsucc, RANK, B, danchor, dout_tok, dout_prob, g_stream, true, dpair);
        };
        c.hash = [=]() {
            return hash_regions({
                {dout_tok, static_cast<size_t>(B) * 4},
                {dout_prob, static_cast<size_t>(B) * 4},
            });
        };
        return c;
    });
}

// ---- 14. shared_expert native 投影（位级） ----
//
// 共享专家的三条 native 投影（gate/up/down）走与生产一致的 shared_expert_multi；权重为合成
// Q8_0 块（ACE 后端 MMVQ 唯一有内核映射的类型），scale/d 修补到合法小正数。哈希 gate/up
// 中间量、门控标量与最终输出。

void register_shared_expert_cases() {
    const int64_t N = geom().n_embd;
    const int64_t NF = geom().n_ff_shexp;
    for (int T : {1, 3}) {
        const std::string name = "shared_expert/native_q80_t" + std::to_string(T);
        add_case(name, "shared_expert", [=]() -> TestCase {
            auto arena = make_arena();
            Rng r(0x1E00u + static_cast<uint64_t>(T));
            // MMVQ 权重为 [n_out 行][n_in 列]：gate/up 是 [n_ff][n_embd]，down 是 [n_embd][n_ff]。
            const size_t gu_rb = native_mmvq_weight_bytes(8, static_cast<int>(N), 1);
            const size_t dn_rb = native_mmvq_weight_bytes(8, static_cast<int>(NF), 1);
            std::vector<uint8_t> wgate(gu_rb * static_cast<size_t>(NF));
            std::vector<uint8_t> wup(gu_rb * static_cast<size_t>(NF));
            std::vector<uint8_t> wdown(dn_rb * static_cast<size_t>(N));
            fill_bits(wgate, r);
            fill_bits(wup, r);
            fill_bits(wdown, r);
            patch_matrix_rows(wgate.data(), gu_rb, static_cast<int>(NF), 8, 0.002f);
            patch_matrix_rows(wup.data(), gu_rb, static_cast<int>(NF), 8, 0.002f);
            patch_matrix_rows(wdown.data(), dn_rb, static_cast<int>(N), 8, 0.002f);
            NativeSharedWeights nw;
            nw.gate_type = nw.up_type = nw.down_type = 8;
            nw.gate_data = arena->upload_bytes(wgate);
            nw.up_data = arena->upload_bytes(wup);
            nw.down_data = arena->upload_bytes(wdown);
            nw.q8_1 = arena->arr<uint8_t>(native_q8_1_bytes(static_cast<int>(N), T), true);

            std::vector<float> x(static_cast<size_t>(T) * N);
            fill_f(x, r, 0.3f);
            float* dx = arena->upload(x);
            std::vector<uint16_t> gin(static_cast<size_t>(N), 0);   // native BF16 门控开启时不读取
            const uint16_t* dgin = arena->upload(gin);
            float* dgate = arena->arr<float>(static_cast<size_t>(T) * NF, true);
            float* dup = arena->arr<float>(static_cast<size_t>(T) * NF, true);
            float* dg = arena->arr<float>(T, true);
            float* dout = arena->arr<float>(static_cast<size_t>(T) * N, true);
            const uint64_t scratch_bytes = shared_expert_scratch_bytes(NF);
            float* dscratch = scratch_bytes ? arena->arr<float>(scratch_bytes / sizeof(float) + 1, true)
                                            : nullptr;
            TestCase c;
            c.name = name;
            c.block = "shared_expert";
            c.run = [=]() {
                shared_expert_multi(T, dx, nullptr, nw, dgin, dgate, dup, dg, dout, N, NF, g_stream);
            };
            c.hash = [=]() {
                return hash_regions({
                    {dgate, static_cast<size_t>(T) * NF * 4},
                    {dup, static_cast<size_t>(T) * NF * 4},
                    {dg, static_cast<size_t>(T) * 4},
                    {dout, static_cast<size_t>(T) * N * 4},
                });
            };
            return c;
        });
    }
}

// ---- 15. 单层 Qwen4 GDN 前向（无 PLE，位级） ----
//
// 随机构造的单层模型前向：不加载任何真实权重、不运行完整模型。链路覆盖该层的全部生产内核：
//   x → Q8_0 合成权重 MMVQ qkv/z 投影 → conv1d → ab(gate/beta) → recurrent step(rms_norm)
//     → Q8_0 合成权重 MMVQ 输出投影
// 哈希全部中间量与最终输出；state 更新语义由 gdn 用例覆盖（verify 模式不提交），此处只哈希
// 前向可见输出。

void register_model_cases() {
    const int N = static_cast<int>(geom().n_embd);
    const int C = static_cast<int>(geom().ssm_conv_channels);
    const int HK = static_cast<int>(geom().ssm_k_heads);
    const int HV = static_cast<int>(geom().ssm_v_heads);
    const int S = static_cast<int>(geom().ssm_state_size);
    const int ZN = HV * S;
    for (int T : {1, 3}) {
        const std::string name = "model/one_layer_gdn_t" + std::to_string(T);
        add_case(name, "model", [=]() -> TestCase {
            auto arena = make_arena();
            Rng r(0x1F00u + static_cast<uint64_t>(T));
            // 投影权重：Q8_0 合成量化块（[n_out 行][n_in 列]，行主序，块内 scale 已修补）。
            const size_t proj_rb = native_mmvq_weight_bytes(8, N, 1);
            const size_t out_rb = native_mmvq_weight_bytes(8, ZN, 1);
            std::vector<uint8_t> wqkv(proj_rb * static_cast<size_t>(C));
            std::vector<uint8_t> wz(proj_rb * static_cast<size_t>(ZN));
            std::vector<uint8_t> wout(out_rb * static_cast<size_t>(N));
            fill_bits(wqkv, r);
            fill_bits(wz, r);
            fill_bits(wout, r);
            patch_matrix_rows(wqkv.data(), proj_rb, C, 8, 0.002f);
            patch_matrix_rows(wz.data(), proj_rb, ZN, 8, 0.002f);
            patch_matrix_rows(wout.data(), out_rb, N, 8, 0.002f);
            const void* dqkv_w = arena->upload_bytes(wqkv);
            const void* dz_w = arena->upload_bytes(wz);
            const void* dout_w = arena->upload_bytes(wout);

            std::vector<float> x(static_cast<size_t>(T) * N);
            fill_f(x, r, 0.3f);
            const float* dx = arena->upload(x);
            std::vector<float> convw(static_cast<size_t>(C) * 4);
            fill_f(convw, r, 0.05f);
            const float* dconvw = arena->upload(convw);
            std::vector<float> hist(static_cast<size_t>(C) * 3);
            fill_f(hist, r, 0.2f);
            float* dhist = arena->upload(hist);
            float* dstate = arena->arr<float>(static_cast<size_t>(ZN) * C, true);
            std::vector<uint16_t> wa(static_cast<size_t>(HV) * N), wb(static_cast<size_t>(HV) * N);
            fill_bf16(wa, r, 0.002f);
            fill_bf16(wb, r, 0.002f);
            const uint16_t* dwa = arena->upload(wa);
            const uint16_t* dwb = arena->upload(wb);
            std::vector<float> dt(HV), ssm_a(HV);
            fill_f_add(dt, 0.9f, r, 0.05f);
            fill_f_add(ssm_a, 0.5f, r, 0.05f);
            const float* ddt = arena->upload(dt);
            const float* dssm_a = arena->upload(ssm_a);
            std::vector<float> gamma(ZN);
            fill_f_add(gamma, 1.0f, r, 0.05f);
            const float* dgamma = arena->upload(gamma);

            float* dqkv = arena->arr<float>(static_cast<size_t>(T) * C, true);
            float* dz = arena->arr<float>(static_cast<size_t>(T) * ZN, true);
            float* dh = arena->arr<float>(static_cast<size_t>(T) * C, true);
            float* dgate = arena->arr<float>(static_cast<size_t>(T) * HV, true);
            float* dbeta = arena->arr<float>(static_cast<size_t>(T) * HV, true);
            float* dy = arena->arr<float>(static_cast<size_t>(T) * ZN, true);
            float* dout = arena->arr<float>(static_cast<size_t>(T) * N, true);
            const size_t q8a = native_q8_1_bytes(N, T);
            const size_t q8b = native_q8_1_bytes(ZN, T);
            uint8_t* dq8a = arena->arr<uint8_t>(q8a, true);
            uint8_t* dq8b = arena->arr<uint8_t>(q8b, true);

            TestCase c;
            c.name = name;
            c.block = "model";
            c.run = [=]() {
                // qkv / z 投影共用同一份 x 的 Q8_1 量化。
                native_quantize_q8_1(dx, dq8a, N, T, g_stream);
                native_mmvq(8, dqkv_w, dq8a, dqkv, N, C, T, g_stream);
                native_mmvq(8, dz_w, dq8a, dz, N, ZN, T, g_stream);
                // conv1d（verify 模式：不提交 conv 历史）。
                gdn_conv_l2_multi(dhist, dqkv, dconvw, dh, C, 2 * HK, 1e-6f, T, g_stream, 0, false);
                // gate/beta（bf16 权重，输入为原始 f32 激活）。
                gdn_ab_multi(dx, dwa, dwb, ddt, dssm_a, dgate, dbeta, N, HV, T, g_stream);
                // recurrent step + rms_norm（verify 模式：state 不提交）。
                gdn_step_norm_multi(dstate, dh, C, dgate, dbeta, dz, dgamma, 1e-6f, dy,
                                    HK, HV, T, nullptr, g_stream, 0, nullptr);
                // 输出投影。
                native_quantize_q8_1(dy, dq8b, ZN, T, g_stream);
                native_mmvq(8, dout_w, dq8b, dout, ZN, N, T, g_stream);
            };
            c.hash = [=]() {
                return hash_regions({
                    {dqkv, static_cast<size_t>(T) * C * 4},
                    {dh, static_cast<size_t>(T) * C * 4},
                    {dgate, static_cast<size_t>(T) * HV * 4},
                    {dbeta, static_cast<size_t>(T) * HV * 4},
                    {dy, static_cast<size_t>(T) * ZN * 4},
                    {dout, static_cast<size_t>(T) * N * 4},
                });
            };
            return c;
        });
    }
}

// ---- 执行框架 ----

std::string default_golden() { return "engine/tests/qwen4/block_golden.txt"; }

int run_bench(const std::vector<CaseSpec>& list, const std::string& filter, int iters, int warmup,
              const std::string& json_path) {
    struct Row {
        std::string name, block;
        double median_us, min_us, mean_us;
        int iters;
    };
    std::vector<Row> rows;
    for (const auto& sp : list) {
        if (!filter.empty() && sp.name.find(filter) == std::string::npos) continue;
        g_arenas.clear();
        TestCase c = sp.make();
        // warmup
        for (int i = 0; i < warmup; ++i) {
            c.run();
            if (strata::rt::stream_sync(g_stream) != strata::rt::Ok) check_rt("bench warmup");
            check_rt(c.name.c_str());
        }
        std::vector<double> samples;
        samples.reserve(static_cast<size_t>(iters));
        for (int i = 0; i < iters; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            c.run();
            if (strata::rt::stream_sync(g_stream) != strata::rt::Ok) check_rt("bench sync");
            auto t1 = std::chrono::steady_clock::now();
            check_rt(c.name.c_str());
            samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        std::sort(samples.begin(), samples.end());
        double sum = 0;
        for (double v : samples) sum += v;
        Row row;
        row.name = c.name;
        row.block = c.block;
        row.iters = iters;
        row.min_us = samples.empty() ? 0 : samples.front();
        row.median_us = samples.empty() ? 0 : samples[samples.size() / 2];
        row.mean_us = samples.empty() ? 0 : sum / static_cast<double>(samples.size());
        rows.push_back(row);
        std::printf("%-34s %10.3f us/iter  (min %.3f, iters %d)\n", row.name.c_str(), row.median_us, row.min_us,
                    iters);
        std::fflush(stdout);
    }
    g_arenas.clear();
    if (!json_path.empty()) {
        std::ofstream f(json_path);
        if (!f) die("cannot open json output", json_path.c_str());
        f << "{\n  \"iters\": " << iters << ",\n  \"warmup\": " << warmup << ",\n  \"cases\": [\n";
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& r = rows[i];
            f << "    {\"name\": \"" << r.name << "\", \"block\": \"" << r.block << "\", \"iters\": " << r.iters
              << ", \"median_us\": " << r.median_us << ", \"min_us\": " << r.min_us << ", \"mean_us\": " << r.mean_us
              << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
        }
        f << "  ]\n}\n";
    }
    return 0;
}

int run_test(const std::vector<CaseSpec>& list, const std::string& filter, const std::string& golden_path,
             bool update) {
    std::map<std::string, std::string> golden;
    if (!update) {
        std::ifstream f(golden_path);
        if (!f) {
            std::fprintf(stderr, "qwen4_blocks: golden file missing: %s (use --update-golden to create)\n",
                         golden_path.c_str());
            return 1;
        }
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream is(line);
            std::string name, hash;
            if (!(is >> name >> hash)) continue;
            golden[name] = hash;
        }
    }
    std::ofstream out;
    if (update) {
        std::error_code ec;
        std::filesystem::create_directories(std::filesystem::path(golden_path).parent_path(), ec);
        out.open(golden_path);
        if (!out) die("cannot write golden", golden_path.c_str());
        out << "# qwen4 block-level bitwise golden hashes (generated by --qwen4-block-test --update-golden)\n";
    }
    int pass = 0, fail = 0;
    for (const auto& sp : list) {
        if (!filter.empty() && sp.name.find(filter) == std::string::npos) continue;
        g_arenas.clear();
        TestCase c = sp.make();
        c.run();
        if (strata::rt::stream_sync(g_stream) != strata::rt::Ok) check_rt("test sync");
        check_rt(c.name.c_str());
        const std::string got = c.hash();
        if (update) {
            out << c.name << " " << got << "\n";
            std::printf("UPDATED %-34s %s\n", c.name.c_str(), got.c_str());
            ++pass;
            continue;
        }
        auto it = golden.find(c.name);
        if (it == golden.end()) {
            std::printf("FAIL    %-34s missing in golden (got %s)\n", c.name.c_str(), got.c_str());
            ++fail;
        } else if (it->second != got) {
            std::printf("FAIL    %-34s golden=%s got=%s\n", c.name.c_str(), it->second.c_str(), got.c_str());
            ++fail;
        } else {
            std::printf("PASS    %-34s %s\n", c.name.c_str(), got.c_str());
            ++pass;
        }
        std::fflush(stdout);
    }
    if (update) out.close();
    g_arenas.clear();
    std::printf("\n%d passed, %d failed\n", pass, fail);
    return fail == 0 ? 0 : 1;
}

}  // namespace

int qwen4_block_main(int argc, char** argv) {
    bool mode_test = false, mode_bench = false, mode_list = false;
    bool update = false;
    std::string filter, golden, json_path;
    int iters = 10, warmup = 3;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--qwen4-block-test") mode_test = true;
        else if (a == "--qwen4-block-bench") mode_bench = true;
        else if (a == "--qwen4-block-list") mode_list = true;
        else if (a == "--update-golden") update = true;
        else if (a == "--filter" && i + 1 < argc) filter = argv[++i];
        else if (a == "--golden" && i + 1 < argc) golden = argv[++i];
        else if (a == "--json" && i + 1 < argc) json_path = argv[++i];
        else if (a == "--iters" && i + 1 < argc) iters = std::max(1, std::atoi(argv[++i]));
        else if (a == "--warmup" && i + 1 < argc) warmup = std::max(0, std::atoi(argv[++i]));
    }
    if (golden.empty()) golden = default_golden();

    if (strata::rt::init() != strata::rt::Ok) {
        std::fprintf(stderr, "qwen4_blocks: rt::init failed: %s\n", strata::rt::error_string(strata::rt::last_error()));
        return 1;
    }
    if (strata::rt::stream_create(&g_stream) != strata::rt::Ok) {
        std::fprintf(stderr, "qwen4_blocks: stream_create failed: %s\n",
                     strata::rt::error_string(strata::rt::last_error()));
        return 1;
    }
    strata::rt::DeviceProps props;
    const int arch_primary = [] {
        const char* v = std::getenv("STRATA_PRIMARY_DEVICE");
        const int n = v != nullptr ? std::atoi(v) : 0;
        return n > 0 ? n : 0;
    }();
    if (strata::rt::get_device_properties(&props, arch_primary) != strata::rt::Ok) {
        std::fprintf(stderr, "qwen4_blocks: get_device_properties failed: %s\n",
                     strata::rt::error_string(strata::rt::last_error()));
        return 1;
    }
    const char* arch = props.arch[0] ? props.arch : props.gcnArchName;
    apply_arch_defaults(arch, props.integrated != 0, 2, true);
    // 与生产 `--native` 预设一致的开关（verify/serve 路径都按这些开关走）。
    gr_set_native_mmvf(true);
    ple_set_native_bf16(true);
    shared_expert_set_native_bf16(true);
    ple_set_native_postops(true);
    native_moe_combine_set_enabled(true);
    native_gdn_set_enabled(true);
    native_router_set_enabled(true);
    native_qsa_set_enabled(true);
    native_qsa_indexer_set_enabled(true);
    if (native_expert_supported(static_cast<int>(geom().n_ff), 13, geom().n_embd, geom().n_ff)) {
        // no-op；只是确认探测可用
    }
    fused_gr_check();

    register_gr_cases();
    register_gdn_cases();
    register_qsa_cases();
    register_router_cases();
    register_moe_expert_cases();
    register_dense_cases();
    register_ple_cases();
    register_head_sampler_cases();
    register_df2_cases();
    register_shared_expert_cases();
    register_model_cases();

    const auto& list = specs();
    if (mode_list) {
        for (const auto& sp : list) std::printf("%-34s %s\n", sp.name.c_str(), sp.block.c_str());
        return 0;
    }
    if (mode_bench) return run_bench(list, filter, iters, warmup, json_path);
    if (mode_test) return run_test(list, filter, golden, update);
    std::fprintf(stderr, "qwen4_blocks: specify --qwen4-block-test, --qwen4-block-bench or --qwen4-block-list\n");
    return 1;
}

}  // namespace strata::core
