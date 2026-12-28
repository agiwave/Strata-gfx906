// tests/module/test_module_bitwise.cpp - 计算模块输出的位级 golden 门禁。
//
// 不运行真实模型：输入/权重全部由固定种子确定性 RNG 合成（量化权重按 GGUF 块布局修补 scale/d
// 到合法小正数范围），通过模块统一接口（module::get + compute）真实执行，输出逐字节计算
// 128-bit 哈希与 golden 文件比对。基线以当前程序计算结果为准（--update-golden 生成，
// 更新 golden 必须经过人工复核）。
//
// 覆盖模块：elementwise / quantization / gemm（18 种 MMVQ GGUF 权重类型 × 单列与三列）/
// sampler / speculative_decoding。块级（gdn/qsa/moe/shared_expert/dense/...）位级用例在
// qwen4_blocks（strata --qwen4-block-test）中，同样纳入门禁。
#include "strata/module/module.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/platform/runtime.hpp"
#include "block.hpp"  // feed_forward 模块私有头：DenseFfnDecodeArgs（本测试经 CMake 加入其 include 路径）

#include <fcntl.h>
#include <unistd.h>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/wait.h>
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace strata::module;
using namespace strata::kernels;

namespace {

strata::rt::Stream g_stream = nullptr;

[[noreturn]] void die(const char* what, const char* detail = "") {
    std::fprintf(stderr, "module_bitwise: %s%s%s\n", what, detail[0] ? ": " : "", detail);
    std::exit(1);
}

void check_rt(const char* what) {
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) die(what, strata::rt::error_string(e));
}

// ---- 确定性 RNG 与数据生成（与 qwen4_blocks 同一套算法，保证跨测试可比） ----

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

void fill_f(std::vector<float>& v, Rng& r, float amp) {
    for (auto& x : v) x = r.f(amp);
}
void fill_f_add(std::vector<float>& v, float base, Rng& r, float amp) {
    for (auto& x : v) x = base + r.f(amp);
}
void fill_bits(std::vector<uint8_t>& v, Rng& r) {
    const size_t n = v.size();
    uint64_t w = 0;
    for (size_t i = 0; i < n; ++i) {
        if ((i & 7u) == 0) w = r.next();
        v[i] = static_cast<uint8_t>(w >> ((i & 7u) * 8u));
    }
}

// ---- 设备内存 ----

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
    template <class T>
    T* upload(const std::vector<T>& v) {
        T* d = arr<T>(v.size());
        const auto e = strata::rt::memcpy(d, v.data(), v.size() * sizeof(T), strata::rt::CopyHostToDevice);
        if (e != strata::rt::Ok) die("rt::memcpy H2D", strata::rt::error_string(e));
        return d;
    }
    void* upload_bytes(const std::vector<uint8_t>& v) {
        void* d = alloc(v.size());
        const auto e = strata::rt::memcpy(d, v.data(), v.size(), strata::rt::CopyHostToDevice);
        if (e != strata::rt::Ok) die("rt::memcpy H2D", strata::rt::error_string(e));
        return d;
    }
};

std::vector<std::shared_ptr<Arena>> g_arenas;
std::shared_ptr<Arena> make_arena() {
    auto a = std::make_shared<Arena>();
    g_arenas.push_back(a);
    return a;
}

// ---- 128-bit 位级哈希（与 qwen4_blocks hash_regions 相同算法） ----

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
        const auto e = strata::rt::memcpy(tmp.data(), r.dev, r.bytes, strata::rt::CopyDeviceToHost);
        if (e != strata::rt::Ok) die("rt::memcpy D2H", strata::rt::error_string(e));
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

// ---- 合成 GGUF 量化权重（native MMVQ 全类型） ----

// 每类型的块几何：block_elems ∈ {32, 64, 256}；块字节数经 native_mmvq_weight_bytes 询问内核，
// 不在测试里硬编码（布局演进时自动跟随）。
struct QuantType {
    int type;
    int block_elems;
    const char* name;
};

const std::vector<QuantType> kQuantTypes = {
    {2, 32, "q4_0"},   {6, 32, "q5_0"},   {7, 32, "q5_1"},   {8, 32, "q8_0"},
    {20, 32, "iq4_nl"}, {42, 64, "q2_0"},
    {11, 256, "q3_k"},  {12, 256, "q4_k"}, {13, 256, "q5_k"}, {14, 256, "q6_k"},
    {16, 256, "iq2_xxs"}, {17, 256, "iq2_xs"}, {18, 256, "iq3_xxs"}, {19, 256, "iq1_s"},
    {21, 256, "iq3_s"},  {22, 256, "iq2_s"},  {23, 256, "iq4_xs"},  {29, 256, "iq1_m"},
};

size_t quant_block_bytes(const QuantType& qt) {
    return native_mmvq_weight_bytes(qt.type, qt.block_elems, 1);
}

void patch_half(uint8_t* p, uint32_t off, uint16_t half) {
    p[off] = static_cast<uint8_t>(half & 0xff);
    p[off + 1] = static_cast<uint8_t>(half >> 8);
}

// 把随机块中每个 scale/d（及 K 型 min、Q5_1 的 m）修补为同一合法小正数，保证解码值有限且确定。
void patch_block_scales(uint8_t* blk, size_t bs, int type, float dscale) {
    const uint16_t d = f2h(dscale);
    const uint16_t dm = f2h(dscale * 0.5f);
    auto patch_d = [&](uint32_t off) {
        if (off + 2 <= bs) patch_half(blk, off, d);
    };
    switch (type) {
    case 2: case 6: case 8: case 20: case 42:  // d @ 0
        patch_d(0);
        break;
    case 7:  // Q5_1: d @ 0, m @ 2
        patch_d(0);
        patch_half(blk, 2, dm);
        break;
    case 23:  // IQ4_XS: d @ 0
        patch_d(0);
        break;
    case 16: case 17: case 18: case 19: case 21: case 22:  // IQ 2/3/1 系: d @ 0
        patch_d(0);
        break;
    case 11:  // Q3_K: d @ 108
        patch_d(108);
        break;
    case 12: case 13:  // Q4_K / Q5_K: d @ 0, min @ 2
        patch_d(0);
        patch_half(blk, 2, dm);
        break;
    case 14:  // Q6_K: d @ 208
        patch_d(208);
        break;
    case 29: {  // IQ1_M: scales 平面 @ 48，8 字节 4 个 half
        for (int k = 0; k < 4 && 48 + 2 * (k + 1) <= static_cast<int>(bs); ++k) patch_half(blk, 48 + 2 * k, d);
        break;
    }
    default:
        die("patch_block_scales: unsupported type", std::to_string(type).c_str());
    }
}

std::vector<uint8_t> make_quant_weights(const QuantType& qt, int n_in, int n_out, Rng& r) {
    const size_t bs = quant_block_bytes(qt);
    if (n_in % qt.block_elems != 0) die("n_in not multiple of block", qt.name);
    const size_t blocks_per_row = static_cast<size_t>(n_in) / qt.block_elems;
    const size_t row_bytes = blocks_per_row * bs;
    // 内核声明的权重字节数必须与装置一致，防止几何漂移。
    if (native_mmvq_weight_bytes(qt.type, n_in, n_out) != row_bytes * static_cast<size_t>(n_out))
        die("weight bytes mismatch", qt.name);
    std::vector<uint8_t> w(row_bytes * static_cast<size_t>(n_out));
    fill_bits(w, r);
    for (size_t row = 0; row < static_cast<size_t>(n_out); ++row) {
        uint8_t* p = w.data() + row * row_bytes;
        for (size_t b = 0; b < blocks_per_row; ++b) patch_block_scales(p + b * bs, bs, qt.type, 0.002f);
    }
    return w;
}

// ---- 用例框架 ----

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

// 通过模块统一接口执行一次 compute；kOk 之外的返回码原样带回（调用方决定契约）。
std::uint32_t module_compute(const char* module_id, const char* op_name, std::uint16_t op,
                             std::vector<TensorPort> inputs, std::vector<TensorPort> outputs,
                             const KernelOpArgs& args) {
    const ModuleInterface* m = get(module_id);
    if (!m) die("module missing", module_id);
    CreateArgs ca;
    const CreateResult cr = m->create(ca);
    if (cr.status != kOk || !cr.instance) die("module create failed", module_id);
    ComputeCall call;
    call.op = op;
    call.inputs = inputs.data();
    call.input_count = static_cast<std::uint16_t>(inputs.size());
    call.outputs = outputs.data();
    call.output_count = static_cast<std::uint16_t>(outputs.size());
    call.args = &args;
    call.stream = g_stream;
    const std::uint32_t st = m->compute(cr.instance, call);
    m->destroy(cr.instance);
    if (st == kOk && strata::rt::stream_sync(g_stream) != strata::rt::Ok) check_rt("stream sync");
    if (st != kOk && st != kRuntimeError)
        die("module compute failed",
            (std::string(module_id) + "/" + op_name + " status=" + std::to_string(st)).c_str());
    return st;
}

// ---- elementwise ----

void register_elementwise_cases() {
    constexpr int64_t kN = 4096;
    add_case("elementwise/cast_bf16", "elementwise", []() -> TestCase {
        auto arena = make_arena();
        Rng r(0xA101);
        std::vector<float> x(kN);
        fill_f(x, r, 1.0f);
        float* dx = arena->upload(x);
        uint16_t* dy = arena->arr<uint16_t>(kN, true);
        TestCase c;
        c.name = "elementwise/cast_bf16";
        c.block = "elementwise";
        c.run = [=]() {
            KernelOpArgs a;
            a.n = kN;
            module_compute("elementwise", "cast_bf16", 1, {TensorPort{dx, sizeof(float) * kN}},
                           {TensorPort{dy, sizeof(uint16_t) * kN}}, a);
        };
        c.hash = [=]() { return hash_regions({{dy, sizeof(uint16_t) * kN}}); };
        return c;
    });

    constexpr int64_t kRows = 3, kCols = 2560;
    add_case("elementwise/rms_norm", "elementwise", []() -> TestCase {
        auto arena = make_arena();
        Rng r(0xA102);
        std::vector<float> x(static_cast<size_t>(kRows) * kCols), gamma(kCols);
        fill_f(x, r, 0.5f);
        fill_f_add(gamma, 1.0f, r, 0.05f);
        float* dx = arena->upload(x);
        float* dg = arena->upload(gamma);
        float* dy = arena->arr<float>(static_cast<size_t>(kRows) * kCols, true);
        TestCase c;
        c.name = "elementwise/rms_norm";
        c.block = "elementwise";
        c.run = [=]() {
            KernelOpArgs a;
            a.rows = kRows;
            a.cols = kCols;
            a.eps = 1e-6f;
            module_compute("elementwise", "rms_norm", 2,
                           {TensorPort{dx, sizeof(float) * x.size()},
                            TensorPort{dg, sizeof(float) * gamma.size()}},
                           {TensorPort{dy, sizeof(float) * kRows * kCols}}, a);
        };
        c.hash = [=]() { return hash_regions({{dy, sizeof(float) * kRows * kCols}}); };
        return c;
    });

    add_case("elementwise/gate_apply", "elementwise", []() -> TestCase {
        auto arena = make_arena();
        Rng r(0xA103);
        // q_full 契约为 2 倍宽度 [rows, 2*cols]：前半 query 通道，后半 gate 通道。
        std::vector<float> attn(static_cast<size_t>(kRows) * kCols),
            q(static_cast<size_t>(kRows) * kCols * 2);
        fill_f(attn, r, 0.5f);
        fill_f(q, r, 0.5f);
        float* da = arena->upload(attn);
        float* dq = arena->upload(q);
        float* dy = arena->arr<float>(static_cast<size_t>(kRows) * kCols, true);
        TestCase c;
        c.name = "elementwise/gate_apply";
        c.block = "elementwise";
        c.run = [=]() {
            KernelOpArgs a;
            a.rows = kRows;
            a.cols = kCols;
            module_compute("elementwise", "gate_apply", 3,
                           {TensorPort{da, sizeof(float) * attn.size()},
                            TensorPort{dq, sizeof(float) * q.size()}},
                           {TensorPort{dy, sizeof(float) * kRows * kCols}}, a);
        };
        c.hash = [=]() { return hash_regions({{dy, sizeof(float) * kRows * kCols}}); };
        return c;
    });
}

// ---- quantization ----

void register_quantization_cases() {
    constexpr int64_t kNIn = 2048, kCols = 3;
    add_case("quantize/q8_1_cols", "quantization", []() -> TestCase {
        auto arena = make_arena();
        Rng r(0xA201);
        std::vector<float> x(static_cast<size_t>(kCols) * kNIn);
        fill_f(x, r, 1.0f);
        float* dx = arena->upload(x);
        const size_t qbytes = static_cast<size_t>(native_q8_1_bytes(static_cast<int>(kNIn),
                                                                    static_cast<int>(kCols)));
        uint8_t* dy = arena->arr<uint8_t>(qbytes, true);
        TestCase c;
        c.name = "quantize/q8_1_cols";
        c.block = "quantization";
        c.run = [=]() {
            KernelOpArgs a;
            a.kind = 0;
            a.n_in = kNIn;
            a.rows = kCols;
            module_compute("quantization", "quantize", 1, {TensorPort{dx, sizeof(float) * x.size()}},
                           {TensorPort{dy, qbytes}}, a);
        };
        c.hash = [=]() { return hash_regions({{dy, qbytes}}); };
        return c;
    });

    add_case("quantize/q8_1_rows", "quantization", []() -> TestCase {
        auto arena = make_arena();
        Rng r(0xA202);
        std::vector<float> x(static_cast<size_t>(kCols) * kNIn);
        fill_f(x, r, 1.0f);
        float* dx = arena->upload(x);
        const size_t qbytes = static_cast<size_t>(native_q8_1_bytes(static_cast<int>(kNIn),
                                                                    static_cast<int>(kCols)));
        uint8_t* dy = arena->arr<uint8_t>(qbytes, true);
        TestCase c;
        c.name = "quantize/q8_1_rows";
        c.block = "quantization";
        c.run = [=]() {
            KernelOpArgs a;
            a.kind = 1;
            a.n_in = kNIn;
            a.rows = kCols;
            module_compute("quantization", "quantize", 1, {TensorPort{dx, sizeof(float) * x.size()}},
                           {TensorPort{dy, qbytes}}, a);
        };
        c.hash = [=]() { return hash_regions({{dy, qbytes}}); };
        return c;
    });
}

// ---- gemm：18 种 MMVQ GGUF 权重类型 × {单列 gemv, 三列 gemm} ----
//
// 覆盖语义（现状覆盖 + 错误契约）：ACE 后端当前只映射了 Q8_0 的 MMVQ 内核；其余类型有的
// 经异常被模块桥接干净返回 kRuntimeError（golden 记 "ERR"），有的在内核层直接 exit（golden 记
// "ABORT"，用例在 fork 的子进程中隔离执行以免污染门禁进程）。任一方向的行为变化（内核移植完成、
// 或已支持类型回归）都会使门禁失败，强制复核并更新 golden——即"完整格式覆盖"以可审计的方式
// 跟随内核移植进度推进。

void register_gemm_cases() {
    constexpr int64_t kNIn = 2048, kNOut = 512;
    for (const auto& qt : kQuantTypes) {
        for (int ncols : {1, 3}) {
            const std::string name = std::string("gemm/") + qt.name + "_c" + std::to_string(ncols);
            add_case(name, "gemm", [=]() -> TestCase {
                auto arena = make_arena();
                Rng r(0xA300u + static_cast<uint64_t>(qt.type) * 16 + static_cast<uint64_t>(ncols));
                const std::vector<uint8_t> w = make_quant_weights(qt, static_cast<int>(kNIn),
                                                                  static_cast<int>(kNOut), r);
                void* dw = arena->upload_bytes(w);
                std::vector<float> x(static_cast<size_t>(ncols) * kNIn);
                fill_f(x, r, 0.4f);
                float* dx = arena->upload(x);
                const size_t scratch_bytes =
                    static_cast<size_t>(native_q8_1_bytes(static_cast<int>(kNIn), ncols));
                uint8_t* scratch = arena->arr<uint8_t>(scratch_bytes, true);
                float* dy = arena->arr<float>(static_cast<size_t>(ncols) * kNOut, true);
                auto status = std::make_shared<std::uint32_t>(kInvalidArgument);
                TestCase c;
                c.name = name;
                c.block = "gemm";
                c.run = [=]() {
                    KernelOpArgs a;
                    a.kind = qt.type;
                    a.n_in = kNIn;
                    a.n_out = kNOut;
                    a.rows = ncols;
                    *status = module_compute("gemm", ncols == 1 ? "gemv" : "gemm", ncols == 1 ? 2 : 1,
                                            {TensorPort{dx, sizeof(float) * x.size()},
                                             TensorPort{dw, w.size()},
                                             TensorPort{scratch, scratch_bytes}},
                                            {TensorPort{dy, sizeof(float) * ncols * kNOut}}, a);
                };
                c.hash = [=]() {
                    if (*status != kOk) return std::string("ERR");
                    return hash_regions({{dy, sizeof(float) * static_cast<size_t>(ncols) * kNOut}});
                };
                return c;
            });
        }
    }
}

// ---- sampler ----

void register_sampler_cases() {
    constexpr int kVocab = 4096;
    constexpr int kRows = 4;

    add_case("sampler/greedy", "sampler", []() -> TestCase {
        auto arena = make_arena();
        Rng r(0xA401);
        std::vector<float> logits(static_cast<size_t>(kRows) * kVocab);
        fill_f(logits, r, 2.0f);
        float* dl = arena->upload(logits);
        int* out = arena->arr<int>(kRows, true);
        TestCase c;
        c.name = "sampler/greedy";
        c.block = "sampler";
        c.run = [=]() {
            KernelOpArgs a;
            a.rows = kRows;
            a.n_out = kVocab;
            a.greedy = 1;
            module_compute("sampler", "sample", 1, {TensorPort{dl, sizeof(float) * logits.size()}},
                           {TensorPort{out, sizeof(int) * kRows}}, a);
        };
        c.hash = [=]() { return hash_regions({{out, sizeof(int) * kRows}}); };
        return c;
    });

    add_case("sampler/penalty", "sampler", []() -> TestCase {
        auto arena = make_arena();
        Rng r(0xA402);
        std::vector<float> logits(static_cast<size_t>(kVocab));
        fill_f(logits, r, 2.0f);
        std::vector<int> hist(64);
        for (auto& h : hist) h = r.i(kVocab);
        float* dl = arena->upload(logits);
        int* dh = arena->upload(hist);
        int* out = arena->arr<int>(1, true);
        TestCase c;
        c.name = "sampler/penalty";
        c.block = "sampler";
        c.run = [=]() {
            KernelOpArgs a;
            a.rows = 1;
            a.n_out = kVocab;
            a.temperature = 0.9f;
            a.penalty_last_n = 8;
            a.penalty_repeat = 1.25f;
            a.penalty_freq = 0.2f;
            a.penalty_present = 0.1f;
            a.history_len = 64;
            a.seed = 0x5EEDull;
            a.counter = 0;
            module_compute("sampler", "sample", 1,
                           {TensorPort{dl, sizeof(float) * logits.size()},
                            TensorPort{dh, sizeof(int) * hist.size()}},
                           {TensorPort{out, sizeof(int)}}, a);
        };
        c.hash = [=]() { return hash_regions({{out, sizeof(int)}}); };
        return c;
    });

    add_case("sampler/stochastic", "sampler", []() -> TestCase {
        auto arena = make_arena();
        Rng r(0xA403);
        std::vector<float> logits(static_cast<size_t>(kRows) * kVocab);
        fill_f(logits, r, 2.0f);
        float* dl = arena->upload(logits);
        int* out = arena->arr<int>(kRows, true);
        TestCase c;
        c.name = "sampler/stochastic";
        c.block = "sampler";
        c.run = [=]() {
            KernelOpArgs a;
            a.rows = kRows;
            a.n_out = kVocab;
            a.temperature = 0.8f;
            a.top_k = 40;
            a.top_p = 0.9f;
            a.min_p = 0.02f;
            a.seed = 0xC0FFEEull;
            a.counter = 3;
            module_compute("sampler", "sample", 1, {TensorPort{dl, sizeof(float) * logits.size()}},
                           {TensorPort{out, sizeof(int) * kRows}}, a);
        };
        c.hash = [=]() { return hash_regions({{out, sizeof(int) * kRows}}); };
        return c;
    });
}

// ---- speculative_decoding + sampler verify_sample ----

namespace {
// 构造一条 q 行（kSpecQStride 个 int32：64 个 token id、-1 结束，随后 64 个概率的 float 位）。
constexpr int kQStride = 128;
std::vector<int32_t> make_q_row(int n_vocab, int k, Rng& r) {
    std::vector<int32_t> row(kQStride, -1);
    for (int i = 0; i < k; ++i) {
        row[i] = r.i(n_vocab);
        float bits = 0.0f;
        const float p = 0.01f + r.f(0.05f);
        std::memcpy(&bits, &p, sizeof bits);
        row[kQStride / 2 + i] = static_cast<int32_t>(bits);
    }
    row[k] = -1;
    return row;
}
}  // namespace

void register_spec_cases() {
    constexpr int kVocab = 4096;

    add_case("spec/draft_greedy", "speculative_decoding", []() -> TestCase {
        auto arena = make_arena();
        Rng r(0xA501);
        std::vector<float> logits(static_cast<size_t>(3) * kVocab);
        fill_f(logits, r, 2.0f);
        float* dl = arena->upload(logits);
        int* out = arena->arr<int>(3, true);
        TestCase c;
        c.name = "spec/draft_greedy";
        c.block = "speculative_decoding";
        c.run = [=]() {
            KernelOpArgs a;
            a.rows = 3;
            a.n_out = kVocab;
            a.greedy = 1;
            module_compute("speculative_decoding", "draft", 1,
                           {TensorPort{dl, sizeof(float) * logits.size()}},
                           {TensorPort{out, sizeof(int) * 3}}, a);
        };
        c.hash = [=]() { return hash_regions({{out, sizeof(int) * 3}}); };
        return c;
    });

    add_case("spec/draft_sample", "speculative_decoding", []() -> TestCase {
        auto arena = make_arena();
        Rng r(0xA502);
        std::vector<float> logits(static_cast<size_t>(3) * kVocab);
        fill_f(logits, r, 2.0f);
        std::vector<int> hist(16);
        for (auto& h : hist) h = r.i(kVocab);
        float* dl = arena->upload(logits);
        int* dh = arena->upload(hist);
        int* out = arena->arr<int>(3, true);
        TestCase c;
        c.name = "spec/draft_sample";
        c.block = "speculative_decoding";
        c.run = [=]() {
            KernelOpArgs a;
            a.rows = 3;
            a.n_out = kVocab;
            a.temperature = 0.8f;
            a.penalty_last_n = 4;
            a.history_len = 16;
            a.seed = 0xD1AF07ull;
            a.counter = 7;
            module_compute("speculative_decoding", "draft", 1,
                           {TensorPort{dl, sizeof(float) * logits.size()},
                            TensorPort{dh, sizeof(int) * hist.size()}},
                           {TensorPort{out, sizeof(int) * 3}}, a);
        };
        c.hash = [=]() { return hash_regions({{out, sizeof(int) * 3}}); };
        return c;
    });

    for (int kind : {0, 1}) {
        const std::string suffix = kind == 0 ? "verify_spec" : "verify_proposal";
        const std::string name = "spec/" + suffix;
        add_case(name, "speculative_decoding", [=]() -> TestCase {
            auto arena = make_arena();
            Rng r(0xA510u + static_cast<uint64_t>(kind));
            constexpr int kTokens = 4, kNQ = 2;
            std::vector<float> logits(static_cast<size_t>(kTokens) * kVocab);
            fill_f(logits, r, 2.0f);
            std::vector<int> hist(16);
            for (auto& h : hist) h = r.i(kVocab);
            std::vector<int32_t> dtok = {r.i(kVocab), r.i(kVocab), r.i(kVocab)};
            std::vector<int32_t> qbuf;
            for (int t = 0; t < kNQ; ++t) {
                const std::vector<int32_t> row = make_q_row(kVocab, 5, r);
                qbuf.insert(qbuf.end(), row.begin(), row.end());
            }
            float* dl = arena->upload(logits);
            int* dh = arena->upload(hist);
            int32_t* ddtok = arena->upload(dtok);
            int32_t* dqbuf = arena->upload(qbuf);
            int* out = arena->arr<int>(kTokens, true);
            TestCase c;
            c.name = name;
            c.block = "speculative_decoding";
            c.run = [=]() {
                KernelOpArgs a;
                a.rows = kTokens;
                a.n_out = kVocab;
                a.kind = kind;
                a.n_q = kNQ;
                a.temperature = 0.8f;
                a.seed = 0x5EC0DECull + kind;
                a.counter = 11;
                module_compute("speculative_decoding", "verify", 2,
                               {TensorPort{dl, sizeof(float) * logits.size()},
                                TensorPort{dh, sizeof(int) * hist.size()},
                                TensorPort{ddtok, sizeof(int32_t) * dtok.size()},
                                TensorPort{dqbuf, sizeof(int32_t) * qbuf.size()}},
                               {TensorPort{out, sizeof(int) * kTokens}}, a);
            };
            c.hash = [=]() { return hash_regions({{out, sizeof(int) * kTokens}}); };
            return c;
        });
    }
}

// ---- feed_forward：稠密 FFN（SwiGLU）decode，native 量化权重投影路径 ----
//
// out = down @ swiglu(gate @ x, up @ x)，三处投影均为 native GGUF Q8_0 块，走与生产一致的
// native_mmvq 内核链：quantize_q8_1(x) -> mmvq(gate/up) -> swiglu_quantize_q8_1 -> mmvq(down)。
// 权重为合成 Q8_0 块（scale/d 修补到合法小正数），经模块统一入口 invoke("feed_forward",
// "dense_decode") 调用；哈希 gate/up 中间量与最终输出。

void register_feed_forward_cases() {
    add_case("ffn/decode_q80", "feed_forward", []() -> TestCase {
        constexpr int64_t kNEmbd = 256, kNff = 512;
        const QuantType qt{8, 32, "q8_0"};
        auto arena = make_arena();
        Rng r(0xA601);
        // MMVQ 权重为 [n_out 行][n_in 列]：gate/up 为 [n_ff][n_embd]，down 为 [n_embd][n_ff]。
        const std::vector<uint8_t> wgate = make_quant_weights(qt, static_cast<int>(kNEmbd),
                                                              static_cast<int>(kNff), r);
        const std::vector<uint8_t> wup = make_quant_weights(qt, static_cast<int>(kNEmbd),
                                                            static_cast<int>(kNff), r);
        const std::vector<uint8_t> wdown = make_quant_weights(qt, static_cast<int>(kNff),
                                                              static_cast<int>(kNEmbd), r);
        void* dg = arena->upload_bytes(wgate);
        void* du = arena->upload_bytes(wup);
        void* dd = arena->upload_bytes(wdown);
        std::vector<float> x(static_cast<size_t>(kNEmbd));
        fill_f(x, r, 0.4f);
        float* dx = arena->upload(x);
        float* dgate = arena->arr<float>(static_cast<size_t>(kNff), true);
        float* dup = arena->arr<float>(static_cast<size_t>(kNff), true);
        float* dout = arena->arr<float>(static_cast<size_t>(kNEmbd), true);
        void* dxq8 = arena->arr<uint8_t>(native_q8_1_bytes(static_cast<int>(kNEmbd), 1), true);
        void* dsq8 = arena->arr<uint8_t>(native_q8_1_bytes(static_cast<int>(kNff), 1), true);
        const uint64_t wgate_bytes = wgate.size(), wup_bytes = wup.size(), wdown_bytes = wdown.size();
        auto status = std::make_shared<std::uint32_t>(kInvalidArgument);
        TestCase c;
        c.name = "ffn/decode_q80";
        c.block = "feed_forward";
        c.run = [=]() {
            strata::core::ModelGeometry g;
            g.n_embd = kNEmbd;
            g.n_ff = kNff;
            strata::core::WeightRef wg, wu, wd;
            wg.native_type = wu.native_type = wd.native_type = qt.type;
            wg.native_data = dg;
            wu.native_data = du;
            wd.native_data = dd;
            wg.ne0 = kNEmbd; wg.ne1 = kNff; wg.native_bytes = wgate_bytes;
            wu.ne0 = kNEmbd; wu.ne1 = kNff; wu.native_bytes = wup_bytes;
            wd.ne0 = kNff; wd.ne1 = kNEmbd; wd.native_bytes = wdown_bytes;
            strata::feed_forward_module::DenseFfnDecodeArgs a{g};
            a.wg = &wg; a.wu = &wu; a.wd = &wd;
            a.x = dx; a.out = dout; a.gate = dgate; a.up = dup;
            a.x_q8_1 = dxq8; a.swiglu_q8_1 = dsq8; a.stream = g_stream;
            *status = invoke("feed_forward", "dense_decode", &a, g_stream);
            if (*status == kOk && strata::rt::stream_sync(g_stream) != strata::rt::Ok)
                check_rt("stream sync");
        };
        c.hash = [=]() {
            if (*status != kOk) return std::string("ERR");
            return hash_regions({
                {dgate, static_cast<size_t>(kNff) * 4},
                {dup, static_cast<size_t>(kNff) * 4},
                {dout, static_cast<size_t>(kNEmbd) * 4},
            });
        };
        return c;
    });
}

// ---- runner ----

std::string default_golden() { return "engine/tests/module/module_bitwise_golden.txt"; }

// exec 一个全新子进程执行单个用例，结果字符串经管道回传；子进程崩溃/exit 而无结果则记 ABORT。
std::string exec_isolated(const std::string& name) {
#if defined(_WIN32)
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof sa;
    sa.bInheritHandle = TRUE;
    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) return "ABORT";
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    HANDLE nul = CreateFileA("NUL", GENERIC_WRITE, FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
    char exe[MAX_PATH] = {};
    GetModuleFileNameA(nullptr, exe, MAX_PATH);
    const std::string cmd = std::string("\"") + exe + "\" --child " + name + " " +
                            std::to_string((unsigned long long) (uintptr_t) wr);
    STARTUPINFOA si{};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = nul != INVALID_HANDLE_VALUE ? nul : GetStdHandle(STD_OUTPUT_HANDLE);
    si.hStdError = si.hStdOutput;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    PROCESS_INFORMATION pi{};
    const BOOL ok = CreateProcessA(nullptr, const_cast<char*>(cmd.c_str()), nullptr, nullptr, TRUE,
                                   CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    CloseHandle(wr);
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
    if (!ok) {
        CloseHandle(rd);
        return "ABORT";
    }
    char buf[256];
    DWORD got = 0;
    const BOOL rd_ok = ReadFile(rd, buf, sizeof buf - 1, &got, nullptr);
    CloseHandle(rd);
    WaitForSingleObject(pi.hProcess, INFINITE);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    if (rd_ok && got > 0) {
        buf[got] = 0;
        return std::string(buf);
    }
    return "ABORT";
#else
    int fds[2];
    if (pipe(fds) != 0) die("pipe", "");
    const pid_t pid = fork();
    if (pid < 0) die("fork", "");
    if (pid == 0) {
        close(fds[0]);
        const int devnull = ::open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            dup2(devnull, STDOUT_FILENO);
            close(devnull);
        }
        const std::string fd = std::to_string(fds[1]);
        execl("/proc/self/exe", "test_module_bitwise", "--child", name.c_str(), fd.c_str(),
              static_cast<char*>(nullptr));
        _exit(127);
    }
    close(fds[1]);
    char buf[256];
    const ssize_t rd = read(fds[0], buf, sizeof buf - 1);
    close(fds[0]);
    int wstatus = 0;
    waitpid(pid, &wstatus, 0);
    if (rd > 0) {
        buf[rd] = 0;
        return std::string(buf);
    }
    return "ABORT";
#endif
}

int run_test(const std::vector<CaseSpec>& list, const std::string& filter, const std::string& golden_path,
             bool update) {
    // --update-golden 也先读入既有 golden：只覆盖本次运行的条目，保留其余（含过滤外用例）。
    std::map<std::string, std::string> golden;
    {
        std::ifstream f(golden_path);
        if (f) {
            std::string line;
            while (std::getline(f, line)) {
                if (line.empty() || line[0] == '#') continue;
                std::istringstream is(line);
                std::string name, hash;
                if (!(is >> name >> hash)) continue;
                golden[name] = hash;
            }
        } else if (!update) {
            std::fprintf(stderr, "module_bitwise: golden file missing: %s "
                                 "(use --update-golden to create)\n", golden_path.c_str());
            return 1;
        }
    }
    std::ofstream out;
    if (update) {
        std::error_code ec;
        std::filesystem::create_directories(std::filesystem::path(golden_path).parent_path(), ec);
        out.open(golden_path);
        if (!out) die("cannot write golden", golden_path.c_str());
        out << "# module-level bitwise golden hashes (generated by test_module_bitwise --update-golden)\n";
    }
    std::set<std::string> updated;
    int pass = 0, fail = 0;
    for (const auto& sp : list) {
        if (!filter.empty() && sp.name.find(filter) == std::string::npos) continue;
        g_arenas.clear();
        std::string got;
        if (sp.block == "gemm") {
            // MMVQ 未映射类型可能在内核层 exit()/崩溃：用全新 exec 子进程隔离执行
            // （fork 继承 ACE 运行时状态不可靠），子进程结果经管道回传，无结果即 ABORT。
            got = exec_isolated(sp.name);
        } else {
            TestCase c = sp.make();
            c.run();
            got = c.hash();
        }
        if (update) {
            golden[sp.name] = got;
            updated.insert(sp.name);
            out << sp.name << " " << got << "\n";
            std::printf("UPDATED %-32s %s\n", sp.name.c_str(), got.c_str());
            ++pass;
            continue;
        }
        auto it = golden.find(sp.name);
        if (it == golden.end()) {
            std::printf("FAIL    %-32s missing in golden (got %s)\n", sp.name.c_str(), got.c_str());
            ++fail;
        } else if (it->second != got) {
            std::printf("FAIL    %-32s golden=%s got=%s\n", sp.name.c_str(), it->second.c_str(), got.c_str());
            ++fail;
        } else {
            std::printf("PASS    %-32s %s\n", sp.name.c_str(), got.c_str());
            ++pass;
        }
        std::fflush(stdout);
    }
    if (update) {
        // 追加本次未触及的既有条目（过滤外用例），避免更新丢失基线。
        for (const auto& kv : golden) {
            if (updated.count(kv.first)) continue;
            out << kv.first << " " << kv.second << "\n";
        }
        out.close();
    }
    g_arenas.clear();
    std::printf("\n%d passed, %d failed\n", pass, fail);
    return fail == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    bool update = false, mode_list = false;
    std::string filter, golden, child_name;
    unsigned long long child_fd = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--update-golden") update = true;
        else if (a == "--list") mode_list = true;
        else if (a == "--filter" && i + 1 < argc) filter = argv[++i];
        else if (a == "--golden" && i + 1 < argc) golden = argv[++i];
        else if (a == "--child" && i + 2 < argc) {
            child_name = argv[i + 1];
            child_fd = std::strtoull(argv[i + 2], nullptr, 10);
            i += 2;
        }
    }
    if (golden.empty()) golden = default_golden();

    if (strata::rt::init() != strata::rt::Ok) {
        std::fprintf(stderr, "module_bitwise: rt::init failed: %s\n",
                     strata::rt::error_string(strata::rt::last_error()));
        return 1;
    }
    if (strata::rt::device_count() <= 0) {
        std::fprintf(stderr, "module_bitwise: no compute device\n");
        return 1;
    }
    if (strata::rt::set_device(0) != strata::rt::Ok) {
        std::fprintf(stderr, "module_bitwise: cannot select device 0\n");
        return 1;
    }
    if (strata::rt::stream_create(&g_stream) != strata::rt::Ok) {
        std::fprintf(stderr, "module_bitwise: stream_create failed: %s\n",
                     strata::rt::error_string(strata::rt::last_error()));
        return 1;
    }

    register_elementwise_cases();
    register_quantization_cases();
    register_gemm_cases();
    register_sampler_cases();
    register_spec_cases();
    register_feed_forward_cases();

    const auto& list = specs();
    if (!child_name.empty()) {
        // 子进程模式：执行单个用例，把结果字符串写入指定 fd 后立即退出（跳过 teardown）。
        for (const auto& sp : list) {
            if (sp.name != child_name) continue;
            TestCase c = sp.make();
            c.run();
            const std::string v = c.hash();
#if defined(_WIN32)
            DWORD wrn = 0;
            WriteFile((HANDLE) (uintptr_t) child_fd, v.c_str(), (DWORD) (v.size() + 1), &wrn, nullptr);
#else
            const ssize_t wr = write((int) child_fd, v.c_str(), v.size() + 1);
            (void) wr;
#endif
            _exit(0);
        }
        _exit(2);
    }
    if (mode_list) {
        for (const auto& sp : list) std::printf("%-32s %s\n", sp.name.c_str(), sp.block.c_str());
        return 0;
    }
    return run_test(list, filter, golden, update);
}