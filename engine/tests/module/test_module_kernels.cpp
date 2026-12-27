// tests/module/test_module_kernels.cpp - 内核计算模块的设备级冒烟测试。
// 有可用设备时验证 elementwise/quantization/gemm/sampler 的 compute op 真实执行；
// 无设备环境（纯宿主 CI）打印跳过并返回 0。
#include "strata/module/module.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/platform/runtime.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace strata::module;

namespace {

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        ++g_checks;                                                            \
        if (!(cond)) {                                                         \
            ++g_failures;                                                      \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); \
        }                                                                      \
    } while (0)

void* dev_alloc(size_t bytes) {
    void* p = nullptr;
    if (strata::rt::malloc(&p, bytes ? bytes : 1) != strata::rt::Ok) return nullptr;
    return p;
}

bool h2d(void* dst, const void* src, size_t bytes) {
    return strata::rt::memcpy(dst, src, bytes, strata::rt::CopyHostToDevice) == strata::rt::Ok;
}

bool d2h(void* dst, const void* src, size_t bytes) {
    return strata::rt::memcpy(dst, src, bytes, strata::rt::CopyDeviceToHost) == strata::rt::Ok;
}

}  // namespace

int main() {
    if (strata::rt::init() != strata::rt::Ok) {
        std::printf("MODULE_KERNELS_TEST_SKIP: runtime init unavailable\n");
        return 0;
    }
    if (strata::rt::device_count() <= 0) {
        std::printf("MODULE_KERNELS_TEST_SKIP: no compute device\n");
        return 0;
    }
    if (strata::rt::set_device(0) != strata::rt::Ok) {
        std::printf("MODULE_KERNELS_TEST_SKIP: cannot select device 0\n");
        return 0;
    }
    {
        const auto caps = strata::rt::device_capabilities();
        CHECK(caps.size() == (size_t) strata::rt::device_count(), "device capabilities match visible device count");
        CHECK(!caps.empty() && caps[0].compute_score > 0.0 && caps[0].total_memory > 0, "first device has valid capability metrics");
        bool seen_cpu = false;
        for (const auto& c : caps) {
            if (c.is_cpu) seen_cpu = true;
            else CHECK(!seen_cpu, "accelerators stay ahead of CPU in capability order");
            CHECK(c.ordinal >= 0 && c.ordinal < (int) caps.size(), "capability ordinal is dense");
        }
        const int best = strata::rt::select_device_by_capability(0, true);
        if (!caps.empty() && !caps[0].is_cpu)
            CHECK(best == caps[0].ordinal, "capability selection picks the highest-ranked accelerator");
        else
            CHECK(best == -1, "accelerator selection returns -1 when only CPU is visible");
    }
    strata::rt::Stream stream = nullptr;
    if (strata::rt::stream_create(&stream) != strata::rt::Ok) {
        std::printf("MODULE_KERNELS_TEST_SKIP: cannot create stream\n");
        return 0;
    }

    // ---- elementwise: cast_bf16 ----
    {
        const ModuleInterface* el = get("elementwise");
        CHECK(el != nullptr, "elementwise module present");
        if (el) {
            constexpr int64_t n = 32;
            std::vector<float> x(n);
            for (int64_t i = 0; i < n; ++i) x[i] = 0.25f * static_cast<float>(i + 1);
            void* xd = dev_alloc(n * sizeof(float));
            void* yd = dev_alloc(n * sizeof(uint16_t));
            CHECK(xd && yd, "alloc cast buffers");
            if (xd && yd && h2d(xd, x.data(), n * sizeof(float))) {
                CreateArgs ca;
                CreateResult cr = el->create(ca);
                CHECK(cr.status == kOk && cr.instance, "elementwise create");
                if (cr.instance) {
                    TensorPort in{{xd}, n * sizeof(float)};
                    TensorPort out{{yd}, n * sizeof(uint16_t)};
                    KernelOpArgs ka;
                    ka.n = n;
                    ComputeCall call;
                    call.op = op_id(el->describe(), "cast_bf16");
                    call.inputs = &in;
                    call.input_count = 1;
                    call.outputs = &out;
                    call.output_count = 1;
                    call.args = &ka;
                    call.stream = stream;
                    CHECK(el->compute(cr.instance, call) == kOk, "cast_bf16 computes");
                    CHECK(strata::rt::stream_sync(stream) == strata::rt::Ok, "cast_bf16 stream sync");
                    std::vector<uint16_t> y(n);
                    if (d2h(y.data(), yd, n * sizeof(uint16_t))) {
                        for (int64_t i = 0; i < n; ++i) {
                            uint32_t bits = static_cast<uint32_t>(y[i]) << 16;
                            float fy = 0.0f;
                            std::memcpy(&fy, &bits, sizeof fy);
                            const float tol = 0.01f * std::fmax(1.0f, std::fabs(x[i]));
                            CHECK(std::fabs(fy - x[i]) <= tol, "cast_bf16 matches within BF16 precision");
                        }
                    }
                    el->destroy(cr.instance);
                }
            }
            if (xd) strata::rt::free(xd);
            if (yd) strata::rt::free(yd);
        }
    }

    // ---- elementwise: rms_norm ----
    {
        const ModuleInterface* el = get("elementwise");
        if (el) {
            constexpr int64_t cols = 4;
            std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f};
            std::vector<float> gamma = {1.0f, 1.0f, 1.0f, 1.0f};
            void* xd = dev_alloc(cols * sizeof(float));
            void* gd = dev_alloc(cols * sizeof(float));
            void* yd = dev_alloc(cols * sizeof(float));
            CHECK(xd && gd && yd, "alloc norm buffers");
            if (xd && gd && yd && h2d(xd, x.data(), cols * sizeof(float)) &&
                h2d(gd, gamma.data(), cols * sizeof(float))) {
                CreateArgs ca;
                CreateResult cr = el->create(ca);
                if (cr.instance) {
                    TensorPort in[2] = {{{xd}, cols * sizeof(float)}, {{gd}, cols * sizeof(float)}};
                    TensorPort out{{yd}, cols * sizeof(float)};
                    KernelOpArgs ka;
                    ka.rows = 1;
                    ka.cols = cols;
                    ka.eps = 1e-6f;
                    ComputeCall call;
                    call.op = op_id(el->describe(), "rms_norm");
                    call.inputs = in;
                    call.input_count = 2;
                    call.outputs = &out;
                    call.output_count = 1;
                    call.args = &ka;
                    call.stream = stream;
                    CHECK(el->compute(cr.instance, call) == kOk, "rms_norm computes");
                    CHECK(strata::rt::stream_sync(stream) == strata::rt::Ok, "rms_norm stream sync");
                    std::vector<float> y(cols);
                    if (d2h(y.data(), yd, cols * sizeof(float))) {
                        float rms = std::sqrt((1.0f + 4.0f + 9.0f + 16.0f) / 4.0f + 1e-6f);
                        for (int64_t c = 0; c < cols; ++c) {
                            const float expect = x[c] / rms;
                            CHECK(std::fabs(y[c] - expect) <= 1e-3f * std::fmax(1.0f, std::fabs(expect)),
                                  "rms_norm matches reference");
                        }
                    }
                    el->destroy(cr.instance);
                }
            }
            if (xd) strata::rt::free(xd);
            if (gd) strata::rt::free(gd);
            if (yd) strata::rt::free(yd);
        }
    }

    // ---- quantization + gemm：Q8_0 权重 × Q8_1 激活 ----
    {
        const ModuleInterface* qz = get("quantization");
        const ModuleInterface* gm = get("gemm");
        CHECK(qz && gm, "quantization and gemm modules present");
        if (qz && gm) {
            constexpr int64_t n_in = 32;
            constexpr int64_t n_out = 2;
            std::vector<float> x(n_in, 1.0f);
            // 两个 GGUF Q8_0 块：{ half d ; int8 qs[32] }。row0: d=1.0, row1: d=2.0，qs 全 1。
            std::vector<uint8_t> w(n_out * 34, 0);
            uint16_t d1 = 0x3C00, d2 = 0x4000;
            std::memcpy(w.data(), &d1, sizeof d1);
            std::memcpy(w.data() + 34, &d2, sizeof d2);
            for (int64_t r = 0; r < n_out; ++r)
                for (int64_t i = 0; i < 32; ++i) w[static_cast<size_t>(r * 34 + 2 + i)] = 1;

            void* xd = dev_alloc(n_in * sizeof(float));
            void* wd = dev_alloc(w.size());
            void* sd = dev_alloc(36);
            void* yd = dev_alloc(n_out * sizeof(float));
            void* qdz = dev_alloc(36);
            CHECK(xd && wd && sd && yd && qdz, "alloc gemm buffers");
            if (xd && wd && sd && yd && qdz && h2d(xd, x.data(), x.size() * sizeof(float)) &&
                h2d(wd, w.data(), w.size())) {
                CreateArgs ca;
                CreateResult cq = qz->create(ca);
                if (cq.instance) {
                    TensorPort in{{xd}, n_in * sizeof(float)};
                    TensorPort out{{qdz}, 36};
                    KernelOpArgs ka;
                    ka.kind = 0;
                    ka.n_in = n_in;
                    ka.rows = 1;
                    ComputeCall call;
                    call.op = op_id(qz->describe(), "quantize");
                    call.inputs = &in;
                    call.input_count = 1;
                    call.outputs = &out;
                    call.output_count = 1;
                    call.args = &ka;
                    call.stream = stream;
                    CHECK(qz->compute(cq.instance, call) == kOk, "quantization computes q8_1");
                    qz->destroy(cq.instance);
                }
                CreateResult cg = gm->create(ca);
                if (cg.instance) {
                    TensorPort in[3] = {{{xd}, n_in * sizeof(float)}, {{wd}, w.size()}, {{sd}, 36}};
                    TensorPort out{{yd}, n_out * sizeof(float)};
                    KernelOpArgs ka;
                    ka.kind = 8;  // GGUF Q8_0
                    ka.n_in = n_in;
                    ka.n_out = n_out;
                    ka.rows = 1;
                    ComputeCall call;
                    call.op = op_id(gm->describe(), "gemv");
                    call.inputs = in;
                    call.input_count = 3;
                    call.outputs = &out;
                    call.output_count = 1;
                    call.args = &ka;
                    call.stream = stream;
                    CHECK(gm->compute(cg.instance, call) == kOk, "gemv computes");
                    CHECK(strata::rt::stream_sync(stream) == strata::rt::Ok, "gemv stream sync");
                    std::vector<float> y(n_out, 0.0f);
                    if (d2h(y.data(), yd, y.size() * sizeof(float))) {
                        CHECK(std::fabs(y[0] - 32.0f) <= 0.5f, "gemv row0 = sum(x)");
                        CHECK(std::fabs(y[1] - 64.0f) <= 1.0f, "gemv row1 = 2*sum(x)");
                    }
                    gm->destroy(cg.instance);
                }
            }
            if (xd) strata::rt::free(xd);
            if (wd) strata::rt::free(wd);
            if (sd) strata::rt::free(sd);
            if (yd) strata::rt::free(yd);
            if (qdz) strata::rt::free(qdz);
        }
    }

    // ---- sampler: 贪心 argmax ----
    {
        const ModuleInterface* sp = get("sampler");
        CHECK(sp != nullptr, "sampler module present");
        if (sp) {
            std::vector<float> logits = {0.0f, 3.0f, 1.0f, 2.0f};
            void* ld = dev_alloc(logits.size() * sizeof(float));
            void* od = dev_alloc(sizeof(int32_t));
            CHECK(ld && od, "alloc sample buffers");
            if (ld && od && h2d(ld, logits.data(), logits.size() * sizeof(float))) {
                CreateArgs ca;
                CreateResult cr = sp->create(ca);
                if (cr.instance) {
                    TensorPort in{{ld}, logits.size() * sizeof(float)};
                    TensorPort out{{od}, sizeof(int32_t)};
                    KernelOpArgs ka;
                    ka.rows = 1;
                    ka.n_out = static_cast<int64_t>(logits.size());
                    ka.top_k = 0;
                    ka.greedy = 1;
                    ka.temperature = 0.0f;
                    ComputeCall call;
                    call.op = op_id(sp->describe(), "sample");
                    call.inputs = &in;
                    call.input_count = 1;
                    call.outputs = &out;
                    call.output_count = 1;
                    call.args = &ka;
                    call.stream = stream;
                    CHECK(sp->compute(cr.instance, call) == kOk, "sampler computes");
                    CHECK(strata::rt::stream_sync(stream) == strata::rt::Ok, "sampler stream sync");
                    int32_t tok = -1;
                    if (d2h(&tok, od, sizeof tok)) CHECK(tok == 1, "greedy sample picks argmax");
                    sp->destroy(cr.instance);
                }
            }
            if (ld) strata::rt::free(ld);
            if (od) strata::rt::free(od);
        }
    }

    // ---- speculative_decoding: 贪心验证窗口逐行 argmax ----
    {
        const ModuleInterface* sd = get("speculative_decoding");
        CHECK(sd != nullptr, "speculative_decoding module present");
        if (sd) {
            constexpr int rows = 3;
            constexpr int vocab = 4;
            const std::vector<float> logits = {
                0.0f, 3.0f, 1.0f, 2.0f,
                5.0f, 0.0f, 1.0f, 2.0f,
                0.0f, 1.0f, 2.0f, 9.0f,
            };
            const std::vector<int32_t> drafts = {1, 2};
            void* ld = dev_alloc(logits.size() * sizeof(float));
            void* dd = dev_alloc(drafts.size() * sizeof(int32_t));
            void* od = dev_alloc(rows * sizeof(int32_t));
            CHECK(ld && dd && od, "alloc spec verify buffers");
            if (ld && dd && od && h2d(ld, logits.data(), logits.size() * sizeof(float)) &&
                h2d(dd, drafts.data(), drafts.size() * sizeof(int32_t))) {
                CreateArgs ca;
                CreateResult cr = sd->create(ca);
                CHECK(cr.status == kOk && cr.instance, "speculative_decoding create");
                if (cr.instance) {
                    TensorPort in[4] = {{{ld}, logits.size() * sizeof(float)},
                                         {{nullptr}, 0},
                                         {{dd}, drafts.size() * sizeof(int32_t)},
                                         {{nullptr}, 0}};
                    TensorPort out{{od}, rows * sizeof(int32_t)};
                    KernelOpArgs ka;
                    ka.kind = 0;
                    ka.rows = rows;
                    ka.n_out = vocab;
                    ka.greedy = 1;
                    ka.temperature = 0.0f;
                    ka.penalty_last_n = 0;
                    ComputeCall call;
                    call.op = op_id(sd->describe(), "verify");
                    call.inputs = in;
                    call.input_count = 4;
                    call.outputs = &out;
                    call.output_count = 1;
                    call.args = &ka;
                    call.stream = stream;
                    CHECK(sd->compute(cr.instance, call) == kOk, "greedy verify computes");
                    CHECK(strata::rt::stream_sync(stream) == strata::rt::Ok, "greedy verify stream sync");
                    std::vector<int32_t> toks(rows, -1);
                    if (d2h(toks.data(), od, rows * sizeof(int32_t))) {
                        CHECK(toks[0] == 1, "greedy verify accepts matching draft");
                        CHECK(toks[1] == 0, "greedy verify rejects to target argmax");
                        CHECK(toks[2] == 3, "greedy verify bonus row argmax");
                    }
                    sd->destroy(cr.instance);
                }
            }
            if (ld) strata::rt::free(ld);
            if (dd) strata::rt::free(dd);
            if (od) strata::rt::free(od);
        }
    }

    // ---- speculative_decoding: 贪心草稿逐行 argmax ----
    {
        const ModuleInterface* sd = get("speculative_decoding");
        if (sd) {
            constexpr int rows = 2;
            constexpr int vocab = 4;
            const std::vector<float> logits = {
                0.0f, 2.0f, 5.0f, 1.0f,
                7.0f, 3.0f, 0.0f, 2.0f,
            };
            void* ld = dev_alloc(logits.size() * sizeof(float));
            void* od = dev_alloc(rows * sizeof(int32_t));
            CHECK(ld && od, "alloc draft buffers");
            if (ld && od && h2d(ld, logits.data(), logits.size() * sizeof(float))) {
                CreateArgs ca;
                CreateResult cr = sd->create(ca);
                if (cr.instance) {
                    TensorPort in[2] = {{{ld}, logits.size() * sizeof(float)}, {{nullptr}, 0}};
                    TensorPort out{{od}, rows * sizeof(int32_t)};
                    KernelOpArgs ka;
                    ka.rows = rows;
                    ka.n_out = vocab;
                    ka.greedy = 1;
                    ka.temperature = 0.0f;
                    ComputeCall call;
                    call.op = op_id(sd->describe(), "draft");
                    call.inputs = in;
                    call.input_count = 2;
                    call.outputs = &out;
                    call.output_count = 1;
                    call.args = &ka;
                    call.stream = stream;
                    CHECK(sd->compute(cr.instance, call) == kOk, "greedy draft computes");
                    CHECK(strata::rt::stream_sync(stream) == strata::rt::Ok, "greedy draft stream sync");
                    std::vector<int32_t> toks(rows, -1);
                    if (d2h(toks.data(), od, rows * sizeof(int32_t))) {
                        CHECK(toks[0] == 2, "greedy draft row0 argmax");
                        CHECK(toks[1] == 0, "greedy draft row1 argmax");
                    }
                    sd->destroy(cr.instance);
                }
            }
            if (ld) strata::rt::free(ld);
            if (od) strata::rt::free(od);
        }
    }

    // ---- speculative_decoding: 非贪心拒绝采样（点质量草稿） ----
    {
        const ModuleInterface* sd = get("speculative_decoding");
        if (sd) {
            constexpr int rows = 3;
            constexpr int vocab = 4;
            const std::vector<float> logits = {
                0.0f, 10.0f, 0.0f, 0.0f,
                10.0f, 0.0f, 0.0f, 0.0f,
                0.0f, 0.0f, 0.0f, 10.0f,
            };
            const std::vector<int32_t> drafts = {1, 1};
            void* ld = dev_alloc(logits.size() * sizeof(float));
            void* dd = dev_alloc(drafts.size() * sizeof(int32_t));
            void* od = dev_alloc(rows * sizeof(int32_t));
            CHECK(ld && dd && od, "alloc spec random verify buffers");
            if (ld && dd && od && h2d(ld, logits.data(), logits.size() * sizeof(float)) &&
                h2d(dd, drafts.data(), drafts.size() * sizeof(int32_t))) {
                CreateArgs ca;
                CreateResult cr = sd->create(ca);
                if (cr.instance) {
                    TensorPort in[4] = {{{ld}, logits.size() * sizeof(float)},
                                         {{nullptr}, 0},
                                         {{dd}, drafts.size() * sizeof(int32_t)},
                                         {{nullptr}, 0}};
                    TensorPort out{{od}, rows * sizeof(int32_t)};
                    KernelOpArgs ka;
                    ka.kind = 0;
                    ka.rows = rows;
                    ka.n_out = vocab;
                    ka.greedy = 0;
                    ka.temperature = 1.0f;
                    ka.top_k = 4;
                    ka.top_p = 1.0f;
                    ka.min_p = 0.0f;
                    ka.min_keep = 1;
                    ka.seed = 1;
                    ka.counter = 0;
                    ka.penalty_last_n = 0;
                    ka.n_q = 0;
                    ComputeCall call;
                    call.op = op_id(sd->describe(), "verify");
                    call.inputs = in;
                    call.input_count = 4;
                    call.outputs = &out;
                    call.output_count = 1;
                    call.args = &ka;
                    call.stream = stream;
                    CHECK(sd->compute(cr.instance, call) == kOk, "random verify computes");
                    CHECK(strata::rt::stream_sync(stream) == strata::rt::Ok, "random verify stream sync");
                    std::vector<int32_t> toks(rows, -1);
                    if (d2h(toks.data(), od, rows * sizeof(int32_t))) {
                        CHECK(toks[0] == 1, "random verify accepts likely draft");
                        CHECK(toks[1] == 0, "random verify rejects unlikely draft to residual mass");
                        CHECK(toks[2] == 3, "random verify bonus row sample");
                    }
                    sd->destroy(cr.instance);
                }
            }
            if (ld) strata::rt::free(ld);
            if (dd) strata::rt::free(dd);
            if (od) strata::rt::free(od);
        }
    }

    // ---- speculative_decoding: proposal 门控 measure（mu 列表 + 残差/PlainBonus） ----
    {
        const ModuleInterface* sd = get("speculative_decoding");
        if (sd) {
            constexpr int rows = 3;
            constexpr int vocab = 4;
            const std::vector<float> logits = {
                0.0f, 0.0f, 0.0f, 0.0f,
                10.0f, 0.0f, 0.0f, 0.0f,
                0.0f, 0.0f, 0.0f, 10.0f,
            };
            const std::vector<int32_t> drafts = {1, 1};
            std::vector<int32_t> qhost(2 * 128, -1);
            auto set_mu = [&](int row, const std::vector<int32_t>& ids, const std::vector<float>& probs) {
                int32_t* base = qhost.data() + row * 128;
                float* pr = reinterpret_cast<float*>(base + 64);
                for (size_t i = 0; i < ids.size(); ++i) {
                    base[i] = ids[i];
                    pr[i] = probs[i];
                }
            };
            set_mu(0, {1}, {0.1f});
            set_mu(1, {1}, {0.5f});
            void* ld = dev_alloc(logits.size() * sizeof(float));
            void* dd = dev_alloc(drafts.size() * sizeof(int32_t));
            void* qd = dev_alloc(qhost.size() * sizeof(int32_t));
            void* od = dev_alloc(rows * sizeof(int32_t));
            CHECK(ld && dd && qd && od, "alloc spec proposal buffers");
            if (ld && dd && qd && od && h2d(ld, logits.data(), logits.size() * sizeof(float)) &&
                h2d(dd, drafts.data(), drafts.size() * sizeof(int32_t)) &&
                h2d(qd, qhost.data(), qhost.size() * sizeof(int32_t))) {
                CreateArgs ca;
                CreateResult cr = sd->create(ca);
                if (cr.instance) {
                    TensorPort in[4] = {{{ld}, logits.size() * sizeof(float)},
                                         {{nullptr}, 0},
                                         {{dd}, drafts.size() * sizeof(int32_t)},
                                         {{qd}, qhost.size() * sizeof(int32_t)}};
                    TensorPort out{{od}, rows * sizeof(int32_t)};
                    KernelOpArgs ka;
                    ka.kind = 1;
                    ka.rows = rows;
                    ka.n_out = vocab;
                    ka.greedy = 0;
                    ka.temperature = 1.0f;
                    ka.top_k = 4;
                    ka.top_p = 1.0f;
                    ka.min_p = 0.0f;
                    ka.min_keep = 1;
                    ka.seed = 1;
                    ka.counter = 0;
                    ka.penalty_last_n = 0;
                    ka.n_q = 2;
                    ComputeCall call;
                    call.op = op_id(sd->describe(), "verify");
                    call.inputs = in;
                    call.input_count = 4;
                    call.outputs = &out;
                    call.output_count = 1;
                    call.args = &ka;
                    call.stream = stream;
                    CHECK(sd->compute(cr.instance, call) == kOk, "proposal verify computes");
                    CHECK(strata::rt::stream_sync(stream) == strata::rt::Ok, "proposal verify stream sync");
                    std::vector<int32_t> toks(rows, -1);
                    if (d2h(toks.data(), od, rows * sizeof(int32_t))) {
                        CHECK(toks[0] == 1, "proposal accepts mu offer within mass");
                        CHECK(toks[1] == 0, "proposal rejects to residual p-mu");
                        CHECK(toks[2] == 3, "proposal plain bonus row sample");
                    }
                    sd->destroy(cr.instance);
                }
            }
            if (ld) strata::rt::free(ld);
            if (dd) strata::rt::free(dd);
            if (qd) strata::rt::free(qd);
            if (od) strata::rt::free(od);
        }
    }

    // ---- speculative_decoding: proposal 无效 mu 与 NULL tail ----
    {
        const ModuleInterface* sd = get("speculative_decoding");
        if (sd) {
            constexpr int rows = 2;
            constexpr int vocab = 4;
            const std::vector<float> logits = {
                0.0f, 0.0f, 0.0f, 0.0f,
                10.0f, 0.0f, 0.0f, 0.0f,
            };
            const std::vector<int32_t> drafts = {2};
            std::vector<int32_t> qhost(2 * 128, -1);
            qhost[0] = 1;
            reinterpret_cast<float*>(qhost.data() + 64)[0] = 1.0f;
            qhost[128 + 0] = 0;
            reinterpret_cast<float*>(qhost.data() + 128 + 64)[0] = 0.2f;
            void* ld = dev_alloc(logits.size() * sizeof(float));
            void* dd = dev_alloc(drafts.size() * sizeof(int32_t));
            void* qd = dev_alloc(qhost.size() * sizeof(int32_t));
            void* od = dev_alloc(rows * sizeof(int32_t));
            CHECK(ld && dd && qd && od, "alloc spec proposal error buffers");
            if (ld && dd && qd && od && h2d(ld, logits.data(), logits.size() * sizeof(float)) &&
                h2d(dd, drafts.data(), drafts.size() * sizeof(int32_t)) &&
                h2d(qd, qhost.data(), qhost.size() * sizeof(int32_t))) {
                CreateArgs ca;
                CreateResult cr = sd->create(ca);
                if (cr.instance) {
                    TensorPort in[4] = {{{ld}, logits.size() * sizeof(float)},
                                         {{nullptr}, 0},
                                         {{dd}, drafts.size() * sizeof(int32_t)},
                                         {{qd}, qhost.size() * sizeof(int32_t)}};
                    TensorPort out{{od}, rows * sizeof(int32_t)};
                    KernelOpArgs ka;
                    ka.kind = 1;
                    ka.rows = rows;
                    ka.n_out = vocab;
                    ka.greedy = 0;
                    ka.temperature = 1.0f;
                    ka.top_k = 4;
                    ka.top_p = 1.0f;
                    ka.min_p = 0.0f;
                    ka.min_keep = 1;
                    ka.seed = 1;
                    ka.counter = 0;
                    ka.penalty_last_n = 0;
                    ka.n_q = 2;
                    ComputeCall call;
                    call.op = op_id(sd->describe(), "verify");
                    call.inputs = in;
                    call.input_count = 4;
                    call.outputs = &out;
                    call.output_count = 1;
                    call.args = &ka;
                    call.stream = stream;
                    CHECK(sd->compute(cr.instance, call) == kOk, "proposal error/null computes");
                    CHECK(strata::rt::stream_sync(stream) == strata::rt::Ok, "proposal error/null sync");
                    std::vector<int32_t> toks(rows, -1);
                    if (d2h(toks.data(), od, rows * sizeof(int32_t))) {
                        CHECK(toks[0] == -2147483647, "proposal emits error token for missing mu");
                        CHECK(toks[1] == 0, "null tail samples residual p-mu");
                    }
                    sd->destroy(cr.instance);
                }
            }
            if (ld) strata::rt::free(ld);
            if (dd) strata::rt::free(dd);
            if (qd) strata::rt::free(qd);
            if (od) strata::rt::free(od);
        }
    }

    // ---- speculative_decoding: 非贪心耦合草稿采样（ACE coupled draft 链路） ----
    {
        const ModuleInterface* sd = get("speculative_decoding");
        if (sd) {
            constexpr int rows = 2;
            constexpr int vocab = 4;
            const std::vector<float> logits = {
                0.0f, 0.0f, 50.0f, 0.0f,
                50.0f, 0.0f, 0.0f, 0.0f,
            };
            void* ld = dev_alloc(logits.size() * sizeof(float));
            void* od = dev_alloc(rows * sizeof(int32_t));
            CHECK(ld && od, "alloc spec coupled draft buffers");
            if (ld && od && h2d(ld, logits.data(), logits.size() * sizeof(float))) {
                CreateArgs ca;
                CreateResult cr = sd->create(ca);
                if (cr.instance) {
                    TensorPort in[2] = {{{ld}, logits.size() * sizeof(float)}, {{nullptr}, 0}};
                    TensorPort out{{od}, rows * sizeof(int32_t)};
                    KernelOpArgs ka;
                    ka.rows = rows;
                    ka.n_out = vocab;
                    ka.greedy = 0;
                    ka.temperature = 1.0f;
                    ka.top_k = 4;
                    ka.top_p = 1.0f;
                    ka.min_p = 0.0f;
                    ka.min_keep = 1;
                    ka.seed = 1;
                    ka.counter = 0;
                    ka.penalty_last_n = 0;
                    ComputeCall call;
                    call.op = op_id(sd->describe(), "draft");
                    call.inputs = in;
                    call.input_count = 2;
                    call.outputs = &out;
                    call.output_count = 1;
                    call.args = &ka;
                    call.stream = stream;
                    CHECK(sd->compute(cr.instance, call) == kOk, "coupled draft computes");
                    CHECK(strata::rt::stream_sync(stream) == strata::rt::Ok, "coupled draft stream sync");
                    std::vector<int32_t> toks(rows, -1);
                    if (d2h(toks.data(), od, rows * sizeof(int32_t))) {
                        CHECK(toks[0] == 2, "coupled draft row 0");
                        CHECK(toks[1] == 0, "coupled draft row 1");
                    }
                    sd->destroy(cr.instance);
                }
            }
            if (ld) strata::rt::free(ld);
            if (od) strata::rt::free(od);
        }
    }

    // ---- speculative_decoding: 非贪心 verify 带 q 列表接受路径 ----
    {
        const ModuleInterface* sd = get("speculative_decoding");
        if (sd) {
            constexpr int rows = 2;
            constexpr int vocab = 4;
            const std::vector<float> logits = {
                0.0f, 10.0f, 0.0f, 0.0f,
                10.0f, 0.0f, 0.0f, 0.0f,
            };
            const std::vector<int32_t> drafts = {1};
            std::vector<int32_t> qhost(128, -1);
            qhost[0] = 1;
            reinterpret_cast<float*>(qhost.data() + 64)[0] = 0.5f;
            void* ld = dev_alloc(logits.size() * sizeof(float));
            void* dd = dev_alloc(drafts.size() * sizeof(int32_t));
            void* qd = dev_alloc(qhost.size() * sizeof(int32_t));
            void* od = dev_alloc(rows * sizeof(int32_t));
            CHECK(ld && dd && qd && od, "alloc spec q verify buffers");
            if (ld && dd && qd && od && h2d(ld, logits.data(), logits.size() * sizeof(float)) &&
                h2d(dd, drafts.data(), drafts.size() * sizeof(int32_t)) &&
                h2d(qd, qhost.data(), qhost.size() * sizeof(int32_t))) {
                CreateArgs ca;
                CreateResult cr = sd->create(ca);
                if (cr.instance) {
                    TensorPort in[4] = {{{ld}, logits.size() * sizeof(float)},
                                         {{nullptr}, 0},
                                         {{dd}, drafts.size() * sizeof(int32_t)},
                                         {{qd}, qhost.size() * sizeof(int32_t)}};
                    TensorPort out{{od}, rows * sizeof(int32_t)};
                    KernelOpArgs ka;
                    ka.kind = 0;
                    ka.rows = rows;
                    ka.n_out = vocab;
                    ka.greedy = 0;
                    ka.temperature = 1.0f;
                    ka.top_k = 4;
                    ka.top_p = 1.0f;
                    ka.min_p = 0.0f;
                    ka.min_keep = 1;
                    ka.seed = 1;
                    ka.counter = 0;
                    ka.penalty_last_n = 0;
                    ka.n_q = 1;
                    ComputeCall call;
                    call.op = op_id(sd->describe(), "verify");
                    call.inputs = in;
                    call.input_count = 4;
                    call.outputs = &out;
                    call.output_count = 1;
                    call.args = &ka;
                    call.stream = stream;
                    CHECK(sd->compute(cr.instance, call) == kOk, "q verify computes");
                    CHECK(strata::rt::stream_sync(stream) == strata::rt::Ok, "q verify stream sync");
                    std::vector<int32_t> toks(rows, -1);
                    if (d2h(toks.data(), od, rows * sizeof(int32_t))) {
                        CHECK(toks[0] == 1, "q verify accepts draft through q list");
                        CHECK(toks[1] == 0, "q verify bonus row");
                    }
                    sd->destroy(cr.instance);
                }
            }
            if (ld) strata::rt::free(ld);
            if (dd) strata::rt::free(dd);
            if (qd) strata::rt::free(qd);
            if (od) strata::rt::free(od);
        }
    }

    // ---- speculative_decoding: 非贪心耦合草稿施加历史惩罚 ----
    {
        const ModuleInterface* sd = get("speculative_decoding");
        if (sd) {
            constexpr int rows = 1;
            constexpr int vocab = 4;
            const std::vector<float> logits = {3.0f, 0.0f, 0.0f, 0.0f};
            const std::vector<int32_t> history = {0};
            void* ld = dev_alloc(logits.size() * sizeof(float));
            void* hd = dev_alloc(history.size() * sizeof(int32_t));
            void* od = dev_alloc(rows * sizeof(int32_t));
            CHECK(ld && hd && od, "alloc coupled penalty buffers");
            if (ld && hd && od && h2d(ld, logits.data(), logits.size() * sizeof(float)) &&
                h2d(hd, history.data(), history.size() * sizeof(int32_t))) {
                CreateArgs ca;
                CreateResult cr = sd->create(ca);
                if (cr.instance) {
                    TensorPort in[2] = {{{ld}, logits.size() * sizeof(float)},
                                         {{hd}, history.size() * sizeof(int32_t)}};
                    TensorPort out{{od}, rows * sizeof(int32_t)};
                    KernelOpArgs ka;
                    ka.rows = rows;
                    ka.n_out = vocab;
                    ka.greedy = 0;
                    ka.temperature = 1.0f;
                    ka.top_k = 1;
                    ka.top_p = 1.0f;
                    ka.min_p = 0.0f;
                    ka.min_keep = 1;
                    ka.seed = 1;
                    ka.counter = 0;
                    ka.penalty_last_n = 4;
                    ka.penalty_present = 5.0f;
                    ka.history_len = 1;
                    ComputeCall call;
                    call.op = op_id(sd->describe(), "draft");
                    call.inputs = in;
                    call.input_count = 2;
                    call.outputs = &out;
                    call.output_count = 1;
                    call.args = &ka;
                    call.stream = stream;
                    CHECK(sd->compute(cr.instance, call) == kOk, "coupled penalty draft computes");
                    CHECK(strata::rt::stream_sync(stream) == strata::rt::Ok, "coupled penalty draft sync");
                    std::vector<int32_t> toks(rows, -1);
                    if (d2h(toks.data(), od, rows * sizeof(int32_t))) {
                        CHECK(toks[0] == 1, "coupled penalty shifts draft away from history token");
                    }
                    sd->destroy(cr.instance);
                }
            }
            if (ld) strata::rt::free(ld);
            if (hd) strata::rt::free(hd);
            if (od) strata::rt::free(od);
        }
    }

    // ---- sampler: coupled_draft_stage 映射宿主内存拷贝 ----
    {
        strata::kernels::SamplerParams* mapped_params = nullptr;
        int32_t* mapped_hist = nullptr;
        void* params_d = dev_alloc(sizeof(strata::kernels::SamplerParams));
        void* ring_d = dev_alloc(8 * sizeof(int32_t));
        CHECK(mapped_params == nullptr && strata::rt::malloc_host(&mapped_params, sizeof(strata::kernels::SamplerParams)) == strata::rt::Ok &&
              mapped_hist == nullptr && strata::rt::malloc_host(&mapped_hist, 4 * sizeof(int32_t)) == strata::rt::Ok,
              "alloc mapped coupled stage inputs");
        CHECK(params_d && ring_d, "alloc coupled stage device outputs");
        if (mapped_params && mapped_hist && params_d && ring_d) {
            *mapped_params = strata::kernels::SamplerParams{};
            mapped_params->penalty_last_n = 2;
            mapped_hist[2] = 7;
            mapped_hist[3] = 8;
            strata::kernels::coupled_draft_stage(mapped_params, mapped_hist,
                                                 static_cast<strata::kernels::SamplerParams*>(params_d),
                                                 static_cast<int32_t*>(ring_d), 4, stream);
            CHECK(strata::rt::stream_sync(stream) == strata::rt::Ok, "coupled stage stream sync");
            strata::kernels::SamplerParams out_p{};
            std::vector<int32_t> ring(8, 0);
            if (d2h(&out_p, params_d, sizeof(out_p)) && d2h(ring.data(), ring_d, ring.size() * sizeof(int32_t))) {
                CHECK(out_p.penalty_last_n == 2, "coupled stage copies params");
                CHECK(ring[2] == 7 && ring[3] == 8, "coupled stage copies mapped history tail");
            }
        }
        if (mapped_params) strata::rt::free_host(mapped_params);
        if (mapped_hist) strata::rt::free_host(mapped_hist);
        if (params_d) strata::rt::free(params_d);
        if (ring_d) strata::rt::free(ring_d);
    }

    // ---- sampler: spec_draft_sample prob 模式写出 q 列表 ----
    {
        constexpr int nv = 4;
        constexpr int cap = 4;
        const std::vector<float> logits = {0.0f, 0.0f, 50.0f, 0.0f};
        strata::kernels::SamplerParams p{};
        p.top_k = 4;
        p.top_p = 1.0f;
        p.min_p = 0.0f;
        p.temperature = 1.0f;
        p.min_keep = 1;
        p.penalty_last_n = 0;
        p.seed = 1;
        p.counter = 0;
        p.greedy = false;
        p.logit_bias = nullptr;
        p.gumbel = false;
        std::vector<int32_t> ring_init(cap + 1, -1);
        std::vector<int32_t> qrow_init(128, -1);
        void* logits_d = dev_alloc(logits.size() * sizeof(float));
        void* params_d = dev_alloc(sizeof(p));
        void* ring_d = dev_alloc(ring_init.size() * sizeof(int32_t));
        void* step_d = dev_alloc(sizeof(int32_t));
        void* scratch_d = dev_alloc(strata::kernels::coupled_draft_scratch_bytes(nv));
        void* out_id_d = dev_alloc(sizeof(int32_t));
        void* out_prob_d = dev_alloc(sizeof(float));
        void* qrows_d = dev_alloc(qrow_init.size() * sizeof(int32_t));
        CHECK(logits_d && params_d && ring_d && step_d && scratch_d && out_id_d && out_prob_d && qrows_d,
              "alloc spec draft sample buffers");
        int32_t step = 0;
        if (logits_d && params_d && ring_d && step_d && scratch_d && out_id_d && out_prob_d && qrows_d &&
            h2d(logits_d, logits.data(), logits.size() * sizeof(float)) && h2d(params_d, &p, sizeof(p)) &&
            h2d(ring_d, ring_init.data(), ring_init.size() * sizeof(int32_t)) &&
            h2d(step_d, &step, sizeof(step)) &&
            h2d(qrows_d, qrow_init.data(), qrow_init.size() * sizeof(int32_t))) {
            strata::kernels::spec_draft_sample(static_cast<float*>(logits_d), nv, nullptr, nullptr, nv,
                                               static_cast<const strata::kernels::SamplerParams*>(params_d),
                                               static_cast<int32_t*>(ring_d), cap, 0,
                                               static_cast<const int32_t*>(step_d), scratch_d,
                                               static_cast<int32_t*>(out_id_d), static_cast<float*>(out_prob_d),
                                               static_cast<int32_t*>(qrows_d), 1, 1.0f, stream);
            CHECK(strata::rt::stream_sync(stream) == strata::rt::Ok, "spec draft sample sync");
            int32_t out_id = -1;
            float out_prob = 0.0f;
            std::vector<int32_t> ring(cap + 1, 0);
            std::vector<int32_t> qrow(128, 0);
            if (d2h(&out_id, out_id_d, sizeof(out_id)) && d2h(&out_prob, out_prob_d, sizeof(out_prob)) &&
                d2h(ring.data(), ring_d, ring.size() * sizeof(int32_t)) &&
                d2h(qrow.data(), qrows_d, qrow.size() * sizeof(int32_t))) {
                const float qtop = *reinterpret_cast<float*>(qrow.data() + 64);
                CHECK(out_id == 2, "spec draft sample picks token");
                CHECK(out_prob > 0.9f, "spec draft sample reported prob");
                CHECK(ring[cap] == 2, "spec draft sample writes ring");
                CHECK(qrow[0] == 2 && qtop > 0.9f && qrow[4] == -1, "spec draft sample writes q list");
            }
        }
        if (logits_d) strata::rt::free(logits_d);
        if (params_d) strata::rt::free(params_d);
        if (ring_d) strata::rt::free(ring_d);
        if (step_d) strata::rt::free(step_d);
        if (scratch_d) strata::rt::free(scratch_d);
        if (out_id_d) strata::rt::free(out_id_d);
        if (out_prob_d) strata::rt::free(out_prob_d);
        if (qrows_d) strata::rt::free(qrows_d);
    }

    // ---- 多设备：在其余可见 ACE 设备上创建设备放置实例并执行 elementwise ----
    {
        const int n_devices = strata::rt::device_count();
        if (n_devices > 1) {
            std::vector<int> ids((size_t) n_devices);
            for (int i = 0; i < n_devices; ++i) ids[(size_t) i] = i;
            for (int dev = 1; dev < n_devices; ++dev) {
                strata::rt::DeviceCapability cap{};
                if (strata::rt::get_device_capability(&cap, dev) == strata::rt::Ok && cap.is_cpu) {
                    // CPU 设备当前作为宿主 PLE/专家池资源暴露；ACE C 风格内核尚未生成 CPU entry，跳过内核执行测试。
                    strata::rt::set_device(0);
                    continue;
                }
                const strata::rt::Error sel = strata::rt::set_device(dev);
                CHECK(sel == strata::rt::Ok, "select extra device");
                if (sel != strata::rt::Ok) break;
                strata::rt::Stream ds = nullptr;
                if (strata::rt::stream_create(&ds) == strata::rt::Ok) {
                    constexpr int64_t n = 4;
                    const std::vector<float> x = {1.0f, 2.0f, -1.0f, 0.5f};
                    const std::vector<uint16_t> want = {0x3f80u, 0x4000u, 0xbf80u, 0x3f00u};
                    void* xd = dev_alloc(n * sizeof(float));
                    void* yd = dev_alloc(n * sizeof(uint16_t));
                    const ModuleInterface* el = get("elementwise");
                    CHECK(el != nullptr, "elementwise module on extra device");
                    if (el && xd && yd && h2d(xd, x.data(), n * sizeof(float))) {
                        const DevicePlacement pl = make_placement(ids.data(), (uint32_t) ids.size(),
                                                                  (uint32_t) dev, 0, 1);
                        CreateArgs ca;
                        ca.placement = &pl;
                        CreateResult cr = el->create(ca);
                        CHECK(cr.status == kOk && cr.instance != nullptr, "create module on extra device");
                        if (cr.instance) {
                            TensorPort in{{xd}, n * sizeof(float)};
                            TensorPort out{{yd}, n * sizeof(uint16_t)};
                            KernelOpArgs ka;
                            ka.n = n;
                            ComputeCall call;
                            call.op = op_id(el->describe(), "cast_bf16");
                            call.inputs = &in;
                            call.input_count = 1;
                            call.outputs = &out;
                            call.output_count = 1;
                            call.args = &ka;
                            call.stream = ds;
                            CHECK(el->compute(cr.instance, call) == kOk, "extra device cast computes");
                            CHECK(strata::rt::stream_sync(ds) == strata::rt::Ok, "extra device cast sync");
                            std::vector<uint16_t> got((size_t) n, 0);
                            if (d2h(got.data(), yd, n * sizeof(uint16_t))) {
                                CHECK(got == want, "extra device cast values");
                            }
                            el->destroy(cr.instance);
                        }
                    }
                    if (xd) strata::rt::free(xd);
                    if (yd) strata::rt::free(yd);
                    strata::rt::stream_destroy(ds);
                }
            }
            CHECK(strata::rt::set_device(0) == strata::rt::Ok, "restore device 0");
        }
    }

    strata::rt::stream_destroy(stream);
    if (g_failures == 0) {
        std::printf("MODULE_KERNELS_TEST_OK checks=%d\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "MODULE_KERNELS_TEST_FAILED checks=%d failures=%d\n", g_checks, g_failures);
    return 1;
}
