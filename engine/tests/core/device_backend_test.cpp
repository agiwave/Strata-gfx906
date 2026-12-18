// tests/core/device_backend_test.cpp - the device abstraction, the registry and the structured policy parsing
// (docs/MULTI_DEVICE_ARCHITECTURE.md sections 3 and 6).  Pure CPU, no GPU, no model.
#include "strata/core/device_backend.hpp"
#include "strata/core/device_cpu.hpp"
#include "strata/core/device_policy.hpp"
#include "strata/core/device_pool.hpp"

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

using namespace strata::core;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_fail;
}

class MockDevice final : public DeviceBackend {
public:
    MockDevice(DeviceKind kind, int ordinal, uint64_t total, uint64_t free_b) {
        c.kind = kind;
        c.ordinal = ordinal;
        c.name = std::string(device_kind_name(kind)) + ":" + std::to_string(ordinal);
        c.mem_total = total;
        free_b_ = free_b;
    }
    const DeviceCaps& caps() const override { return c; }
    uint64_t free_bytes() override { return free_b_; }
    bool reserve(uint64_t) override { return true; }
    void release(uint64_t) override {}
    DeviceBlock alloc(uint64_t n) override { return std::calloc(1, n ? (size_t) n : 1); }
    void free_block(DeviceBlock b) override { std::free(b); }
    bool copy_h2d(DeviceBlock d, const void* s, uint64_t n) override { std::memcpy(d, s, (size_t) n); return true; }
    bool copy_d2h(void* d, DeviceBlock s, uint64_t n) override { std::memcpy(d, s, (size_t) n); return true; }
    bool compute_experts(const ExpertJob&, std::string&) override { return true; }
    bool gather_ple_rows(const PleJob&, std::string&) override { return true; }
    void* stream() override { return nullptr; }
    void sync() override {}
    bool record_event(void**) override { return false; }
    bool wait_event(void*) override { return false; }

private:
    DeviceCaps c;
    uint64_t free_b_ = 0;
};
}  // namespace

int main() {
    // ---- device references and order parsing ----
    {
        DeviceRef r;
        std::string err;
        check(parse_device_ref("cuda:0", r, err) && r.kind == DeviceKind::Cuda && r.ordinal == 0, "parse cuda:0");
        check(parse_device_ref(" hip:1 ", r, err) && r.kind == DeviceKind::Hip && r.ordinal == 1, "parse hip:1 with spaces");
        check(parse_device_ref("cpu", r, err) && r.kind == DeviceKind::Cpu && r.ordinal == 0, "parse cpu");
        check(!parse_device_ref("cpu:1", r, err), "cpu ordinal 1 is refused");
        check(!parse_device_ref("tpu:0", r, err), "unknown kind is refused");
        check(!parse_device_ref("cuda:x", r, err), "bad ordinal is refused");
        check(!parse_device_ref("", r, err), "empty reference is refused");

        DeviceOrder order;
        check(parse_device_order("cuda:0,hip:0,cpu", order, err) && order.size() == 3 &&
                  order[0].kind == DeviceKind::Cuda && order[1].kind == DeviceKind::Hip &&
                  order[2].kind == DeviceKind::Cpu,
              "parse device order cuda:0,hip:0,cpu");
        check(!parse_device_order("cuda:0,,cpu", order, err), "empty order entry is refused");
        check(!parse_device_order("cuda:0,cuda:0", order, err), "duplicate order entry is refused");
        check(!parse_device_order("", order, err), "empty order is refused");
    }

    // ---- structured policy spec (section 6.1) ----
    {
        DevicePolicySpec spec;
        std::string err;
        check(parse_device_policy_spec("cuda:0,hip:0,cpu", "", spec, err), "policy spec parses order");
        check(spec.device_order.size() == 3 && spec.device_order[1] == "hip:0", "policy spec keeps order");
        check(spec.scheduler == "layered", "default scheduler is layered");
        check(spec.order_flag && spec.allow_cpu_fallback && spec.allow_ssd_fallback, "spec defaults");
        check(parse_device_policy_spec("", "parallel", spec, err) && spec.scheduler == "parallel", "parse scheduler parallel");
        check(parse_device_policy_spec("", "hybrid", spec, err) && spec.scheduler == "hybrid", "parse scheduler hybrid");
        check(!parse_device_policy_spec("", "fast", spec, err), "unknown scheduler is refused");
        check(!parse_device_policy_spec("npu:0", "", spec, err), "bad order is refused");

        // device budgets are exact byte counts, never floats
        {
            std::vector<uint64_t> budgets;
            const std::vector<std::string> order{"cuda:0", "hip:0", "cpu"};
            check(parse_device_budgets("cuda:0=10737418240,hip:0=21474836480,cpu=1073741824", order, budgets, err) &&
                  budgets[0] == 10737418240ull && budgets[1] == 21474836480ull && budgets[2] == 1073741824ull,
                  "device budgets parse exact bytes");
            check(parse_device_budgets("cuda:0=10GiB,hip:0=20GiB", order, budgets, err) &&
                  budgets[0] == 10ull * 1024 * 1024 * 1024 && budgets[1] == 20ull * 1024 * 1024 * 1024 && budgets[2] == 0,
                  "device budgets parse integer GiB suffixes");
            check(!parse_device_budgets("cuda:0=10.5GiB", order, budgets, err), "float device budget is refused");
            check(!parse_device_budgets("cuda:0=10GiB,cuda:0=20GiB", order, budgets, err), "duplicate device budget is refused");
            check(!parse_device_budgets("cuda:0=10GiB,npu:0=1GiB", order, budgets, err), "unknown device budget is refused");
            check(parse_device_budgets("1073741824,2147483648", order, budgets, err) &&
                  budgets[0] == 1073741824ull && budgets[1] == 2147483648ull && budgets[2] == 0,
                  "positional device budgets assign in order");
        }

        // legacy string still maps to a structured order
        check(device_policy_spec_from_legacy("cuda-hip", spec, err) && spec.device_order.size() == 2 &&
                  spec.device_order[0] == "cuda:0" && spec.device_order[1] == "hip:0",
              "legacy cuda-hip maps to [cuda:0, hip:0]");
        check(device_policy_spec_from_legacy("hip-cpu", spec, err) && spec.device_order.size() == 2 &&
                  spec.device_order[0] == "hip:0" && spec.device_order[1] == "cpu",
              "legacy hip-cpu maps to [hip:0, cpu]");
        check(device_policy_spec_from_legacy("cuda-ram", spec, err) && spec.device_order.size() == 1 &&
                  spec.device_order[0] == "cuda:0",
              "legacy cuda-ram maps to [cuda:0] (pinned RAM is not a separate device)");
        check(!device_policy_spec_from_legacy("cuda", spec, err), "legacy single word is refused");
    }

    // ---- CpuDevice backend ----
    {
        CpuDevice cpu(1ull << 30);
        check(cpu.caps().kind == DeviceKind::Cpu && cpu.zero_copy_compute(), "CpuDevice caps and zero-copy");
        check(cpu.reserve(100) && cpu.free_bytes() == (1ull << 30) - 100, "CpuDevice reserve reduces free bytes");
        cpu.release(100);
        check(cpu.free_bytes() == (1ull << 30), "CpuDevice release restores free bytes");
        DeviceBlock b = cpu.alloc(16);
        check(b != nullptr, "CpuDevice alloc");
        const float src[4] = {1, 2, 3, 4};
        check(cpu.copy_h2d(b, src, sizeof(src)), "CpuDevice copy_h2d");
        float dst[4] = {};
        check(cpu.copy_d2h(dst, b, sizeof(dst)) && dst[2] == 3.0f, "CpuDevice copy_d2h");
        check(cpu.device_alias(b) == b, "CpuDevice alias is the block");
        cpu.free_block(b);
        std::string err;
        ExpertJob job;
        check(!cpu.compute_experts(job, err) && !err.empty(), "CpuDevice reports compute not attached yet");
    }

    // ---- registry: automatic order and explicit order ----
    {
        DeviceRegistry reg;
        check(reg.register_device(std::make_unique<MockDevice>(DeviceKind::Cpu, 0, 48ull << 30, 40ull << 30)), "register cpu");
        check(reg.register_device(std::make_unique<MockDevice>(DeviceKind::Hip, 0, 32ull << 30, 30ull << 30)), "register hip");
        check(reg.register_device(std::make_unique<MockDevice>(DeviceKind::Cuda, 0, 12ull << 30, 10ull << 30)), "register cuda");
        check(reg.register_device(std::make_unique<MockDevice>(DeviceKind::Cuda, 1, 12ull << 30, 11ull << 30)), "register cuda1");
        check(!reg.register_device(std::make_unique<MockDevice>(DeviceKind::Cuda, 0, 12ull << 30, 1)), "duplicate rejected");

        std::vector<DeviceBackend*> out;
        std::string err;
        check(reg.enumerate({}, out, err) && out.size() == 4, "auto enumerate returns every device");
        check(out[0]->caps().kind == DeviceKind::Cuda && out[0]->caps().ordinal == 1, "auto order: CUDA by free memory desc first");
        check(out[1]->caps().kind == DeviceKind::Cuda && out[1]->caps().ordinal == 0, "auto order: second CUDA");
        check(out[2]->caps().kind == DeviceKind::Hip, "auto order: HIP after CUDA");
        check(out[3]->caps().kind == DeviceKind::Cpu, "auto order: CPU always last");

        DeviceOrder order;
        check(parse_device_order("hip:0,cuda:0,cpu", order, err), "parse explicit order");
        check(reg.enumerate(order, out, err) && out.size() == 3, "explicit enumerate");
        check(out[0]->caps().kind == DeviceKind::Hip && out[1]->caps().ordinal == 0 && out[2]->caps().kind == DeviceKind::Cpu,
              "explicit order is preserved");
        DeviceOrder missing;
        missing.push_back(DeviceRef{DeviceKind::Cuda, 5});
        check(!reg.enumerate(missing, out, err) && err.find("cuda:5") != std::string::npos, "missing device is named in the error");
    }

    std::printf(g_fail ? "device_backend_test: %d FAILED\n" : "device_backend_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
