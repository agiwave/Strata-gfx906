// tests/core/device_pool_test.cpp - DevicePool dispatch, PLE gather, warm-up and owner routing
// (docs/MULTI_DEVICE_ARCHITECTURE.md section 5).  Mock devices, pure CPU.
#include "strata/core/device_pool.hpp"

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace strata::core;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_fail;
}
constexpr uint64_t MiB = 1ull << 20;

struct Stats {
    int compute_calls = 0;
    int sync_calls = 0;
    int warm_calls = 0;
    size_t last_tasks = 0;
    int ple_calls = 0;
    bool fail_compute = false;
};

class MockDevice final : public DeviceBackend {
public:
    MockDevice(DeviceKind kind, int ordinal, uint64_t total) {
        c.kind = kind;
        c.ordinal = ordinal;
        c.name = std::string(device_kind_name(kind)) + ":" + std::to_string(ordinal);
        c.mem_total = total;
    }
    const DeviceCaps& caps() const override { return c; }
    uint64_t free_bytes() override { return c.mem_total; }
    bool reserve(uint64_t) override { return true; }
    void release(uint64_t) override {}
    DeviceBlock alloc(uint64_t n) override { return std::calloc(1, n ? (size_t) n : 1); }
    void free_block(DeviceBlock b) override { std::free(b); }
    bool copy_h2d(DeviceBlock, const void*, uint64_t) override { return true; }
    bool copy_d2h(void*, DeviceBlock, uint64_t) override { return true; }
    bool compute_experts(const ExpertJob& job, std::string& err) override {
        ++st.compute_calls;
        st.last_tasks = job.tasks.size();
        if (st.fail_compute) { err = "mock failure"; return false; }
        return true;
    }
    bool gather_ple_rows(const PleJob&, std::string&) override {
        ++st.ple_calls;
        return true;
    }
    void warm(const std::vector<DeviceBlock>& blocks) override {
        ++st.warm_calls;
        st.last_tasks = blocks.size();
    }
    void* stream() override { return nullptr; }
    void sync() override { ++st.sync_calls; }
    bool record_event(void**) override { return false; }
    bool wait_event(void*) override { return false; }

    Stats st;

private:
    DeviceCaps c;
};
}  // namespace

int main() {
    MockDevice hip(DeviceKind::Hip, 0, 400 * MiB);
    MockDevice cpu(DeviceKind::Cpu, 0, 10ull << 30);
    std::vector<DeviceBackend*> pool{&hip, &cpu};
    DevicePool dp(pool, std::make_unique<LayeredPolicy>());

    // Placement: layer 0 on hip (350 MiB of 400 MiB), layers 1-3 overflow to cpu; PLE does not fit the 50 MiB
    // left on hip, so it lands on cpu.
    PlacementSolveInput in;
    in.n_layers = 4;
    in.dense_layer_bytes = 350 * MiB;
    in.ple_bytes = 64 * MiB;
    in.devices = {{400 * MiB, true}, {10ull << 30, true}};
    PlacementTable table;
    std::string err;
    check(solve_placement(in, table, err), "placement solves: " + err);
    check(table.layer_owner_of(0) == 0 && table.layer_owner_of(1) == 1 && table.layer_owner_of(3) == 1,
          "hip holds layer 0, cpu holds layers 1-3");
    check(table.ple_owner == 1, "after one 350 MiB layer hip has no room for PLE, cpu takes it");

    // Window tasks routed by owner
    WindowJobs w;
    w.tasks = {{0, 0}, {1, 0}, {2, 0}, {3, 0}, {0, 0}};   // duplicate task keeps router order
    const SchedulePlan plan = dp.plan_window(w, table);
    check(plan.steps.size() == 2, "two devices have work");
    check(plan.steps[0].device == 0 && plan.steps[0].tasks.size() == 2, "hip step has the two layer-0 tasks");
    check(plan.steps[1].device == 1 && plan.steps[1].tasks.size() == 3, "cpu step has the three layers 1-3 tasks");
    check(plan.wait_mode == WaitMode::AfterEach && std::string(plan.policy) == "layered", "layered plan semantics");

    const auto res = dp.dispatch_window(w, table);
    check(res.submitted == 2 && res.succeeded == 2 && res.errors.empty(), "dispatch submits and succeeds on both devices");
    check(hip.st.compute_calls == 1 && cpu.st.compute_calls == 1, "one compute call per device");
    check(hip.st.last_tasks == 2 && cpu.st.last_tasks == 3, "each device receives its own tasks");
    check(hip.st.sync_calls == 1 && cpu.st.sync_calls == 1, "layered syncs each device after its work");

    // PLE gather goes to ple_owner (cpu)
    PleJob pj;
    check(dp.gather_ple(table, pj, err), "gather_ple succeeds: " + err);
    check(cpu.st.ple_calls == 1 && hip.st.ple_calls == 0, "PLE gather runs on the PLE owner");

    // warm_all calls warm once per device with its own warm plan blocks
    table.warm_plan.resize(2);
    int dummy = 0;
    table.warm_plan[0].push_back(&dummy);
    dp.warm_all(table);
    check(hip.st.warm_calls == 1 && cpu.st.warm_calls == 1, "warm_all warms every device");
    check(hip.st.last_tasks == 1 && cpu.st.last_tasks == 0, "warm passes each device's own warm plan blocks");

    // An owner index outside the pool falls back to the last CPU device.
    PlacementTable bogus = table;
    bogus.layer_owner.assign(1, (int8_t) 9);
    WindowJobs wu;
    wu.tasks = {{0, 0}};
    const SchedulePlan ub = dp.plan_window(wu, bogus);
    check(ub.steps.size() == 1 && ub.steps[0].device == 1, "an out-of-pool owner falls back to the CPU device");

    // compute failure is reported and does not stop the other device
    hip.st.fail_compute = true;
    hip.st.compute_calls = cpu.st.compute_calls = 0;
    const auto res2 = dp.dispatch_window(w, table);
    check(res2.submitted == 2 && res2.succeeded == 1 && res2.errors.size() == 1, "failed device is reported");
    check(cpu.st.compute_calls == 1, "the other device still runs");

    // ---- dense Qwen3.5-0.8B over three mock devices: cuda 0.3 GiB + hip 0.4 GiB + cpu 10 GiB ----
    {
        constexpr uint64_t GiB = 1ull << 30;
        MockDevice cuda(DeviceKind::Cuda, 0, (uint64_t) (0.3 * GiB));
        MockDevice hip2(DeviceKind::Hip, 0, (uint64_t) (0.4 * GiB));
        MockDevice cpu2(DeviceKind::Cpu, 0, 10 * GiB);
        std::vector<DeviceBackend*> p3{&cuda, &hip2, &cpu2};
        DevicePool dp3(p3, std::make_unique<LayeredPolicy>());
        PlacementSolveInput in3;
        in3.n_layers = 25;
        in3.dense_layer_bytes = 34 * MiB;
        in3.devices = {{(uint64_t) (0.3 * GiB), true}, {(uint64_t) (0.4 * GiB), true}, {10 * GiB, true}};
        PlacementTable t3;
        std::string e3;
        check(solve_placement(in3, t3, e3), "3-device dense placement solves: " + e3);
        WindowJobs w3;
        for (int l = 0; l < 25; ++l) w3.tasks.push_back({l, 0});
        const SchedulePlan pl3 = dp3.plan_window(w3, t3);
        check(pl3.steps.size() == 3, "3-device layered plan has one step per device");
        if (pl3.steps.size() == 3) {
            check(pl3.steps[0].device == 0 && pl3.steps[0].tasks.size() == 9, "3-device: cuda step has 9 layers");
            check(pl3.steps[1].device == 1 && pl3.steps[1].tasks.size() == 12, "3-device: hip step has 12 layers");
            check(pl3.steps[2].device == 2 && pl3.steps[2].tasks.size() == 4, "3-device: cpu step has 4 layers");
        }
        const auto r3 = dp3.dispatch_window(w3, t3);
        check(r3.submitted == 3 && r3.succeeded == 3 && r3.errors.empty(), "3-device dispatch succeeds on all three");
        check(cuda.st.compute_calls == 1 && hip2.st.compute_calls == 1 && cpu2.st.compute_calls == 1,
              "3-device: one compute call per device");
    }

    std::printf(g_fail ? "device_pool_test: %d FAILED\n" : "device_pool_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
