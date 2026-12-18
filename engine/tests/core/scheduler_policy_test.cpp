// tests/core/scheduler_policy_test.cpp - layered / parallel / hybrid policies on the same placement table
// (docs/MULTI_DEVICE_ARCHITECTURE.md section 5.3).  Mock devices, pure CPU.
//
// All three policies must agree on assignment (every task to its owner, router order kept) and differ only in
// submission and wait semantics.  Switching a policy on the same DevicePool and PlacementTable costs nothing.
#include "strata/core/device_pool.hpp"

#include <cstdio>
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

class TraceDevice final : public DeviceBackend {
public:
    TraceDevice(DeviceKind kind, int ordinal, std::vector<std::string>* trace)
        : trace_(trace) {
        c.kind = kind;
        c.ordinal = ordinal;
        c.name = std::string(device_kind_name(kind)) + ":" + std::to_string(ordinal);
        c.mem_total = 64ull << 30;
    }
    const DeviceCaps& caps() const override { return c; }
    uint64_t free_bytes() override { return c.mem_total; }
    bool reserve(uint64_t) override { return true; }
    void release(uint64_t) override {}
    DeviceBlock alloc(uint64_t) override { return nullptr; }
    void free_block(DeviceBlock) override {}
    bool copy_h2d(DeviceBlock, const void*, uint64_t) override { return true; }
    bool copy_d2h(void*, DeviceBlock, uint64_t) override { return true; }
    bool compute_experts(const ExpertJob& job, std::string&) override {
        trace_->push_back(c.name + ".compute(" + std::to_string(job.tasks.size()) + ")");
        return true;
    }
    bool gather_ple_rows(const PleJob&, std::string&) override { return true; }
    void* stream() override { return nullptr; }
    void sync() override { trace_->push_back(c.name + ".sync"); }
    bool record_event(void**) override { return false; }
    bool wait_event(void*) override { return false; }

private:
    DeviceCaps c;
    std::vector<std::string>* trace_;
};
}  // namespace

int main() {
    std::vector<std::string> trace;
    TraceDevice cuda(DeviceKind::Cuda, 0, &trace);
    TraceDevice hip(DeviceKind::Hip, 0, &trace);
    TraceDevice cpu(DeviceKind::Cpu, 0, &trace);
    std::vector<DeviceBackend*> pool{&cuda, &hip, &cpu};
    DevicePool dp(pool, std::make_unique<LayeredPolicy>());

    // 3 layers x 2 experts, 2 blobs each; cuda holds 2 blobs, hip 2, cpu 1, last stays unowned.
    PlacementSolveInput in;
    in.n_layers = 3;
    in.n_experts = 2;
    in.layer_blob_bytes = {100};
    in.devices = {{200, true}, {200, true}, {100, true}};
    PlacementTable table;
    std::string err;
    check(solve_placement(in, table, err), "placement solves");

    WindowJobs w;
    w.tasks = {{0, 0}, {0, 1}, {1, 0}, {1, 1}, {2, 0}};
    int cuda_tasks = 0, hip_tasks = 0, cpu_tasks = 0;
    for (const ExpertTask& t : w.tasks) {
        const int d = table.owner(t.layer, t.expert);
        if (d == 0) ++cuda_tasks;
        else if (d == 1) ++hip_tasks;
        else if (d == 2) ++cpu_tasks;
    }
    check(cuda_tasks == 2 && hip_tasks == 2 && cpu_tasks == 1, "each device owns its share of the window");

    // ---- layered ----
    {
        const SchedulePlan p = dp.plan_window(w, table);
        check(p.steps.size() == 3, "layered: three non-empty devices");
        check(p.steps[0].device == 0 && p.steps[1].device == 1 && p.steps[2].device == 2, "layered: priority order");
        check(p.wait_mode == WaitMode::AfterEach, "layered: waits after each device");
        trace.clear();
        const auto r = dp.dispatch_window(w, table);
        check(r.submitted == 3 && r.succeeded == 3, "layered dispatch succeeds");
        const std::vector<std::string> expect = {
            "cuda:0.compute(2)", "cuda:0.sync", "hip:0.compute(2)", "hip:0.sync", "cpu:0.compute(1)", "cpu:0.sync"};
        check(trace == expect, "layered trace: compute+sync one device at a time");
    }

    // ---- parallel: all compute first, then all sync ----
    dp.set_policy(std::make_unique<ParallelPolicy>());
    check(std::string(dp.policy().name()) == "parallel", "policy switched to parallel");
    {
        const SchedulePlan p = dp.plan_window(w, table);
        check(p.steps.size() == 3 && p.wait_mode == WaitMode::AllAtEnd, "parallel: same steps, all wait at end");
        check(p.steps[0].tasks == dp.plan_window(w, table).steps[0].tasks, "parallel: same placement table");
        trace.clear();
        const auto r = dp.dispatch_window(w, table);
        check(r.succeeded == 3, "parallel dispatch succeeds");
        const std::vector<std::string> expect = {
            "cuda:0.compute(2)", "hip:0.compute(2)", "cpu:0.compute(1)", "cuda:0.sync", "hip:0.sync", "cpu:0.sync"};
        check(trace == expect, "parallel trace: all compute, then all sync");
    }

    // ---- hybrid: first device priority, rest behind it ----
    dp.set_policy(std::make_unique<HybridPolicy>());
    check(std::string(dp.policy().name()) == "hybrid", "policy switched to hybrid");
    {
        const SchedulePlan p = dp.plan_window(w, table);
        check(p.steps.size() == 3 && p.wait_mode == WaitMode::PriorityThenRest, "hybrid: priority then rest");
        trace.clear();
        const auto r = dp.dispatch_window(w, table);
        check(r.succeeded == 3, "hybrid dispatch succeeds");
        const std::vector<std::string> expect = {
            "cuda:0.compute(2)", "cuda:0.sync", "hip:0.compute(2)", "cpu:0.compute(1)", "hip:0.sync", "cpu:0.sync"};
        check(trace == expect, "hybrid trace: first device awaited, others submitted together");
    }

    // ---- assignment invariant across all three policies: same tasks per device ----
    {
        std::unique_ptr<SchedulerPolicy> policies[] = {std::make_unique<LayeredPolicy>(),
                                                       std::make_unique<ParallelPolicy>(),
                                                       std::make_unique<HybridPolicy>()};
        std::vector<DevicePlan> ref;
        for (auto& pol : policies) {
            const SchedulePlan p = pol->plan_window(w, table, pool);
            size_t total = 0;
            for (const DevicePlan& s : p.steps) total += s.tasks.size();
            check(total == w.tasks.size(), std::string(pol->name()) + ": every task is assigned exactly once");
            if (ref.empty()) { ref = p.steps; continue; }
            bool same = ref.size() == p.steps.size();
            for (size_t i = 0; same && i < ref.size(); ++i)
                same = ref[i].device == p.steps[i].device && ref[i].tasks.size() == p.steps[i].tasks.size();
            check(same, std::string(pol->name()) + ": same device assignment as layered");
        }
    }

    std::printf(g_fail ? "scheduler_policy_test: %d FAILED\n" : "scheduler_policy_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
