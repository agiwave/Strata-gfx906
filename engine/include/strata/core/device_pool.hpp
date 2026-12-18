// include/strata/core/device_pool.hpp - multi-device architecture, runtime core and scheduler policies
// (docs/MULTI_DEVICE_ARCHITECTURE.md section 5).
//
// DeviceRegistry enumerates devices in priority order.  DevicePool owns one executor per device and a
// replaceable SchedulerPolicy: layered (default), parallel and hybrid all consume the same PlacementTable and
// the same DevicePool.  A policy only decides submission order and wait semantics; every policy keeps the
// router-order output invariant (results stay in the [n_tok][k][hidden] layout).
#pragma once

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include "strata/core/device_backend.hpp"
#include "strata/core/device_policy.hpp"
#include "strata/core/placement_table.hpp"

namespace strata::core {

// ------------------------------------------------------------------------------------------------ registry

class DeviceRegistry {
public:
    static DeviceRegistry& instance() {
        static DeviceRegistry r;
        return r;
    }

    /// Takes ownership.  Returns false when a device with the same (kind, ordinal) is already registered.
    bool register_device(std::unique_ptr<DeviceBackend> dev) {
        if (!dev) return false;
        for (const auto& have : owned_)
            if (have->caps().kind == dev->caps().kind && have->caps().ordinal == dev->caps().ordinal) return false;
        owned_.push_back(std::move(dev));
        return true;
    }

    void clear() { owned_.clear(); }

    /// Priority for automatic order: CUDA first, then HIP, then other accelerators, CPU last; GPUs by free memory.
    static bool auto_less(DeviceBackend* a, DeviceBackend* b) {
        auto rank = [](DeviceKind k) {
            switch (k) {
            case DeviceKind::Cuda: return 0;
            case DeviceKind::Hip: return 1;
            case DeviceKind::Metal: return 2;
            case DeviceKind::Sycl: return 2;
            case DeviceKind::Cpu: return 4;
            default: return 3;
            }
        };
        const int ra = rank(a->caps().kind), rb = rank(b->caps().kind);
        if (ra != rb) return ra < rb;
        if (ra == 4) return a->caps().ordinal < b->caps().ordinal;
        const uint64_t fa = a->free_bytes(), fb = b->free_bytes();
        if (fa != fb) return fa > fb;
        return a->caps().ordinal < b->caps().ordinal;
    }

    /// No order given: the automatic rule (6.3): CUDA by free memory desc, then HIP, then CPU last.
    std::vector<DeviceBackend*> enumerate_auto() {
        std::vector<DeviceBackend*> out;
        for (auto& d : owned_) out.push_back(d.get());
        std::stable_sort(out.begin(), out.end(), [](DeviceBackend* a, DeviceBackend* b) { return auto_less(a, b); });
        return out;
    }

    /// Explicit order is the only structural input.  Empty order -> automatic.  Missing device -> false + err.
    bool enumerate(const DeviceOrder& order, std::vector<DeviceBackend*>& out, std::string& err) {
        out.clear();
        err.clear();
        if (order.empty()) { out = enumerate_auto(); return true; }
        for (const DeviceRef& r : order) {
            DeviceBackend* d = find(r.kind, r.ordinal);
            if (!d) {
                err = "no " + device_ref_text(r) + " is available";
                return false;
            }
            out.push_back(d);
        }
        return true;
    }

    DeviceBackend* find(DeviceKind kind, int ordinal) const {
        for (const auto& d : owned_)
            if (d->caps().kind == kind && d->caps().ordinal == ordinal) return d.get();
        return nullptr;
    }

    const std::vector<std::unique_ptr<DeviceBackend>>& devices() const { return owned_; }

private:
    std::vector<std::unique_ptr<DeviceBackend>> owned_;
};

// ------------------------------------------------------------------------------------------------ scheduler

struct WindowJobs {
    const float* x = nullptr;
    const int32_t* ids = nullptr;
    int64_t n_tok = 0;
    int64_t k = 0;
    float* out = nullptr;
    int64_t hidden = 0;
    std::vector<ExpertTask> tasks;   ///< all (layer, expert) pairs of one decode window
};

enum class WaitMode {
    AfterEach,        ///< layered: submit a device, wait for it, then submit the next
    AllAtEnd,         ///< parallel: submit every device, then wait for all
    PriorityThenRest  ///< hybrid: submit all, wait for the first device, then wait for the rest
};

struct DevicePlan {
    int device = -1;                 ///< index into the device pool
    std::vector<ExpertTask> tasks;   ///< tasks this device owns, in router order
};

struct SchedulePlan {
    std::vector<DevicePlan> steps;   ///< submission order
    WaitMode wait_mode = WaitMode::AfterEach;
    const char* policy = "";
};

class SchedulerPolicy {
public:
    virtual ~SchedulerPolicy() = default;
    virtual SchedulePlan plan_window(const WindowJobs& jobs, const PlacementTable& table,
                                     const std::vector<DeviceBackend*>& pool) = 0;
    virtual const char* name() const = 0;
};

namespace detail {

/// Maps every task to its owning device (table owner); unowned tasks fall back to the last CPU device, else
/// the last device.  Devices with no task get no step.
inline void assign_tasks(const WindowJobs& jobs, const PlacementTable& table,
                         const std::vector<DeviceBackend*>& pool,
                         std::vector<DevicePlan>& by_device) {
    by_device.assign(pool.size(), DevicePlan{});
    for (size_t i = 0; i < pool.size(); ++i) by_device[i].device = (int) i;
    int fallback = -1;
    for (size_t i = pool.size(); i-- > 0;)
        if (pool[i] && pool[i]->caps().kind == DeviceKind::Cpu) { fallback = (int) i; break; }
    if (fallback < 0 && !pool.empty()) fallback = (int) pool.size() - 1;
    for (const ExpertTask& t : jobs.tasks) {
        // Dense models have no routed experts: the per-layer owner decides.  Expert models use the
        // (layer, expert) owner.  Unowned (file/SSD fallback) tasks go to the CPU tail device.
        int d = table.n_experts > 0 ? table.owner(t.layer, t.expert) : table.layer_owner_of(t.layer);
        if (d < 0 || (size_t) d >= pool.size()) d = fallback;
        if (d >= 0) by_device[(size_t) d].tasks.push_back(t);
    }
}

inline std::vector<DevicePlan> non_empty(const std::vector<DevicePlan>& by_device) {
    std::vector<DevicePlan> out;
    for (const DevicePlan& p : by_device)
        if (!p.tasks.empty()) out.push_back(p);
    return out;
}

}  // namespace detail

/// Layered (default): in device priority order, one device computes, then the next starts.
class LayeredPolicy final : public SchedulerPolicy {
public:
    SchedulePlan plan_window(const WindowJobs& jobs, const PlacementTable& table,
                             const std::vector<DeviceBackend*>& pool) override {
        std::vector<DevicePlan> by_device;
        detail::assign_tasks(jobs, table, pool, by_device);
        SchedulePlan p;
        p.steps = detail::non_empty(by_device);
        p.wait_mode = WaitMode::AfterEach;
        p.policy = name();
        return p;
    }
    const char* name() const override { return "layered"; }
};

/// Parallel: all devices are submitted before any wait.
class ParallelPolicy final : public SchedulerPolicy {
public:
    SchedulePlan plan_window(const WindowJobs& jobs, const PlacementTable& table,
                             const std::vector<DeviceBackend*>& pool) override {
        std::vector<DevicePlan> by_device;
        detail::assign_tasks(jobs, table, pool, by_device);
        SchedulePlan p;
        p.steps = detail::non_empty(by_device);
        p.wait_mode = WaitMode::AllAtEnd;
        p.policy = name();
        return p;
    }
    const char* name() const override { return "parallel"; }
};

/// Hybrid: the priority device is submitted and awaited first, the rest run in parallel behind it.
class HybridPolicy final : public SchedulerPolicy {
public:
    SchedulePlan plan_window(const WindowJobs& jobs, const PlacementTable& table,
                             const std::vector<DeviceBackend*>& pool) override {
        std::vector<DevicePlan> by_device;
        detail::assign_tasks(jobs, table, pool, by_device);
        std::vector<DevicePlan> steps = detail::non_empty(by_device);
        if (steps.size() > 1) {
            // first non-empty step is the priority device (lowest pool index already)
        }
        SchedulePlan p;
        p.steps = std::move(steps);
        p.wait_mode = WaitMode::PriorityThenRest;
        p.policy = name();
        return p;
    }
    const char* name() const override { return "hybrid"; }
};

inline std::unique_ptr<SchedulerPolicy> make_scheduler_policy(const std::string& name) {
    if (name == "parallel") return std::make_unique<ParallelPolicy>();
    if (name == "hybrid") return std::make_unique<HybridPolicy>();
    return std::make_unique<LayeredPolicy>();
}

// ------------------------------------------------------------------------------------------------ device pool

class DevicePool {
public:
    DevicePool(std::vector<DeviceBackend*> devices, std::unique_ptr<SchedulerPolicy> policy)
        : devices_(std::move(devices)), policy_(policy ? std::move(policy) : std::make_unique<LayeredPolicy>()) {}

    void set_policy(std::unique_ptr<SchedulerPolicy> policy) {
        policy_ = policy ? std::move(policy) : std::make_unique<LayeredPolicy>();
    }
    const SchedulerPolicy& policy() const { return *policy_; }
    const std::vector<DeviceBackend*>& devices() const { return devices_; }

    SchedulePlan plan_window(const WindowJobs& jobs, const PlacementTable& table) {
        return policy_->plan_window(jobs, table, devices_);
    }

    struct DispatchResult {
        size_t submitted = 0;
        size_t succeeded = 0;
        std::vector<std::string> errors;
    };

    /// Executes a decode window according to the current policy.  Each device gets its own ExpertJob whose
    /// `tasks` are the pairs it owns; the shared `out` keeps the router-order layout.
    DispatchResult dispatch_window(const WindowJobs& jobs, const PlacementTable& table) {
        DispatchResult r;
        const SchedulePlan plan = plan_window(jobs, table);
        auto call = [&](size_t step_index) {
            const DevicePlan& step = plan.steps[step_index];
            if (step.device < 0 || (size_t) step.device >= devices_.size() || !devices_[(size_t) step.device]) return;
            DeviceBackend* dev = devices_[(size_t) step.device];
            ExpertJob job;
            job.x = jobs.x;
            job.ids = jobs.ids;
            job.n_tok = jobs.n_tok;
            job.k = jobs.k;
            job.out = jobs.out;
            job.hidden = jobs.hidden;
            job.tasks = step.tasks;
            std::string err;
            ++r.submitted;
            if (dev->compute_experts(job, err))
                ++r.succeeded;
            else
                r.errors.push_back(std::string(dev->caps().name.empty() ? device_kind_name(dev->caps().kind) : dev->caps().name) +
                                   ": " + err);
        };
        auto sync_step = [&](size_t step_index) {
            const DevicePlan& step = plan.steps[step_index];
            if (step.device < 0 || (size_t) step.device >= devices_.size() || !devices_[(size_t) step.device]) return;
            devices_[(size_t) step.device]->sync();
        };
        if (plan.steps.empty()) return r;
        if (plan.wait_mode == WaitMode::AfterEach) {
            for (size_t i = 0; i < plan.steps.size(); ++i) {
                call(i);
                sync_step(i);
            }
        } else if (plan.wait_mode == WaitMode::AllAtEnd) {
            for (size_t i = 0; i < plan.steps.size(); ++i) call(i);
            for (size_t i = 0; i < plan.steps.size(); ++i) sync_step(i);
        } else {   // PriorityThenRest
            call(0);
            sync_step(0);
            for (size_t i = 1; i < plan.steps.size(); ++i) call(i);
            for (size_t i = 1; i < plan.steps.size(); ++i) sync_step(i);
        }
        return r;
    }

    /// PLE row gather on table.ple_owner.  A device without the capability returns false.
    bool gather_ple(const PlacementTable& table, const PleJob& job, std::string& err) {
        err.clear();
        const int d = table.ple_owner;
        if (d < 0 || (size_t) d >= devices_.size() || !devices_[(size_t) d]) {
            err = "the placement table has no PLE owner";
            return false;
        }
        return devices_[(size_t) d]->gather_ple_rows(job, err);
    }

    /// Start-up warm-up: each device warms its own blocks from the placement table (independent of policy).
    void warm_all(const PlacementTable& table) {
        for (size_t i = 0; i < devices_.size(); ++i) {
            if (!devices_[i]) continue;
            static const std::vector<DeviceBlock> kEmpty;
            const std::vector<DeviceBlock>& blocks = i < table.warm_plan.size() ? table.warm_plan[i] : kEmpty;
            devices_[i]->warm(blocks);
        }
    }

private:
    std::vector<DeviceBackend*> devices_;
    std::unique_ptr<SchedulerPolicy> policy_;
};

}  // namespace strata::core
