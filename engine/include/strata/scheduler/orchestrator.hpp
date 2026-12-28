// include/strata/scheduler/orchestrator.hpp - 模型无关的通用轮次/批次执行编排。
//
// 编排层只依赖统一的 ModuleInterface、compute::RoundPlan/TickPlan 与 TensorPort，
// 不认识任何具体模型架构（GDN/QSA/HC/MoE 等由各模型模块内部实现），
// 也不含设备架构分支（设备差异由 ACE 运行时对上层屏蔽）。
#pragma once

#include "strata/compute/plan.hpp"
#include "strata/module/module.hpp"

#include <cstdint>

namespace strata::scheduler {

/// 传给根模型模块 ComputeCall::exec 的通用轮次上下文的识别标记。
inline constexpr std::uint32_t kRoundExecContextMagic = 0x53545243u;  // "STRC"

/// 传给根模型模块 ComputeCall::exec 的通用轮次上下文。
/// 模型模块若需要按轮次切分/层范围执行，只读取这里的数据，不依赖特定模型常量。
struct RoundExecContext {
    std::uint32_t magic = kRoundExecContextMagic;
    compute::RoundKind kind = compute::RoundKind::Decode;
    compute::DeviceId device = 0;
    std::int64_t pos0 = 0;
    std::int64_t rows = 0;
    std::int64_t layer_lo = 0;
    std::int64_t layer_hi = 0;
    const compute::RowSpan* spans = nullptr;
    std::uint32_t span_count = 0;
};

/// 按标准 op 名解析轮次类型对应的根模型 op（prefill/decode/verify/draft）。
module::OpId round_op(const module::ModuleInterface& model, compute::RoundKind kind) noexcept;

/// 按通用轮次上下文驱动一次根模型调用。
/// tokens/positions 为输入端口，logits/tokens_out 为输出端口；调用方按模型 op 契约准备缓冲区。
module::Status execute_round(const module::ModuleInterface& model, module::Instance instance,
                             const compute::RoundPlan& round,
                             const module::TensorPort& tokens, const module::TensorPort& positions,
                             module::TensorPort& output,
                             void* stream = nullptr, const void* policy = nullptr) noexcept;

/// 批次 tick 的通用分派回调：由调用方为每轮绑定实际 device buffer，再调用 execute_round。
/// 返回 module::Status。
using TickRoundDispatcher = module::Status (*)(const compute::RoundPlan& round,
                                               module::ComputeCall& call, void* user) noexcept;

/// 面向任意 Category::Model 模块的通用执行编排器。
class ModelOrchestrator {
public:
    ModelOrchestrator(const module::ModuleInterface& model, module::Instance instance,
                      compute::DeviceTopology devices = compute::DeviceTopology::single(0)) noexcept
        : model_(model), instance_(instance), devices_(devices) {}

    const module::ModuleInterface& model() const noexcept { return model_; }
    module::Instance instance() const noexcept { return instance_; }
    const compute::DeviceTopology& devices() const noexcept { return devices_; }
    void set_devices(compute::DeviceTopology devices) noexcept { devices_ = devices; }

    /// 按 cursors + policy + 拓扑生成 tick（纯宿主规划，不触发任何计算）。
    compute::TickPlan plan(const std::vector<compute::RequestCursor>& cursors,
                           const compute::SchedulePolicy& policy) const {
        return compute::plan_tick(cursors, policy, devices_);
    }

    /// 逐个执行 tick 中的轮次，为每轮填充标准 op 与 RoundExecContext，
    /// 由 dispatcher 绑定输入/输出 TensorPort 并执行。任一失败立即返回该状态。
    module::Status execute_tick(const compute::TickPlan& tick,
                                TickRoundDispatcher dispatcher, void* user,
                                void* stream = nullptr, const void* policy = nullptr) const noexcept;

private:
    const module::ModuleInterface& model_;
    module::Instance instance_;
    compute::DeviceTopology devices_;
};

}  // namespace strata::scheduler
