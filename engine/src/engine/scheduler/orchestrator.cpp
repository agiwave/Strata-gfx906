// src/engine/scheduler/orchestrator.cpp - 模型无关的通用轮次执行编排。
#include "strata/scheduler/orchestrator.hpp"

namespace strata::scheduler {

module::OpId round_op(const module::ModuleInterface& model, compute::RoundKind kind) noexcept {
    const char* name = nullptr;
    switch (kind) {
    case compute::RoundKind::Prefill: name = "prefill"; break;
    case compute::RoundKind::Decode: name = "decode"; break;
    case compute::RoundKind::Verify: name = "verify"; break;
    case compute::RoundKind::Draft: name = "draft"; break;
    }
    if (name == nullptr) return 0;
    return module::op_id(model.describe(), name);
}

namespace {

void fill_call(module::ComputeCall& call, const module::ModuleInterface& model,
               const compute::RoundPlan& round, RoundExecContext& ctx,
               void* stream, const void* policy) noexcept {
    call = module::ComputeCall{};
    call.op = round_op(model, round.kind);
    call.stream = stream;
    call.policy = policy;
    ctx = RoundExecContext{};
    ctx.magic = kRoundExecContextMagic;
    ctx.kind = round.kind;
    ctx.device = round.device;
    ctx.pos0 = round.pos0;
    ctx.rows = round.rows;
    ctx.layer_lo = round.layer_lo;
    ctx.layer_hi = round.layer_hi;
    ctx.spans = round.spans.empty() ? nullptr : round.spans.data();
    ctx.span_count = static_cast<std::uint32_t>(round.spans.size());
    call.exec = &ctx;
}

}  // namespace

module::Status execute_round(const module::ModuleInterface& model, module::Instance instance,
                             const compute::RoundPlan& round,
                             const module::TensorPort& tokens, const module::TensorPort& positions,
                             module::TensorPort& output,
                             void* stream, const void* policy) noexcept {
    if (round_op(model, round.kind) == 0) return module::kNotSupported;
    RoundExecContext ctx;
    module::ComputeCall call;
    fill_call(call, model, round, ctx, stream, policy);
    const module::TensorPort inputs[2] = {tokens, positions};
    call.inputs = inputs;
    call.input_count = 2;
    call.outputs = &output;
    call.output_count = 1;
    return static_cast<module::Status>(model.compute(instance, call));
}

module::Status ModelOrchestrator::execute_tick(const compute::TickPlan& tick,
                                               TickRoundDispatcher dispatcher, void* user,
                                               void* stream, const void* policy) const noexcept {
    if (dispatcher == nullptr) return module::kInvalidArgument;
    for (const auto& round : tick.rounds) {
        RoundExecContext ctx;
        module::ComputeCall call;
        fill_call(call, model_, round, ctx, stream, policy);
        if (call.op == 0) return module::kNotSupported;
        const module::Status st = static_cast<module::Status>(dispatcher(round, call, user));
        if (st != module::kOk) return st;
    }
    return module::kOk;
}

}  // namespace strata::scheduler
