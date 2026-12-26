// Elementwise 计算内核架构模块（对外唯一入口 strata_module_entry_elementwise）。
// 只暴露当前 ACE 后端已完整移植的内核路径：BF16 转换、逐行 RMSNorm、门控作用。
// 其余遗留 elementwise 启动封装尚无 ACE_KERNEL 实现，不在模块 schema 中声明，避免调用方落到空描述符。
#include "strata/module/module.hpp"

#include "strata/kernels/native_qsa.hpp"
#include "strata/prefill/kernels.hpp"

#include <new>

namespace {

using namespace strata::module;

struct InstanceData {
    CreateArgs create{};
};

const PortDesc kCastIn[] = {{"x", "f32", 0}};
const PortDesc kNormIn[] = {{"x", "f32", 0}, {"gamma", "f32", 1}};
const PortDesc kGateIn[] = {{"attn", "f32", 0}, {"q_full", "f32", 0}};
const PortDesc kOut[] = {{"y", "data", 0}};
const OpDesc kOps[] = {
    {1, "cast_bf16", kCastIn, 1, kOut, 1, nullptr, 0, kOpCapturable | kOpDeviceLocal},
    {2, "rms_norm", kNormIn, 2, kOut, 1, nullptr, 0, kOpCapturable | kOpDeviceLocal},
    {3, "gate_apply", kGateIn, 2, kOut, 1, nullptr, 0, kOpCapturable | kOpDeviceLocal},
};
const ModuleSchema kSchema{"elementwise", Category::Kernel, 1,
                           kOps, 3, nullptr, 0, nullptr, 0, nullptr, 0,
                           kParallelTensor | kParallelData};

const ModuleSchema& describe() noexcept { return kSchema; }

CreateResult create(const CreateArgs& args) noexcept {
    CreateResult r{};
    auto* inst = new (std::nothrow) InstanceData();
    if (!inst) {
        r.status = kRuntimeError;
        return r;
    }
    inst->create = args;
    r.instance = reinterpret_cast<Instance>(inst);
    return r;
}

void destroy(Instance h) noexcept { delete reinterpret_cast<InstanceData*>(h); }

inline void* in_ptr(const ComputeCall& call, std::uint16_t index) {
    if (call.inputs == nullptr || index >= call.input_count) return nullptr;
    return call.inputs[index].data;
}

inline void* out_ptr(const ComputeCall& call, std::uint16_t index) {
    if (call.outputs == nullptr || index >= call.output_count) return nullptr;
    return call.outputs[index].data;
}

std::uint32_t compute(Instance, const ComputeCall& call) noexcept {
    if (!call.args) return kInvalidArgument;
    const auto* a = static_cast<const KernelOpArgs*>(call.args);
    void* stream = call.stream;
    switch (call.op) {
    case 1: {  // f32 -> bf16
        const auto* x = static_cast<const float*>(in_ptr(call, 0));
        auto* y = static_cast<uint16_t*>(out_ptr(call, 0));
        if (!x || !y || a->n < 0) return kInvalidArgument;
        strata::prefill::to_bf16(x, y, a->n, stream);
        return kOk;
    }
    case 2: {  // native_qsa_rms_norm_weighted: [rows, cols] 行独立归一化并乘 gamma[cols]
        const auto* x = static_cast<const float*>(in_ptr(call, 0));
        const auto* gamma = static_cast<const float*>(in_ptr(call, 1));
        auto* y = static_cast<float*>(out_ptr(call, 0));
        if (!x || !gamma || !y || a->rows <= 0 || a->cols <= 0) return kInvalidArgument;
        try {
            strata::kernels::native_qsa_rms_norm_weighted(x, gamma, y, static_cast<int>(a->cols),
                                                          static_cast<int>(a->rows), a->eps, stream);
        } catch (...) {
            return kRuntimeError;
        }
        return kOk;
    }
    case 3: {  // native_qsa_gate_apply: output = attn * sigmoid(gate)
        const auto* attn = static_cast<const float*>(in_ptr(call, 0));
        const auto* q_full = static_cast<const float*>(in_ptr(call, 1));
        auto* y = static_cast<float*>(out_ptr(call, 0));
        if (!attn || !q_full || !y || a->rows <= 0 || a->cols <= 0) return kInvalidArgument;
        try {
            strata::kernels::native_qsa_gate_apply(attn, q_full, y, static_cast<int>(a->rows),
                                                   static_cast<int>(a->cols), stream);
        } catch (...) {
            return kRuntimeError;
        }
        return kOk;
    }
    default:
        return kNotSupported;
    }
}

const ModuleInterface kInterface{describe, create, destroy, compute};

}  // namespace

STRATA_MODULE_ENTRY(elementwise, kInterface)
