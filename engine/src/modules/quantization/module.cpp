// Quantization 计算内核架构模块（对外唯一入口 strata_module_entry_quantization）。
// 当前 ACE 后端完整移植的量化路径为 Q8_1 激活量化（native_mmvq 的激活契约）。
// 其余遗留 Q8_0/Q8_K/S2 启动封装尚无 ACE_KERNEL 实现，暂不暴露为空描述符调用。
#include "strata/module/module.hpp"

#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <new>

namespace {

using namespace strata::module;

struct InstanceData {
    CreateArgs create{};
};

const PortDesc kQIn[] = {{"x", "f32", 0}};
const PortDesc kQOut[] = {{"y", "q8_1_blocks", 0}};
const OpDesc kOps[] = {
    // kind 0: native_quantize_q8_1（[ncols, n_in] 连续列）；kind 1: quantize_q8_1_rows（按行展平）
    {1, "quantize", kQIn, 1, kQOut, 1, nullptr, 0, kOpCapturable | kOpDeviceLocal},
};
const ModuleSchema kSchema{"quantization", Category::Kernel, 1,
                           kOps, 1, nullptr, 0, nullptr, 0, nullptr, 0,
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

std::uint32_t compute(Instance, const ComputeCall& call) noexcept {
    if (!call.args) return kInvalidArgument;
    if (call.op != 1) return kNotSupported;
    const auto* a = static_cast<const KernelOpArgs*>(call.args);
    if (call.inputs == nullptr || call.input_count == 0 || call.inputs[0].data == nullptr)
        return kInvalidArgument;
    if (call.outputs == nullptr || call.output_count == 0 || call.outputs[0].data == nullptr)
        return kInvalidArgument;
    const auto* x = static_cast<const float*>(call.inputs[0].data);
    void* y = call.outputs[0].data;
    switch (call.op) {
    case 1: {
        const int64_t n_in = a->n_in > 0 ? a->n_in : a->n;
        const int64_t ncols = a->rows > 0 ? a->rows : 1;
        if (n_in <= 0 || ncols <= 0) return kInvalidArgument;
        if (a->kind == 0) {
            strata::kernels::native_quantize_q8_1(x, y, static_cast<int>(n_in), static_cast<int>(ncols),
                                                  call.stream);
            return kOk;
        }
        if (a->kind == 1) {
            strata::kernels::quantize_q8_1_rows(x, ncols, n_in, y, call.stream);
            return kOk;
        }
        return kInvalidArgument;
    }
    default:
        return kNotSupported;
    }
}

const ModuleInterface kInterface{describe, create, destroy, compute};

}  // namespace

STRATA_MODULE_ENTRY(quantization, kInterface)
