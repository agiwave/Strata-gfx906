// GEMM / 量化投影内核架构模块（对外唯一入口 strata_module_entry_gemm）。
// 当前 ACE 后端完整移植的稠密投影路径是 native 量化权重（Q4_K/Q5_K/Q6_K/IQ4_XS/Q4_0/Q5_0/Q8_0/Q2_0）
// 的 MMVQ：输入 FP32 激活先量化为 Q8_1（复用调用方提供的 scratch 端口），再执行多列矩阵乘。
#include "strata/module/module.hpp"

#include "strata/kernels/native_mmvq.hpp"

#include <new>

namespace {

using namespace strata::module;

struct InstanceData {
    CreateArgs create{};
};

const PortDesc kIn[] = {
    {"x", "f32", 0},
    {"weights", "gguf_blocks", 0},
    {"scratch", "q8_1_blocks", 1},
};
const PortDesc kOut[] = {{"y", "f32", 0}};
const OpDesc kOps[] = {
    // kind = GGUF 权重类型码；rows = 激活列数 1..8；输入 [x, weights, scratch_q8_1]，输出 [y]
    {1, "gemm", kIn, 3, kOut, 1, nullptr, 0, kOpCapturable | kOpDeviceLocal},
    {2, "gemv", kIn, 3, kOut, 1, nullptr, 0, kOpCapturable | kOpDeviceLocal},
};
const ModuleSchema kSchema{"gemm", Category::Kernel, 1,
                           kOps, 2, nullptr, 0, nullptr, 0, nullptr, 0,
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

std::uint32_t compute(Instance, const ComputeCall& call) noexcept {
    if (!call.args) return kInvalidArgument;
    if (call.op != 1 && call.op != 2) return kNotSupported;
    const auto* a = static_cast<const KernelOpArgs*>(call.args);
    const auto* x = static_cast<const float*>(in_ptr(call, 0));
    const void* weights = in_ptr(call, 1);
    void* scratch = in_ptr(call, 2);
    if (!x || !weights || !scratch || call.outputs == nullptr || call.output_count == 0 ||
        call.outputs[0].data == nullptr)
        return kInvalidArgument;
    if (a->n_in <= 0 || a->n_out <= 0 || a->kind <= 0) return kInvalidArgument;
    const int ncols = call.op == 1 ? (a->rows > 0 ? static_cast<int>(a->rows) : 1) : 1;
    if (ncols <= 0 || ncols > 8) return kInvalidArgument;
    const size_t need = strata::kernels::native_q8_1_bytes(static_cast<int>(a->n_in), ncols);
    if (call.inputs[2].bytes != 0 && call.inputs[2].bytes < need) return kInvalidArgument;
    auto* y = static_cast<float*>(call.outputs[0].data);
    // 内核层对不支持的形状/类型抛异常；compute 是 noexcept 契约，必须转成错误码而不是穿透崩溃。
    try {
        strata::kernels::native_quantize_q8_1(x, scratch, static_cast<int>(a->n_in), ncols, call.stream);
        strata::kernels::native_mmvq(a->kind, weights, scratch, y, static_cast<int>(a->n_in),
                                     static_cast<int>(a->n_out), ncols, call.stream);
    } catch (...) {
        return kRuntimeError;
    }
    return kOk;
}

const ModuleInterface kInterface{describe, create, destroy, compute};

}  // namespace

STRATA_MODULE_ENTRY(gemm, kInterface)
