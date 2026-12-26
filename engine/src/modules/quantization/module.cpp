// Quantization 计算内核架构模块（对外唯一入口 strata_module_entry_quantization）。
#include "strata/module/module.hpp"

#include <new>

namespace {

using namespace strata::module;

struct InstanceData {
    CreateArgs create{};
};

const PortDesc kIn[] = {{"src", "data", 0}};
const PortDesc kOut[] = {{"dst", "data", 0}};
const OpDesc kOps[] = {
    {1, "quantize", kIn, 1, kOut, 1, nullptr, 0, kOpCapturable | kOpDeviceLocal},
    {2, "dequantize", kIn, 1, kOut, 1, nullptr, 0, kOpCapturable | kOpDeviceLocal},
};
const ModuleSchema kSchema{"quantization", Category::Kernel, 1,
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

std::uint32_t compute(Instance, const ComputeCall&) noexcept { return kNotSupported; }

const ModuleInterface kInterface{describe, create, destroy, compute};

}  // namespace

STRATA_MODULE_ENTRY(quantization, kInterface)
