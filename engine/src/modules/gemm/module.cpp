// GEMM / 量化投影内核架构模块（对外唯一入口 strata_module_entry_gemm）。
#include "strata/module/module.hpp"

#include <new>

namespace {

using namespace strata::module;

struct InstanceData {
    CreateArgs create{};
};

const PortDesc kA[] = {{"a", "activation", 0}, {"b", "weight", 0}};
const PortDesc kC[] = {{"c", "activation", 0}};
const OpDesc kOps[] = {
    {1, "gemm", kA, 2, kC, 1, nullptr, 0, kOpCapturable | kOpDeviceLocal},
    {2, "gemv", kA, 2, kC, 1, nullptr, 0, kOpCapturable | kOpDeviceLocal},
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

std::uint32_t compute(Instance, const ComputeCall&) noexcept { return kNotSupported; }

const ModuleInterface kInterface{describe, create, destroy, compute};

}  // namespace

STRATA_MODULE_ENTRY(gemm, kInterface)
