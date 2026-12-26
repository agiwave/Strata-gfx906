// Shared Expert 计算模块（对外唯一入口 strata_module_entry_shared_expert）。
#include "strata/module/module.hpp"
#include "block.hpp"

#include <new>
#include <string>

namespace {

using namespace strata::module;

struct InstanceData {
    CreateArgs create{};
};

const PortDesc kIn[] = {{"x", "activation", 0}};
const PortDesc kOut[] = {{"out", "activation", 0}};
const OpDesc kOps[] = {
    {1, "decode", kIn, 1, kOut, 1, nullptr, 0, kOpStateful | kOpDeviceLocal},
    {2, "gate_prefill", kIn, 1, nullptr, 0, nullptr, 0, kOpDeviceLocal},
    {3, "prefill", kIn, 1, kOut, 1, nullptr, 0, kOpDeviceLocal},
};
const char* const kVariants[] = {"gemm", "quantization"};
const ChildSlotDesc kChildren[] = {
    {"projection", kVariants, 2, Cardinality::Optional, nullptr, 0, 0},
};
const ModuleSchema kSchema{"shared_expert", Category::Block, 1,
                           kOps, 3, kChildren, 1, nullptr, 0, nullptr, 0,
                           kParallelTensor | kParallelExpert | kParallelData};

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
    switch (call.op) {
    case 1: {
        std::string err;
        const auto* a = static_cast<const strata::shared_expert_module::SharedExpertDecodeArgs*>(call.args);
        return strata::shared_expert_module::shared_expert_decode(*a, err) ? kOk : kRuntimeError;
    }
    case 2: {
        const auto* a = static_cast<const strata::shared_expert_module::SharedExpertGateArgs*>(call.args);
        return strata::shared_expert_module::shared_expert_gate_prefill(*a) ? kOk : kRuntimeError;
    }
    case 3: {
        const auto* a = static_cast<const strata::shared_expert_module::SharedExpertArgs*>(call.args);
        return strata::shared_expert_module::shared_expert_prefill(*a) ? kOk : kRuntimeError;
    }
    default:
        return kNotSupported;
    }
}

const ModuleInterface kInterface{describe, create, destroy, compute};

}  // namespace

STRATA_MODULE_ENTRY(shared_expert, kInterface)
