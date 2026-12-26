// Hyper-Connections（多流残差）计算模块（对外唯一入口 strata_module_entry_hyper_connection）。
#include "strata/module/module.hpp"
#include "block.hpp"

#include <new>
#include <string>

namespace {

using namespace strata::module;

struct InstanceData {
    CreateArgs create{};
};

const PortDesc kIn[] = {{"streams", "residual_streams", 0}};
const PortDesc kOut[] = {{"mixed", "activation", 0}};
const OpDesc kOps[] = {
    {1, "decode_read", kIn, 1, kOut, 1, nullptr, 0, kOpCapturable | kOpStateful | kOpDeviceLocal},
    {2, "decode_write", kOut, 1, kIn, 1, nullptr, 0, kOpCapturable | kOpStateful | kOpDeviceLocal},
    {3, "prefill_read", kIn, 1, kOut, 1, nullptr, 0, kOpMultiStage | kOpStateful | kOpDeviceLocal},
};
const ModuleSchema kSchema{"hyper_connection", Category::Block, 1,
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

std::uint32_t compute(Instance, const ComputeCall& call) noexcept {
    if (!call.args) return kInvalidArgument;
    switch (call.op) {
    case 1: {
        std::string err;
        const auto* a = static_cast<const strata::hyper_connection::HcDecodeReadArgs*>(call.args);
        return strata::hyper_connection::hc_decode_read(*a, err) ? kOk : kRuntimeError;
    }
    case 2: {
        std::string err;
        const auto* a = static_cast<const strata::hyper_connection::HcDecodeWriteArgs*>(call.args);
        return strata::hyper_connection::hc_decode_write(*a, err) ? kOk : kRuntimeError;
    }
    case 3: {
        const auto* a = static_cast<const strata::hyper_connection::HcReadArgs*>(call.args);
        return strata::hyper_connection::hc_prefill_read(*a) ? kOk : kRuntimeError;
    }
    default:
        return kNotSupported;
    }
}

const ModuleInterface kInterface{describe, create, destroy, compute};

}  // namespace

STRATA_MODULE_ENTRY(hyper_connection, kInterface)
