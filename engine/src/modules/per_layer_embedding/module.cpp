// Per-Layer Embedding（PLE）计算模块（对外唯一入口 strata_module_entry_per_layer_embedding）。
#include "strata/module/module.hpp"
#include "strata/blocks/ple/block.hpp"

#include <new>
#include <string>

namespace {

using namespace strata::module;

struct InstanceData {
    CreateArgs create{};
};

const PortDesc kIn[] = {{"tokens", "embedding_input", 0}};
const PortDesc kOut[] = {{"residual", "activation", 0}};
const OpDesc kOps[] = {
    {1, "decode_token", kIn, 1, kOut, 1, nullptr, 0, kOpStateful | kOpDeviceLocal},
    {2, "prefill_batch", kIn, 1, kOut, 1, nullptr, 0, kOpStateful | kOpDeviceLocal},
};
const ModuleSchema kSchema{"per_layer_embedding", Category::Block, 1,
                           kOps, 2, nullptr, 0, nullptr, 0, nullptr, 0,
                           kParallelData | kParallelSequence | kParallelShardableState};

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
    if (call.op == 1) {
        bool pending = false;
        std::string err;
        const auto* a = static_cast<const strata::blocks::PleDecodeArgs*>(call.args);
        return strata::blocks::ple_decode_token(*a, pending, err) ? kOk : kRuntimeError;
    }
    return kNotSupported;
}

const ModuleInterface kInterface{describe, create, destroy, compute};

}  // namespace

STRATA_MODULE_ENTRY(per_layer_embedding, kInterface)
