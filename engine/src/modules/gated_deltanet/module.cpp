// Gated DeltaNet 计算模块（私有实现；对外唯一入口 strata_module_entry_gated_deltanet）。
#include "strata/module/module.hpp"
#include "block.hpp"

#include <new>
#include <string>

namespace {

using namespace strata::module;

struct InstanceData {
    CreateArgs create{};
    DevicePlacement placement{};
    ShardSpec shard{};
};

const PortDesc kIn[] = {{"mixed", "activation", 0}, {"state", "recurrent_state", 0}};
const PortDesc kOut[] = {{"out", "activation", 0}};
const OpDesc kOps[] = {
    {1, "decode_mixer", kIn, 2, kOut, 1, nullptr, 0, kOpCapturable | kOpStateful | kOpDeviceLocal},
    {2, "prefill_mixer", kIn, 2, kOut, 1, nullptr, 0, kOpMultiStage | kOpStateful | kOpDeviceLocal},
};
const char* const kVariants[] = {"gemm", "quantization"};
const ChildSlotDesc kChildren[] = {
    {"projection", kVariants, 2, Cardinality::Optional, nullptr, 0, 0},
};
const StateDesc kStates[] = {{"recurrent", 0, kParallelShardableState}};
const PolicyFieldDesc kPolicies[] = {
    {"gated_deltanet.decode.fused", "STRATA_GDN_FUSED", 0, "false"},
    {"gated_deltanet.decode.native_bf16", "STRATA_GDN_NATIVE_BF16", 0, "false"},
};
const ModuleSchema kSchema{"gated_deltanet", Category::Block, 1,
                           kOps, 2, kChildren, 1, kStates, 1, kPolicies, 2,
                           kParallelTensor | kParallelSequence | kParallelShardableState};

const ModuleSchema& describe() noexcept { return kSchema; }

CreateResult create(const CreateArgs& args) noexcept {
    CreateResult r{};
    auto* inst = new (std::nothrow) InstanceData();
    if (!inst) {
        r.status = kRuntimeError;
        return r;
    }
    inst->create = args;
    if (args.placement) inst->placement = *args.placement;
    if (args.shard) inst->shard = *args.shard;
    r.instance = reinterpret_cast<Instance>(inst);
    return r;
}

void destroy(Instance h) noexcept { delete reinterpret_cast<InstanceData*>(h); }

std::uint32_t compute(Instance, const ComputeCall& call) noexcept {
    if (!call.args) return kInvalidArgument;
    std::string err;
    switch (call.op) {
    case 1: {
        const auto* a = static_cast<const strata::gated_deltanet::GdnDecodeArgs*>(call.args);
        return strata::gated_deltanet::gdn_decode_mixer(*a, err) ? kOk : kRuntimeError;
    }
    case 2: {
        const auto* a = static_cast<const strata::gated_deltanet::GdnMixerArgs*>(call.args);
        return strata::gated_deltanet::gdn_prefill_mixer(*a) ? kOk : kRuntimeError;
    }
    default:
        return kNotSupported;
    }
}

const ModuleInterface kInterface{describe, create, destroy, compute};

}  // namespace

STRATA_MODULE_ENTRY(gated_deltanet, kInterface)
