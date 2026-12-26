// Sparse Attention 计算模块（当前 QSA 实现；对外唯一入口 strata_module_entry_sparse_attention）。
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

const PortDesc kIn[] = {{"mixed", "activation", 0}, {"state", "paged_kv", 0}};
const PortDesc kOut[] = {{"out", "activation", 0}};
const OpDesc kOps[] = {
    {1, "decode_mixer", kIn, 2, kOut, 1, nullptr, 0, kOpCapturable | kOpStateful | kOpDeviceLocal},
    {2, "prefill_mixer", kIn, 2, kOut, 1, nullptr, 0, kOpMultiStage | kOpStateful | kOpCollective},
};
const char* const kVariants[] = {"gemm", "quantization"};
const ChildSlotDesc kChildren[] = {
    {"projection", kVariants, 2, Cardinality::Optional, nullptr, 0, 0},
};
const StateDesc kStates[] = {{"kv_cache", 1, kParallelShardableState}, {"indexer", 1, kParallelShardableState}};
const PolicyFieldDesc kPolicies[] = {
    {"sparse_attention.selector.cluster", "STRATA_QSA_SELECTOR_CLUSTER", 0, "false"},
    {"sparse_attention.decode.fast_select", "STRATA_QSA_FAST_SELECT", 0, "false"},
};
const ModuleSchema kSchema{"sparse_attention", Category::Block, 1,
                           kOps, 2, kChildren, 1, kStates, 2, kPolicies, 2,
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
        const auto* a = static_cast<const strata::sparse_attention::QsaDecodeArgs*>(call.args);
        return strata::sparse_attention::qsa_decode_mixer(*a, err) ? kOk : kRuntimeError;
    }
    case 2: {
        const auto* a = static_cast<const strata::sparse_attention::QsaMixerArgs*>(call.args);
        return strata::sparse_attention::qsa_prefill_mixer(*a) ? kOk : kRuntimeError;
    }
    default:
        return kNotSupported;
    }
}

const ModuleInterface kInterface{describe, create, destroy, compute};

}  // namespace

STRATA_MODULE_ENTRY(sparse_attention, kInterface)
