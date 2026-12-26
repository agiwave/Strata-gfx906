// Mixture-of-Experts 计算模块（对外唯一入口 strata_module_entry_mixture_of_experts）。
#include "strata/module/module.hpp"
#include "block.hpp"
#include "experts.hpp"

#include <new>
#include <string>

namespace {

using namespace strata::module;

struct InstanceData {
    CreateArgs create{};
    DevicePlacement placement{};
    ShardSpec shard{};
};

const PortDesc kIn[] = {{"x", "activation", 0}};
const PortDesc kOut[] = {{"out", "activation", 0}};
const OpDesc kOps[] = {
    {1, "route_decode", kIn, 1, nullptr, 0, nullptr, 0, kOpStateful | kOpDeviceLocal},
    {2, "combine_decode", kIn, 1, kOut, 1, nullptr, 0, kOpDeviceLocal},
    {3, "router_prefill", kIn, 1, nullptr, 0, nullptr, 0, kOpMultiStage | kOpDeviceLocal},
    {4, "combine_batch", kIn, 1, kOut, 1, nullptr, 0, kOpDeviceLocal},
    {5, "shared_init_batch", kIn, 1, kOut, 1, nullptr, 0, kOpDeviceLocal},
    {6, "experts_batch", kIn, 1, kOut, 1, nullptr, 0, kOpMultiStage | kOpCollective | kOpDeviceLocal},
};
const char* const kVariants[] = {"gemm", "quantization", "shared_expert"};
const ChildSlotDesc kChildren[] = {
    {"projection", kVariants, 2, Cardinality::Optional, nullptr, 0, 0},
    {"shared_expert", kVariants + 2, 1, Cardinality::Optional, nullptr, 0, 0},
};
const StateDesc kStates[] = {{"expert_cache", 2, 0}};
const PolicyFieldDesc kPolicies[] = {
    {"mixture_of_experts.decode.publish_kernel", "STRATA_MOE_PUBLISH", 0, "true"},
};
const ModuleSchema kSchema{"mixture_of_experts", Category::Block, 1,
                           kOps, 6, kChildren, 2, kStates, 1, kPolicies, 1,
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
        const auto* a = static_cast<const strata::mixture_of_experts::MoeRouteDecodeArgs*>(call.args);
        return strata::mixture_of_experts::moe_route_decode(*a, err) ? kOk : kRuntimeError;
    }
    case 2: {
        const auto* a = static_cast<const strata::mixture_of_experts::MoeCombineDecodeArgs*>(call.args);
        return strata::mixture_of_experts::moe_combine_decode(*a, err) ? kOk : kRuntimeError;
    }
    case 3: {
        const auto* a = static_cast<const strata::mixture_of_experts::MoeRouterArgs*>(call.args);
        return strata::mixture_of_experts::moe_router_prefill(*a) ? kOk : kRuntimeError;
    }
    case 4: {
        const auto* a = static_cast<const strata::mixture_of_experts::MoeCombineArgs*>(call.args);
        strata::mixture_of_experts::moe_combine_batch(*a);
        return kOk;
    }
    case 5: {
        const auto* a = static_cast<const strata::mixture_of_experts::MoeSharedInitArgs*>(call.args);
        strata::mixture_of_experts::moe_shared_init_batch(*a);
        return kOk;
    }
    case 6: {
        auto* a = const_cast<strata::mixture_of_experts::MoeExpertsBatchArgs*>(
            static_cast<const strata::mixture_of_experts::MoeExpertsBatchArgs*>(call.args));
        return strata::mixture_of_experts::moe_experts_batch(*a) ? kOk : kRuntimeError;
    }
    default:
        return kNotSupported;
    }
}

const ModuleInterface kInterface{describe, create, destroy, compute};

}  // namespace

STRATA_MODULE_ENTRY(mixture_of_experts, kInterface)
