// Speculative Decoding 计算功能模块（DFlash2/MTP 为内部实现变体；对外唯一入口 strata_module_entry_speculative_decoding）。
#include "strata/module/module.hpp"

#include <new>

namespace {

using namespace strata::module;

struct InstanceData {
    CreateArgs create{};
};

const PortDesc kIn[] = {{"tokens", "token_ids", 0}, {"logits", "logits", 0}};
const PortDesc kOut[] = {{"draft_tokens", "token_ids", 0}};
const OpDesc kOps[] = {
    {1, "draft", kIn, 2, kOut, 1, nullptr, 0, kOpStateful | kOpDeviceLocal},
    {2, "verify", kIn, 2, kOut, 1, nullptr, 0, kOpStateful | kOpDeviceLocal},
};
const StateDesc kStates[] = {{"draft_state", 1, 0}};
const PolicyFieldDesc kPolicies[] = {
    {"speculative_decoding.draft.kind", "STRATA_DRAFT", 0, "auto"},
};
const ModuleSchema kSchema{"speculative_decoding", Category::Compute, 1,
                           kOps, 2, nullptr, 0, kStates, 1, kPolicies, 1,
                           kParallelData | kParallelTensor};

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

STRATA_MODULE_ENTRY(speculative_decoding, kInterface)
