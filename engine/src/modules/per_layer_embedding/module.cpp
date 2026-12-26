// Per-Layer Embedding（PLE）计算模块（对外唯一入口 strata_module_entry_per_layer_embedding）。
#include "strata/module/module.hpp"
#include "block.hpp"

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
        const auto* a = static_cast<const strata::per_layer_embedding::PleDecodeBridgeArgs*>(call.args);
        if (!a->base || !a->pending_ffn) return kInvalidArgument;
        std::string err;
        return strata::per_layer_embedding::ple_decode_token(*a->base, *a->pending_ffn, err) ? kOk : kRuntimeError;
    }
    if (call.op == 2) {
        const auto* a = static_cast<const strata::per_layer_embedding::PlePrefillBatchArgs*>(call.args);
        if (!a->gemm || !a->pw || !a->err) return kInvalidArgument;
        return strata::per_layer_embedding::ple_prefill_batch(*a->gemm, a->region, *a->pw, a->emb_base, a->r_base, a->hist,
                                                 a->rows, a->step, a->low_part, a->n_embd, a->r_stride,
                                                 a->stream, *a->err, a->where)
                   ? kOk
                   : kRuntimeError;
    }
    return kNotSupported;
}

const ModuleInterface kInterface{describe, create, destroy, compute};

}  // namespace

STRATA_MODULE_ENTRY(per_layer_embedding, kInterface)
