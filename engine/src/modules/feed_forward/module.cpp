// Dense Feed-Forward Network 计算模块（对外唯一入口 strata_module_entry_feed_forward）。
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
    {1, "dense_prefill", kIn, 1, kOut, 1, nullptr, 0, kOpDeviceLocal},
    {2, "dense_decode", kIn, 1, kOut, 1, nullptr, 0, kOpDeviceLocal},
};
const char* const kVariants[] = {"gemm", "quantization"};
const ChildSlotDesc kChildren[] = {
    {"projection", kVariants, 2, Cardinality::Optional, nullptr, 0, 0},
};
const ModuleSchema kSchema{"feed_forward", Category::Block, 1,
                           kOps, 2, kChildren, 1, nullptr, 0, nullptr, 0,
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
    // compute 为 noexcept 契约：内核层异常（native_mmvq 对不支持的形状/类型抛 invalid_argument）
    // 必须转为错误码返回，不得穿透 terminate。
    try {
        switch (call.op) {
        case 1: {  // dense_prefill
            const auto* a = static_cast<const strata::feed_forward_module::DenseFfnArgs*>(call.args);
            return strata::feed_forward_module::dense_ffn_prefill(*a) ? kOk : kRuntimeError;
        }
        case 2: {  // dense_decode
            const auto* a = static_cast<const strata::feed_forward_module::DenseFfnDecodeArgs*>(call.args);
            std::string err;
            return strata::feed_forward_module::dense_ffn_decode(*a, err) ? kOk : kRuntimeError;
        }
        default:
            return kNotSupported;
        }
    } catch (...) {
        return kRuntimeError;
    }
}

const ModuleInterface kInterface{describe, create, destroy, compute};

}  // namespace

STRATA_MODULE_ENTRY(feed_forward, kInterface)
