// Sampler 计算功能模块（对外唯一入口 strata_module_entry_sampler）。
// 通过统一 KernelOpArgs 桥接采样与投机验证采样内核。
#include "strata/module/module.hpp"

#include "strata/kernels/sampler.hpp"

#include <new>

namespace {

using namespace strata::module;

struct InstanceData {
    CreateArgs create{};
};

const PortDesc kSampleIn[] = {{"logits", "f32", 0}, {"history", "i32", 1}};
const PortDesc kSpecIn[] = {
    {"logits", "f32", 0},
    {"history", "i32", 1},
    {"draft_tokens", "i32", 1},
    {"draft_probs", "i32", 1},
};
const PortDesc kOut[] = {{"tokens", "i32", 0}};
const OpDesc kOps[] = {
    {1, "sample", kSampleIn, 2, kOut, 1, nullptr, 0, kOpCapturable | kOpDeviceLocal},
    // kind: 0=sample_tokens_spec（草稿拒绝重采样验证）, 1=sample_tokens_proposal（显式门控验证）
    {2, "verify_sample", kSpecIn, 4, kOut, 1, nullptr, 0, kOpStateful | kOpDeviceLocal},
};
const ModuleSchema kSchema{"sampler", Category::Compute, 1,
                           kOps, 2, nullptr, 0, nullptr, 0, nullptr, 0,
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

inline void* in_ptr(const ComputeCall& call, std::uint16_t index) {
    if (call.inputs == nullptr || index >= call.input_count) return nullptr;
    return call.inputs[index].data;
}

strata::kernels::SamplerParams make_params(const KernelOpArgs& a) {
    strata::kernels::SamplerParams p;
    p.top_k = a.top_k;
    p.top_p = a.top_p;
    p.min_p = a.min_p;
    p.temperature = a.temperature;
    p.min_keep = a.min_keep;
    p.penalty_last_n = a.penalty_last_n;
    p.penalty_repeat = a.penalty_repeat;
    p.penalty_freq = a.penalty_freq;
    p.penalty_present = a.penalty_present;
    p.seed = a.seed;
    p.counter = a.counter;
    p.greedy = a.greedy != 0;
    p.logit_bias = a.logit_bias;
    p.gumbel = a.gumbel != 0;
    return p;
}

std::uint32_t compute(Instance, const ComputeCall& call) noexcept {
    if (!call.args) return kInvalidArgument;
    if (call.op != 1 && call.op != 2) return kNotSupported;
    const auto* a = static_cast<const KernelOpArgs*>(call.args);
    const auto* logits = static_cast<const float*>(in_ptr(call, 0));
    if (!logits || call.outputs == nullptr || call.output_count == 0 || call.outputs[0].data == nullptr)
        return kInvalidArgument;
    const int n_tokens = static_cast<int>(a->rows > 0 ? a->rows : a->n);
    const int n_vocab = static_cast<int>(a->n_out);
    if (n_tokens <= 0 || n_vocab <= 0) return kInvalidArgument;
    auto* out = static_cast<int*>(call.outputs[0].data);
    const auto* history = static_cast<const int*>(in_ptr(call, 1));
    strata::kernels::SamplerParams p = make_params(*a);

    switch (call.op) {
    case 1:
        strata::kernels::sample_tokens(logits, n_tokens, n_vocab, history, a->history_len, p, out, call.stream);
        return kOk;
    case 2: {
        const auto* dtok = static_cast<const int32_t*>(in_ptr(call, 2));
        const auto* qbuf = static_cast<const int32_t*>(in_ptr(call, 3));
        const bool ok = a->kind == 0
            ? strata::kernels::sample_tokens_spec(logits, n_tokens, n_vocab, history, a->history_len, p,
                                                  dtok, qbuf, a->n_q, out, call.stream)
            : strata::kernels::sample_tokens_proposal(logits, n_tokens, n_vocab, history, a->history_len, p,
                                                      dtok, qbuf, a->n_q, out, call.stream);
        return ok ? kOk : kRuntimeError;
    }
    default:
        return kNotSupported;
    }
}

const ModuleInterface kInterface{describe, create, destroy, compute};

}  // namespace

STRATA_MODULE_ENTRY(sampler, kInterface)
