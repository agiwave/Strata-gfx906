// Speculative Decoding 计算功能模块（DFlash2/MTP 为内部实现变体；对外唯一入口 strata_module_entry_speculative_decoding）。
// 贪心采样下 verify 使用逐行 argmax 等价快速路径；非贪心 verify（kind 0）与 proposal 门控
// measure（kind 1）走 ACE spec_verify_merge 内核（支持点质量草稿、q/mu 列表、NULL tail 与错误包契约）。
// draft 贪心走逐行 argmax；非贪心走 ACE coupled draft 采样（与验证共享 Philox counter / 惩罚窗口）。
#include "strata/module/module.hpp"

#include "strata/kernels/sampler.hpp"

#include <new>

namespace {

using namespace strata::module;

struct InstanceData {
    CreateArgs create{};
};

const PortDesc kDraftIn[] = {
    {"logits", "f32", 0},
    {"history", "i32", 1},
};
const PortDesc kVerifyIn[] = {
    {"logits", "f32", 0},
    {"history", "i32", 1},
    {"draft_tokens", "i32", 1},
    {"draft_probs", "i32", 1},
};
const PortDesc kVerifyOut[] = {{"tokens", "i32", 0}};
const OpDesc kOps[] = {
    // 贪心草稿：逐行 argmax 快速路径；非贪心：耦合草稿采样。
    {1, "draft", kDraftIn, 2, kVerifyOut, 1, nullptr, 0, kOpStateful | kOpDeviceLocal},
    // kind: 0=sample_tokens_spec, 1=sample_tokens_proposal
    {2, "verify", kVerifyIn, 4, kVerifyOut, 1, nullptr, 0, kOpStateful | kOpDeviceLocal},
};
const StateDesc kStates[] = {{"draft_state", 1, kParallelShardableState}};
const PolicyFieldDesc kPolicies[] = {
    {"speculative_decoding.draft.kind", "STRATA_DRAFT", 0, "auto"},
};
const ModuleSchema kSchema{"speculative_decoding", Category::Compute, 1,
                           kOps, 2, nullptr, 0, kStates, 1, kPolicies, 1,
                           kParallelData | kParallelTensor | kParallelShardableState};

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
    switch (call.op) {
    case 1: {
        const auto* a = static_cast<const KernelOpArgs*>(call.args);
        const auto* logits = static_cast<const float*>(in_ptr(call, 0));
        const auto* history = static_cast<const int*>(in_ptr(call, 1));
        if (!logits || call.outputs == nullptr || call.output_count == 0 ||
            call.outputs[0].data == nullptr)
            return kInvalidArgument;
        const int n_tokens = static_cast<int>(a->rows > 0 ? a->rows : a->n);
        const int n_vocab = static_cast<int>(a->n_out);
        if (n_tokens <= 0 || n_vocab <= 0) return kInvalidArgument;
        const strata::kernels::SamplerParams p = make_params(*a);
        if (p.penalty_last_n > 0 && (history == nullptr || a->history_len <= 0))
            return kInvalidArgument;
        auto* out = static_cast<int*>(call.outputs[0].data);
        if (p.greedy || strata::kernels::sampler_temperature_greedy(p.temperature)) {
            strata::kernels::sample_tokens(logits, n_tokens, n_vocab, history, a->history_len, p,
                                          out, call.stream);
            return kOk;
        }
        return strata::kernels::coupled_draft_sample_host(logits, n_tokens, n_vocab, history, a->history_len,
                                                          p, out, call.stream) ? kOk : kRuntimeError;
    }
    case 2: {
        if (!call.args) return kInvalidArgument;
        const auto* a = static_cast<const KernelOpArgs*>(call.args);
        const auto* logits = static_cast<const float*>(in_ptr(call, 0));
        const auto* history = static_cast<const int*>(in_ptr(call, 1));
        const auto* dtok = static_cast<const int32_t*>(in_ptr(call, 2));
        const auto* qbuf = static_cast<const int32_t*>(in_ptr(call, 3));
        if (!logits || call.outputs == nullptr || call.output_count == 0 ||
            call.outputs[0].data == nullptr)
            return kInvalidArgument;
        auto* out = static_cast<int*>(call.outputs[0].data);
        const int n_tokens = static_cast<int>(a->rows > 0 ? a->rows : a->n);
        const int n_vocab = static_cast<int>(a->n_out);
        if (n_tokens <= 0 || n_vocab <= 0) return kInvalidArgument;
        const strata::kernels::SamplerParams p = make_params(*a);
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

STRATA_MODULE_ENTRY(speculative_decoding, kInterface)
