// Qwen4 根模型计算模块（对外唯一入口 strata_module_entry_qwen4）。
// 模型私有实现（legacy 引擎主流程）通过私有桥接符号运行；上层程序只通过统一模块接口调用。
#include "model_session.hpp"
#include "strata/module/module.hpp"
#include "strata/platform/runtime.hpp"
#include "strata/scheduler/orchestrator.hpp"

#include <cstdio>
#include <cstring>
#include <new>
#include <string>

extern int strata_program_generate_main(int argc, char** argv);

namespace {

using namespace strata::module;

struct InstanceData {
    CreateArgs create{};
    DevicePlacement placement{};
    ShardSpec shard{};
    bool has_placement = false;
    bool has_shard = false;
    int run_status = 0;
    strata::qwen4::ModelSession session;
};

bool valid_placement(const DevicePlacement& p) noexcept {
    if (p.device_count == 0 || p.device_index >= p.device_count) return false;
    if (p.shard_count == 0 || p.shard_rank >= p.shard_count) return false;
    return true;
}

bool valid_shard(const ShardSpec& s) noexcept {
    if (s.axis == nullptr || s.axis[0] == '\0') return false;
    return s.range_begin < s.range_end;
}

const PortDesc kTokensIn[] = {{"tokens", "token_ids", 0}, {"positions", "positions", 0}};
const PortDesc kLogitsOut[] = {{"logits", "logits", 0}};
const PortDesc kSampleOut[] = {{"tokens", "token_ids", 0}};
const OpDesc kOps[] = {
    {1, "run_cli", nullptr, 0, nullptr, 0, nullptr, 0, kOpExternal},
    {2, "prefill", kTokensIn, 2, kLogitsOut, 1, nullptr, 0, kOpMultiStage | kOpStateful | kOpCollective},
    {3, "decode", kTokensIn, 2, kLogitsOut, 1, nullptr, 0, kOpStateful | kOpCollective},
    {4, "verify", kTokensIn, 2, kSampleOut, 1, nullptr, 0, kOpStateful | kOpCollective},
    {5, "draft", kTokensIn, 2, kSampleOut, 1, nullptr, 0, kOpStateful | kOpCollective},
    {6, "sample", kLogitsOut, 1, kSampleOut, 1, nullptr, 0, kOpStateful},
};
const char* const kBlockLayers[] = {
    "hyper_connection", "gated_deltanet", "sparse_attention",
    "mixture_of_experts", "shared_expert", "per_layer_embedding", "feed_forward",
};
const char* const kMixerVariants[] = {"gated_deltanet", "sparse_attention"};
const char* const kSamplerVariants[] = {"sampler"};
const char* const kDraftVariants[] = {"speculative_decoding"};
const ChildSlotDesc kChildren[] = {
    {"layer_blocks", kBlockLayers, 7, Cardinality::Many, nullptr, 0, 0},
    {"mixer", kMixerVariants, 2, Cardinality::OneOf, nullptr, 0, 0},
    {"sampler", kSamplerVariants, 1, Cardinality::One, nullptr, 0, 0},
    {"draft", kDraftVariants, 1, Cardinality::Optional, nullptr, 0, 0},
};
const StateDesc kStates[] = {
    {"kv_cache", 1, kParallelShardableState},
    {"gdn_recurrent", 0, kParallelShardableState},
    {"ple_history", 3, kParallelSequence | kParallelShardableState},
};
const PolicyFieldDesc kPolicies[] = {
    {"qwen4.draft.kind", "STRATA_DRAFT", 0, "auto"},
    {"qwen4.verify.window", "STRATA_VERIFY_MAX_T", 1, "8"},
};
const ModuleSchema kSchema{"qwen4", Category::Model, 1,
                           kOps, 6, kChildren, 4, kStates, 3, kPolicies, 2,
                           kParallelData | kParallelTensor | kParallelPipeline |
                               kParallelExpert | kParallelShardableState};

const ModuleSchema& describe() noexcept { return kSchema; }

CreateResult create(const CreateArgs& args) noexcept {
    CreateResult r{};
    if (args.host != nullptr && args.host->api_version != kHostServicesApiVersion) {
        r.status = kInvalidArgument;
        std::snprintf(r.error, sizeof r.error, "qwen4: unsupported host services api_version");
        return r;
    }
    if (args.placement != nullptr && !valid_placement(*args.placement)) {
        r.status = kInvalidArgument;
        std::snprintf(r.error, sizeof r.error, "qwen4: invalid device placement/shard rank");
        return r;
    }
    if (args.shard != nullptr && !valid_shard(*args.shard)) {
        r.status = kInvalidArgument;
        std::snprintf(r.error, sizeof r.error, "qwen4: invalid shard spec");
        return r;
    }
    auto* inst = new (std::nothrow) InstanceData();
    if (!inst) {
        r.status = kRuntimeError;
        return r;
    }
    inst->create = args;
    if (args.placement) {
        inst->placement = *args.placement;
        inst->has_placement = true;
    }
    if (args.shard) {
        inst->shard = *args.shard;
        inst->has_shard = true;
    }
    if (args.config != nullptr) {
        if (args.config_bytes != sizeof(strata::qwen4::ModelSessionConfig)) {
            delete inst;
            r.status = kInvalidArgument;
            std::snprintf(r.error, sizeof r.error, "qwen4: session config size mismatch");
            return r;
        }
        strata::qwen4::ModelSessionConfig cfg{};
        std::memcpy(&cfg, args.config, sizeof cfg);
        bool bound = false;
        try {
            std::string err;
            bound = inst->session.bind(cfg, err);
            if (!bound) {
                delete inst;
                r.status = kInvalidArgument;
                std::snprintf(r.error, sizeof r.error, "%s", err.c_str());
                return r;
            }
        } catch (...) {
            delete inst;
            r.status = kRuntimeError;
            std::snprintf(r.error, sizeof r.error, "qwen4: session bind failed");
            return r;
        }
        (void) bound;
    }
    r.instance = reinterpret_cast<Instance>(inst);
    return r;
}

void destroy(Instance h) noexcept { delete reinterpret_cast<InstanceData*>(h); }

std::uint32_t run_session_op(InstanceData* inst, const ComputeCall& call, bool prefill) noexcept {
    if (!inst->session.bound()) return kNotSupported;
    if (call.inputs == nullptr || call.input_count < 2 || call.outputs == nullptr || call.output_count == 0)
        return kInvalidArgument;
    const void* tokens = call.inputs[0].data;
    const void* positions = call.inputs[1].data;
    void* logits = call.outputs[0].data;
    if (tokens == nullptr || positions == nullptr || logits == nullptr) return kInvalidArgument;
    if (call.inputs[0].bytes == 0 || call.inputs[0].bytes % sizeof(int64_t) != 0) return kInvalidArgument;
    if (call.inputs[1].bytes != 0 && call.inputs[1].bytes < sizeof(int64_t)) return kInvalidArgument;
    const int64_t n_tokens = static_cast<int64_t>(call.inputs[0].bytes / sizeof(int64_t));
    const int64_t n_vocab = inst->session.vocabulary_size();
    const std::uint64_t logits_bytes = static_cast<std::uint64_t>(n_vocab) * sizeof(float);
    if (call.outputs[0].bytes != 0 && call.outputs[0].bytes < logits_bytes) return kInvalidArgument;
    int64_t pos0 = -1;
    if (call.exec != nullptr) {
        const auto* ctx = static_cast<const strata::scheduler::RoundExecContext*>(call.exec);
        if (ctx->magic == strata::scheduler::kRoundExecContextMagic) pos0 = ctx->pos0;
    }
    if (pos0 < 0) {
        if (strata::rt::memcpy(&pos0, positions, sizeof(pos0), strata::rt::CopyDeviceToHost) != strata::rt::Ok)
            return kRuntimeError;
    }
    if (call.stream != nullptr) inst->session.set_stream(call.stream);
    std::string err;
    const bool ok = prefill
                        ? inst->session.prefill(static_cast<const int64_t*>(tokens), n_tokens, pos0,
                                                static_cast<float*>(logits), err)
                        : inst->session.decode(static_cast<const int64_t*>(tokens), n_tokens, pos0,
                                               static_cast<float*>(logits), err);
    return ok ? kOk : kRuntimeError;
}

std::uint32_t compute(Instance h, const ComputeCall& call) noexcept {
    auto* inst = reinterpret_cast<InstanceData*>(h);
    if (!inst) return kInvalidArgument;
    switch (call.op) {
    case 1: {
        const void* cli = call.args != nullptr ? call.args : call.exec;
        if (!cli) return kInvalidArgument;
        const auto* pa = static_cast<const ProgramArgs*>(cli);
        inst->run_status = strata_program_generate_main(pa->argc, pa->argv);
        return inst->run_status == 0 ? kOk : kRuntimeError;
    }
    case 2:
        return run_session_op(inst, call, true);
    case 3:
        return run_session_op(inst, call, false);
    case 6: {
        // 采样委托给 sampler 计算功能模块（同一输入/输出端口与 KernelOpArgs 契约）。
        const ModuleInterface* sampler = get("sampler");
        if (sampler == nullptr) return kNotFound;
        const OpId sample_op = op_id(sampler->describe(), "sample");
        if (sample_op == 0) return kNotSupported;
        ComputeCall sub = call;
        sub.op = sample_op;
        return sampler->compute(nullptr, sub);
    }
    case 4:
    case 5:
    default:
        return kNotSupported;
    }
}

const ModuleInterface kInterface{describe, create, destroy, compute};

}  // namespace

STRATA_MODULE_ENTRY(qwen4, kInterface)
