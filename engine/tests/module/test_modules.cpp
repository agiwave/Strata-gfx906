// tests/module/test_modules.cpp - 模块框架、自动发现、平级目录边界与多设备字段测试。
#include "strata/module/module.hpp"
#include "strata/platform/device_plan.hpp"
#include "../../src/modules/qwen4/model_session.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace strata::module;

namespace {

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond, msg)                                                          \
    do {                                                                          \
        ++g_checks;                                                               \
        if (!(cond)) {                                                            \
            ++g_failures;                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);    \
        }                                                                         \
    } while (0)

std::string read_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

const char* const kExpectedModules[] = {
    "qwen4",
    "hyper_connection",
    "gated_deltanet",
    "sparse_attention",
    "mixture_of_experts",
    "shared_expert",
    "per_layer_embedding",
    "feed_forward",
    "gemm",
    "quantization",
    "elementwise",
    "sampler",
    "speculative_decoding",
};

bool is_expected(const std::string& id) {
    for (const char* s : kExpectedModules)
        if (id == s) return true;
    return false;
}

}  // namespace

int main() {
    // 1. 自动发现与 schema 完整性
    for (const char* id : kExpectedModules) {
        const ModuleInterface* m = get(id);
        CHECK(m != nullptr, id);
        if (!m) continue;
        const ModuleSchema& s = m->describe();
        CHECK(s.id != nullptr && std::string(s.id) == id, "schema id matches module id");
        CHECK(s.ops != nullptr && s.op_count > 0, "module has ops");
        CHECK(static_cast<unsigned>(s.category) <= static_cast<unsigned>(Category::Compute), "valid category");
        for (std::uint16_t i = 0; i < s.child_count; ++i) {
            const ChildSlotDesc& slot = s.children[i];
            CHECK(slot.name != nullptr && slot.variants != nullptr && slot.variant_count > 0, "valid child slot");
            for (std::uint16_t v = 0; v < slot.variant_count; ++v) {
                CHECK(get(slot.variants[v]) != nullptr, slot.variants[v]);
                CHECK(is_expected(slot.variants[v] ? slot.variants[v] : ""), "child points to flat compute module");
            }
        }
        CHECK(op_id(s, s.ops[0].name) == s.ops[0].id, "op lookup works");
        CHECK(op_id(s, "__missing__") == 0, "unknown op returns 0");
    }
    CHECK(get("runtime") == nullptr, "runtime is not a compute module");
    CHECK(get("memory") == nullptr, "memory is not a compute module");
    CHECK(get("policy") == nullptr, "policy is not a compute module");
    CHECK(get("artifact") == nullptr, "artifact is not a compute module");
    CHECK(get("ace_backend") == nullptr, "ace_backend is not a compute module");
    CHECK(get("serve") == nullptr, "serve is not a compute module");
    CHECK(get("decoder_layer") == nullptr, "decoder_layer is not a module");

    // 2. 创建/销毁生命周期与多设备 placement/shard 注入
    DevicePlacement placement;
    placement.device_count = 2;
    placement.device_index = 1;
    placement.shard_rank = 1;
    placement.shard_count = 2;
    placement.comm_group = reinterpret_cast<void*>(0x1);
    ShardSpec shard{"hidden", 128, 256};
    for (const char* id : kExpectedModules) {
        const ModuleInterface* m = get(id);
        if (!m) continue;
        CreateArgs args;
        args.placement = &placement;
        args.shard = &shard;
        CreateResult r = m->create(args);
        CHECK(r.status == kOk && r.instance != nullptr, "create returns instance");
        if (r.instance) {
            ComputeCall call;
            call.op = 0;
            const std::uint32_t st = m->compute(r.instance, call);
            CHECK(st != kOk, "unknown/empty compute op is rejected");
            m->destroy(r.instance);
        }
    }

    {
        // 模型模块 create 对多设备 placement/shard 契约做宿主侧校验并失败回滚（不泄漏实例）。
        const ModuleInterface* qwen = get("qwen4");
        CHECK(qwen != nullptr, "qwen4 present for placement validation");
        if (qwen) {
            DevicePlacement bad_dev{};
            bad_dev.device_count = 2;
            bad_dev.device_index = 2;
            bad_dev.shard_count = 1;
            CreateArgs a;
            a.placement = &bad_dev;
            CreateResult r = qwen->create(a);
            CHECK(r.status == kInvalidArgument && r.instance == nullptr,
                  "qwen4 rejects out-of-range device index");

            DevicePlacement bad_rank{};
            bad_rank.device_count = 1;
            bad_rank.shard_count = 2;
            bad_rank.shard_rank = 2;
            a.placement = &bad_rank;
            r = qwen->create(a);
            CHECK(r.status == kInvalidArgument && r.instance == nullptr,
                  "qwen4 rejects out-of-range shard rank");

            DevicePlacement good_dev{};
            good_dev.device_count = 1;
            good_dev.shard_count = 1;
            ShardSpec bad_shard{"layer", 16, 16};
            a.placement = &good_dev;
            a.shard = &bad_shard;
            r = qwen->create(a);
            CHECK(r.status == kInvalidArgument && r.instance == nullptr,
                  "qwen4 rejects empty/backwards shard range");

            ShardSpec good_shard{"layer", 0, 16};
            a.shard = &good_shard;
            r = qwen->create(a);
            CHECK(r.status == kOk && r.instance != nullptr, "qwen4 accepts valid placement/shard");
            if (r.instance) qwen->destroy(r.instance);
        }
    }

    for (const char* id : kExpectedModules) {
        const ModuleInterface* m = get(id);
        if (!m) continue;
        CreateArgs a;
        CreateResult r1 = m->create(a);
        CreateResult r2 = m->create(a);
        CHECK(r1.status == kOk && r2.status == kOk && r1.instance && r2.instance, "module creates instances");
        CHECK(r1.instance != r2.instance, "module instances are isolated pointers");
        if (r1.instance) m->destroy(r1.instance);
        if (r2.instance) m->destroy(r2.instance);
    }

    CHECK(invoke("gated_deltanet", "__missing__", nullptr) == kNotSupported, "invoke rejects unknown op");
    CHECK(invoke("runtime", "x", nullptr) == kNotFound, "invoke rejects non-module infrastructure");
    {
        // invoke 缓存必须按内容失效：同一地址缓冲换内容后仍返回新模块的解析结果。
        char idbuf[32];
        std::snprintf(idbuf, sizeof idbuf, "%s", "gated_deltanet");
        CHECK(invoke(idbuf, "__missing__", nullptr) == kNotSupported, "invoke cache miss records module");
        std::snprintf(idbuf, sizeof idbuf, "%s", "sparse_attention");
        CHECK(invoke(idbuf, "__missing__", nullptr) == kNotSupported, "invoke cache keyed by content");
        std::snprintf(idbuf, sizeof idbuf, "%s", "runtime");
        CHECK(invoke(idbuf, "x", nullptr) == kNotFound, "invoke cache keyed by module id");
    }

    // 2b. 内核模块 compute op 分派与参数校验；placement/shard 纯宿主规划辅助
    {
        const void* fake_devices = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(0x1000));
        void* comm = reinterpret_cast<void*>(static_cast<std::uintptr_t>(0x2000));
        const ModuleInterface* qwen = get("qwen4");
        CHECK(qwen != nullptr, "qwen4 available for multi-shard create");
        for (std::uint16_t rank = 0; rank < 2 && qwen; ++rank) {
            DevicePlacement dp = make_placement(fake_devices, 2, rank, rank, 2, comm);
            ShardSpec ss = make_shard("layer", static_cast<std::uint64_t>(rank) * 24,
                                      static_cast<std::uint64_t>(rank + 1) * 24);
            CHECK(dp.device_count == 2 && dp.device_index == rank && dp.shard_rank == rank &&
                      dp.shard_count == 2 && dp.comm_group == comm,
                  "placement helper carries shard/device/comm fields");
            CHECK(std::string(ss.axis) == "layer" && ss.range_begin == static_cast<std::uint64_t>(rank) * 24 &&
                      ss.range_end == static_cast<std::uint64_t>(rank + 1) * 24,
                  "shard helper carries axis and range");
            CreateArgs cargs;
            cargs.placement = &dp;
            cargs.shard = &ss;
            CreateResult cr = qwen->create(cargs);
            CHECK(cr.status == kOk && cr.instance != nullptr, "per-shard model instance created");
            if (cr.instance) qwen->destroy(cr.instance);
        }
    }
    {
        const char* const kernel_modules[] = {"gemm", "quantization", "elementwise", "sampler",
                                              "speculative_decoding"};
        for (const char* id : kernel_modules) {
            const ModuleInterface* m = get(id);
            if (!m) continue;
            CreateArgs cargs;
            CreateResult cr = m->create(cargs);
            CHECK(cr.status == kOk && cr.instance != nullptr, "kernel module creates instance");
            if (!cr.instance) continue;
            ComputeCall call;
            call.op = m->describe().ops[0].id;
            CHECK(m->compute(cr.instance, call) != kOk, "kernel module op rejects missing args");
            KernelOpArgs ka{};
            call.args = &ka;
            const std::uint32_t st = m->compute(cr.instance, call);
            CHECK(st == kInvalidArgument || st == kNotSupported,
                  "kernel module op rejects missing tensor ports");
            call.op = 0xffff;
            CHECK(m->compute(cr.instance, call) == kNotSupported, "kernel module rejects unknown op");
            m->destroy(cr.instance);
        }
        const ModuleInterface* el = get("elementwise");
        const ModuleInterface* qz = get("quantization");
        const ModuleInterface* gm = get("gemm");
        const ModuleInterface* sp = get("sampler");
        const ModuleInterface* sd = get("speculative_decoding");
        if (el) CHECK(op_id(el->describe(), "cast_bf16") != 0 && op_id(el->describe(), "rms_norm") != 0,
                      "elementwise exposes real ACE-backed ops");
        if (qz) CHECK(op_id(qz->describe(), "quantize") != 0, "quantization exposes real ACE-backed op");
        if (gm) CHECK(op_id(gm->describe(), "gemm") != 0 && op_id(gm->describe(), "gemv") != 0,
                      "gemm exposes native MMVQ-backed ops");
        if (sp) CHECK(op_id(sp->describe(), "sample") != 0, "sampler exposes sample op");
        if (sd) CHECK(op_id(sd->describe(), "draft") != 0 && op_id(sd->describe(), "verify") != 0,
                      "speculative_decoding exposes draft/verify ops");
    }

    // 3. 边界检查：公共头唯一、src/modules 全平级、单入口、基础设施不混入
    const fs::path root = STRATA_ENGINE_SOURCE_DIR;
    CHECK(fs::exists(root / "include/strata/module/module.hpp"), "unified module header exists");
    CHECK(!fs::exists(root / "include/strata/modules"), "no per-module public header directory");
    const fs::path modules_dir = root / "src/modules";
    CHECK(fs::exists(modules_dir), "src/modules exists");

    int module_dirs = 0;
    for (const auto& ent : fs::directory_iterator(modules_dir)) {
        CHECK(ent.is_directory(), "src/modules only contains flat module directories");
        const std::string id = ent.path().filename().string();
        CHECK(is_expected(id), "module directory is a known compute module");
        CHECK(id != "runtime" && id != "memory" && id != "policy" && id != "artifact" &&
                  id != "ace_backend" && id != "serve" && id != "scheduler",
              "infrastructure is not under src/modules");
        ++module_dirs;
        int entries = 0;
        bool has_module_cpp = false;
        for (const auto& f : fs::recursive_directory_iterator(ent.path())) {
            if (f.is_regular_file() && f.path().filename() == "module.cpp") {
                CHECK(fs::relative(f.path(), ent.path()).parent_path().empty(),
                      "module.cpp must be directly in its flat module directory");
                has_module_cpp = true;
                const std::string text = read_file(f.path());
                CHECK(text.find("strata/module/module.hpp") != std::string::npos,
                      "module.cpp uses unified header");
                std::size_t pos = 0;
                while ((pos = text.find("STRATA_MODULE_ENTRY(", pos)) != std::string::npos) {
                    ++entries;
                    pos += 1;
                }
            }
        }
        CHECK(has_module_cpp, "module has module.cpp");
        CHECK(entries == 1, "module defines exactly one unified entry");
        // 模块目录内不得再嵌套模块目录（即不存在另一个含 module.cpp 的子目录）
        for (const auto& e : fs::directory_iterator(ent.path())) {
            if (e.is_directory()) {
                CHECK(!fs::exists(e.path() / "module.cpp"), "no nested module directory");
            }
        }
    }
    CHECK(module_dirs == static_cast<int>(sizeof(kExpectedModules) / sizeof(kExpectedModules[0])),
          "all flat compute module directories present");

    // 4. 引擎调用点必须经统一模块接口路由，不得在 core/prefill 中直接调用 blocks:: 块函数。
    const char* const legacy_block_fns[] = {
        "gdn_decode_mixer", "gdn_prefill_mixer", "qsa_decode_mixer", "qsa_prefill_mixer",
        "moe_route_decode", "moe_combine_decode", "moe_router_prefill", "moe_combine_batch",
        "moe_shared_init_batch", "moe_experts_batch", "shared_expert_decode",
        "shared_expert_gate_prefill", "shared_expert_prefill", "ple_decode_token",
        "ple_prefill_batch", "hc_decode_read", "hc_decode_write", "hc_prefill_read",
    };
    std::vector<fs::path> engine_sources;
    for (const auto& f : fs::recursive_directory_iterator(root / "src/engine")) {
        if (f.is_regular_file() && f.path().extension() == ".cpp") engine_sources.push_back(f.path());
    }
    for (const auto& f : fs::recursive_directory_iterator(root / "src/modules/qwen4")) {
        if (f.is_regular_file() && (f.path().extension() == ".cpp" || f.path().extension() == ".hpp"))
            engine_sources.push_back(f.path());
    }
    CHECK(fs::exists(root / "src/modules/qwen4/layer.cpp"), "qwen4 owns layer orchestration");
    CHECK(fs::exists(root / "src/modules/qwen4/prefill/prefill_lm.cpp"), "qwen4 owns prefill implementation");
    CHECK(fs::exists(root / "src/modules/qwen4/generate.cpp"), "qwen4 owns generate driver");
    CHECK(!fs::exists(root / "src/prefill"), "legacy top-level prefill directory removed");
    CHECK(!fs::exists(root / "src/engine/scheduler/layer.cpp"), "legacy core layer implementation moved");
    CHECK(!fs::exists(root / "src/program/generate.cpp"), "legacy program generate moved into qwen4 module");
    for (const fs::path& f : engine_sources) {
        const std::string text = read_file(f);
        for (const char* fn : legacy_block_fns) {
            const std::string call = std::string(fn) + "(";
            std::size_t pos = 0;
            while ((pos = text.find(call, pos)) != std::string::npos) {
                // 允许函数声明/定义（所在行含 "bool " 或位于 prefill 内部声明）；只检查调用形式 blocks::fn(...) 或裸调用。
                const std::size_t line_start = text.rfind('\n', pos);
                const std::string line = text.substr(line_start == std::string::npos ? 0 : line_start + 1,
                                                     pos - (line_start == std::string::npos ? 0 : line_start + 1));
                if (line.find("bool ") == std::string::npos && line.find("&") == std::string::npos)
                    CHECK(false, "engine source calls legacy block directly; route via module::invoke");
                pos += call.size();
            }
        }
    }

    // 5. 旧 blocks/** 目录彻底移除，块声明/实现/投影/绑定均由 compute 框架或模块目录承载
    CHECK(!fs::exists(root / "include/strata/blocks"), "legacy public blocks include directory removed");
    CHECK(!fs::exists(root / "src/blocks"), "legacy src blocks directory removed");
    for (const char* mod : {"gated_deltanet", "sparse_attention", "hyper_connection", "mixture_of_experts", "shared_expert", "per_layer_embedding"}) {
        CHECK(fs::exists(root / "src/modules" / mod / "block.hpp"), "module owns block declaration");
    }
    CHECK(!fs::exists(root / "include/strata/module/module_any_extra.hpp"), "sanity");
    CHECK(fs::exists(root / "src/modules/gated_deltanet/block.cpp"), "gated_deltanet owns block.cpp");
    CHECK(fs::exists(root / "src/modules/mixture_of_experts/experts.cpp"), "mixture_of_experts owns experts.cpp");
    for (const char* h : {"qwen4_blocks.hpp", "verify.hpp", "verify_bitplane_state.hpp", "dflash2.hpp",
                          "mtp.hpp", "mtp_slim.hpp", "mtp_head_rule.hpp", "mtp_indirect_contract.hpp",
                          "session_save_reclaim.hpp"}) {
        CHECK(!fs::exists(root / "include/strata/core" / h),
              "model-private header removed from public include/strata/core");
        CHECK(fs::exists(root / "src/modules/qwen4" / h), "qwen4 owns moved model-private header");
    }
    for (const char* h : {"copy_events.hpp", "dense_mmq_notice.hpp",
                          "fewrows.hpp", "fp16_rows_rule.hpp",
                          "i8_group.hpp", "kva_floor.hpp", "kva.hpp", "lm_walk_rule.hpp",
                          "own_only_line.hpp", "own_only_switches.hpp",
                          "ple_batch_cap.hpp", "prefill.hpp", "residency.hpp",
                          "routed_stream.hpp", "staged_fo_rule.hpp",
                          "suffix_batch.hpp", "timer_marks.hpp"}) {
        CHECK(!fs::exists(root / "include/strata/prefill" / h),
              "qwen4-private prefill header removed from public include/strata/prefill");
        CHECK(fs::exists(root / "src/modules/qwen4/prefill" / h), "qwen4/prefill owns moved header");
    }
    // 通用预填充下限与主机内存规划规则收敛到 engine scheduler；卡型专属默认值与恒 false 规则已删除
    CHECK(fs::exists(root / "include/strata/scheduler/prefill_plan.hpp"), "scheduler owns generic prefill plan rules");
    for (const char* h : {"prefill_fit_out.hpp", "prefill_equal_cut.hpp", "prefill_loan.hpp"}) {
        CHECK(fs::exists(root / "include/strata/scheduler" / h), "scheduler owns generic chunk planning rules");
    }
    for (const char* h : {"fit_out_rule.hpp", "equal_cut_rule.hpp", "loan_rules.hpp", "pp_pool_tracker.hpp"}) {
        CHECK(!fs::exists(root / "src/modules/qwen4/prefill" / h), "generic prefill mechanism moved out of qwen4");
    }
    for (const char* h : {"borrowed_pool_tracker.hpp", "decode_window.hpp", "decode_batch_rows.hpp",
                          "decode_window_planner.hpp", "decode_batch_direct_slot.hpp", "decode_batch_groups.hpp"}) {
        CHECK(fs::exists(root / "include/strata/scheduler" / h), "scheduler owns generic decode/prefill mechanism");
    }
    for (const char* h : {"share_rules.hpp", "switch_point_rule.hpp", "stream_floor_rule.hpp",
                          "warm_policy.hpp", "plain_floor_rule.hpp", "gp100_prompt_default.hpp"}) {
        CHECK(!fs::exists(root / "src/modules/qwen4/prefill" / h), "device-specific prefill rule removed from qwen4");
        CHECK(!fs::exists(root / "include/strata/prefill" / h), "device-specific prefill rule removed from public include");
    }
    CHECK(!fs::exists(root / "include/strata/program/runtime_config.hpp"),
          "qwen4 runtime config header removed from public include/strata/program");
    CHECK(fs::exists(root / "src/modules/qwen4/runtime_config.hpp"), "qwen4 owns runtime_config.hpp");
    CHECK(!fs::exists(root / "include/strata/core/layer.hpp"), "qwen4 layer header removed from public include");
    CHECK(fs::exists(root / "src/modules/qwen4/layer.hpp"), "qwen4 owns layer.hpp");
    CHECK(!fs::exists(root / "include/strata/exec/block_runner.hpp"), "qwen4 block_runner removed from public include");
    CHECK(fs::exists(root / "src/modules/qwen4/block_runner.hpp"), "qwen4 owns block_runner.hpp");
    CHECK(fs::exists(root / "include/strata/core/block_types.hpp"), "shared host block_types header present");
    for (const char* h : {"session.hpp", "conversation_snapshot.hpp", "shared_kv_pool.hpp"}) {
        CHECK(!fs::exists(root / "include/strata/core" / h),
              "qwen4 session/conversation header removed from public include");
        CHECK(fs::exists(root / "src/modules/qwen4" / h), "qwen4 owns moved session/conversation header");
    }
    for (const char* h : {"conversation_checked.hpp", "conversation_copy.hpp", "conversation_trace.hpp"}) {
        CHECK(fs::exists(root / "src/modules/qwen4" / h), "qwen4 owns conversation implementation header");
    }
    CHECK(fs::exists(root / "src/modules/qwen4/shared_kv_pool.cpp"), "qwen4 owns shared_kv_pool implementation");
    CHECK(fs::exists(root / "src/modules/qwen4/conversation_state.cpp"), "qwen4 owns conversation_state implementation");
    {
        const fs::path rules = root / "src/modules/qwen4/rules";
        int moved_count = 0;
        if (fs::exists(rules)) {
            for (const auto& entry : fs::directory_iterator(rules)) {
                if (!entry.is_regular_file() || entry.path().extension() != ".hpp") continue;
                ++moved_count;
                CHECK(!fs::exists(root / "include/strata/core" / entry.path().filename()),
                      "qwen4 rule header removed from public include/strata/core");
            }
        }
        CHECK(moved_count >= 60, "qwen4 owns migrated rule headers under private rules/");
    }
    {
        int kernel_headers = 0;
        int kernel_ops = 0;
        for (const auto& mod_dir : fs::directory_iterator(root / "src/modules")) {
            if (!mod_dir.is_directory()) continue;
            const fs::path kh = mod_dir.path() / "kernels/strata/kernels";
            if (fs::exists(kh)) {
                for (const auto& entry : fs::directory_iterator(kh)) {
                    if (!entry.is_regular_file() || entry.path().extension() != ".hpp") continue;
                    ++kernel_headers;
                    CHECK(!fs::exists(root / "include/strata/kernels" / entry.path().filename()),
                          "module kernel header removed from public include/strata/kernels");
                }
            }
            const fs::path ko = mod_dir.path() / "kernels/ops";
            if (fs::exists(ko)) {
                for (const auto& entry : fs::directory_iterator(ko)) {
                    if (!entry.is_regular_file() || entry.path().extension() != ".cpp") continue;
                    ++kernel_ops;
                    CHECK(!fs::exists(root / "src/engine/ace_backend/ops" / entry.path().filename()),
                          "module ACE op wrapper removed from global backend ops");
                }
            }
        }
        CHECK(kernel_headers >= 65, "modules own migrated kernel headers under private kernels/");
        CHECK(kernel_ops >= 55, "modules own migrated ACE op wrappers under private kernels/ops/");
    }
    {
        int kernel_prefill = 0;
        for (const auto& mod_dir : fs::directory_iterator(root / "src/modules")) {
            if (!mod_dir.is_directory()) continue;
            const fs::path ph = mod_dir.path() / "kernels/strata/prefill";
            if (!fs::exists(ph)) continue;
            for (const auto& entry : fs::directory_iterator(ph)) {
                if (!entry.is_regular_file() || entry.path().extension() != ".hpp") continue;
                ++kernel_prefill;
                CHECK(!fs::exists(root / "include/strata/prefill" / entry.path().filename()),
                      "module-owned prefill support header removed from public include");
            }
        }
        CHECK(kernel_prefill >= 7, "modules own migrated prefill support headers");
    }
    CHECK(!fs::exists(root / "include/strata/ace"),
          "ACE kernel_refs removed from public include/strata/ace");
    CHECK(fs::exists(root / "src/engine/ace_backend/kernels/strata/ace/kernel_refs.hpp"),
          "ACE kernel_refs lives in backend internal include root");
    for (const char* legacy : {"ace_kernels_attn.c", "ace_kernels_gemv.c", "ace_kernels_gr.c", "ace_kernels_moe.c"}) {
        CHECK(!fs::exists(root / "src/engine/ace_backend" / legacy),
              "mixed module ACE_KERNEL source removed from global backend kernels");
    }
    for (const char* mod : {"gated_deltanet", "gemm", "hyper_connection", "mixture_of_experts",
                            "per_layer_embedding", "qwen4", "sampler", "sparse_attention",
                            "speculative_decoding"}) {
        CHECK(fs::exists(root / "src/modules" / mod / "kernels/ace_kernels_split_module.c"),
              "module owns split ACE_KERNEL source");
    }
    CHECK(!fs::exists(root / "src/engine/ace_backend/kernels/ace_kernels_generic.c"),
          "generic ACE kernels no longer live in the global backend directory");
    CHECK(fs::exists(root / "src/modules/elementwise/kernels/ace_kernels_elementwise.c"),
          "elementwise shared compute module owns generic device kernels");
    {
        const std::string sparse_c =
            read_file(root / "src/modules/sparse_attention/kernels/ace_kernels_split_module.c");
        CHECK(sparse_c.find("ACE_KERNEL(ace_append,") != std::string::npos,
              "sparse_attention owns QSA append kernels");
    }
    for (const char* mod : {"elementwise", "gated_deltanet", "gemm", "hyper_connection",
                            "mixture_of_experts", "per_layer_embedding", "quantization", "qwen4",
                            "sampler", "sparse_attention", "speculative_decoding"}) {
        CHECK(fs::exists(root / "src/modules" / mod / "kernels/ace_kernel_table.cpp"),
              "module owns its private ACE kernel descriptor table");
    }
    {
        const std::string launch = read_file(root / "src/engine/ace_backend/ace_launch.cpp");
        CHECK(launch.find("static const AceKernelDesc kDescs[]") == std::string::npos &&
                  launch.find("static const DescKey kKeys[]") == std::string::npos,
              "ACE backend launch runtime has no global kernel descriptor table");
    }
    for (const char* d : {"runtime", "memory", "scheduler", "artifact"}) {
        CHECK(fs::exists(root / "src/engine" / d),
              "non-module infrastructure organized under src/engine domain directory");
    }
    for (const char* legacy_dir : {"core", "host", "compute", "model", "graph", "platform",
                                   "backends", "comm", "ngram", "quant", "q4lite", "artifact"}) {
        CHECK(!fs::exists(root / "src" / legacy_dir),
              "legacy catch-all source directory removed after infrastructure reorganization");
    }
    CHECK(fs::exists(root / "src/framework/module.cpp"),
          "module framework implementation lives in src/framework");
    CHECK(!fs::exists(root / "include/strata/spec"),
          "speculative drafting headers removed from public include tree");
    for (const char* h : {"controller.hpp", "draft_controller.hpp", "draft_copy.hpp", "draft_policy.hpp",
                          "draft_source.hpp", "linear_draft_plan.hpp", "pack_bpe_codec.hpp",
                          "span_proposers.hpp", "suffix_drafter.hpp", "ubtree.hpp"}) {
        CHECK(fs::exists(root / "src/modules/speculative_decoding/include/strata/spec" / std::string(h)),
              "speculative drafting header owned by speculative_decoding module");
    }
    CHECK(fs::exists(root / "src/modules/speculative_decoding/spec/controller.cpp"),
          "speculative drafting implementation owned by speculative_decoding module");
    CHECK(!fs::exists(root / "include/strata/operations"),
          "legacy operations policy directory removed");
    CHECK(!fs::exists(root / "src/comm/split_dflash2.hpp"),
          "Qwen4-specific DFlash2 pipeline planner removed from generic comm directory");
    CHECK(!fs::exists(root / "src/engine/ace_backend/ace_prefill_gemm.cpp") &&
              fs::exists(root / "src/modules/gemm/kernels/ops/ace_prefill_gemm.cpp"),
          "prefill GEMM ACE host wrapper owned by gemm module");
    CHECK(fs::exists(root / "src/modules/qwen4/rules/split_dflash2.hpp"),
          "Qwen4 DFlash2 pipeline planner owned by qwen4 module");
    // 设备调优/几何头被多个模块共享，已移到公共 core include（消除反向依赖）。
    CHECK(fs::exists(root / "include/strata/core/tap_plan.hpp"),
          "shared geometry header owned by public core include");
    CHECK(fs::exists(root / "include/strata/scheduler/prompt_rules.hpp"),
          "generic prompt rule header owned by scheduler include");
    for (const char* h : {"q4_opt.hpp", "q4_arch_switch.hpp", "halo_q4.hpp", "r9700_q4.hpp",
                          "r9700_q4_draft.hpp", "r9700_q4_pf.hpp", "xtx_q4.hpp", "sm75_series.hpp",
                          "sm120_series.hpp", "amd_community.hpp", "kqp_amd.hpp", "kqp_cuda.hpp",
                          "kqp_parallel.hpp", "rdna23_opt.hpp", "bw_q4.hpp", "bw_dense_defaults.hpp"}) {
        CHECK(!fs::exists(root / "include/strata/core" / std::string(h)),
              "device-specific tuning header removed from public core include");
    }
    for (const char* h : {"coupled_draft.hpp", "spec_prob.hpp", "spec_proposal.hpp"}) {
        CHECK(!fs::exists(root / "include/strata/core" / std::string(h)) &&
                  fs::exists(root / "src/modules/speculative_decoding/include/strata/core" / std::string(h)),
              "speculative probability contract header owned by speculative_decoding module");
    }
    for (const char* h : {"prefill.hpp", "prefill_schedule.hpp", "prepared_prefill.hpp", "selector.hpp"}) {
        CHECK(fs::exists(root / "include/strata/scheduler" / std::string(h)),
              "generic scheduling policy header consolidated into scheduler infrastructure");
    }
    CHECK(!fs::exists(root / "src/engine/ace_backend/ace_kernels_tq.c"),
          "TQ ACE kernel source removed from global backend kernels");
    for (const char* mod : {"gemm", "mixture_of_experts", "sparse_attention"}) {
        CHECK(fs::exists(root / "src/modules" / mod / "kernels/ace_kernels_tq_module.c"),
              "module owns split TQ ACE kernel source");
    }
    CHECK(!fs::exists(root / "src/engine/ace_backend/ace_kernels_quant.c"),
          "quant ACE kernel source removed from global backend kernels");
    CHECK(fs::exists(root / "src/modules/quantization/kernels/ace_kernels_quant.c"),
          "quantization module owns quant ACE kernel source");
    CHECK(!fs::exists(root / "include/strata/prefill"),
          "shared prefill helpers removed from public include tree");
    for (const char* h : {"fused_tile_rule.hpp", "gdn_probe.hpp", "gemm.hpp",
                          "kernels.hpp", "mmq_ids_margin.hpp", "moe_fused.hpp", "moe_fused_iq.hpp",
                          "qsa_query_rows.hpp"}) {
        CHECK(fs::exists(root / "src/engine/ace_backend/kernels/strata/prefill" / std::string(h)),
              "shared prefill helper lives in backend internal include root");
    }
    CHECK(!fs::exists(root / "include/strata/kernels"),
          "no public strata/kernels header directory remains");
    CHECK(!fs::exists(root / "src/engine/ace_backend/ops"),
          "no global backend ops directory remains");
    CHECK(fs::exists(root / "src/engine/ace_backend/kernels/strata/kernels/grid_pad.hpp"),
          "shared ACE kernel support headers live in backend kernels directory");
    {
        const std::pair<const char*, const char*> kernel_sources[] = {
            {"gated_deltanet", "ace_kernels_gdn.c"},
            {"gemm", "ace_kernels_gemm.c"},
            {"mixture_of_experts", "ace_kernels_router.c"},
            {"sampler", "ace_kernels_sampler.c"},
        };
        for (const auto& kv : kernel_sources) {
            CHECK(fs::exists(root / "src/modules" / kv.first / "kernels" / kv.second),
                  "module owns its pure ACE_KERNEL source file");
            CHECK(!fs::exists(root / "src/engine/ace_backend" / kv.second),
                  "module ACE_KERNEL source removed from global backend kernels");
        }
    }

    // 6. qwen4 架构与嵌套/并行能力
    const ModuleInterface* qwen = get("qwen4");
    CHECK(qwen != nullptr, "qwen4 root module present");
    if (qwen) {
        const ModuleSchema& s = qwen->describe();
        CHECK(s.category == Category::Model, "qwen4 is model module");
        CHECK((s.parallelism & (kParallelTensor | kParallelPipeline | kParallelExpert | kParallelData)) != 0,
              "model declares multi-device parallelism capabilities");
        CHECK(s.child_count >= 3, "model declares nested child slots");
        CHECK(op_id(s, "prefill") != 0 && op_id(s, "decode") != 0 && op_id(s, "run_cli") != 0,
              "model declares high-level ops");
        HostServices host;
        CreateArgs ca;
        ca.host = &host;
        CreateResult cr = qwen->create(ca);
        CHECK(cr.status == kOk && cr.instance != nullptr, "model accepts current host services version");
        if (cr.instance) qwen->destroy(cr.instance);
        unsigned char bad_cfg = 0;
        CreateArgs ca_bad_cfg = ca;
        ca_bad_cfg.config = &bad_cfg;
        ca_bad_cfg.config_bytes = sizeof(bad_cfg);
        CreateResult bad_cfg_r = qwen->create(ca_bad_cfg);
        CHECK(bad_cfg_r.status == kInvalidArgument && bad_cfg_r.instance == nullptr,
              "model rejects session config of wrong size");
        strata::qwen4::ModelSessionConfig empty_session_cfg{};
        CreateArgs ca_empty_cfg = ca;
        ca_empty_cfg.config = &empty_session_cfg;
        ca_empty_cfg.config_bytes = sizeof(empty_session_cfg);
        CreateResult empty_cfg_r = qwen->create(ca_empty_cfg);
        CHECK(empty_cfg_r.status == kInvalidArgument && empty_cfg_r.instance == nullptr,
              "model rejects session config with missing resources");
        {
            strata::qwen4::ModelSession session;
            std::string session_err;
            CHECK(!session.bind(empty_session_cfg, session_err) && !session_err.empty(),
                  "model session requires bound resources");
            strata::core::SessionState state{};
            strata::qwen4::ModelSessionConfig cfg{};
            cfg.resources.state = &state;
            cfg.resources.prefill = reinterpret_cast<strata::prefill::Prefill*>(&cfg);
            CHECK(!session.bind(cfg, session_err) && !session_err.empty(),
                  "model session rejects missing weights/geometry");
            strata::core::ModelGeometry geometry{};
            cfg.resources.weights = reinterpret_cast<const strata::core::WeightTable*>(&cfg);
            cfg.resources.geometry = &geometry;
            CHECK(!session.bind(cfg, session_err) && !session_err.empty(),
                  "model session rejects invalid geometry");
            geometry.n_embd = 2048;
            geometry.n_layers = 48;
            CHECK(!session.bind(cfg, session_err) && !session_err.empty(),
                  "model session rejects uninitialized state");
            CHECK(!session.bound(), "failed bind leaves session unbound");
        }
        CreateResult unbound = qwen->create(ca);
        CHECK(unbound.status == kOk && unbound.instance != nullptr, "model creates unbound in-process session");
        if (unbound.instance) {
            ComputeCall cc{};
            cc.op = op_id(s, "prefill");
            CHECK(qwen->compute(unbound.instance, cc) == kNotSupported,
                  "unbound model session rejects prefill until resources are bound");
            cc.op = op_id(s, "decode");
            CHECK(qwen->compute(unbound.instance, cc) == kNotSupported,
                  "unbound model session rejects decode until resources are bound");
            qwen->destroy(unbound.instance);
        }
        host.api_version = kHostServicesApiVersion + 1;
        CreateResult bad = qwen->create(ca);
        CHECK(bad.status == kInvalidArgument && bad.instance == nullptr,
              "model rejects unsupported host services version");
    }
    const ModuleInterface* blk = get("gated_deltanet");
    if (blk) {
        CHECK(blk->describe().category == Category::Block, "gated_deltanet is block module");
        CHECK((blk->describe().parallelism & kParallelShardableState) != 0,
              "block declares shardable state capability");
        CHECK(blk->describe().policy_count > 0, "block declares policy fields");
    }


    // 通用多设备放置：单设备/分层/张量分片/专家冷热/混合，以及 PLE 作为普通资源的统一放置
    {
        using namespace strata::platform;
        constexpr uint64_t GiB = 1024ull * 1024ull * 1024ull;
        auto accel = [](const char* name, uint64_t gib, bool ple = true, bool coll = true) {
            DeviceCapabilities d;
            d.name = name;
            d.kind = DeviceKind::Accelerator;
            d.holds_layers = d.holds_experts = d.holds_kv = true;
            d.holds_ple = ple;
            d.supports_collective = coll;
            d.total_bytes = gib * GiB;
            return d;
        };
        DeviceCapabilities peer;
        peer.name = "peer";
        peer.kind = DeviceKind::PeerAccelerator;
        peer.holds_layers = false;
        peer.holds_experts = true;
        peer.holds_ple = true;
        peer.holds_kv = false;
        peer.supports_collective = false;
        DeviceCapabilities cpu;
        cpu.name = "cpu";
        cpu.kind = DeviceKind::HostCpu;
        cpu.holds_layers = false;
        cpu.holds_experts = true;
        cpu.holds_ple = true;
        cpu.holds_kv = false;
        cpu.supports_collective = false;
        cpu.total_bytes = UINT64_MAX / 4;

        // 单设备
        {
            DevicePlanRequest q;
            q.mode = PlacementMode::Single;
            q.n_layers = 2; q.n_experts = 2;
            q.dense_layer_bytes = GiB; q.expert_blob_bytes = {GiB / 10};
            q.ple_bytes = GiB / 20; q.kv_bytes = GiB;
            q.allow_ssd_fallback = false;
            DevicePlan p; std::string e;
            CHECK(solve_device_plan(q, {accel("gpu0", 10)}, p, e), "single device plan solves");
            CHECK(p.mode == PlacementMode::Single, "single mode kept");
            CHECK(p.layer_owner.size() == 2 && p.layer_owner[0] == 0 && p.layer_owner[1] == 0,
                  "single owner holds all layers");
            CHECK(p.ple_owner == 0 && p.kv_owner == 0, "single owner holds PLE and KV");
            CHECK(p.fallback_bytes == 0 && p.unplaced_dense_bytes == 0, "single device plan has no fallback");
        }
        // PLE 能力决定归属：加速器不提供 PLE 时自动落到宿主 CPU
        {
            DevicePlanRequest q;
            q.mode = PlacementMode::ExpertHotCold;
            q.n_layers = 2; q.n_experts = 1; q.dense_layer_bytes = GiB;
            q.expert_blob_bytes = {GiB / 2}; q.ple_bytes = GiB / 2; q.kv_bytes = GiB / 2;
            q.allow_ssd_fallback = false;
            DevicePlan p; std::string e;
            CHECK(solve_device_plan(q, {accel("gpu0", 8, false), cpu}, p, e),
                  "capability-routed PLE plan solves");
            CHECK(p.ple_owner == 1 && p.devices[(size_t) p.ple_owner].kind == DeviceKind::HostCpu,
                  "PLE follows device capability, not GPU special-case");
            CHECK(p.layer_owner[0] == 0 && p.layer_owner[1] == 0, "dense layers stay on accelerator");
        }
        // 冷专家 + PLE：预算能同时容纳冷专家和 PLE 才放 peer，否则推回 CPU
        for (int variant = 0; variant < 3; ++variant) {
            peer.total_bytes = (variant == 0 ? 3 : variant == 1 ? 5 : 4) * GiB + (variant == 2 ? GiB / 5 : 0);
            DevicePlanRequest q;
            q.mode = PlacementMode::ExpertHotCold;
            q.n_layers = 1; q.n_experts = 1; q.expert_blob_bytes = {4 * GiB};
            q.ple_bytes = GiB; q.ple_policy = PlePlacementPolicy::HostOnExpertSpill;
            q.allow_ssd_fallback = false;
            DevicePlan p; std::string e;
            CHECK(solve_device_plan(q, {peer, cpu}, p, e), "hot-cold PLE plan solves");
            const bool expect_peer = (variant == 1);
            CHECK((p.ple_owner == 0) == expect_peer, "PLE goes peer only when cold experts+PLE fit");
            CHECK(p.expert_owner[0] == (variant == 0 ? 1 : 0), "cold aggregate expert placed by budget");
        }
        // 分层切分
        {
            DevicePlanRequest q;
            q.mode = PlacementMode::Auto;
            q.n_layers = 4; q.dense_layer_bytes = 3 * GiB; q.kv_bytes = GiB; q.ple_bytes = GiB / 10;
            q.allow_ssd_fallback = false;
            DevicePlan p; std::string e;
            CHECK(solve_device_plan(q, {accel("gpu0", 8), accel("gpu1", 8)}, p, e),
                  "layer split plan solves");
            CHECK(p.mode == PlacementMode::LayerSplit, "auto chooses layer split when one card cannot hold all layers");
            CHECK(p.layer_owner[0] >= 0 && p.layer_owner[0] == p.layer_owner[1] &&
                  p.layer_owner[2] >= 0 && p.layer_owner[2] == p.layer_owner[3] &&
                  p.layer_owner[0] != p.layer_owner[2], "layer split assigns contiguous stages");
            CHECK(p.ple_owner >= 0, "PLE placed in layer split plan");
        }
        // 张量分片
        {
            DeviceCapabilities c0 = accel("gpu0", 8), c1 = accel("gpu1", 8);
            DevicePlanRequest q;
            q.mode = PlacementMode::TensorShard;
            q.n_layers = 2; q.dense_layer_bytes = 2 * GiB; q.ple_bytes = GiB / 2; q.kv_bytes = GiB / 2;
            q.tensor_axis_extent = 4096; q.tensor_shard_count = 2;
            q.allow_ssd_fallback = false;
            DevicePlan p; std::string e;
            CHECK(solve_device_plan(q, {c0, c1}, p, e), "tensor shard plan solves");
            CHECK(p.mode == PlacementMode::TensorShard && p.shard_devices.size() == 2,
                  "tensor shard uses two devices");
            CHECK(p.shard_ranges.size() == 2 && p.shard_ranges[0].first == 0 &&
                  p.shard_ranges[0].second == 2048 && p.shard_ranges[1].first == 2048 &&
                  p.shard_ranges[1].second == 4096, "tensor shard ranges split hidden axis");
            c1.supports_collective = false;
            std::string e2;
            CHECK(!solve_device_plan(q, {c0, c1}, p, e2),
                  "tensor shard rejects devices without collective support");
        }
        // 混合模式（层切分 + 专家冷热）
        {
            DevicePlanRequest q;
            q.mode = PlacementMode::Auto;
            q.n_layers = 4; q.n_experts = 2; q.dense_layer_bytes = 3 * GiB;
            q.expert_blob_bytes = {2 * GiB}; q.kv_bytes = 0; q.ple_bytes = GiB / 4;
            q.allow_ssd_fallback = false;
            DevicePlan p; std::string e;
            CHECK(solve_device_plan(q, {accel("gpu0", 8), accel("gpu1", 8)}, p, e),
                  "hybrid plan solves");
            CHECK(p.mode == PlacementMode::Hybrid, "auto chooses hybrid for large dense+experts");
            CHECK(p.layer_owner[0] != p.layer_owner[3], "hybrid still splits layers across devices");
            CHECK(p.expert_owner.size() == 8 && p.expert_owner[0] >= 0, "hybrid assigns expert owners");
        }
    }

    if (g_failures == 0) {
        std::printf("MODULES_TEST_OK checks=%d\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "MODULES_TEST_FAILED checks=%d failures=%d\n", g_checks, g_failures);
    return 1;
}
