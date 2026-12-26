// tests/module/test_modules.cpp - 模块框架、自动发现、平级目录边界与多设备字段测试。
#include "strata/module/module.hpp"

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
    }
    CHECK(module_dirs == static_cast<int>(sizeof(kExpectedModules) / sizeof(kExpectedModules[0])),
          "all flat compute module directories present");

    // 4. qwen4 架构与嵌套/并行能力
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
    }
    const ModuleInterface* blk = get("gated_deltanet");
    if (blk) {
        CHECK(blk->describe().category == Category::Block, "gated_deltanet is block module");
        CHECK((blk->describe().parallelism & kParallelShardableState) != 0,
              "block declares shardable state capability");
        CHECK(blk->describe().policy_count > 0, "block declares policy fields");
    }

    if (g_failures == 0) {
        std::printf("MODULES_TEST_OK checks=%d\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "MODULES_TEST_FAILED checks=%d failures=%d\n", g_checks, g_failures);
    return 1;
}
