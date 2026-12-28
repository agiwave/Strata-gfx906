// src/framework/bootstrap.cpp - 模型无关根模块选择、映射表与 CLI 引导。
#include "strata/framework/bootstrap.hpp"
#include "strata/artifact/model_family.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::framework {

using namespace module;

// 模型族 -> 根模块映射表。新增模型：新增 src/modules/<id>/ 并在下面加一行，
// 框架、GGUF 架构守卫、--families 与根目录选择自动生效。
namespace {
constexpr ModelBinding kModelBindings[] = {
    {"qwen4exp", "qwen4", "Qwen3.8-Flash-Next"},
};
}  // namespace

const ModelBinding* model_bindings() noexcept { return kModelBindings; }
std::size_t model_binding_count() noexcept {
    return sizeof(kModelBindings) / sizeof(kModelBindings[0]);
}

namespace {

void set_error(char* error, std::size_t bytes, const char* msg) noexcept {
    if (error == nullptr || bytes == 0) return;
    std::snprintf(error, bytes, "%s", msg ? msg : "");
}

bool is_runnable_module(const ModuleInterface* m) noexcept {
    if (m == nullptr) return false;
    const auto& s = m->describe();
    return s.category == Category::Model && op_id(s, kOpRunCli) != 0;
}

const char* requested_module_id(int argc, char** argv) noexcept {
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (a == nullptr) continue;
        if (std::strcmp(a, "--model") == 0) {
            return i + 1 < argc ? argv[i + 1] : nullptr;
        }
        if (std::strncmp(a, "--model=", 8) == 0) {
            return a + 8;
        }
    }
    return nullptr;
}

}  // namespace

std::size_t runnable_model_count() noexcept {
    std::size_t n = 0;
    for (std::size_t i = 0; i < module::module_count(); ++i) {
        if (is_runnable_module(module::module_at(i))) ++n;
    }
    return n;
}

const char* runnable_model_id(std::size_t index) noexcept {
    for (std::size_t i = 0; i < module::module_count(); ++i) {
        const ModuleInterface* m = module::module_at(i);
        if (!is_runnable_module(m)) continue;
        if (index == 0) return m->describe().id;
        --index;
    }
    return nullptr;
}

const char* model_arch_for_module(const char* module_id) noexcept {
    if (module_id == nullptr) return nullptr;
    for (const auto& b : kModelBindings) {
        if (std::strcmp(b.module_id, module_id) == 0) return b.family_arch;
    }
    return nullptr;
}

const char* model_title_for_module(const char* module_id) noexcept {
    if (module_id == nullptr) return nullptr;
    for (const auto& b : kModelBindings) {
        if (std::strcmp(b.module_id, module_id) == 0) return b.title;
    }
    return nullptr;
}

bool is_runnable_family_arch(const char* arch) noexcept {
    if (arch == nullptr) return false;
    for (const auto& b : kModelBindings) {
        if (std::strcmp(b.family_arch, arch) == 0 &&
            module::get(b.module_id) != nullptr &&
            is_runnable_module(module::get(b.module_id))) {
            return true;
        }
    }
    return false;
}

std::size_t write_runnable_families(char* out, std::size_t capacity) noexcept {
    std::size_t used = 0;
    auto emit = [&](const char* s) {
        const std::size_t len = std::strlen(s);
        if (out != nullptr && used + len <= capacity) {
            std::memcpy(out + used, s, len);
        }
        used += len;
    };
    for (const auto& b : kModelBindings) {
        if (module::get(b.module_id) != nullptr && is_runnable_module(module::get(b.module_id))) {
            if (used != 0) emit("\n");
            emit(b.family_arch);
        }
    }
    if (used == 0) return 0;
    if (out != nullptr && used < capacity) out[used] = '\0';
    return used;
}

const ModuleInterface* select_root_model(int argc, char** argv,
                                         char* error, std::size_t error_bytes) noexcept {
    const char* env = std::getenv("STRATA_MODEL_MODULE");
    const char* want = requested_module_id(argc, argv);
    if (want == nullptr || want[0] == '\0') want = env;
    if (want != nullptr && want[0] != '\0') {
        // --model 同时接受模块 id（如 qwen4）与 GGUF 模型族架构名（如 qwen4exp）。
        const ModuleInterface* m = nullptr;
        for (const auto& b : kModelBindings) {
            if (std::strcmp(b.module_id, want) == 0 || std::strcmp(b.family_arch, want) == 0) {
                m = module::get(b.module_id);
                break;
            }
        }
        if (m == nullptr) m = module::get(want);
        if (m == nullptr) {
            set_error(error, error_bytes, "root model module is not linked");
            return nullptr;
        }
        if (!is_runnable_module(m)) {
            set_error(error, error_bytes, "module does not expose a runnable root model interface");
            return nullptr;
        }
        return m;
    }
    const std::size_t n = runnable_model_count();
    if (n == 1) return module::get(runnable_model_id(0));
    if (n == 0) {
        set_error(error, error_bytes, "no runnable root model module is linked");
        return nullptr;
    }
    set_error(error, error_bytes, "multiple root models linked; specify --model <id> or STRATA_MODEL_MODULE");
    return nullptr;
}

int run_root_model(int argc, char** argv) noexcept {
    using namespace module;
    char err[256] = {};
    const ModuleInterface* model = select_root_model(argc, argv, err, sizeof err);
    if (model == nullptr) {
        std::fprintf(stderr, "strata: %s\n", err);
        return 1;
    }
    module::HostServices host{};   // 默认注入通用基础设施表；设备差异由 ACE 运行时屏蔽
    module::CreateArgs cargs;
    cargs.host = &host;
    module::CreateResult inst = model->create(cargs);
    if (inst.status != module::kOk || inst.instance == nullptr) {
        std::fprintf(stderr, "strata: failed to create root model '%s': %s\n",
                     model->describe().id, inst.error);
        return 1;
    }
    // --model 是框架级选择参数，转发给模型模块前剥离，避免模型私有 CLI 解析器报 unknown argument。
    char* filtered_argv[257];
    std::vector<char*> heap_argv;
    char** run_argv = filtered_argv;
    if (argc > 256) {
        heap_argv.resize(static_cast<std::size_t>(argc) + 1);
        run_argv = heap_argv.data();
    }
    int run_argc = 0;
    for (int i = 0; i < argc; ++i) {
        const char* a = argv[i] ? argv[i] : "";
        if (std::strcmp(a, "--model") == 0) {
            if (i + 1 < argc) ++i;
            continue;
        }
        if (std::strncmp(a, "--model=", 8) == 0) continue;
        run_argv[run_argc++] = argv[i];
    }
    run_argv[run_argc] = nullptr;
    const module::OpId run_op = op_id(model->describe(), kOpRunCli);
    RunCliArgs pa{run_argc, run_argv};
    module::ComputeCall call;
    call.op = run_op;
    call.args = &pa;   // 标准契约：run_cli 参数通过 args 传入
    call.exec = &pa;   // 兼容既有桥接实现
    const std::uint32_t st = model->compute(inst.instance, call);
    model->destroy(inst.instance);
    return st == module::kOk ? 0 : 1;
}

}  // namespace strata::framework

namespace strata {

bool model_family_runs(ModelFamily f) {
    return framework::is_runnable_family_arch(model_family_arch(f));
}

std::string model_family_not_supported(ModelFamily f) {
    if (model_family_runs(f)) return {};
    if (f == ModelFamily::Unknown) return "this is not a model family Strata knows";
    if (f == ModelFamily::Hy4Flash)
        return std::string(model_family_title(f)) + " (architecture '" + model_family_arch(f) +
               "') is not linked into this build; `strata --families` lists what this build runs";
    if (f == ModelFamily::MuseGlimmer)
        return std::string(model_family_title(f)) + " (architecture '" + model_family_arch(f) +
               "') is not linked into this build; `strata --families` lists what this build runs";
    return std::string(model_family_title(f)) + " (architecture '" + model_family_arch(f) +
           "') is not linked into this build; `strata --families` lists what this build runs";
}

std::string model_family_runnable_list() {
    const std::size_t len = framework::write_runnable_families(nullptr, 0);
    std::string out(len, '\0');
    if (len > 0) framework::write_runnable_families(out.data(), out.size());
    if (!out.empty() && out.back() == '\n') out.pop_back();
    return out;
}

}  // namespace strata
