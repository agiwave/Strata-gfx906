// include/strata/framework/bootstrap.hpp - 模型无关的根模块发现、选择与 CLI 引导。
//
// 框架层不认识任何具体模型：模型族 -> 根模块 id 的映射是一张数据表，
// 根模块通过 ModuleSchema::category == Model 且声明标准 "run_cli" op 自动发现。
// 新增模型只需在 src/modules/<id>/ 定义 STRATA_MODULE_ENTRY 并在映射表加一行。
#pragma once

#include "strata/module/module.hpp"

#include <cstddef>

namespace strata::framework {

// 标准根模型 op 名（所有 Category::Model 模块统一契约）。
inline constexpr const char* kOpRunCli = "run_cli";
inline constexpr const char* kOpPrefill = "prefill";
inline constexpr const char* kOpDecode = "decode";
inline constexpr const char* kOpVerify = "verify";
inline constexpr const char* kOpDraft = "draft";
inline constexpr const char* kOpSample = "sample";

// run_cli 的统一参数契约（与 module::ProgramArgs 同布局）。
using RunCliArgs = module::ProgramArgs;
using RootCliArgs = RunCliArgs;

struct ModelBinding {
    const char* family_arch;   // GGUF general.architecture（如 "qwen4exp"）
    const char* module_id;     // 根计算模块 id（与 src/modules/<id>/ 一致）
    const char* title;         // 面向用户的模型名
};

// 构建期静态映射表（唯一事实源；末项为 nullptr 哨兵）。
const ModelBinding* model_bindings() noexcept;
std::size_t model_binding_count() noexcept;

// 当前二进制实际链接且可运行的 Category::Model 根模块。
std::size_t runnable_model_count() noexcept;
const char* runnable_model_id(std::size_t index) noexcept;
const char* model_arch_for_module(const char* module_id) noexcept;
const char* model_title_for_module(const char* module_id) noexcept;
bool is_runnable_family_arch(const char* arch) noexcept;

// 把当前构建支持的架构串写入 out（每行一个，返回所需长度；capacity=0 可用于探测）。
std::size_t write_runnable_families(char* out, std::size_t capacity) noexcept;

// 按 --model <id> / --model=<id> / STRATA_MODEL_MODULE 选择根模块；
// 未指定时若恰有一个可运行根模型则自动选中。错误写入 error（可为空）。
const module::ModuleInterface* select_root_model(int argc, char** argv,
                                                 char* error = nullptr,
                                                 std::size_t error_bytes = 0) noexcept;

// 框架级 main 实现：选择根模型 -> create（注入 HostServices）-> run_cli -> destroy。
int run_root_model(int argc, char** argv) noexcept;

}  // namespace strata::framework
