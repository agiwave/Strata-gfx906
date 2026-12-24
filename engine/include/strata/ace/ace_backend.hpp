#pragma once

// strata/ace/ace_backend.hpp - 一等 AgierCompute (ACE) 计算后端接入层。
//
// 与 cuda/hip/metal 一样，本后端由 CMake 开关 STRATA_ENABLE_ACE 控制（默认 OFF）；
// 编译期 STRATA_WITH_ACE=1 时：
//   - 链接层 -Wl,--wrap=hipLaunchKernel 把 Strata 全部原生 GPU 内核启动统一
//     重定向到 ACE 网关（ace_gateway_launch），ACE 完整接管计算后端任务，
//     无需改动任何 .cu 源码；
//   - 网关统一持有 ACE 设备与零拷贝包装的宿主原生流（owned=0），可与
//     HIP/CUDA graph capture 和现有缓冲池无缝共存；
//   - 已迁移热算子走 ACE_KERNEL，其余已调优 AOT 内核经原生实现直通，
//     性能零回退。
//
// 运行期环境变量：
//   STRATA_ACE_BACKEND=hip|cuda      指定 ACE 设备后端（默认按构建自动选择）
//   STRATA_ACE=1 / STRATA_ACE_OPS=... 可选启用单算子 ACE_KERNEL 分派（parity/A-B）
//   STRATA_ACE_GATEWAY_DEBUG=1       打印网关诊断信息
#include <cstddef>
#include <cstdint>

namespace strata::ace {

/// 编译期编入了 ACE 后端且运行期初始化成功
bool enabled();
/// 某个可选单算子 ACE_KERNEL 分派是否被允许（"gdn" / "moe" / "gemv"）
bool op_enabled(const char* op);
/// 初始化/绑定 ACE 设备与统一网关（按 STRATA_ACE_BACKEND 或构建自动推断），失败返回 false
bool init();
/// 最近一次 ACE 错误的说明（供诊断）
const char* last_error();

/// 统一网关启动统计：launches = ace_kernels + native_kernels
void gateway_stats(unsigned long long* launches,
                   unsigned long long* ace_kernels,
                   unsigned long long* native_kernels);

/// GDN 递推 + 输出归一化；返回 false 表示未启用或不适用，调用方须回退 Strata 原生路径
bool gdn_step_norm_multi(float* state, const float* h, int conv_channels, const float* gate,
                         const float* beta, const float* z, const float* gamma, float eps,
                         float* y, int h_k, int h_v, int n_tok, const int32_t* n_keep,
                         void* stream, int t_out_begin, void* xq_out);

/// GGUF 量化 GEMV (Q8_1 激活)；支持 Q8_0 等已接入格式
bool native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                 int n_in, int n_out, int ncols, void* stream);

/// 直接取用 agierCompute 已通过 Qwen4_Kernel_Test 的 ACE_KERNEL 句柄（不重写内核）。
/// name 为 q4_rmsnorm / q4_rope / q4_swiglu / q4_gemv_gguf_4rows /
/// q4_moe_gate_up_i8 / q4_attention_flash_half64 / q4_gdn_step 等公共头中的内核名；
/// 未编入或未找到时返回 nullptr。调用方按公共头注释的 ABI 准备参数与启动配置。
const void* qwen4_kernel(const char* name);

} // namespace strata::ace
