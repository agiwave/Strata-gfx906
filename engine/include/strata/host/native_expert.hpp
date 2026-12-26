// 宿主侧原生专家布局元数据与遗留接口声明。
//
// 数值计算全部由 ACE 内核执行；这里只做 GGUF/原生专家 blob 的几何描述。
// 旧 CPU 计算入口在 ACE-only 构建中不可用。
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "strata/core/geometry.hpp"

namespace strata::kernels::cpu {

constexpr size_t native_act_bytes_for(int64_t n) {
    const size_t q8k = (size_t) (n / 256) * 292, q81 = (size_t) (n / 32) * 36;
    return q8k > q81 ? q8k : q81;
}
inline constexpr size_t kNativeActBytes =
    native_act_bytes_for(strata::core::kCompiledGeometry.n_embd) > 4096
        ? native_act_bytes_for(strata::core::kCompiledGeometry.n_embd)
        : 4096;
inline constexpr size_t kNativeHBytes =
    native_act_bytes_for(strata::core::kCompiledGeometry.n_ff) > 1024
        ? native_act_bytes_for(strata::core::kCompiledGeometry.n_ff)
        : 1024;

enum class NativeArithmetic { Default, WindowInvariant };

/// 一层原生专家 blob 的几何布局（gate/up 与 down 的类型、行字节数与偏移）。
struct NativeFmt {
    int gu_type = -1, d_type = -1;
    int gu_act = -1, d_act = -1;
    int64_t n_embd = 0, n_ff = 0;
    size_t gu_row = 0, d_row = 0;
    size_t up_off = 0, down_off = 0;
    size_t bytes = 0;
    size_t act_bytes = 0, h_bytes = 0;
    size_t tail_off = 0;
    int had_block = 0;
    bool had_gu = false, had_d = false;
    int layer = -1;
    const float* gu_signs = nullptr;
    const float* d_signs = nullptr;
};
constexpr int kNvfp4Type = 40;
constexpr size_t kNvfp4Tail = 16;

bool native_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err);
void native_quant_act(const NativeFmt& f, const float* x, void* dst);
void native_quant_h(const NativeFmt& f, const float* h, void* dst);

// 旧 CPU 专家计算入口（ACE-only 构建中不可用，保留仅为宿主兼容）。
bool i8_cpu_avx512_supported(int gu_type, int d_type) noexcept;
void i8_cpu_avx512_quantize(const float* x, void* dst_q8_1, int K);
void i8_cpu_avx512_expert(int gu_type, int d_type, int n_embd, int n_ff, const uint8_t* blob, size_t gu_row,
                          size_t up_off, size_t down_off, size_t d_row, const void* const* act_q8_1, int nt,
                          float* const* out);
void i8_cpu_avx512_expert_wide(int gu_type, int d_type, int n_embd, int n_ff, const uint8_t* blob, size_t gu_row,
                               size_t up_off, size_t down_off, size_t d_row, const uint8_t* const* act_ptrs,
                               int nt, float* const* out_ptrs);
}  // namespace strata::kernels::cpu
