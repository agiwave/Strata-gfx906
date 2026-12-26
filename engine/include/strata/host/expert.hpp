// 宿主侧遗留 CPU 专家接口声明。
//
// Qwen4 的数值计算全部由 ACE 内核执行；本头文件仅保留宿主代码仍引用的数据结构与接口。
// 这些 CPU 入口在 ACE-only 构建中不可用（实现会明确报错），不要在此基础上恢复 native CPU 内核。
#pragma once

#include "strata/core/geometry.hpp"

#include <cstdint>
#include <cstddef>

namespace strata::kernels::cpu {

inline constexpr int H = strata::core::kCompiledGeometry.n_embd;
inline constexpr int FF = strata::core::kCompiledGeometry.n_ff;
inline constexpr int NE = strata::core::kCompiledGeometry.n_expert;
static_assert(H == strata::core::kCompiledGeometry.n_embd && FF == strata::core::kCompiledGeometry.n_ff,
              "host expert geometry must match core/geometry.hpp");
inline constexpr int QK = 64;
inline constexpr int QKA = 32;
inline constexpr int BB = 18;
inline constexpr int MAXC = H / QKA;
inline constexpr int ROW_GU = H * 2 / 8;
inline constexpr int ROW_D = FF * 2 / 8;
inline constexpr int SC_GU = H / QK;
inline constexpr int SC_D = FF / QK;
inline constexpr size_t BLOB = 3ull * (H * FF * BB / QK);
inline constexpr size_t O_GU_CODES = 0;
inline constexpr size_t O_D_CODES = 2ull * FF * ROW_GU;
inline constexpr size_t O_GU_SCALES = O_D_CODES + 1ull * H * ROW_D;
inline constexpr size_t O_D_SCALES = O_GU_SCALES + 2ull * FF * SC_GU * 2;

/// 遗留 CPU 量化激活布局（仅用于宿主数据结构与兼容接口，不执行 native 计算）。
struct ActQ {
    alignas(64) int8_t q[H];
    float scale[MAXC];
    int32_t sum[MAXC];
    float hx[MAXC];
    int nchunks;
    alignas(32) int8_t qp[H];
    alignas(32) int32_t psum[H / 16];
    alignas(32) float pscale[H / 16];
    int bp_pairs = 0;
};

struct ExpertScratch {
    ActQ a1;
    ActQ a2;
    alignas(64) float ff[FF];
};

struct CpuFeatures {
    bool avx512f = false;
    bool avx512bw = false;
    bool avx512vl = false;
    bool avx512_vnni = false;
    bool avx512_vbmi = false;
    bool usable() const { return avx512f && avx512bw && avx512vl && avx512_vnni && avx512_vbmi; }
    const char* reason() const;
};

CpuFeatures cpu_features();
void cpu_require_expert_support();
void expert_set_oracle_q8_0(bool enabled);
bool expert_oracle_q8_0_enabled();

inline constexpr int MAXT = 8;
struct ExpertScratchMulti {
    ActQ a2[MAXT];
    alignas(64) float ff[MAXT][FF];
    ExpertScratch single;
};

// 以下入口在 ACE-only 构建中明确不可用；保留声明以便宿主旧路径可编译/链接。
void act_quant_q8_1(const float* x, int n, ActQ& a);
void act_quant_q8_1_avx1(const float* x, int n, ActQ& a);
void act_quant_q8_1_avx2(const float* x, int n, ActQ& a);

void q2_0_gguf_rows_multi(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt,
                          float* const* out, int r0, int r1);
void q2_0_gguf_rows_multi_avx2(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt,
                               float* const* out, int r0, int r1);
void q2_0_gguf_rows_multi_avx2_legacy(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt,
                                      float* const* out, int r0, int r1);
void q2_0_gguf_rows_multi_avx1(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt,
                               float* const* out, int r0, int r1);
void q2_0_gguf_rows_multi_avx1_legacy(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt,
                                      float* const* out, int r0, int r1);

}  // namespace strata::kernels::cpu
