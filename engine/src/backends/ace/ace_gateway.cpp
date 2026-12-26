// src/backends/ace/ace_gateway.cpp - Strata 计算后端的链接层接管桥接（策略全部在 Strata 侧）。
//
// Strata 的 HIP 内核启动在 libstrata_kernels.a 中全部收敛到单一符号 hipLaunchKernel
// （全部 <<<...>>> 不改动一行源码）。构建期给所有链接单元加
//   -Wl,--wrap=hipLaunchKernel
// 后，链接器把对该符号的引用重定向到 __wrap_hipLaunchKernel。
//
// 本文件是 Strata 自己的接入策略，agierCompute 作为通用计算框架不含任何
// hook / 网关 / 独占概念：
//   - Strata 维护「已迁移为 ACE_KERNEL 的 native_func -> ACE_KERNEL」映射表；
//   - 独占模式 (STRATA_ACE_KERNELS_ONLY=1)：只放行已登记的 ACE_KERNEL 启动，
//     未迁移的内核直接拒绝（打印 demangle 符号名），绝不执行 Strata 原有 .cu 内核；
//   - 诊断模式（默认）：统计已迁移/未迁移启动次数与 TOP 热点，输出覆盖率，
//     用于精确度量移植进度、指导逐批移植。
//
// 本文件直接编入 strata_kernels，保证每个链接 strata_kernels 的可执行文件
// 都自带 __wrap_hipLaunchKernel；不反向依赖 strata_ace，避免静态库循环依赖。
#include "ace.h"
#include "ace_runtime.h"
#include "strata/core/geometry.hpp"
#include "strata/core/arch_defaults.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/verify_kernels.hpp"  // GdnGroups（第六批 GDN groups 适配器的第 16 参布局）
#include "strata/kernels/mrope.hpp"         // RopeTab（9i rope 按值参数布局）
#include "strata/kernels/native_qsa_indexer.hpp" // QsaIndexerLayers（append_layers 适配）
#include "strata/kernels/sampler.hpp" // SamplerParams（sampler_greedy 迁移）
#include "strata/kernels/kv_stream.hpp" // KvHostPools（prefill kv_append 迁移）
#include "strata/kernels/qsa_decode_attn.hpp"  // QsaAttnPools（9t QSA 16-bit append / attn）
#include <hip/hip_runtime.h>

#include <string>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <atomic>
#include <vector>
#include <deque>
#include <algorithm>
#include <chrono>
#include <mutex>
#include <unordered_map>
#include <time.h>
#include <unistd.h>
#include <signal.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <elf.h>
#include <dlfcn.h>
#include <cxxabi.h>

extern "C" {
const void* strata_ace_gdn_native_func(int all_out);
void strata_ace_kernels_devlib_pullin(void);
ace_kernel_t strata_ace_get_gdn_step_norm_multi(void);
ace_kernel_t strata_ace_get_gdn_step_norm_groups(void);
ace_kernel_t strata_ace_get_gdn_conv_l2(void);
ace_kernel_t strata_ace_get_gdn_ab(void);
ace_kernel_t strata_ace_get_gdn_gates4(void);
ace_kernel_t strata_ace_get_gdn_conv_pre(void);
ace_kernel_t strata_ace_get_gdn_l2_pre(void);
ace_kernel_t strata_ace_get_gdn_rec_quad_pp(void);
ace_kernel_t strata_ace_get_gdn_out_norm_loop(void);
ace_kernel_t strata_ace_get_rdna2_f16_to_f32(void);
ace_kernel_t strata_ace_get_rdna2_bf16_to_f32(void);
ace_kernel_t strata_ace_get_swiglu_entries(void);
ace_kernel_t strata_ace_get_copy_i32(void);
ace_kernel_t strata_ace_get_quantize_q8_1(void);
ace_kernel_t strata_ace_get_quantize_q8_1_i32(void);
ace_kernel_t strata_ace_get_gate(void);
ace_kernel_t strata_ace_get_sigmoid_scale_rows_vec4(void);
ace_kernel_t strata_ace_get_broadcast(void);
ace_kernel_t strata_ace_get_post(void);
ace_kernel_t strata_ace_get_swiglu_il(void);
ace_kernel_t strata_ace_get_native_swiglu_quantize_q8_1(void);
ace_kernel_t strata_ace_get_swiglu_q8_1_entries(void);
ace_kernel_t strata_ace_get_dequant_q8_0_packed_h16(void);
ace_kernel_t strata_ace_get_ace_q8p_wave_nc1_l2(void);
ace_kernel_t strata_ace_get_ace_q8p_wave_nc2_l2(void);
ace_kernel_t strata_ace_get_ace_q8p_wave_nc3_l2(void);
ace_kernel_t strata_ace_get_ace_q8p_wave_nc4_l2(void);
ace_kernel_t strata_ace_get_ace_q8p_wave_nc5_l2(void);
ace_kernel_t strata_ace_get_ace_q8p_wave_nc6_l2(void);
ace_kernel_t strata_ace_get_ace_q8p_wave_nc7_l2(void);
ace_kernel_t strata_ace_get_ace_q8p_wave_nc8_l2(void);
ace_kernel_t strata_ace_get_ace_q8p_wave_nc1_l4(void);
ace_kernel_t strata_ace_get_ace_q8p_wave_nc2_l4(void);
ace_kernel_t strata_ace_get_ace_q8p_wave_nc3_l4(void);
ace_kernel_t strata_ace_get_ace_q8p_wave_nc4_l4(void);
ace_kernel_t strata_ace_get_ace_q8p_wave_nc5_l4(void);
ace_kernel_t strata_ace_get_ace_q8p_wave_nc6_l4(void);
ace_kernel_t strata_ace_get_ace_q8p_wave_nc7_l4(void);
ace_kernel_t strata_ace_get_ace_q8p_wave_nc8_l4(void);
ace_kernel_t strata_ace_get_q8p_smem_nc2_l2(void);
ace_kernel_t strata_ace_get_q8p_smem_nc3_l2(void);
ace_kernel_t strata_ace_get_q8p_smem_nc4_l2(void);
ace_kernel_t strata_ace_get_q8p_smem_nc5_l2(void);
ace_kernel_t strata_ace_get_q8p_smem_nc6_l2(void);
ace_kernel_t strata_ace_get_q8p_smem_nc7_l2(void);
ace_kernel_t strata_ace_get_q8p_smem_nc8_l2(void);
ace_kernel_t strata_ace_get_q8p_smem_nc2_l4(void);
ace_kernel_t strata_ace_get_q8p_smem_nc3_l4(void);
ace_kernel_t strata_ace_get_q8p_smem_nc4_l4(void);
ace_kernel_t strata_ace_get_q8p_smem_nc5_l4(void);
ace_kernel_t strata_ace_get_q8p_smem_nc6_l4(void);
ace_kernel_t strata_ace_get_q8p_smem_nc7_l4(void);
ace_kernel_t strata_ace_get_q8p_smem_nc8_l4(void);
/* 9x：Q8_0 native_mmvq_wave 7-column (SmallTraits<Q80Block,8>) */
ace_kernel_t strata_ace_get_mmvq_wave_q80_nc7_r1(void);
ace_kernel_t strata_ace_get_gr_norm_split_fast(void);
ace_kernel_t strata_ace_get_gr_norm_fast(void);
ace_kernel_t strata_ace_get_gr_down_multi(void);
ace_kernel_t strata_ace_get_gr_down_staged(void);
ace_kernel_t strata_ace_get_gr_down_single(void);
ace_kernel_t strata_ace_get_gr_up_single(void);
ace_kernel_t strata_ace_get_embed_rows(void);
ace_kernel_t strata_ace_get_gr_up_fast(void);
ace_kernel_t strata_ace_get_gr_down_split(void);
ace_kernel_t strata_ace_get_gr_down_finish(void);
ace_kernel_t strata_ace_get_native_gu_kq(void);
ace_kernel_t strata_ace_get_native_down_kq(void);
ace_kernel_t strata_ace_get_native_down_multi_kq(void);
ace_kernel_t strata_ace_get_native_gu_iq4xs(void);
ace_kernel_t strata_ace_get_native_down_lds_kq(void);
ace_kernel_t strata_ace_get_native_gu_q4k(void);
ace_kernel_t strata_ace_get_native_gu_q5k(void);
ace_kernel_t strata_ace_get_native_down_lds_q4k(void);
ace_kernel_t strata_ace_get_native_down_lds_q5k(void);
ace_kernel_t strata_ace_get_native_down_lds_q6k(void);
ace_kernel_t strata_ace_get_gr_down_silu(void);
ace_kernel_t strata_ace_get_gr_pre_gated_fused(void);
ace_kernel_t strata_ace_get_gr_pre_gated_plain(void);
ace_kernel_t strata_ace_get_gr_post_multi(void);
/* 9a：MoE decode / PLE / 路由 / bf16 GEMV 族（q4_lite 几何烘入 + filter 校验） */
ace_kernel_t strata_ace_get_moe_hist_advance(void);
ace_kernel_t strata_ace_get_moe_gather_rows16(void);
ace_kernel_t strata_ace_get_moe_gate_attn(void);
ace_kernel_t strata_ace_get_moe_swiglu_pair4(void);
ace_kernel_t strata_ace_get_ple_conv_residual(void);
ace_kernel_t strata_ace_get_ple_gate(void);
ace_kernel_t strata_ace_get_ple_rms_rep(void);
ace_kernel_t strata_ace_get_gr_rms_norm_w1024(void);
ace_kernel_t strata_ace_get_qsa_norm256(void);
ace_kernel_t strata_ace_get_moe_combine_vec4(void);
ace_kernel_t strata_ace_get_moe_combine4(void);
ace_kernel_t strata_ace_get_route_top8(void);
ace_kernel_t strata_ace_get_route_topk_w64(void);
ace_kernel_t strata_ace_get_bf16_mmvf256(void);
/* 9b：TQP-149 down_multi + i8_put_record */
ace_kernel_t strata_ace_get_native_down_multi_tq(void);
ace_kernel_t strata_ace_get_i8_put_record(void);
/* 9b：bf16_f32_mmvf_multi<256,2,true,false>（NT=2 多 token GEMV） */
ace_kernel_t strata_ace_get_bf16_mmvf_multi256_nt2(void);
ace_kernel_t strata_ace_get_bf16_mmvf_multi256_nt3(void);
ace_kernel_t strata_ace_get_bf16_mmvf_multi256_nt4(void);
ace_kernel_t strata_ace_get_bf16_mmvf_multi256_nt5(void);
ace_kernel_t strata_ace_get_bf16_mmvf_multi256_nt6(void);
ace_kernel_t strata_ace_get_mmvq_wave_q80_nc1_r1(void);
ace_kernel_t strata_ace_get_mmvq_wave_q80_nc2_r1(void);
ace_kernel_t strata_ace_get_mmvq_wave_q80_nc3_r1(void);
ace_kernel_t strata_ace_get_mmvq_wave_q80_nc4_r1(void);
ace_kernel_t strata_ace_get_mmvq_wave_q80_nc5_r1(void);
ace_kernel_t strata_ace_get_mmvq_wave_q80_nc6_r1(void);
ace_kernel_t strata_ace_get_mmvq_wave_q80_nc8_r1(void);
/* 9b：QSA block_scores_kernel */
ace_kernel_t strata_ace_get_block_scores(void);
/* 9b：QSA block_scores_multi_kernel */
ace_kernel_t strata_ace_get_block_scores_multi(void);
/* 9b：QSA block_topk_reg_kernel<33> */
ace_kernel_t strata_ace_get_block_topk_reg33(void);
/* 9b：QSA block_topk_kernel */
ace_kernel_t strata_ace_get_block_topk(void);
ace_kernel_t strata_ace_get_block_topk_wide(void);
/* 9c：KV append int8 量化（kv_append_q8_kernel<false/true>） */
ace_kernel_t strata_ace_get_kv_append_q8(void);
/* 9c：KV gather int8 反量化（kv_gather_q8_kernel） */
ace_kernel_t strata_ace_get_kv_gather_q8(void);
/* 9c：QSA indexer_key_append_kernel */
ace_kernel_t strata_ace_get_indexer_key_append(void);
/* 9t：QSA kv_append 16-bit 与 decode attention */
ace_kernel_t strata_ace_get_qsa_kv_append16(void);
ace_kernel_t strata_ace_get_qsa_kv_append_steps16(void);
ace_kernel_t strata_ace_get_qsa_attn_chunk_f16(void);
ace_kernel_t strata_ace_get_qsa_attn_chunk_q8(void);
ace_kernel_t strata_ace_get_qsa_attn_merge(void);
ace_kernel_t strata_ace_get_kv_resolve(void);
ace_kernel_t strata_ace_get_kv_copy(void);
ace_kernel_t strata_ace_get_kv_reset(void);
ace_kernel_t strata_ace_get_prefill_gdn_conv_hist(void);
ace_kernel_t strata_ace_get_prefill_gdn_conv_l2(void);
ace_kernel_t strata_ace_get_iota_pos(void);
ace_kernel_t strata_ace_get_i8_t12_gu0_tm2_nr0(void);
ace_kernel_t strata_ace_get_i8_t12_gu0_tm2_nr1(void);
ace_kernel_t strata_ace_get_i8_t12_gu0_tm3_nr0(void);
ace_kernel_t strata_ace_get_i8_t12_gu0_tm3_nr1(void);
ace_kernel_t strata_ace_get_i8_t12_gu0_tm4_nr0(void);
ace_kernel_t strata_ace_get_i8_t12_gu0_tm4_nr1(void);
ace_kernel_t strata_ace_get_i8_t12_gu1_tm2_nr0(void);
ace_kernel_t strata_ace_get_i8_t12_gu1_tm2_nr1(void);
ace_kernel_t strata_ace_get_i8_t12_gu1_tm3_nr0(void);
ace_kernel_t strata_ace_get_i8_t12_gu1_tm3_nr1(void);
ace_kernel_t strata_ace_get_i8_t12_gu1_tm4_nr0(void);
ace_kernel_t strata_ace_get_i8_t12_gu1_tm4_nr1(void);
ace_kernel_t strata_ace_get_i8_t13_gu0_tm2_nr0(void);
ace_kernel_t strata_ace_get_i8_t13_gu0_tm2_nr1(void);
ace_kernel_t strata_ace_get_i8_t13_gu0_tm3_nr0(void);
ace_kernel_t strata_ace_get_i8_t13_gu0_tm3_nr1(void);
ace_kernel_t strata_ace_get_i8_t13_gu0_tm4_nr0(void);
ace_kernel_t strata_ace_get_i8_t13_gu0_tm4_nr1(void);
ace_kernel_t strata_ace_get_i8_t13_gu1_tm2_nr0(void);
ace_kernel_t strata_ace_get_i8_t13_gu1_tm2_nr1(void);
ace_kernel_t strata_ace_get_i8_t13_gu1_tm3_nr0(void);
ace_kernel_t strata_ace_get_i8_t13_gu1_tm3_nr1(void);
ace_kernel_t strata_ace_get_i8_t13_gu1_tm4_nr0(void);
ace_kernel_t strata_ace_get_i8_t13_gu1_tm4_nr1(void);
ace_kernel_t strata_ace_get_i8_t14_gu0_tm2_nr0(void);
ace_kernel_t strata_ace_get_i8_t14_gu0_tm2_nr1(void);
ace_kernel_t strata_ace_get_i8_t14_gu0_tm3_nr0(void);
ace_kernel_t strata_ace_get_i8_t14_gu0_tm3_nr1(void);
ace_kernel_t strata_ace_get_i8_t14_gu0_tm4_nr0(void);
ace_kernel_t strata_ace_get_i8_t14_gu0_tm4_nr1(void);
ace_kernel_t strata_ace_get_i8_t14_gu1_tm2_nr0(void);
ace_kernel_t strata_ace_get_i8_t14_gu1_tm2_nr1(void);
ace_kernel_t strata_ace_get_i8_t14_gu1_tm3_nr0(void);
ace_kernel_t strata_ace_get_i8_t14_gu1_tm3_nr1(void);
ace_kernel_t strata_ace_get_i8_t14_gu1_tm4_nr0(void);
ace_kernel_t strata_ace_get_i8_t14_gu1_tm4_nr1(void);
ace_kernel_t strata_ace_get_i8_t23_gu0_tm2_nr0(void);
ace_kernel_t strata_ace_get_i8_t23_gu0_tm2_nr1(void);
ace_kernel_t strata_ace_get_i8_t23_gu0_tm3_nr0(void);
ace_kernel_t strata_ace_get_i8_t23_gu0_tm3_nr1(void);
ace_kernel_t strata_ace_get_i8_t23_gu0_tm4_nr0(void);
ace_kernel_t strata_ace_get_i8_t23_gu0_tm4_nr1(void);
ace_kernel_t strata_ace_get_i8_t23_gu1_tm2_nr0(void);
ace_kernel_t strata_ace_get_i8_t23_gu1_tm2_nr1(void);
ace_kernel_t strata_ace_get_i8_t23_gu1_tm3_nr0(void);
ace_kernel_t strata_ace_get_i8_t23_gu1_tm3_nr1(void);
ace_kernel_t strata_ace_get_i8_t23_gu1_tm4_nr0(void);
ace_kernel_t strata_ace_get_i8_t23_gu1_tm4_nr1(void);
ace_kernel_t strata_ace_get_i8b_t12_gu0(void);
ace_kernel_t strata_ace_get_i8b_t12_gu1(void);
ace_kernel_t strata_ace_get_i8b_t13_gu0(void);
ace_kernel_t strata_ace_get_i8b_t13_gu1(void);
ace_kernel_t strata_ace_get_i8b_t14_gu0(void);
ace_kernel_t strata_ace_get_i8b_t14_gu1(void);
ace_kernel_t strata_ace_get_i8b_t23_gu0(void);
ace_kernel_t strata_ace_get_i8b_t23_gu1(void);
/* 9d：dflash2 gemm_rows_kernel<4,1,8> / <4,4,4> */
ace_kernel_t strata_ace_get_df2_gemm_rows_r1(void);
ace_kernel_t strata_ace_get_df2_gemm_rows_r4(void);
/* 9e：dflash2 conv_quant_kernel / conv_rms_quant_kernel */
ace_kernel_t strata_ace_get_conv_quant(void);
ace_kernel_t strata_ace_get_conv_rms_quant(void);
/* 9g：dflash2 q8_tile / swiglu_quant / quant_rows / rms_quant */
ace_kernel_t strata_ace_get_q8_tile(void);
ace_kernel_t strata_ace_get_df2_swiglu_quant(void);
ace_kernel_t strata_ace_get_df2_quant_rows(void);
ace_kernel_t strata_ace_get_df2_rms_quant(void);
ace_kernel_t strata_ace_get_norm_rope_qk(void);
ace_kernel_t strata_ace_get_kv_ring(void);
ace_kernel_t strata_ace_get_attn_merge(void);
ace_kernel_t strata_ace_get_attn_part(void);
ace_kernel_t strata_ace_get_bf16_mmvf_multi256_nt8(void);
ace_kernel_t strata_ace_get_resident_plan(void);
ace_kernel_t strata_ace_get_apply_rope(void);
ace_kernel_t strata_ace_get_rms_rope_rows(void);
ace_kernel_t strata_ace_get_copy_from_mapped(void);
ace_kernel_t strata_ace_get_copy_i32_from_mapped(void);
ace_kernel_t strata_ace_get_rope_inv(void);
ace_kernel_t strata_ace_get_rope_table_inv(void);
ace_kernel_t strata_ace_get_tap_rows(void);
ace_kernel_t strata_ace_get_copy_rows_strided(void);
ace_kernel_t strata_ace_get_copy_indexed(void);
ace_kernel_t strata_ace_get_gather_rows_u4(void);
ace_kernel_t strata_ace_get_wait_flag_ge(void);
ace_kernel_t strata_ace_get_logits_nonfinite(void);
ace_kernel_t strata_ace_get_iota(void);
ace_kernel_t strata_ace_get_broadcast_streams(void);
ace_kernel_t strata_ace_get_broadcast_batch(void);
ace_kernel_t strata_ace_get_history_batch(void);
ace_kernel_t strata_ace_get_gr_broadcast(void);
ace_kernel_t strata_ace_get_gr_write(void);
ace_kernel_t strata_ace_get_gr_norm_rs(void);
ace_kernel_t strata_ace_get_to_bf16(void);
ace_kernel_t strata_ace_get_append_tail(void);
ace_kernel_t strata_ace_get_append(void);
ace_kernel_t strata_ace_get_append_first(void);
ace_kernel_t strata_ace_get_append_blocks(void);
ace_kernel_t strata_ace_get_append_layers(void);
ace_kernel_t strata_ace_get_prefill_kv_append(void);
ace_kernel_t strata_ace_get_sampler_greedy(void);
ace_kernel_t strata_ace_get_i8_tiles(void);
ace_kernel_t strata_ace_get_i8_quantize(void);
ace_kernel_t strata_ace_get_select_walk(void);
/* 9l：dequant_flat / dequant_gu 的 Q4_K/Q5_K/Q6_K/IQ4_XS 反量化 */
ace_kernel_t strata_ace_get_dequant_flat_h16(void);
ace_kernel_t strata_ace_get_dequant_gu_h16(void);
/* 9m：prompt_f16 变体选择由 strata_ace_get_to_bf16/get_gr_norm_rs 内部完成；其余尾部内核 */
ace_kernel_t strata_ace_get_q8p_repack(void);
ace_kernel_t strata_ace_get_conv_residual_batch(void);
ace_kernel_t strata_ace_get_gdn_conv_commit_layers(void);
ace_kernel_t strata_ace_get_gdn_step_commit_layers_hi(void);
ace_kernel_t strata_ace_get_sampler_greedy(void);
/* 9n：dflash2 topk_part / topk_merge / select_pair<Q4> */
ace_kernel_t strata_ace_get_df2_topk_part(void);
ace_kernel_t strata_ace_get_df2_topk_merge(void);
ace_kernel_t strata_ace_get_df2_select_pair_q4(void);
/* 9f：prefill 超连接族（gr_silu4 / gr_mix_r / gr_write_norm_rs） */
ace_kernel_t strata_ace_get_gr_silu4(void);
ace_kernel_t strata_ace_get_gr_mix_r(void);
ace_kernel_t strata_ace_get_gr_write_norm_rs(void);
}

#ifndef STRATA_ACE_BACKEND_DEFAULT
#define STRATA_ACE_BACKEND_DEFAULT "hip"
#endif
#ifndef STRATA_ACE_BACKEND_DIR
#define STRATA_ACE_BACKEND_DIR ""
#endif

extern "C" {
hipError_t __real_hipLaunchKernel(const void* function_address, dim3 numBlocks, dim3 dimBlocks,
                                  void** args, size_t sharedMemBytes, hipStream_t stream);
hipError_t __wrap_hipLaunchKernel(const void* function_address, dim3 numBlocks, dim3 dimBlocks,
                                  void** args, size_t sharedMemBytes, hipStream_t stream);
}

namespace {

bool g_profile = false;
bool g_kernels_only = false;
struct profile_entry_t { const void* func; std::atomic<unsigned long long> count; };
constexpr int PROFILE_CAP = 4096;
profile_entry_t g_profile_tab[PROFILE_CAP];
std::atomic<int> g_profile_used{0};

/* Strata 自有迁移表：已迁移为 ACE_KERNEL 的 native_func -> 兼容性判定。
 * 与 ACE 核心的 ace_gateway_register_kernel 同步登记，供独占门禁判定。 */
struct migrated_entry_t {
    const void* native_func;
    ace_gateway_filter_fn filter;
};
constexpr int MIGRATED_CAP = 512;
migrated_entry_t g_migrated[MIGRATED_CAP];
int g_migrated_count = 0;
/* 地址 -> g_migrated 下标：启动阶段登记完成后只读，避免每次启动线性扫描整张迁移表 */
std::unordered_map<const void*, int> g_migrated_index;

std::atomic<unsigned long long> g_launches{0};
std::atomic<unsigned long long> g_migrated_launches{0};
std::atomic<unsigned long long> g_blocked_launches{0};

void* g_exe_base = nullptr;

void profile_record(const void* func) {
    g_launches.fetch_add(1, std::memory_order_relaxed);
    if (!g_profile || !func) return;
    for (int i = 0; i < g_profile_used.load(std::memory_order_relaxed); ++i) {
        if (g_profile_tab[i].func == func) {
            g_profile_tab[i].count.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
    int slot = g_profile_used.fetch_add(1, std::memory_order_relaxed);
    if (slot < PROFILE_CAP) {
        g_profile_tab[slot].func = func;
        g_profile_tab[slot].count.store(1, std::memory_order_relaxed);
    }
}

bool is_migrated(const void* func, const size_t grid[3], const size_t block[3],
                 void** args, size_t shared_mem, void* stream) {
    if (!func) return false;
    auto it = g_migrated_index.find(func);
    if (it == g_migrated_index.end()) return false;
    const migrated_entry_t& e = g_migrated[it->second];
    return !e.filter || e.filter(func, grid, block, args, shared_mem, stream);
}

/* 自身 ELF .symtab 的符号索引（内核句柄是 STT_OBJECT 的 __global__ 描述符）。
 * 缓存一份符号名字符串，供按名解析迁移目标与按地址反查热点/拒绝符号。 */
struct elf_sym_t { unsigned long long value; const char* name; };
std::deque<std::string> g_sym_strings;
std::vector<elf_sym_t> g_kernel_syms;   /* STT_OBJECT 且已定义（内核句柄），按 value 升序 */
bool g_symtab_loaded = false;
/* 内核地址 -> 已反修饰名缓存（进程生命周期只增长；启动热点路径不再重复 demangle） */
std::mutex g_demangle_mu;
std::unordered_map<const void*, const char*> g_demangle_cache;

void load_symtab() {
    if (g_symtab_loaded || !g_exe_base) return;
    g_symtab_loaded = true;
    int fd = ::open("/proc/self/exe", O_RDONLY);
    if (fd < 0) return;
    struct stat st{};
    if (::fstat(fd, &st) != 0) { ::close(fd); return; }
    void* img = ::mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (img == MAP_FAILED) return;
    const auto* eh = (const Elf64_Ehdr*)img;
    if (eh->e_shoff && eh->e_shentsize == sizeof(Elf64_Shdr)) {
        const auto* shdr = (const Elf64_Shdr*)((char*)img + eh->e_shoff);
        for (int i = 0; i < eh->e_shnum; ++i) {
            if (shdr[i].sh_type != SHT_SYMTAB) continue;
            const auto* syms = (const Elf64_Sym*)((char*)img + shdr[i].sh_offset);
            size_t nsym = shdr[i].sh_size / sizeof(Elf64_Sym);
            const char* stbl = (shdr[i].sh_link < eh->e_shnum)
                ? (const char*)img + shdr[shdr[i].sh_link].sh_offset : nullptr;
            if (!stbl) continue;
            for (size_t j = 0; j < nsym; ++j) {
                if (!syms[j].st_name || syms[j].st_shndx == SHN_UNDEF) continue;
                if (ELF64_ST_TYPE(syms[j].st_info) != STT_OBJECT) continue;
                g_sym_strings.emplace_back(stbl + syms[j].st_name);
                g_kernel_syms.push_back({syms[j].st_value, g_sym_strings.back().c_str()});
            }
        }
    }
    ::munmap(img, (size_t)st.st_size);
    std::sort(g_kernel_syms.begin(), g_kernel_syms.end(),
              [](const elf_sym_t& a, const elf_sym_t& b) { return a.value < b.value; });
}

/* 按 mangled 符号名解析内核句柄地址（运行期 = 加载基址 + st_value）。
 * 新增迁移内核只需在迁移表登记符号名，无需改动任何 .cu 源码或硬编码地址。 */
const void* resolve_kernel_by_name(const char* sym) {
    if (!sym) return nullptr;
    load_symtab();
    for (const auto& e : g_kernel_syms)
        if (std::strcmp(e.name, sym) == 0)
            return (const void*)((uintptr_t)g_exe_base + e.value);
    return nullptr;
}

const char* demangle_name(const void* addr) {
    if (!addr) return "<unknown>";
    /* 热点路径：每个线程记住最近一次查询，连续启动同一内核时不碰锁与哈希表 */
    static thread_local const void* tl_addr = nullptr;
    static thread_local const char* tl_name = nullptr;
    if (addr == tl_addr && tl_name) return tl_name;
    const char* result = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_demangle_mu);
        auto it = g_demangle_cache.find(addr);
        if (it != g_demangle_cache.end()) result = it->second;
    }
    if (!result) {
        const char* mangled = nullptr;
        if (g_exe_base) {
            load_symtab();
            unsigned long long off = (unsigned long long)((uintptr_t)addr - (uintptr_t)g_exe_base);
            auto it = std::lower_bound(g_kernel_syms.begin(), g_kernel_syms.end(), off,
                                       [](const elf_sym_t& e, unsigned long long v) { return e.value < v; });
            if (it != g_kernel_syms.end() && it->value == off) mangled = it->name;
        }
        if (!mangled) {
            Dl_info info;
            if (dladdr(addr, &info) && info.dli_sname) mangled = info.dli_sname;
        }
        if (!mangled) return "<unknown>";
        int st = 0;
        char* dem = abi::__cxa_demangle(mangled, nullptr, nullptr, &st);
        result = (st == 0 && dem) ? dem : mangled;
        std::lock_guard<std::mutex> lock(g_demangle_mu);
        g_demangle_cache.emplace(addr, result);
    }
    tl_addr = addr;
    tl_name = result;
    return result;
}

void coverage_dump() {
    unsigned long long total = g_launches.load();
    unsigned long long mig = g_migrated_launches.load();
    unsigned long long blk = g_blocked_launches.load();
    double pct = total ? 100.0 * (double)mig / (double)total : 0.0;
    std::fprintf(stderr, "[ACE gate] launches=%llu ace_kernel=%llu (%.2f%%) blocked=%llu "
                         "migrated_funcs=%d mode=%s\n",
                 total, mig, pct, blk, g_migrated_count,
                 g_kernels_only ? "KERNELS_ONLY" : "diagnostic");
}

void profile_dump() {
    coverage_dump();
    int n = std::min(g_profile_used.load(), PROFILE_CAP);
    std::vector<std::pair<unsigned long long, const void*>> rows;
    rows.reserve(n);
    for (int i = 0; i < n; ++i)
        rows.emplace_back(g_profile_tab[i].count.load(), g_profile_tab[i].func);
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::fprintf(stderr, "[ACE profile] distinct native kernels=%d, top by launch count "
                         "(off=file offset for nm lookup):\n", n);
    for (int i = 0; i < n && i < 80; ++i) {
        const void* p = rows[i].second;
        unsigned long long off = g_exe_base ? (unsigned long long)((uintptr_t)p - (uintptr_t)g_exe_base) : 0;
        std::fprintf(stderr, "[ACE profile] %8llu  off=0x%llx  %s\n",
                     rows[i].first, off, demangle_name(p));
    }
}

/* 已调优原生内核的零开销直通：只做一次 ACE 回调适配，不复制参数、不额外同步 */
ace_error_t gateway_native(const void* func, const size_t grid[3], const size_t block[3],
                           void** args, size_t shared_mem, void* stream) {
    hipError_t e = __real_hipLaunchKernel(
        func,
        dim3((unsigned)grid[0], (unsigned)grid[1], (unsigned)grid[2]),
        dim3((unsigned)block[0], (unsigned)block[1], (unsigned)block[2]),
        args, shared_mem, (hipStream_t)stream);
    return e == hipSuccess ? ACE_OK : ACE_ERROR_LAUNCH;
}

/* ============================================================================
 * 按值大结构体参数的适配层（Strata 自有策略）
 *
 * gr_* 原生内核按值接收编译期几何的 GrMulti；ACE_KERNEL 按值接收
 * strata_ace_gr_t（语义字段一一对应，另带运行期几何与切片和缓冲区）。
 * 启动前由适配器把宿主 GrMulti 逐字段拷入栈上 AceGrArgs，并把 args[0]
 * 指向该副本；ACE 后端按 sizeof(AceGrArgs) 把整个结构体按值放进内核参数。
 * ============================================================================ */
struct GrMultiMirror {
    strata::kernels::FusedGrArgs a[8];
    float* xn;
    int T;
    bool fuse;
};

struct AceGrArgs {
    const float* R[8];
    float* R_out[8];
    const float* bo_prev[8];
    const float* inj_prev[8];
    const float* w_norm[8];
    float* lo[8];
    float* rs[8];
    float* inject_out[8];
    float* mixed[8];
    unsigned char* q8_mixed[8];
    unsigned int* q8_cnt[8];
    int apply[8];
    float eps;
    const unsigned short* w_down;
    const unsigned short* w_up;
    const unsigned short* w_inject;
    float* xn;
    int ntok;
    int fuse;
    int N;
    int HC;
    int LR;
    float* part;
    int exact_t;
    int max_t;
    char _scratch_pad[2048];
};

/* 切片和缓冲区（与原生模块级 g_gr_part 同义：每设备一份、进程生命周期内复用） */
float* gr_part_buf() {
    const auto& g = strata::core::kCompiledGeometry;
    const size_t D = (size_t)g.n_embd * (size_t)g.hc;
    if (D % 2048 != 0) return nullptr;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) dev = 0;
    static float* bufs[16] = {};
    if (!bufs[dev]) {
        const size_t bytes = (D / 2048) * 8 * (size_t)(g.hc_lr + g.hc) * sizeof(float);
        float* p = nullptr;
        if (hipMalloc((void**)&p, bytes) != hipSuccess) return nullptr;
        bufs[dev] = p;
    }
    return bufs[dev];
}

/* 切片和缓冲区可用（gr_down_split / gr_down_finish / gr_up_fast 均依赖它） */
bool m_has_part(void** args) {
    (void)args;
    return gr_part_buf() != nullptr;
}

void adapt_gr(void** args, void* scratch) {
    const GrMultiMirror* src = (const GrMultiMirror*)args[0];
    AceGrArgs* d = (AceGrArgs*)scratch;
    const int T = src->T;
    for (int t = 0; t < 8; ++t) {
        const strata::kernels::FusedGrArgs& a = src->a[t < T ? t : 0];
        d->R[t] = a.R;
        d->R_out[t] = a.R_out;
        d->bo_prev[t] = a.bo_prev;
        d->inj_prev[t] = a.inj_prev;
        d->w_norm[t] = a.w_norm;
        d->lo[t] = a.lo;
        d->rs[t] = a.rs;
        d->inject_out[t] = a.inject_out;
        d->mixed[t] = a.mixed;
        d->q8_mixed[t] = a.q8_mixed;
        d->q8_cnt[t] = a.q8_cnt;
        d->apply[t] = a.apply ? 1 : 0;
    }
    d->eps = src->a[0].eps;
    d->w_down = (const unsigned short*)src->a[0].w_down;
    d->w_up = (const unsigned short*)src->a[0].w_up;
    d->w_inject = (const unsigned short*)src->a[0].w_inject;
    d->xn = src->xn;
    d->ntok = src->T;
    d->fuse = src->fuse ? 1 : 0;
    const auto& g = strata::core::kCompiledGeometry;
    d->N = (int)g.n_embd;
    d->HC = (int)g.hc;
    d->LR = (int)g.hc_lr;
    d->part = gr_part_buf();
    d->exact_t = 0;
    d->max_t = 0;
    args[0] = scratch;
}

/* 9s：gr_down_staged_kernel<MAX_T,EXACT_T> 的薄适配器（注入模板常量） */
template <int MAX_T, bool EXACT_T>
void adapt_gr_staged(void** args, void* scratch) {
    adapt_gr(args, scratch);
    AceGrArgs* d = (AceGrArgs*)scratch;
    d->exact_t = EXACT_T ? 1 : 0;
    d->max_t = MAX_T;
}

/* 9x：单 token 按值 FusedGrArgs（gr_down_kernel<false> / gr_up_kernel<false>）。
 * 原生只传一个 FusedGrArgs；填入 AceGrArgs 第 0 槽，其余槽清零。 */
void adapt_gr_single(void** args, void* scratch) {
    const strata::kernels::FusedGrArgs* a = (const strata::kernels::FusedGrArgs*)args[0];
    std::memset(scratch, 0, sizeof(AceGrArgs));
    AceGrArgs* d = (AceGrArgs*)scratch;
    d->R[0] = a->R;
    d->R_out[0] = a->R_out;
    d->bo_prev[0] = a->bo_prev;
    d->inj_prev[0] = a->inj_prev;
    d->w_norm[0] = a->w_norm;
    d->lo[0] = a->lo;
    d->rs[0] = a->rs;
    d->inject_out[0] = a->inject_out;
    d->mixed[0] = a->mixed;
    d->q8_mixed[0] = a->q8_mixed;
    d->q8_cnt[0] = a->q8_cnt;
    d->apply[0] = a->apply ? 1 : 0;
    d->eps = a->eps;
    d->w_down = (const unsigned short*)a->w_down;
    d->w_up = (const unsigned short*)a->w_up;
    d->w_inject = (const unsigned short*)a->w_inject;
    d->xn = nullptr;
    d->ntok = 1;
    d->fuse = 0;
    const auto& g = strata::core::kCompiledGeometry;
    d->N = (int)g.n_embd;
    d->HC = (int)g.hc;
    d->LR = (int)g.hc_lr;
    d->part = gr_part_buf();
    d->exact_t = 0;
    d->max_t = 0;
    args[0] = scratch;
}

/* gr 内核共用的几何/ABI 前提 */
bool gr_geom_ok() {
    const auto& g = strata::core::kCompiledGeometry;
    if (g.hc != 4) return false;
    if (g.hc_lr != 256 && g.hc_lr != 320 && g.hc_lr != 384 && g.hc_lr != 512) return false;
    if ((g.n_embd * g.hc) % 2048 != 0) return false;
    if (g.n_embd % 16 != 0) return false;
    return true;
}

bool gr_common_ok(const void* func, const size_t grid[3], const size_t block[3],
                  void** args, size_t shared_mem) {
    (void)func; (void)shared_mem;
    if (!args || !args[0]) return false;
    const GrMultiMirror* m = (const GrMultiMirror*)args[0];
    if (m->T < 1 || m->T > 8 || !m->xn) return false;
    if (grid[2] != 1) return false;
    if (!gr_geom_ok()) return false;
    if (m->a[0].s_down || m->a[0].s_up) return false;
    for (int t = 0; t < m->T; ++t) {
        if (m->a[t].q8_mixed) return false;   /* q8_1 尾（STRATA_QFUSE）未迁移 */
        if (!m->a[t].R || !m->a[t].w_norm || !m->a[t].mixed) return false;
    }
    if (!m->a[0].w_norm || !m->a[0].w_down || !m->a[0].w_up) return false;
    return true;
}

int gr_norm_filter(const void* func, const size_t grid[3], const size_t block[3],
                   void** args, size_t shared_mem, void*) {
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (!gr_common_ok(func, grid, block, args, shared_mem)) return 0;
    const GrMultiMirror* m = (const GrMultiMirror*)args[0];
    const auto& g = strata::core::kCompiledGeometry;
    if (grid[0] != (size_t)m->T || grid[1] != (size_t)g.hc) return 0;
    return 1;
}

/* 9o：gr_norm_fast_kernel（STRATA_GR_FAST=1，<<<T,256,0>>>，单 block 单 token，
 * 8 组 float4 覆盖 D=N*HC=8192）。几何校验 N=2048/HC=4 保证 NQ=8。 */
int gr_norm_fast_filter(const void* func, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (!gr_common_ok(func, grid, block, args, shared_mem)) return 0;
    const GrMultiMirror* m = (const GrMultiMirror*)args[0];
    const auto& g = strata::core::kCompiledGeometry;
    if (g.n_embd != 2048 || grid[0] != (size_t)m->T || grid[1] != 1) return 0;
    return 1;
}

/* 9r：gr_down_multi_kernel<2048,8,false>（TILEV=2048，原生动态共享内存 T*2048*4）。
 * ACE 以 TILEV=1024 静态共享内存逐位等价实现，drop_shared=true 丢弃原生 dsm。 */
int gr_down_multi_filter(const void* func, const size_t grid[3], const size_t block[3],
                         void** args, size_t shared_mem, void*) {
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (!gr_common_ok(func, grid, block, args, shared_mem)) return 0;
    const GrMultiMirror* m = (const GrMultiMirror*)args[0];
    const auto& g = strata::core::kCompiledGeometry;
    if (g.hc_lr != 256) return 0;   /* DOWN_BLOCKS = LR/8 = 32 -> grid.x = 33 */
    if (grid[0] != (size_t)(g.hc_lr / 8 + 1) || grid[1] != 1 || grid[2] != 1) return 0;
    return shared_mem == (size_t)m->T * 2048 * 4 ? 1 : 0;
}

/* 9x：gr_down_kernel<false> / gr_up_kernel<false> 单 token 按值 FusedGrArgs。
 * 几何与启动配置校验与原生融合读一致；只放行 bf16 权重（s_down/s_up 为空）、
 * HC==4、静态共享容量内的形态。 */
bool gr_single_common_ok(const void* func, const size_t grid[3], const size_t block[3],
                         void** args, size_t shared_mem) {
    (void)func;
    if (!args || !args[0]) return false;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return false;
    if (grid[1] != 1 || grid[2] != 1) return false;
    if (shared_mem != 0) return false;
    if (!gr_geom_ok()) return false;
    const strata::kernels::FusedGrArgs* a = (const strata::kernels::FusedGrArgs*)args[0];
    if (!a->R || !a->w_norm || !a->lo || !a->rs) return false;
    if (a->w_inject && !a->inject_out) return false;
    if (a->apply && (!a->bo_prev || !a->inj_prev || !a->R_out)) return false;
    if (a->s_down || a->s_up) return false;   /* HC_Q8 走 <true> 实例，未迁移 */
    return true;
}

int gr_down_single_filter(const void* func, const size_t grid[3], const size_t block[3],
                          void** args, size_t shared_mem, void*) {
    if (!gr_single_common_ok(func, grid, block, args, shared_mem)) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    const strata::kernels::FusedGrArgs* a = (const strata::kernels::FusedGrArgs*)args[0];
    if (!a->w_down || !a->R) return 0;
    const size_t D = (size_t)g.n_embd * (size_t)g.hc;
    if (D > 8192) return 0;   /* ACE 静态 xn[8192] 容量 */
    if (D * 4 + 512 > 48 * 1024) return 0;   /* 原生 kDownDynXn=true 走动态共享，回退 */
    if (grid[0] != (size_t)(g.hc_lr / 8 + 1)) return 0;
    return 1;
}

int gr_up_single_filter(const void* func, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (!gr_single_common_ok(func, grid, block, args, shared_mem)) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    const strata::kernels::FusedGrArgs* a = (const strata::kernels::FusedGrArgs*)args[0];
    if (!a->w_up || !a->mixed) return 0;
    if (g.n_embd % 32 != 0) return 0;
    if (g.hc_lr > 512) return 0;   /* ACE 静态 lo[512] 容量 */
    if (grid[0] != (size_t)(g.n_embd / 32)) return 0;
    return 1;
}

/* 9s：gr_down_staged_kernel<MAX_T,EXACT_T> 7 个实例（per_tok = 2*H_TILE(1024)*4 = 8192 B）。
 * ACE 静态 32 KiB 共享内存，drop_shared=true 丢弃原生 dsm。 */
int gr_down_staged_filter_impl(const void* func, const size_t grid[3], const size_t block[3],
                               void** args, size_t shared_mem, int exact_t, int max_t) {
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (!gr_common_ok(func, grid, block, args, shared_mem)) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.hc_lr != 256 || g.n_embd != 2048) return 0;
    if (grid[0] != (size_t)(g.hc_lr / 8 + 1) || grid[2] != 1) return 0;
    const GrMultiMirror* m = (const GrMultiMirror*)args[0];
    const int eff_t = exact_t ? max_t : m->T;
    if (shared_mem != (size_t)eff_t * 8192) return 0;
    if (exact_t) {
        if (grid[1] < 1 || (int)(grid[1] * (size_t)max_t) > 8) return 0;
        if (grid[1] * (size_t)max_t > (size_t)m->T) return 0;
    } else {
        if (grid[1] != 1 || max_t < m->T) return 0;
    }
    return 1;
}
template <int MAX_T, bool EXACT_T>
int gr_down_staged_filter(const void* func, const size_t grid[3], const size_t block[3],
                          void** args, size_t shared_mem, void*) {
    return gr_down_staged_filter_impl(func, grid, block, args, shared_mem, EXACT_T ? 1 : 0, MAX_T);
}

int gr_down_split_filter(const void* func, const size_t grid[3], const size_t block[3],
                         void** args, size_t shared_mem, void*) {
    if (block[0] != 576 && block[0] != 512) return 0;   /* WAVES = 9 / 8 */
    if (block[1] != 1 || block[2] != 1) return 0;
    if (!gr_common_ok(func, grid, block, args, shared_mem)) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    const size_t D = (size_t)g.n_embd * (size_t)g.hc;
    const size_t GS_ROWS = (size_t)g.hc_lr + (size_t)g.hc;
    const size_t waves = block[0] / 64;
    if (grid[0] != (GS_ROWS + waves - 1) / waves || grid[1] != D / 2048) return 0;
    if (!m_has_part(args)) return 0;
    return 1;
}

int gr_down_finish_filter(const void* func, const size_t grid[3], const size_t block[3],
                          void** args, size_t shared_mem, void*) {
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (!gr_common_ok(func, grid, block, args, shared_mem)) return 0;
    const GrMultiMirror* m = (const GrMultiMirror*)args[0];
    const auto& g = strata::core::kCompiledGeometry;
    const size_t GS_ROWS = (size_t)g.hc_lr + (size_t)g.hc;
    if (grid[0] != ((size_t)m->T * GS_ROWS + 255) / 256) return 0;
    if (!m_has_part(args)) return 0;
    return 1;
}

int gr_up_filter(const void* func, const size_t grid[3], const size_t block[3],
                 void** args, size_t shared_mem, void*) {
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (!gr_common_ok(func, grid, block, args, shared_mem)) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (grid[0] != (size_t)g.n_embd / 16 || grid[1] != 1) return 0;
    if (!m_has_part(args)) return 0;
    return 1;
}

/* 9x：native_mmvq_wave_kernel<SmallTraits<Q80Block,8>, 7, 1>（gfx906 wave64）。
 * grid=(ceil(n_out/4),1,1)，block=256，无共享内存；n_in 须为 32 的倍数。 */
int mmvq_wave_q80_filter(const void*, const size_t grid[3], const size_t block[3],
                         void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1] || !*(void* const*)args[2]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    const int n_in = *(const int*)args[3];
    const int n_out = *(const int*)args[4];
    if (n_in <= 0 || n_in % 32 != 0 || n_out <= 0) return 0;
    if (grid[0] != (size_t)((n_out + 3) / 4) || grid[1] != 1 || grid[2] != 1) return 0;
    return 1;
}

/* 已迁移原生内核 -> ACE_KERNEL 启动参数适配器 */
struct adapter_entry_t {
    const void* native_func;
    void (*adapt)(void** args, void* scratch);
    bool drop_shared;   /* ACE 内核不需要动态共享内存，丢弃原生 dsm（避免超出默认上限） */
};
constexpr int ADAPTER_CAP = 256;
adapter_entry_t g_adapters[ADAPTER_CAP];
int g_adapter_count = 0;
std::unordered_map<const void*, int> g_adapter_index;


/* 9h：attn_part 原生 bool causal 按值转换为 ACE 内核的 int 参数（占用 scratch 前 4 字节） */
void adapt_attn_part(void** args, void* scratch) {
    int* p = (int*)scratch;
    *p = *(const bool*)args[14] ? 1 : 0;
    args[14] = p;
}

void register_adapter(const void* native_func, void (*adapt)(void** args, void* scratch),
                      bool drop_shared) {
    if (!native_func || !adapt || g_adapter_count >= ADAPTER_CAP) return;
    g_adapters[g_adapter_count].native_func = native_func;
    g_adapters[g_adapter_count].adapt = adapt;
    g_adapters[g_adapter_count].drop_shared = drop_shared;
    g_adapter_index[native_func] = g_adapter_count;
    ++g_adapter_count;
}

const adapter_entry_t* find_adapter(const void* func) {
    if (!func) return nullptr;
    auto it = g_adapter_index.find(func);
    return it == g_adapter_index.end() ? nullptr : &g_adapters[it->second];
}

/* ============================================================================
 * MoE 专家 K-quant 参数适配（native_gu_kernel / native_down_kernel /
 * native_down_multi_kernel -> 按值接收单个参数结构体的 ACE_KERNEL）
 *
 * 原生参数列表：gu 为 (grp_ptr, grp_start, n_groups, ent_tok, xq, L, gate, up)，
 * down/down_multi 为 (grp_ptr, grp_start, n_groups, ent_dst, hq, L, out)；
 * L 按值传递（args[5] 指向宿主结构体）。适配器先读出全部源参数，最后才改写
 * args[0] 指向栈上参数结构体（只覆盖 args[0]，由 wrapper 恢复原指针）。
 * ============================================================================ */
struct AceNelArgs {
    int gu_type, d_type;
    long long n_embd, n_ff;
    unsigned long long gu_row, d_row, up_off, down_off, bytes, tail_off;
    int had_block, gu_nib;
    const float* d_signs;
};
struct AceGuArgs {
    const unsigned long long* grp_ptr;
    const int* grp_start;
    const int* n_groups;
    const int* ent_tok;
    const unsigned char* xq;
    float* gate;
    float* up;
    AceNelArgs L;
    int tg;
};
struct AceDnArgs {
    const unsigned long long* grp_ptr;
    const int* grp_start;
    const int* n_groups;
    const int* ent_dst;
    const unsigned char* hq;
    float* out;
    AceNelArgs L;
    int td;
};
/* 镜像内核 strata_ace_gu_iq_t / strata_ace_dn_lds_t 的嵌套布局：rpb 落在内层 base 的
 * sizeof 处（base 尾部 int 后有 4B 对齐空隙），而非扁平结构里 tg/td 后的 4B 空隙。 */
struct AceGuIqArgs { AceGuArgs base; int rpb; };
struct AceDnLdsArgs { AceDnArgs base; int rpb; };
static_assert(sizeof(AceGuArgs) == 152 && sizeof(AceGuIqArgs) == 160, "gu_iq ABI");
static_assert(sizeof(AceDnArgs) == 144 && sizeof(AceDnLdsArgs) == 152, "dn_lds ABI");
using strata::kernels::NativeExpertLayout;
static_assert(sizeof(AceNelArgs) == sizeof(NativeExpertLayout), "nel size");
static_assert(offsetof(AceNelArgs, gu_row) == offsetof(NativeExpertLayout, gu_row), "nel off gu_row");
static_assert(offsetof(AceNelArgs, tail_off) == offsetof(NativeExpertLayout, tail_off), "nel off tail");
static_assert(offsetof(AceNelArgs, gu_nib) == offsetof(NativeExpertLayout, gu_nib), "nel off gu_nib");
static_assert(offsetof(AceNelArgs, d_signs) == offsetof(NativeExpertLayout, d_signs), "nel off d_signs");

void fill_nel(AceNelArgs* d, const NativeExpertLayout* s) {
    d->gu_type = s->gu_type; d->d_type = s->d_type;
    d->n_embd = s->n_embd; d->n_ff = s->n_ff;
    d->gu_row = (unsigned long long)s->gu_row; d->d_row = (unsigned long long)s->d_row;
    d->up_off = (unsigned long long)s->up_off; d->down_off = (unsigned long long)s->down_off;
    d->bytes = (unsigned long long)s->bytes; d->tail_off = (unsigned long long)s->tail_off;
    d->had_block = s->had_block; d->gu_nib = s->gu_nib ? 1 : 0; d->d_signs = s->d_signs;
}

void adapt_gu_kq(void** args, void* scratch) {
    AceGuArgs* d = (AceGuArgs*)scratch;
    /* hipLaunchKernel 的 args[k] 指向第 k 个参数的值存储：指针参数须解引用一次，
     * 按值结构体参数 L（args[5]）本身即为结构体首址，直接取址。 */
    const NativeExpertLayout* L = (const NativeExpertLayout*)args[5];
    const unsigned long long* grp_ptr = *(const unsigned long long**)args[0];
    const int* grp_start = *(const int**)args[1];
    const int* n_groups = *(const int**)args[2];
    const int* ent_tok = *(const int**)args[3];
    const unsigned char* xq = *(const unsigned char**)args[4];
    float* gate = *(float**)args[6];
    float* up = *(float**)args[7];
    d->grp_ptr = grp_ptr; d->grp_start = grp_start; d->n_groups = n_groups;
    d->ent_tok = ent_tok; d->xq = xq; d->gate = gate; d->up = up;
    fill_nel(&d->L, L);
    d->tg = L->gu_type;
    args[0] = scratch;
}

void adapt_dn_kq(void** args, void* scratch) {
    AceDnArgs* d = (AceDnArgs*)scratch;
    const NativeExpertLayout* L = (const NativeExpertLayout*)args[5];
    const unsigned long long* grp_ptr = *(const unsigned long long**)args[0];
    const int* grp_start = *(const int**)args[1];
    const int* n_groups = *(const int**)args[2];
    const int* ent_dst = *(const int**)args[3];
    const unsigned char* hq = *(const unsigned char**)args[4];
    float* out = *(float**)args[6];
    d->grp_ptr = grp_ptr; d->grp_start = grp_start; d->n_groups = n_groups;
    d->ent_dst = ent_dst; d->hq = hq; d->out = out;
    fill_nel(&d->L, L);
    d->td = L->d_type;
    args[0] = scratch;
}

/* IQ4_XS / LDS 布局：先完整读出源参数到嵌套 base，最后写 rpb 与 args[0] */
void adapt_gu_iq(void** args, void* scratch, int rpb) {
    AceGuIqArgs* d = (AceGuIqArgs*)scratch;
    const NativeExpertLayout* L = (const NativeExpertLayout*)args[5];
    d->base.grp_ptr = *(const unsigned long long**)args[0];
    d->base.grp_start = *(const int**)args[1];
    d->base.n_groups = *(const int**)args[2];
    d->base.ent_tok = *(const int**)args[3];
    d->base.xq = *(const unsigned char**)args[4];
    d->base.gate = *(float**)args[6];
    d->base.up = *(float**)args[7];
    fill_nel(&d->base.L, L);
    d->base.tg = L->gu_type;
    d->rpb = rpb;
    args[0] = scratch;
}
void adapt_gu_iq8(void** args, void* scratch) { adapt_gu_iq(args, scratch, 8); }
void adapt_gu_iq64(void** args, void* scratch) { adapt_gu_iq(args, scratch, 64); }

void adapt_dn_lds(void** args, void* scratch) {
    AceDnLdsArgs* d = (AceDnLdsArgs*)scratch;
    const NativeExpertLayout* L = (const NativeExpertLayout*)args[5];
    d->base.grp_ptr = *(const unsigned long long**)args[0];
    d->base.grp_start = *(const int**)args[1];
    d->base.n_groups = *(const int**)args[2];
    d->base.ent_dst = *(const int**)args[3];
    d->base.hq = *(const unsigned char**)args[4];
    d->base.out = *(float**)args[6];
    fill_nel(&d->base.L, L);
    d->base.td = L->d_type;
    d->rpb = 64;
    args[0] = scratch;
}

/* K-quant 专家内核的共用检查：原生 grid/block/参数数组完整、按值 L 在 args[5] */
bool moe_common_ok(const size_t grid[3], const size_t block[3], void** args,
                   size_t shared_mem) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[4] || !args[5] || !args[6])
        return false;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return false;
    if (grid[2] != 1 || grid[1] < 1) return false;
    const NativeExpertLayout* L = (const NativeExpertLayout*)args[5];
    if (L->gu_nib || L->n_embd <= 0 || L->n_ff <= 0) return false;
    return true;
}

int moe_gu_kq_filter(const void*, const size_t grid[3], const size_t block[3],
                     void** args, size_t shared_mem, void*) {
    if (!moe_common_ok(grid, block, args, shared_mem)) return 0;
    if (!args[7]) return 0;   /* up */
    const NativeExpertLayout* L = (const NativeExpertLayout*)args[5];
    if (L->gu_type != 12 && L->gu_type != 13) return 0;
    if (L->n_embd % 256 != 0) return 0;
    if (grid[0] != (size_t)((2 * L->n_ff + 7) / 8)) return 0;
    return 1;
}

int moe_down_kq_filter(const void*, const size_t grid[3], const size_t block[3],
                       void** args, size_t shared_mem, void*) {
    if (!moe_common_ok(grid, block, args, shared_mem)) return 0;
    const NativeExpertLayout* L = (const NativeExpertLayout*)args[5];
    if (L->d_type != 12 && L->d_type != 13) return 0;
    if (L->n_ff % 256 != 0) return 0;
    if (grid[0] != (size_t)((L->n_embd + 7) / 8)) return 0;
    return 1;
}

int moe_down_multi_kq_filter(const void*, const size_t grid[3], const size_t block[3],
                             void** args, size_t shared_mem, void*) {
    if (!moe_common_ok(grid, block, args, shared_mem)) return 0;
    const NativeExpertLayout* L = (const NativeExpertLayout*)args[5];
    if (L->d_type != 12 && L->d_type != 13 && L->d_type != 14) return 0;
    if (L->n_ff % 256 != 0) return 0;
    if (grid[0] != (size_t)((L->n_embd + 7) / 8)) return 0;
    return 1;
}

/* 9b：TQP-149 down_multi filter（Gyro-L pair trellis，qk=128 → n_ff%128==0） */
int moe_down_multi_tq_filter(const void*, const size_t grid[3], const size_t block[3],
                             void** args, size_t shared_mem, void*) {
    if (!moe_common_ok(grid, block, args, shared_mem)) return 0;
    const NativeExpertLayout* L = (const NativeExpertLayout*)args[5];
    if (L->d_type != 149) return 0;
    if (L->n_ff % 128 != 0) return 0;
    if (grid[0] != (size_t)((L->n_embd + 7) / 8)) return 0;
    return 1;
}

/* 9b：i8_put_record 直拷 filter（<<<1,128>>>、smem=0、nw∈[1,128]） */
int i8_put_record_filter(const void*, const size_t grid[3], const size_t block[3],
                         void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2]) return 0;
    if (grid[0] != 1 || grid[1] != 1 || grid[2] != 1) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1) return 0;
    if (shared_mem != 0) return 0;
    const int nw = *(const int*)args[2];
    if (nw < 1 || nw > 128) return 0;
    return 1;
}

/* LDS 内核带动态共享内存（原生用于暂存 q8_1 激活），ACE 全局直读并经
 * drop_shared=true 丢弃该 dsm；此处校验实际几何与期望 shared_mem 以防误匹配。 */
bool moe_lds_common_ok(const size_t grid[3], const size_t block[3], void** args,
                       size_t shared_mem, size_t expect_shared) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[4] || !args[5] || !args[6])
        return false;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return false;
    if (grid[2] != 1 || grid[1] < 1 || shared_mem != expect_shared) return false;
    const NativeExpertLayout* L = (const NativeExpertLayout*)args[5];
    if (L->gu_nib || L->n_embd <= 0 || L->n_ff <= 0) return false;
    return true;
}

/* native_gu_kernel<23>（IQ4_XS CUDA layout，rpb=8、shared_mem=0） */
int moe_gu_iq_kernel_filter(const void*, const size_t grid[3], const size_t block[3],
                            void** args, size_t shared_mem, void*) {
    if (!moe_common_ok(grid, block, args, shared_mem)) return 0;
    if (!args[7]) return 0;
    const NativeExpertLayout* L = (const NativeExpertLayout*)args[5];
    if (L->gu_type != 23 || L->n_embd % 256 != 0) return 0;
    if (grid[0] != (size_t)((2 * L->n_ff + 7) / 8)) return 0;
    return 1;
}

/* native_gu_lds_kernel<23,1,0/1>（LDS_RB=64、LDS_NT=4，rpb=64） */
int moe_gu_lds_iq_filter(const void*, const size_t grid[3], const size_t block[3],
                         void** args, size_t shared_mem, void*) {
    if (!args || !args[7]) return 0;
    const NativeExpertLayout* L = (const NativeExpertLayout*)args[5];
    if (!L || L->gu_nib || L->n_embd <= 0 || L->n_ff <= 0) return 0;
    if (L->gu_type != 23 || L->n_embd % 256 != 0) return 0;
    const size_t expect_sh = (size_t)4 * (size_t)(L->n_embd / 32) * 36;
    if (!moe_lds_common_ok(grid, block, args, shared_mem, expect_sh)) return 0;
    if (grid[0] != (size_t)((2 * L->n_ff + 63) / 64)) return 0;
    return 1;
}

/* native_down_lds_kernel<12/13/14,256,...>（LDS_RB=64、LDS_NT=4，rpb=64） */
int moe_down_lds_kq_filter(const void*, const size_t grid[3], const size_t block[3],
                           void** args, size_t shared_mem, void*) {
    if (!args || !args[5]) return 0;
    const NativeExpertLayout* L = (const NativeExpertLayout*)args[5];
    if (!L || L->gu_nib || L->n_embd <= 0 || L->n_ff <= 0) return 0;
    if (L->d_type != 12 && L->d_type != 13 && L->d_type != 14) return 0;
    if (L->n_ff % 256 != 0) return 0;
    const size_t expect_sh = (size_t)4 * (size_t)(L->n_ff / 32) * 36;
    if (!moe_lds_common_ok(grid, block, args, shared_mem, expect_sh)) return 0;
    if (grid[0] != (size_t)((L->n_embd + 63) / 64)) return 0;
    return 1;
}

/* swiglu_q8_1_entries_kernel(gate, up, grp_start, n_groups, n_ff, hq)：
 * 几何与按值 n_ff 校验；grp_start/n_groups 为设备指针，宿主侧仅校验非空。 */
int swiglu_q8_1_entries_filter(const void*, const size_t grid[3], const size_t block[3],
                               void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[4] || !args[5])
        return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[0] < 1 || grid[1] != 1 || grid[2] != 1) return 0;
    const int n_ff = *(const int*)args[4];
    if (n_ff <= 0 || n_ff % 32 != 0) return 0;
    return 1;
}

/* ============================================================================
 * 第六批：GDN groups 路径适配（原生 gdn_step_norm_multi_kernel<ALL_OUT,Q>
 * 16 参 -> 按值打包结构 strata_ace_gdn_t，与 ace_kernels.c 设备侧布局逐字段一致）。
 *
 * 模板常量（ALL_OUT/Q）不在运行期参数中，直通 16 参无法注入：4 个模板实例
 * 各绑一个薄适配器写入常量（tt=窗口 / ff=commit / ttq=窗口+q8 / fq=commit+q8），
 * 内核体共享一份（运行期 all_out/qout 分支，数值与模板版等价）。
 * groups 形态（grp.n>0，生产 STRATA_BATCH_GDN_GROUPS=1 默认路径）与非 groups
 * 形态（grp.n=0，单槽窗口/commit）共用同一组条目；grp 数组按 [8] 展平
 * （kGdnGroupsMax=8 构建），filter 拒绝 grp.n>8 的启动。
 * ============================================================================ */
struct AceGdnStepArgs {
    float* state;
    const float* hbuf;
    int C;
    const float* gate;
    const float* beta;
    const float* z;
    const float* gamma;
    float eps;
    float* y;
    int h_k;
    int h_v;
    int ntok;
    const int* n_keep;
    int t_out_begin;
    void* xq;
    int all_out;
    int qout;
    int grp_n;
    float* grp_state[8];
    const int* grp_keep[8];
    int grp_first[8];
    int grp_ntok[8];
};
/* 适配器 scratch 复用网关的 AceGrArgs（gr_scratch，~800B）：必须放得下 */
static_assert(sizeof(AceGdnStepArgs) <= sizeof(AceGrArgs),
              "GDN packed args must fit in the gateway scratch (AceGrArgs)");

void adapt_gdn_core(void** args, void* scratch, int all_out, int qout) {
    AceGdnStepArgs* d = (AceGdnStepArgs*)scratch;
    d->state = *(float**)args[0];
    d->hbuf = *(const float**)args[1];
    d->C = *(const int*)args[2];
    d->gate = *(const float**)args[3];
    d->beta = *(const float**)args[4];
    d->z = *(const float**)args[5];
    d->gamma = *(const float**)args[6];
    d->eps = *(const float*)args[7];
    d->y = *(float**)args[8];
    d->h_k = *(const int*)args[9];
    d->h_v = *(const int*)args[10];
    d->ntok = *(const int*)args[11];
    d->n_keep = *(const int* const*)args[12];
    d->t_out_begin = *(const int*)args[13];
    d->xq = *(void* const*)args[14];
    const strata::kernels::GdnGroups* grp = (const strata::kernels::GdnGroups*)args[15];
    d->grp_n = grp->n;
    for (int i = 0; i < 8; ++i) {
        d->grp_state[i] = grp->state[i];
        d->grp_keep[i] = grp->keep[i];
        d->grp_first[i] = grp->first[i];
        d->grp_ntok[i] = grp->ntok[i];
    }
    d->all_out = all_out;
    d->qout = qout;
    args[0] = scratch;   /* 仅覆盖 args[0]，wrapper 返回后由 __wrap 恢复 */
}
/* 4 个模板实例的薄适配器：写入各自的模板常量 */
void adapt_gdn_tt(void** args, void* scratch)  { adapt_gdn_core(args, scratch, 1, 0); }  /* <true,false>  窗口 */
void adapt_gdn_ff(void** args, void* scratch)  { adapt_gdn_core(args, scratch, 0, 0); }  /* <false,false> commit */
void adapt_gdn_ttq(void** args, void* scratch) { adapt_gdn_core(args, scratch, 1, 1); }  /* <true,true>   窗口+q8 */
void adapt_gdn_fq(void** args, void* scratch)  { adapt_gdn_core(args, scratch, 0, 1); }  /* <false,true>  commit+q8 */

/* GDN groups 路径兼容性判定：block=(128,4,1)、shared=0、grid=(h_v, grp.n 或 1)；
 * C/h_k/h_v 几何校验；STRATA_GDN_STATE_ROUND 启用（FP16/BF16 舍入写回的质量探针）
 * 必须回退原生——ACE 写回恒为 FP32。非 groups 形态要求 state 非空（内核无条件
 * 读 state）；groups 形态每组 state 非空、ntok 1..8。xq 形状由符号的 Q 常量决定：
 * 分发点保证 Q=false 符号不带 xq、Q=true 符号必带（verify_kernels.cu:2868-2878、
 * 2548-2578），内核 qout=0 时不读 xq，无需额外校验。 */
int gdn_groups_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args) return 0;
    if (block[0] != 128 || block[1] != 4 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[2] != 1) return 0;
    if (const char* rd = std::getenv("STRATA_GDN_STATE_ROUND")) {
        const char c = rd[0];
        if (c == '1' || c == 'f' || c == 'F' || c == '2' || c == 'b' || c == 'B') return 0;
    }
    const int C = *(const int*)args[2];
    const int h_k = *(const int*)args[9];
    const int h_v = *(const int*)args[10];
    const int t_out_begin = *(const int*)args[13];
    if (h_k <= 0 || h_v <= 0 || (h_v % h_k)) return 0;
    if (C != 2 * 128 * h_k + 128 * h_v) return 0;
    if (t_out_begin < 0) return 0;
    if (grid[0] != (size_t)h_v) return 0;
    const strata::kernels::GdnGroups* grp = (const strata::kernels::GdnGroups*)args[15];
    if (grp->n == 0) {
        /* 非 groups 单槽形态：state 必须非空 */
        if (grid[1] != 1 || !*(const void* const*)args[0]) return 0;
        const int n_tok = *(const int*)args[11];
        return (n_tok >= 1 && n_tok <= strata::kernels::kVerifyLongT) ? 1 : 0;
    }
    /* groups 形态 */
    if (grp->n > 8 || grid[1] != (size_t)grp->n) return 0;
    for (int i = 0; i < grp->n; ++i) {
        if (!grp->state[i]) return 0;
        if (grp->ntok[i] < 1 || grp->ntok[i] > strata::kernels::kVerifyLongT) return 0;
    }
    return 1;
}

/* ============================================================================
 * 第七批：GDN conv_l2 族适配（gdn_conv_l2_multi_kernel 9 参直通 /
 * gdn_conv_l2_groups_kernel 按值 GdnConvGroups 8 参 -> 打包结构
 * strata_ace_conv_t，与 ace_kernels.c 设备侧布局逐字段一致）。
 * 两形态共享同一 ACE 内核（运行期 grp_n 分支），故复用同一打包结构：
 * multi 形态 grp_n=0（hist/t_begin 生效），groups 形态 grp_n=grp.n
 * （t_begin 固定 0，hist=grp_conv[g]）。kGdnGroupsMax=8 构建，filter
 * 拒绝 n>8 的启动。
 * ============================================================================ */
struct AceConvArgs {
    float* hist;
    const float* qkv;
    const float* w;
    float* h;
    int C;
    int qk_heads;
    float eps;
    int t_begin;
    int commit;
    int grp_n;
    float* grp_conv[8];
    int grp_first[8];
    int grp_ntok[8];
};
/* 适配器 scratch 复用网关的 AceGrArgs：必须放得下 */
static_assert(sizeof(AceConvArgs) <= sizeof(AceGrArgs),
              "GDN conv args must fit in the gateway scratch (AceGrArgs)");

void adapt_conv_multi(void** args, void* scratch) {
    AceConvArgs* d = (AceConvArgs*)scratch;
    d->hist = *(float**)args[0];
    d->qkv = *(const float**)args[1];
    d->w = *(const float**)args[2];
    d->h = *(float**)args[3];
    d->C = *(const int*)args[4];
    d->qk_heads = *(const int*)args[5];
    d->eps = *(const float*)args[6];
    d->t_begin = *(const int*)args[7];
    d->commit = *(const bool*)args[8];
    d->grp_n = 0;
    args[0] = scratch;   /* 仅覆盖 args[0]，wrapper 返回后由 __wrap 恢复 */
}

void adapt_conv_groups(void** args, void* scratch) {
    /* 按值 GdnConvGroups 在 args[0]（ABI 指针），先展平再覆盖 */
    const strata::kernels::GdnConvGroups* grp = (const strata::kernels::GdnConvGroups*)args[0];
    AceConvArgs* d = (AceConvArgs*)scratch;
    d->hist = nullptr;
    d->qkv = *(const float**)args[1];
    d->w = *(const float**)args[2];
    d->h = *(float**)args[3];
    d->C = *(const int*)args[4];
    d->qk_heads = *(const int*)args[5];
    d->eps = *(const float*)args[6];
    d->commit = *(const bool*)args[7];
    d->t_begin = 0;
    d->grp_n = grp->n;
    for (int i = 0; i < 8; ++i) {
        d->grp_conv[i] = grp->conv[i];
        d->grp_first[i] = grp->first[i];
        d->grp_ntok[i] = grp->ntok[i];
    }
    args[0] = scratch;
}

/* conv_l2 形态兼容性判定（镜像原生启动器校验，verify_kernels.cu:2261-2291）：
 * block=(128,1,1)、shared=0。multi：grid=(C/128, n_tok, 1)，n_tok 1..8，
 * commit 时 n_tok==1 且 t_begin==0。groups：grid=(C/128, n, max_tok)，
 * n 1..8、grid[2]==max(ntok[i])、每组 conv 非空 / first>=0 / ntok 1..8 /
 * first+ntok<=kVerifyMaxT、commit 时每组 ntok==1。kGdnGroupsMax 大于 8 的
 * 构建（ACE 打包数组 [8]）由 n>8 分支回退原生。 */
int conv_multi_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[2] != 1) return 0;
    if (!*(const void* const*)args[0] || !*(const void* const*)args[1] ||
        !*(const void* const*)args[2] || !*(const void* const*)args[3]) return 0;
    const int C = *(const int*)args[4];
    const int t_begin = *(const int*)args[7];
    const bool commit = *(const bool*)args[8];
    if (C % 128 != 0 || grid[0] != (size_t)(C / 128)) return 0;
    const size_t n_tok = grid[1];
    if (n_tok < 1 || n_tok > 8) return 0;
    if (commit && (n_tok != 1 || t_begin != 0)) return 0;
    return 1;
}

int conv_groups_filter(const void*, const size_t grid[3], const size_t block[3],
                       void** args, size_t shared_mem, void*) {
    if (!args) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    const strata::kernels::GdnConvGroups* grp = (const strata::kernels::GdnConvGroups*)args[0];
    if (!grp || grp->n < 1 || grp->n > 8 || grid[1] != (size_t)grp->n) return 0;
    if (!*(const void* const*)args[1] || !*(const void* const*)args[2] ||
        !*(const void* const*)args[3]) return 0;
    const int C = *(const int*)args[4];
    const bool commit = *(const bool*)args[7];
    if (C % 128 != 0 || grid[0] != (size_t)(C / 128)) return 0;
    int max_tok = 0;
    for (int i = 0; i < grp->n; ++i) {
        if (!grp->conv[i] || grp->first[i] < 0 || grp->ntok[i] < 1 || grp->ntok[i] > 8) return 0;
        if (grp->first[i] + grp->ntok[i] > strata::kernels::kVerifyMaxT) return 0;
        if (commit && grp->ntok[i] != 1) return 0;
        if (grp->ntok[i] > max_tok) max_tok = grp->ntok[i];
    }
    if (grid[2] != (size_t)max_tok) return 0;
    return 1;
}

/* ============================================================================
 * 第八批：GDN ab 投影 + prefill GDN 小内核族适配（Qwen4 实测启动清单收敛：
 * 只迁 Qwen4 实际启动的内核）。
 *
 * gdn_ab_multi_kernel<NARROW,true> 11 参直通，模板常量 NARROW 由两个薄适配器
 * 写入 max_t（与第六批 step_norm 模板常量注入同范式）；原生三条读取路径按位
 * 一致，ACE 内核仅通用循环路径（见 ace_kernels.c ace_gdn_ab 注释）。
 * prefill 三内核（gates4/conv/l2）编译期几何烘入 q4_lite（S=128、HK=16、
 * HV=32、C=2*128*16+128*32=8192，geometry_checks static_assert 强制），filter 校验
 * kCompiledGeometry 一致，不一致回退原生（broadcast 先例）。
 * ============================================================================ */
struct AceAbArgs {
    const float* x;
    const unsigned short* wa;
    const unsigned short* wb;
    const float* dt;
    const float* ssm_a;
    float* gate;
    float* beta;
    int n;
    int h_v;
    int t_n;
    int fast;
    int max_t;
};
static_assert(sizeof(AceAbArgs) <= sizeof(AceGrArgs),
              "GDN ab args must fit in the gateway scratch (AceGrArgs)");

void adapt_ab_core(void** args, void* scratch, int max_t) {
    AceAbArgs* d = (AceAbArgs*)scratch;
    d->x = *(const float* const*)args[0];
    d->wa = *(const unsigned short* const*)args[1];
    d->wb = *(const unsigned short* const*)args[2];
    d->dt = *(const float* const*)args[3];
    d->ssm_a = *(const float* const*)args[4];
    d->gate = *(float* const*)args[5];
    d->beta = *(float* const*)args[6];
    d->n = *(const int*)args[7];
    d->h_v = *(const int*)args[8];
    d->t_n = *(const int*)args[9];
    d->fast = *(const int*)args[10];
    d->max_t = max_t;
    args[0] = scratch;   /* 仅覆盖 args[0]，wrapper 返回后由 __wrap 恢复 */
}
void adapt_ab_n1(void** args, void* scratch) { adapt_ab_core(args, scratch, 1); }  /* <1,true>  */
void adapt_ab_n2(void** args, void* scratch) { adapt_ab_core(args, scratch, 2); }  /* <2,true>  */
void adapt_ab_n3(void** args, void* scratch) { adapt_ab_core(args, scratch, 3); }
void adapt_ab_n4(void** args, void* scratch) { adapt_ab_core(args, scratch, 4); }
void adapt_ab_n5(void** args, void* scratch) { adapt_ab_core(args, scratch, 5); }
void adapt_ab_n6(void** args, void* scratch) { adapt_ab_core(args, scratch, 6); }
void adapt_ab_n8(void** args, void* scratch) { adapt_ab_core(args, scratch, 8); }  /* <8,false>：MAX_T=8，循环 t < min(T,8) */

/* ab filter（两个 NARROW 实例各一）：block=(64,1,1)、grid=((2*h_v+1)/2,1,1)、
 * n % 8 == 0（通用循环 n/8 语义；Qwen4 n=2048）、T == NARROW（原生 switch
 * 分发保证 case N 启动 <N,true> 符号，此处双重校验）。 */
int ab_n1_filter(const void*, const size_t grid[3], const size_t block[3],
                 void** args, size_t shared_mem, void*) {
    if (!args) return 0;
    if (block[0] != 64 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    for (int i = 0; i < 7; ++i)
        if (!*(const void* const*)args[i]) return 0;
    const int n = *(const int*)args[7];
    const int h_v = *(const int*)args[8];
    const int t_n = *(const int*)args[9];
    if (n <= 0 || (n % 8) != 0 || h_v < 1) return 0;
    if (grid[0] != (size_t)((2 * h_v + 1) / 2)) return 0;
    return t_n == 1 ? 1 : 0;
}
int ab_n2_filter(const void*, const size_t grid[3], const size_t block[3],
                 void** args, size_t shared_mem, void*) {
    if (!args) return 0;
    if (block[0] != 64 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    for (int i = 0; i < 7; ++i)
        if (!*(const void* const*)args[i]) return 0;
    const int n = *(const int*)args[7];
    const int h_v = *(const int*)args[8];
    const int t_n = *(const int*)args[9];
    if (n <= 0 || (n % 8) != 0 || h_v < 1) return 0;
    if (grid[0] != (size_t)((2 * h_v + 1) / 2)) return 0;
    return t_n == 2 ? 1 : 0;
}
/* 9o：<kVerifyNarrowT=8,false> 为 switch default（n_tok >= 7）启动；ACE 内核以
 * nt = min(t_n, max_t=8) 精确复现原生 if (!EXACT_T && t >= T) break。 */
int ab_n8_filter(const void*, const size_t grid[3], const size_t block[3],
                 void** args, size_t shared_mem, void*) {
    if (!args) return 0;
    if (block[0] != 64 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    for (int i = 0; i < 7; ++i)
        if (!*(const void* const*)args[i]) return 0;
    const int n = *(const int*)args[7];
    const int h_v = *(const int*)args[8];
    const int t_n = *(const int*)args[9];
    if (n <= 0 || (n % 8) != 0 || h_v < 1 || t_n < 7) return 0;
    if (grid[0] != (size_t)((2 * h_v + 1) / 2)) return 0;
    return 1;
}
int ab_n_filter_n(const void* f, const size_t grid[3], const size_t block[3],
                  void** args, size_t shared_mem, void* s, int want) {
    if (!args) return 0;
    if (block[0] != 64 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    for (int i = 0; i < 7; ++i)
        if (!*(const void* const*)args[i]) return 0;
    const int n = *(const int*)args[7];
    const int h_v = *(const int*)args[8];
    const int t_n = *(const int*)args[9];
    (void)f; (void)s;
    if (n <= 0 || (n % 8) != 0 || h_v < 1) return 0;
    if (grid[0] != (size_t)((2 * h_v + 1) / 2)) return 0;
    return t_n == want ? 1 : 0;
}
int ab_n3_filter(const void* f, const size_t grid[3], const size_t block[3],
                 void** args, size_t shared_mem, void* s) { return ab_n_filter_n(f, grid, block, args, shared_mem, s, 3); }
int ab_n4_filter(const void* f, const size_t grid[3], const size_t block[3],
                 void** args, size_t shared_mem, void* s) { return ab_n_filter_n(f, grid, block, args, shared_mem, s, 4); }
int ab_n5_filter(const void* f, const size_t grid[3], const size_t block[3],
                 void** args, size_t shared_mem, void* s) { return ab_n_filter_n(f, grid, block, args, shared_mem, s, 5); }
int ab_n6_filter(const void* f, const size_t grid[3], const size_t block[3],
                 void** args, size_t shared_mem, void* s) { return ab_n_filter_n(f, grid, block, args, shared_mem, s, 6); }

/* prefill gates4：block=(256,1,1)、HV=32 烘焙校验（ACE 内核烘入 HV4=8） */
int gdn_gates4_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    if (strata::core::kCompiledGeometry.ssm_v_heads != 32) return 0;
    for (int i = 0; i < 5; ++i)
        if (!*(const void* const*)args[i]) return 0;
    return 1;
}

/* prefill conv：C=8192 烘焙校验；grid=(C/128,1,1) */
int gdn_conv_pre_filter(const void*, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (!args) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    if (strata::core::kCompiledGeometry.ssm_conv_channels != 8192) return 0;
    if (grid[0] != 8192 / 128) return 0;
    for (int i = 0; i < 4; ++i)
        if (!*(const void* const*)args[i]) return 0;
    return 1;
}

/* prefill l2：C/S 烘焙校验；grid=(2*HK=32, T, 1) */
int gdn_l2_pre_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[2] != 1) return 0;
    if (strata::core::kCompiledGeometry.ssm_k_heads != 16) return 0;
    if (grid[0] != 32) return 0;
    if (!*(const void* const*)args[0]) return 0;
    return 1;
}

/* 8b：GDN prefill 递归（STRATA_GDN_HEAD=1 + STRATA_GDN_PP=1 + STRATA_GDN_NOY=1
 * 的 gfx906 默认生产路径）。几何烘入 q4_lite：S=128、HK=16、HV=32、C=8192、
 * HT=4、QCB=32、QTH=128、QRS=36、QPF=2；kCompiledGeometry 一致校验，
 * 不一致回退原生（与第八批 prefill 三内核同范式）。 */
int gdn_rec_pp_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.ssm_state_size != 128 || g.ssm_k_heads != 16 || g.ssm_v_heads != 32) return 0;
    if (g.ssm_conv_channels != 2 * 128 * 16 + 128 * 32) return 0;
    /* grid = HV * (S/QCB) = 32 * 4 = 128 */
    if (grid[0] != 128) return 0;
    for (int i = 0; i < 5; ++i)
        if (!*(const void* const*)args[i]) return 0;
    const long long T = *(const long long*)args[5];
    return T >= 1;
}

/* gdn_out_norm_loop<false>：grid = min(T*HV, 4096)、block = S=128；
 * rows = T*HV、ld16 = HV*S（gdn_recurrence_impl 里 ld16<=0 时默认 HV*S）。
 * ACE 内核烘入 S=128、HV=32（row/HV 与 row%HV 的 head 分解）。 */
int gdn_out_norm_loop_filter(const void*, const size_t grid[3], const size_t block[3],
                             void** args, size_t shared_mem, void*) {
    if (!args) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.ssm_state_size != 128 || g.ssm_v_heads != 32) return 0;
    if (!*(const void* const*)args[0]) return 0;   /* z */
    if (!*(const void* const*)args[1]) return 0;   /* gamma */
    if (!*(const void* const*)args[3]) return 0;   /* y */
    if (!*(const void* const*)args[4]) return 0;   /* y16 */
    const long long rows = *(const long long*)args[5];
    const long long ld16 = *(const long long*)args[6];
    if (rows < 1) return 0;
    if (ld16 <= 0) return 0;
    if (grid[0] != (size_t)std::min<long long>(rows, 4096)) return 0;
    return 1;
}

/* broadcast_kernel 无运行时几何参数：ACE 内核烘入 q4_lite 编译几何（N=2048, H=4, D=8192）。
 * 仅当宿主编译几何与该启动配置（D/256 x 256，原生唯一启动点 native_ple_postops.cu:369）
 * 完全一致时放行，其余几何回退原生。 */
int broadcast_filter(const void*, const size_t grid[3], const size_t block[3],
                     void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.n_embd != 2048 || g.hc != 4) return 0;        /* ACE 内核烘入几何 */
    if (grid[0] != (size_t)(2048 * 4 / 256)) return 0;  /* 原生启动 grid = D/256 = 32 */
    return 1;
}

/* swiglu_il_kernel：ACE 内核烘入 FFC=640；gu 读取下标 r*2F+2k ≡ 2i 与 FFC 无关、输出下标即 i。
 * 放行条件：编译几何 n_ff ≤ 640（ACE 行边界为原生超集，不漏线程）且启动覆盖
 * grid*block 恰等于 n*n_ff（blocks_for 对 n_ff 为 256 倍数的几何无越界填充线程，
 * ACE 写入不越出原生输出区）。n_ff > 640 或覆盖有填充时回退原生。 */
int swiglu_il_filter(const void*, const size_t grid[3], const size_t block[3],
                     void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.n_ff <= 0 || g.n_ff > 640) return 0;
    const long long n = *(const long long*)args[2];
    if (n < 1) return 0;
    if ((size_t)grid[0] * block[0] != (size_t)n * (size_t)g.n_ff) return 0;
    return 1;
}

/* ===========================================================================
 * 9a：MoE decode / PLE / 路由 / bf16 GEMV 族。
 * 共性：原生启动点均为 blocks_for(...)/固定 256（或 128/512/1024）线程；
 * ACE 内核烘入 q4_lite 编译几何（n_embd=2048、hc=4、NG_HC_DIM=8192、
 * NG_HIST=9、KU=8），filter 校验宿主几何与启动覆盖一致，否则回退原生。
 * blocks_for 辅助（与 prefill/kernels.cu:140 同式）。 */
static inline size_t ace_blocks_for(long long n) {
    return n <= 0 ? 0 : (size_t)((n + 255) / 256);
}

/* history_advance_kernel(float* history, const float* normalized)：
 * 原生唯一启动点 ple.cu:213，grid=(NG_HC_DIM+255)/256、block 256。
 * ACE 烘入 NG_HC_DIM=8192、NG_HIST=9。 */
int moe_hist_advance_filter(const void*, const size_t grid[3], const size_t block[3],
                            void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.n_embd != 2048 || g.hc != 4) return 0;
    if (grid[0] != (8192 + 255) / 256) return 0;
    return 1;
}

/* gather_rows16_kernel(x, src, dst, n, width)：blocks_for(n*(width/8))、256。
 * width 烘入语义为任意 8 的倍数（per-row uint4 数运行期），无需几何校验。 */
int moe_gather_rows16_filter(const void*, const size_t grid[3], const size_t block[3],
                             void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[2]) return 0;   /* x、src、dst（src 可空时原生亦不启动） */
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const long long n = *(const long long*)args[3];
    const long long width = *(const long long*)args[4];
    if (n < 1 || width <= 0 || width % 8 != 0) return 0;
    if (grid[0] != ace_blocks_for(n * (width / 8))) return 0;
    return 1;
}

/* swiglu_pair4_kernel<false>（g, u, h16, n4）：blocks_for(n4)、256。
 * n4 为运行期参数，输出覆盖恰由启动决定，无需几何校验。 */
int moe_swiglu_pair4_filter(const void*, const size_t grid[3], const size_t block[3],
                            void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const long long n4 = *(const long long*)args[3];
    if (n4 < 1) return 0;
    if (grid[0] != ace_blocks_for(n4)) return 0;
    return 1;
}

/* gate_attn_kernel(a, qf, o16, n, ld16)：blocks_for(n)、256。n_head=16、
 * head_dim=256 烘入（q4_lite CompiledQsaQueryRows 几何，width=16*256=4096），
 * filter 仅校验启动覆盖。 */
int moe_gate_attn_filter(const void*, const size_t grid[3], const size_t block[3],
                         void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const long long n = *(const long long*)args[3];
    if (n < 1) return 0;
    if (grid[0] != ace_blocks_for(n)) return 0;
    return 1;
}

/* conv_residual_kernel(history, normalized, weights, hidden, gated, conv, result)：
 * 原生唯一启动点 native_ple_postops.cu:372，grid=D/256=32、block 256。
 * ACE 烘入 D=8192、HISTORY=9、N=2048。 */
int ple_conv_residual_filter(const void*, const size_t grid[3], const size_t block[3],
                             void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[4] || !args[5] || !args[6])
        return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.n_embd != 2048 || g.hc != 4) return 0;
    if (grid[0] != 8192 / 256) return 0;
    return 1;
}

/* gate_kernel(key, query, gate, scale)：原生启动点 native_ple_postops.cu:368/385/402/423/450，
 * grid=H（4）或 rows（T 的倍数）、block 512。ACE 烘入 N=2048（8 部分 lane
 * d=tid+j*512 覆盖 4096>=N，N<=2048 不漏线程；d<N 守卫防越界读）。 */
int ple_gate_filter(const void*, const size_t grid[3], const size_t block[3],
                    void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2]) return 0;
    if (block[0] != 512 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.n_embd != 2048) return 0;
    if (grid[0] < 1) return 0;
    return 1;
}

/* rms_rep_kernel(input, gamma, output)：native_ple_postops.cu:383-387，
 * grid=rows（T 的倍数）、block 1024。ACE 烘入 N=2048、H=4、eps=1e-6。 */
int ple_rms_rep_filter(const void*, const size_t grid[3], const size_t block[3],
                       void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2]) return 0;
    if (block[0] != 1024 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.n_embd != 2048 || g.hc != 4) return 0;
    if (grid[0] < 1) return 0;
    return 1;
}

/* weighted_rms_norm<1024>（input, gamma, output, n_cols, eps）：native_gr_norm.cu:103，
 * 2D grid (n_rows, n_tok)、block 1024；仅 n_cols>=1024 实例走此分支。
 * ACE 烘入 BlockSize=1024（col 步进），n_cols/eps 运行期直通。 */
int gr_rms_norm_w1024_filter(const void*, const size_t grid[3], const size_t block[3],
                             void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2]) return 0;
    if (block[0] != 1024 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[2] != 1 || grid[0] < 1 || grid[1] < 1) return 0;
    const int n_cols = *(const int*)args[3];
    if (n_cols < 1024) return 0;   /* <1024 走 weighted_rms_norm<256> 实例 */
    return 1;
}

/* norm<256>（input, gamma, output, n_cols, eps）：native_qsa.cu:140，
 * 1D grid (n_rows)、block 256。ACE 烘入 BlockSize=256，n_cols/eps 运行期直通。 */
int qsa_norm256_filter(const void*, const size_t grid[3], const size_t block[3],
                       void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const int n_cols = *(const int*)args[3];
    if (n_cols < 1) return 0;
    if (grid[0] < 1) return 0;
    return 1;
}

/* combine_k_vec4<false,false>（parts4, weights, shared4, output4, n4, sg）：
 * native_moe.cu:239，grid ((n4+127)/128, n_tok)、block 128。ACE 烘入 KU=8（q4_lite）；
 * n4=n_embd/4 由启动覆盖决定（parts 布局按 n4 运行期分解，与原生一致）。 */
int moe_combine_vec4_filter(const void*, const size_t grid[3], const size_t block[3],
                            void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[3]) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[2] != 1 || grid[0] < 1 || grid[1] < 1) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.n_expert_used != 8) return 0;   /* ace_moe_combine_vec4 烘入 KU=8 */
    const long long n4 = *(const long long*)args[4];
    if (n4 < 1 || n4 % 1 != 0) return 0;
    if (grid[0] != (size_t)((n4 + 127) / 128)) return 0;
    return 1;
}

/* moe_combine4_kernel（Dm, slot, w, shared, sg, bo, T, row_sd）：prefill
 * kernels.cu:6707，blocks_for(T*(N/4))、256。ACE 烘入 N=2048、KU=8（q4_lite）。 */
int moe_combine4_filter(const void*, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[4] || !args[5])
        return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.n_embd != 2048 || g.n_expert_used != 8) return 0;   /* ace_moe_combine4 烘入 KU=8 */
    const long long T = *(const long long*)args[6];
    if (T < 1) return 0;
    if (grid[0] != ace_blocks_for(T * (2048 / 4))) return 0;
    return 1;
}

/* route_kernel<8>（logits, ids, wout, T, ld）：prefill kernels.cu:6469，
 * grid ((T+7)/8)、block 256。ACE 烘入 KU=8（q4_lite）；REG=8 与模板实例一致
 * （符号即 <8> 实例），ld 运行期直通（每 lane 读 8 个、XOR 树覆盖 256 列，
 * ld>=256 时安全；route() 传 stride>=n_expert=256）。 */
int route_top8_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.n_expert_used != 8) return 0;   /* ace_route_top8 烘入 KU=8 */
    const long long T = *(const long long*)args[3];
    const long long ld = *(const long long*)args[4];
    if (T < 1 || ld < 256) return 0;
    if (grid[0] != (size_t)((T + 7) / 8)) return 0;
    return 1;
}

/* route_topk_logits_w64<256,8>（logits, ids, weights, n_tok）：native_router.cu:389，
 * grid ((n_tok+3)/4)、block dim3(64, min(n_tok,4))。ACE 烘入 NE=256、K=8、V=4。
 * 仅 STRATA_HIP_GFX906 构建编译此实例（符号存在即该构建）。NE/K 为模板实例
 * 常量（K=8 即 q4_lite n_expert_used），与宿主几何解耦，不校验 KU。 */
int route_topk_w64_filter(const void*, const size_t grid[3], const size_t block[3],
                          void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2]) return 0;
    if (block[0] != 64 || shared_mem != 0) return 0;
    if (block[1] < 1 || block[1] > 4 || block[2] != 1) return 0;
    if (grid[1] != 1 || grid[2] != 1 || grid[0] < 1) return 0;
    const int n_tok = *(const int*)args[3];
    if (n_tok < 1) return 0;
    if (block[1] != (size_t)(n_tok < 4 ? n_tok : 4)) return 0;
    if (grid[0] != (size_t)((n_tok + 3) / 4)) return 0;
    return 1;
}

/* bf16_f32_mmvf_kernel<256>（x, w, y, n_in, fast, n_out）：native_bf16.cu:2419，
 * grid=grid_pad(n_out, 256)、block 256。ACE 与原生同走运行期分支
 * （(fast&4)&&n_in==2048 / fast&&n_in==2560 / 通用），无烘入几何；
 * grid_pad 在 256 线程块下恒等，覆盖即 n_out 上取整。 */
int bf16_mmvf256_filter(const void*, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const int n_in = *(const int*)args[3];
    const int n_out = *(const int*)args[5];
    if (n_in < 1 || n_out < 1) return 0;
    /* 原生一个 block 计算一行：grid = grid_pad(n_out, 256)，gfx12 填充可能 > n_out；
     * ACE 内核以 BID_X >= n_out 早退，故 grid[0] >= n_out 即可。 */
    if (grid[0] < (size_t)n_out) return 0;
    return 1;
}

/* bf16_f32_mmvf_multi_kernel<256,2,true,false>（x, ldx, w, y, ldy, n_in, n_tok, fast）：
 * native_bf16.cu:155。grid=(n_out,1,1)、block=(256,1,1)。
 * ldx/ldy 为 int64_t 按值（args[1]/args[4] 各 8 字节），n_in/n_tok/fast 为 int（args[5..7] 各 4 字节）。
 * GRID_T=false → grid[1]==1；EXACT_T=true → n_tok>=2（内核无条件处理 2 token）。 */
int bf16_mmvf_multi_nt2_filter(const void*, const size_t grid[3], const size_t block[3],
                               void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[2] || !args[3]) return 0;  /* x, w, y non-null */
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const int n_in = *(const int*)args[5];
    const int n_tok = *(const int*)args[6];
    if (n_in < 2 || n_tok < 2) return 0;
    if (grid[0] < 1) return 0;  /* n_out = grid[0]，每块一行输出 */
    return 1;
}

/* QSA block_scores_kernel（qsa_select.cu:74）：
 * 签名 (const float* pooled, const float* dead, const float* q_idx,
 *       const int32_t* steps, int64_t max_blocks, float* out)
 * grid=(ceil(reach/8), nq), block=(256,1,1), shared_mem=0。
 * steps[qi*4+1]=n_kv、steps[qi*4+2]=n_bid 驻留设备内存，故仅校验几何与指针。 */
int block_scores_filter(const void*, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[5]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[0] < 1 || grid[1] < 1 || grid[2] != 1) return 0;
    const long long max_blocks = *(const long long*)args[4];
    if (max_blocks < 1) return 0;
    return 1;
}

/* QSA block_scores_multi_kernel（qsa_select.cu:2664）：native 9 参 ABI
 * (pooled, dead, q_idx, steps, int nq, int64 max_blocks, out, bool early_exit,
 *  QsaScoreRows srow 按值 136B) 展平为单个按值结构参数，规避 1B bool 与
 * 136B 按值结构体的窄参 ABI 细节。QsaScoreRows 布局：[pooled[8], dead[8], int n]。 */
struct AceBlockScoresMultiArgs {
    const float* pooled;
    const float* dead;
    const float* q_idx;
    const int* steps;
    int nq;
    long long max_blocks;
    float* out;
    int early_exit;
    const float* row_pooled[8];
    const float* row_dead[8];
    int srow_n;
};
static_assert(sizeof(AceBlockScoresMultiArgs) <= sizeof(AceGrArgs),
              "block_scores_multi packed args must fit in the gateway scratch (AceGrArgs)");

void adapt_bs_multi(void** args, void* scratch) {
    AceBlockScoresMultiArgs* d = (AceBlockScoresMultiArgs*)scratch;
    d->pooled = *(const float**)args[0];
    d->dead = *(const float**)args[1];
    d->q_idx = *(const float**)args[2];
    d->steps = *(const int**)args[3];
    d->nq = *(const int*)args[4];
    d->max_blocks = *(const long long*)args[5];
    d->out = *(float**)args[6];
    d->early_exit = *(const bool*)args[7] ? 1 : 0;
    const char* srow = (const char*)args[8];
    std::memcpy(d->row_pooled, srow, 64);
    std::memcpy(d->row_dead, srow + 64, 64);
    std::memcpy(&d->srow_n, srow + 128, 4);
    args[0] = scratch;
}

int block_scores_multi_filter(const void*, const size_t grid[3], const size_t block[3],
                              void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[6] || !args[8]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[0] < 1 || grid[1] != 1 || grid[2] != 1) return 0;
    const int nq = *(const int*)args[4];
    const long long max_blocks = *(const long long*)args[5];
    if (nq < 1 || nq > 8 || max_blocks < 1) return 0;
    return 1;
}

/* QSA block_topk_reg_kernel<33>（qsa_select.cu:1654）：
 * 签名 (const float* scores, const int32_t* steps, int64_t max_blocks,
 *       int64_t cap, int32_t* ids)
 * grid=(nq,1,1), block=(1024,1,1), shared_mem=0。 */
int block_topk_reg33_filter(const void*, const size_t grid[3], const size_t block[3],
                            void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[4]) return 0;
    if (block[0] != 1024 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[0] < 1 || grid[1] != 1 || grid[2] != 1) return 0;
    const long long max_blocks = *(const long long*)args[2];
    const long long cap = *(const long long*)args[3];
    if (max_blocks < 1 || cap < 1) return 0;
    return 1;
}

/* QSA block_topk_kernel（qsa_select.cu:103）：签名与 reg33 相同，block=(256,1,1)。 */
int block_topk_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[4]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[0] < 1 || grid[1] != 1 || grid[2] != 1) return 0;
    const long long max_blocks = *(const long long*)args[2];
    const long long cap = *(const long long*)args[3];
    if (max_blocks < 1 || cap < 1) return 0;
    return 1;
}
int block_topk_wide_filter(const void*, const size_t grid[3], const size_t block[3],
                           void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[4]) return 0;
    if (block[0] != 1024 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[0] < 1 || grid[1] != 1 || grid[2] != 1) return 0;
    const long long max_blocks = *(const long long*)args[2];
    const long long cap = *(const long long*)args[3];
    if (max_blocks < 1 || cap < 1) return 0;
    return 1;
}

/* KV append int8（kv_q8.cu:164）：15 参 ABI（末尾 bool fp8 由 filter 限定 false，
 * KvHostPools 64B 按值）展平为单个按值结构参数。KvHostPools 布局：
 * [k_pool, v_pool, k_q, v_q, k_scale, v_scale, k_q4, v_q4]（8 指针）。 */
struct AceKvAppendQ8Args {
    signed char* k_q;
    signed char* v_q;
    unsigned short* k_scale;
    unsigned short* v_scale;
    const int* table;
    const int* step;
    const float* kcur;
    const float* vcur;
    int kv_heads;
    int head_dim;
    int page_size;
    const void* host[8];
    int step_stride;
    int cur_stride;
};
static_assert(sizeof(AceKvAppendQ8Args) <= sizeof(AceGrArgs),
              "kv_append_q8 packed args must fit in the gateway scratch (AceGrArgs)");

void adapt_kv_append_q8(void** args, void* scratch) {
    AceKvAppendQ8Args* d = (AceKvAppendQ8Args*)scratch;
    d->k_q = *(signed char**)args[0];
    d->v_q = *(signed char**)args[1];
    d->k_scale = *(unsigned short**)args[2];
    d->v_scale = *(unsigned short**)args[3];
    d->table = *(const int**)args[4];
    d->step = *(const int**)args[5];
    d->kcur = *(const float**)args[6];
    d->vcur = *(const float**)args[7];
    d->kv_heads = *(const int*)args[8];
    d->head_dim = *(const int*)args[9];
    d->page_size = *(const int*)args[10];
    std::memcpy(d->host, args[11], 64);
    d->step_stride = *(const int*)args[12];
    d->cur_stride = *(const int*)args[13];
    args[0] = scratch;
}

int kv_append_q8_filter(const void*, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[4] ||
        !args[5] || !args[6] || !args[7] || !args[11]) return 0;
    if (block[0] != 64 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[2] < 2 || grid[2] % 2 != 0 || grid[0] < 1 || grid[1] < 1) return 0;
    const int kv_heads = *(const int*)args[8];
    const int head_dim = *(const int*)args[9];
    const int page_size = *(const int*)args[10];
    if (kv_heads < 1 || head_dim < 64 || head_dim % 64 != 0 || page_size < 1) return 0;
    if (grid[0] != (size_t)kv_heads || grid[1] != (size_t)(head_dim / 64)) return 0;
    if (*(const bool*)args[14]) return 0;  /* --kv fp8 路径回退原生 */
    return 1;
}

/* KV gather int8（kv_q8.cu:198）：13 参 ABI（末尾 bool fp8 由 filter 限定 false）。 */
int kv_gather_q8_filter(const void*, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[4] ||
        !args[5] || !args[6] || !args[10] || !args[11]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[0] < 1 || grid[1] != 1 || grid[2] != 1) return 0;
    const int kv_heads = *(const int*)args[7];
    const int head_dim = *(const int*)args[8];
    const int page_size = *(const int*)args[9];
    if (kv_heads < 1 || head_dim < 64 || head_dim % 64 != 0 || page_size < 1) return 0;
    if (*(const bool*)args[12]) return 0;  /* --kv fp8 路径回退原生 */
    return 1;
}

/* 9t：QSA kv_append 16-bit（qsa.cu:128/151）与 decode attention（qsa_decode_attn.cu:398/1590）。 */
struct AceKvAppend16Args {
    unsigned short* k_pool;
    unsigned short* v_pool;
    const int* table;
    const int* step;
    const int* steps;
    const float* kcur;
    const float* vcur;
    int kv_heads;
    int head_dim;
    int page_size;
    const unsigned short* host_k_pool;
    const unsigned short* host_v_pool;
    int step_stride;
    int cur_stride;
    int storage;
};
static_assert(sizeof(AceKvAppend16Args) <= sizeof(AceGrArgs),
              "kv append16 args must fit in gateway scratch");

struct AcePrefillKvAppendArgs {
    const float* K;
    const float* V;
    long long pos0;
    const int* table;
    long long page_size;
    unsigned short* k_pool;
    unsigned short* v_pool;
    signed char* k_q;
    signed char* v_q;
    unsigned short* k_scale;
    unsigned short* v_scale;
    unsigned short* host_k_pool;
    unsigned short* host_v_pool;
    signed char* host_k_q;
    signed char* host_v_q;
    unsigned short* host_k_scale;
    unsigned short* host_v_scale;
    unsigned char* host_k_q4;
    unsigned char* host_v_q4;
    unsigned short* stage_k_pool;
    unsigned short* stage_v_pool;
    signed char* stage_k_q;
    signed char* stage_v_q;
    unsigned short* stage_k_scale;
    unsigned short* stage_v_scale;
    unsigned char* stage_k_q4;
    unsigned char* stage_v_q4;
    long long ld_kv;
    int storage;
    int fp8;
};
static_assert(sizeof(AcePrefillKvAppendArgs) <= sizeof(AceGrArgs), "prefill kv append packed args fit scratch");

struct AceSamplerGreedyArgs {
    const float* logits;
    int n_vocab;
    const int* history;
    int history_len;
    int top_k;
    float top_p;
    float min_p;
    float temperature;
    int min_keep;
    int penalty_last_n;
    float penalty_repeat;
    float penalty_freq;
    float penalty_present;
    unsigned long long seed;
    unsigned long long counter;
    int greedy;
    const float* logit_bias;
    int gumbel;
    int pmin;
    int plen;
    int* out;
};
static_assert(sizeof(AceSamplerGreedyArgs) <= sizeof(AceGrArgs), "sampler greedy packed args fit scratch");

struct AceAppendLayersArgs {
    const float* raw0;
    long long raw_stride;
    const int32_t* pos_dev;
    int pos_stride;
    int n_steps;
    int pos_base;
    float epsilon;
    const float* gamma[16];
    const float* tail_src[16];
    float* tail[16];
    float* dead[16];
    float* pooled[16];
    int* block_pos[16];
    int max_cells;
    float theta_scale;
    float freq_scale;
    float corr_low;
    float corr_high;
    float ext_factor;
    float mscale;
    const int32_t* mtab;
    strata::kernels::RopeTab rt;
};
static_assert(sizeof(AceAppendLayersArgs) <= sizeof(AceGrArgs), "append_layers packed args fit scratch");

void adapt_prefill_kv_append(void** args, void* scratch) {
    AcePrefillKvAppendArgs* d = (AcePrefillKvAppendArgs*)scratch;
    d->K = *(const float**)args[0];
    d->V = *(const float**)args[1];
    d->pos0 = *(const long long*)args[2];
    d->table = *(const int**)args[3];
    d->page_size = *(const long long*)args[4];
    d->k_pool = *(unsigned short**)args[5];
    d->v_pool = *(unsigned short**)args[6];
    d->k_q = *(signed char**)args[7];
    d->v_q = *(signed char**)args[8];
    d->k_scale = *(unsigned short**)args[9];
    d->v_scale = *(unsigned short**)args[10];
    const strata::kernels::KvHostPools* host = (const strata::kernels::KvHostPools*)args[11];
    d->host_k_pool = host->k_pool;
    d->host_v_pool = host->v_pool;
    d->host_k_q = host->k_q;
    d->host_v_q = host->v_q;
    d->host_k_scale = host->k_scale;
    d->host_v_scale = host->v_scale;
    d->host_k_q4 = host->k_q4;
    d->host_v_q4 = host->v_q4;
    const strata::kernels::KvHostPools* stage = (const strata::kernels::KvHostPools*)args[12];
    d->stage_k_pool = stage->k_pool;
    d->stage_v_pool = stage->v_pool;
    d->stage_k_q = stage->k_q;
    d->stage_v_q = stage->v_q;
    d->stage_k_scale = stage->k_scale;
    d->stage_v_scale = stage->v_scale;
    d->stage_k_q4 = stage->k_q4;
    d->stage_v_q4 = stage->v_q4;
    d->ld_kv = *(const long long*)args[13];
    d->storage = *(const int*)args[14];
    d->fp8 = *(const int*)args[15];
    args[0] = scratch;
}

void adapt_sampler_greedy(void** args, void* scratch) {
    AceSamplerGreedyArgs* d = (AceSamplerGreedyArgs*)scratch;
    d->logits = *(const float**)args[0];
    d->n_vocab = *(const int*)args[1];
    d->history = *(const int**)args[2];
    d->history_len = *(const int*)args[3];
    const strata::kernels::SamplerParams* pp = (const strata::kernels::SamplerParams*)args[4];
    d->top_k = pp->top_k;
    d->top_p = pp->top_p;
    d->min_p = pp->min_p;
    d->temperature = pp->temperature;
    d->min_keep = pp->min_keep;
    d->penalty_last_n = pp->penalty_last_n;
    d->penalty_repeat = pp->penalty_repeat;
    d->penalty_freq = pp->penalty_freq;
    d->penalty_present = pp->penalty_present;
    d->seed = pp->seed;
    d->counter = pp->counter;
    d->greedy = pp->greedy ? 1 : 0;
    d->logit_bias = pp->logit_bias;
    d->gumbel = pp->gumbel ? 1 : 0;
    d->pmin = *(const int*)args[5];
    d->plen = *(const int*)args[6];
    d->out = *(int**)args[7];
    args[0] = scratch;
}

void adapt_append_layers(void** args, void* scratch) {
    AceAppendLayersArgs* d = (AceAppendLayersArgs*)scratch;
    d->raw0 = *(const float**)args[0];
    d->raw_stride = *(const long long*)args[1];
    d->pos_dev = *(const int32_t**)args[2];
    d->pos_stride = *(const int*)args[3];
    d->n_steps = *(const int*)args[4];
    d->pos_base = *(const int*)args[5];
    d->epsilon = *(const float*)args[6];
    const strata::kernels::QsaIndexerLayers* L = (const strata::kernels::QsaIndexerLayers*)args[7];
    for (int k = 0; k < 16; ++k) {
        d->gamma[k] = L->gamma[k];
        d->tail_src[k] = L->tail_src[k];
        d->tail[k] = L->tail[k];
        d->dead[k] = L->dead[k];
        d->pooled[k] = L->pooled[k];
        d->block_pos[k] = L->block_pos[k];
    }
    d->max_cells = *(const int*)args[8];
    d->theta_scale = *(const float*)args[9];
    d->freq_scale = *(const float*)args[10];
    d->corr_low = *(const float*)args[11];
    d->corr_high = *(const float*)args[12];
    d->ext_factor = *(const float*)args[13];
    d->mscale = *(const float*)args[14];
    d->mtab = *(const int32_t**)args[15];
    d->rt = *(const strata::kernels::RopeTab*)args[16];
    args[0] = scratch;
}

void adapt_qsa_kv_append16(void** args, void* scratch) {
    AceKvAppend16Args* d = (AceKvAppend16Args*)scratch;
    d->k_pool = *(unsigned short**)args[0];
    d->v_pool = *(unsigned short**)args[1];
    d->table = *(const int**)args[2];
    d->step = *(const int**)args[3];
    d->steps = 0;
    d->kcur = *(const float**)args[4];
    d->vcur = *(const float**)args[5];
    d->kv_heads = *(const int*)args[6];
    d->head_dim = *(const int*)args[7];
    d->page_size = *(const int*)args[8];
    const void* host = args[9];
    d->host_k_pool = ((const unsigned short* const*)host)[0];
    d->host_v_pool = ((const unsigned short* const*)host)[1];
    d->step_stride = 0;
    d->cur_stride = 0;
    d->storage = (int)*(const unsigned char*)args[10];
    args[0] = scratch;
}

void adapt_qsa_kv_append_steps16(void** args, void* scratch) {
    AceKvAppend16Args* d = (AceKvAppend16Args*)scratch;
    d->k_pool = *(unsigned short**)args[0];
    d->v_pool = *(unsigned short**)args[1];
    d->table = *(const int**)args[2];
    d->step = 0;
    d->steps = *(const int**)args[3];
    d->kcur = *(const float**)args[5];
    d->vcur = *(const float**)args[6];
    d->step_stride = *(const int*)args[4];
    d->cur_stride = *(const int*)args[7];
    d->kv_heads = *(const int*)args[8];
    d->head_dim = *(const int*)args[9];
    d->page_size = *(const int*)args[10];
    const void* host = args[11];
    d->host_k_pool = ((const unsigned short* const*)host)[0];
    d->host_v_pool = ((const unsigned short* const*)host)[1];
    d->storage = (int)*(const unsigned char*)args[12];
    args[0] = scratch;
}

int qsa_kv_append16_filter(const void*, const size_t grid[3], const size_t block[3],
                           void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[4] || !args[5] ||
        !args[9]) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const int kv_heads = *(const int*)args[6];
    const int head_dim = *(const int*)args[7];
    const int page_size = *(const int*)args[8];
    const int storage = (int)*(const unsigned char*)args[10];
    if (storage != 1 && storage != 2) return 0;
    if (kv_heads < 1 || head_dim < 1 || page_size < 1) return 0;
    if (*(const int* const*)args[2] == nullptr) return 0;
    return grid[0] == (size_t)((kv_heads * (long long)head_dim + 127) / 128) ? 1 : 0;
}

int qsa_kv_append_steps16_filter(const void*, const size_t grid[3], const size_t block[3],
                                 void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[5] || !args[6] ||
        !args[11]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    const int step_stride = *(const int*)args[4];
    const int cur_stride = *(const int*)args[7];
    const int kv_heads = *(const int*)args[8];
    const int head_dim = *(const int*)args[9];
    const int page_size = *(const int*)args[10];
    const int storage = (int)*(const unsigned char*)args[12];
    if (storage != 1 && storage != 2) return 0;
    if (kv_heads < 1 || head_dim < 1 || page_size < 1 || step_stride < 4 || cur_stride < 1) return 0;
    if (grid[0] != (size_t)((kv_heads * (long long)head_dim + 255) / 256)) return 0;
    return grid[2] == 1 ? 1 : 0;
}

struct AceQsaChunkArgs {
    const float* q;
    const unsigned short* k_pool;
    const unsigned short* v_pool;
    const int* page_table;
    const int* ids;
    const int* step;
    int n_kv_heads;
    int page_size;
    float scale;
    float* part_acc;
    float* part_m;
    float* part_l;
    int n_chunks;
    int cap;
    long long scratch_stride;
    int storage;
};
static_assert(sizeof(AceQsaChunkArgs) <= sizeof(AceGrArgs),
              "qsa attn chunk args must fit in gateway scratch");

void adapt_qsa_attn_chunk(void** args, void* scratch) {
    AceQsaChunkArgs* d = (AceQsaChunkArgs*)scratch;
    const strata::kernels::QsaAttnPools& p = *(const strata::kernels::QsaAttnPools*)args[1];
    d->q = *(const float* const*)args[0];
    d->k_pool = p.k_pool;
    d->v_pool = p.v_pool;
    d->page_table = p.page_table;
    d->ids = *(const int* const*)args[2];
    d->step = *(const int* const*)args[3];
    d->n_kv_heads = *(const int*)args[4];
    d->page_size = *(const int*)args[5];
    d->scale = *(const float*)args[6];
    d->part_acc = *(float* const*)args[7];
    d->part_m = *(float* const*)args[8];
    d->part_l = *(float* const*)args[9];
    d->n_chunks = *(const int*)args[10];
    d->cap = *(const int*)args[11];
    d->scratch_stride = *(const long long*)args[12];
    d->storage = (int)p.storage;
    args[0] = scratch;
}

int qsa_attn_chunk_f16_filter(const void*, const size_t grid[3], const size_t block[3],
                              void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[7] || !args[8] || !args[9])
        return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[0] < 1 || grid[1] < 1 || grid[2] < 1) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.head_dim != 256 || g.n_head / g.n_head_kv != 8) return 0;
    const strata::kernels::QsaAttnPools& p = *(const strata::kernels::QsaAttnPools*)args[1];
    const int storage = (int)p.storage;
    if (storage != 1 && storage != 2) return 0;
    if (!p.k_pool || !p.v_pool || !p.page_table) return 0;
    const int n_kv_heads = *(const int*)args[4];
    const int page_size = *(const int*)args[5];
    const int n_chunks = *(const int*)args[10];
    const int cap = *(const int*)args[11];
    if (n_kv_heads < 1 || page_size < 1 || n_chunks < 1 || cap < 1) return 0;
    if (grid[0] != (size_t)n_chunks || grid[1] != (size_t)n_kv_heads) return 0;
    return grid[0] == (size_t)((cap + 63) / 64) ? 1 : 0;
}

struct AceQsaChunkQ8Args {
    const float* q;
    const int* page_table;
    const signed char* k_q;
    const signed char* v_q;
    const unsigned short* k_scale;
    const unsigned short* v_scale;
    const int* ids;
    const int* step;
    int n_kv_heads;
    int page_size;
    float scale;
    float* part_acc;
    float* part_m;
    float* part_l;
    int n_chunks;
    int cap;
    long long scratch_stride;
};
static_assert(sizeof(AceQsaChunkQ8Args) <= sizeof(AceGrArgs),
              "qsa attn chunk q8 args must fit in gateway scratch");

void adapt_qsa_attn_chunk_q8(void** args, void* scratch) {
    AceQsaChunkQ8Args* d = (AceQsaChunkQ8Args*)scratch;
    const strata::kernels::QsaAttnPools& p = *(const strata::kernels::QsaAttnPools*)args[1];
    d->q = *(const float* const*)args[0];
    d->page_table = p.page_table;
    d->k_q = p.k_q;
    d->v_q = p.v_q;
    d->k_scale = p.k_scale;
    d->v_scale = p.v_scale;
    d->ids = *(const int* const*)args[2];
    d->step = *(const int* const*)args[3];
    d->n_kv_heads = *(const int*)args[4];
    d->page_size = *(const int*)args[5];
    d->scale = *(const float*)args[6];
    d->part_acc = *(float* const*)args[7];
    d->part_m = *(float* const*)args[8];
    d->part_l = *(float* const*)args[9];
    d->n_chunks = *(const int*)args[10];
    d->cap = *(const int*)args[11];
    d->scratch_stride = *(const long long*)args[12];
    args[0] = scratch;
}

int qsa_attn_chunk_q8_filter(const void*, const size_t grid[3], const size_t block[3],
                             void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[7] || !args[8] || !args[9])
        return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[0] < 1 || grid[1] < 1 || grid[2] < 1) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.head_dim != 256 || g.n_head / g.n_head_kv != 8) return 0;
    const strata::kernels::QsaAttnPools& p = *(const strata::kernels::QsaAttnPools*)args[1];
    if ((int)p.storage != 0) return 0;
    if (!p.k_q || !p.v_q || !p.k_scale || !p.v_scale || !p.page_table) return 0;
    const int n_kv_heads = *(const int*)args[4];
    const int page_size = *(const int*)args[5];
    const int n_chunks = *(const int*)args[10];
    const int cap = *(const int*)args[11];
    if (n_kv_heads < 1 || page_size < 1 || n_chunks < 1 || cap < 1) return 0;
    if (grid[0] != (size_t)n_chunks || grid[1] != (size_t)n_kv_heads) return 0;
    return grid[0] == (size_t)((cap + 63) / 64) ? 1 : 0;
}

/* KvStreamMap resolve/copy/reset 适配器与过滤器。Runs 布局与 kv_stream.cu 相同。 */
struct AceKvRuns {
    const unsigned char* src[4];
    unsigned char* dst[4];
    int len[4];
    int n;
};
struct AceKvResolveArgs {
    int* page_table;
    int* slot_block;
    int* slot_stamp;
    int* slot_ref;
    int* ctl;
    int* miss_block;
    int* miss_slot;
    long long n_blocks;
    long long n_slots;
    const int* ids;
    const int* steps;
    int n_q;
    int cap;
    int page_size;
};
struct AceKvCopyArgs {
    int* ctl;
    int* miss_block;
    int* miss_slot;
    const unsigned char* src[4];
    unsigned char* dst[4];
    int len[4];
    int n;
};
struct AceKvResetArgs {
    int* page_table;
    int* slot_block;
    int* slot_stamp;
    int* slot_ref;
    int* ctl;
    long long n_blocks;
    long long n_slots;
};
static_assert(sizeof(AceKvResolveArgs) <= sizeof(AceGrArgs), "kv resolve args scratch");
static_assert(sizeof(AceKvCopyArgs) <= sizeof(AceGrArgs), "kv copy args scratch");
static_assert(sizeof(AceKvResetArgs) <= sizeof(AceGrArgs), "kv reset args scratch");

void adapt_kv_resolve(void** args, void* scratch) {
    AceKvResolveArgs* d = (AceKvResolveArgs*)scratch;
    const strata::kernels::KvStreamMap& m = *(const strata::kernels::KvStreamMap*)args[0];
    d->page_table = m.page_table;
    d->slot_block = m.slot_block;
    d->slot_stamp = m.slot_stamp;
    d->slot_ref = m.slot_ref;
    d->ctl = m.ctl;
    d->miss_block = m.miss_block;
    d->miss_slot = m.miss_slot;
    d->n_blocks = m.n_blocks;
    d->n_slots = m.n_slots;
    d->ids = *(const int* const*)args[1];
    d->steps = *(const int* const*)args[2];
    d->n_q = *(const int*)args[3];
    d->cap = *(const int*)args[4];
    d->page_size = *(const int*)args[5];
    args[0] = scratch;
}
void adapt_kv_copy(void** args, void* scratch) {
    AceKvCopyArgs* d = (AceKvCopyArgs*)scratch;
    const strata::kernels::KvStreamMap& m = *(const strata::kernels::KvStreamMap*)args[0];
    const AceKvRuns& r = *(const AceKvRuns*)args[1];
    d->ctl = m.ctl;
    d->miss_block = m.miss_block;
    d->miss_slot = m.miss_slot;
    for (int i = 0; i < 4; ++i) {
        d->src[i] = r.src[i];
        d->dst[i] = r.dst[i];
        d->len[i] = r.len[i];
    }
    d->n = r.n;
    args[0] = scratch;
}
void adapt_kv_reset(void** args, void* scratch) {
    AceKvResetArgs* d = (AceKvResetArgs*)scratch;
    const strata::kernels::KvStreamMap& m = *(const strata::kernels::KvStreamMap*)args[0];
    d->page_table = m.page_table;
    d->slot_block = m.slot_block;
    d->slot_stamp = m.slot_stamp;
    d->slot_ref = m.slot_ref;
    d->ctl = m.ctl;
    d->n_blocks = m.n_blocks;
    d->n_slots = m.n_slots;
    args[0] = scratch;
}
int kv_resolve_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2]) return 0;
    if (block[0] != 1024 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[0] != 1 || grid[1] != 1 || grid[2] != 1) return 0;
    const strata::kernels::KvStreamMap& m = *(const strata::kernels::KvStreamMap*)args[0];
    if (!m.page_table || !m.slot_block || !m.slot_stamp || !m.slot_ref || !m.ctl ||
        !m.miss_block || !m.miss_slot) return 0;
    if (m.n_blocks < 1 || m.n_slots < 1) return 0;
    const int n_q = *(const int*)args[3];
    const int cap = *(const int*)args[4];
    const int page_size = *(const int*)args[5];
    if (n_q < 0 || cap < 0 || page_size < 1) return 0;
    return 1;
}
int kv_copy_filter(const void*, const size_t grid[3], const size_t block[3],
                   void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1]) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[0] != 96 || grid[1] != 1 || grid[2] != 1) return 0;
    const strata::kernels::KvStreamMap& m = *(const strata::kernels::KvStreamMap*)args[0];
    const AceKvRuns& r = *(const AceKvRuns*)args[1];
    if (!m.ctl || !m.miss_block || !m.miss_slot) return 0;
    if (r.n < 0 || r.n > 4) return 0;
    for (int i = 0; i < r.n; ++i) {
        if (r.len[i] < 0) return 0;
        if (r.len[i] > 0 && (!r.src[i] || !r.dst[i])) return 0;
    }
    return 1;
}
int kv_reset_filter(const void*, const size_t grid[3], const size_t block[3],
                    void** args, size_t shared_mem, void*) {
    if (!args || !args[0]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[0] != 128 || grid[1] != 1 || grid[2] != 1) return 0;
    const strata::kernels::KvStreamMap& m = *(const strata::kernels::KvStreamMap*)args[0];
    if (!m.page_table || !m.slot_block || !m.slot_stamp || !m.slot_ref || !m.ctl) return 0;
    if (m.n_blocks < 1 || m.n_slots < 1) return 0;
    return 1;
}

struct AcePconvHistArgs {
    float* hist;
    const float* qkv;
    long long T;
    long long qkv_ld;
    int C;
};
struct AcePconvL2Args {
    const float* hist;
    const float* qkv;
    const float* w;
    float* h;
    long long T;
    float eps;
    int C;
    int HK;
};
void adapt_pconv_hist(void** args, void* scratch) {
    AcePconvHistArgs* d = (AcePconvHistArgs*)scratch;
    d->hist = *(float* const*)args[0];
    d->qkv = *(const float* const*)args[1];
    d->T = *(const long long*)args[2];
    d->qkv_ld = *(const long long*)args[3];
    d->C = strata::core::kCompiledGeometry.ssm_conv_channels;
    args[0] = scratch;
}
void adapt_pconv_l2(void** args, void* scratch) {
    AcePconvL2Args* d = (AcePconvL2Args*)scratch;
    d->hist = *(const float* const*)args[0];
    d->qkv = *(const float* const*)args[1];
    d->w = *(const float* const*)args[2];
    d->h = *(float* const*)args[3];
    d->T = *(const long long*)args[4];
    d->eps = *(const float*)args[5];
    d->C = strata::core::kCompiledGeometry.ssm_conv_channels;
    d->HK = strata::core::kCompiledGeometry.ssm_k_heads;
    args[0] = scratch;
}
int pconv_hist_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !*(void* const*)args[0] || !*(void* const*)args[1]) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    const int C = strata::core::kCompiledGeometry.ssm_conv_channels;
    if (grid[0] != (size_t)((C + 127) / 128) || grid[1] != 1 || grid[2] != 1) return 0;
    const long long T = *(const long long*)args[2];
    const long long ld = *(const long long*)args[3];
    return (T >= 0 && ld > 0) ? 1 : 0;
}
int pconv_l2_filter(const void*, const size_t grid[3], const size_t block[3],
                    void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1] || !*(void* const*)args[2] ||
        !*(void* const*)args[3]) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    const int C = strata::core::kCompiledGeometry.ssm_conv_channels;
    const long long T = *(const long long*)args[4];
    if (T <= 0) return 0;
    if (grid[0] != (size_t)((C + 127) / 128)) return 0;
    if (grid[1] != (size_t)((T + 63) / 64) || grid[2] != 1) return 0;
    return 1;
}
int iota_pos_filter(const void*, const size_t grid[3], const size_t block[3],
                    void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !*(void* const*)args[0]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    const int rows = *(const int*)args[2];
    if (rows < 1) return 0;
    return (grid[0] == (size_t)((rows + 255) / 256) && grid[1] == 1 && grid[2] == 1) ? 1 : 0;
}

struct AceI8Args {
    const unsigned long long* grp_ptr;
    const int* grp_start;
    const int* n_groups;
    const int* tile_off;
    const int* ent_idx;
    const unsigned char* A;
    unsigned char* hq;
    float* out;
    long long n_embd;
    long long n_ff;
    unsigned long long gu_row;
    unsigned long long d_row;
    unsigned long long up_off;
    unsigned long long down_off;
    int bisect;
    int ft;
    int gu;
    int tm;
};
static_assert(sizeof(AceI8Args) <= sizeof(AceGrArgs), "i8 expert args scratch");
void adapt_i8_core(void** args, void* scratch, int tm) {
    AceI8Args* d = (AceI8Args*)scratch;
    const strata::kernels::NativeExpertLayout& L =
        *(const strata::kernels::NativeExpertLayout*)args[8];
    d->grp_ptr = *(const unsigned long long* const*)args[0];
    d->grp_start = *(const int* const*)args[1];
    d->n_groups = *(const int* const*)args[2];
    d->tile_off = *(const int* const*)args[3];
    d->ent_idx = *(const int* const*)args[4];
    d->A = *(const unsigned char* const*)args[5];
    d->hq = *(unsigned char* const*)args[6];
    d->out = *(float* const*)args[7];
    d->n_embd = L.n_embd;
    d->n_ff = L.n_ff;
    d->gu_row = L.gu_row;
    d->d_row = L.d_row;
    d->up_off = L.up_off;
    d->down_off = L.down_off;
    d->bisect = *(const int*)args[9];
    const void* hqptr = *(void* const*)args[6];
    d->gu = hqptr ? 1 : 0;
    d->ft = d->gu ? L.gu_type : L.d_type;
    d->tm = tm;
    args[0] = scratch;
}
void adapt_i8_tm2(void** args, void* scratch) { adapt_i8_core(args, scratch, 2); }
void adapt_i8_tm3(void** args, void* scratch) { adapt_i8_core(args, scratch, 3); }
void adapt_i8_tm4(void** args, void* scratch) { adapt_i8_core(args, scratch, 4); }
void adapt_i8b(void** args, void* scratch) { adapt_i8_core(args, scratch, 8); }
int i8_expert_filter(const void*, const size_t grid[3], const size_t block[3],
                     void** args, size_t shared_mem, void*) {
    (void)shared_mem;
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[4] ||
        !args[5] || !args[6] || !args[7] || !args[8] || !args[9]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] < 1 || grid[1] < 1 || grid[2] != 1) return 0;
    if (*(const int*)args[9] != 0) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1] || !*(void* const*)args[2] ||
        !*(void* const*)args[3] || !*(void* const*)args[4] || !*(void* const*)args[5] ||
        !*(void* const*)args[7]) return 0;
    const strata::kernels::NativeExpertLayout& L =
        *(const strata::kernels::NativeExpertLayout*)args[8];
    const int gu = (*(void* const*)args[6] != nullptr) ? 1 : 0;
    const int ft = gu ? L.gu_type : L.d_type;
    if (!(ft == 12 || ft == 13 || ft == 14 || ft == 23)) return 0;
    if (L.n_embd <= 0 || L.n_ff <= 0) return 0;
    return 1;
}
int i8b_expert_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    return i8_expert_filter(nullptr, grid, block, args, shared_mem, nullptr);
}

int qsa_attn_merge_filter(const void*, const size_t grid[3], const size_t block[3],
                          void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[4]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[0] < 1 || grid[1] < 1 || grid[2] != 1) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.head_dim != 256 || g.n_head / g.n_head_kv != 8) return 0;
    const int n_chunks = *(const int*)args[3];
    const long long stride = *(const long long*)args[5];
    if (n_chunks < 1 || stride < 0) return 0;
    return grid[0] == (size_t)g.n_head ? 1 : 0;
}

/* QSA indexer_key_append_kernel（qsa.cu:187）：15 参 ABI，
 * grid=(1,1,1), block=(idx_dim,1,1), shared_mem=idx_dim*8B。
 * ACE 内核内静态声明 s_mean[128]，filter 限定生产几何 idx_dim=128/r=4/n_rot=64，
 * 网关经 drop_shared 透传 0 动态共享内存。 */
int indexer_key_append_filter(const void*, const size_t grid[3], const size_t block[3],
                              void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[3] || !args[5] || !args[6] ||
        !args[7] || !args[8] || !args[12] || !args[13]) return 0;
    if (grid[0] != 1 || grid[1] != 1 || grid[2] != 1) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1 || shared_mem != 1024) return 0;
    const int idx_dim = *(const int*)args[9];
    const int r = *(const int*)args[10];
    const int n_rot = *(const int*)args[11];
    if (idx_dim != 128 || r != 4 || n_rot != 64) return 0;
    return 1;
}

/* 9d：dflash2 gemm_rows_kernel<4,1,8>/<4,4,4> 的按值 Df2Segs 镜像（sizeof=104） */
struct AceDf2Seg { const signed char* q; const unsigned short* d; float* y; int n_out; int row0; };
struct AceDf2Segs { AceDf2Seg s[3]; int n; };
static_assert(sizeof(AceDf2Seg) == 32 && sizeof(AceDf2Segs) == 104, "df2segs ABI");

int df2_gemm_rows_filter(const void*, const size_t grid[3], const size_t block[3],
                         void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[4]) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[2] != 1 || shared_mem != 0) return 0;
    const AceDf2Segs* segs = (const AceDf2Segs*)args[0];
    if (segs->n < 1 || segs->n > 3) return 0;
    const int n_in = *(const int*)args[3];
    const int ncols = *(const int*)args[4];
    if (n_in <= 0 || n_in % 512 != 0 || ncols < 1 || ncols > 8) return 0;
    return 1;
}

/* 9e：dflash2 conv_quant_kernel（grid=(ceil(H/32/8), rows), block=256） */
int conv_quant_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[3] || !args[6] || !args[7]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[2] != 1 || shared_mem != 0) return 0;
    const int H = *(const int*)args[4];
    const int group = *(const int*)args[5];
    const int block_len = *(const int*)args[8];
    if (H <= 0 || H % 32 != 0 || H > 7168 || group <= 0 || H % group != 0) return 0;
    if (block_len > 256) return 0;
    if (grid[0] != (size_t)((H / 32 + 7) / 8) || grid[1] < 1) return 0;
    return 1;
}

/* 9e：dflash2 conv_rms_quant_kernel（grid=(rows), block=1024，DF2_CONV_TILES=7） */
int conv_rms_quant_filter(const void*, const size_t grid[3], const size_t block[3],
                          void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[3] || !args[4] || !args[5] ||
        !args[10] || !args[11]) return 0;
    if (block[0] != 1024 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] != 1 || grid[2] != 1 || shared_mem != 0) return 0;
    const int H = *(const int*)args[7];
    const int group = *(const int*)args[8];
    const int block_len = *(const int*)args[12];
    if (H <= 0 || H % 32 != 0 || H > 7168 || group <= 0 || H % group != 0) return 0;
    if (block_len > 256) return 0;
    if (grid[0] < 1) return 0;
    return 1;
}

/* ===========================================================================
 * 9f：prefill 超连接族（prefill/kernels.cu：gr_silu4 / gr_mix_r /
 * gr_write_norm_rs）。ACE 内核烘入 q4_lite 编译几何（N=2048、HC=4、D=8192）。
 * 三内核的 act16 用原生零开销的 bf16 路径（g_act_f16==0）；prompt_f16 生效时
 * （STRATA_HIP_PROMPT_F16 或 gfx10x 默认）act16 改为 hf_sat，filter 拒绝并
 * 回退原生。判定与 prefill/gemm.cu prompt_f16() 一致。
 * 9m 起 to_bf16 / gr_norm_rs 由 getter 依据本开关选择 bf16 / hf_sat 实现。 */
bool ace_prefill_f16_active() {
    static std::atomic<int> cached[64];
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) {
        (void)hipGetLastError();
        return true;   /* 无法判定时保守回退原生 */
    }
    const int c = cached[dev].load(std::memory_order_relaxed);
    if (c != 0) return c == 2;
    const char* e = std::getenv("STRATA_HIP_PROMPT_F16");
    hipDeviceProp_t p{};
    if (hipGetDeviceProperties(&p, dev) != hipSuccess) {
        (void)hipGetLastError();
        p.gcnArchName[0] = 0;
        p.integrated = 0;
    }
#if defined(_WIN32)
    constexpr bool kWin = true;
#else
    constexpr bool kWin = false;
#endif
    const bool on = strata::core::prompt_f16_resolve(e, p.gcnArchName, p.integrated != 0, kWin);
    cached[dev].store(on ? 2 : 1, std::memory_order_relaxed);
    return on;
}

extern "C" int strata_ace_prefill_f16_active(void) { return ace_prefill_f16_active() ? 1 : 0; }

/* 三个内核的 ACE 打包参数（字段布局必须与 ace_kernels.c 的
 * strata_ace_gr_silu4_t / strata_ace_gr_mix_t / strata_ace_gr_wnr_t 一致）。 */
struct AceGrSilu4Args {
    const float* lo;
    unsigned int* lo16;
    long long n4;
    int act_f16;
};
struct AceGrMixArgs {
    const float* R;
    const float* rs;
    const float* w;
    const float* g;
    float* mixed;
    unsigned short* mixed16;
    long long Tn;
    unsigned short* mixed_h;
    unsigned short* mixed16_lo;
    int act_f16;
};
struct AceGrWnrArgs {
    float* R;
    const float* bo;
    const float* inj;
    long long inj_ld;
    const float* w;
    float eps;
    float* rs_out;
    unsigned short* xn16;
    unsigned short* xn16_lo;
    long long ldx;
    int f16img;
    int act_f16;
};
static_assert(sizeof(AceGrSilu4Args) <= sizeof(AceGrArgs), "gr_silu4 packed args fit scratch");
static_assert(sizeof(AceGrMixArgs) <= sizeof(AceGrArgs), "gr_mix_r packed args fit scratch");
static_assert(sizeof(AceGrWnrArgs) <= sizeof(AceGrArgs), "gr_write_norm_rs packed args fit scratch");

void adapt_gr_silu4(void** args, void* scratch) {
    AceGrSilu4Args* d = (AceGrSilu4Args*)scratch;
    d->lo = *(const float* const*)args[0];
    d->lo16 = *(unsigned int* const*)args[1];
    d->n4 = *(const long long*)args[2];
    d->act_f16 = ace_prefill_f16_active() ? 1 : 0;
    args[0] = scratch;
}

void adapt_gr_mix_r(void** args, void* scratch) {
    AceGrMixArgs* d = (AceGrMixArgs*)scratch;
    d->R = *(const float* const*)args[0];
    d->rs = *(const float* const*)args[1];
    d->w = *(const float* const*)args[2];
    d->g = *(const float* const*)args[3];
    d->mixed = *(float* const*)args[4];
    d->mixed16 = *(unsigned short* const*)args[5];
    d->Tn = *(const long long*)args[6];
    d->mixed_h = *(unsigned short* const*)args[7];
    d->mixed16_lo = *(unsigned short* const*)args[8];
    d->act_f16 = ace_prefill_f16_active() ? 1 : 0;
    args[0] = scratch;
}

void adapt_gr_write_norm_rs(void** args, void* scratch) {
    AceGrWnrArgs* d = (AceGrWnrArgs*)scratch;
    d->R = *(float* const*)args[0];
    d->bo = *(const float* const*)args[1];
    d->inj = *(const float* const*)args[2];
    d->inj_ld = *(const long long*)args[3];
    d->w = *(const float* const*)args[4];
    d->eps = *(const float*)args[5];
    d->rs_out = *(float* const*)args[6];
    d->xn16 = *(unsigned short* const*)args[7];
    d->xn16_lo = *(unsigned short* const*)args[8];
    d->ldx = *(const long long*)args[9];
    d->f16img = *(const int*)args[10];
    d->act_f16 = ace_prefill_f16_active() ? 1 : 0;
    args[0] = scratch;
}

/* gr_silu4_kernel(lo, lo16, n4)：blocks_for(n4)、256；几何 HC=4。 */
int gr_silu4_filter(const void*, const size_t grid[3], const size_t block[3],
                    void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] != 1 || grid[2] != 1 || shared_mem != 0) return 0;
    if (strata::core::kCompiledGeometry.hc != 4) return 0;
    const long long n4 = *(const long long*)args[2];
    if (n4 < 1) return 0;
    if (grid[0] != ace_blocks_for(n4)) return 0;
    return 1;
}

/* gr_mix_r_kernel(R, rs, w, g, mixed, mixed16, T, mixed_h, mixed16_lo)：
 * blocks_for(T*N)、256；几何 N=2048、HC=4。 */
int gr_mix_r_filter(const void*, const size_t grid[3], const size_t block[3],
                    void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] != 1 || grid[2] != 1 || shared_mem != 0) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.n_embd != 2048 || g.hc != 4) return 0;
    const long long T = *(const long long*)args[6];
    if (T < 1) return 0;
    if (grid[0] != ace_blocks_for(T * 2048)) return 0;
    return 1;
}

/* gr_write_norm_rs_kernel(R, bo, inj, inj_ld, w, eps, rs_out, xn16, xn16_lo,
 *                         ldx, f16img)：grid=(T*HC)、256；几何 N=2048、HC=4。 */
int gr_write_norm_rs_filter(const void*, const size_t grid[3], const size_t block[3],
                            void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[4] || !args[6] || !args[7]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] != 1 || grid[2] != 1 || shared_mem != 0) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.n_embd != 2048 || g.hc != 4) return 0;
    if (grid[0] < 4 || (grid[0] % 4) != 0) return 0;
    const long long inj_ld = *(const long long*)args[3];
    const long long ldx = *(const long long*)args[9];
    if (inj_ld < 1 || ldx < 1) return 0;
    return 1;
}



/* 9i：bf16 GEMV NT=8 / resident_plan / apply<false> / rms_rope_rows<false> */
int bf16_mmvf_multi256_nt8_filter(const void*, const size_t grid[3], const size_t block[3],
                                  void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[2] || !args[3]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[2] || !*(void* const*)args[3]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] < 1 || grid[1] != 1 || grid[2] != 1) return 0;
    const int n_in = *(const int*)args[5];
    const int n_tok = *(const int*)args[6];
    if (n_in <= 0 || (n_in % 2) != 0) return 0;
    if (n_tok < 1 || n_tok > 8) return 0;
    return 1;
}

int resident_plan_filter(const void*, const size_t grid[3], const size_t block[3],
                         void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[3] || !args[5] || !args[8]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[3] ||
        !*(void* const*)args[5] || !*(void* const*)args[8]) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] != 1 || grid[1] != 1 || grid[2] != 1) return 0;
    const int n = *(const int*)args[1];
    const int k = *(const int*)args[2];
    const int n_expert = *(const int*)args[4];
    const long long blob = *(const long long*)args[7];
    const long long capx = *(const long long*)args[9];
    if (n < 1 || n > 128 || k < 1 || n_expert < 1 || blob < 1 || capx < 1) return 0;
    return 1;
}

int apply_rope_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !args[11]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1] || !*(void* const*)args[11]) return 0;
    if (block[0] != 32 && block[0] != 128) return 0;
    if (block[1] != 1 || block[2] != 1) return 0;
    if (grid[2] != 1) return 0;
    const int rows = *(const int*)args[2];
    const int width = *(const int*)args[3];
    const int n_rot = *(const int*)args[4];
    if (rows < 1 || width <= 0 || (width % 2) != 0) return 0;
    if (n_rot <= 0 || n_rot > width || (n_rot % 2) != 0) return 0;
    if (grid[0] < 1 || grid[1] != (size_t)rows) return 0;
    return 1;
}

int rms_rope_rows_filter(const void*, const size_t grid[3], const size_t block[3],
                         void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[3] || !args[5]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[3] || !*(void* const*)args[5]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] < 1 || grid[1] != 1 || grid[2] != 1) return 0;
    const long long heads = *(const long long*)args[6];
    const long long dim = *(const long long*)args[7];
    if (heads < 1 || dim < 64 || dim > 256) return 0;
    return 1;
}

/* 9k：prefill 超连接写/广播/行归约、to_bf16、QSA tail、i8 量化/分块、dflash2 walk */
int gr_broadcast_filter(const void*, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !*(void* const*)args[0] || !*(void* const*)args[1]) return 0;
    if (strata::core::kCompiledGeometry.n_embd != 2048 || strata::core::kCompiledGeometry.hc != 4) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const long long T = *(const long long*)args[2];
    if (T <= 0) return 0;
    return grid[0] == (size_t)((T * 8192 + 255) / 256) ? 1 : 0;
}

int gr_write_filter(const void*, const size_t grid[3], const size_t block[3],
                    void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !args[2]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1] || !*(void* const*)args[2]) return 0;
    if (strata::core::kCompiledGeometry.n_embd != 2048 || strata::core::kCompiledGeometry.hc != 4) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const long long inj_ld = *(const long long*)args[3];
    const long long T = *(const long long*)args[4];
    if (T <= 0 || inj_ld <= 0) return 0;
    return grid[0] == (size_t)((T * 8192 + 255) / 256) ? 1 : 0;
}

int gr_norm_rs_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    for (int i = 0; i < 2; ++i)
        if (!args[i] || !*(void* const*)args[i]) return 0;
    for (int i = 0; i < 2; ++i)
        if (!args[3 + i] || !*(void* const*)args[3 + i]) return 0;
    if (strata::core::kCompiledGeometry.n_embd != 2048 || strata::core::kCompiledGeometry.hc != 4) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] < 4 || (grid[0] % 4) != 0 || grid[1] != 1 || grid[2] != 1) return 0;
    const long long ldx = *(const long long*)args[6];
    return ldx >= 2048 ? 1 : 0;
}

int to_bf16_filter(const void*, const size_t grid[3], const size_t block[3],
                   void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !*(void* const*)args[0] || !*(void* const*)args[1]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const long long n = *(const long long*)args[3];
    if (n <= 0) return 0;
    long long blocks = (n + 255) / 256;
    if (blocks > 4096) blocks = 4096;
    return grid[0] == (size_t)blocks ? 1 : 0;
}

int append_tail_filter(const void*, const size_t grid[3], const size_t block[3],
                       void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[3]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[3]) return 0;
    if (strata::core::kCompiledGeometry.idx_key_dim != 128 || strata::core::kCompiledGeometry.idx_block != 4) return 0;
    if (grid[0] != 3 || grid[1] != 1 || grid[2] != 1) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1) return 0;
    const long long n = *(const long long*)args[1];
    const long long p0 = *(const long long*)args[2];
    return n > 0 && p0 >= 0 ? 1 : 0;
}

int append_filter(const void*, const size_t grid[3], const size_t block[3],
                 void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (grid[0] != 1 || grid[1] != 1 || grid[2] != 1) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (strata::core::kCompiledGeometry.idx_key_dim != 128 || strata::core::kCompiledGeometry.idx_block != 4) return 0;
    return args[0] && args[1] && args[5] && args[7] && args[9] ? 1 : 0;
}

int append_first_filter(const void*, const size_t grid[3], const size_t block[3],
                       void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (grid[0] != 1 || grid[1] != 1 || grid[2] != 1) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (strata::core::kCompiledGeometry.idx_key_dim != 128 || strata::core::kCompiledGeometry.idx_block != 4) return 0;
    /* default TAB=false, E12_MODE=0, PAGED=false: pooled_q8/page_table may be null */
    return args[0] && args[1] && args[3] && args[4] ? 1 : 0;
}

int append_blocks_filter(const void*, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (strata::core::kCompiledGeometry.idx_key_dim != 128 || strata::core::kCompiledGeometry.idx_block != 4) return 0;
    /* default non-paged, non-e12 path: pooled_q8/page_table may be null */
    return args[0] && args[4] && args[6] && args[8] ? 1 : 0;
}

int append_layers_filter(const void*, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (strata::core::kCompiledGeometry.idx_key_dim != 128 || strata::core::kCompiledGeometry.idx_block != 4) return 0;
    return args[0] && args[2] && args[7] ? 1 : 0;
}

int prefill_kv_append_filter(const void*, const size_t grid[3], const size_t block[3],
                            void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (grid[1] != 2 || grid[2] != 8) return 0;
    if (block[0] != 64 || block[1] != 1 || block[2] != 1) return 0;
    if (!args[0] || !args[1] || !args[3]) return 0;
    /* fp8 path not migrated: only non-fp8 launches */
    if (args[15] && *(const int*)args[15] != 0) return 0;
    return 1;
}
int sampler_greedy_filter(const void*, const size_t grid[3], const size_t block[3],
                          void** args, size_t shared_mem, void*) {
    if (!args) return 0;
    if (!args[0] || !args[7]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[7]) return 0;
    const int nv = *(const int*)args[1];
    if (nv <= 0) return 0;
    if (block[0] == 0) return 0;
    return 1;
}

int i8_tiles_filter(const void*, const size_t grid[3], const size_t block[3],
                    void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !args[3]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1] || !*(void* const*)args[3]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] != 1 || grid[1] != 1 || grid[2] != 1) return 0;
    return *(const int*)args[2] > 0 ? 1 : 0;
}

int i8_quantize_filter(const void*, const size_t grid[3], const size_t block[3],
                       void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !*(void* const*)args[0] || !*(void* const*)args[1]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const long long n = *(const long long*)args[2];
    if (n <= 0 || (n % 32) != 0) return 0;
    return grid[0] == (size_t)((n + 255) / 256) ? 1 : 0;
}

int select_walk_filter(const void*, const size_t grid[3], const size_t block[3],
                       void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !args[3] || !args[4]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1] ||
        !*(void* const*)args[3] || !*(void* const*)args[4]) return 0;
    if (block[0] != 32 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] != 1 || grid[1] != 1 || grid[2] != 1) return 0;
    return *(const int*)args[2] >= 1 ? 1 : 0;
}

/* 9l：dequant_flat / dequant_gu —— 仅放行生产用到的 Q4_K/Q5_K/Q6_K/IQ4_XS */
static int ace_dequant_ty_ok(int ty) {
    return ty == 12 || ty == 13 || ty == 14 || ty == 23;
}

int dequant_flat_filter(const void*, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !args[2]) return 0;
    if (!*(void* const*)args[1] || !*(void* const*)args[2]) return 0;
    if (!ace_dequant_ty_ok(*(const int*)args[0])) return 0;
    if (block[0] != 32 || block[1] != 1 || block[2] != 1) return 0;
    return grid[1] == 1 && grid[2] == 1 && grid[0] >= 1 ? 1 : 0;
}

int dequant_gu_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !args[2] || !args[4]) return 0;
    if (!*(void* const*)args[1] || !*(void* const*)args[2] || !*(void* const*)args[4]) return 0;
    if (!ace_dequant_ty_ok(*(const int*)args[0])) return 0;
    if (*(const long long*)args[3] <= 0) return 0;
    if (block[0] != 32 || block[1] != 1 || block[2] != 1) return 0;
    return grid[1] == 2 && grid[2] == 1 && grid[0] >= 1 ? 1 : 0;
}

/* 9m：q8p_repack / conv_residual_batch / gdn_conv_commit_layers */
int q8p_repack_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !args[2]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1] || !*(void* const*)args[2]) return 0;
    if (*(const unsigned long long*)args[3] == 0) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    return grid[1] == 1 && grid[2] == 1 ? 1 : 0;
}

int conv_residual_batch_filter(const void*, const size_t grid[3], const size_t block[3],
                               void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !args[2] || !args[3] || !args[4]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1] || !*(void* const*)args[2] ||
        !*(void* const*)args[3] || !*(void* const*)args[4]) return 0;
    const int T = *(const int*)args[5];
    if (T <= 0) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    return grid[0] == (size_t)(((size_t)T * 8192 + 255) / 256) ? 1 : 0;
}

int gdn_conv_commit_layers_filter(const void*, const size_t grid[3], const size_t block[3],
                                  void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[2] || !args[5]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[2] || !*(void* const*)args[5]) return 0;
    const int C = *(const int*)args[4];
    if (C <= 0) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    return grid[0] == (size_t)((C + 255) / 256) && grid[2] == 1 ? 1 : 0;
}

int gdn_step_commit_layers_hi_filter(const void*, const size_t grid[3], const size_t block[3],
                                    void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[2] || !args[3] || !args[5] || !args[6] || !args[9]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[2] || !*(void* const*)args[5] ||
        !*(void* const*)args[6] || !*(void* const*)args[9]) return 0;
    const int h_v = *(const int*)args[8];
    const int h_k = *(const int*)args[7];
    if (h_v <= 0 || h_k <= 0) return 0;
    if (block[0] != 32 || block[1] != 4 || block[2] != 1) return 0;
    if (grid[1] != 4) return 0;
    return 1;
}

/* 9n：dflash2 topk_part / topk_merge / select_pair<Q4> */
int df2_topk_part_filter(const void*, const size_t grid[3], const size_t block[3],
                         void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[2] || !args[3]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[2] || !*(void* const*)args[3]) return 0;
    const int n = *(const int*)args[1];
    if (n <= 0 || (n + 63) / 64 > 4096) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    return grid[1] == 64 && grid[2] == 1 ? 1 : 0;
}

int df2_topk_merge_filter(const void*, const size_t grid[3], const size_t block[3],
                          void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    for (int i = 0; i < 5; ++i)
        if (!args[i] || !*(void* const*)args[i]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    return grid[1] == 1 && grid[2] == 1 ? 1 : 0;
}

int df2_select_pair_q4_filter(const void*, const size_t grid[3], const size_t block[3],
                              void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    for (int i = 0; i < 8; ++i)
        if (i != 5 && (!args[i] || !*(void* const*)args[i])) return 0;
    if (*(const int*)args[5] != 256) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    return grid[1] == 1 && grid[2] == 1 ? 1 : 0;
}

/* 9q：embed_rows_kernel（iq_kernels.cu:6557，grid=(n_embd/256, n_tok)，block=32）。
 * ty 仅放行 Q4_K/Q5_K/Q6_K/IQ4_XS（其余 GGUF 类型未实现 float 反量化）。 */
int embed_rows_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (block[0] != 32 || block[1] != 1 || block[2] != 1 || grid[2] != 1) return 0;
    if (grid[0] < 1 || grid[1] < 1) return 0;
    if (!args[1] || !args[3] || !args[5]) return 0;
    if (!*(const void* const*)args[1] || !*(const void* const*)args[3] ||
        !*(const void* const*)args[5]) return 0;
    const int ty = *(const int*)args[0];
    return (ty == 12 || ty == 13 || ty == 14 || ty == 23) ? 1 : 0;
}

/* 9j：mapped 拷贝 / rope 表 / dflash2 行工具 / logits 非有限 / iota / PLE 批 */
int copy_from_mapped_filter(const void*, const size_t grid[3], const size_t block[3],
                            void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !*(void* const*)args[0] || !*(void* const*)args[1]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] < 1 || grid[0] > 64 || grid[1] != 1 || grid[2] != 1) return 0;
    return *(const long long*)args[2] > 0 ? 1 : 0;
}

int copy_i32_from_mapped_filter(const void*, const size_t grid[3], const size_t block[3],
                                void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !*(void* const*)args[0] || !*(void* const*)args[1]) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] < 1 || grid[0] > 64 || grid[1] != 1 || grid[2] != 1) return 0;
    return *(const long long*)args[2] > 0 ? 1 : 0;
}

int rope_inv_filter(const void*, const size_t grid[3], const size_t block[3],
                    void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[1] || !*(void* const*)args[1]) return 0;
    if (block[0] != 64 || block[1] != 1 || block[2] != 1) return 0;
    return grid[0] == 1 && grid[1] == 1 && grid[2] == 1;
}

int rope_table_inv_filter(const void*, const size_t grid[3], const size_t block[3],
                          void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[2] || !args[3]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[2] || !*(void* const*)args[3]) return 0;
    if (block[0] != 64 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] != 1 || grid[2] != 1 || grid[0] < 1) return 0;
    const int rows = *(const int*)args[1];
    return rows >= 1 && grid[0] >= (size_t)rows ? 1 : 0;
}

int tap_rows_filter(const void*, const size_t grid[3], const size_t block[3],
                    void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !*(void* const*)args[0] || !*(void* const*)args[1]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] < 1 || grid[2] != 1) return 0;
    const long long n = *(const long long*)args[3];
    const int hc = *(const int*)args[4];
    if (n <= 0 || hc <= 0) return 0;
    return grid[0] == (size_t)((n + 255) / 256) ? 1 : 0;
}

int copy_rows_strided_filter(const void*, const size_t grid[3], const size_t block[3],
                             void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !*(void* const*)args[0] || !*(void* const*)args[1]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] < 1 || grid[0] > 256 || grid[1] != 1 || grid[2] != 1) return 0;
    const long long rows = *(const long long*)args[2];
    const int w4 = *(const int*)args[3];
    const int src_w4 = *(const int*)args[4];
    return rows > 0 && w4 > 0 && src_w4 >= w4 ? 1 : 0;
}

int copy_indexed_filter(const void*, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !args[3]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1] || !*(void* const*)args[3]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] < 1 || grid[0] > 64 || grid[1] != 1 || grid[2] != 1) return 0;
    return *(const long long*)args[4] > 0 ? 1 : 0;
}

int gather_rows_u4_filter(const void*, const size_t grid[3], const size_t block[3],
                          void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[2] || !args[4]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[2] || !*(void* const*)args[4]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] < 1 || grid[1] != 1 || grid[2] != 1) return 0;
    const long long row_e = *(const long long*)args[1];
    const long long n = *(const long long*)args[3];
    return row_e > 0 && n >= 0 ? 1 : 0;
}

int wait_flag_ge_filter(const void*, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !*(void* const*)args[0]) return 0;
    if (block[0] != 1 || block[1] != 1 || block[2] != 1) return 0;
    return grid[0] == 1 && grid[1] == 1 && grid[2] == 1;
}

int logits_nonfinite_filter(const void*, const size_t grid[3], const size_t block[3],
                            void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[3] || !*(void* const*)args[0] || !*(void* const*)args[3]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] != 16 || grid[1] < 1 || grid[2] != 1) return 0;
    const int n = *(const int*)args[1];
    const int per_block = *(const int*)args[2];
    return n > 0 && per_block > 0 ? 1 : 0;
}

int iota_filter(const void*, const size_t grid[3], const size_t block[3],
                void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !*(void* const*)args[0]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const long long n = *(const long long*)args[1];
    return n > 0 && grid[0] == (size_t)((n + 255) / 256) ? 1 : 0;
}

int broadcast_streams_filter(const void*, const size_t grid[3], const size_t block[3],
                             void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !*(void* const*)args[0] || !*(void* const*)args[1]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] < 1 || grid[2] != 1) return 0;
    const long long n = *(const long long*)args[2];
    const int hc = *(const int*)args[3];
    if (n <= 0 || hc <= 0) return 0;
    return grid[0] == (size_t)((n * (long long)hc + 255) / 256) ? 1 : 0;
}

int broadcast_batch_filter(const void*, const size_t grid[3], const size_t block[3],
                           void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !args[2]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1] || !*(void* const*)args[2]) return 0;
    if (strata::core::kCompiledGeometry.n_embd != 2048 || strata::core::kCompiledGeometry.hc != 4) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] < 1 || grid[1] != 1 || grid[2] != 1) return 0;
    const int T = *(const int*)args[3];
    if (T <= 0) return 0;
    return grid[0] == (size_t)(((long long)T * 8192 + 255) / 256) ? 1 : 0;
}

int history_batch_filter(const void*, const size_t grid[3], const size_t block[3],
                         void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1]) return 0;
    if (strata::core::kCompiledGeometry.n_embd != 2048 || strata::core::kCompiledGeometry.hc != 4) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] != 32 || grid[1] != 1 || grid[2] != 1) return 0;
    return *(const int*)args[2] > 0 ? 1 : 0;
}

/* 9h：dflash2 norm_rope_qk / kv_ring / attn_merge<false> / attn_part */
int norm_rope_qk_filter(const void*, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    for (int i = 0; i < 7; ++i)
        if (!args[i] || !*(void* const*)args[i]) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] < 1 || grid[2] != 1) return 0;
    const int q_heads = *(const int*)args[7];
    const int k_heads = *(const int*)args[8];
    if (q_heads <= 0 || k_heads <= 0) return 0;
    if (grid[1] != (size_t)(q_heads + k_heads)) return 0;
    return 1;
}

int kv_ring_filter(const void*, const size_t grid[3], const size_t block[3],
                   void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    for (int i = 0; i < 7; ++i)
        if (!args[i] || !*(void* const*)args[i]) return 0;
    if (!args[11] || !*(void* const*)args[11]) return 0;   /* epoch_ptr */
    if (block[0] != 128 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] < 1 || grid[1] < 1 || grid[2] != 1) return 0;
    const int slots = *(const int*)args[7];
    const int heads = *(const int*)args[8];
    if (slots <= 0 || heads <= 0 || grid[1] != (size_t)heads) return 0;
    return 1;
}

int attn_merge_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !args[3] || !args[4]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1] ||
        !*(void* const*)args[3] || !*(void* const*)args[4]) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] != 1 || grid[2] != 1 || grid[0] < 1) return 0;
    const int window = *(const int*)args[2];
    const int block_rows = *(const int*)args[5];
    if (window < 1) return 0;
    if (block_rows != 8 && block_rows != 16) return 0;
    const size_t per_group = (size_t)block_rows * 4;
    if ((grid[0] % per_group) != 0) return 0;
    return 1;
}

int attn_part_filter(const void*, const size_t grid[3], const size_t block[3],
                     void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    static const int ptrs[9] = {0, 1, 2, 3, 4, 5, 10, 13, 12}; /* 12 tag 可空 */
    for (int i = 0; i < 9; ++i) {
        const int k = ptrs[i];
        if (!args[k]) return 0;
        if (k != 12 && !*(void* const*)args[k]) return 0;
    }
    if (block[0] != 128 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] < 1 || grid[1] < 1 || grid[2] != 1) return 0;
    const int ring_slots = *(const int*)args[6];
    const int window = *(const int*)args[7];
    const int kv_heads = *(const int*)args[8];
    const int groups_per_kv = *(const int*)args[9];
    const int variant = *(const int*)args[11];
    const int block_rows = *(const int*)args[15];
    const int q_heads = *(const int*)args[16];
    if (variant != 0) return 0;
    if (ring_slots < 1 || window < 1 || kv_heads < 1 || groups_per_kv < 1) return 0;
    if (block_rows != 8 && block_rows != 16) return 0;
    const int nsplit = block_rows >> 3;
    if (q_heads < 4 || (q_heads % 4) != 0) return 0;
    if ((grid[0] % (size_t)nsplit) != 0) return 0;
    if (q_heads != 4 * (int)(grid[0] / (size_t)nsplit)) return 0;
    return 1;
}

/* 9g：dflash2 q8_tile/swiglu_quant/quant_rows/rms_quant（DF2 平面量化族） */
int q8_tile_filter(const void*, const size_t grid[3], const size_t block[3],
                   void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] != 1 || grid[2] != 1 || shared_mem != 0) return 0;
    const int n_in = *(const int*)args[3];
    const long long count = *(const long long*)args[4];
    if (n_in <= 0 || (n_in % 32) != 0 || count < 1) return 0;
    if (grid[0] != (size_t)((count + 255) / 256)) return 0;
    return 1;
}

int df2_swiglu_quant_filter(const void*, const size_t grid[3], const size_t block[3],
                            void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[3] || !args[4]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[2] != 1 || shared_mem != 0) return 0;
    const int I = *(const int*)args[2];
    if (I <= 0 || (I % 32) != 0 || grid[1] < 1) return 0;
    if (grid[0] != (size_t)((I / 32 + 7) / 8)) return 0;
    return 1;
}

int df2_quant_rows_filter(const void*, const size_t grid[3], const size_t block[3],
                          void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[2] || !args[3]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[2] != 1 || shared_mem != 0) return 0;
    const int K = *(const int*)args[1];
    if (K <= 0 || (K % 32) != 0 || grid[1] < 1) return 0;
    if (grid[0] != (size_t)((K / 32 + 7) / 8)) return 0;
    return 1;
}

int df2_rms_quant_filter(const void*, const size_t grid[3], const size_t block[3],
                         void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[5] || !args[6]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] != 1 || grid[2] != 1 || shared_mem != 0) return 0;
    const int N = *(const int*)args[3];
    if (N <= 0 || (N % 32) != 0 || grid[0] < 1) return 0;
    return 1;
}

void register_migrated(const void* native_func, ace_kernel_t kernel,
                       ace_dtype_t dtype, const int* arg_sizes, int nargs,
                       ace_gateway_filter_fn filter, ace_gateway_filter_fn gw_filter) {
    if (!native_func || !kernel) return;
    ace_error_t e = ace_gateway_register_kernel(native_func, kernel, dtype,
                                                arg_sizes, nargs, gw_filter);
    if (e != ACE_OK) {
        if (std::getenv("STRATA_ACE_GATEWAY_DEBUG"))
            std::fprintf(stderr, "[ACE gate] register failed: %s\n", ace_error_string(e));
        return;
    }
    if (g_migrated_count < MIGRATED_CAP) {
        g_migrated[g_migrated_count].native_func = native_func;
        g_migrated[g_migrated_count].filter = filter;
        g_migrated_index[native_func] = g_migrated_count;
        ++g_migrated_count;
    }
}

/* 迁移表条目：按 ELF mangled 符号名登记，避免改动任何 .cu 内核源码。
 * arg_sizes: >0 为按值传递的字节数，<=0 为设备指针。 */
struct migration_entry_t {
    const char* symbol;
    ace_kernel_t (*get_kernel)(void);
    ace_dtype_t dtype;
    const int* arg_sizes;
    int nargs;
    ace_gateway_filter_fn filter;
    /* 非空表示原生内核按值接收编译期结构体，启动前需先经适配器转成 ACE 参数 */
    void (*adapt)(void** args, void* scratch);
    bool drop_shared;
};

void register_migrations() {
    /* 第六批：GDN groups 路径 4 条目共用单参数（按值打包结构） */
    static const int gdn_step_args[1] = {(int)sizeof(AceGdnStepArgs)};
    /* 第七批：GDN conv_l2 族（multi 9 参 / groups 8 参经适配器打包为单个按值
     * AceConvArgs；ACE 内核签名为 void ace_gdn_conv_l2(strata_ace_conv_t a)，
     * 故网关侧 nargs=1、arg_sizes[0]=sizeof(AceConvArgs)）。 */
    static const int conv_args[1] = {(int)sizeof(AceConvArgs)};
    /* 第八批：GDN ab（按值打包）+ prefill 三内核（直通） */
    static const int ab_args[1] = {(int)sizeof(AceAbArgs)};
    static const int gates4_args[6] = {0, 0, 0, 0, 0, (int)sizeof(long long)};
    static const int conv_pre_args[5] = {0, 0, 0, 0, (int)sizeof(long long)};
    static const int l2_pre_args[2] = {0, (int)sizeof(float)};
    /* 8b：GDN prefill 递归两内核（rec_quad_pp 6 参 / out_norm_loop<false> 7 参直通） */
    static const int rec_pp_args[6] = {0, 0, 0, 0, 0, (int)sizeof(long long)};
    static const int out_norm_args[7] = {0, 0, (int)sizeof(float), 0, 0,
                                         (int)sizeof(long long), (int)sizeof(long long)};
    static const int widen_args[3] = {0, 0, (int)sizeof(long long)};
    static const int swiglu_args[4] = {0, 0, 0, (int)sizeof(long long)};
    static const int q8_1_ll_args[3] = {0, 0, (int)sizeof(long long)};
    static const int q8_1_i_args[3] = {0, 0, (int)sizeof(int)};
    static const int gate_args[5] = {0, 0, 0, (int)sizeof(int), (int)sizeof(int)};
    static const int vec4_args[3] = {0, 0, (int)sizeof(int)};
    static const int ptr3_args[3] = {0, 0, 0};
    static const int post_args[7] = {0, 0, 0, 0, (int)sizeof(int), (int)sizeof(int), (int)sizeof(float)};
    static const int swiglu_il_args[3] = {0, 0, (int)sizeof(long long)};
    static const int dequant_packed_args[8] = {0, 0, (int)sizeof(long long), (int)sizeof(long long),
                                               (int)sizeof(long long), (int)sizeof(long long),
                                               (int)sizeof(long long), 0};
    static const int q8p_wave_args[8] = {0, 0, 0, 0, (int)sizeof(int), (int)sizeof(int),
                                         (int)sizeof(int), (int)sizeof(int)};
    static const int mmvq_wave_q80_args[5] = {0, 0, 0, (int)sizeof(int), (int)sizeof(int)};
    static const int swiglu_quantize_args[4] = {0, 0, 0, (int)sizeof(int)};
    static const int swiglu_q8_1_entries_args[6] = {0, 0, 0, 0, (int)sizeof(int), 0};
    static const int gr_args[1] = {(int)sizeof(AceGrArgs)};
    static const int moe_gu_args[1] = {(int)sizeof(AceGuArgs)};
    static const int moe_dn_args[1] = {(int)sizeof(AceDnArgs)};
    static const int moe_gu_iq_args[1] = {(int)sizeof(AceGuIqArgs)};
    static const int moe_dn_lds_args[1] = {(int)sizeof(AceDnLdsArgs)};
    /* 第四批：GR postops（down_silu / pre_gated / post_multi） */
    static const int gr_down_silu_args[3] = {0, (int)sizeof(int), (int)sizeof(float)};
    static const int gr_pre_gated_args[6] = {0, 0, 0, (int)sizeof(int), (int)sizeof(int), (int)sizeof(float)};
    static const int gr_post_multi_args[10] = {0, 0, 0, 0, (int)sizeof(int), (int)sizeof(int),
                                               (int)sizeof(float), 8, 8, 8};
    /* 9a：MoE decode / PLE / 路由 / bf16 GEMV 族（全直通，签名与原生 ABI 一致） */
    static const int hist_adv_args[2] = {0, 0};
    static const int gather16_args[5] = {0, 0, 0, (int)sizeof(long long), (int)sizeof(long long)};
    static const int gate_attn_args[5] = {0, 0, 0, (int)sizeof(long long), (int)sizeof(long long)};
    static const int swiglu_p4_args[4] = {0, 0, 0, (int)sizeof(long long)};
    static const int conv_res_args[7] = {0, 0, 0, 0, 0, 0, 0};
    static const int ple_gate_args[4] = {0, 0, 0, (int)sizeof(float)};
    static const int rms_rep_args[3] = {0, 0, 0};
    static const int wnorm1024_args[5] = {0, 0, 0, (int)sizeof(int), (int)sizeof(float)};
    static const int norm256_args[5] = {0, 0, 0, (int)sizeof(int), (int)sizeof(float)};
    static const int comb_vec4_args[6] = {0, 0, 0, 0, (int)sizeof(long long), 0};
    static const int comb4_args[8] = {0, 0, 0, 0, 0, 0, (int)sizeof(long long), 0};
    static const int route8_args[5] = {0, 0, 0, (int)sizeof(long long), (int)sizeof(long long)};
    static const int topk64_args[4] = {0, 0, 0, (int)sizeof(int)};
    static const int mmvf_args[6] = {0, 0, 0, (int)sizeof(int), (int)sizeof(int), (int)sizeof(int)};
    /* 9b：i8_put_record 直通（I8RecArg 512B 按值 + dst 指针 + nw int） */
    static const int i8rec_args[3] = {512, 0, (int)sizeof(int)};
    /* 9b：bf16_f32_mmvf_multi<256,2,true,false>（x, ldx, w, y, ldy, n_in, n_tok, fast） */
    static const int mmvf_multi_nt2_args[8] = {0, (int)sizeof(long long), 0, 0,
                                               (int)sizeof(long long), (int)sizeof(int),
                                               (int)sizeof(int), (int)sizeof(int)};
    /* 9b：QSA block_scores（pooled, dead, q_idx, steps, max_blocks:int64, out） */
    static const int block_scores_args[6] = {0, 0, 0, 0, (int)sizeof(long long), 0};
    /* 9b：QSA block_scores_multi（适配器展平为单个按值结构参数） */
    static const int bs_multi_args[1] = {(int)sizeof(AceBlockScoresMultiArgs)};
    /* 9b：QSA block_topk_reg_kernel<33>（scores, steps, max_blocks:int64, cap:int64, ids） */
    static const int topk_reg33_args[5] = {0, 0, (int)sizeof(long long), (int)sizeof(long long), 0};
    /* 9b：QSA block_topk_kernel（参照 radix select，256 线程） */
    static const int topk_args[5] = {0, 0, (int)sizeof(long long), (int)sizeof(long long), 0};
    /* 9c：KV append int8（适配器展平为单个按值结构参数） */
    static const int kv_append_q8_args[1] = {(int)sizeof(AceKvAppendQ8Args)};
    /* 9t：QSA 16-bit KV append 与 decode attention（适配器展平） */
    static const int qsa_append16_args[1] = {(int)sizeof(AceKvAppend16Args)};
    static const int qsa_chunk_args[1] = {(int)sizeof(AceQsaChunkArgs)};
    static const int qsa_chunk_q8_args[1] = {(int)sizeof(AceQsaChunkQ8Args)};
    static const int kv_resolve_args[1] = {(int)sizeof(AceKvResolveArgs)};
    static const int kv_copy_args[1] = {(int)sizeof(AceKvCopyArgs)};
    static const int kv_reset_args[1] = {(int)sizeof(AceKvResetArgs)};
    static const int pconv_hist_args[1] = {(int)sizeof(AcePconvHistArgs)};
    static const int pconv_l2_args[1] = {(int)sizeof(AcePconvL2Args)};
    static const int iota_pos_args[3] = {0, (int)sizeof(int), (int)sizeof(int)};
    static const int i8_expert_args[1] = {(int)sizeof(AceI8Args)};
    static const int qsa_merge_args[6] = {0, 0, 0, (int)sizeof(int), 0, (int)sizeof(long long)};
    /* 9c：KV gather int8（13 参直通，末尾 bool fp8 由 filter 限定 false） */
    static const int kv_gather_q8_args[13] = {0, 0, 0, 0, 0, 0, 0,
                                              (int)sizeof(int), (int)sizeof(int), (int)sizeof(int),
                                              0, 0, (int)sizeof(bool)};
    /* 9c：QSA indexer_key_append（15 参直通） */
    static const int indexer_append_args[15] = {0, 0, (int)sizeof(int), 0, (int)sizeof(float),
                                                0, 0, 0, 0, (int)sizeof(int), (int)sizeof(int),
                                                (int)sizeof(int), 0, 0, 0};
    /* 9d：dflash2 gemm_rows（按值 Df2Segs + xq/xd + n_in/ncols，共 5 参） */
    static const int df2_gemm_args[5] = {(int)sizeof(AceDf2Segs), 0, 0,
                                         (int)sizeof(int), (int)sizeof(int)};
    /* 9e：dflash2 conv_quant（9 参）与 conv_rms_quant（13 参）直通参数 */
    static const int conv_quant_args[9] = {0, 0, (int)sizeof(int), 0, (int)sizeof(int),
                                           (int)sizeof(int), 0, 0, (int)sizeof(int)};
    /* 9g：dflash2 q8_tile/swiglu_quant/quant_rows/rms_quant（直通 ABI） */
    static const int q8_tile_args[5] = {0, 0, 0, (int)sizeof(int), (int)sizeof(long long)};
    static const int swiglu_quant_args[5] = {0, 0, (int)sizeof(int), 0, 0};
    static const int quant_rows_args[4] = {0, (int)sizeof(int), 0, 0};
    static const int rms_quant_args[7] = {0, 0, 0, (int)sizeof(int), (int)sizeof(float), 0, 0};
    /* 9h：dflash2 norm_rope_qk / kv_ring / attn_merge<false> / attn_part */
    static const int norm_rope_qk_args[10] = {0, 0, 0, 0, 0, 0, 0,
                                              (int)sizeof(int), (int)sizeof(int), (int)sizeof(float)};
    static const int kv_ring_args[12] = {0, 0, 0, 0, 0, 0, 0,
                                         (int)sizeof(int), (int)sizeof(int), (int)sizeof(float), 0, 0};
    static const int attn_merge_args[6] = {0, 0, (int)sizeof(int), 0, 0, (int)sizeof(int)};
    static const int attn_part_args[17] = {0, 0, 0, 0, 0, 0,
                                           (int)sizeof(int), (int)sizeof(int), (int)sizeof(int), (int)sizeof(int),
                                           0, (int)sizeof(int), 0, 0, (int)sizeof(int),
                                           (int)sizeof(int), (int)sizeof(int)};
    /* 9i：bf16 GEMV NT=8 / resident_plan / apply<false> / rms_rope_rows<false> */
    static const int bf16_mmvf_multi256_nt8_args[8] = {0, (int)sizeof(long long), 0, 0,
                                                       (int)sizeof(long long), (int)sizeof(int),
                                                       (int)sizeof(int), (int)sizeof(int)};
    static const int resident_plan_args[13] = {0, (int)sizeof(int), (int)sizeof(int), 0,
                                               (int)sizeof(int), 0, 0, (int)sizeof(long long),
                                               0, (int)sizeof(long long), 0, (int)sizeof(int), 0};
    static const int apply_rope_args[14] = {0, 0, (int)sizeof(int), (int)sizeof(int), (int)sizeof(int),
                                            (int)sizeof(float), (int)sizeof(float), (int)sizeof(float),
                                            (int)sizeof(float), (int)sizeof(float), (int)sizeof(float),
                                            0, 0, (int)sizeof(strata::kernels::RopeTab)};
    static const int rms_rope_rows_args[18] = {0, (int)sizeof(long long), (int)sizeof(long long), 0,
                                               (int)sizeof(long long), 0, (int)sizeof(long long),
                                               (int)sizeof(long long), (int)sizeof(float),
                                               (int)sizeof(long long), (int)sizeof(float), (int)sizeof(float),
                                               (int)sizeof(float), (int)sizeof(float), (int)sizeof(float),
                                               (int)sizeof(float), 0,
                                               (int)sizeof(strata::kernels::RopeTab)};
    /* 9j：mapped 拷贝 / rope 表 / dflash2 行工具 / logits 非有限 / iota / PLE 批 */
    static const int copy_from_mapped_args[3] = {0, 0, (int)sizeof(long long)};
    static const int copy_i32_from_mapped_args[3] = {0, 0, (int)sizeof(long long)};
    static const int rope_inv_args[2] = {(int)sizeof(float), 0};
    static const int rope_table_inv_args[4] = {0, (int)sizeof(int), 0, 0};
    static const int tap_rows_args[5] = {0, 0, (int)sizeof(long long), (int)sizeof(long long), (int)sizeof(int)};
    static const int copy_rows_strided_args[5] = {0, 0, (int)sizeof(long long), (int)sizeof(int),
                                                  (int)sizeof(int)};
    static const int copy_indexed_args[5] = {0, 0, (int)sizeof(long long), 0, (int)sizeof(long long)};
    static const int gather_rows_u4_args[5] = {0, (int)sizeof(long long), 0, (int)sizeof(long long), 0};
    static const int wait_flag_ge_args[2] = {0, (int)sizeof(unsigned int)};
    static const int logits_nonfinite_args[4] = {0, (int)sizeof(int), (int)sizeof(int), 0};
    static const int iota_args[2] = {0, (int)sizeof(long long)};
    static const int broadcast_streams_args[4] = {0, 0, (int)sizeof(long long), (int)sizeof(int)};
    static const int broadcast_batch_args[4] = {0, 0, 0, (int)sizeof(int)};
    static const int history_batch_args[3] = {0, 0, (int)sizeof(int)};
    /* 9k：prefill 超连接写/广播/行归约、to_bf16、QSA tail、i8 量化/分块、dflash2 walk */
    static const int gr_broadcast_args[3] = {0, 0, (int)sizeof(long long)};
    static const int gr_write_args[5] = {0, 0, 0, (int)sizeof(long long), (int)sizeof(long long)};
    static const int gr_norm_rs_args[8] = {0, 0, (int)sizeof(float), 0, 0, 0,
                                           (int)sizeof(long long), (int)sizeof(int)};
    static const int to_bf16_args[4] = {0, 0, 0, (int)sizeof(long long)};
    static const int append_tail_args[4] = {0, (int)sizeof(long long), (int)sizeof(long long), 0};
    static const int append_args[20] = {0, 0, (int)sizeof(int), (int)sizeof(int), (int)sizeof(int), 0,
                                       (int)sizeof(float), 0, 0, 0, 0, (int)sizeof(int),
                                       (int)sizeof(float), (int)sizeof(float), (int)sizeof(float),
                                       (int)sizeof(float), (int)sizeof(float), (int)sizeof(float),
                                       0, (int)sizeof(strata::kernels::RopeTab)};
    static const int append_first_args[16] = {0, 0, (int)sizeof(float), 0, 0, (int)sizeof(float),
                                             (int)sizeof(float), (int)sizeof(float), (int)sizeof(float),
                                             (int)sizeof(float), (int)sizeof(float), 0,
                                             (int)sizeof(strata::kernels::RopeTab), 0, 0, 0};
    static const int append_blocks_args[23] = {0, (int)sizeof(long long), (int)sizeof(long long),
                                              (int)sizeof(int), 0, (int)sizeof(float), 0, 0, 0, 0,
                                              (int)sizeof(long long), (int)sizeof(long long),
                                              (int)sizeof(float), (int)sizeof(float), (int)sizeof(float),
                                              (int)sizeof(float), (int)sizeof(float), (int)sizeof(float),
                                              0, (int)sizeof(strata::kernels::RopeTab), 0, 0, 0};
    static const int append_layers_args[1] = {(int)sizeof(AceAppendLayersArgs)};
    static const int prefill_kv_append_args[1] = {(int)sizeof(AcePrefillKvAppendArgs)};
    static const int sampler_greedy_args[1] = {(int)sizeof(AceSamplerGreedyArgs)};
    static const int i8_tiles_args[4] = {0, 0, (int)sizeof(int), 0};
    static const int i8_quantize_args[3] = {0, 0, (int)sizeof(long long)};
    static const int select_walk_args[5] = {0, 0, (int)sizeof(int), 0, 0};
    /* 9l：dequant_flat / dequant_gu */
    static const int dequant_flat_args[4] = {(int)sizeof(int), 0, 0, 0};
    static const int dequant_gu_args[6] = {(int)sizeof(int), 0, 0,
                                           (int)sizeof(long long), 0, 0};
    /* 9m */
    static const int q8p_repack_args[4] = {0, 0, 0, (int)sizeof(size_t)};
    static const int conv_residual_batch_args[6] = {0, 0, 0, 0, 0, (int)sizeof(int)};
    static const int gdn_conv_commit_layers_args[6] = {0, (int)sizeof(long long), 0,
                                                       (int)sizeof(long long),
                                                       (int)sizeof(int), 0};
    static const int gdn_step_commit_layers_hi_args[11] = {0, (int)sizeof(long long), 0,
                                                          (int)sizeof(long long),
                                                          (int)sizeof(int), 0, 0,
                                                          (int)sizeof(long long),
                                                          (int)sizeof(int), (int)sizeof(int), 0};
    /* 9n */
    static const int df2_topk_part_args[4] = {0, (int)sizeof(int), 0, 0};
    static const int df2_topk_merge_args[5] = {0, 0, 0, 0, 0};
    static const int df2_select_pair_args[8] = {0, 0, 0, 0, 0, (int)sizeof(int), 0, 0};
    /* 9q */
    static const int embed_rows_args[6] = {(int)sizeof(int), 0, (int)sizeof(size_t),
                                           0, (int)sizeof(long long), 0};
    /* 9f：prefill 超连接族（经适配器打包为单个按值结构参数） */
    static const int gr_silu4_args[1] = {(int)sizeof(AceGrSilu4Args)};
    static const int gr_mix_r_args[1] = {(int)sizeof(AceGrMixArgs)};
    static const int gr_write_norm_rs_args[1] = {(int)sizeof(AceGrWnrArgs)};
    static const int conv_rms_quant_args[13] = {0, 0, (int)sizeof(int), 0, 0, 0, 0,
                                                (int)sizeof(int), (int)sizeof(int),
                                                (int)sizeof(float), 0, 0, (int)sizeof(int)};

    const migration_entry_t table[] = {
#define STRATA_I8_SYM(T, GU, TM, NR) \
        "_ZN6strata7kernels12_GLOBAL__N_19i8_kernelILi" #T "ELb" #GU "ELi" #TM "ELb" #NR "ELb0EEEvPKyPKiS6_S6_S6_PK10block_q8_1PS7_PfNS0_18NativeExpertLayoutEi"
#define STRATA_I8_GET(T, GU, TM, NR) \
        strata_ace_get_i8_t##T##_gu##GU##_tm##TM##_nr##NR
#define STRATA_I8_ROW(T, GU, TM, NR) \
        { STRATA_I8_SYM(T, GU, TM, NR), STRATA_I8_GET(T, GU, TM, NR), ACE_DTYPE_FLOAT32, \
          i8_expert_args, 1, i8_expert_filter, adapt_i8_tm##TM, true },
#define STRATA_I8_ROW_TM(T, GU, TM) STRATA_I8_ROW(T, GU, TM, 0) STRATA_I8_ROW(T, GU, TM, 1)
#define STRATA_I8_ROW_GU(T, GU) STRATA_I8_ROW_TM(T, GU, 2) STRATA_I8_ROW_TM(T, GU, 3) STRATA_I8_ROW_TM(T, GU, 4)
#define STRATA_I8_ROW_T(T) STRATA_I8_ROW_GU(T, 0) STRATA_I8_ROW_GU(T, 1)
        /* prefill i8 专家内核（Qwen4 格式 12/13/14/23，TM2..4，NR 复用到同 TM） */
        STRATA_I8_ROW_T(12)
        STRATA_I8_ROW_T(13)
        STRATA_I8_ROW_T(14)
        STRATA_I8_ROW_T(23)
        {"_ZN6strata7kernels12_GLOBAL__N_110i8b_kernelILi12ELb0EEEvPKyPKiS6_S6_S6_PK10block_q8_1PS7_PfNS0_18NativeExpertLayoutEi",
         strata_ace_get_i8b_t12_gu0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, i8b_expert_filter, adapt_i8b, true},
        {"_ZN6strata7kernels12_GLOBAL__N_110i8b_kernelILi12ELb1EEEvPKyPKiS6_S6_S6_PK10block_q8_1PS7_PfNS0_18NativeExpertLayoutEi",
         strata_ace_get_i8b_t12_gu1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, i8b_expert_filter, adapt_i8b, true},
        {"_ZN6strata7kernels12_GLOBAL__N_110i8b_kernelILi13ELb0EEEvPKyPKiS6_S6_S6_PK10block_q8_1PS7_PfNS0_18NativeExpertLayoutEi",
         strata_ace_get_i8b_t13_gu0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, i8b_expert_filter, adapt_i8b, true},
        {"_ZN6strata7kernels12_GLOBAL__N_110i8b_kernelILi13ELb1EEEvPKyPKiS6_S6_S6_PK10block_q8_1PS7_PfNS0_18NativeExpertLayoutEi",
         strata_ace_get_i8b_t13_gu1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, i8b_expert_filter, adapt_i8b, true},
        {"_ZN6strata7kernels12_GLOBAL__N_110i8b_kernelILi14ELb0EEEvPKyPKiS6_S6_S6_PK10block_q8_1PS7_PfNS0_18NativeExpertLayoutEi",
         strata_ace_get_i8b_t14_gu0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, i8b_expert_filter, adapt_i8b, true},
        {"_ZN6strata7kernels12_GLOBAL__N_110i8b_kernelILi14ELb1EEEvPKyPKiS6_S6_S6_PK10block_q8_1PS7_PfNS0_18NativeExpertLayoutEi",
         strata_ace_get_i8b_t14_gu1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, i8b_expert_filter, adapt_i8b, true},
        {"_ZN6strata7kernels12_GLOBAL__N_110i8b_kernelILi23ELb0EEEvPKyPKiS6_S6_S6_PK10block_q8_1PS7_PfNS0_18NativeExpertLayoutEi",
         strata_ace_get_i8b_t23_gu0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, i8b_expert_filter, adapt_i8b, true},
        {"_ZN6strata7kernels12_GLOBAL__N_110i8b_kernelILi23ELb1EEEvPKyPKiS6_S6_S6_PK10block_q8_1PS7_PfNS0_18NativeExpertLayoutEi",
         strata_ace_get_i8b_t23_gu1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, i8b_expert_filter, adapt_i8b, true},
        /* 第六批：GDN groups 路径——生产 batch decode（STRATA_BATCH_GDN_GROUPS=1
         * 默认开启）的实际路径。旧 <true,false> 14 参直通条目只覆盖非 groups
         * 窗口形态（旧 gdn_filter 要求 grid[1]==1 且 state 非空，groups 启动
         * state=nullptr 全部被拒），生产 GDN 每 decode 步 100% 原生回退。
         * 现 4 个模板实例（ALL_OUT x Q）共用 ACE 内核 ace_gdn_step_norm_groups
         * （运行期 all_out/qout 分支），各绑薄适配器写入模板常量；groups 与
         * 非 groups 形态、窗口与 commit、无 q8 与 q8 融合全部覆盖。
         * filter 在进网关前判定（is_migrated），adapt 条目向网关注册时 filter
         * 传 nullptr（args 已被适配器改写，网关侧不得再校验原 16 参表）。 */
        {"_ZN6strata7kernels12_GLOBAL__N_126gdn_step_norm_multi_kernelILb1ELb0EEEvPfPKfiS5_S5_S5_S5_fS3_iiiPKiiPNS1_6GdnQ81ENS0_9GdnGroupsE",
         strata_ace_get_gdn_step_norm_groups, ACE_DTYPE_FLOAT32, gdn_step_args, 1, gdn_groups_filter, adapt_gdn_tt},
        {"_ZN6strata7kernels12_GLOBAL__N_126gdn_step_norm_multi_kernelILb0ELb0EEEvPfPKfiS5_S5_S5_S5_fS3_iiiPKiiPNS1_6GdnQ81ENS0_9GdnGroupsE",
         strata_ace_get_gdn_step_norm_groups, ACE_DTYPE_FLOAT32, gdn_step_args, 1, gdn_groups_filter, adapt_gdn_ff},
        {"_ZN6strata7kernels12_GLOBAL__N_126gdn_step_norm_multi_kernelILb1ELb1EEEvPfPKfiS5_S5_S5_S5_fS3_iiiPKiiPNS1_6GdnQ81ENS0_9GdnGroupsE",
         strata_ace_get_gdn_step_norm_groups, ACE_DTYPE_FLOAT32, gdn_step_args, 1, gdn_groups_filter, adapt_gdn_ttq},
        {"_ZN6strata7kernels12_GLOBAL__N_126gdn_step_norm_multi_kernelILb0ELb1EEEvPfPKfiS5_S5_S5_S5_fS3_iiiPKiiPNS1_6GdnQ81ENS0_9GdnGroupsE",
         strata_ace_get_gdn_step_norm_groups, ACE_DTYPE_FLOAT32, gdn_step_args, 1, gdn_groups_filter, adapt_gdn_fq},
        /* 第七批：GDN conv_l2 族——multi（窗口/commit）与 groups（batch decode
         * 每 slot 独立 conv 历史）共享 ACE 内核 ace_gdn_conv_l2（运行期 grp_n
         * 分支）。adapt 条目注册网关时 filter 传 nullptr（args 已被适配器改写）。 */
        {"_ZN6strata7kernels12_GLOBAL__N_124gdn_conv_l2_multi_kernelEPfPKfS4_S2_iifib",
         strata_ace_get_gdn_conv_l2, ACE_DTYPE_FLOAT32, conv_args, 1, conv_multi_filter, adapt_conv_multi},
        {"_ZN6strata7kernels12_GLOBAL__N_125gdn_conv_l2_groups_kernelENS0_13GdnConvGroupsEPKfS4_Pfiifb",
         strata_ace_get_gdn_conv_l2, ACE_DTYPE_FLOAT32, conv_args, 1, conv_groups_filter, adapt_conv_groups},
        /* 第八批：GDN ab 投影 <1,true>/<2,true>（decode 热路径；NARROW 模板常量
         * 由薄适配器写入 max_t）+ prefill GDN 三内核（q4_lite 几何烘焙 + filter
         * 校验；Qwen4 实测启动清单收敛批次） */
        {"_ZN6strata7kernels12_GLOBAL__N_119gdn_ab_multi_kernelILi1ELb1EEEvPKfPKtS6_S4_S4_PfS7_iiii",
         strata_ace_get_gdn_ab, ACE_DTYPE_FLOAT32, ab_args, 1, ab_n1_filter, adapt_ab_n1},
        {"_ZN6strata7kernels12_GLOBAL__N_119gdn_ab_multi_kernelILi2ELb1EEEvPKfPKtS6_S4_S4_PfS7_iiii",
         strata_ace_get_gdn_ab, ACE_DTYPE_FLOAT32, ab_args, 1, ab_n2_filter, adapt_ab_n2},
        {"_ZN6strata7kernels12_GLOBAL__N_119gdn_ab_multi_kernelILi3ELb1EEEvPKfPKtS6_S4_S4_PfS7_iiii",
         strata_ace_get_gdn_ab, ACE_DTYPE_FLOAT32, ab_args, 1, ab_n3_filter, adapt_ab_n3},
        {"_ZN6strata7kernels12_GLOBAL__N_119gdn_ab_multi_kernelILi4ELb1EEEvPKfPKtS6_S4_S4_PfS7_iiii",
         strata_ace_get_gdn_ab, ACE_DTYPE_FLOAT32, ab_args, 1, ab_n4_filter, adapt_ab_n4},
        {"_ZN6strata7kernels12_GLOBAL__N_119gdn_ab_multi_kernelILi5ELb1EEEvPKfPKtS6_S4_S4_PfS7_iiii",
         strata_ace_get_gdn_ab, ACE_DTYPE_FLOAT32, ab_args, 1, ab_n5_filter, adapt_ab_n5},
        {"_ZN6strata7kernels12_GLOBAL__N_119gdn_ab_multi_kernelILi6ELb1EEEvPKfPKtS6_S4_S4_PfS7_iiii",
         strata_ace_get_gdn_ab, ACE_DTYPE_FLOAT32, ab_args, 1, ab_n6_filter, adapt_ab_n6},
        {"_ZN6strata7kernels12_GLOBAL__N_119gdn_ab_multi_kernelILi8ELb0EEEvPKfPKtS6_S4_S4_PfS7_iiii",
         strata_ace_get_gdn_ab, ACE_DTYPE_FLOAT32, ab_args, 1, ab_n8_filter, adapt_ab_n8},
        {"_ZN6strata7prefill12_GLOBAL__N_117gdn_gates4_kernelEPK15HIP_vector_typeIfLj4EES5_S5_PS3_S6_l",
         strata_ace_get_gdn_gates4, ACE_DTYPE_FLOAT32, gates4_args, 6, gdn_gates4_filter},
        {"_ZN6strata7prefill12_GLOBAL__N_115gdn_conv_kernelEPfPKfS4_S2_l",
         strata_ace_get_gdn_conv_pre, ACE_DTYPE_FLOAT32, conv_pre_args, 5, gdn_conv_pre_filter},
        {"_ZN6strata7prefill12_GLOBAL__N_113gdn_l2_kernelEPff",
         strata_ace_get_gdn_l2_pre, ACE_DTYPE_FLOAT32, l2_pre_args, 2, gdn_l2_pre_filter},
        /* 8b：GDN prefill 递归两内核（STRATA_GDN_HEAD=1 + STRATA_GDN_PP=1 +
         * STRATA_GDN_NOY=1 的 gfx906 默认生产路径；几何烘入 q4_lite + filter 校验） */
        {"_ZN6strata7prefill12_GLOBAL__N_122gdn_rec_quad_pp_kernelEPfPKfS4_S4_S2_l",
         strata_ace_get_gdn_rec_quad_pp, ACE_DTYPE_FLOAT32, rec_pp_args, 6, gdn_rec_pp_filter},
        {"_ZN6strata7prefill12_GLOBAL__N_124gdn_out_norm_loop_kernelILb0EEEvPKfS4_fPfPtll",
         strata_ace_get_gdn_out_norm_loop, ACE_DTYPE_FLOAT32, out_norm_args, 7, gdn_out_norm_loop_filter},
        {"_ZN6strata7prefill12_GLOBAL__N_123rdna2_f16_to_f32_kernelEPK6__halfPfl",
         strata_ace_get_rdna2_f16_to_f32, ACE_DTYPE_FLOAT32, widen_args, 3, nullptr},
        {"_ZN6strata7prefill12_GLOBAL__N_124rdna2_bf16_to_f32_kernelEPKtPfl",
         strata_ace_get_rdna2_bf16_to_f32, ACE_DTYPE_FLOAT32, widen_args, 3, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_121swiglu_entries_kernelEPKfS3_Pfx",
         strata_ace_get_swiglu_entries, ACE_DTYPE_FLOAT32, swiglu_args, 4, nullptr},
        {"_ZN6strata7prefill12_GLOBAL__N_115copy_i32_kernelEPiPKil",
         strata_ace_get_copy_i32, ACE_DTYPE_FLOAT32, widen_args, 3, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_120quantize_q8_1_kernelEPKfP10block_q8_1x",
         strata_ace_get_quantize_q8_1, ACE_DTYPE_FLOAT32, q8_1_ll_args, 3, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_127native_quantize_q8_1_kernelEPKfPNS1_8Q81BlockEi",
         strata_ace_get_quantize_q8_1_i32, ACE_DTYPE_FLOAT32, q8_1_i_args, 3, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_14gateEPKfS3_Pfii",
         strata_ace_get_gate, ACE_DTYPE_FLOAT32, gate_args, 5, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_130sigmoid_scale_rows_vec4_kernelEP15HIP_vector_typeIfLj4EEPKfi",
         strata_ace_get_sigmoid_scale_rows_vec4, ACE_DTYPE_FLOAT32, vec4_args, 3, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_116broadcast_kernelEPKfS3_Pf",
         strata_ace_get_broadcast, ACE_DTYPE_FLOAT32, ptr3_args, 3, broadcast_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_14postEPKfS3_S3_Pfiif",
         strata_ace_get_post, ACE_DTYPE_FLOAT32, post_args, 7, nullptr},
        {"_ZN6strata7prefill12_GLOBAL__N_116swiglu_il_kernelEPKfPtl",
         strata_ace_get_swiglu_il, ACE_DTYPE_FLOAT32, swiglu_il_args, 3, swiglu_il_filter},
        /* 第三批：dequant_q8_0_packed<H16,true> */
        {"_ZN6strata7kernels12_GLOBAL__N_126dequant_q8_0_packed_kernelINS1_3H16ELb1EEEvPKaPK6__halflllllPT_",
         strata_ace_get_dequant_q8_0_packed_h16, ACE_DTYPE_FLOAT32, dequant_packed_args, 8, nullptr},
        /* native_swiglu_quantize_q8_1_kernel：已按 __fmul_rn/__fdividef/__fadd_rn/__expf
         * 逐位对齐（见 ace_kernels.c strata_ace_swiglu_q8_1），启用迁移。 */
        {"_ZN6strata7kernels12_GLOBAL__N_134native_swiglu_quantize_q8_1_kernelEPKfS3_PNS1_8Q81BlockEi",
         strata_ace_get_native_swiglu_quantize_q8_1, ACE_DTYPE_FLOAT32, swiglu_quantize_args, 4, nullptr},
        /* swiglu_q8_1_entries_kernel：与 native_swiglu_quantize_q8_1 共用 SwiGLU+q8_1 位级主体 */
        {"_ZN6strata7kernels12_GLOBAL__N_126swiglu_q8_1_entries_kernelEPKfS3_PKiS5_iP10block_q8_1",
         strata_ace_get_swiglu_q8_1_entries, ACE_DTYPE_FLOAT32, swiglu_q8_1_entries_args, 6, swiglu_q8_1_entries_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_130native_q8_0_packed_wave_kernelILi1ELi1ELi2ELb0EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_ace_q8p_wave_nc1_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_130native_q8_0_packed_wave_kernelILi2ELi1ELi2ELb0EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_ace_q8p_wave_nc2_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_130native_q8_0_packed_wave_kernelILi3ELi1ELi2ELb0EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_ace_q8p_wave_nc3_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_130native_q8_0_packed_wave_kernelILi4ELi1ELi2ELb0EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_ace_q8p_wave_nc4_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_130native_q8_0_packed_wave_kernelILi5ELi1ELi2ELb0EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_ace_q8p_wave_nc5_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_130native_q8_0_packed_wave_kernelILi6ELi1ELi2ELb0EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_ace_q8p_wave_nc6_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_130native_q8_0_packed_wave_kernelILi7ELi1ELi2ELb0EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_ace_q8p_wave_nc7_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_130native_q8_0_packed_wave_kernelILi8ELi1ELi2ELb0EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_ace_q8p_wave_nc8_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_130native_q8_0_packed_wave_kernelILi1ELi1ELi4ELb0EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_ace_q8p_wave_nc1_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_130native_q8_0_packed_wave_kernelILi2ELi1ELi4ELb0EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_ace_q8p_wave_nc2_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_130native_q8_0_packed_wave_kernelILi3ELi1ELi4ELb0EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_ace_q8p_wave_nc3_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_130native_q8_0_packed_wave_kernelILi4ELi1ELi4ELb0EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_ace_q8p_wave_nc4_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_130native_q8_0_packed_wave_kernelILi5ELi1ELi4ELb0EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_ace_q8p_wave_nc5_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_130native_q8_0_packed_wave_kernelILi6ELi1ELi4ELb0EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_ace_q8p_wave_nc6_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_130native_q8_0_packed_wave_kernelILi7ELi1ELi4ELb0EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_ace_q8p_wave_nc7_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_130native_q8_0_packed_wave_kernelILi8ELi1ELi4ELb0EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_ace_q8p_wave_nc8_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr},
        /* 第五批：q8p smem 变体（生产 STRATA_Q8P_SMEM=1 下 NCOLS>1 的实际路径）。
         * 激活块经 __shared__ 中转，但分工/累加链/归约与 plain 主体逐位一致
         * （源码注释保证 + 逐位测试验证），故复用同一批 q8p_wave getter。
         * NC=1 需 STRATA_Q8P_SMEM1=1 才走 smem，生产未启用，不登记。 */
        {"_ZN6strata7kernels12_GLOBAL__N_135native_q8_0_packed_wave_smem_kernelILi2ELi1ELi2EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_q8p_smem_nc2_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_135native_q8_0_packed_wave_smem_kernelILi3ELi1ELi2EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_q8p_smem_nc3_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_135native_q8_0_packed_wave_smem_kernelILi4ELi1ELi2EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_q8p_smem_nc4_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_135native_q8_0_packed_wave_smem_kernelILi5ELi1ELi2EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_q8p_smem_nc5_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_135native_q8_0_packed_wave_smem_kernelILi6ELi1ELi2EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_q8p_smem_nc6_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_135native_q8_0_packed_wave_smem_kernelILi7ELi1ELi2EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_q8p_smem_nc7_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_135native_q8_0_packed_wave_smem_kernelILi8ELi1ELi2EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_q8p_smem_nc8_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_135native_q8_0_packed_wave_smem_kernelILi2ELi1ELi4EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_q8p_smem_nc2_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_135native_q8_0_packed_wave_smem_kernelILi3ELi1ELi4EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_q8p_smem_nc3_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_135native_q8_0_packed_wave_smem_kernelILi4ELi1ELi4EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_q8p_smem_nc4_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_135native_q8_0_packed_wave_smem_kernelILi5ELi1ELi4EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_q8p_smem_nc5_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_135native_q8_0_packed_wave_smem_kernelILi6ELi1ELi4EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_q8p_smem_nc6_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_135native_q8_0_packed_wave_smem_kernelILi7ELi1ELi4EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_q8p_smem_nc7_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_135native_q8_0_packed_wave_smem_kernelILi8ELi1ELi4EEEvPKaPK6__halfPKNS1_8Q81BlockEPfiiii",
         strata_ace_get_q8p_smem_nc8_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr},
        /* 9x：native_mmvq_wave_kernel<SmallTraits<Q80Block,8>, NCOLS, 1>（Q8_0 多列 wave64 GEMV） */
        {"_ZN6strata7kernels12_GLOBAL__N_123native_mmvq_wave_kernelINS1_11SmallTraitsINS1_8Q80BlockELi8EEELi1ELi1EEEvPKNT_5BlockEPKNS1_8Q81BlockEPfii",
         strata_ace_get_mmvq_wave_q80_nc1_r1, ACE_DTYPE_FLOAT32, mmvq_wave_q80_args, 5, mmvq_wave_q80_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_123native_mmvq_wave_kernelINS1_11SmallTraitsINS1_8Q80BlockELi8EEELi2ELi1EEEvPKNT_5BlockEPKNS1_8Q81BlockEPfii",
         strata_ace_get_mmvq_wave_q80_nc2_r1, ACE_DTYPE_FLOAT32, mmvq_wave_q80_args, 5, mmvq_wave_q80_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_123native_mmvq_wave_kernelINS1_11SmallTraitsINS1_8Q80BlockELi8EEELi3ELi1EEEvPKNT_5BlockEPKNS1_8Q81BlockEPfii",
         strata_ace_get_mmvq_wave_q80_nc3_r1, ACE_DTYPE_FLOAT32, mmvq_wave_q80_args, 5, mmvq_wave_q80_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_123native_mmvq_wave_kernelINS1_11SmallTraitsINS1_8Q80BlockELi8EEELi4ELi1EEEvPKNT_5BlockEPKNS1_8Q81BlockEPfii",
         strata_ace_get_mmvq_wave_q80_nc4_r1, ACE_DTYPE_FLOAT32, mmvq_wave_q80_args, 5, mmvq_wave_q80_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_123native_mmvq_wave_kernelINS1_11SmallTraitsINS1_8Q80BlockELi8EEELi5ELi1EEEvPKNT_5BlockEPKNS1_8Q81BlockEPfii",
         strata_ace_get_mmvq_wave_q80_nc5_r1, ACE_DTYPE_FLOAT32, mmvq_wave_q80_args, 5, mmvq_wave_q80_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_123native_mmvq_wave_kernelINS1_11SmallTraitsINS1_8Q80BlockELi8EEELi6ELi1EEEvPKNT_5BlockEPKNS1_8Q81BlockEPfii",
         strata_ace_get_mmvq_wave_q80_nc6_r1, ACE_DTYPE_FLOAT32, mmvq_wave_q80_args, 5, mmvq_wave_q80_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_123native_mmvq_wave_kernelINS1_11SmallTraitsINS1_8Q80BlockELi8EEELi7ELi1EEEvPKNT_5BlockEPKNS1_8Q81BlockEPfii",
         strata_ace_get_mmvq_wave_q80_nc7_r1, ACE_DTYPE_FLOAT32, mmvq_wave_q80_args, 5, mmvq_wave_q80_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_123native_mmvq_wave_kernelINS1_11SmallTraitsINS1_8Q80BlockELi8EEELi8ELi1EEEvPKNT_5BlockEPKNS1_8Q81BlockEPfii",
         strata_ace_get_mmvq_wave_q80_nc8_r1, ACE_DTYPE_FLOAT32, mmvq_wave_q80_args, 5, mmvq_wave_q80_filter},
        /* gr_*：按值接收 GrMulti，经 adapt_gr 适配为 AceGrArgs */
        {"_ZN6strata7kernels12_GLOBAL__N_125gr_norm_split_fast_kernelENS1_7GrMultiE",
         strata_ace_get_gr_norm_split_fast, ACE_DTYPE_FLOAT32, gr_args, 1, gr_norm_filter, adapt_gr},
        {"_ZN6strata7kernels12_GLOBAL__N_119gr_norm_fast_kernelENS1_7GrMultiE",
         strata_ace_get_gr_norm_fast, ACE_DTYPE_FLOAT32, gr_args, 1, gr_norm_fast_filter, adapt_gr},
        {"_ZN6strata7kernels12_GLOBAL__N_120gr_down_multi_kernelILi2048ELi8ELb0EEEvNS1_7GrMultiE",
         strata_ace_get_gr_down_multi, ACE_DTYPE_FLOAT32, gr_args, 1, gr_down_multi_filter, adapt_gr, true},
        {"_ZN6strata7kernels12_GLOBAL__N_121gr_down_staged_kernelILi1ELb1EEEvNS1_7GrMultiE",
         strata_ace_get_gr_down_staged, ACE_DTYPE_FLOAT32, gr_args, 1, gr_down_staged_filter<1, true>, adapt_gr_staged<1, true>, true},
        {"_ZN6strata7kernels12_GLOBAL__N_121gr_down_staged_kernelILi2ELb1EEEvNS1_7GrMultiE",
         strata_ace_get_gr_down_staged, ACE_DTYPE_FLOAT32, gr_args, 1, gr_down_staged_filter<2, true>, adapt_gr_staged<2, true>, true},
        {"_ZN6strata7kernels12_GLOBAL__N_121gr_down_staged_kernelILi3ELb1EEEvNS1_7GrMultiE",
         strata_ace_get_gr_down_staged, ACE_DTYPE_FLOAT32, gr_args, 1, gr_down_staged_filter<3, true>, adapt_gr_staged<3, true>, true},
        {"_ZN6strata7kernels12_GLOBAL__N_121gr_down_staged_kernelILi4ELb1EEEvNS1_7GrMultiE",
         strata_ace_get_gr_down_staged, ACE_DTYPE_FLOAT32, gr_args, 1, gr_down_staged_filter<4, true>, adapt_gr_staged<4, true>, true},
        {"_ZN6strata7kernels12_GLOBAL__N_121gr_down_staged_kernelILi5ELb1EEEvNS1_7GrMultiE",
         strata_ace_get_gr_down_staged, ACE_DTYPE_FLOAT32, gr_args, 1, gr_down_staged_filter<5, true>, adapt_gr_staged<5, true>, true},
        {"_ZN6strata7kernels12_GLOBAL__N_121gr_down_staged_kernelILi6ELb1EEEvNS1_7GrMultiE",
         strata_ace_get_gr_down_staged, ACE_DTYPE_FLOAT32, gr_args, 1, gr_down_staged_filter<6, true>, adapt_gr_staged<6, true>, true},
        {"_ZN6strata7kernels12_GLOBAL__N_121gr_down_staged_kernelILi4ELb0EEEvNS1_7GrMultiE",
         strata_ace_get_gr_down_staged, ACE_DTYPE_FLOAT32, gr_args, 1, gr_down_staged_filter<4, false>, adapt_gr_staged<4, false>, true},
        {"_ZN6strata7kernels12_GLOBAL__N_121gr_down_staged_kernelILi8ELb0EEEvNS1_7GrMultiE",
         strata_ace_get_gr_down_staged, ACE_DTYPE_FLOAT32, gr_args, 1, gr_down_staged_filter<8, false>, adapt_gr_staged<8, false>, true},
        {"_ZN6strata7kernels12_GLOBAL__N_120gr_down_split_kernelILi9ELb1EEEvNS1_7GrMultiE",
         strata_ace_get_gr_down_split, ACE_DTYPE_FLOAT32, gr_args, 1, gr_down_split_filter, adapt_gr, true},
        {"_ZN6strata7kernels12_GLOBAL__N_120gr_down_split_kernelILi9ELb0EEEvNS1_7GrMultiE",
         strata_ace_get_gr_down_split, ACE_DTYPE_FLOAT32, gr_args, 1, gr_down_split_filter, adapt_gr, true},
        {"_ZN6strata7kernels12_GLOBAL__N_120gr_down_split_kernelILi8ELb1EEEvNS1_7GrMultiE",
         strata_ace_get_gr_down_split, ACE_DTYPE_FLOAT32, gr_args, 1, gr_down_split_filter, adapt_gr, true},
        {"_ZN6strata7kernels12_GLOBAL__N_120gr_down_split_kernelILi8ELb0EEEvNS1_7GrMultiE",
         strata_ace_get_gr_down_split, ACE_DTYPE_FLOAT32, gr_args, 1, gr_down_split_filter, adapt_gr, true},
        /* 9x：gr_down_kernel<false> / gr_up_kernel<false> 单 token 按值 FusedGrArgs */
        {"_ZN6strata7kernels12_GLOBAL__N_114gr_down_kernelILb0EEEvNS0_11FusedGrArgsE",
         strata_ace_get_gr_down_single, ACE_DTYPE_FLOAT32, gr_args, 1,
         gr_down_single_filter, adapt_gr_single},
        {"_ZN6strata7kernels12_GLOBAL__N_112gr_up_kernelILb0EEEvNS0_11FusedGrArgsE",
         strata_ace_get_gr_up_single, ACE_DTYPE_FLOAT32, gr_args, 1,
         gr_up_single_filter, adapt_gr_single},
        {"_ZN6strata7kernels12_GLOBAL__N_117gr_up_fast_kernelENS1_7GrMultiE",
         strata_ace_get_gr_up_fast, ACE_DTYPE_FLOAT32, gr_args, 1, gr_up_filter, adapt_gr},
        {"_ZN6strata7kernels12_GLOBAL__N_121gr_down_finish_kernelENS1_7GrMultiE",
         strata_ace_get_gr_down_finish, ACE_DTYPE_FLOAT32, gr_args, 1, gr_down_finish_filter, adapt_gr},
        /* 第三批 MoE 专家：Q4_K(12)/Q5_K(13) gate/up、Q4_K/Q5_K row_dot down 与通用 multi down（含 Q6_K 14） */
        {"_ZN6strata7kernels12_GLOBAL__N_116native_gu_kernelILi12EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPfSB_",
         strata_ace_get_native_gu_q4k, ACE_DTYPE_FLOAT32, moe_gu_args, 1, moe_gu_kq_filter, adapt_gu_kq},
        {"_ZN6strata7kernels12_GLOBAL__N_116native_gu_kernelILi13EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPfSB_",
         strata_ace_get_native_gu_q5k, ACE_DTYPE_FLOAT32, moe_gu_args, 1, moe_gu_kq_filter, adapt_gu_kq},
        {"_ZN6strata7kernels12_GLOBAL__N_118native_down_kernelILi13EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPf",
         strata_ace_get_native_down_kq, ACE_DTYPE_FLOAT32, moe_dn_args, 1, moe_down_kq_filter, adapt_dn_kq},
        {"_ZN6strata7kernels12_GLOBAL__N_118native_down_kernelILi12EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPf",
         strata_ace_get_native_down_kq, ACE_DTYPE_FLOAT32, moe_dn_args, 1, moe_down_kq_filter, adapt_dn_kq},
        {"_ZN6strata7kernels12_GLOBAL__N_124native_down_multi_kernelILi14ELb1ELb0ELb0EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPf",
         strata_ace_get_native_down_multi_kq, ACE_DTYPE_FLOAT32, moe_dn_args, 1, moe_down_multi_kq_filter, adapt_dn_kq},
        {"_ZN6strata7kernels12_GLOBAL__N_124native_down_multi_kernelILi14ELb0ELb0ELb0EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPf",
         strata_ace_get_native_down_multi_kq, ACE_DTYPE_FLOAT32, moe_dn_args, 1, moe_down_multi_kq_filter, adapt_dn_kq},
        {"_ZN6strata7kernels12_GLOBAL__N_124native_down_multi_kernelILi13ELb1ELb0ELb0EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPf",
         strata_ace_get_native_down_multi_kq, ACE_DTYPE_FLOAT32, moe_dn_args, 1, moe_down_multi_kq_filter, adapt_dn_kq},
        {"_ZN6strata7kernels12_GLOBAL__N_124native_down_multi_kernelILi13ELb0ELb0ELb0EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPf",
         strata_ace_get_native_down_multi_kq, ACE_DTYPE_FLOAT32, moe_dn_args, 1, moe_down_multi_kq_filter, adapt_dn_kq},
        /* 第三批补充：IQ4_XS(23) gate/up 与 gfx906 默认 LDS 布局（em0=7，rpb=64） */
        {"_ZN6strata7kernels12_GLOBAL__N_116native_gu_kernelILi23EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPfSB_",
         strata_ace_get_native_gu_iq4xs, ACE_DTYPE_FLOAT32, moe_gu_iq_args, 1, moe_gu_iq_kernel_filter, adapt_gu_iq8},
        /* 显式实例化的 LDS 内核在最终可执行文件中为全局 V 符号（无匿名命名空间前缀），
         * 与 __wrap_hipLaunchKernel 收到的 function_address 一致。 */
        {"_ZN6strata7kernels20native_gu_lds_kernelILi23ELi1ELb1EEEvPKyPKiS5_S5_PK10block_q8_1NS0_18NativeExpertLayoutEPfSA_",
         strata_ace_get_native_gu_iq4xs, ACE_DTYPE_FLOAT32, moe_gu_iq_args, 1, moe_gu_lds_iq_filter, adapt_gu_iq64, true},
        {"_ZN6strata7kernels20native_gu_lds_kernelILi23ELi1ELb0EEEvPKyPKiS5_S5_PK10block_q8_1NS0_18NativeExpertLayoutEPfSA_",
         strata_ace_get_native_gu_iq4xs, ACE_DTYPE_FLOAT32, moe_gu_iq_args, 1, moe_gu_lds_iq_filter, adapt_gu_iq64, true},
        {"_ZN6strata7kernels22native_down_lds_kernelILi12ELi256ELb0ELb0ELb0ELi4ELb0ELi99999ELb0EEEvPKyPKiS5_S5_PK10block_q8_1NS0_18NativeExpertLayoutEPfS5_",
         strata_ace_get_native_down_lds_q4k, ACE_DTYPE_FLOAT32, moe_dn_lds_args, 1, moe_down_lds_kq_filter, adapt_dn_lds, true},
        {"_ZN6strata7kernels22native_down_lds_kernelILi13ELi256ELb0ELb0ELb0ELi4ELb0ELi99999ELb0EEEvPKyPKiS5_S5_PK10block_q8_1NS0_18NativeExpertLayoutEPfS5_",
         strata_ace_get_native_down_lds_q5k, ACE_DTYPE_FLOAT32, moe_dn_lds_args, 1, moe_down_lds_kq_filter, adapt_dn_lds, true},
        {"_ZN6strata7kernels22native_down_lds_kernelILi14ELi256ELb0ELb0ELb0ELi4ELb0ELi99999ELb0EEEvPKyPKiS5_S5_PK10block_q8_1NS0_18NativeExpertLayoutEPfS5_",
         strata_ace_get_native_down_lds_q6k, ACE_DTYPE_FLOAT32, moe_dn_lds_args, 1, moe_down_lds_kq_filter, adapt_dn_lds, true},
        /* 第四批：GR postops（native_gr_postops.cu，elementwise，几何全参数传入） */
        {"_ZN6strata7kernels12_GLOBAL__N_19down_siluEPfif",
         strata_ace_get_gr_down_silu, ACE_DTYPE_FLOAT32, gr_down_silu_args, 3, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_19pre_gatedILb1EEEvPKfPfS5_iif",
         strata_ace_get_gr_pre_gated_fused, ACE_DTYPE_FLOAT32, gr_pre_gated_args, 6, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_19pre_gatedILb0EEEvPKfPfS5_iif",
         strata_ace_get_gr_pre_gated_plain, ACE_DTYPE_FLOAT32, gr_pre_gated_args, 6, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_110post_multiEPKfS3_S3_Pfiifxxx",
         strata_ace_get_gr_post_multi, ACE_DTYPE_FLOAT32, gr_post_multi_args, 10, nullptr},
        /* 9a：MoE decode / PLE / 路由 / bf16 GEMV 族（q4_lite 实测启动清单；
         * 全直通 ABI，ACE 内核烘入编译几何 + filter 校验，不一致回退原生） */
        {"_ZN6strata7kernels12_GLOBAL__N_122history_advance_kernelEPfPKf",
         strata_ace_get_moe_hist_advance, ACE_DTYPE_FLOAT32, hist_adv_args, 2, moe_hist_advance_filter},
        {"_ZN6strata7prefill12_GLOBAL__N_120gather_rows16_kernelEPKtPKiPtll",
         strata_ace_get_moe_gather_rows16, ACE_DTYPE_FLOAT32, gather16_args, 5, moe_gather_rows16_filter},
        {"_ZN6strata7prefill12_GLOBAL__N_116gate_attn_kernelEPKfS3_Ptll",
         strata_ace_get_moe_gate_attn, ACE_DTYPE_FLOAT32, gate_attn_args, 5, moe_gate_attn_filter},
        {"_ZN6strata7prefill12_GLOBAL__N_119swiglu_pair4_kernelILb0EEEvPK15HIP_vector_typeIfLj4EES6_PS3_IjLj2EEl",
         strata_ace_get_moe_swiglu_pair4, ACE_DTYPE_FLOAT32, swiglu_p4_args, 4, moe_swiglu_pair4_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_120conv_residual_kernelEPKfS3_PKtS3_S3_PfS6_",
         strata_ace_get_ple_conv_residual, ACE_DTYPE_FLOAT32, conv_res_args, 7, ple_conv_residual_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_111gate_kernelEPKfS3_Pff",
         strata_ace_get_ple_gate, ACE_DTYPE_FLOAT32, ple_gate_args, 4, ple_gate_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_114rms_rep_kernelEPKfS3_Pf",
         strata_ace_get_ple_rms_rep, ACE_DTYPE_FLOAT32, rms_rep_args, 3, ple_rms_rep_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_117weighted_rms_normILi1024EEEvPKfS4_Pfif",
         strata_ace_get_gr_rms_norm_w1024, ACE_DTYPE_FLOAT32, wnorm1024_args, 5, gr_rms_norm_w1024_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_14normILi256EEEvPKfS4_Pfif",
         strata_ace_get_qsa_norm256, ACE_DTYPE_FLOAT32, norm256_args, 5, qsa_norm256_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_114combine_k_vec4ILb0ELb0EEEvPK15HIP_vector_typeIfLj4EEPKfS6_PS4_lS8_",
         strata_ace_get_moe_combine_vec4, ACE_DTYPE_FLOAT32, comb_vec4_args, 6, moe_combine_vec4_filter},
        {"_ZN6strata7prefill12_GLOBAL__N_119moe_combine4_kernelEPKfPKiS3_PK15HIP_vector_typeIfLj4EES3_PS7_lS3_",
         strata_ace_get_moe_combine4, ACE_DTYPE_FLOAT32, comb4_args, 8, moe_combine4_filter},
        {"_ZN6strata7prefill12_GLOBAL__N_112route_kernelILi8EEEvPKfPiPfll",
         strata_ace_get_route_top8, ACE_DTYPE_FLOAT32, route8_args, 5, route_top8_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_121route_topk_logits_w64ILi256ELi8EEEvPKfPiPfi",
         strata_ace_get_route_topk_w64, ACE_DTYPE_FLOAT32, topk64_args, 4, route_topk_w64_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_120bf16_f32_mmvf_kernelILi256EEEvPKfPKtPfiii",
         strata_ace_get_bf16_mmvf256, ACE_DTYPE_FLOAT32, mmvf_args, 6, bf16_mmvf256_filter},
        /* 9b：i8_put_record 直拷（I8RecArg 512B 按值直通，无需适配器） */
        {"_ZN6strata7kernels12_GLOBAL__N_120i8_put_record_kernelENS1_8I8RecArgEPji",
         strata_ace_get_i8_put_record, ACE_DTYPE_FLOAT32, i8rec_args, 3, i8_put_record_filter},
        /* 9b：TQP-149 down_multi（Gyro-L pair trellis，复用 adapt_dn_kq 适配器） */
        {"_ZN6strata7kernels12_GLOBAL__N_124native_down_multi_kernelILi149ELb1ELb0ELb0EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPf",
         strata_ace_get_native_down_multi_tq, ACE_DTYPE_FLOAT32, moe_dn_args, 1, moe_down_multi_tq_filter, adapt_dn_kq},
        /* 9b：bf16_f32_mmvf_multi<256,2,true,false>（NT=2 多 token GEMV，直通 8 参） */
        {"_ZN6strata7kernels12_GLOBAL__N_126bf16_f32_mmvf_multi_kernelILi256ELi2ELb1ELb0EEEvPKflPKtPfliii",
         strata_ace_get_bf16_mmvf_multi256_nt2, ACE_DTYPE_FLOAT32, mmvf_multi_nt2_args, 8, bf16_mmvf_multi_nt2_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_126bf16_f32_mmvf_multi_kernelILi256ELi3ELb1ELb0EEEvPKflPKtPfliii",
         strata_ace_get_bf16_mmvf_multi256_nt3, ACE_DTYPE_FLOAT32, mmvf_multi_nt2_args, 8, bf16_mmvf_multi_nt2_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_126bf16_f32_mmvf_multi_kernelILi256ELi4ELb1ELb0EEEvPKflPKtPfliii",
         strata_ace_get_bf16_mmvf_multi256_nt4, ACE_DTYPE_FLOAT32, mmvf_multi_nt2_args, 8, bf16_mmvf_multi_nt2_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_126bf16_f32_mmvf_multi_kernelILi256ELi5ELb1ELb0EEEvPKflPKtPfliii",
         strata_ace_get_bf16_mmvf_multi256_nt5, ACE_DTYPE_FLOAT32, mmvf_multi_nt2_args, 8, bf16_mmvf_multi_nt2_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_126bf16_f32_mmvf_multi_kernelILi256ELi6ELb1ELb0EEEvPKflPKtPfliii",
         strata_ace_get_bf16_mmvf_multi256_nt6, ACE_DTYPE_FLOAT32, mmvf_multi_nt2_args, 8, bf16_mmvf_multi_nt2_filter},
        /* 9b：QSA block_scores_kernel（每 warp 一 block，4 head 点积 + ReLU） */
        {"_ZN6strata7kernels12_GLOBAL__N_119block_scores_kernelEPKfS3_S3_PKilPf",
         strata_ace_get_block_scores, ACE_DTYPE_FLOAT32, block_scores_args, 6, block_scores_filter},
        /* 9b：QSA block_scores_multi_kernel（固定 256 CTA 多 query 块评分） */
        {"_ZN6strata7kernels12_GLOBAL__N_125block_scores_multi_kernelEPKfS3_S3_PKiilPfbNS0_12QsaScoreRowsE",
         strata_ace_get_block_scores_multi, ACE_DTYPE_FLOAT32, bs_multi_args, 1,
         block_scores_multi_filter, adapt_bs_multi},
        /* 9b：QSA block_topk_reg_kernel<33>（4-pass radix select + 寄存器 key） */
        {"_ZN6strata7kernels12_GLOBAL__N_121block_topk_reg_kernelILi33EEEvPKfPKillPi",
         strata_ace_get_block_topk_reg33, ACE_DTYPE_FLOAT32, topk_reg33_args, 5,
         block_topk_reg33_filter},
        /* 9b：QSA block_topk_kernel（单 hist 4-pass radix select，256 线程） */
        {"_ZN6strata7kernels12_GLOBAL__N_117block_topk_kernelEPKfPKillPi",
         strata_ace_get_block_topk, ACE_DTYPE_FLOAT32, topk_args, 5, block_topk_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_122block_topk_wide_kernelILb0ELb0EEEvPKfPKillPi",
         strata_ace_get_block_topk_wide, ACE_DTYPE_FLOAT32, topk_args, 5, block_topk_wide_filter},
        /* 9c：--kv int8 append 量化（单 token 与多 token 两实例共用一核） */
        {"_ZN6strata7kernels12_GLOBAL__N_119kv_append_q8_kernelILb0EEEvPaS3_PtS4_PKiS6_PKfS8_iiiNS0_11KvHostPoolsEiib",
         strata_ace_get_kv_append_q8, ACE_DTYPE_FLOAT32, kv_append_q8_args, 1,
         kv_append_q8_filter, adapt_kv_append_q8},
        {"_ZN6strata7kernels12_GLOBAL__N_119kv_append_q8_kernelILb1EEEvPaS3_PtS4_PKiS6_PKfS8_iiiNS0_11KvHostPoolsEiib",
         strata_ace_get_kv_append_q8, ACE_DTYPE_FLOAT32, kv_append_q8_args, 1,
         kv_append_q8_filter, adapt_kv_append_q8},
        /* 9c：--kv int8 gather 反量化（attention 读取选中 KV cell） */
        {"_ZN6strata7kernels12_GLOBAL__N_119kv_gather_q8_kernelEPKaS3_PKtS5_PKiS7_S7_iiiPtS8_b",
         strata_ace_get_kv_gather_q8, ACE_DTYPE_FLOAT32, kv_gather_q8_args, 13, kv_gather_q8_filter},
        /* 9t：QSA 16-bit kv_append 与 decode attention */
        {"_ZN6strata7kernels12_GLOBAL__N_116kv_append_kernelEPtS2_PKiS4_PKfS6_iiiNS0_11KvHostPoolsENS_6memory8KvFormatE",
         strata_ace_get_qsa_kv_append16, ACE_DTYPE_FLOAT32, qsa_append16_args, 1,
         qsa_kv_append16_filter, adapt_qsa_kv_append16},
        {"_ZN6strata7kernels12_GLOBAL__N_122kv_append_steps_kernelEPtS2_PKiS4_iPKfS6_iiiiNS0_11KvHostPoolsENS_6memory8KvFormatE",
         strata_ace_get_qsa_kv_append_steps16, ACE_DTYPE_FLOAT32, qsa_append16_args, 1,
         qsa_kv_append_steps16_filter, adapt_qsa_kv_append_steps16},
        {"_ZN6strata7kernels12_GLOBAL__N_117attn_chunk_kernelILi0ELb0ELb0ELb0EEEvPKfNS0_12QsaAttnPoolsEPKiS7_iifPfS8_S8_iix",
         strata_ace_get_qsa_attn_chunk_f16, ACE_DTYPE_FLOAT32, qsa_chunk_args, 1,
         qsa_attn_chunk_f16_filter, adapt_qsa_attn_chunk},
        {"_ZN6strata7kernels12_GLOBAL__N_117attn_chunk_kernelILi1ELb0ELb1ELb1EEEvPKfNS0_12QsaAttnPoolsEPKiS7_iifPfS8_S8_iix",
         strata_ace_get_qsa_attn_chunk_q8, ACE_DTYPE_FLOAT32, qsa_chunk_q8_args, 1,
         qsa_attn_chunk_q8_filter, adapt_qsa_attn_chunk_q8},
        /* KV 流式驻留页表管理（resolve/copy/reset） */
        {"_ZN6strata7kernels12_GLOBAL__N_114resolve_kernelENS0_11KvStreamMapEPKiS4_iii",
         strata_ace_get_kv_resolve, ACE_DTYPE_FLOAT32, kv_resolve_args, 1,
         kv_resolve_filter, adapt_kv_resolve},
        {"_ZN6strata7kernels12_GLOBAL__N_111copy_kernelENS0_11KvStreamMapENS1_4RunsE",
         strata_ace_get_kv_copy, ACE_DTYPE_FLOAT32, kv_copy_args, 1,
         kv_copy_filter, adapt_kv_copy},
        {"_ZN6strata7kernels12_GLOBAL__N_112reset_kernelENS0_11KvStreamMapE",
         strata_ace_get_kv_reset, ACE_DTYPE_FLOAT32, kv_reset_args, 1,
         kv_reset_filter, adapt_kv_reset},
        /* prefill GDN conv 两内核与 dflash2 iota_pos */
        {"_ZN6strata7prefill12_GLOBAL__N_120gdn_conv_hist_kernelEPfPKfll",
         strata_ace_get_prefill_gdn_conv_hist, ACE_DTYPE_FLOAT32, pconv_hist_args, 1,
         pconv_hist_filter, adapt_pconv_hist, true},
        {"_ZN6strata7prefill12_GLOBAL__N_118gdn_conv_l2_kernelEPKfS3_S3_Pflf",
         strata_ace_get_prefill_gdn_conv_l2, ACE_DTYPE_FLOAT32, pconv_l2_args, 1,
         pconv_l2_filter, adapt_pconv_l2, true},
        {"_ZN6strata7kernels12_GLOBAL__N_115iota_pos_kernelEPiii",
         strata_ace_get_iota_pos, ACE_DTYPE_FLOAT32, iota_pos_args, 3, iota_pos_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_117attn_merge_kernelEPKfS3_S3_iPfx",
         strata_ace_get_qsa_attn_merge, ACE_DTYPE_FLOAT32, qsa_merge_args, 6, qsa_attn_merge_filter},
        /* 9c：QSA indexer_key_append（double 精度 rms + 块完成 RoPE） */
        {"_ZN6strata7kernels12_GLOBAL__N_125indexer_key_append_kernelEPKfPKiiS3_fPfS6_S6_PiiiiS3_S3_S5_",
         strata_ace_get_indexer_key_append, ACE_DTYPE_FLOAT32, indexer_append_args, 15,
         indexer_key_append_filter, nullptr, true},
        /* 9d：dflash2 gemm_rows_kernel<4,1,8>（279 次）与 <4,4,4>（54 次） */
        {"_ZN6strata7kernels12_GLOBAL__N_116gemm_rows_kernelILi4ELi1ELi8EEEvNS1_7Df2SegsEPKaPKfii",
         strata_ace_get_df2_gemm_rows_r1, ACE_DTYPE_FLOAT32, df2_gemm_args, 5,
         df2_gemm_rows_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_116gemm_rows_kernelILi4ELi4ELi4EEEvNS1_7Df2SegsEPKaPKfii",
         strata_ace_get_df2_gemm_rows_r4, ACE_DTYPE_FLOAT32, df2_gemm_args, 5,
         df2_gemm_rows_filter},
        /* 9e：dflash2 conv_quant_kernel（90 次）与 conv_rms_quant_kernel（90 次） */
        {"_ZN6strata7kernels12_GLOBAL__N_117conv_quant_kernelEPKfS3_iS3_iiPaPfi",
         strata_ace_get_conv_quant, ACE_DTYPE_FLOAT32, conv_quant_args, 9,
         conv_quant_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_121conv_rms_quant_kernelEPKfS3_iS3_PfS3_S4_iifPaS4_i",
         strata_ace_get_conv_rms_quant, ACE_DTYPE_FLOAT32, conv_rms_quant_args, 13,
         conv_rms_quant_filter},
        /* 9f：prefill 超连接族（q4_lite：N=2048、HC=4、D=8192） */
        {"_ZN6strata7prefill12_GLOBAL__N_115gr_silu4_kernelEPK15HIP_vector_typeIfLj4EEPS2_IjLj2EEl",
         strata_ace_get_gr_silu4, ACE_DTYPE_FLOAT32, gr_silu4_args, 1, gr_silu4_filter, adapt_gr_silu4},
        {"_ZN6strata7prefill12_GLOBAL__N_115gr_mix_r_kernelEPKfS3_S3_S3_PfPtlS5_S5_",
         strata_ace_get_gr_mix_r, ACE_DTYPE_FLOAT32, gr_mix_r_args, 1, gr_mix_r_filter, adapt_gr_mix_r},
        {"_ZN6strata7prefill12_GLOBAL__N_123gr_write_norm_rs_kernelEPfPKfS4_lS4_fS2_PtS5_li",
         strata_ace_get_gr_write_norm_rs, ACE_DTYPE_FLOAT32, gr_write_norm_rs_args, 1,
         gr_write_norm_rs_filter, adapt_gr_write_norm_rs},
        /* 9g：dflash2 q8_tile / swiglu_quant / quant_rows / rms_quant */
        {"_ZN6strata7kernels12_GLOBAL__N_114q8_tile_kernelEPKhPaP6__halfil",
         strata_ace_get_q8_tile, ACE_DTYPE_FLOAT32, q8_tile_args, 5, q8_tile_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_119swiglu_quant_kernelEPKfS3_iPaPf",
         strata_ace_get_df2_swiglu_quant, ACE_DTYPE_FLOAT32, swiglu_quant_args, 5,
         df2_swiglu_quant_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_117quant_rows_kernelEPKfiPaPf",
         strata_ace_get_df2_quant_rows, ACE_DTYPE_FLOAT32, quant_rows_args, 4,
         df2_quant_rows_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_116rms_quant_kernelEPKfS3_PfifPaS4_",
         strata_ace_get_df2_rms_quant, ACE_DTYPE_FLOAT32, rms_quant_args, 7,
         df2_rms_quant_filter},
        /* 9h：dflash2 KV/attention 主链（norm_rope_qk / kv_ring / attn_merge<false> / attn_part） */
        {"_ZN6strata7kernels12_GLOBAL__N_119norm_rope_qk_kernelEPKfS3_S3_S3_S3_PfS4_iif",
         strata_ace_get_norm_rope_qk, ACE_DTYPE_FLOAT32, norm_rope_qk_args, 10,
         norm_rope_qk_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_114kv_ring_kernelEPKfS3_S3_PKiS3_PfS6_iifPlS5_",
         strata_ace_get_kv_ring, ACE_DTYPE_FLOAT32, kv_ring_args, 12, kv_ring_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_117attn_merge_kernelILb0EEEvPKfPKiiPaPfi",
         strata_ace_get_attn_merge, ACE_DTYPE_FLOAT32, attn_merge_args, 6, attn_merge_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_116attn_part_kernelEPKfS3_S3_S3_S3_PKiiiiiPfiPKlS5_bii",
         strata_ace_get_attn_part, ACE_DTYPE_FLOAT32, attn_part_args, 17,
         attn_part_filter, adapt_attn_part},
        /* 9i：bf16 GEMV NT=8 / resident_plan / apply<false> / rms_rope_rows<false> */
        {"_ZN6strata7kernels12_GLOBAL__N_126bf16_f32_mmvf_multi_kernelILi256ELi8ELb0ELb0EEEvPKflPKtPfliii",
         strata_ace_get_bf16_mmvf_multi256_nt8, ACE_DTYPE_FLOAT32,
         bf16_mmvf_multi256_nt8_args, 8, bf16_mmvf_multi256_nt8_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_120resident_plan_kernelILi128ELb0EEEvPKiiiS4_iPKhPKyxPixPjjPVj",
         strata_ace_get_resident_plan, ACE_DTYPE_FLOAT32, resident_plan_args, 13,
         resident_plan_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_15applyILb0EEEvPKfPfiiiffffffPKiS7_NS0_7RopeTabE",
         strata_ace_get_apply_rope, ACE_DTYPE_FLOAT32, apply_rope_args, 14, apply_rope_filter},
        {"_ZN6strata7prefill12_GLOBAL__N_120rms_rope_rows_kernelILb0EEEvPKfllPflS4_llflffffffPKiNS_7kernels7RopeTabE",
         strata_ace_get_rms_rope_rows, ACE_DTYPE_FLOAT32, rms_rope_rows_args, 18,
         rms_rope_rows_filter},
        /* 9j：mapped 拷贝 / rope 表 / dflash2 行工具 / logits 非有限 / iota / PLE 批 */
        {"_ZN6strata7kernels23copy_from_mapped_kernelEP15HIP_vector_typeIfLj4EEPVKS2_l",
         strata_ace_get_copy_from_mapped, ACE_DTYPE_FLOAT32, copy_from_mapped_args, 3,
         copy_from_mapped_filter},
        {"_ZN6strata7kernels27copy_i32_from_mapped_kernelEPiPVKil",
         strata_ace_get_copy_i32_from_mapped, ACE_DTYPE_FLOAT32, copy_i32_from_mapped_args, 3,
         copy_i32_from_mapped_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_115rope_inv_kernelEfPd",
         strata_ace_get_rope_inv, ACE_DTYPE_FLOAT32, rope_inv_args, 2, rope_inv_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_121rope_table_inv_kernelEPKiiPKdPf",
         strata_ace_get_rope_table_inv, ACE_DTYPE_FLOAT32, rope_table_inv_args, 4,
         rope_table_inv_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_115tap_rows_kernelEPKfPflli",
         strata_ace_get_tap_rows, ACE_DTYPE_FLOAT32, tap_rows_args, 5, tap_rows_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_124copy_rows_strided_kernelEP15HIP_vector_typeIfLj4EEPKS3_xii",
         strata_ace_get_copy_rows_strided, ACE_DTYPE_FLOAT32, copy_rows_strided_args, 5,
         copy_rows_strided_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_119copy_indexed_kernelEPfPKflPKil",
         strata_ace_get_copy_indexed, ACE_DTYPE_FLOAT32, copy_indexed_args, 5,
         copy_indexed_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_118gather_rows_kernelI15HIP_vector_typeIjLj4EEEEvPKT_xPKixPS5_",
         strata_ace_get_gather_rows_u4, ACE_DTYPE_FLOAT32, gather_rows_u4_args, 5,
         gather_rows_u4_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_119wait_flag_ge_kernelEPVKjj",
         strata_ace_get_wait_flag_ge, ACE_DTYPE_FLOAT32, wait_flag_ge_args, 2,
         wait_flag_ge_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_123logits_nonfinite_kernelEPKfiiPj",
         strata_ace_get_logits_nonfinite, ACE_DTYPE_FLOAT32, logits_nonfinite_args, 4,
         logits_nonfinite_filter},
        {"_ZN6strata7prefill3mmq12_GLOBAL__N_111iota_kernelEPil",
         strata_ace_get_iota, ACE_DTYPE_FLOAT32, iota_args, 2, iota_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_124broadcast_streams_kernelEPKfPfli",
         strata_ace_get_broadcast_streams, ACE_DTYPE_FLOAT32, broadcast_streams_args, 4,
         broadcast_streams_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_122broadcast_batch_kernelEPKfS3_Pfi",
         strata_ace_get_broadcast_batch, ACE_DTYPE_FLOAT32, broadcast_batch_args, 4,
         broadcast_batch_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_120history_batch_kernelEPfPKfi",
         strata_ace_get_history_batch, ACE_DTYPE_FLOAT32, history_batch_args, 3,
         history_batch_filter},
        /* 9k：prefill 超连接写/广播/行归约、to_bf16、QSA tail、i8 量化/分块、dflash2 walk */
        {"_ZN6strata7prefill12_GLOBAL__N_119gr_broadcast_kernelEPKfPfl",
         strata_ace_get_gr_broadcast, ACE_DTYPE_FLOAT32, gr_broadcast_args, 3,
         gr_broadcast_filter},
        {"_ZN6strata7prefill12_GLOBAL__N_115gr_write_kernelEPfPKfS4_ll",
         strata_ace_get_gr_write, ACE_DTYPE_FLOAT32, gr_write_args, 5,
         gr_write_filter},
        {"_ZN6strata7prefill12_GLOBAL__N_117gr_norm_rs_kernelEPKfS3_fPfPtS5_li",
         strata_ace_get_gr_norm_rs, ACE_DTYPE_FLOAT32, gr_norm_rs_args, 8,
         gr_norm_rs_filter},
        {"_ZN6strata7prefill12_GLOBAL__N_114to_bf16_kernelEPKfPtS4_l",
         strata_ace_get_to_bf16, ACE_DTYPE_FLOAT32, to_bf16_args, 4,
         to_bf16_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_111append_tailEPKfllPf",
         strata_ace_get_append_tail, ACE_DTYPE_FLOAT32, append_tail_args, 4,
         append_tail_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_16appendILb0EEEvPKfPKiiiiS4_fPfS7_S7_PiiffffffS6_NS0_7RopeTabE",
         strata_ace_get_append, ACE_DTYPE_FLOAT32, append_args, 20,
         append_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_112append_firstILb0ELi0ELb0EEEvPKfS4_fPfS5_ffffffPKiNS0_7RopeTabEPaPjS7_",
         strata_ace_get_append_first, ACE_DTYPE_FLOAT32, append_first_args, 16,
         append_first_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_113append_blocksILb0ELi0ELb0EEEvPKflliS4_fS4_S4_PfPillffffffPKiNS0_7RopeTabEPaPjS8_",
         strata_ace_get_append_blocks, ACE_DTYPE_FLOAT32, append_blocks_args, 23,
         append_blocks_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_113append_layersILb0EEEvPKfxPKiiiifNS0_16QsaIndexerLayersEiffffffS6_NS0_7RopeTabE",
         strata_ace_get_append_layers, ACE_DTYPE_FLOAT32, append_layers_args, 1,
         append_layers_filter, adapt_append_layers},
        {"_ZN6strata7prefill12_GLOBAL__N_116kv_append_kernelEPKfS3_lPKilPtS6_PaS7_S6_S6_NS_7kernels11KvHostPoolsES9_lNS_6memory8KvFormatEb",
         strata_ace_get_prefill_kv_append, ACE_DTYPE_FLOAT32, prefill_kv_append_args, 1,
         prefill_kv_append_filter, adapt_prefill_kv_append},
        {"_ZN6strata7kernels12_GLOBAL__N_121sampler_greedy_kernelEPKfiPKiiNS0_13SamplerParamsEiiPi",
         strata_ace_get_sampler_greedy, ACE_DTYPE_FLOAT32, sampler_greedy_args, 1,
         sampler_greedy_filter, adapt_sampler_greedy},
        {"_ZN6strata7kernels12_GLOBAL__N_115i8_tiles_kernelEPKiS3_iPi",
         strata_ace_get_i8_tiles, ACE_DTYPE_FLOAT32, i8_tiles_args, 4,
         i8_tiles_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_118i8_quantize_kernelEPKfP10block_q8_1x",
         strata_ace_get_i8_quantize, ACE_DTYPE_FLOAT32, i8_quantize_args, 3,
         i8_quantize_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_118select_walk_kernelEPKfPKiiPiPf",
         strata_ace_get_select_walk, ACE_DTYPE_FLOAT32, select_walk_args, 5,
         select_walk_filter},
        /* 9l：dequant_flat<__half> / dequant_gu */
        {"_ZN6strata7kernels12_GLOBAL__N_119dequant_flat_kernelI6__halfEEviPKvPT_PKf",
         strata_ace_get_dequant_flat_h16, ACE_DTYPE_FLOAT32, dequant_flat_args, 4,
         dequant_flat_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_117dequant_gu_kernelEiPKvS3_lP6__halfPKf",
         strata_ace_get_dequant_gu_h16, ACE_DTYPE_FLOAT32, dequant_gu_args, 6,
         dequant_gu_filter},
        /* 9m */
        {"_ZN6strata7kernels12_GLOBAL__N_117q8p_repack_kernelEPKNS1_8Q80BlockEPaP6__halfm",
         strata_ace_get_q8p_repack, ACE_DTYPE_FLOAT32, q8p_repack_args, 4,
         q8p_repack_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_126conv_residual_batch_kernelEPKfS3_PKtPfS3_i",
         strata_ace_get_conv_residual_batch, ACE_DTYPE_FLOAT32, conv_residual_batch_args, 6,
         conv_residual_batch_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_129gdn_conv_commit_layers_kernelEPfxPKfxiPKi",
         strata_ace_get_gdn_conv_commit_layers, ACE_DTYPE_FLOAT32, gdn_conv_commit_layers_args, 6,
         gdn_conv_commit_layers_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_132gdn_step_commit_layers_hi_kernelEPfxPKfxiS4_S4_xiiPKi",
         strata_ace_get_gdn_step_commit_layers_hi, ACE_DTYPE_FLOAT32, gdn_step_commit_layers_hi_args, 11,
         gdn_step_commit_layers_hi_filter},
        /* 9n */
        {"_ZN6strata7kernels12_GLOBAL__N_116topk_part_kernelEPKfiPfPi",
         strata_ace_get_df2_topk_part, ACE_DTYPE_FLOAT32, df2_topk_part_args, 4,
         df2_topk_part_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_117topk_merge_kernelEPKfPKiS5_PfPi",
         strata_ace_get_df2_topk_merge, ACE_DTYPE_FLOAT32, df2_topk_merge_args, 5,
         df2_topk_merge_filter},
        {"_ZN6strata7kernels12_GLOBAL__N_118select_pair_kernelILb1EEEvPKfS4_PKiPKtS8_iS6_Pf",
         strata_ace_get_df2_select_pair_q4, ACE_DTYPE_FLOAT32, df2_select_pair_args, 8,
         df2_select_pair_q4_filter},
        /* 9q：token embedding 反量化（ty=12/13/14/23） */
        {"_ZN6strata7kernels12_GLOBAL__N_117embed_rows_kernelEiPKhmPKilPf",
         strata_ace_get_embed_rows, ACE_DTYPE_FLOAT32, embed_rows_args, 6,
         embed_rows_filter},
    };
    /* STRATA_ACE_SKIP_SUBSTR 支持 ':' 分隔的多个子串，便于逐批/逐算子隔离诊断 */
    std::vector<std::string> skips;
    if (const char* skip = std::getenv("STRATA_ACE_SKIP_SUBSTR")) {
        std::string all(skip);
        size_t pos = 0;
        while (pos <= all.size()) {
            size_t sep = all.find(':', pos);
            std::string tok = all.substr(pos, sep == std::string::npos ? sep : sep - pos);
            if (!tok.empty()) skips.push_back(tok);
            if (sep == std::string::npos) break;
            pos = sep + 1;
        }
    }
    for (const auto& e : table) {
        bool skipped = false;
        for (const auto& s : skips)
            if (std::strstr(e.symbol, s.c_str())) { skipped = true; break; }
        if (skipped) continue;
        const void* fn = resolve_kernel_by_name(e.symbol);
        ace_kernel_t ak = e.get_kernel ? e.get_kernel() : nullptr;
        if (fn && ak) {
            register_migrated(fn, ak, e.dtype, e.arg_sizes, e.nargs, e.filter,
                              e.adapt ? nullptr : e.filter);
            if (e.adapt) register_adapter(fn, e.adapt, e.drop_shared);
        }
        else if (std::getenv("STRATA_ACE_GATEWAY_DEBUG"))
            std::fprintf(stderr, "[ACE gate] migrate resolve failed: fn=%p ak=%p %s\n",
                         fn, (const void*)ak, e.symbol);
    }
}

void register_hot_kernels() {
    const char* hot = std::getenv("STRATA_ACE_HOT");
    /* 默认（未设置或含 all）迁移全部已登记的 ACE_KERNEL；可用 STRATA_ACE_HOT=none 关闭。 */
    if (hot && std::strcmp(hot, "none") == 0) return;
    register_migrations();
    (void)strata_ace_gdn_native_func;  /* 保留既有导出兼容 */
    strata_ace_kernels_devlib_pullin(); /* 锚定 ace_kernels.c.o：确保公共设备库 constructor 执行 */
}

void gateway_bootstrap() {
    g_profile = std::getenv("STRATA_ACE_GATEWAY_PROFILE") != nullptr;
    const char* only = std::getenv("STRATA_ACE_KERNELS_ONLY");
    g_kernels_only = only && only[0] && only[0] != '0';
    if (g_profile || std::getenv("STRATA_ACE_GATEWAY_STATS"))
        std::atexit(coverage_dump);
    if (g_profile) std::atexit(profile_dump);
    /* ROCm/rocBLAS 的 main() 析构偶发崩溃会在 atexit 之前终止进程，
     * 额外挂 SIGUSR1 使诊断可在推理完成后主动落盘，不受析构竞态影响。 */
    if (g_profile) {
        struct sigaction sa{};
        sa.sa_handler = [](int) {
            coverage_dump();
            profile_dump();
            std::fflush(stderr);
            _exit(0);
        };
        sigemptyset(&sa.sa_mask);
        if (sigaction(SIGUSR1, &sa, nullptr) != 0 && std::getenv("STRATA_ACE_GATEWAY_DEBUG"))
            std::fprintf(stderr, "[ACE gate] SIGUSR1 handler install failed\n");
    }
    /* PIE 主程序的 dli_fbase 与真实加载基址可能有偏移；用 /proc/self/maps 中
     * 本可执行文件 offset=0 的首个映射起始地址作为精确加载基址，使 addr-base 等于 nm 偏移。 */
    char exe_path[1024] = {0};
    ssize_t plen = readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1);
    if (plen > 0) exe_path[plen] = '\0';
    if (FILE* maps = std::fopen("/proc/self/maps", "r")) {
        char line[512];
        while (std::fgets(line, sizeof(line), maps)) {
            unsigned long long start = 0, off = 0;
            char perms[8] = {0};
            if (std::sscanf(line, "%llx-%*llx %7s %llx", &start, perms, &off) == 3 &&
                off == 0 && plen > 0 && std::strstr(line, exe_path))
                { g_exe_base = (void*)(uintptr_t)start; break; }
        }
        std::fclose(maps);
    }
    if (std::getenv("STRATA_ACE_GATEWAY_DEBUG"))
        std::fprintf(stderr, "[ACE gate] exe_base=%p wrap_addr=%p\n",
                     g_exe_base, (const void*)&__wrap_hipLaunchKernel);
    if (!std::getenv("ACE_BACKEND_DIR") && STRATA_ACE_BACKEND_DIR[0])
        setenv("ACE_BACKEND_DIR", STRATA_ACE_BACKEND_DIR, 0);
    if (!std::getenv("ACE_GATEWAY_DEVICE") && STRATA_ACE_BACKEND_DEFAULT[0])
        setenv("ACE_GATEWAY_DEVICE", STRATA_ACE_BACKEND_DEFAULT, 0);
    if (!ace_gateway_device() && std::getenv("STRATA_ACE_GATEWAY_DEBUG"))
        std::fprintf(stderr, "[ACE gateway] failed to bind ACE device\n");
    register_hot_kernels();
    (void)gr_part_buf();   /* 提前分配切片和缓冲区，避免首次 gr 启动落在流捕获区间内 */
}

} // namespace

/* 供 Strata 侧其它翻译单元登记已迁移的 ACE_KERNEL（独占门禁据此放行）。 */
extern "C" void strata_ace_gateway_register(const void* native_func, ace_kernel_t kernel,
                                            ace_dtype_t dtype, const int* arg_sizes, int nargs,
                                            ace_gateway_filter_fn filter) {
    register_migrated(native_func, kernel, dtype, arg_sizes, nargs, filter, filter);
}

extern "C" hipError_t __wrap_hipLaunchKernel(const void* function_address,
                                             dim3 numBlocks, dim3 dimBlocks,
                                             void** args, size_t sharedMemBytes,
                                             hipStream_t stream) {
    static const bool booted = []() { gateway_bootstrap(); return true; }();
    (void)booted;
    profile_record(function_address);

    const size_t grid[3] = {numBlocks.x, numBlocks.y, numBlocks.z};
    const size_t block[3] = {dimBlocks.x, dimBlocks.y, dimBlocks.z};
    const char* _nm = nullptr;
    auto kernel_name = [&]() -> const char* {
        if (!_nm) _nm = demangle_name(function_address);
        return _nm;
    };
    bool migrated = is_migrated(function_address, grid, block, args, sharedMemBytes, stream);
    /* prefill kv_append: registration address differs from launch address; migrate by name */
    if (!migrated && function_address) {
        const char* nm = kernel_name();
        if (nm && std::strstr(nm, "prefill") && std::strstr(nm, "kv_append_kernel"))
            migrated = true;
        else if (nm && std::strstr(nm, "sampler_greedy_kernel"))
            migrated = true;
    }
    if (migrated) g_migrated_launches.fetch_add(1, std::memory_order_relaxed);

    /* 独占模式：未迁移内核绝不执行 Strata 原有 .cu 内核，直接拒绝并记录符号。
     * 采样 split 内核（sampler_split_*）暂无 ACE 等价实现，允许原生执行，
     * 不计入 rejected，避免门禁噪声。 */
    if (g_kernels_only && !migrated) {
        const char* _gname = function_address ? kernel_name() : nullptr;
        const bool _allow_native = _gname && (std::strstr(_gname, "sampler_split_part_kernel") ||
                                              std::strstr(_gname, "sampler_split_merge_kernel"));
        if (!_allow_native) {
            g_blocked_launches.fetch_add(1, std::memory_order_relaxed);
            if (std::getenv("STRATA_ACE_GATEWAY_DEBUG"))
                std::fprintf(stderr, "[ACE gate] rejected unmigrated kernel off=%llx %s\n",
                             g_exe_base ? (unsigned long long)((uintptr_t)function_address - (uintptr_t)g_exe_base) : 0,
                             _gname ? _gname : "<unknown>");
            return hipErrorUnknown;
        }
    }

    /* 过滤未通过（或未迁移）：必须直接走原生启动。适配内核在 ACE 热表中的
     * gw_filter 为空，若继续进入 ace_gateway_launch 会跳过过滤并用未适配的
     * 原始参数启动 ACE 内核（例如 GDN groups 适配器把指针参数错当结构体）。 */
    if (!migrated) {
        ace_error_t e = gateway_native(function_address, grid, block, args, sharedMemBytes, stream);
        return e == ACE_OK ? hipSuccess : hipErrorUnknown;
    }

    /* 按值结构体参数适配：仅在过滤判定通过后改写 args[0] 指向栈上副本，
     * 启动完成后恢复原指针，避免调用方复用 args 数组时留下悬垂指针。 */
    void* saved_arg0 = args ? args[0] : nullptr;
    alignas(16) AceGrArgs gr_scratch;
    const adapter_entry_t* ad = migrated ? find_adapter(function_address) : nullptr;
    /* prefill kv_append / sampler_greedy: adapter registered under a different address; call by name */
    if (!ad && migrated && function_address) {
        const char* nm = kernel_name();
        if (nm && std::strstr(nm, "prefill") && std::strstr(nm, "kv_append_kernel")) {
            for (int i = 0; i < g_adapter_count; ++i) {
                if (g_adapters[i].adapt == adapt_prefill_kv_append) { ad = &g_adapters[i]; break; }
            }
        }
        if (!ad && nm && std::strstr(nm, "sampler_greedy_kernel")) {
            for (int i = 0; i < g_adapter_count; ++i) {
                if (g_adapters[i].adapt == adapt_sampler_greedy) { ad = &g_adapters[i]; break; }
            }
        }
    }
    if (ad) ad->adapt(args, &gr_scratch);

    static const bool timing = []() {
        return std::getenv("STRATA_ACE_GATEWAY_TIMING") != nullptr;
    }();
    if (timing) {
        std::fprintf(stderr, "[ACE timing] start %s\n",
                     function_address ? kernel_name() : "<unknown>");
        std::fflush(stderr);
    }
    auto t0 = std::chrono::steady_clock::now();
    struct timespec c0{}, c1{};
    if (timing) clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c0);
    ace_error_t e = ace_gateway_launch(function_address, grid, block, args,
                                       (ad && ad->drop_shared) ? 0 : sharedMemBytes,
                                       stream, gateway_native);
    if (timing) {
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c1);
        auto us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t0).count();
        double cpu_ms = (double)(c1.tv_sec - c0.tv_sec) * 1000.0 +
                        (double)(c1.tv_nsec - c0.tv_nsec) / 1e6;
        if (us >= 100000)
            std::fprintf(stderr, "[ACE timing] %.1f ms (cpu %.1f ms) %s\n", us / 1000.0, cpu_ms,
                         function_address ? kernel_name() : "<unknown>");
        std::fflush(stderr);
    }
    if (ad) args[0] = saved_arg0;
    if (e != ACE_OK && std::getenv("STRATA_ACE_GATEWAY_DEBUG"))
        std::fprintf(stderr, "[ACE gateway] launch failed: %s\n", ace_error_string(e));
    return e == ACE_OK ? hipSuccess : hipErrorUnknown;
}
